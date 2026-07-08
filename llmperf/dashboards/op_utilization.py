"""算子利用率 dashboard —— 按 5 类算子分 section，每 section 内 4 张排序曲线
（耗时 / MFU / MBU / CBU），按值低到高排序。每 section 可折叠。

设计：见 plan pp-valiant-mango.md "新增 Dashboard 页面：算子利用率"。
"""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from llmperf.dashboards._runtime import run_simulation
from llmperf.configs.cluster_configs import CLUSTER_REGISTRY
from llmperf.configs.model_configs import MODEL_REGISTRY
from llmperf.dashboards.common import (
    cluster_default_index,
    get_shared_config,
    get_shared_model_overrides,
    model_default_index,
    op_short_name,
)


# ─── Section 分类规则（6 类，按 cube/vector/comm 路径分）─────────────
# Cube (Tensor Core) path: gemm / lm_head / muon_optimizer
# Vector (CUDA core) path: rmsnorm / swiglu / embedding / optimizer (AdamW) /
#                          moe_router / moe_dispatch / elementwise_add / loss
# Comm path:               所有 collective + p2p
_VECTOR_OPS = (
    "rmsnorm", "swiglu", "embedding",
    "optimizer", "moe_router", "moe_alltoall_compute", "moe_combine",
    "add", "mul", "loss", "rope",
)


def _is_matmul(e) -> bool:
    """Cube-path matmul：MLA proj、dense FFN、shared expert、lm_head、Muon"""
    if e.node_type != "compute":
        return False
    # gemm/lm_head 走 Tensor Core；muon_optimizer 也是 cube-bound (X@X.T)
    if e.op_class not in ("gemm", "lm_head", "muon_optimizer"):
        return False
    name = e.name
    # MoE routed expert → GroupMatmul section
    if "moe_routed" in name or "expert_gate" in name or "expert_up" in name or "expert_down" in name:
        return False
    return True


def _is_group_matmul(e) -> bool:
    """MoE routed / shared expert grouped GEMM"""
    if e.node_type != "compute" or e.op_class != "gemm":
        return False
    name = e.name
    return ("moe_routed" in name or "expert_gate" in name
            or "expert_up" in name or "expert_down" in name
            or "moe_shared" in name)


def _is_fa_fwd(e) -> bool:
    """FA forward (含 MLA fa_core fwd)"""
    return (e.node_type == "compute"
            and e.op_class in ("flash_attn", "mla_attn")
            and e.phase in ("fwd", "embed", "lm_head"))


def _is_fa_bwd(e) -> bool:
    """FA Gradient (反向 FA / recompute)"""
    return (e.node_type == "compute"
            and e.op_class in ("flash_attn", "mla_attn")
            and e.phase in ("bwd", "recompute"))


def _is_vector(e) -> bool:
    """Vector-path 算子：纯 elementwise / reduction / sparse-lookup。
    跑 CUDA core (NV) / Vector unit (Ascend)，不走 Tensor Core。"""
    return e.node_type == "compute" and e.op_class in _VECTOR_OPS


def _is_comm(e) -> bool:
    return e.node_type == "comm"


_SECTIONS = [
    ("Matmul",      "🟦", _is_matmul,       True),    # 默认展开
    ("GroupMatmul", "🟪", _is_group_matmul, False),
    ("FA",          "🟥", _is_fa_fwd,       False),
    ("FAG",         "🟧", _is_fa_bwd,       False),
    ("Vector",      "🟨", _is_vector,       False),   # 新增：vector-path 算子
    ("Comm",        "🟩", _is_comm,         False),
]


# ─── Peak FLOPS 查表（按 op_class unit_type + dtype 选）─────────────────────
# 复用 op_model 的 unit_type 分类（AIC/MIX_AIC/AIV/MIX_AIV）：
#   - 归 cube 类 (AIC ∪ MIX_AIC) → tensor-core peak
#   - 归 vector 类 (AIV ∪ MIX_AIV) → vector unit peak
#       * FP32-internal (rmsnorm/loss/optimizer) → fp32_tflops
#       * 其他 vector → bf16_vector_tflops_effective
# 详细分类注释见 op_model.py 顶部。
from llmperf.models.op_model import is_cube_class, _VECTOR_FP32_INTERNAL  # noqa: E402


def _peak_flops(spec, dtype: str, op_class: str = "gemm") -> float:
    """Peak FLOPS for `op_class` running in `dtype`. 跟 op_model.peak_flops 同口径。

    op_class 默认 "gemm" 保持旧 caller 不破。
    """
    # Cube path: AIC ∪ MIX_AIC
    if is_cube_class(op_class):
        if dtype == "fp8" and spec.fp8_tflops is not None:
            return spec.fp8_tflops * 1e12
        if dtype == "fp4" and getattr(spec, "fp4_tflops", None) is not None:
            return spec.fp4_tflops * 1e12
        return spec.fp16_tflops * 1e12  # bf16 / fp16 / fp32-acc

    # Vector path: AIV ∪ MIX_AIV
    if op_class in _VECTOR_FP32_INTERNAL:
        return spec.fp32_tflops * 1e12  # FP32 internal (HF + autocast forced)

    # Other vector ops: BF16 internal
    if dtype == "fp32":
        return spec.fp32_tflops * 1e12
    eff = getattr(spec, "bf16_vector_tflops_effective", None)
    if eff is None:
        eff = spec.fp32_tflops * 2.0
    return eff * 1e12


# ─── 短名 label（hover 用）────────────────────────────────────
def _short_label(e) -> str:
    """生成 hover-friendly 短名：'L3·c_q' / 'L0·FA' / 'L4·a2a↓' / 'iter-end·RS'。"""
    name = e.name
    # 取最后一段做 op 短名
    short = op_short_name(name)
    # 找 layer idx
    layer_tok = None
    for tok in name.split("/"):
        if tok.startswith("L") and len(tok) > 1 and tok[1:].isdigit():
            layer_tok = tok
            break
    if layer_tok is None:
        # 无 layer id（iter-end 系统事件 / embed / lm_head 等）
        if "dp_grad" in name or "dp_param" in name or e.extras.get("hsdp_xgroup"):
            return f"iter-end·{short}"
        if "embed" in name:
            return "embed"
        if "lm_head" in name:
            return "lm_head"
        return short
    return f"{layer_tok}·{short}"


def _format_shape(e) -> str:
    """格式化算子 shape 为 hover-friendly 字符串。

    compute 算子：从 event.extras["shape"] (compute_graph emit 时塞进去) 拿。
    例：gemm  → "M=4096, N=1536, K=7168"
        FA    → "B=1, H=128, S=4096, d_h=192, causal=True"
        rmsnorm → "B=1, S=4096, d=7168"

    comm 算子：用 extras["nominal_bytes"] / op_class / algorithm / scope。
    例：allreduce → "AR, 19.7 GB, hier_switch_64, n_ranks=8192"
    """
    extras = e.extras or {}
    if e.node_type == "comm":
        bytes_per_rank = float(extras.get("nominal_bytes", e.mem_bytes))
        algo = extras.get("algorithm", "?")
        scope = extras.get("resolved_scope", "?")
        n_ranks = extras.get("n_ranks", "?")
        # bytes 单位转换
        if bytes_per_rank >= 1e9:
            bytes_str = f"{bytes_per_rank/1e9:.2f} GB"
        elif bytes_per_rank >= 1e6:
            bytes_str = f"{bytes_per_rank/1e6:.1f} MB"
        elif bytes_per_rank >= 1e3:
            bytes_str = f"{bytes_per_rank/1e3:.1f} KB"
        else:
            bytes_str = f"{bytes_per_rank:.0f} B"
        return f"{e.op_class}, {bytes_str}, {algo}@{scope}, n={n_ranks}"
    # compute 算子
    shape = extras.get("shape")
    if not shape:
        return "shape=?"
    # Format dict as "k=v, k=v, ..."
    parts = []
    for k, v in shape.items():
        if isinstance(v, float):
            parts.append(f"{k}={v:.0f}")
        elif isinstance(v, bool):
            parts.append(f"{k}={v}")
        else:
            parts.append(f"{k}={v}")
    return ", ".join(parts)


# ─── 计算每个 event 的 4 个 metric ─────────────────────────
def _compute_metrics(e, cluster) -> dict:
    spec = cluster.nodes[0].gpu_specs
    dur = max(e.end - e.start, 0.0)
    if dur <= 0:
        # **D9 (2026-05)**: zero-dur event 也要补齐所有 row keys, 否则下游
        # `_render_metric_chart` 引用 `r['shape_str']` / `r['dtype']` /
        # `r['algo_bw_gbs']` / `r['peak_bw_gbs']` KeyError。 之前 dur<=0 罕见
        # (rmsnorm/mul 等), 加 domino_ep chunk 化后 zero-dur 事件变多触发。
        return {
            "duration_ms": 0.0,
            "mfu": 0.0, "mbu": 0.0, "cbu": 0.0,
            "algo_bw_gbs": 0.0, "peak_bw_gbs": 0.0,
            "label": _short_label(e),
            "shape_str": _format_shape(e),
            "dtype": (e.extras.get("dtype", "?") if e.extras else "?"),
            "raw": e,
        }
    duration_ms = dur * 1e3

    # ── MFU = useful FLOPs / (duration × peak_flops_dtype) ──
    # 仅 compute event 有意义；comm event flops_useful=0 自然 0
    dtype = e.extras.get("dtype", "bf16")
    # 传 op_class 让 _peak_flops 区分 cube / vector(fp32-internal) / vector(bf16)
    peak_f = _peak_flops(spec, dtype, e.op_class)
    mfu = e.flops_useful / (dur * peak_f) if peak_f > 0 else 0.0

    # ── MBU = max(R, W) / (duration × peak_HBM_bw) ──
    # **仅 compute event 有意义** —— comm event 的 mem_bytes 是 network bytes
    # 不是 HBM bytes，分母用 HBM_BW 是 category error。
    # 用 max(R, W) 而不是 (R+W) 因为 HBM R/W 双工，critical-path 看较慢方向；
    # 用 R+W 会让对称 R=W 算子 (rmsnorm 等) MBU >100% 虚高。
    if e.node_type == "compute":
        mem_r = e.extras.get("mem_read_bytes")
        mem_w = e.extras.get("mem_write_bytes")
        if mem_r is not None and mem_w is not None:
            mem_critical = max(mem_r, mem_w)
        else:
            # 老 event fallback: 用 mem_bytes/2
            mem_critical = e.mem_bytes / 2.0
        mbu = mem_critical / (dur * spec.memory_bandwidth) if spec.memory_bandwidth > 0 else 0.0
    else:
        mbu = 0.0

    # ── CBU + 通信带宽 (comm only) ──
    # CBU = nominal_bytes / (nominal_dur × tier_effective_bandwidth)
    # 用 nominal_dur 不是 exposed_dur — 反映 NCCL/HCCL 在 multi-tier link 的真实
    # 利用率（exposed 因 compute overlap 被压成接近 0 失意义）。
    #
    # **关键修正**：hier_* 算法的 resolved_scope 是 base/outer tier（如 superpod_1024
    # 130 GB/s），但算法实际**主要跑在 inner tier**（如 switch_64 260 GB/s）。
    # 用 outer tier 算 CBU 会得到 >100% 的虚高值。改为：hier_* 用 algorithm 名解析
    # 出 inner tier（"hier_switch_64" → "switch_64"），非 hier (ring/rhd/nvls/
    # naive) 仍用 resolved_scope。
    #
    # 算法带宽 (algo_bw_gbs) = nominal_bytes / nominal_dur — 算法实际 goodput
    # 总线带宽 (peak_bw_gbs) = inner-tier effective_bw — "优先总线"（dominant link）
    # CBU = algo_bw / peak_bw (与上面 CBU 计算等价，但显式分开方便可视化)
    cbu = 0.0
    algo_bw_gbs = 0.0
    peak_bw_gbs = 0.0
    if e.node_type == "comm":
        nominal_bytes = float(e.extras.get("nominal_bytes", e.mem_bytes))
        nominal_dur = float(e.extras.get("nominal_dur", dur))
        algorithm = e.extras.get("algorithm", "")
        scope_name = e.extras.get("resolved_scope")
        # 选择正确的 tier 算 CBU 分母（"优先总线"）
        target_tier_name = None
        if algorithm.startswith("hier_"):
            target_tier_name = algorithm[len("hier_"):]
        else:
            target_tier_name = scope_name
        eff_bw = 0.0
        if target_tier_name:
            tier = next(
                (t for t in cluster.tiers() if t.name == target_tier_name), None,
            )
            if tier is not None:
                eff_bw = tier.effective_bandwidth
        # 兜底：找不到时用 resolved_scope tier；再不行用 outermost
        if eff_bw <= 0 and scope_name:
            tier = next((t for t in cluster.tiers() if t.name == scope_name), None)
            if tier is not None:
                eff_bw = tier.effective_bandwidth
        if eff_bw <= 0:
            tiers = cluster.tiers()
            if tiers:
                eff_bw = tiers[-1].effective_bandwidth
        # 算法实际 goodput
        if nominal_dur > 0:
            algo_bw_gbs = nominal_bytes / nominal_dur / 1e9   # GB/s
        if eff_bw > 0:
            peak_bw_gbs = eff_bw / 1e9                         # GB/s
            if nominal_dur > 0:
                cbu = nominal_bytes / (nominal_dur * eff_bw)

    return {
        "duration_ms": duration_ms,
        "mfu": mfu * 100,
        "mbu": mbu * 100,
        "cbu": cbu * 100,
        "algo_bw_gbs": algo_bw_gbs,    # comm 算法实际 goodput (GB/s)
        "peak_bw_gbs": peak_bw_gbs,    # comm 优先总线 effective_bw (GB/s)
        "label": _short_label(e),
        "shape_str": _format_shape(e),
        "dtype": dtype,
        "raw": e,
    }


# ─── 单 metric 排序曲线 ───────────────────────────────────
def _render_metric_chart(
    rows: list[dict], metric_key: str, unit: str, title: str, color: str,
) -> go.Figure:
    """排序 line + scatter（低 → 高）。每点 hover 显示 instance label。"""
    sorted_rows = sorted(rows, key=lambda r: r[metric_key])
    xs = list(range(len(sorted_rows)))
    ys = [r[metric_key] for r in sorted_rows]
    hovertexts = [
        f"<b>#{i+1}/{len(sorted_rows)}</b><br>"
        f"<b>{r['label']}</b><br>"
        f"shape: {r['shape_str']}<br>"
        f"{metric_key} = <b>{r[metric_key]:.3f} {unit}</b><br>"
        f"dtype = {r.get('dtype', '?')}"
        for i, r in enumerate(sorted_rows)
    ]
    fig = go.Figure(go.Scatter(
        x=xs, y=ys,
        mode="lines+markers",
        marker=dict(size=4, color=color, line=dict(width=0)),
        line=dict(color=color, width=1.5),
        hovertext=hovertexts,
        hoverinfo="text",
        showlegend=False,
    ))
    # 统计信息：min / median / max
    if ys:
        lo, hi = ys[0], ys[-1]
        med = ys[len(ys) // 2]
        subtitle = f"  ·  min={lo:.2f} / median={med:.2f} / max={hi:.2f} {unit}"
    else:
        subtitle = ""
    fig.update_layout(
        title=dict(
            text=f"<b>{title}</b><span style='color:#888;font-size:11px'>{subtitle}</span>",
            font=dict(size=13),
        ),
        xaxis=dict(
            title=f"实例 idx (低→高, N={len(rows)})",
            showgrid=True, gridcolor="#f0f0f0",
        ),
        yaxis=dict(
            title=unit,
            showgrid=True, gridcolor="#f0f0f0",
        ),
        height=240,
        margin=dict(l=60, r=20, t=40, b=40),
        plot_bgcolor="white",
    )
    return fig


# ─── 全算子 type 汇总表（每个 op_class 一行）────────────────────────
def _render_op_class_summary(
    timeline: list, cluster, iter_s: float, key_prefix: str,
) -> None:
    """按 op_class 聚合 timeline 事件，输出一个滚动表格（默认显示 10 行）。

    列：算子 type / 实例数 / 总耗时 (ms) / 占 iter % / MFU (%)
    - 实例数 = 该 op_class 在 timeline 上的 event 数
    - 总耗时 = Σ (e.end - e.start)，跨所有 pp×mb 累计
    - 占 iter % = 总耗时 / iter_p50（跨 pp 累加口径，不是 per-die）
    - MFU = Σ useful_flops / (Σ dur × peak_flops_dtype)；按事件累加，再 dtype-weighted
      只对 compute event 有效；comm event 显示 "—"

    按总耗时降序。表高度固定 10 行可见，超出自动滚动。
    """
    if not timeline:
        st.caption("timeline 为空。")
        return

    from collections import defaultdict
    spec = cluster.nodes[0].gpu_specs

    # 聚合
    agg: dict[str, dict] = defaultdict(lambda: {
        "n": 0, "dur": 0.0, "useful_flops": 0.0,
        "peak_flops_dur": 0.0,  # 用于 dtype-weighted peak: Σ dur × peak(dtype)
        "is_comm": False, "is_compute": False,
    })
    for e in timeline:
        d = e.end - e.start
        if d <= 0:
            continue
        a = agg[e.op_class]
        a["n"] += 1
        a["dur"] += d
        if e.node_type == "comm":
            a["is_comm"] = True
        else:
            a["is_compute"] = True
            a["useful_flops"] += e.flops_useful
            # peak FLOPs 按事件 (dtype, op_class) 取（混 dtype 时正确加权；同时区分
            # cube / vector unit throughput）
            dtype = (e.extras.get("dtype", "bf16") if e.extras else "bf16")
            pk = _peak_flops(spec, dtype, e.op_class)
            a["peak_flops_dur"] += d * pk

    # 构造行
    rows = []
    total_iter_dur = sum(a["dur"] for a in agg.values())
    for op_cls, a in agg.items():
        if a["is_comm"]:
            mfu_str = "—"
        elif a["peak_flops_dur"] > 0:
            mfu_pct = a["useful_flops"] / a["peak_flops_dur"] * 100
            mfu_str = f"{mfu_pct:.2f}%"
        else:
            mfu_str = "0.00%"
        rows.append({
            "算子 type": op_cls,
            "实例数": a["n"],
            "总耗时 (ms)": round(a["dur"] * 1e3, 2),
            "占 iter %": (
                round(a["dur"] / iter_s * 100, 2) if iter_s > 0 else 0.0
            ),
            "MFU": mfu_str,
            "_sort": a["dur"],
        })

    rows.sort(key=lambda r: -r["_sort"])
    for r in rows:
        del r["_sort"]

    st.markdown("### 📋 算子 type 汇总")
    st.caption(
        f"共 **{len(rows)}** 种算子 type，**{len(timeline)}** 个 event 实例。"
        "按总耗时降序。**总耗时跨 pp×microbatch 累加**（不是 per-die wall-clock），"
        "便于看 \"哪类算子是大头\"。**MFU 列**仅 compute 算子有效（comm 显示 —）。"
    )
    # 高度 ≈ 10 行：header 38px + 10 row × 35px ≈ 388。保留 12px buffer 给 scrollbar
    st.dataframe(
        rows,
        width="stretch",
        height=400,
        hide_index=True,
        key=f"{key_prefix}_op_class_summary",
    )
    st.divider()


# ─── 单 section 渲染 ─────────────────────────────────
def _render_section(
    label: str, emoji: str, events: list, cluster,
    expanded: bool, key_prefix: str,
) -> None:
    """渲染一个算子 section：expander + 4 张 metric 曲线 + top-5 表格。"""
    if not events:
        # 整 section 折叠，里面就一句"没事件"
        with st.expander(
            f"{emoji} **{label}** (0 instances) — 当前 strategy 无该类事件",
            expanded=False,
        ):
            st.caption(f"当前 strategy 没有 {label} 事件。")
        return

    with st.expander(
        f"{emoji} **{label}** ({len(events)} instances)",
        expanded=expanded,
    ):
        rows = [_compute_metrics(e, cluster) for e in events]

        # Comm section vs Compute section 用不同的 chart 集
        if label == "Comm":
            # Comm 6 张图（3 行 × 2 列）：
            #   Row 1: 耗时        | CBU
            #   Row 2: 有效算法带宽 | 优先总线带宽（peak link BW）
            #   Row 3: MFU=0       | MBU=0  （compute 指标对 comm 无意义，但保留
            #                                 让用户看到"该列不适用"）
            c1, c2 = st.columns(2)
            with c1:
                st.plotly_chart(
                    _render_metric_chart(rows, "duration_ms", "ms",
                                         "⏱️ 耗时 (低→高)", "#1565C0"),
                    width="stretch",
                    key=f"{key_prefix}_{label}_dur",
                )
            with c2:
                st.plotly_chart(
                    _render_metric_chart(rows, "cbu", "%",
                                         "📡 CBU 通信利用率 (低→高)", "#6A1B9A"),
                    width="stretch",
                    key=f"{key_prefix}_{label}_cbu",
                )
            c3, c4 = st.columns(2)
            with c3:
                st.plotly_chart(
                    _render_metric_chart(rows, "algo_bw_gbs", "GB/s",
                                         "🚀 有效算法带宽 (低→高)", "#00838F"),
                    width="stretch",
                    key=f"{key_prefix}_{label}_algobw",
                )
            with c4:
                st.plotly_chart(
                    _render_metric_chart(rows, "peak_bw_gbs", "GB/s",
                                         "🛣️ 优先总线带宽 (低→高)", "#AD1457"),
                    width="stretch",
                    key=f"{key_prefix}_{label}_peakbw",
                )
            c5, c6 = st.columns(2)
            with c5:
                st.plotly_chart(
                    _render_metric_chart(rows, "mfu", "%",
                                         "🔥 MFU (低→高, comm = 0)", "#C62828"),
                    width="stretch",
                    key=f"{key_prefix}_{label}_mfu",
                )
            with c6:
                st.plotly_chart(
                    _render_metric_chart(rows, "mbu", "%",
                                         "💾 MBU (低→高, comm = 0)", "#558B2F"),
                    width="stretch",
                    key=f"{key_prefix}_{label}_mbu",
                )
        else:
            # Compute section: 4 张图（2 行 × 2 列），原 layout
            c1, c2 = st.columns(2)
            with c1:
                st.plotly_chart(
                    _render_metric_chart(rows, "duration_ms", "ms",
                                         "⏱️ 耗时 (低→高)", "#1565C0"),
                    width="stretch",
                    key=f"{key_prefix}_{label}_dur",
                )
            with c2:
                st.plotly_chart(
                    _render_metric_chart(rows, "mfu", "%",
                                         "🔥 MFU 算力利用率 (低→高)", "#C62828"),
                    width="stretch",
                    key=f"{key_prefix}_{label}_mfu",
                )
            c3, c4 = st.columns(2)
            with c3:
                st.plotly_chart(
                    _render_metric_chart(rows, "mbu", "%",
                                         "💾 MBU 带宽利用率 (低→高)", "#558B2F"),
                    width="stretch",
                    key=f"{key_prefix}_{label}_mbu",
                )
            with c4:
                st.plotly_chart(
                    _render_metric_chart(rows, "cbu", "%",
                                         "📡 CBU 通信利用率 (低→高)", "#6A1B9A"),
                    width="stretch",
                    key=f"{key_prefix}_{label}_cbu",
                )

        # Top-5 lowest + top-5 highest by 耗时（最有 debug 价值）
        st.caption(
            "**Top-5 lowest / highest by 耗时**（点开看哪些 instance 是 bottleneck）"
        )
        sorted_by_dur = sorted(rows, key=lambda r: r["duration_ms"])
        bottom5 = sorted_by_dur[:5]
        top5 = sorted_by_dur[-5:][::-1]
        cl, cr = st.columns(2)
        with cl:
            st.caption("⬇️ 5 个最快")
            st.dataframe(
                [
                    {
                        "label": r["label"],
                        "dur (ms)": f"{r['duration_ms']:.3f}",
                        "MFU %": f"{r['mfu']:.2f}",
                        "MBU %": f"{r['mbu']:.2f}",
                        "CBU %": f"{r['cbu']:.2f}",
                    }
                    for r in bottom5
                ],
                hide_index=True,
                width="stretch",
            )
        with cr:
            st.caption("⬆️ 5 个最慢")
            st.dataframe(
                [
                    {
                        "label": r["label"],
                        "dur (ms)": f"{r['duration_ms']:.3f}",
                        "MFU %": f"{r['mfu']:.2f}",
                        "MBU %": f"{r['mbu']:.2f}",
                        "CBU %": f"{r['cbu']:.2f}",
                    }
                    for r in top5
                ],
                hide_index=True,
                width="stretch",
            )


# ─── 入口 render() ─────────────────────────────────────
def render(key_prefix: str = "opu") -> None:
    st.subheader("📊 算子利用率")
    st.caption(
        "按 6 类算子（**Matmul / GroupMatmul / FA / FAG / Vector / Comm**）分 section，每个 "
        "section 内 4 张排序曲线（**耗时 / MFU / MBU / CBU**，按值 **低 → 高** 排序）。每个 "
        "section 可折叠。便于一眼看出 **哪些 instance 利用率最差** + **整体分布形状**。"
        "\n\n"
        "**分类口径**：Matmul / GroupMatmul / FA / FAG 都走 **Tensor Core (cube)** —— "
        "Muon optimizer 因主体是 X·Xᵀ matmul 归 Matmul；**Vector** 收纳所有跑 **CUDA "
        "core / Vector unit** 的算子（rmsnorm, swiglu, embedding, AdamW optimizer, "
        "moe router/dispatch, **residual add, CE loss**）；**Comm** 是 collective。"
    )

    # 优先用 sidebar shared config；fallback 自己 widgets
    shared = get_shared_config()
    if shared is not None:
        model_name, cluster_name, strategy, _rationale = shared
        st.caption("**使用左侧 sidebar 全局配置**（改配置请在 sidebar）")
    else:
        c1, c2 = st.columns(2)
        with c1:
            models = list(MODEL_REGISTRY.keys())
            model_name = st.selectbox(
                "模型", models,
                index=model_default_index(models),
                key=f"{key_prefix}_model",
            )
        with c2:
            clusters = list(CLUSTER_REGISTRY.keys())
            cluster_name = st.selectbox(
                "集群", clusters,
                index=cluster_default_index(clusters),
                key=f"{key_prefix}_cluster",
            )
        from llmperf.core.strategy_search import auto_pick
        auto = auto_pick(
            MODEL_REGISTRY[model_name], CLUSTER_REGISTRY[cluster_name],
        )
        strategy = auto.strategy
        st.caption(f"strategy: auto_pick → {auto.rationale}")

    # 跑 simulation（sidebar 模型覆写一并传入，如 moe_imbalance）
    cfg = {
        "model": model_name, "cluster": cluster_name,
        "strategy": strategy.model_dump(),
        "model_overrides": get_shared_model_overrides(),
    }
    try:
        val, result, metrics = run_simulation(cfg)
    except SystemExit as e:
        st.error(f"策略不合法：{e}")
        return

    cluster = CLUSTER_REGISTRY[cluster_name]

    # 顶部 summary banner
    st.markdown(
        f"📊 **{model_name}** × **{cluster_name}** "
        f"·  iter P50 = **{result.iter_time_p50*1e3:.1f} ms** "
        f"·  MFU(BF16) = **{metrics.mfu_bf16*100:.2f}%** "
        f"·  total events = **{len(result.timeline)}**"
    )
    st.divider()

    # ─── 按 op_class 汇总表 ───
    _render_op_class_summary(
        result.timeline, cluster, result.iter_time_p50,
        key_prefix=key_prefix,
    )

    # 6 个 section 顺次渲染
    for label, emoji, filter_fn, default_expanded in _SECTIONS:
        events = [e for e in result.timeline if filter_fn(e)]
        _render_section(
            label=label, emoji=emoji, events=events, cluster=cluster,
            expanded=default_expanded, key_prefix=key_prefix,
        )

    # 底部 caption 解释指标定义
    st.divider()
    with st.expander("📐 指标定义（公式）", expanded=False):
        st.markdown(
            """
            - **耗时 (ms)** = `event.end - event.start` (exposed 时间)
            - **MFU 算力利用率** = `flops_useful / (duration × peak_flops(dtype))`
              对 compute 算子有意义；comm = 0
            - **MBU 带宽利用率** = `mem_bytes / (duration × HBM_BW)`
              所有算子都有；compute-bound 时低、memory-bound 时高
            - **CBU 通信利用率** = `算法带宽 / 优先总线带宽`
              仅 comm 算子。**优先总线**指算法主要跑的那一 tier：
                - hier 算法（如 hier_switch_64）→ 用 inner tier (switch_64)
                - 非 hier（ring/rhd/nvls/naive）→ 用 resolved_scope（base tier）
              典型范围：ring AR ~50%, hier_AR ~70-90%, p2p 接近 100%。
              **用 nominal_dur 不是 exposed_dur** — exposed 因 overlap 被压成 ~0 失意义
            - **🚀 有效算法带宽** = `nominal_bytes / nominal_dur` (GB/s)
              算法实际 goodput — 多少 byte/s 真的搬过去了。
              不同算法 vs message size 的差异在这里直接看到。
            - **🛣️ 优先总线带宽** = `inner_tier.effective_bandwidth` (GB/s)
              算法主跑那 tier 的 peak (含 bw_utilization 折扣)。CBU = algo_bw / peak_bw。
              跨 Comm 实例画出来能看：不同 collective 走的是哪一档 link
              （NVLink 400 / UB switch 400 / superpod 200 / RoCE 50 GB/s 等）。
            """
        )
