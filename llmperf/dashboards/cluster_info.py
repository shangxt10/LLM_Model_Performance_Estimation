"""Cluster information dashboard —— 显示当前选中集群的全部 config 字段。

跟 sidebar 全局配置联动：默认读 `get_shared_config()` 的 cluster_name，
fallback 到本地 selectbox。

页面底部含**模型容量分析** section（Tier 1+2 = headline 容量 / 参考模型适配矩阵 /
显存节省瀑布图 / seq_len 敏感度曲线 / 最大模型上限），复用 MemoryModel +
auto_pick_best 评估「这个集群能撑多大模型」。
"""

from __future__ import annotations

import math

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from llmperf.configs.cluster_configs import CLUSTER_REGISTRY, ClusterConfig
from llmperf.configs.model_configs import MODEL_REGISTRY, ModelConfig
from llmperf.configs.parallel_configs import ParallelStrategy
from llmperf.core.strategy_search import auto_pick, auto_pick_best
from llmperf.dashboards.common import (
    cluster_default_index,
    fmt_bytes,
    get_shared_config,
)
from llmperf.models.memory_model import MemoryModel


def _fmt_bw(bw: float | None) -> str:
    """Format bandwidth bytes/s → GB/s or TB/s."""
    if bw is None:
        return "—"
    if bw >= 1e12:
        return f"{bw/1e12:.2f} TB/s"
    return f"{bw/1e9:.1f} GB/s"


def _fmt_lat(s: float | None) -> str:
    if s is None:
        return "—"
    if s >= 1e-3:
        return f"{s*1e3:.2f} ms"
    return f"{s*1e6:.2f} µs"


def _fmt_tflops(t: float | None) -> str:
    if t is None:
        return "—"
    return f"{t:,.0f} TFLOPS"


def _format_value(v) -> str:
    if v is None:
        return "—"
    if isinstance(v, bool):
        return "✓" if v else "✗"
    if isinstance(v, dict):
        return ", ".join(f"{k}={vv}" for k, vv in v.items())
    return str(v)


def _row(label: str, value) -> dict:
    return {"字段": label, "值": _format_value(value)}


# ─────────────────────── 模型容量分析 helpers ───────────────────────


def _status_emoji(mem_total: float, cap: float) -> str:
    """跟 strategy_validator.py:116-123 同口径的 status 判定。"""
    if cap <= 0:
        return "—"
    if mem_total <= 0.85 * cap:
        return "✅ safe"
    if mem_total <= cap:
        return "⚠️ swap"
    return "❌ OOM"


def _status_text(mem_total: float, cap: float) -> str:
    """纯文字版（不带 emoji，给 unit test 用）"""
    if cap <= 0:
        return "unknown"
    if mem_total <= 0.85 * cap:
        return "safe"
    if mem_total <= cap:
        return "swap"
    return "oom"


# ─── A. 集群容量 headline ──────────────────────────────────────


def _capacity_upper_bound(cluster: ClusterConfig, bytes_per_param: float = 18.0) -> dict:
    """A. 算总 HBM + dense 上限 + MoE 上限的粗估。

    bytes_per_param 经验值 18：
      bf16 param (2) + bf16 grad (2) + AdamW state m+v (8) + fp32 master (4)
      + buffer / activation overhead (~2)
    """
    spec = cluster.nodes[0].gpu_specs
    total_dies = cluster.total_dies
    total_hbm = spec.memory_capacity * total_dies
    # 用 85% safety margin（同 status 阈值）
    dense_upper_b = total_hbm * 0.85 / bytes_per_param / 1e9
    # MoE 假设 active = 1/8 routed (DSV3 top_k=8 of 256)
    moe_total_upper_b = dense_upper_b * 8.0
    return {
        "total_hbm_bytes": total_hbm,
        "per_die_capacity_bytes": spec.memory_capacity,
        "total_dies": total_dies,
        "dense_upper_b_params": dense_upper_b,
        "moe_total_upper_b_params": moe_total_upper_b,
        "moe_active_upper_b_params": dense_upper_b,  # active = dense 上限
    }


def _format_b_params(b: float) -> str:
    if b >= 1000:
        return f"{b/1000:.2f} T"
    if b >= 1:
        return f"{b:.1f} B"
    return f"{b*1000:.0f} M"


def _render_capacity_headline(cluster: ClusterConfig) -> None:
    bounds = _capacity_upper_bound(cluster)
    spec = cluster.nodes[0].gpu_specs

    # 跟同代际集群对比单卡容量（找到容量比当前大 + 小的）
    other_caps = sorted({
        c.nodes[0].gpu_specs.memory_capacity
        for c in CLUSTER_REGISTRY.values()
        if c.nodes[0].gpu_specs.memory_capacity != spec.memory_capacity
    })
    higher = [b for b in other_caps if b > spec.memory_capacity]
    lower = [b for b in other_caps if b < spec.memory_capacity]
    rank_text_parts = []
    if higher:
        rank_text_parts.append(f"↑ {fmt_bytes(higher[0])}")
    if lower:
        rank_text_parts.append(f"↓ {fmt_bytes(lower[-1])}")
    rank_text = " · ".join(rank_text_parts) if rank_text_parts else "—"

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "总 HBM",
        fmt_bytes(bounds["total_hbm_bytes"]),
        f"{bounds['total_dies']:,} dies",
    )
    c2.metric(
        "单卡容量",
        fmt_bytes(spec.memory_capacity),
        rank_text,
    )
    c3.metric(
        "Dense 模型上限",
        f"~{_format_b_params(bounds['dense_upper_b_params'])} params",
        "理论上限",
    )
    c4.metric(
        "MoE 模型上限",
        f"~{_format_b_params(bounds['moe_total_upper_b_params'])} (total)",
        f"active ~{_format_b_params(bounds['moe_active_upper_b_params'])}",
    )
    st.caption(
        "**算法**：dense 上限 = `total_HBM × 0.85 / 18 bytes/param`（18 ≈ "
        "bf16 param 2 + grad 2 + AdamW m+v 8 + fp32 master 4 + buffer 2）。"
        "MoE 假设 active=1/8 routed（DSV3 top_k=8 of 256）。**仅作数量级 ballpark**，"
        "实际取决于策略 / 重计算 / 激活规模。"
    )


# ─── B. 参考模型适配矩阵 ────────────────────────────────────────


@st.cache_data(show_spinner="正在评估 4 个参考模型（~70 秒首次）...")
def _eval_reference_models(cluster_name: str, seq_len: int) -> list[dict]:
    """B. 跑 auto_pick_best × N 个 reference model + MemoryModel 单卡峰值。

    cache key = (cluster_name, seq_len)。
    """
    cluster = CLUSTER_REGISTRY[cluster_name]
    rows = []
    for model_name, model in MODEL_REGISTRY.items():
        try:
            res = auto_pick_best(model, cluster, seq_len=seq_len)
        except Exception as e:  # noqa: BLE001
            rows.append({
                "model": model_name,
                "rationale": f"ERROR: {e}",
                "per_die_gb": None,
                "status": "error",
                "iter_ms": None,
                "mfu_pct": None,
                "strategy_short": "—",
            })
            continue
        # 拿单卡峰值显存（auto_pick_best 内部已经验证过 memory_safe）
        try:
            mem = MemoryModel(cluster).estimate(model, res.strategy)
            per_die_bytes = mem.total
        except Exception:
            per_die_bytes = None
        cap = cluster.nodes[0].gpu_specs.memory_capacity
        rows.append({
            "model": model_name,
            "rationale": res.rationale,
            "per_die_gb": per_die_bytes / 1e9 if per_die_bytes else None,
            "status": _status_text(per_die_bytes, cap) if per_die_bytes else "error",
            "iter_ms": res.sim_result.iter_time * 1000 if res.sim_result else None,
            "mfu_pct": res.metrics.mfu * 100 if res.metrics else None,
            "strategy_short": (
                f"pp={res.strategy.pp} z={res.strategy.zero_stage} "
                f"rc={res.strategy.recompute[:3]}"
                + (" off" if res.strategy.offload_activations else "")
            ),
        })
    return rows


def _render_model_fit_matrix(cluster: ClusterConfig, seq_len: int) -> None:
    rows = _eval_reference_models(cluster.name, seq_len)
    if not rows:
        st.info("No reference models in registry.")
        return
    cap = cluster.nodes[0].gpu_specs.memory_capacity / 1e9
    table = []
    for r in rows:
        status_emoji = {
            "safe": "✅ safe",
            "swap": "⚠️ swap",
            "oom": "❌ OOM",
            "error": "⚠ error",
        }.get(r["status"], r["status"])
        table.append({
            "模型": r["model"],
            "推荐策略": r["strategy_short"],
            "单卡显存峰值 (GB)": f"{r['per_die_gb']:.1f}" if r["per_die_gb"] else "—",
            "% 容量": f"{r['per_die_gb']/cap*100:.0f}%" if r["per_die_gb"] else "—",
            "状态": status_emoji,
            "iter (ms)": f"{r['iter_ms']:.0f}" if r["iter_ms"] else "—",
            "MFU (%)": f"{r['mfu_pct']:.2f}" if r["mfu_pct"] is not None else "—",
            "rationale": r["rationale"][:80] + ("..." if len(r["rationale"]) > 80 else ""),
        })
    st.dataframe(
        table, hide_index=True, width="stretch",
        column_config={
            "模型": st.column_config.TextColumn(help="MODEL_REGISTRY 里所有注册模型"),
            "推荐策略": st.column_config.TextColumn(
                help="auto_pick_best 多维 sweep 后选出的胜者，简短记法。"
            ),
            "单卡显存峰值 (GB)": st.column_config.TextColumn(
                help="bottleneck PP stage 的单卡显存（含 frag）"
            ),
            "% 容量": st.column_config.TextColumn(help=f"vs 单卡 cap {cap:.0f} GB"),
            "状态": st.column_config.TextColumn(
                help="safe ≤ 85% cap; swap ≤ 100% cap（需 offload）; OOM > 100%"
            ),
            "iter (ms)": st.column_config.TextColumn(help="auto_pick_best 跑的 iter P50"),
            "MFU (%)": st.column_config.TextColumn(help="BF16 peak normalized"),
        },
    )
    st.caption(
        f"**单卡容量 {cap:.0f} GB**。绿/黄/红状态跟 strategy_validator 同口径 "
        "（85% / 100% 双阈值）。`auto_pick_best` 已自动选择 memory-safe 的策略 + "
        "最高 MFU；这里展示的是最优解的显存状态。"
    )


# ─── D. 显存节省瀑布图 ────────────────────────────────────────


def _waterfall_data(
    cluster: ClusterConfig, model: ModelConfig, seq_len: int,
) -> list[dict]:
    """D. 8 个 strategy 组合的单卡显存（拆 static / runtime）。

    Base strategy 用 auto_pick 拿 pp/tp/ep；只扫 zero_stage + recompute + offload 三维。
    每个组合返回 static_gb / runtime_gb / total_gb / status。
    """
    # pp_cap=None: 容量分析是纯内存 feasibility (不跑 DAG 仿真), 反映真实硬件容量,
    # 不受真实多 stage 仿真的 pp≤8 tractability 上限约束。
    base = auto_pick(model, cluster, seq_len=seq_len, pp_cap=None).strategy
    mm = MemoryModel(cluster)
    cap = cluster.nodes[0].gpu_specs.memory_capacity

    # 序列：从最理想 baseline → 一档一档开
    configs = [
        ("baseline (z=0 rc=none)",      dict(zero_stage=0, recompute="none",      offload_activations=False)),
        ("+ ZeRO-1 (optim shard)",      dict(zero_stage=1, recompute="none",      offload_activations=False)),
        ("+ ZeRO-2 (+ grad shard)",     dict(zero_stage=2, recompute="none",      offload_activations=False)),
        ("+ ZeRO-3 (+ param shard)",    dict(zero_stage=3, recompute="none",      offload_activations=False)),
        ("+ recompute=selective",       dict(zero_stage=3, recompute="selective", offload_activations=False)),
        ("+ recompute=sublayer",        dict(zero_stage=3, recompute="sublayer",  offload_activations=False)),
        ("+ recompute=full",            dict(zero_stage=3, recompute="full",      offload_activations=False)),
        ("+ activation offload",        dict(zero_stage=3, recompute="full",      offload_activations=True)),
    ]
    rows = []
    for label, overrides in configs:
        try:
            sd = base.model_dump()
            sd.update(overrides)
            strat = ParallelStrategy(**{
                k: v for k, v in sd.items() if k in ParallelStrategy.model_fields
            })
            mem = mm.estimate(model, strat)
            rows.append({
                "label": label,
                "static_gb": mem.static_total / 1e9,        # param + grad + optim + master + 部分 frag
                "runtime_gb": mem.runtime_total / 1e9,      # activation + comm + pp_buffer + 部分 frag
                "total_gb": mem.total / 1e9,
                "status": _status_text(mem.total, cap),
            })
        except Exception as e:  # noqa: BLE001
            rows.append({
                "label": label,
                "static_gb": None,
                "runtime_gb": None,
                "total_gb": None,
                "status": "error",
                "error": str(e)[:50],
            })
    return rows


def _render_memory_waterfall(
    cluster: ClusterConfig, model_name: str, seq_len: int,
) -> None:
    model = MODEL_REGISTRY[model_name]
    rows = _waterfall_data(cluster, model, seq_len)
    cap_gb = cluster.nodes[0].gpu_specs.memory_capacity / 1e9
    labels = [r["label"] for r in rows]
    static_vals = [r["static_gb"] if r["static_gb"] else 0 for r in rows]
    runtime_vals = [r["runtime_gb"] if r["runtime_gb"] else 0 for r in rows]
    total_vals = [r["total_gb"] if r["total_gb"] else 0 for r in rows]

    # 状态 emoji 拼在 label 后面（不能直接颜色 stacked bar，所以放 label）
    text_total = [
        f"{v:.1f} GB" + {
            "safe": " ✅", "swap": " ⚠️", "oom": " ❌"
        }.get(r["status"], "")
        for r, v in zip(rows, total_vals)
    ]

    fig = go.Figure()
    # 静态显存（左半 bar）
    fig.add_trace(go.Bar(
        y=labels, x=static_vals, orientation="h",
        marker_color="#3b82f6",                              # 蓝
        name="静态显存 (param + grad + optim + master)",
        text=[f"{v:.1f}" if v > 1 else "" for v in static_vals],
        textposition="inside",
        hovertemplate="静态: %{x:.1f} GB<extra></extra>",
    ))
    # 动态显存（右半 bar，stacked）
    fig.add_trace(go.Bar(
        y=labels, x=runtime_vals, orientation="h",
        marker_color="#f59e0b",                              # 橘
        name="动态显存 (activation + comm + pp_buffer)",
        text=[f"{v:.1f}" if v > 1 else "" for v in runtime_vals],
        textposition="inside",
        hovertemplate="动态: %{x:.1f} GB<extra></extra>",
    ))
    # 在每个 bar 末尾标 total + status
    for i, (lbl, tot, t) in enumerate(zip(labels, total_vals, text_total)):
        fig.add_annotation(
            x=tot, y=lbl, text="  " + t,
            showarrow=False, xanchor="left", font=dict(size=11, color="#374151"),
        )
    # 容量参考线
    fig.add_vline(
        x=cap_gb, line_dash="dash", line_color="#dc2626",
        annotation_text=f"单卡 cap {cap_gb:.0f} GB", annotation_position="top right",
    )
    fig.add_vline(
        x=0.85 * cap_gb, line_dash="dot", line_color="#f59e0b",
        annotation_text=f"safe ({cap_gb*0.85:.0f} GB)", annotation_position="bottom right",
    )
    fig.update_layout(
        xaxis_title="单卡显存峰值 (GB)",
        yaxis=dict(autorange="reversed"),  # 顶部 = baseline，底部 = 最激进
        barmode="stack",
        height=max(320, 50 * len(labels) + 120),
        margin=dict(l=10, r=120, t=20, b=30),    # 右侧留空给 total annotation
        legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0),
    )
    st.plotly_chart(fig, width="stretch")
    st.caption(
        f"**模型 {model_name} @ seq_len={seq_len}**。每根 bar 拆**蓝色静态显存**（params + "
        "grad + optimizer state + master copy，跟模型大小成正比，不随 seq_len 变化）和**橘色"
        "动态显存**（activation + comm + pp_buffer，随 seq_len × batch 增大）。\n\n"
        "- ZeRO 阶段：主要砍**静态显存**（param/grad/optim sharding 跨 attn_dp）\n"
        "- recompute：主要砍**动态显存**（drop activations，bwd 再算一遍）\n"
        "- offload：把动态显存推到 CPU pinned，进一步省 ~90%\n\n"
        "红色虚线 = 单卡 cap，橘色 = safe 阈值（85% cap）。"
    )


# ─── E. seq_len 敏感度曲线 ────────────────────────────────────


_SEQ_LEN_SWEEP = (1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144)
# 4 baseline recompute（无 SP）+ 2 SP 增强配置
_SEQLEN_VARIANTS: list[tuple[str, str, bool, int]] = [
    # (label, recompute, sp_enabled, sp_tp_force)
    ("rc=none",                   "none",      False, 0),
    ("rc=selective",              "selective", False, 0),
    ("rc=sublayer",               "sublayer",  False, 0),
    ("rc=full",                   "full",      False, 0),
    ("rc=sublayer + SP (tp=4)",   "sublayer",  True,  4),
    ("rc=full + SP (tp=4)",       "full",      True,  4),
]


def _build_seq_strat(
    base, seq_len: int, recompute: str, sp_enabled: bool, sp_tp_force: int,
):
    """构造一个适合 memory_model.estimate() 的 strategy（按需启用 SP）。

    SP 需要 attn_tp > 1 才有意义（sp_factor = attn_tp）。若 sp_enabled=True 且
    base.attn_tp == 1，强制把 tp 升到 sp_tp_force，attn_dp 同步缩小保持 die 总数。
    """
    sd = base.model_dump()
    sd["seq_len"] = seq_len
    sd["recompute"] = recompute
    # sp_enabled 这条 variant 现在是把 sp_tp_force 作为 sp 维度的值，让 sp 独立
    # 切 seq（统一命名后 sp 是 int 维度，不再是 bool flag）
    if sp_enabled and sp_tp_force > 0:
        # sp 从 attn_dp 借 sp_tp_force 个 rank，让 attn_dp ÷ sp_tp_force
        new_sp = sp_tp_force
        sd["sp"] = new_sp
        new_attn_dp = max(1, base.attn_dp // new_sp)
        sd["attn_dp"] = new_attn_dp
        # moe_ep 不能超过 attn_dp（约束：moe_dp × moe_ep == attn_dp）
        if sd.get("moe_ep") and sd["moe_ep"] > new_attn_dp:
            sd["moe_ep"] = new_attn_dp
        # 同步 moe_dp = attn_dp / moe_ep （满足 validator 约束）
        moe_ep_eff = sd.get("moe_ep") or 1
        sd["moe_dp"] = max(1, new_attn_dp // moe_ep_eff)

    # ParallelStrategy 字段过滤
    return ParallelStrategy(**{
        k: v for k, v in sd.items() if k in ParallelStrategy.model_fields
    })


@st.cache_data
def _seq_len_sensitivity_data(cluster_name: str, model_name: str) -> list[dict]:
    """E. 9 × 6 = 54 个 (seq_len, variant) 组合的单卡显存。

    Variants：4 个 recompute 无 SP + 2 个 SP 增强（sublayer+SP / full+SP）。

    **关键**：base strategy 固定在 seq_len=4096，跨 seq_len sweep 只改 seq_len +
    recompute + SP。这样回答的是"同策略下 memory 怎么随 seq 变"的纯学术问题；
    不被 auto_pick 的 seq-dependent CP/offload/recompute 默认值干扰（auto_pick
    2026-05 起会按 seq 自适应启 CP+SP+full recompute+offload，那是 user-facing
    optimization，不适合作 sensitivity baseline）。
    """
    cluster = CLUSTER_REGISTRY[cluster_name]
    model = MODEL_REGISTRY[model_name]
    mm = MemoryModel(cluster)
    cap = cluster.nodes[0].gpu_specs.memory_capacity
    rows = []
    # 一次 auto_pick @ seq=4096 当 baseline；后面 sweep 复用
    # pp_cap=None: 容量分析反映真实硬件容量, 不受仿真 pp≤8 上限约束 (纯内存 feasibility)。
    try:
        base = auto_pick(model, cluster, seq_len=4096, pp_cap=None).strategy
    except Exception:  # noqa: BLE001
        return rows
    for seq_len in _SEQ_LEN_SWEEP:
        for label, rc, sp_en, sp_tp in _SEQLEN_VARIANTS:
            try:
                strat = _build_seq_strat(base, seq_len, rc, sp_en, sp_tp)
                mem = mm.estimate(model, strat)
                rows.append({
                    "seq_len": seq_len, "variant": label,
                    "recompute": rc, "sp": sp_en,
                    "per_die_gb": mem.total / 1e9,
                    "status": _status_text(mem.total, cap),
                })
            except Exception:  # noqa: BLE001
                rows.append({
                    "seq_len": seq_len, "variant": label,
                    "recompute": rc, "sp": sp_en,
                    "per_die_gb": None, "status": "error",
                })
    return rows


def _render_seq_len_curve(cluster: ClusterConfig, model_name: str) -> None:
    rows = _seq_len_sensitivity_data(cluster.name, model_name)
    cap_gb = cluster.nodes[0].gpu_specs.memory_capacity / 1e9

    fig = go.Figure()
    # 配色：4 base lines (solid) + 2 SP lines (dashed)
    style_map = {
        "rc=none":                  ("#94a3b8", "solid",  None),  # gray
        "rc=selective":             ("#3b82f6", "solid",  None),  # blue
        "rc=sublayer":              ("#10b981", "solid",  None),  # green
        "rc=full":                  ("#a855f7", "solid",  None),  # purple
        "rc=sublayer + SP (tp=4)":  ("#10b981", "dash",   "circle-open"),
        "rc=full + SP (tp=4)":      ("#a855f7", "dash",   "circle-open"),
    }
    max_safe_seqlen: dict[str, int] = {}
    for label, _, _, _ in _SEQLEN_VARIANTS:
        variant_rows = [r for r in rows if r["variant"] == label]
        variant_rows.sort(key=lambda r: r["seq_len"])
        seq_lens = [r["seq_len"] for r in variant_rows
                    if r["per_die_gb"] is not None]
        mems = [r["per_die_gb"] for r in variant_rows
                if r["per_die_gb"] is not None]
        # 找到最大 safe/swap seq_len
        max_fittable = max(
            (r["seq_len"] for r in variant_rows
             if r["status"] in ("safe", "swap")),
            default=0,
        )
        max_safe_seqlen[label] = max_fittable
        color, dash, marker_symbol = style_map.get(label, ("#000", "solid", None))
        marker_kwargs = {"size": 7}
        if marker_symbol:
            marker_kwargs["symbol"] = marker_symbol
        fig.add_trace(go.Scatter(
            x=seq_lens, y=mems, mode="lines+markers",
            name=label,
            line=dict(color=color, width=2, dash=dash),
            marker=marker_kwargs,
            hovertemplate=(
                "%{fullData.name}<br>seq_len=%{x}<br>显存=%{y:.1f} GB<extra></extra>"
            ),
        ))
    fig.add_hline(
        y=cap_gb, line_dash="dash", line_color="#dc2626",
        annotation_text=f"单卡 cap {cap_gb:.0f} GB", annotation_position="top left",
    )
    fig.add_hline(
        y=0.85 * cap_gb, line_dash="dot", line_color="#f59e0b",
        annotation_text=f"safe ({cap_gb*0.85:.0f} GB)", annotation_position="bottom left",
    )
    fig.update_layout(
        xaxis_type="log",
        xaxis_title="seq_len (tokens)",
        yaxis_title="单卡显存峰值 (GB)",
        height=440,
        margin=dict(l=10, r=10, t=20, b=30),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0),
    )
    st.plotly_chart(fig, width="stretch")

    # 标注：各 variant 下最长可 fit 的 seq_len（safe + swap 都算 fit）
    def _fmt_k(n: int) -> str:
        if n == 0:
            return "—"
        if n >= 1024 * 1024:
            return f"{n//(1024*1024)}M"
        if n >= 1024:
            return f"{n//1024}k"
        return str(n)

    summary_table = []
    for label, _, _, _ in _SEQLEN_VARIANTS:
        max_s = max_safe_seqlen.get(label, 0)
        summary_table.append({
            "配置": label,
            "最长可 fit seq_len": _fmt_k(max_s) + (" ⚠️ swap" if max_s > 0
                and any(r["status"] == "swap" for r in rows
                        if r["variant"] == label and r["seq_len"] == max_s)
                else (" ✅" if max_s > 0 else " ❌ 全 OOM")),
        })
    c1, c2 = st.columns([2, 3])
    with c1:
        st.markdown("**反向：各配置最长支持的 seq_len**")
        st.dataframe(summary_table, hide_index=True, width="stretch")
    with c2:
        st.caption(
            "**4 条实线**：无 SP，纯靠 recompute 控显存。**2 条虚线 + 空心圆**：开"
            "**Sequence Parallel** （sp=4，激活按 sp 切到 1/4）。\n\n"
            "- SP 通过把激活沿 seq 维切到 sp 个 rank，"
            "把动态显存降到 1/sp。组合 SP + recompute 可以把长 context 训练撑到更远。\n"
            "- 2026-05 统一命名：旧 `cp`（context parallel）改名 `sp`，因为 DeepSpeed / "
            "FSDP / Ulysses 业界主流叫 SP，Megatron CP 是同一概念别名。\n"
            "- 这是显存视角；实际 SP 会引入额外的 AllGather/ReduceScatter comm 开销，"
            "不在本图体现。"
        )


# ─── G. 最大模型容量上限（二分搜） ─────────────────────────────


def _scaled_dsv3_like(scale: float) -> ModelConfig:
    """沿 DSV3-like 架构按 scale factor 缩放关键参数。

    保持 ratio：
      num_layers ~ s^0.4 (避免太多层让 PP 分布奇怪)
      hidden_size ~ s^0.3
      num_routed_experts ~ s^0.5
    """
    base = MODEL_REGISTRY["DeepSeekV3-BF16"]
    # 用 round + 限制到合理范围
    num_layers = max(8, min(256, round(base.num_layers * scale ** 0.4)))
    # hidden_size 必须能被 num_attention_heads 整除，且每 head dim 是 128 的倍数比较稳
    new_hidden = max(1024, round(base.hidden_size * scale ** 0.3))
    new_hidden = (new_hidden // 128) * 128  # round to 128 multiple
    new_heads = base.num_attention_heads  # 保持 head 数
    new_routed = max(8, round(base.num_routed_experts * scale ** 0.5))
    new_routed = (new_routed // 8) * 8  # round to 8 multiple
    new_moe_inter = max(256, round(base.moe_intermediate_size * scale ** 0.3))
    new_moe_inter = (new_moe_inter // 64) * 64

    # 重新构造一个新 model（base.model_copy 处理）
    return base.model_copy(update={
        "name": f"DSV3-scaled-{scale:.2f}",
        "num_layers": num_layers,
        "hidden_size": new_hidden,
        "ffn_hidden_size": (new_hidden * 18432 // base.hidden_size // 128) * 128,
        "moe_intermediate_size": new_moe_inter,
        "num_routed_experts": new_routed,
        "is_moe_per_layer": [False] * min(3, num_layers) + [True] * max(0, num_layers - 3),
        "confidence": {"*": "low"},  # scaled model 不在 paper 校准范围
    })


def _count_total_params_b(model: ModelConfig) -> float:
    """粗算 total params (B)，沿 DSV3 conventions。仅用于 G upper bound 展示。"""
    d = model.hidden_size
    L = model.num_layers
    V = model.vocab_size
    # Attention (MLA 简化算)
    q_lora = model.q_lora_rank or d
    kv_lora = model.kv_lora_rank or d
    attn_per_layer = 2 * d * q_lora + 2 * d * (kv_lora + (model.qk_rope_head_dim or 0)) + \
                     2 * q_lora * model.num_attention_heads * (
                        (model.qk_nope_head_dim or 0) + (model.qk_rope_head_dim or 0)
                     ) + 2 * kv_lora * model.num_attention_heads * (
                        (model.qk_nope_head_dim or 0) + (model.v_head_dim or 0)
                     )
    n_moe = sum(1 for i in range(L) if model.is_layer_moe(i))
    n_dense = L - n_moe
    # Dense FFN: 3 × d × ffn_hidden (gate+up+down)
    dense_ffn_per_layer = 3 * d * (model.ffn_hidden_size or d)
    # MoE: (routed + shared) × 3 × d × moe_inter
    moe_per_layer = (
        (model.num_routed_experts or 0) + (model.num_shared_experts or 0)
    ) * 3 * d * (model.moe_intermediate_size or d)
    # Router
    router_per_layer = d * (model.num_routed_experts or 0)
    # Embed + lm_head
    embed = 2 * d * V
    # Norms (rmsnorm × 2 per layer, gain only)
    norm = 2 * d * L

    total = (
        L * attn_per_layer
        + n_dense * dense_ffn_per_layer
        + n_moe * (moe_per_layer + router_per_layer)
        + embed + norm
    )
    return total / 1e9


def _max_model_scale_binary_search(cluster: ClusterConfig, seq_len: int = 4096) -> dict:
    """G. 二分搜：在最激进策略下，DSV3-like 最大 scale factor。"""
    cap = cluster.nodes[0].gpu_specs.memory_capacity
    mm = MemoryModel(cluster)

    # 最激进策略生成：zero=3, recompute=full, offload=on
    def _try_scale(s: float) -> tuple[bool, float]:
        """返回 (fit_or_swap, per_die_gb)。"""
        try:
            scaled = _scaled_dsv3_like(s)
            # pp_cap=None: 最大模型容量二分搜要真实硬件上限 (允许大 pp 把权重切碎),
            # 不受真实多 stage 仿真的 pp≤8 tractability 约束 (这里只跑 MemoryModel)。
            base = auto_pick(scaled, cluster, seq_len=seq_len, pp_cap=None).strategy
            sd = base.model_dump()
            sd["zero_stage"] = 3
            sd["recompute"] = "full"
            sd["offload_activations"] = True
            strat = ParallelStrategy(**{
                k: v for k, v in sd.items() if k in ParallelStrategy.model_fields
            })
            mem = mm.estimate(scaled, strat)
            # swap 也算 fit（用户能接受 offload）
            return (mem.total <= cap, mem.total / 1e9)
        except Exception:  # noqa: BLE001
            return (False, float("inf"))

    # 边界检查
    fit_low, _ = _try_scale(0.25)
    if not fit_low:
        return {"max_scale": 0.0, "max_total_b": 0.0, "max_active_b": 0.0, "fit": False}
    fit_high, _ = _try_scale(64.0)
    if fit_high:
        # 集群太大，64x DSV3 都装得下
        scaled_max = _scaled_dsv3_like(64.0)
        return {
            "max_scale": 64.0,
            "max_total_b": _count_total_params_b(scaled_max),
            "max_active_b": _count_total_params_b(scaled_max) / 8,
            "fit": True, "saturated_high": True,
        }

    # 二分（10 次迭代 ≈ 精度 0.06x）
    lo, hi = 0.25, 64.0
    for _ in range(12):
        mid = (lo + hi) / 2.0
        fit, _ = _try_scale(mid)
        if fit:
            lo = mid
        else:
            hi = mid
    scaled_max = _scaled_dsv3_like(lo)
    total_b = _count_total_params_b(scaled_max)
    return {
        "max_scale": lo,
        "max_total_b": total_b,
        "max_active_b": total_b / 8,  # DSV3-like assumes top_k/n_routed ≈ 1/8
        "fit": True,
        "scaled_config": {
            "num_layers": scaled_max.num_layers,
            "hidden_size": scaled_max.hidden_size,
            "num_routed_experts": scaled_max.num_routed_experts,
            "moe_intermediate_size": scaled_max.moe_intermediate_size,
        },
    }


@st.cache_data
def _max_model_cached(cluster_name: str, seq_len: int = 4096) -> dict:
    return _max_model_scale_binary_search(CLUSTER_REGISTRY[cluster_name], seq_len)


def _render_max_model_size(cluster: ClusterConfig) -> None:
    with st.spinner("二分搜最大可装 DSV3-like 模型..."):
        res = _max_model_cached(cluster.name, 4096)
    if not res.get("fit"):
        st.warning(
            "⚠️ **集群规模过小**：即使最小的 0.25× DSV3-like 模型（~25 B params）"
            "在最激进策略下也无法 fit。集群可能仅适合更小模型 / 推理工作负载。"
        )
        return
    if res.get("saturated_high"):
        st.success(
            f"🎯 **集群容量超大**：64× DSV3-like 模型 "
            f"（~{_format_b_params(res['max_total_b'])} total params）都能装下。"
            "实际上限可能 > 此数（二分搜的 upper bound）。"
        )
        return

    c1, c2, c3 = st.columns(3)
    c1.metric(
        "最大可训 MoE total params",
        f"~{_format_b_params(res['max_total_b'])}",
        f"{res['max_scale']:.2f}× DSV3-like",
    )
    c2.metric(
        "最大可训 active params",
        f"~{_format_b_params(res['max_active_b'])}",
        "假设 active = total / 8",
    )
    cfg = res.get("scaled_config", {})
    c3.metric(
        "对应架构 (scaled)",
        f"L={cfg.get('num_layers', '—')} d={cfg.get('hidden_size', '—')}",
        f"E={cfg.get('num_routed_experts', '—')} moe_inter={cfg.get('moe_intermediate_size', '—')}",
    )
    st.caption(
        "**算法**：固定 DSV3 架构 ratio（num_layers ∝ s^0.4, hidden ∝ s^0.3, "
        "experts ∝ s^0.5），在 **最激进**策略下（ZeRO-3 + recompute=full + "
        "activation offload + auto_pick pp）二分搜最大可 fit 的 scale factor，"
        "@ seq_len=4096。⚠️ 仅显存 fit 上限，不是推荐配置（这套激进策略下 MFU 可能 < 30%）。"
    )


def render(key_prefix: str = "cinfo") -> None:
    st.subheader("📗 集群信息")
    st.caption(
        "选中集群的完整 config：GPU spec、节点拓扑、网络层级。"
        "改集群请到左侧 sidebar 全局配置。"
    )

    shared = get_shared_config()
    if shared is not None:
        cluster_name = shared[1]
        st.caption(f"**使用 sidebar 全局配置** · cluster = `{cluster_name}`")
    else:
        clusters = list(CLUSTER_REGISTRY.keys())
        cluster_name = st.selectbox(
            "集群", clusters, index=cluster_default_index(clusters),
            key=f"{key_prefix}_cluster",
        )

    c: ClusterConfig = CLUSTER_REGISTRY[cluster_name]
    node = c.nodes[0]
    spec = node.gpu_specs

    # ─── 顶部 metrics ───
    cm1, cm2, cm3, cm4 = st.columns(4)
    cm1.metric("name", c.name)
    cm2.metric(
        "topology",
        c.cluster_type,
        f"{c.num_nodes} 节点 / {c.total_gpus} 包 / {c.total_dies} die",
    )
    cm3.metric(
        "compute (per die, BF16)",
        _fmt_tflops(spec.fp16_tflops),
        f"FP8 {_fmt_tflops(spec.fp8_tflops)}" if spec.fp8_tflops else "no FP8",
    )
    cm4.metric(
        "memory (per die)",
        fmt_bytes(spec.memory_capacity),
        f"BW {_fmt_bw(spec.memory_bandwidth)}",
    )

    st.caption(f"**description**：{c.description}")

    # ─── 基础信息 ───
    st.markdown("**基础信息**")
    base_rows = [
        _row("name", c.name),
        _row("cluster_type", c.cluster_type),
        _row("num_nodes", c.num_nodes),
        _row("total_gpus (packages)", c.total_gpus),
        _row("total_dies", c.total_dies),
        _row("logical_as_single", c.logical_as_single),
        _row("supports_in_network_reduce (SHARP)", c.supports_in_network_reduce),
    ]
    st.dataframe(pd.DataFrame(base_rows), hide_index=True, width="stretch")

    # ─── GPU spec ───
    st.markdown("**GPU spec（per die）**")
    gpu_rows = [
        _row("gpu_type", node.gpu_type),
        _row("dies_per_package", spec.dies_per_package),
        _row("fp4_tflops", _fmt_tflops(spec.fp4_tflops)),
        _row("fp8_tflops", _fmt_tflops(spec.fp8_tflops)),
        _row("fp16_tflops (= BF16 cube)", _fmt_tflops(spec.fp16_tflops)),
        _row("fp32_tflops (vector)", _fmt_tflops(spec.fp32_tflops)),
        _row("memory_bandwidth", _fmt_bw(spec.memory_bandwidth)),
        _row("memory_capacity", fmt_bytes(spec.memory_capacity)),
        _row("launch_overhead", _fmt_lat(spec.launch_overhead)),
    ]
    st.dataframe(pd.DataFrame(gpu_rows), hide_index=True, width="stretch")

    # Chiplet die-to-die link
    if spec.dies_per_package > 1 and spec.intra_package_link is not None:
        st.markdown("**Chiplet 包内 die-to-die 链路**")
        ipl = spec.intra_package_link
        ipl_rows = [
            _row("technology", ipl.get("tech")),
            _row("bandwidth", _fmt_bw(ipl.get("bandwidth"))),
            _row("latency", _fmt_lat(ipl.get("latency"))),
        ]
        st.dataframe(pd.DataFrame(ipl_rows), hide_index=True, width="stretch")

    # ─── Node-level topology ───
    st.markdown("**节点内拓扑**")
    node_rows = [
        _row("gpus_per_node (packages)", node.gpus_per_node),
        _row("intra_node_topology", node.intra_node_topology),
        _row("intra_node_bandwidth", _fmt_bw(node.intra_node_bandwidth)),
        _row("intra_node_latency", _fmt_lat(node.intra_node_latency)),
        _row("uplinks_per_node", node.uplinks_per_node),
        _row("uplink_bandwidth_per_nic", _fmt_bw(node.uplink_bandwidth_per_nic)),
    ]
    st.dataframe(pd.DataFrame(node_rows), hide_index=True, width="stretch")

    # ─── Inter-node ───
    st.markdown("**节点间网络**")
    inter_rows = [
        _row("inter_node_connect", c.inter_node_connect),
        _row("inter_node_bandwidth (per die)", _fmt_bw(c.inter_node_bandwidth)),
        _row("inter_node_latency", _fmt_lat(c.inter_node_latency)),
    ]
    st.dataframe(pd.DataFrame(inter_rows), hide_index=True, width="stretch")

    # ─── Topology tiers (the M3-A interconnect hierarchy) ───
    tiers = c.tiers()
    if tiers:
        st.markdown("**拓扑层级（innermost → outermost）**")
        tier_rows = [
            {
                "tier": t.name,
                "domain_size (die)": t.domain_size,
                "bandwidth": _fmt_bw(t.bandwidth),
                "latency": _fmt_lat(t.latency),
                "technology": t.technology,
                "SHARP": "✓" if t.supports_in_network_reduce else "—",
            }
            for t in tiers
        ]
        st.dataframe(pd.DataFrame(tier_rows), hide_index=True, width="stretch")
        st.caption(
            "Simulator 给集合通信选 tier 的规则：找 **第一个 `domain_size` ≥ "
            "参与 die 数** 的 tier。例如 EP=64 在 H800×8/node 集群里跨节点，"
            "走 `inter_node` tier。"
        )

    # ─── Cluster aggregate compute ───
    st.markdown("**集群聚合算力**")
    total_dies = c.total_dies
    peak_bf16 = spec.fp16_tflops * 1e12 * total_dies
    peak_fp8 = (spec.fp8_tflops or 0) * 1e12 * total_dies
    agg_rows = [
        _row("total_dies", f"{total_dies:,}"),
        _row("cluster BF16 peak",
             f"{peak_bf16/1e15:.2f} PFLOPS" if peak_bf16 >= 1e15
             else f"{peak_bf16/1e12:.2f} TFLOPS"),
        _row("cluster FP8 peak",
             f"{peak_fp8/1e15:.2f} PFLOPS" if peak_fp8 >= 1e15
             else (f"{peak_fp8/1e12:.2f} TFLOPS" if peak_fp8 > 0 else "—")),
        _row("cluster HBM capacity", fmt_bytes(spec.memory_capacity * total_dies)),
        _row("cluster HBM bandwidth",
             _fmt_bw(spec.memory_bandwidth * total_dies)),
    ]
    st.dataframe(pd.DataFrame(agg_rows), hide_index=True, width="stretch")

    # ─── Confidence ───
    if c.confidence:
        st.markdown("**字段置信度**")
        conf_rows = [_row(k, v) for k, v in c.confidence.items()]
        st.dataframe(pd.DataFrame(conf_rows), hide_index=True, width="stretch")
        st.caption(
            "`*` = 默认置信度。`low` 通常表示 placeholder（如 SuperPoD 内部 "
            "拓扑细节缺公开数据）。"
        )

    # ─── 🎯 模型容量分析（Tier 1+2 = A + B + D + E + G）────────────────────
    st.divider()
    st.markdown("## 🎯 模型容量分析")
    st.caption(
        "评估这个集群能撑多大规模的模型训练：headline 容量、参考模型适配、"
        "显存节省瀑布图、seq_len 敏感度曲线、最大模型上限。"
        "复用 `MemoryModel` + `auto_pick_best`，跟 simulator 同口径。"
    )

    # 参考模型选择器（B/E/D 用）
    sc1, sc2 = st.columns([3, 2])
    with sc1:
        ref_model_name = st.selectbox(
            "参考模型（B / E / D 分析都用这个；G 固定 DSV3-like 架构 scale）",
            list(MODEL_REGISTRY.keys()),
            index=0,                                # 默认 DSV3
            key=f"{key_prefix}_ref_model",
        )
    with sc2:
        ref_seq_len = st.selectbox(
            "默认 seq_len（B / D 用；E 自己扫多个 seq_len）",
            [1024, 2048, 4096, 8192, 16384, 32768],
            index=2,                                # 默认 4096
            key=f"{key_prefix}_ref_seq_len",
        )

    # A. 集群容量 headline
    st.markdown("### A. 集群容量 headline")
    _render_capacity_headline(c)

    # B. 参考模型适配矩阵
    st.markdown(f"### B. 参考模型适配矩阵 @ seq_len={ref_seq_len}")
    st.caption(
        "对每个 reference model 跑 `auto_pick_best`（多维 sweep + 仿真），"
        "拿胜出策略 + 单卡显存峰值 + status。首次评估 ~70 秒（4 模型 × 17 秒），"
        "后续切 seq_len / 集群有缓存。"
    )
    _render_model_fit_matrix(c, ref_seq_len)

    # D. 显存节省瀑布图
    st.markdown(f"### D. 显存节省瀑布图 — {ref_model_name} @ seq_len={ref_seq_len}")
    st.caption(
        "从理想 baseline（ZeRO-0 + recompute=none + offload=off）出发，"
        "每次开一档 knob 看显存怎么省。能让用户一眼看出"
        "哪个 knob 真正起作用 / 哪个组合刚好够 fit 这个集群。"
    )
    _render_memory_waterfall(c, ref_model_name, ref_seq_len)

    # E. seq_len 敏感度曲线
    st.markdown(f"### E. seq_len 敏感度曲线 — {ref_model_name}")
    st.caption(
        "横轴 seq_len ∈ {1k...128k}（log 刻度），纵轴单卡显存峰值。"
        "3 条线 = 不同 recompute 模式。曲线低于红色虚线（cap）即可 fit。"
    )
    _render_seq_len_curve(c, ref_model_name)

    # G. 最大模型容量上限
    st.markdown("### G. 最大模型容量上限（DSV3-like 架构）")
    _render_max_model_size(c)


if __name__ == "__main__":
    st.set_page_config(page_title="集群信息", layout="wide")
    st.title("集群信息")
    render()
