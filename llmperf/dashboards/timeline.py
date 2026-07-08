"""GPU profiler 风格 timeline dashboard.

模仿 nvprof / Nsight Systems 的单卡 trace：默认展示 PP 中间某个 stage 的
**单 rank** 时间线，5 条泳道（Cube / FlashAttention / Vector / Comm /
Other）。提供 stage 切换器、按 layer 上色、PP-bubble 自然空隙、详细 Other
拆分（bubble / 慢卡 / HBM / 暴露通信）等。

如果选 "全部 stage 聚合" 模式则恢复到原 cluster-aggregate 视图。
"""

from __future__ import annotations

from collections import defaultdict

import plotly.graph_objects as go
import streamlit as st

from llmperf.dashboards._runtime import run_simulation
from llmperf.configs.cluster_configs import CLUSTER_REGISTRY
from llmperf.configs.model_configs import MODEL_REGISTRY
from llmperf.core.strategy_search import auto_pick
from llmperf.dashboards.common import (
    BOUND_COLOR,
    PER_LAYER_ROWS,
    PER_LAYER_ROW_LABEL,
    classify_bound,
    cluster_default_index,
    comm_subrow,
    get_shared_config,
    get_shared_model_overrides,
    model_default_index,
    op_short_name,
    seq_len_select_slider,
)

# 6 个 stream 泳道（按显示顺序，从上到下）+ 颜色（按设计 visualization.md §3）
# "copy" 泳道：activation offload 的 H2D / D2H PCIe 拷贝（只在 strategy.
# offload_activations=True 时有 event；其它时候空 lane 不显示）。
_STREAM_LANES = ["tensorcore", "flash_attn", "vector", "comm", "copy", "other"]
_LANE_LABELS = {
    "tensorcore": "Cube / TensorCore",
    "flash_attn": "FlashAttention",
    "vector": "Vector / CUDA Core",
    "comm": "Comm",
    "copy": "H2D / D2H (offload)",
    "other": "Other (bubble / 慢卡 / HBM)",
}
_LANE_COLOR = {
    "tensorcore": "#1565C0",
    "flash_attn": "#6A1B9A",
    "vector": "#2E7D32",
    "comm": "#C62828",
    "copy": "#FF8F00",   # 琥珀色 amber：跟 comm 红、tensorcore 蓝都拉开距离
    "other": "#757575",
}
# 旧 alias 保向后兼容(B 三修前的 caller 仍可用)
_LANE_ORDER = _STREAM_LANES

# ─── B 三修(2026-05): utilization lane(动态,从 util_history 推)──
# 与 stream lane 并排在同一张 GPU profiler timeline 图里, 每行一个资源:
# Cube/Vector/FA 算力 + HBM/PCIe 带宽 + 多个 tier_link 互联带宽。渲染方式 = plotly
# Heatmap (颜色按 util% 编码,0% 浅 100% 深),与 stream Bar(离散事件)视觉区分。
_UTIL_LANE_LABELS = {
    # **VV 修 (2026-05-27)**: HBM 容量 (顶部第一行) — 跟 HBM 带宽配对显示。
    # 数据来源: result.memory_occupancy_history (事件驱动累加 occupied bytes
    # delta), dashboard 端加 static baseline + / hbm_capacity = util ratio。
    "util_hbm_capacity": "HBM 容量",
    # **DDD 修 (2026-05-27)**: Host 内存 — offload activation 在 CPU/host 上的累加。
    # d2h (GPU→host) deactivate +bytes; h2d (host→GPU) activate -bytes。
    # 默认配比 192 GB/GPU。
    "util_host_mem": "Host 内存",
    "util_hbm":    "HBM 带宽",
    "util_pcie":   "H2D/D2H 带宽",
    "util_cube":   "Cube 算力",
    "util_vector": "Vector 算力",
    "util_fa":     "FA 算力",
    # tier_link:<name> → 动态 "{name} 互联", 在 _lane_label_full 处理
}
# util lane 渲染顺序(stream lane 之后追加这个序);tier_link lanes 排末尾,sort 后稳定
# **VV 修**: util_hbm_capacity 放第一位 (顶部, 显存 capacity 视觉跟 HBM 带宽紧邻)
# **DDD 修**: util_host_mem 紧跟 HBM 容量 (offload 物理上对应的 host 端)
_UTIL_LANE_ORDER_PREFIX = [
    "util_hbm_capacity",
    "util_host_mem",
    "util_hbm", "util_pcie", "util_cube", "util_vector", "util_fa",
]

# **DDD + EEE-1 修 (2026-05-27)** + **(2026-05-29) 字段移到 cluster**: 每 GPU 配比
# host 内存, 从 cluster.host_memory_per_gpu_bytes 读取 (原在 GPUSpec, 已移到
# ClusterConfig — host 配比是集群级属性)。 昇腾 / H100/H200/H800=192 GB, B300=384 GB。
_HOST_MEM_DEFAULT_BYTES = 192 * 1024**3   # fallback


def _host_mem_per_gpu(cluster) -> float:
    """从 cluster.host_memory_per_gpu_bytes 读 host 配比, fallback 192 GB。"""
    try:
        return float(cluster.host_memory_per_gpu_bytes)
    except AttributeError:
        return _HOST_MEM_DEFAULT_BYTES


def _build_lane_order(
    util_history: list | None,
    cluster=None,
) -> list[str]:
    """决定 GPU profiler timeline 显示哪些 lane 行(stream + util)。

    始终包含 6 个 stream lane;若 util_history 非空,追加 utilization lane:
    - `util_hbm` / `util_pcie` / `util_cube` / `util_vector` / `util_fa`(固定 5 个)
    - `tier_link:*`(**D15 2026-05**: 始终一行 per cluster.tiers() 除 intra_package,
      不论 util magnitude — 让用户对每个硬件拓扑都能看到对应行, 即使当前 pool
      capacity 模型导致 util < 1%。 物理理由: aggregate cap × domain_size / 2 让
      single collective 的 util 永远 < 0.2%, Stage 3 per-link 精确化前显示行先到位)

    **跳过全程 0% 的 lane** (util_* 类) 避免视觉拥挤; tier_link 不 skip(D15)。
    """
    lanes: list[str] = list(_STREAM_LANES)
    if not util_history and cluster is None:
        return lanes
    # 收集所有 resource keys + 每个 resource 的 max util
    # **XX 修 (2026-05-27)**: hbm_capacity value 可能是 list [ratio, used_gb,
    # total_gb] (tooltip 显示具体 GB 值用), 取 list[0] 当 ratio。 其它 lane scalar。
    # **(2026-05-28 fix)**: 单独跟踪 present_keys (不论 value 是否 > 0), 让 capacity
    # lane 在 host_mem ratio = 0 时也能识别为 "有数据 entries" 而走 ALWAYS_SHOW 路径。
    max_util: dict[str, float] = {}
    present_keys: set[str] = set()
    for _t0, _t1, util in (util_history or []):
        for res, u in util.items():
            present_keys.add(res)
            if isinstance(u, (list, tuple)):
                uf = float(u[0]) if u else 0.0
            else:
                uf = float(u)
            if uf > max_util.get(res, 0.0):
                max_util[res] = uf
    # 阈值: max util > 1% 才显示 lane (仅对 util_* 类生效;tier_link D15 始终显示)
    THRESHOLD = 0.01
    # **(2026-05-28 fix)**: capacity lanes (hbm_capacity / host_mem) 不过阈值, 只要有
    # 数据 entries 就显示, 跟 tier_link 一样作"参考行"。 物理理由: capacity lane
    # 显示 GPU/host 容量上限 vs 当前用量, 0% 时也应显示让用户知道容量在哪 (尤其
    # host_mem 默认 0% 但应该作参考, 类似 HBM 容量在 static_bytes 占用时显示)。
    _ALWAYS_SHOW_CAPACITY_LANES = {"hbm_capacity", "host_mem"}
    # 固定 util_* 前缀(util_hbm / util_pcie / util_cube 等),strip util_ 看 max_util
    for util_lane in _UTIL_LANE_ORDER_PREFIX:
        res_key = util_lane[5:]   # "util_hbm" → "hbm"
        if res_key in _ALWAYS_SHOW_CAPACITY_LANES:
            # capacity lane: 有 entries (不论 value) 就显示, 不过阈值
            if res_key in present_keys:
                lanes.append(util_lane)
        elif max_util.get(res_key, 0.0) > THRESHOLD:
            lanes.append(util_lane)
    # **D15 (2026-05)**: tier_link 始终一行 per cluster tier (除 intra_package),
    # 不再按 max_util 阈值过滤 — 让每个硬件拓扑都有对应行可见。
    # 顺序: 按 cluster.tiers() 的物理 inside-out 顺序(switch_64 → superpod_1024 →
    # inter_superpod_8192), 用户能直观看到 "本地 → 跨域" 利用率层次。
    tier_lanes: list[str] = []
    if cluster is not None:
        try:
            for tier in cluster.tiers():
                if tier.name == "intra_package":
                    continue   # SoC 内 die 间已建模, 无 pool
                tier_lanes.append(f"tier_link:{tier.name}")
        except Exception:  # noqa: BLE001
            # 容错: cluster 没 .tiers() 方法时退回旧逻辑 (从 util_history 推)
            tier_lanes = sorted(
                k for k in max_util
                if k.startswith("tier_link:") and max_util[k] > THRESHOLD
            )
    else:
        # 无 cluster 信息时退回旧逻辑 (按 util_history 找 tier_link key)
        tier_lanes = sorted(
            k for k in max_util
            if k.startswith("tier_link:") and max_util[k] > THRESHOLD
        )
    lanes.extend(tier_lanes)
    return lanes


def _lane_label_full(lane_name: str) -> str:
    """返回 lane 的显示标签(y 轴 ticktext 用)。

    - stream lane → `_LANE_LABELS`
    - `util_hbm` / `util_pcie` / `util_cube` 等 → `_UTIL_LANE_LABELS`
    - `tier_link:<name>` → `"{name} 互联"`(domain_size 等可选, 留扩展)
    """
    if lane_name in _LANE_LABELS:
        return _LANE_LABELS[lane_name]
    if lane_name in _UTIL_LANE_LABELS:
        return _UTIL_LANE_LABELS[lane_name]
    if lane_name.startswith("tier_link:"):
        tier_name = lane_name[len("tier_link:"):]
        return f"{tier_name} 互联"
    return lane_name

# 8 色循环用于 layer 着色（用户选择"按 layer 上色"模式时启用）
_LAYER_PALETTE = [
    "#1565C0", "#EF6C00", "#2E7D32", "#6A1B9A",
    "#C62828", "#00838F", "#AD1457", "#558B2F",
]
# 特殊 phase 不参与 layer 着色（保持泳道色）
_NON_LAYER_PHASES = {"embed", "lm_head", "optim", "other"}

# Phase 透明度（fwd 实色，bwd 半透，recompute 30%）
_PHASE_OPACITY = {
    "embed": 1.0, "fwd": 1.0, "lm_head": 1.0,
    "bwd": 0.65, "recompute": 0.30,
    "optim": 0.55,
    "other": 0.85,
}


def _layer_idx_from_name(name: str) -> int | None:
    """从事件名 ('mb0/stage0/L3/qkv_fwd' 等) 解析 layer 序号；找不到返回 None."""
    for tok in name.split("/"):
        if tok.startswith("L") and tok[1:].isdigit():
            return int(tok[1:])
    return None


def _stage_idx_from_name(name: str) -> int | None:
    """从事件名 ('mb0/s4/L31/op_fwd' 或 'mb0/stage4/...') 解析 stage 序号."""
    for tok in name.split("/"):
        if tok.startswith("stage") and tok[5:].isdigit():
            return int(tok[5:])
        if tok.startswith("s") and len(tok) > 1 and tok[1:].isdigit():
            return int(tok[1:])
    return None


def _mb_idx_from_name(name: str) -> int | None:
    """从事件名 ('mb0/s4/...') 解析 microbatch 序号."""
    for tok in name.split("/"):
        if tok.startswith("mb") and tok[2:].isdigit():
            return int(tok[2:])
    return None


# ─────────────────────── Phase 7 视图 A: PP 流水总览 gantt ───────────────────


def _pp_pipeline_blocks(timeline: list, pp: int) -> list[dict]:
    """**Phase 7**: 把真实多 stage timeline group 成 (stage, mb, phase) 聚合块。

    每块 = 一个 microbatch 在一个 stage (die) 上的 fwd (或 bwd) 区段:
    start = 该组最早 compute start, end = 最晚 compute end。 只看 compute 节点
    (p2p/copy/comm 不单独成块, 它们的时长体现在块间空隙 = 真实 bubble)。
    返回按 (stage, start) 排序的 block dict 列表, 给 _build_pp_pipeline_gantt 用,
    也便于单测 (纯数据变换, 不依赖 plotly)。
    """
    groups: dict[tuple, list[float]] = {}
    for e in timeline:
        if getattr(e, "node_type", "") != "compute":
            continue
        s = _stage_idx_from_name(e.name)
        k = _mb_idx_from_name(e.name)
        if s is None or k is None:
            continue
        ph = getattr(e, "phase", "")
        if ph in ("fwd", "embed"):
            pg = "fwd"
        elif ph in ("bwd", "recompute"):
            pg = "bwd"
        else:
            continue
        key = (s, k, pg)
        g = groups.get(key)
        if g is None:
            groups[key] = [e.start, e.end]
        else:
            g[0] = min(g[0], e.start)
            g[1] = max(g[1], e.end)
    blocks = [
        {"stage": s, "mb": k, "phase": pg, "start": t0, "end": t1,
         "dur": max(0.0, t1 - t0)}
        for (s, k, pg), (t0, t1) in groups.items()
    ]
    blocks.sort(key=lambda b: (b["stage"], b["start"]))
    return blocks


def _build_pp_pipeline_gantt(
    timeline: list, pp: int, *, window: int | None = None,
    total_nmb: int | None = None,
) -> "go.Figure":
    """**Phase 7 视图 A**: PP 流水总览 gantt (经典 pipeline 图)。

    Y 轴 = pp 个 stage (一行一卡, stage 0 顶 → pp-1 底, 让 warmup 呈左上→右下对角);
    块 = 每 (stage, mb, fwd|bwd) 聚合 (来自 _pp_pipeline_blocks); fwd=蓝 / bwd=橙
    (pipeline 图惯例); 块内标 mb 号; **真实 bubble = 块间空隙** (DualPipe-V 双向 →
    同 stage 行可见不同 mb 的 F/B 交错)。 hover 显 stage/mb/phase/起止/dur。
    """
    blocks = _pp_pipeline_blocks(timeline, pp)
    fig = go.Figure()
    if not blocks:
        fig.add_annotation(text="无多 stage timeline 数据 (需 PP 真实多 stage 仿真)",
                           showarrow=False, x=0.5, y=0.5, xref="paper", yref="paper")
        return fig
    _COLOR = {"fwd": "#1f77b4", "bwd": "#ff7f0e"}
    _LABEL = {"fwd": "Forward", "bwd": "Backward"}
    for pg in ("fwd", "bwd"):
        bs = [b for b in blocks if b["phase"] == pg]
        if not bs:
            continue
        fig.add_trace(go.Bar(
            base=[b["start"] * 1e3 for b in bs],
            x=[b["dur"] * 1e3 for b in bs],
            y=[b["stage"] for b in bs],
            orientation="h",
            marker=dict(color=_COLOR[pg], line=dict(width=0.5, color="#fff")),
            opacity=0.85,
            name=_LABEL[pg],
            text=[f"mb{b['mb']}" for b in bs],
            textposition="inside",
            insidetextanchor="middle",
            customdata=[[b["mb"], pg, b["end"] * 1e3] for b in bs],
            hovertemplate=(
                "Stage %{y} · %{customdata[1]} · mb%{customdata[0]}<br>"
                "start %{base:.2f} ms → end %{customdata[2]:.2f} ms "
                "(dur %{x:.2f} ms)<extra></extra>"
            ),
        ))

    def _ylabel(s: int) -> str:
        if s == 0:
            return "Stage 0 (embed)"
        if s == pp - 1:
            return f"Stage {pp - 1} (lm_head)"
        return f"Stage {s}"

    fig.update_layout(
        barmode="overlay",
        height=max(240, 56 * pp + 120),
        xaxis_title="时间 (ms)",
        yaxis=dict(
            title="PP stage (die)",
            autorange="reversed",          # stage 0 在顶 → warmup 左上→右下对角
            tickmode="array",
            tickvals=list(range(pp)),
            ticktext=[_ylabel(s) for s in range(pp)],
        ),
        bargap=0.3,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        margin=dict(l=10, r=10, t=40, b=10),
    )
    if window is not None and total_nmb is not None and window < total_nmb:
        fig.add_annotation(
            text=f"显示稳态窗 W={window} / 全 {total_nmb} 个 mb；iter_time 已外推全 nmb",
            showarrow=False, x=0, y=1.08, xref="paper", yref="paper",
            font=dict(size=11, color="#888"), xanchor="left",
        )
    return fig


def _build_per_die_memory_bars(
    breakdown: dict, hbm_cap_gb: float, host_cap_gb: float | None = None,
) -> "go.Figure":
    """**Phase 7 视图 C(a)**: 每 die 显存峰值柱状图。

    每个 PP stage (die) 一组柱: HBM peak (蓝, 撞 cap 标红) + host peak (绿); HBM cap
    画横虚线。 一眼看 stage0(embed) / 末层(lm_head) 显存不均衡 + 哪个 die 撞 cap (OOM)。
    数据来自 simulator breakdown 的 `pp_die{s}_hbm_peak_gb` / `pp_die{s}_host_peak_gb`
    (Phase 5 per-die 显存仿真产出)。 纯数据 → 图, 可单测。
    """
    n = int(breakdown.get("pp_n_dies", 0))
    fig = go.Figure()
    if n <= 0:
        fig.add_annotation(text="无 per-die 显存数据 (需 PP 真实多 stage 仿真)",
                           showarrow=False, x=0.5, y=0.5, xref="paper", yref="paper")
        return fig
    stages = list(range(n))
    hbm = [float(breakdown.get(f"pp_die{s}_hbm_peak_gb", 0.0)) for s in stages]
    host = [float(breakdown.get(f"pp_die{s}_host_peak_gb", 0.0)) for s in stages]
    labels = [
        ("S0 (embed)" if s == 0 else f"S{n - 1} (lm_head)" if s == n - 1 else f"S{s}")
        for s in stages
    ]
    # 撞 HBM cap → 红 (per-die OOM 可见)
    hbm_colors = ["#d62728" if h > hbm_cap_gb + 1e-6 else "#1f77b4" for h in hbm]
    fig.add_trace(go.Bar(
        x=labels, y=hbm, name="HBM peak (GB)", marker_color=hbm_colors,
        text=[f"{h:.0f}" for h in hbm], textposition="outside",
    ))
    if any(h > 0 for h in host):
        fig.add_trace(go.Bar(
            x=labels, y=host, name="host DDR peak (GB)", marker_color="#2ca02c",
            text=[f"{h:.0f}" for h in host], textposition="outside",
        ))
    fig.add_hline(
        y=hbm_cap_gb, line=dict(color="#d62728", dash="dash"),
        annotation_text=f"HBM cap {hbm_cap_gb:.0f} GB", annotation_position="top right",
    )
    if host_cap_gb and any(h > 0 for h in host):
        fig.add_hline(
            y=host_cap_gb, line=dict(color="#2ca02c", dash="dot"),
            annotation_text=f"host cap {host_cap_gb:.0f} GB",
            annotation_position="bottom right",
        )
    fig.update_layout(
        barmode="group", height=320, yaxis_title="GB",
        xaxis_title="PP stage (die)", legend=dict(orientation="h"),
        margin=dict(l=10, r=10, t=30, b=10),
    )
    return fig


def _build_per_die_memory_lanes(
    per_die_history: dict, hbm_cap_gb: float, *, max_points: int = 600,
) -> "go.Figure":
    """**Phase 7 视图 C(b)**: 每 die HBM 占用**时序**叠线图。

    每个 PP stage(die) 一条 HBM 占用随时间曲线 (step line) + HBM cap 横虚线; 一眼看
    各 die 显存随流水起落 + 谁先撞 cap。 数据来自 Phase 5 `result.per_die_memory_history`
    (stage → [(t, gpu_bytes, host_bytes)])。 大序列 (~万级 sample) 按 stride 降采样到
    ~max_points 点防 plotly 卡。 纯数据 → 图, 可单测。
    """
    fig = go.Figure()
    if not per_die_history:
        fig.add_annotation(text="无 per-die 显存时序 (需 PP 真实多 stage 仿真)",
                           showarrow=False, x=0.5, y=0.5, xref="paper", yref="paper")
        return fig
    for s in sorted(per_die_history):
        samples = sorted(per_die_history[s], key=lambda r: r[0])  # 按 t 排
        if not samples:
            continue
        stride = max(1, len(samples) // max(1, max_points))
        sub = samples[::stride]
        if sub[-1] is not samples[-1]:
            sub.append(samples[-1])
        ts = [r[0] * 1e3 for r in sub]
        gs = [r[1] / 1e9 for r in sub]
        fig.add_trace(go.Scatter(
            x=ts, y=gs, mode="lines", name=f"die{s} HBM",
            line=dict(width=1.5, shape="hv"),
        ))
    fig.add_hline(
        y=hbm_cap_gb, line=dict(color="#d62728", dash="dash"),
        annotation_text=f"HBM cap {hbm_cap_gb:.0f} GB", annotation_position="top right",
    )
    fig.update_layout(
        height=320, xaxis_title="时间 (ms)", yaxis_title="HBM 占用 (GB)",
        legend=dict(orientation="h"), margin=dict(l=10, r=10, t=30, b=10),
    )
    return fig


def _build_per_die_memory_timeseries(
    samples: list, hbm_cap_gb: float, host_cap_gb: float | None = None,
    stage_label: str = "",
) -> "go.Figure":
    """**Phase 7 视图 C(b)**: 单个 die 的 HBM + host DDR 占用**随时间**曲线。

    samples = list of (t, gpu_bytes, host_bytes) (来自 SimulationResult
    .per_die_memory_history[stage], Phase 7 C(b) per-die 显存时序); step-plot HBM(蓝)
    + host(绿) GB over ms, HBM cap 横线。 看该 die 在 warmup/steady/cooldown 各阶段
    显存怎么涨落 (fwd 攒 activation → bwd 释放, offload d2h/h2d)。
    """
    fig = go.Figure()
    if not samples:
        fig.add_annotation(text="该 die 无显存时序 (需 PP 真实多 stage 仿真)",
                           showarrow=False, x=0.5, y=0.5, xref="paper", yref="paper")
        return fig
    ts = [s[0] * 1e3 for s in samples]          # ms
    gpu = [s[1] / 1e9 for s in samples]         # GB
    host = [s[2] / 1e9 for s in samples]
    fig.add_trace(go.Scatter(
        x=ts, y=gpu, mode="lines", name="HBM (GB)", line=dict(color="#1f77b4", shape="hv"),
        fill="tozeroy", fillcolor="rgba(31,119,180,0.15)",
    ))
    if any(h > 0 for h in host):
        fig.add_trace(go.Scatter(
            x=ts, y=host, mode="lines", name="host DDR (GB)",
            line=dict(color="#2ca02c", shape="hv"),
        ))
    fig.add_hline(
        y=hbm_cap_gb, line=dict(color="#d62728", dash="dash"),
        annotation_text=f"HBM cap {hbm_cap_gb:.0f} GB", annotation_position="top right",
    )
    fig.update_layout(
        height=300, xaxis_title="时间 (ms)", yaxis_title="GB",
        title=f"{stage_label} 显存时序" if stage_label else "显存时序",
        legend=dict(orientation="h"), margin=dict(l=10, r=10, t=40, b=10),
    )
    return fig


def _range_str(values: list[int], prefix: str = "") -> str:
    """`[3, 3, 4]` → 'prefix3-prefix4'; `[5]` → 'prefix5'; `[]` → '-'."""
    if not values:
        return "-"
    lo, hi = min(values), max(values)
    if lo == hi:
        return f"{prefix}{lo}"
    return f"{prefix}{lo}-{prefix}{hi}"


# ─── BW / MFU / MBU 计算 (hover tooltip 用) ──────────────────────────────
# 用 NCCL-tests 的 algo_bw / bus_bw 约定：
#   algo_bw = useful_bytes / time            (应用层吞吐, per rank)
#   bus_bw  = algo_bw × correction_factor    (物理 wire 上流量)
# 不同集合算法 correction_factor 不同 (ring AllReduce 是 2(N-1)/N, 因为
# 每 rank 物理上要发 ~2P 字节给 ring 各 hop)。
_BUS_BW_FACTORS: dict[str, tuple[str, str]] = {
    # op_class → (factor_formula, algo_name); factor 跟 n_ranks 联动
    "allreduce":     ("2*(N-1)/N", "ring allreduce"),
    "allgather":     ("(N-1)/N",   "allgather"),
    "reducescatter": ("(N-1)/N",   "reducescatter"),
    "alltoall":      ("(N-1)/N",   "alltoall"),
    "broadcast":     ("1",         "broadcast"),
    "p2p":           ("1",         "p2p"),
}


def _bus_bw_factor(op_class: str, n_ranks: int) -> tuple[float, str]:
    """返回 (factor, human-readable algorithm name)."""
    if n_ranks <= 1:
        return 1.0, op_class
    formula, algo = _BUS_BW_FACTORS.get(op_class, ("1", op_class))
    if formula == "2*(N-1)/N":
        return 2.0 * (n_ranks - 1) / n_ranks, algo
    if formula == "(N-1)/N":
        return (n_ranks - 1) / n_ranks, algo
    return 1.0, algo


def _peak_compute_per_die(stream: str, dtype: str, gpu_specs) -> float:
    """单 die 峰值 FLOPS (bytes/sec is wrong unit — return FLOPS).

    - tensorcore / flash_attn: cube peak (fp16_tflops 或 fp8_tflops 看 dtype)
    - vector: vector peak (bf16_vector_tflops 优先, 否则 fp32_tflops)
    返回 FLOPS (= TFLOPS × 1e12)。
    """
    dtype_lc = (dtype or "bf16").lower()
    if stream in ("tensorcore", "flash_attn"):
        if dtype_lc == "fp8" and getattr(gpu_specs, "fp8_tflops", None):
            return float(gpu_specs.fp8_tflops) * 1e12
        return float(gpu_specs.fp16_tflops or 0) * 1e12
    if stream == "vector":
        # Ascend 上 fp32_tflops 实际记录是 BF16 vector peak (历史命名 bug)；
        # 若有专门的 bf16_vector_tflops 字段优先用
        bf16_vec = getattr(gpu_specs, "bf16_vector_tflops", None)
        if bf16_vec:
            return float(bf16_vec) * 1e12
        return float(gpu_specs.fp32_tflops or 0) * 1e12
    return float(gpu_specs.fp16_tflops or 0) * 1e12


def _compute_metrics_hover(e, cluster) -> str:
    """生成 compute event 的 MFU / MBU hover 行。

    v2 simulator 把 flops/bytes 字段乘了 v2_outer_scale (= pp × nmb)，
    展示 per-event 值要除回。Event 时长 (e.end - e.start) 本身就是
    per-event (inner DAG 单 stage 单 mb 时长)，不需要还原。

    GPUSpec 单位: fp16_tflops / fp8_tflops 是 TFLOPS (×1e12 转 FLOPS);
    memory_bandwidth 已经是 bytes/sec (无需乘 1e9)。
    """
    if cluster is None:
        return ""
    scale = float(e.extras.get("v2_outer_scale", 1.0)) or 1.0
    dur = max(e.end - e.start, 1e-12)

    flops_per_event = float(e.flops_useful) / scale
    bytes_per_event = float(e.mem_bytes) / scale

    specs = cluster.nodes[0].gpu_specs
    dtype = str(e.extras.get("dtype", "bf16"))

    peak_flops = _peak_compute_per_die(e.stream, dtype, specs)
    # HBM BW: GPUSpec.memory_bandwidth 已经是 bytes/sec (e.g. 4e12 = 4 TB/s)
    peak_bw = float(getattr(specs, "memory_bandwidth", 0) or 0)

    mfu = (flops_per_event / dur / peak_flops * 100.0) if peak_flops > 0 else 0.0
    mbu = (bytes_per_event / dur / peak_bw * 100.0) if peak_bw > 0 else 0.0

    return (
        f"<br>FLOPs/event: {flops_per_event/1e9:.2f}G  "
        f"mem/event: {bytes_per_event/1e6:.1f}MB  dtype: {dtype}"
        f"<br>MFU: {mfu:.1f}%  MBU: {mbu:.1f}%"
        f"  (peak {peak_flops/1e12:.0f}TF / {peak_bw/1e9:.0f}GB/s per die)"
    )


def _comm_bandwidth_hover(e, cluster) -> str:
    """生成 comm event 的 algo BW (un-contended) + wall BW (with contention)
    hover 行 (D20 2026-05)。

    分两层:
    - **algo BW**: M / nominal_dur — 单 op 独占链路的算法层效率
      (受 ring (N-1)/N + α latency × hop 限制)
    - **wall BW**: M / (e.end - e.start) — 实测 wall 吞吐, 含 NIC contention
      stretch (多 op 并发 fair share 让 wall_dur > nominal_dur)
    - **stretch factor** = wall_dur / nominal_dur

    Cluster.tiers() 每个 NetworkTier.bandwidth 已经是 bytes/sec
    (e.g. 200e9 = 200 GB/s)，不需要再乘 1e9。
    """
    if cluster is None:
        return ""
    scale = float(e.extras.get("v2_outer_scale", 1.0)) or 1.0
    wall_dur = max(e.end - e.start, 1e-12)
    # **D20**: nominal_dur 在 v1 path 走 'nominal_dur', v2 contention path
    # 走 'v2_nominal_duration' (run_dag_with_contention 写入)。 两者都查。
    nominal_dur = float(
        e.extras.get("nominal_dur")
        or e.extras.get("v2_nominal_duration")
        or 0.0
    ) or wall_dur

    bytes_per_event = float(e.mem_bytes) / scale
    n_ranks = int(e.extras.get("n_ranks", 1) or 1)

    # **D20**: algo BW (nominal_dur) vs wall BW (actual e.end - e.start)
    algo_bw_nominal = bytes_per_event / nominal_dur     # 算法层 (un-contended)
    algo_bw_wall = bytes_per_event / wall_dur           # 实测 (with contention)
    factor, algo_name = _bus_bw_factor(e.op_class, n_ranks)
    bus_bw_nominal = algo_bw_nominal * factor
    bus_bw_wall = algo_bw_wall * factor
    stretch = wall_dur / nominal_dur if nominal_dur > 0 else 1.0

    tier_name = (
        e.extras.get("v2_resolved_scope")
        or e.extras.get("scope")
        or e.extras.get("tier")
        or "?"
    )
    # **M 修 (2026-05)**: tooltip 同时显示 tier nominal peak (marketing, 用户熟悉)
    # 跟 effective peak (= nominal × bw_utilization, simulator 内部用此算 dur)。
    #
    # **BB 修 (2026-05)**: bus 利用率公式从 bus_bw/effective 改回 bus_bw/nominal,
    # 跟 timeline lane util 口径统一 (用户要求: 互联带宽使用率 = 物理带宽使用量 /
    # 物理带宽规格)。 nominal_bw 是 spec 上的 marketing peak (e.g. RoCE 50 GB/s),
    # bw_utilization=0.7 反映 protocol overhead, 不计入分母让用户看到 "spec 没满"
    # 的真实视角。 单 tier flat ring AR 在 effective 上能跑到 100%, 在 nominal
    # 上只能到 70% (= bw_utilization), 用户更直观地看到 "还差 30% spec 没用到"。
    tier_bw_nominal = 0.0     # nominal peak (marketing, spec)
    tier_bw_effective = 0.0   # achievable (= nominal × bw_utilization)
    try:
        for t in cluster.tiers():
            if t.name == tier_name:
                tier_bw_nominal = float(t.bandwidth)
                tier_bw_effective = float(t.effective_bandwidth)
                break
    except Exception:  # noqa: BLE001
        pass

    # **M 修**: 检测 hier algorithm + bucket pipelining 标识
    is_hier = (
        e.node_type == "comm"
        and e.extras.get("v2_disable_hier") is False   # explicit False (hier 启用)
    )
    is_bucket = bool(e.extras.get("v2_bucket_split"))

    out = (
        f"<br>bytes/event: {bytes_per_event/1e6:.1f}MB  "
        f"n_ranks: {n_ranks}  dim: {e.extras.get('dim', '-')}"
    )
    # **M 修**: hier / bucket 标识 → 让用户理解为什么 algo_BW / bus_BW 可能 > single tier peak
    tags: list[str] = []
    if is_hier:
        tags.append("hier alg (intra+inter cooperative)")
    if is_bucket:
        bi = e.extras.get("bucket_idx", "?")
        bc = e.extras.get("bucket_count", "?")
        tags.append(f"bucket {bi}/{bc} (pipelined, dur=total/N 平均)")
    if tags:
        out += f"<br><i>{' · '.join(tags)}</i>"

    # **D20**: 显两层 BW
    if stretch > 1.02:   # 有明显 stretch — 分开显
        out += (
            f"<br><b>algo BW (un-contended)</b>: {algo_bw_nominal/1e9:.2f} GB/s  "
            f"bus: {bus_bw_nominal/1e9:.2f} GB/s  (×{factor:.3f}, {algo_name})"
            f"<br><b>wall BW (with contention)</b>: {algo_bw_wall/1e9:.2f} GB/s  "
            f"bus: {bus_bw_wall/1e9:.2f} GB/s"
            f"<br>contention stretch: ×{stretch:.2f}  "
            f"(nominal {nominal_dur*1e3:.3f} → wall {wall_dur*1e3:.3f} ms)"
        )
    else:                # 无 stretch — 单行显 (算法 = wall)
        out += (
            f"<br>algo BW: {algo_bw_wall/1e9:.2f} GB/s  "
            f"bus BW: {bus_bw_wall/1e9:.2f} GB/s  (×{factor:.3f}, {algo_name})"
        )
    if tier_bw_nominal > 0:
        # **BB 修 (2026-05)**: 双 peak 显示 (nominal/effective) + bus 利用率改用 nominal
        # (= 物理带宽规格)。 跟 timeline lane util 同口径。
        bus_pct_wall = (
            bus_bw_wall / tier_bw_nominal * 100.0
            if tier_bw_nominal > 0 else 0.0
        )
        peak_str = (
            f"tier `{tier_name}` peak: {tier_bw_nominal/1e9:.0f}/"
            f"{tier_bw_effective/1e9:.0f} GB/s (nominal/effective)"
        )
        if stretch > 1.02:
            bus_pct_nominal = (
                bus_bw_nominal / tier_bw_nominal * 100.0
                if tier_bw_nominal > 0 else 0.0
            )
            out += (
                f"<br>{peak_str}"
                f"  bus 利用率 (vs nominal spec): algo {bus_pct_nominal:.1f}% / "
                f"wall {bus_pct_wall:.1f}%"
            )
        else:
            out += (
                f"<br>{peak_str}"
                f"  bus 利用率 (vs nominal spec): {bus_pct_wall:.1f}%"
            )
        # **M 修**: bus 利用率 > 100% 时加 explanation, 让 user 知道是 hier / bucket
        # 算法导致 (物理正常), 不是 simulator bug。
        if bus_pct_wall > 100.0:
            if is_hier:
                out += (
                    f"<br><i>注: bus 利用率 > 100% — hier algorithm 用 intra+inter "
                    f"多 link 协同, single-tier peak 不反映物理上限</i>"
                )
            elif is_bucket:
                out += (
                    f"<br><i>注: bus 利用率 > 100% — bucket pipelining 让 single bucket "
                    f"dur 是总时长平均 (不是单 bucket NCCL ring 实际 dur)</i>"
                )
            else:
                out += (
                    f"<br><i>注: bus 利用率 > 100% — 检查 cluster spec "
                    f"`bw_utilization` 是否过保守</i>"
                )
    return out


def _aggregate_key(e) -> tuple:
    """聚合 group key: 同 key 的连续 events 合并展示。

    base = (stream, op_class, phase)
    **D7 (2026-05)**: 对 domino_ep chunk node 加 `domino_chunk` extras 进 key,
    让不同 chunk 的 a2a/expert **独立显示** (用户反馈: 当前合并成 "alltoall×8"
    一个大 bar, 看不出 chunk pipeline 时序)。 同 chunk_idx 跨 layer 仍合并
    (visual 简洁), 不同 chunk_idx 不合并。

    注: domino_chunk 可能是 int (chunk 化 op) 或 None (非 chunk op), 用 -1
    sentinel 让 sort 时 (int, int) 可比, 不抛 TypeError。
    """
    domino_chunk = (e.extras or {}).get("domino_chunk")
    if domino_chunk is None:
        domino_chunk = -1   # sentinel: 非 chunk op (所有这种 op 同 group)
    return (e.stream, e.op_class, e.phase, domino_chunk)


def _assign_comm_sublanes(
    timeline: list, *, streams_to_split: tuple[str, ...] = ("comm",),
) -> tuple[dict[int, int], int]:
    """**D19 (2026-05)**: 给 streams_to_split 内的并发 events 分 sub-lane。

    用 sweep-line 算法: 按 start 排序遍历; 维护当前 active set; 新 event 入场
    时取 active set 里**最低未被占用** sub_idx。 退场 (end) 时该 sub_idx 释放。

    返回 `(event_id_to_sub_idx, max_sublanes)`:
      - event_id_to_sub_idx: dict id(e) → sub_lane_idx ∈ [0, max_sublanes)
      - max_sublanes: 最多同时并发的 events 数 (≥1)

    非 streams_to_split 的 events 不参与, id(e) 不在返回 dict 里 (调用方按
    `result.get(id(e), 0)` 默认 0)。

    **用途**: comm lane 多个 parallel a2a/AR/AG 当前 y 都一样 → 视觉重叠成一块,
    用户分不清。 给每个 concurrent event 加 sub_idx 让 _build_gantt 用
    y_offset 错开渲染, 视觉可分。
    """
    result: dict[int, int] = {}
    max_sublanes = 1
    # 按 stream 分组, 各自独立 sweep (不同 stream 互不重叠语义)
    by_stream: dict[str, list] = defaultdict(list)
    for e in timeline:
        if e.stream in streams_to_split:
            by_stream[e.stream].append(e)
    for stream, evts in by_stream.items():
        evts.sort(key=lambda e: e.start)
        active: list[tuple[float, int]] = []   # (end_time, sub_idx)
        for e in evts:
            # 退场已 finished 的 events
            active = [(end, idx) for end, idx in active if end > e.start + 1e-12]
            used = {idx for _, idx in active}
            sub_idx = 0
            while sub_idx in used:
                sub_idx += 1
            result[id(e)] = sub_idx
            active.append((e.end, sub_idx))
            if sub_idx + 1 > max_sublanes:
                max_sublanes = sub_idx + 1
    return result, max_sublanes


def _aggregate_consecutive(timeline: list, key=_aggregate_key):
    """**D18 (2026-05)**: 用户要求每个 op 独立显示 — 不再合并相邻同 key event。

    **历史**: 旧版按 `(stream, op_class, phase, domino_chunk)` key 合并相邻
    events 成 `op_class × N` 块, 跨 layer 大块覆盖很长时间, 用户无法看到单 op
    时序 (截图: `allgather × 61` 跨 L0-L60 一个 258ms 大块)。 D18 完全去
    aggregation, 每 op 独立成 trace, 用户能看每层的具体调度。

    保留 `_member_names` 字段 ([e.name]) 给下游 hover 代码兼容 (现 code 在
    `_build_gantt` / `_event_hover` 路径 reference 这个 key)。

    **性能**: trace 数 N 从 ~100 (聚合后) → 3000+ (per op)。 plotly SVG 渲染
    首屏 1-2s 可接受 (用户已 acknowledge)。 极端 case (>10K op) 后续切 webgl。

    参数 `key` 保留 backward compat (老调用方传 key 不再生效, 但不报错)。
    """
    out = []
    for e in timeline:
        out.append(type(e)(
            name=e.name, phase=e.phase, op_class=e.op_class,
            node_type=e.node_type, stream=e.stream,
            start=e.start, end=e.end,
            flops_useful=e.flops_useful, flops_hw=e.flops_hw,
            mem_bytes=e.mem_bytes,
            extras={**dict(e.extras), "_member_names": [e.name]},
        ))
    return out


def _filter_to_stage(timeline: list, stage_idx: int) -> list:
    """只保留 extras['stage_idx'] == stage_idx 的事件 + Other 系统事件."""
    out = []
    for e in timeline:
        if e.stream == "other":
            out.append(e)
            continue
        s = e.extras.get("stage_idx", None)
        if s == stage_idx:
            out.append(e)
    return out


def _build_other_for_stage(
    result, stage_idx: int, pp: int,
    t_stage_fwd: float, t_stage_bwd: float, schedule: str,
) -> list:
    """生成"单 stage 视角"下的 Other 事件 — 把 PP 暖机/收尾/中间气泡分别
    画出来，再叠加 straggler / HBM / 优化器步等系统时间。

    返回 TimelineEntry 列表（all stage_idx 已设置好）。
    """
    from llmperf.core.sim_result import TimelineEntry

    out = []
    if pp <= 1:
        # 单 stage 时只有 straggler/HBM 在末尾
        cursor = result.iter_time_p50 - max(
            result.breakdown.get("straggler", 0),
            0,
        ) - result.breakdown.get("hbm_contention", 0)
    else:
        # PP 暖机：stage s 在前 s 个 fwd 时段是 idle（等上游送来）
        warmup_dur = stage_idx * t_stage_fwd
        if warmup_dur > 0:
            out.append(TimelineEntry(
                name=f"PP 暖机 (stage {stage_idx} 等上游 {stage_idx} 个 fwd)",
                phase="other", op_class="other", node_type="compute",
                stream="other", start=0.0, end=warmup_dur,
                flops_useful=0.0, flops_hw=0.0, mem_bytes=0.0,
                extras={"stage_idx": stage_idx, "reason": "pp_warmup"},
            ))
        # PP 收尾：stage s 最后 (pp-1-s) 个 bwd 是空闲（等下游送 grad）
        cooldown_dur = (pp - 1 - stage_idx) * t_stage_bwd
        if cooldown_dur > 0:
            cd_start = result.iter_time_p50 - cooldown_dur \
                - result.breakdown.get("straggler", 0) \
                - result.breakdown.get("hbm_contention", 0)
            cd_start = max(cd_start, 0.0)
            out.append(TimelineEntry(
                name=f"PP 收尾 (stage {stage_idx} 等下游 grad，{pp-1-stage_idx} 个 bwd)",
                phase="other", op_class="other", node_type="compute",
                stream="other", start=cd_start, end=cd_start + cooldown_dur,
                flops_useful=0.0, flops_hw=0.0, mem_bytes=0.0,
                extras={"stage_idx": stage_idx, "reason": "pp_cooldown"},
            ))

    # Straggler tax + HBM contention 都堆到末尾（无具体时间点）
    cursor = result.iter_time_p50 - result.breakdown.get("hbm_contention", 0) \
        - result.breakdown.get("straggler", 0)
    cursor = max(cursor, 0.0)
    straggler = result.breakdown.get("straggler", 0.0)
    hbm = result.breakdown.get("hbm_contention", 0.0)
    if straggler > 0:
        out.append(TimelineEntry(
            name="慢卡 / 集群同步开销 (straggler tax)",
            phase="other", op_class="other", node_type="compute",
            stream="other", start=cursor, end=cursor + straggler,
            flops_useful=0.0, flops_hw=0.0, mem_bytes=0.0,
            extras={"stage_idx": stage_idx, "reason": "straggler"},
        ))
        cursor += straggler
    if hbm > 0:
        out.append(TimelineEntry(
            name="HBM 带宽争抢 (compute 与 comm 同时跑)",
            phase="other", op_class="other", node_type="compute",
            stream="other", start=cursor, end=cursor + hbm,
            flops_useful=0.0, flops_hw=0.0, mem_bytes=0.0,
            extras={"stage_idx": stage_idx, "reason": "hbm_contention"},
        ))
    return out


# Comm sub-class palette。ZeRO-2/3 同语义共用一套颜色（zero_ag / zero_rs），
# 即使 ZeRO-2 是 iter-end 一次性 + ZeRO-3 是 per-layer 持续；颜色不区分版本，
# 让用户看 lane 就知道在做什么操作（AG 蓝、RS 绿、AR 红、a2a 橙、p2p 紫）。
_COMM_COLOR = {
    "dp_grad_ar": "#C62828",       # red — DP grad AR (ZeRO-1 / HSDP)
    "tp_ar": "#AD1457",            # pink — TP AR
    "ep_a2a": "#FF6F00",           # orange — EP all-to-all
    "pp_p2p": "#6A1B9A",           # purple — PP p2p
    "zero3_ag": "#00838F",         # cyan — ZeRO AllGather (Z2/Z3 params)
    "zero3_rs": "#558B2F",         # green — ZeRO ReduceScatter (Z2/Z3 grads)
    "other_comm": "#757575",
}


def _comm_subclass(e) -> str:
    """决定 comm event 在 iter-level Gantt 里画哪种颜色（跟 per-layer
    `comm_subrow` 同一套语义）。"""
    extras = e.extras or {}
    # ZeRO-3 per-layer prefetch / shard
    if extras.get("zero3"):
        if e.op_class == "allgather":
            return "zero3_ag"
        if e.op_class == "reducescatter":
            return "zero3_rs"
    # ZeRO-2 iter-end RS (dp_grad_reducescatter) / AG (dp_param_allgather)
    # 这两个事件 op_class 标 "allreduce"（共用 hier_AR 算法），但语义是 RS/AG，
    # 走对应颜色而不是 TP-AR。
    if extras.get("zero2_grad"):
        return "zero3_rs"
    if extras.get("zero2_param"):
        return "zero3_ag"
    # ZeRO-1 / HSDP cross-group iter-end AR
    if "dp_grad_allreduce" in e.name or extras.get("hsdp_xgroup"):
        return "dp_grad_ar"
    if e.op_class == "allreduce":
        return "tp_ar"
    if e.op_class == "alltoall":
        return "ep_a2a"
    if e.op_class == "p2p":
        return "pp_p2p"
    return "other_comm"


def _color_for(e, color_mode: str) -> str:
    """按 color_mode 决定事件颜色."""
    if e.stream == "other":
        return _LANE_COLOR.get("other", "#757575")
    if e.stream == "comm":
        # Comm 事件按 sub-class 上色（不论 color_mode）
        return _COMM_COLOR.get(_comm_subclass(e), _LANE_COLOR["comm"])
    if e.stream == "copy":
        # H2D / D2H 用泳道色（琥珀），不参与 layer-palette 着色 ——
        # 这是 PCIe 系统事件，所有 layer 共用同一种行为
        return _LANE_COLOR["copy"]
    if color_mode == "lane" or e.phase in _NON_LAYER_PHASES:
        return _LANE_COLOR.get(e.stream, "#999")
    layer = _layer_idx_from_name(e.name)
    if layer is None:
        return _LANE_COLOR.get(e.stream, "#999")
    return _LAYER_PALETTE[layer % len(_LAYER_PALETTE)]


def _build_gantt(
    timeline: list, t_max_ms: float | None,
    color_mode: str = "lane", title_suffix: str = "",
    cluster=None,
    util_history: list | None = None,
) -> go.Figure:
    """按 6 stream 泳道 + 动态 util 泳道 画水平条形图。color_mode = 'lane' | 'layer'.

    Comm 事件采用 "ghost + tail" 双层渲染：
    - 淡色 ghost bar：完整 nominal_dur，opacity 0.20，表示 a2a / AR 的"原始
      时长"（包括被 compute 掩盖的部分）。
    - 实色 tail bar：宽 exposed_dur，靠右对齐到 end，表示真正暴露在关键路径
      上的开销。
    用户既能看到 a2a "应该花多久"（ghost），又能看到 "实际拖慢了多少"（tail）。

    **B 三修(2026-05)**: `util_history` 非空时在 stream lane 下追加 utilization
    Heatmap 行(HBM/PCIe/Cube/Vector/FA/tier_link:*),颜色按 util% 编码。
    `_build_lane_order` 自动跳过全程 0% 的 lane,避免视觉拥挤。
    """
    fig = go.Figure()
    # B 三修: 动态 lane 顺序 = stream(固定 6) + util(动态, 非空 util_history 时)
    # **D15 (2026-05)**: 传 cluster 让 tier_link 行始终一行 per cluster.tiers()
    lane_order = _build_lane_order(util_history, cluster=cluster)
    lane_y = {ln: i for i, ln in enumerate(lane_order)}

    # **D19 (2026-05)**: comm lane 多 op 并发时分 sub-lane 错开 (sweep-line),
    # 避免重叠成一个视觉大块。 返回 dict id(e) → sub_idx + max_sublanes 数。
    # 非 comm event 不分 sub-lane (id 不在 dict, sub_idx 默认 0)。
    sub_idx_map, max_comm_sublanes = _assign_comm_sublanes(
        timeline, streams_to_split=("comm", "copy"),
    )
    # 每 sub-lane 在 lane 内分配的 height: lane 整体 width=0.8 (现状),
    # max_sublanes=1 → 单 sub width=0.8; max=4 → 各 sub width=0.2 错开
    sub_width = 0.8 / max(max_comm_sublanes, 1)

    def _y_for(e):
        """compute event final y = base lane_y + sub_idx 偏移。"""
        base = lane_y.get(e.stream, 0)
        if e.stream not in ("comm", "copy"):
            return base
        sub = sub_idx_map.get(id(e), 0)
        # 把 max_sublanes 行均匀分布在 [base-0.4, base+0.4] 范围内
        # sub 0 在最上 (base + 0.4 - sub_width/2), sub N-1 在最下
        offset = 0.4 - sub_width / 2 - sub * sub_width
        return base + offset

    # 用统一的 _color_for 路径（comm 事件总按 sub-class 上色，无视模式）
    groups: dict[tuple[str, str], list] = defaultdict(list)
    for e in timeline:
        if t_max_ms is not None and e.start * 1e3 > t_max_ms:
            continue
        groups[(_color_for(e, color_mode), e.phase)].append(e)

    for (color, phase), evts in groups.items():
        if not evts:
            continue
        # 同色同 phase 内按 start 排序，让同组事件按时序渲染（修 Z-order）
        evts.sort(key=lambda e: e.start)
        bases = [e.start * 1e3 for e in evts]
        widths = [(e.end - e.start) * 1e3 for e in evts]
        # **D19**: y = lane_y + sub_idx 偏移 (comm/copy 多 op 并发错开)
        ys = [_y_for(e) for e in evts]
        # **D19**: per-event bar 宽度 (comm/copy 用 sub_width 错开, 其它仍 0.8)
        bar_widths = [
            sub_width if e.stream in ("comm", "copy") else 0.8
            for e in evts
        ]
        hover = []
        for e in evts:
            # 聚合事件：title 用 op×N，下面加 "包含" 行展开具体 op。
            # 单事件：直接用完整 name（聚合管线给所有事件套了 op×1，所以
            # 这里用 _member_names[0] 才能看到 mb/stage/L/具体op 路径）。
            member_names = e.extras.get("_member_names")
            if member_names and len(member_names) >= 1:
                title_name = (member_names[0] if len(member_names) == 1
                              else e.name)
            else:
                title_name = e.name

            # layer / stage / mb 范围 (从 _member_names 或 single name 解析；
            # 聚合事件 extras 只保留 first event 的 stage_idx/mb_idx，所以需要
            # 从 member_names 反查整个范围才能给出准确 hover)
            names_for_parse = member_names if member_names else [e.name]
            layers = [
                ll for ll in (_layer_idx_from_name(n) for n in names_for_parse)
                if ll is not None
            ]
            stages = [
                ss for ss in (_stage_idx_from_name(n) for n in names_for_parse)
                if ss is not None
            ]
            mbs = [
                mm for mm in (_mb_idx_from_name(n) for n in names_for_parse)
                if mm is not None
            ]
            # extras 兜底 (member_names 都解析不出来时, 用 extras 的 first event 值)
            stage_str = (
                _range_str(stages) if stages
                else str(e.extras.get("stage_idx", "-"))
            )
            mb_str = (
                _range_str(mbs) if mbs
                else str(e.extras.get("mb_idx", "-"))
            )
            layer_str = _range_str(layers, prefix="L")

            base_hover = (
                f"<b>{title_name[:80]}</b><br>"
                f"op: {e.op_class}<br>"
                f"phase: {e.phase}<br>"
                f"layer: {layer_str}<br>"
                f"stage: {stage_str}<br>"
                f"mb: {mb_str}<br>"
                f"start: {e.start*1e3:.3f} ms  dur: {(e.end-e.start)*1e3:.3f} ms"
            )
            # 聚合事件：列出具体 op 名（前 3 个 + 末 1 个）
            if member_names and len(member_names) > 1:
                short = [n.split("/")[-1] for n in member_names]
                if len(short) <= 3:
                    op_list = ", ".join(short)
                else:
                    op_list = f"{short[0]}, {short[1]}, ..., {short[-1]}"
                base_hover += f"<br>包含 {len(short)} 个 op: {op_list}"

            # v1 simulator 有 nominal_dur / exposed_dur, v2 没有 (改用 HBM
            # contention model); 两种都画 ghost, 这里 hover 行根据存在性区分。
            has_v1_overlap_extras = (
                e.stream in ("comm", "copy")
                and "nominal_dur" in e.extras
                and "exposed_dur" in e.extras
            )
            if has_v1_overlap_extras:
                nom = e.extras["nominal_dur"] * 1e3
                exp = e.extras["exposed_dur"] * 1e3
                ovl = e.extras.get("overlap_factor", 0.0) * 100
                base_hover += (
                    f"<br>nominal: {nom:.3f} ms"
                    f"<br>overlap: {ovl:.0f}% hidden by compute"
                    f"<br>exposed: {exp:.3f} ms (on critical path)"
                )
            # Comm: 加 算法/物理 BW + tier 利用率
            if e.stream == "comm":
                base_hover += _comm_bandwidth_hover(e, cluster)
            # Compute (tc / fa / vec): 加 MFU + MBU + peak 参考
            elif e.stream in ("tensorcore", "flash_attn", "vector"):
                base_hover += _compute_metrics_hover(e, cluster)
            elif e.stream == "copy":
                # H2D/D2H: 加 PCIe BW 估计 (简化版, 无 collective factor)
                scale = float(e.extras.get("v2_outer_scale", 1.0)) or 1.0
                dur = max(e.end - e.start, 1e-12)
                bytes_per_event = float(e.mem_bytes) / scale
                base_hover += (
                    f"<br>bytes/event: {bytes_per_event/1e6:.1f}MB  "
                    f"PCIe BW: {bytes_per_event/dur/1e9:.2f} GB/s"
                )
            else:
                base_hover += f"<br>FLOPs: {e.flops_useful/1e9:.2f}G"
            hover.append(base_hover)
        fig.add_trace(go.Bar(
            x=widths, base=bases, y=ys,
            orientation="h",
            marker=dict(
                color=color,
                opacity=_PHASE_OPACITY.get(phase, 0.8),
                # **D19**: 细边框, 让 hover 时算子框可见 (用户能区分单 op 边界);
                # 浅灰 #888 适配各 phase 颜色, width=0.5 极细不抢主色
                line=dict(width=0.5, color="rgba(60,60,60,0.5)"),
            ),
            name=f"{phase}",
            hovertext=hover, hoverinfo="text",
            # **D19**: per-event width 数组 (comm/copy sub-lane 错开,其它 0.8)
            width=bar_widths,
            # **D19**: hover 时高亮 — plotly 自动给 hover 的 bar 加 outline +
            # 其它 bar 半透明, 用户能清楚看到当前 hover 哪个 op
            hoverlabel=dict(
                bgcolor="white", bordercolor=color,
                font=dict(family="Monospace, monospace", size=11),
            ),
            showlegend=False,
        ))

    # ── 第二遍：给 comm 事件叠一条淡色 ghost ──────────────────────────
    # 方向规则（两类 comm 物理上重叠的对象不一样，ghost 朝向也不一样）：
    #
    # **未来重叠** (a2a / TP-AR / ZeRO-3 AG/RS / PP-p2p)：
    #   ghost = [start, start + nominal] —— 向右扩，覆盖未来的 compute。
    #   这些 comm 物理上跟接下来的 compute 并行（prefetch / 下游消费方等结果）。
    #
    # **过去重叠** (DP-grad-AR / ZeRO-1/2 grad sync / HSDP xgroup AR)：
    #   ghost = [end - nominal, end] —— 向左扩，盖回过去的 bwd 计算区。
    #   DDP 物理：bucket 在 bwd 过程中逐个 fire，AR 主要发生在 bwd 期间，
    #   仅 last bucket 残留到 bwd_end 之后暴露。Ghost 左扩才不会误导用户
    #   以为"ghost 延伸到 iter_end 之后那段 AR 没被计入"。
    #
    # 共同效果：实色 tail bar 是 exposed（关键路径），淡色 ghost 把"被掩盖"
    # 部分画在它实际并行的 compute 区域上方。当 nominal ≈ exposed 时跳过。
    ghost_traces: dict[str, list] = defaultdict(list)  # color -> events
    for e in timeline:
        if e.stream not in ("comm", "copy"):
            continue
        if "nominal_dur" not in e.extras or "exposed_dur" not in e.extras:
            continue
        nom = e.extras["nominal_dur"]
        exp = e.extras["exposed_dur"]
        if nom <= exp + 1e-9:
            continue   # 无 overlap，ghost 与实色重合，跳过
        if t_max_ms is not None and e.start * 1e3 > t_max_ms:
            continue
        ghost_traces[_color_for(e, color_mode)].append(e)
    def _is_post_compute_overlap(e) -> bool:
        """这类 comm event 物理上跟 **过去的** compute 重叠（DDP bucket 在 bwd
        过程中逐个发，AR 主要在 bwd 期间跑，不是 bwd 之后）。
        Ghost 应该向左延伸（盖回过去的 bwd 计算区），而不是向右扩到未来。
        覆盖的事件：ZeRO-1 dp_grad_allreduce、ZeRO-2 dp_grad_RS / dp_param_AG、
                  HSDP cross-group AR。
        """
        return (
            "dp_grad" in e.name or "dp_param" in e.name
            or bool(e.extras.get("hsdp_xgroup"))
        )

    for color, evts in ghost_traces.items():
        evts.sort(key=lambda e: e.start)
        # 默认 ghost = [start, start + nominal]（向右扩，覆盖未来的 compute）；
        # DP-grad-AR 系列改成 [end - nominal, end]（向左扩，覆盖过去的 bwd
        # compute）—— 这跟 DDP 的 bucket 流水物理一致：bucket 在 bwd 过程中
        # 逐个 fire，最后只剩 1 个 bucket 在 bwd_end 之后暴露。视觉上让 ghost
        # **不再**延伸到 iter_end 之后那段空白，避免用户误以为"这段 AR 没
        # 计入 iter time"。
        bases = []
        widths = [e.extras["nominal_dur"] * 1e3 for e in evts]
        for e in evts:
            nominal_ms = e.extras["nominal_dur"] * 1e3
            if _is_post_compute_overlap(e):
                bases.append(e.end * 1e3 - nominal_ms)  # 左对齐到 end
            else:
                bases.append(e.start * 1e3)             # 默认右扩
        ys = [lane_y.get(e.stream, 0) for e in evts]
        # 给 ghost 也加 hover，明示"这是 nominal 时长，N% 被 compute 掩盖"
        # —— 之前用 hoverinfo='skip' 用户移上去无任何提示，体验上像 bug。
        ghost_hover = []
        for e in evts:
            nom = e.extras["nominal_dur"] * 1e3
            exp = e.extras["exposed_dur"] * 1e3
            hidden = max(nom - exp, 0)
            hidden_pct = (hidden / nom * 100) if nom > 0 else 0
            member_names = e.extras.get("_member_names")
            title = (
                member_names[0] if member_names and len(member_names) == 1
                else e.name
            )
            ghost_hover.append(
                f"<b>{title}</b> (ghost — nominal 完整时长)<br>"
                f"op: {e.op_class}<br>"
                f"nominal: {nom:.3f} ms（如果没 compute 掩盖，会占这么长）<br>"
                f"exposed: {exp:.3f} ms（实际暴露在关键路径上的部分）<br>"
                f"hidden by compute: {hidden:.3f} ms ({hidden_pct:.0f}%)<br>"
                f"<i>移到右侧实色块看 exposed 部分的详细 hover</i>"
            )
        fig.add_trace(go.Bar(
            x=widths, base=bases, y=ys,
            orientation="h",
            marker=dict(color=color, opacity=0.20, line=dict(width=0)),
            name="comm_ghost",
            hovertext=ghost_hover,
            hoverinfo="text",
            width=0.7,     # 接近 solid 的 0.8，避免被压扁
            showlegend=False,
        ))

    # ─── B 三修微调: utilization 曲线 lane (util_history 非空时) ────────────
    # 每个 util lane 一条 plotly Scatter 阶梯曲线 (shape='hv'), 在该 lane 的 y 范围
    # 内振荡: y_baseline = y_idx - 0.42 (0% util), y_max = y_idx + 0.42 (100% util)。
    # 半透明 fill 到 baseline, 视觉上像「带阴影的曲线」 — 与 stream Bar(离散事件)
    # 风格区分。用户原 Heatmap 反馈"想要曲线表示"。
    util_lanes = [
        ln for ln in lane_order
        if ln.startswith("util_") or ln.startswith("tier_link:")
    ]
    if util_lanes and util_history:
        # 按 lane 类型上色 (HBM/PCIe Blues, Cube/Vector 用对应 stream 色, tier_link
        # 用橄榄绿统一)。改善多 lane 同蓝色单调的问题。
        _UTIL_LANE_LINE_COLOR = {
            # VV 修 (2026-05-27): HBM 容量用深紫 (跟 HBM 带宽深蓝拉开)
            "util_hbm_capacity": ("#4527A0", "rgba(69,39,160,0.25)"),
            # DDD 修 (2026-05-27): Host 内存用深棕 (跟 GPU HBM 色拉开, 表 host 性质)
            "util_host_mem":     ("#5D4037", "rgba(93,64,55,0.25)"),
            "util_hbm":    ("#0277BD", "rgba(2,119,189,0.25)"),     # 深蓝 + 浅蓝 fill
            "util_pcie":   ("#FF8F00", "rgba(255,143,0,0.25)"),     # 琥珀
            "util_cube":   ("#1565C0", "rgba(21,101,192,0.25)"),    # 与 cube stream 同
            "util_vector": ("#2E7D32", "rgba(46,125,50,0.25)"),     # 与 vector stream 同
        }
        _TIER_LINE_COLOR = ("#558B2F", "rgba(85,139,47,0.25)")       # tier_link 橄榄绿
        BAND_HALF = 0.42   # lane 内振荡上下半幅 (留 0.16 间隙避免邻 lane 重叠)
        for util_lane in util_lanes:
            res_key = (
                util_lane[len("util_"):] if util_lane.startswith("util_")
                else util_lane
            )
            y_idx = lane_y[util_lane]
            y_baseline = y_idx - BAND_HALF   # 0% 对应位置
            # **K 修 (2026-05)**: 把 utilization 数据拆成**多段独立 trace**, 每段
            # nonzero 一个 baseline+main pair, util=0 段完全不 add trace。 修复了
            # I 修法依赖 plotly None gap 的 fill 行为不可靠 bug (plotly fill='tonexty'
            # 跨 None 段连接到 baseline trace, 让用户看到 baseline shading 即使 main
            # curve 在 None 段不存在)。
            # 用户截图 case: 1690-1715ms 红框 cube util 前 7ms 全 0, 但 Cube 算力
            # lane 仍显示 baseline shading。 K 修后该段完全空白 (no trace)。
            #
            # 拆分逻辑: 遍历 util_history, 收集每段连续 nonzero entries 为一个 segment,
            # 遇到 util=0 entry 结束当前 segment 开新空 segment。 segments[i] =
            # (xs, ys, customdata)。 每段 add baseline trace (only this segment range)
            # + main trace (fill='tonexty' fill 到 baseline)。
            segments: list[tuple[list[float], list[float], list]] = []
            current_seg: tuple[list[float], list[float], list] | None = None
            # **XX 修 (2026-05-27)**: hbm_capacity lane 的 dict value 可能是 list
            # [ratio, used_gb, total_gb] (renderer 检测自适应), customdata 存全 3 维
            # 让 hovertemplate 显示 "78G/96G (xx%)"。 其它 lane 仍 scalar ratio。
            for t0, t1, util in util_history:
                if (t1 - t0) <= 0:
                    continue
                if t_max_ms is not None and t0 * 1e3 > t_max_ms:
                    continue
                raw = util.get(res_key, 0.0)
                if isinstance(raw, (list, tuple)):
                    # XX: list 形式 [ratio, used_gb, total_gb] (hbm_capacity 专用)
                    u = float(raw[0]) if raw else 0.0
                    cd_val = list(raw)
                else:
                    u = float(raw)
                    cd_val = u
                if u <= 1e-6:
                    # util=0 entry: 结束当前 segment, 开下个 (新 segment 在下个 nonzero 时新建)
                    if current_seg is not None:
                        segments.append(current_seg)
                        current_seg = None
                    continue
                u_clamped = min(1.0, max(0.0, u))
                y_val = y_baseline + 2 * BAND_HALF * u_clamped
                if current_seg is None:
                    current_seg = ([], [], [])
                seg_xs, seg_ys, seg_cd = current_seg
                seg_xs.extend([t0 * 1e3, t1 * 1e3])
                seg_ys.extend([y_val, y_val])
                seg_cd.extend([cd_val, cd_val])
            if current_seg is not None:
                segments.append(current_seg)
            if not segments:
                continue
            line_color, fill_color = _UTIL_LANE_LINE_COLOR.get(
                util_lane, _TIER_LINE_COLOR,
            )
            # 每段独立 add baseline trace + main fill trace
            # plotly fill='tonexty' 只 fill 相邻 (baseline, main) pair, 不跨段
            for seg_idx, (seg_xs, seg_ys, seg_cd) in enumerate(segments):
                if not seg_xs:
                    continue
                # Baseline trace (invisible, 仅给 fill='tonexty' 下界)
                fig.add_trace(go.Scatter(
                    x=[seg_xs[0], seg_xs[-1]],
                    y=[y_baseline, y_baseline],
                    mode="lines",
                    line=dict(width=0, color=line_color),
                    showlegend=False,
                    hoverinfo="skip",
                    name=f"{util_lane}_base_{seg_idx}",
                ))
                # **XX + AAA + DDD 修 (2026-05-27)**: util_hbm_capacity 跟
                # util_host_mem 用专属 tooltip 显示 "used: 78.5G / 96G (81.8%)"
                # AAA: customdata[3] = raw_ratio (不 cap), 可 > 100% (OOM 情形)
                # **VVV 修 (2026-05-28)**: hbm_capacity 多 customdata[4] = top 3
                # tensor 类型分布 (str), 让 hover 任何时刻看累积哪类占大头, 调
                # 试 OOM 原因不用等 deadlock banner 才知道。
                if util_lane == "util_hbm_capacity":
                    _hover = (
                        f"<b>{_lane_label_full(util_lane)}</b><br>"
                        "used: %{customdata[1]:.1f} G / "
                        "%{customdata[2]:.0f} G "
                        "(%{customdata[3]:.1%})<br>"
                        "by type: %{customdata[4]}<br>"
                        "time: %{x:.1f} ms<extra></extra>"
                    )
                elif util_lane == "util_host_mem":
                    _hover = (
                        f"<b>{_lane_label_full(util_lane)}</b><br>"
                        "used: %{customdata[1]:.1f} G / "
                        "%{customdata[2]:.0f} G "
                        "(%{customdata[3]:.1%})<br>"
                        "time: %{x:.1f} ms<extra></extra>"
                    )
                else:
                    _hover = (
                        f"<b>{_lane_label_full(util_lane)}</b><br>"
                        "util: %{customdata:.1%}<br>"
                        "time: %{x:.1f} ms<extra></extra>"
                    )
                fig.add_trace(go.Scatter(
                    x=seg_xs, y=seg_ys,
                    mode="lines",
                    line=dict(shape="hv", color=line_color, width=1.4),
                    fill="tonexty",
                    fillcolor=fill_color,
                    customdata=seg_cd,
                    hovertemplate=_hover,
                    showlegend=False,
                    name=util_lane if seg_idx == 0 else f"{util_lane}_{seg_idx}",
                ))

    fig.update_layout(
        title=f"GPU profiler 风格 timeline {title_suffix}",
        xaxis=dict(title="时间 (ms)", range=[0, t_max_ms] if t_max_ms else None),
        yaxis=dict(
            tickmode="array",
            tickvals=list(range(len(lane_order))),
            ticktext=[_lane_label_full(ln) for ln in lane_order],
            range=[-0.5, len(lane_order) - 0.5],
        ),
        # 动态 height: 6 stream lane → 420, 每多 1 lane +36px
        # **D19**: comm sub-lane > 1 时 lane 内挤多行, 适当增加 lane 高度让 sub-lane
        # 仍可读 (每多 1 sub-lane lane 高度 +8px, 不夸张)
        height=(
            420
            + 36 * max(0, len(lane_order) - len(_STREAM_LANES))
            + 8 * max(0, max_comm_sublanes - 1)
        ),
        barmode="overlay",
        margin=dict(l=180, r=20, t=60, b=50),
        # **D19**: hovermode='closest' + spike line 让 hover 时高亮当前 bar 强化
        hovermode="closest",
    )
    return fig


def render(key_prefix: str = "tl") -> None:
    st.subheader("Timeline (单 rank GPU profiler 视角)")
    st.caption(
        "默认像 nvprof / Nsight Systems 一样展示 **PP 中段某个 stage 的单卡 trace**。"
        "5 条泳道（Cube / FlashAttention / Vector / Comm / Other）按时序排开 fwd / bwd "
        "算子，PP 气泡作为自然空白显示。可切换 stage 看不同卡，也可切回 cluster "
        "聚合视图。"
    )

    # 优先用 sidebar 共享配置；fallback 到自带 widgets（单独启动时）
    shared = get_shared_config()
    if shared is not None:
        model_name, cluster_name, strategy, _rationale = shared
        model = MODEL_REGISTRY[model_name]
        cluster = CLUSTER_REGISTRY[cluster_name]
        pp_sched = strategy.pp_schedule
        st.caption("**使用左侧 sidebar 全局配置**（改配置请在 sidebar）")
    else:
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            models = list(MODEL_REGISTRY.keys())
            model_name = st.selectbox(
                "模型", models, index=model_default_index(models),
                key=f"{key_prefix}_model",
            )
        with c2:
            clusters = list(CLUSTER_REGISTRY.keys())
            cluster_name = st.selectbox(
                "集群", clusters, index=cluster_default_index(clusters),
                key=f"{key_prefix}_cluster",
            )
        with c3:
            seq_len = seq_len_select_slider("训练序列长度 seq_len", key=f"{key_prefix}_seq")
        with c4:
            pp_sched = st.selectbox(
                "PP 调度",
                ["1f1b", "gpipe", "interleaved_1f1b", "zb1p", "zb2p", "dualpipe"],
                index=0, key=f"{key_prefix}_sched",
            )
        model = MODEL_REGISTRY[model_name]
        cluster = CLUSTER_REGISTRY[cluster_name]
        auto = auto_pick(model, cluster, seq_len=seq_len, micro_batch=1)
        strategy = auto.strategy.model_copy(update={"pp_schedule": pp_sched})

    cfg = {"model": model_name, "cluster": cluster_name,
           "strategy": strategy.model_dump(),
           "model_overrides": get_shared_model_overrides()}

    # 第二行：视图模式 + stage + 上色 + 聚合
    pp = strategy.pp
    c5, c6, c7, c8 = st.columns(4)
    with c5:
        # **Phase 7 (2026-05)**: pp>1 额外提供「PP 流水总览（多卡）」视图 —— 真实多
        # stage DAG 仿真 (opt-in), 每行一个 stage 看真实流水/bubble。 默认仍单 rank
        # (闭式), Phase 8 校准后再考虑设为 pp>1 默认。
        _view_opts = ["单 rank（profiler 风格）", "全部 stage 聚合"]
        if pp > 1:
            _view_opts.append("PP 流水总览（多卡·实验）")
        view = st.radio(
            "视图模式", _view_opts,
            index=0, horizontal=True, key=f"{key_prefix}_view",
        )
    with c6:
        if pp > 1 and view.startswith("单"):
            stage_idx = st.slider(
                f"PP stage (0..{pp-1})",
                0, pp - 1, pp // 2, key=f"{key_prefix}_stage",
            )
        else:
            stage_idx = 0
            st.caption("（PP=1 或聚合视图，无 stage 切换）")
    with c7:
        color_mode = st.radio(
            "上色方式",
            ["按泳道", "按 layer"],
            index=1 if view.startswith("单") else 0,
            horizontal=True, key=f"{key_prefix}_color",
        )
    with c8:
        aggregate = st.checkbox(
            "聚合连续同类（推荐开）", value=True, key=f"{key_prefix}_agg"
        )

    rationale_text = shared[3] if shared is not None else auto.rationale
    st.markdown(f"**策略**：`{strategy.model_dump()}`  ·  *{rationale_text}*")
    # Per-component 并行 table + GBS
    from llmperf.dashboards.common import (
        render_component_table,
        render_gbs_metric,
    )
    with st.expander("Per-component 并行 (attn / dense FFN / MoE)", expanded=True):
        render_component_table(strategy)
        render_gbs_metric(strategy)

    # **JJJJ-6 (2026-05-29)**: 删掉 timeline 专属 "强制启用 lifecycle 显存追踪" toggle
    # (用户要求, "用不到了")。 EEE-6c 删 aggregate-bytes 路径后, lifecycle (per-tensor
    # MemoryObject) 是 simulator **唯一**显存核算路径, 且 `_runtime` 默认注入
    # lifecycle=True (autopick yaml on), 这个"强制开启"开关开/关都一样 → 多余。
    # 直接走 _runtime 默认配置跑 (lifecycle 默认 on)。
    cfg_tl = dict(cfg)
    # **Phase 7**: 选「PP 流水总览」视图 → 触发真实多 stage pipeline 仿真 (opt-in),
    # 让 result.timeline 含全部 pp stage 的真实流水 (否则闭式只有单代表 stage)。
    _pp_view = view.startswith("PP 流水")
    if _pp_view:
        cfg_tl["v2_enable_pp_multistage"] = True

    # **QQQ 修 (2026-05-28) 撤 OOO fallback**: simulator OOM 时不再 raise (改 break +
    # 标 oom_deadlock flag in breakdown 返回 partial result), 这里检测 flag 显眼
    # banner 但继续画 lifecycle timeline (含到 OOM 时的 timeline + memory_occupancy_history),
    # 让用户观察 OOM 时哪些 obj/op 累 GPU。 之前 OOO fallback aggregate-bytes 让 timeline
    # 数据失去 per-tensor 真实 alloc/free 信息, 看不出 OOM 原因。
    try:
        val, result, metrics = run_simulation(cfg_tl)
    except SystemExit as e:
        st.error(f"策略不合法：{e}")
        return

    # QQQ + TTT-debug: 检测 simulator 返回的 OOM partial state + 显示 dump
    _oom_deadlock = bool(result.breakdown.get("oom_deadlock", 0.0))
    if _oom_deadlock:
        _peak_gpu = result.breakdown.get("oom_peak_gpu_gb", 0.0)
        _peak_host = result.breakdown.get("oom_peak_host_gb", 0.0)
        _hbm_cap = result.breakdown.get("oom_hbm_capacity_gb", 0.0)   # ZZZ
        _host_cap = result.breakdown.get("oom_host_capacity_gb", 0.0)  # ZZZ
        _blocked = int(result.breakdown.get("oom_blocked_ops", 0))
        _t_at = result.breakdown.get("oom_blocked_at_t", 0.0)
        # TTT-debug + **ZZZ 修 (2026-05-28)**: 同时抽 GPU 跟 HOST obj 分布,
        # banner 两段显示 (用户截图反馈: lifecycle 撞 host cap 也是 OOM 因素,
        # 不只 GPU; 现 dump 让用户能区分哪个 capacity 撞)。
        def _collect_dump(key_prefix: str, count_prefix: str):
            out: list[tuple[str, float, int]] = []
            for k, v in result.breakdown.items():
                if k.startswith(key_prefix):
                    _suffix = k[len(key_prefix):]
                    _name = _suffix.replace("_", " ")
                    _n = int(result.breakdown.get(count_prefix + _suffix, 0))
                    out.append((_name, v, _n))
            out.sort(key=lambda x: -x[1])
            return out
        _dump_gpu = _collect_dump("oom_dump_prefix__", "oom_count_prefix__")
        _dump_host = _collect_dump("oom_dump_host_prefix__", "oom_count_host_prefix__")
        # **EEEE-1 修 (2026-05-28)**: GPU obj 按 dtype 聚合 (fp8/bf16/fp32)
        _dump_dtype: list[tuple[str, float]] = []
        for k, v in result.breakdown.items():
            if k.startswith("oom_dump_dtype__"):
                _dump_dtype.append((k[len("oom_dump_dtype__"):], v))
        _dump_dtype.sort(key=lambda x: -x[1])
        _gpu_lines = (
            "\n".join(
                f"- **{name}**: {n} obj 累 {gb:.2f} GB"
                for name, gb, n in _dump_gpu[:8]
            ) or "_(无 obj)_"
        )
        _host_lines = (
            "\n".join(
                f"- **{name}**: {n} obj 累 {gb:.2f} GB"
                for name, gb, n in _dump_host[:8]
            ) or "_(host 端无 obj — 没开 offload 或 d2h 未触发)_"
        )
        # EEEE-1: dtype 分布段 (fp8/bf16/fp32), 让用户验 mixed-precision 真实物理
        _dtype_lines = (
            " · ".join(f"**{dt}**: {gb:.2f} GB" for dt, gb in _dump_dtype)
            or "_(无 dtype 数据 — lifecycle 未启用)_"
        )
        # ZZZ: capacity 利用率 + 撞 cap 标记
        _gpu_pct = (_peak_gpu / _hbm_cap * 100) if _hbm_cap > 0 else 0
        _host_pct = (_peak_host / _host_cap * 100) if _host_cap > 0 else 0
        _gpu_status = "🔴 撞 cap" if _gpu_pct >= 99.0 else f"🟢 {_gpu_pct:.0f}%"
        _host_status = "🔴 撞 cap" if _host_pct >= 99.0 else f"🟢 {_host_pct:.0f}%"
        st.error(
            f"🚨 **Lifecycle alpha 路径 OOM deadlock — 继续画 partial timeline 观察 OOM 原因**\n\n"
            f"模拟在 t={_t_at*1000:.1f} ms 时 {_blocked} 个 op alloc 失败死锁。\n\n"
            f"**显存使用 (含 capacity)**:\n"
            f"- **HBM**: {_peak_gpu:.1f} / {_hbm_cap:.0f} GB ({_gpu_status})\n"
            f"- **Host DDR**: {_peak_host:.1f} / {_host_cap:.0f} GB ({_host_status})\n\n"
            f"**OOM 时 GPU 上累的 tensor 分布 (top 8)**:\n{_gpu_lines}\n\n"
            f"**OOM 时 Host DDR 上累的 tensor 分布 (top 8)**:\n{_host_lines}\n\n"
            f"**OOM 时 GPU obj 按 dtype 聚合** (EEEE: mixed-precision 验证):\n"
            f"{_dtype_lines}\n\n"
            "**下方 timeline / 显存 lane 用 lifecycle 路径 partial 数据** (per-tensor "
            "真实 alloc/free), HBM/Host 容量 lane 红色顶部反映 OOM 时刻。 \n\n"
            "**累 GPU 主因分析**:\n"
            "- `act_* (fwd-persist)` 累大 → fwd activation 给 bwd 用必须持有, "
            "  解法: `recompute=full` 全释 + `offload=True` 搬 host\n"
            "- `param_* (ZeRO-3 AG)` 累大 → AG 拉的 full layer weight in-flight 多, "
            "  解法: 增 `pp` 让单 stage 持少 layer\n"
            "- `grad_* (param-grad)` 累大 → ZeRO-1/2 不切 grad, "
            "  解法: `zero_stage=3` 切 grad\n"
            "- `grad_act_*` 累大 → 多 bwd op in-flight, 物理 marginal\n\n"
            "**Host 撞 cap 主因**: offload 把 act_* 搬到 host, 88 layer × per_layer_act "
            "累 host 可能超 cap (e.g. Atlas 950 host cap 275 GB)。 解法: ① 增 `pp` 让 layer "
            "分摊到多 die; ② 减 `seq_len` / `micro_batch` 减 per_layer_act size; "
            "③ `recompute=full` 让 fwd 即释 不依赖 offload。 \n\n"
            "**用户建议**: 选 recompute=full + offload=True 等更省显存 strategy; "
            "或增 `pp` / `zero_stage=3` / 减 `seq_len` 让单 die 显存压力下降。"
        )

    timeline = list(result.timeline)

    if view.startswith("单") and pp > 1:
        # 过滤到选中的 stage，并补 PP 暖机/收尾等 Other 事件。
        # **W2 (2026-05-29)**: 代表 stage 的 fwd/bwd 时长直接读 v2 outer 写进 result
        # 的 breakdown（outer_schedule.py: inner_t_fwd_stage / inner_t_bwd_stage，
        # 仅 pp>1 路径写, 正好是阶梯触发条件）。原先重建 v1 Simulator + per-stage 循环
        # 取 max(各 stage) 已删 → 跟 v2 头条 iter_time 同源（代表 stage = pp//2）。
        t_stage_fwd = float(result.breakdown.get("inner_t_fwd_stage", 0.0))
        t_stage_bwd = float(result.breakdown.get("inner_t_bwd_stage", 0.0))

        timeline = _filter_to_stage(timeline, stage_idx)
        timeline.extend(_build_other_for_stage(
            result, stage_idx, pp, t_stage_fwd, t_stage_bwd, pp_sched,
        ))
        suffix = f" — stage {stage_idx} (单 rank profiler 风格)"
    else:
        suffix = " — 全部 stage 聚合"

    if aggregate:
        timeline = _aggregate_consecutive(timeline)

    # B 三修: 把 result.utilization_history 传给 _build_gantt, 让 utilization
    # Heatmap 行 inline 出现在 stream lane 之下;contention off 时加 caption 提示
    _util_history = getattr(result, "utilization_history", None) or []

    # **VV 修 (2026-05-27) + XX 修 (2026-05-27) + YY 修 (2026-05-27)**: HBM 容量
    # 利用率 — merge memory_occupancy_history 进 _util_history。 simulator 输出
    # list[(t0, t1, delta_bytes)] (不含 static baseline), dashboard 端加 static
    # 除以 hbm_capacity → util ratio。
    #
    # **XX 修**: value 改 list [ratio, used_gb, total_gb] 让 tooltip 显示
    # "78G/96G (xx%)" 而非仅 %。
    # **YY 修 (2026-05-27)**: inflight 累加直接打进 simulator 的 per_layer_act 系数
    # (= `_compute_memory_tracking_params` 已 × inflight), 让 single mb simulator
    # 的累加 delta 直接反映 multi-mb PP 阶梯峰值, 跟 memory_model.activation_bytes
    # 数学一致 (peak ≈ per_layer × max_concurrent × inflight = activation_bytes)。
    # dashboard 这里**不再乘 inflight**, 避免 transient buffer (comm/d2h) 跟着
    # 错误膨胀。
    _mem_occ = getattr(result, "memory_occupancy_history", None) or []
    _host_occ = getattr(result, "host_memory_history", None) or []  # DDD
    # **VVV 修 (2026-05-28)**: per-segment by_prefix breakdown (跟 _mem_occ 同 index),
    # 让 HBM 容量 lane tooltip 显示 top 3 tensor 类型分布 (act_* / param_* / grad_*)
    _mem_breakdown = getattr(result, "memory_occupancy_breakdown", None) or []
    if _mem_occ:
        try:
            from llmperf.models.memory_model import MemoryModel
            _bd = MemoryModel(cluster).estimate(model, strategy)
            _static_bytes = float(_bd.static_bytes)
            _hbm_capacity = float(cluster.nodes[0].gpu_specs.memory_capacity)
            if _hbm_capacity > 0:
                _total_gb = _hbm_capacity / 1e9
                # **AAA 修 (2026-05-27)**: 追踪 raw peak used 让 OOM banner 用
                _max_used_gb = 0.0
                # 把 _mem_occ segments 合并进 _util_history (按时间窗对齐)。
                # 因 _util_history segments 跟 _mem_occ segments 时间窗不同, 简化
                # 实现: 新 _util_history 同 schema 直接 append per-mem segment, dict
                # 只含 `hbm_capacity` key, 让 _build_lane_order 检测 max_util > 1%
                # 触发 lane render。 同 lane 跨多个 _util_history entry 也 OK
                # (renderer 按时间段累加)。
                _util_history = list(_util_history)   # copy 避免改 result 原数据
                for _idx, (t0, t1, delta) in enumerate(_mem_occ):
                    occupied = _static_bytes + float(delta)
                    ratio_capped = min(1.0, max(0.0, occupied / _hbm_capacity))
                    raw_ratio = max(0.0, occupied / _hbm_capacity)   # AAA: 不 cap
                    used_gb = occupied / 1e9
                    if used_gb > _max_used_gb:
                        _max_used_gb = used_gb
                    # **VVV 修 (2026-05-28)** + **VVV 二修 (2026-05-28)**: 取对应
                    # segment 的 by_prefix 分布, 序列化成 string 当 customdata[4]。
                    # 二修: 4 类标签 (act/param/grad/grad_act) 即使 0G 也始终显示,
                    # 让用户 hover 时一眼对比各类 baseline (不让 "0 类型缺失" 影响)。
                    # 顺序固定: act → param → grad → grad_act (跟 simulator
                    # _GPU_PREFIX_LABELS 一致); "other" (非标 prefix) 如有则追加。
                    _bd_str = "(无 lifecycle 数据)"
                    if _idx < len(_mem_breakdown) and _mem_breakdown[_idx]:
                        _bd = _mem_breakdown[_idx]
                        # 固定 4 类顺序优先, "other" 追加 (如果出现)
                        _fixed_order = [
                            "act_* (fwd-persist)", "param_* (ZeRO-3 AG)",
                            "grad_* (param-grad)", "grad_act_*",
                        ]
                        _parts = [
                            f"{k} {_bd.get(k, 0.0)/1e9:.1f}G" for k in _fixed_order
                        ]
                        if _bd.get("other", 0.0) > 0:
                            _parts.append(f"other {_bd['other']/1e9:.1f}G")
                        _bd_str = " • ".join(_parts)
                    # XX + AAA + VVV: list [ratio_capped, used_gb, total_gb,
                    # raw_ratio, bd_str]。 raw_ratio 可 > 1.0, tooltip 显示物理
                    # 真实倍数 (e.g. 2281%) 让 OOM 一眼可见, 不再被 100% cap 掩盖
                    _util_history.append((t0, t1, {
                        "hbm_capacity": [
                            ratio_capped, used_gb, _total_gb, raw_ratio, _bd_str,
                        ],
                    }))
                # AAA: timeline 上方加 OOM banner (用户截图 case: peak=2190 GB
                # > 96 GB 容量, 之前 tooltip 显示 100% 让用户误以为 dashboard bug,
                # 实际是 strategy 物理 OOM)
                if _max_used_gb > _total_gb:
                    _ratio_pct = _max_used_gb / _total_gb * 100
                    st.error(
                        f"⚠️ **HBM 容量超限 (OOM)**: peak 显存使用 "
                        f"**{_max_used_gb:.0f} GB** > 单 die 容量 "
                        f"**{_total_gb:.0f} GB** "
                        f"(**{_ratio_pct:.0f}%**, 超出 "
                        f"{_max_used_gb - _total_gb:.0f} GB)。"
                        f" 该策略物理上不可执行 — 考虑: "
                        f"① 开 `offload_activations=true` (GPU 只持 2 layer); "
                        f"② 增大 `pp` 分摊 layer 到多 stage; "
                        f"③ `recompute=full` 减 activation 到 15%; "
                        f"④ 减 `micro_batch` 或 `seq_len`。"
                    )

                # **DDD + EEE-1 修 (2026-05-27)** + **(2026-05-28 fix)**: Host 内存 lane
                # — offload activation 在 host 端的累加 (d2h 完成时 +; h2d 启动时 -)。
                # 从 GpuSpec 读 host_memory_per_gpu_bytes (192/256/384 不等 per-cluster)。
                # **(2026-05-28 fix)**: 即使 _host_occ 为空 (无 offload), 也写 baseline
                # 0 GB 入口让 lane 出现, 跟 HBM 容量 lane 展示方式一致 (用户期望 host DDR
                # 容量 lane 始终可见做参考)。
                _host_cap = _host_mem_per_gpu(cluster)
                _host_total_gb = _host_cap / 1e9
                _max_host_gb = 0.0
                if _host_occ:
                    for (ht0, ht1, hdelta) in _host_occ:
                        host_used = float(hdelta)
                        host_used_gb = host_used / 1e9
                        if host_used_gb > _max_host_gb:
                            _max_host_gb = host_used_gb
                        host_ratio_capped = min(
                            1.0, max(0.0, host_used / _host_cap),
                        )
                        host_raw_ratio = max(0.0, host_used / _host_cap)
                        _util_history.append((ht0, ht1, {
                            "host_mem": [
                                host_ratio_capped, host_used_gb,
                                _host_total_gb, host_raw_ratio,
                            ],
                        }))
                else:
                    # 无 offload: 用 _mem_occ 时间窗写 baseline 0 GB host 用量,
                    # 让 lane 出现并显示 "0 G / 192 G (0%)" 作参考
                    for (_t0, _t1, _delta) in _mem_occ:
                        _util_history.append((_t0, _t1, {
                            "host_mem": [0.0, 0.0, _host_total_gb, 0.0],
                        }))
                # Host OOM banner (host_mem > 配比, e.g. > 192 GB)
                if _max_host_gb > _host_total_gb:
                    st.error(
                        f"⚠️ **Host 内存超限**: peak host 使用 "
                        f"**{_max_host_gb:.0f} GB** > 单 GPU 配比 host "
                        f"**{_host_total_gb:.0f} GB**。 offload 实际不可行 — "
                        f"考虑减 layers/PP 增加或换 host 内存更大的机器。"
                    )
        except Exception:  # noqa: BLE001
            # 容错: MemoryModel.estimate 失败时不画 lane, 不阻断 timeline
            pass

    if not _util_history:
        st.caption(
            "💡 当前 sidebar **「启用共享资源 contention」** toggle 未开,"
            "timeline 只显示 6 行 stream 事件。开启后会在下方自动追加 "
            "**Cube / Vector / FA 算力 + HBM / PCIe / tier_link 带宽利用率"
            " Heatmap 行**(颜色越深 = 利用率越高 0-100%)。"
        )
    else:
        st.caption(
            "📊 timeline 含 6 行 stream 事件 + **资源利用率 Heatmap 行**"
            "(下半部, 颜色越深 = 利用率越高 0-100%)。"
            " **MVP 已知**:HBM/PCIe 仅对 memory-bound op 计入 fair share, "
            "compute-bound op(cube/FA)略 — 这两 lane 可能全程 0% 被跳过 "
            "(Stage C+ 精确化);**inner tier_link**(intra_node/switch_64 等)"
            "Stage 3 hier comm 多 key 落地前也全 0% 跳过。"
        )
    if _pp_view:
        # **Phase 7 视图 A**: PP 流水总览 (每行一 stage; 真实多 stage DAG timeline)。
        st.caption(
            "🔱 **PP 流水总览**：每行一个 PP stage(die)，**蓝=fwd / 橙=bwd**，块内标 mb 号，"
            "**块间空隙 = 真实 bubble**(DualPipe-V 双向 → 同 stage 行可见不同 mb 的 F/B 交错)。"
        )
        _W = int(result.breakdown.get("pp_multistage_window", 0)) or None
        fig = _build_pp_pipeline_gantt(
            result.timeline, pp, window=_W,
            total_nmb=int(getattr(strategy, "num_microbatches", 0)) or None,
        )
    else:
        fig = _build_gantt(
            timeline, t_max_ms=None,
            color_mode="layer" if color_mode == "按 layer" else "lane",
            title_suffix=suffix,
            cluster=cluster,
            util_history=_util_history,
        )
    st.plotly_chart(fig, width="stretch", key=f"{key_prefix}_gantt")

    # **Phase 7 视图 C(a)**: PP 视图下追加「每 die 显存峰值」柱状图 (per-die HBM/host
    # peak, 来自 Phase 5 per-die 显存仿真)。 看 stage0(embed)/末层 不均衡 + 谁撞 cap。
    if _pp_view and int(result.breakdown.get("pp_n_dies", 0)) >= 1:
        st.caption(
            "📊 **每 die 显存峰值**：HBM(蓝, 撞 cap 标红) + host DDR(绿)；"
            "看 stage0(embed) / 末层(lm_head) 不均衡 + 哪个 die 撞 cap (OOM)。"
        )
        _hbm_cap_gb = cluster.nodes[0].gpu_specs.memory_capacity / 1e9
        _host_cap_gb = _host_mem_per_gpu(cluster) / 1e9
        st.plotly_chart(
            _build_per_die_memory_bars(result.breakdown, _hbm_cap_gb, _host_cap_gb),
            width="stretch", key=f"{key_prefix}_pp_die_mem",
        )
        # **Phase 7 视图 C(b)**: per-die HBM 占用时序叠线 (各 die 随流水起落)。
        _pdh = getattr(result, "per_die_memory_history", None)
        if _pdh:
            st.caption("📈 **每 die HBM 占用时序**：各 die 显存随流水 warmup→steady→cooldown 起落。")
            st.plotly_chart(
                _build_per_die_memory_lanes(_pdh, _hbm_cap_gb),
                width="stretch", key=f"{key_prefix}_pp_die_mem_ts",
            )
        # **Phase 7 视图 C(b)**: 选 die → 该 die HBM/host 占用**随时间**曲线。
        _pdh = getattr(result, "per_die_memory_history", {}) or {}
        if _pdh:
            _dies = sorted(_pdh.keys())
            st.caption("📈 **单 die 显存时序**：选一个 die 看其 HBM/host 在 warmup→steady→"
                       "cooldown 各阶段的涨落 (fwd 攒 activation → bwd 释放 / offload)。")
            _sel_die = st.selectbox(
                "选 die (stage)", _dies, index=len(_dies) // 2,
                key=f"{key_prefix}_pp_die_sel",
                format_func=lambda s: (
                    f"Stage {s} (embed)" if s == 0
                    else f"Stage {s} (lm_head)" if s == max(_dies) else f"Stage {s}"
                ),
            )
            st.plotly_chart(
                _build_per_die_memory_timeseries(
                    _pdh.get(_sel_die, []), _hbm_cap_gb, _host_cap_gb,
                    stage_label=f"Stage {_sel_die}",
                ),
                width="stretch", key=f"{key_prefix}_pp_die_ts",
            )

    # Per-lane busy time 统计（基于当前过滤后 timeline）
    lane_dur: dict[str, float] = defaultdict(float)
    for e in timeline:
        if e.stream in _LANE_ORDER:
            lane_dur[e.stream] += max(e.end - e.start, 0) * 1e3

    cols = st.columns(len(_LANE_ORDER))
    iter_ms = max(metrics.iter_time * 1e3, 1.0)
    for i, lane in enumerate(_LANE_ORDER):
        with cols[i]:
            st.metric(
                _LANE_LABELS[lane].split(" ")[0],
                f"{lane_dur[lane]:.0f} ms",
                f"{lane_dur[lane]/iter_ms*100:.1f}% iter",
            )

    # ─── II-5 修 (2026-05): 硬件资源使用率统计 ──────────────────────────
    # 用户要求 timeline 下方加 cube/vector/hbm/tier_link:* 等资源利用率展示,
    # 跟上面"事件 busy 时长"(per-stream wall time) 互补:
    #   - Stream busy 行: 各 stream "有 op 在跑" 的 wall time / iter 占比
    #   - 资源利用率行: 各 pool "实际带宽/算力被占" 的 time-weighted average
    #     (从 result.utilization_history 算, BB 修后 bus_bw/nominal 口径)
    _util_hist_full = getattr(result, "utilization_history", None) or []
    if _util_hist_full:
        # time-weighted average util per resource
        total_t = sum(t1 - t0 for t0, t1, _ in _util_hist_full)
        util_avg: dict[str, float] = defaultdict(float)
        for t0, t1, util in _util_hist_full:
            dt = t1 - t0
            if dt <= 0:
                continue
            for res, u in util.items():
                util_avg[res] += dt * float(u)
        # normalize
        if total_t > 0:
            for res in util_avg:
                util_avg[res] /= total_t
        # 排序: 算力 (cube/vector/fa) 在前 + HBM/PCIe 中 + tier_link 末
        order_compute = ["cube", "vector", "fa"]
        order_mem = ["hbm", "pcie"]
        tier_keys = sorted(
            k for k in util_avg if k.startswith("tier_link:")
        )
        ordered_keys = [
            k for k in order_compute + order_mem if k in util_avg
        ] + tier_keys
        # 过滤掉全程 0 的资源
        ordered_keys = [k for k in ordered_keys if util_avg.get(k, 0.0) > 1e-6]
        if ordered_keys:
            st.markdown("**📊 硬件资源使用率** (time-weighted average, 跟 timeline lane 同口径)")
            # 美化 label
            _UTIL_LABEL = {
                "cube": "Cube 算力", "vector": "Vector 算力", "fa": "FA 算力",
                "hbm": "HBM 带宽", "pcie": "PCIe 带宽",
            }
            _label = lambda k: (
                _UTIL_LABEL[k] if k in _UTIL_LABEL
                else k.replace("tier_link:", "") + " 互联"
            )
            # 6-7 列一行
            n_per_row = min(len(ordered_keys), 6)
            for i in range(0, len(ordered_keys), n_per_row):
                row_keys = ordered_keys[i:i + n_per_row]
                row_cols = st.columns(len(row_keys))
                for col, k in zip(row_cols, row_keys):
                    with col:
                        u = util_avg[k] * 100
                        st.metric(_label(k), f"{u:.1f}%")
            st.caption(
                "🔍 **口径说明**: 算力 = `FLOPS_used / peak_FLOPS_per_die`; "
                "HBM/PCIe = `max(R,W)/peak_BW`; "
                "tier_link 互联 = `bus_bw / nominal_bw` (BB 修后 ring AR 含 ×2 bus_factor)。"
                "Time-weighted average 覆盖整个 sim 时间 (含空闲段)。 "
                "0% 的资源已自动跳过。"
            )

    st.caption(
        f"事件数：{len(result.timeline)} → 当前视图 {len(timeline)}（聚合后）。 • "
        f"iter_time P50 = {metrics.iter_time*1e3:.1f} ms • "
        f"P95 = {result.iter_time_p95*1e3:.1f} ms • "
        f"bottleneck = {result.bottleneck_class} • "
        f"PP={pp}, m={strategy.num_microbatches}, schedule={pp_sched}"
    )

    # Layer 颜色图例（按 layer 上色时显示）
    if color_mode == "按 layer":
        st.markdown("**Layer 颜色循环（每 8 层一轮）**")
        legend_cols = st.columns(len(_LAYER_PALETTE))
        for i, c in enumerate(_LAYER_PALETTE):
            with legend_cols[i]:
                st.markdown(
                    f"<div style='background:{c};width:24px;height:18px;display:inline-block;border-radius:3px'></div> L{i}, L{i+8}, L{i+16}…",
                    unsafe_allow_html=True,
                )

    # Comm 子类颜色图例 + 解释（expander 可折叠）
    with st.expander("Comm 子类说明（颜色 + 行为）", expanded=False):
        comm_legend = [
            ("ep_a2a",
             "**EP AllToAll** — MoE token dispatch / combine 跨 EP 卡。默认 80% "
             "与共享专家计算同时执行（DeepSeek-V3 风格 overlap）。淡色 ghost = "
             "原始时长，实色尾 = 暴露在关键路径上的开销。"),
            ("tp_ar",
             "**TP AllReduce** — TP-并行 GEMM 后的 AllReduce。fwd / bwd 各 30% "
             "掩盖（融合到 epilogue / prologue）。"),
            ("dp_grad_ar",
             "**DP Gradient AR** — 数据并行梯度同步。K=10 桶化（PyTorch DDP 默认 "
             "~25 MB/桶），与 bwd compute 并行 85%。"),
            ("zero3_ag",
             "**ZeRO-3 AG** — 每层参数 AllGather（fwd 前 / bwd 前预取下一层 "
             "params）。50% 掩盖。"),
            ("zero3_rs",
             "**ZeRO-3 RS** — 每层梯度 ReduceScatter（bwd 后送 grads）。50% 掩盖；"
             "等待本层 grad 算完后才能开始（非 prefetch）。"),
            ("pp_p2p",
             "**PP P2P** — 流水线相邻 stage 之间 microbatch p2p send/recv。~95% 掩盖。"),
        ]
        for key, desc in comm_legend:
            st.markdown(
                f"<div style='background:{_COMM_COLOR[key]};width:14px;"
                f"height:14px;display:inline-block;border-radius:3px;"
                f"vertical-align:middle;margin-right:6px'></div>{desc}",
                unsafe_allow_html=True,
            )
        st.caption(
            "**Ghost + Tail 渲染**：comm 事件画两条 — 淡色（opacity 0.2）= "
            "原始时长（含被 compute 掩盖的部分），实色尾 = 真正落到关键路径上的"
            "暴露时长。 hover 可看 nominal / overlap / exposed 三个数。"
        )

    # ─────────────────────────────────────────────────────────────
    # 🔍 Per-Layer 详细分解 sub-section
    # 单 layer 的所有 op 按 8-9 行 stream 展开（cube / FA / vector / EP-A2A /
    # TP-AR / PP-P2P / ZeRO-AG / ZeRO-RS / DP-sync），按 bound 类型上色，
    # hidden comm 用斜纹叠加。fwd + bwd 同图（中间显示真实 gap）。
    # ─────────────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("### 🔍 Per-Layer 详细分解")

    # **仿真汇总 banner**（compact）：单行 markdown 集成 model × cluster × 策略
    # × 4 个关键指标 — 节省垂直空间。
    _render_per_layer_summary(
        model_name, cluster_name, cluster, strategy, val, result, metrics,
    )

    # 图例 + ZeRO timing 解释 折叠到 expander 默认收起。常规用户不需要看，
    # 第一次看的人展开学一遍即可。
    with st.expander("ℹ️ 图例 & ZeRO 同步 timing 说明", expanded=False):
        st.markdown(
            "**算子着色**：🔴 compute-bound (gemm / FA / MLA) "
            "· 🔵 memory-bound (rmsnorm / swiglu / optimizer / moe_router) "
            "· 🟢 comm-bound (NCCL / HCCL collective)。"
            "comm 事件多画一段绿色斜纹条 = 被 compute 掩盖 (hidden) 的部分。\n\n"
            "**ZeRO AG / RS / DP grad AR timing**（注意区分 Z1/Z2/Z3 语义）：\n"
            "- **ZeRO-3**：每层 fwd 前 prefetch AG 拿 full params；bwd 末 RS shard grads。"
            "事件在 layer 内部，**bwd 之前**就有 AG。\n"
            "- **ZeRO-2**：iter 末一次性 RS+AG，顺序 = `bwd → RS → optim → AG`。AG 是给"
            "下个 iter 的 fwd 准备 updated params，**所以 AG 在 bwd / optim 之后**，"
            "不是 bwd 之前（带 ⏹ 金边标记 = iter-end 事件）。\n"
            "- **ZeRO-1 / HSDP**：iter 末单次 grad AR（DP-sync 行），同样在 bwd 之后。"
        )
    _render_per_layer_section(
        result, strategy, model, cluster, key_prefix=key_prefix,
    )

    # B 三修(2026-05): 删除 PR #45 commit 8389e6e 加的独立 "资源利用率时序" section
    # — 整合到上方 "GPU profiler 风格 timeline" 的 _build_gantt 多 lane Heatmap 行
    # (HBM / PCIe / Cube / Vector / FA / tier_link:*)。
    # contention off 时 timeline 上方 caption 提示用户开 toggle (在 _build_gantt
    # caller 前加, 见上方 "GPU profiler 风格 timeline" section)。


def _render_per_layer_summary(
    model_name: str, cluster_name: str, cluster,
    strategy, val, result, metrics,
) -> None:
    """Per-Layer 详细分解上方的"模型 × 集群 × 策略 × 关键指标"紧凑汇总。

    单行 markdown 集成 model × cluster × 策略 × 4 个关键指标（iter/MFU/TFLOPS/
    mem），节省垂直空间（vs 老版本 markdown + 4 st.metric 卡片占两行 ~140px）。
    """
    # ── 策略串 ─────────────────────────────────────────────
    total_dies = cluster.total_dies
    gpu_type = cluster.nodes[0].gpu_type if cluster.nodes else "?"
    strat_parts = [f"pp={strategy.pp}", f"attn_dp={strategy.attn_dp}", f"tp={strategy.tp}"]
    if strategy.moe_ep > 1:
        strat_parts.append(f"ep={strategy.moe_ep}")
    if strategy.hsdp_group_size:
        strat_parts.append(f"hsdp={strategy.hsdp_group_size}")
    strat_str = " × ".join(strat_parts)
    extras_parts = [
        f"zero={strategy.zero_stage}",
        f"rc={strategy.recompute}",
        f"amp={strategy.amp_dtype}",
        f"mb={strategy.micro_batch}",
        f"m={strategy.num_microbatches}",
    ]
    if strategy.offload_activations:
        extras_parts.append("offload ✓")
    extras_str = " · ".join(extras_parts)

    # ── 关键 metrics（inline 在 markdown 里，不用 st.metric 大卡片）──
    iter_ms = result.iter_time_p50 * 1e3
    mfu_pct = metrics.mfu_bf16 * 100
    bf16_peak = cluster.nodes[0].gpu_specs.fp16_tflops or 0.0
    eff_tflops = metrics.mfu_bf16 * bf16_peak
    mem_total_gb = val.memory.total / 1e9
    gpu_mem_bytes = cluster.nodes[0].gpu_specs.memory_capacity or 0
    gpu_mem_gb = gpu_mem_bytes / 1e9 if gpu_mem_bytes else 0
    mem_pct = (mem_total_gb / gpu_mem_gb * 100) if gpu_mem_gb > 0 else 0

    # 用 2 行 markdown 替代老的 1 markdown + 4 metric cards
    # Row 1: 📊 model × cluster + 策略
    # Row 2: 4 个指标 inline
    st.markdown(
        f"📊 **{model_name}** × **{cluster_name}** "
        f"({total_dies} dies @ {gpu_type})  ·  "
        f"**{strat_str}**  ·  {extras_str}"
    )
    st.caption(
        f"⏱️ iter P50 = **{iter_ms:.1f} ms**  ·  "
        f"🔥 MFU(BF16) = **{mfu_pct:.2f}%**  ·  "
        f"💪 单卡有效 = **{eff_tflops:,.0f} TFLOPS**  ·  "
        f"💾 显存 (peak) = **{mem_total_gb:.1f} GB** ({mem_pct:.0f}% of {gpu_mem_gb:.0f} GB)  ·  "
        f"bottleneck = {result.bottleneck_class} · confidence = {metrics.confidence}"
    )


def _render_per_layer_section(
    result, strategy, model, cluster, *, key_prefix: str,
) -> None:
    """渲染"🔍 Per-Layer 详细分解"sub-section。

    详细设计见 plan `pp-valiant-mango.md` "新增 Per-Layer Timeline 可视化"。
    """
    # ─── 找出 timeline 里出现过的所有 layer idx（避免列出空 layer）─────
    layers_seen = set()
    for e in result.timeline:
        idx = _layer_idx_from_name(e.name)
        if idx is not None:
            layers_seen.add(idx)
    layers_sorted = sorted(layers_seen)
    if not layers_sorted:
        st.info("timeline 里没有可识别的 layer event。")
        return

    # ─── UI 控件：layer / mb / stage / toggle ─────
    c1, c2, c3, c4 = st.columns([2, 1, 1, 2])
    with c1:
        # 优先选第一个 MoE layer (model.is_layer_moe(idx)); 否则首层
        try:
            default_layer = next(
                (i for i in layers_sorted
                 if model.is_moe and model.is_layer_moe(i)),
                layers_sorted[0],
            )
        except Exception:
            default_layer = layers_sorted[0]
        layer_idx = st.selectbox(
            "Layer",
            layers_sorted,
            index=layers_sorted.index(default_layer),
            format_func=lambda i: (
                f"L{i} (MoE)" if model.is_moe and model.is_layer_moe(i)
                else f"L{i} (dense)"
            ),
            key=f"{key_prefix}_pl_layer",
        )
    with c2:
        max_mb = max(strategy.num_microbatches - 1, 0)
        mb_idx = st.selectbox(
            "Microbatch", list(range(max_mb + 1)),
            index=0,
            format_func=lambda i: f"mb{i}",
            key=f"{key_prefix}_pl_mb",
        )
    with c3:
        max_stage = max(strategy.pp - 1, 0)
        stage_idx = st.selectbox(
            "Stage", list(range(max_stage + 1)),
            index=min(max_stage // 2, max_stage),
            format_func=lambda i: f"stage{i}",
            key=f"{key_prefix}_pl_stage",
        )
    with c4:
        collapse_gap = st.checkbox(
            "🔧 合并 fwd/bwd（隐藏中间 gap）",
            value=True,
            key=f"{key_prefix}_pl_collapse",
            help="勾选后把 bwd 起点平移到紧跟 fwd 末尾（+ 0.5ms gap），方便看 "
                 "layer 内部结构。不勾则保留真实 wall-clock 位置（fwd 和 bwd "
                 "之间一般有 1000ms+ gap，是其它 layer 的 fwd ramp + bwd cooldown）。",
        )
        show_overlap_context = st.checkbox(
            "🌫️ 显示相邻 layer 重叠事件（distance-aware 灰色背景）",
            value=True,
            key=f"{key_prefix}_pl_overlap_ctx",
            help="勾选后把**其它 layer**（L±1 / L±2 / ZeRO-3 prefetch 等）落在当前 "
                 "layer 时间窗口（含 buffer 扩展）内的 event 画成灰色背景。"
                 "颜色按距离区分：L±1 深灰、L±2 中灰、L±3 偏浅、≥L±4 最浅。"
                 "能直观看到跨 layer comm/compute overlap（如 L+1 zero3_ag 预取在 L 计算期间）。"
                 "**只影响视觉，不计入 layer 摘要 metric**。",
        )
        overlap_range_label = st.selectbox(
            "邻居 layer 范围",
            ["近（仅 L±1）", "中（L±1 ~ L±2，推荐）", "远（L±3+）"],
            index=1,
            key=f"{key_prefix}_pl_overlap_range",
            help="控制 buffer 扩展大小：近 ≈ 30% layer 时长（只看 L±1 边界）；"
                 "中 ≈ 100%（看到 L±1 整段 + L±2 一些）；"
                 "远 ≈ 250%（看到 L±2 整段 + L±3 边界，视觉拥挤）。",
        )
        # 映射到 buffer 比例（在下方 buf_fwd / buf_bwd 计算时用）
        _BUFFER_RATIO_MAP = {
            "近（仅 L±1）": 0.30,
            "中（L±1 ~ L±2，推荐）": 1.00,
            "远（L±3+）": 2.50,
        }
        overlap_buffer_ratio = _BUFFER_RATIO_MAP[overlap_range_label]
        show_all_comm_rows = st.checkbox(
            "📊 显示所有 comm 子行（含空行）",
            value=True,
            key=f"{key_prefix}_pl_show_all_comm",
            help="勾选后即使本 layer / mb / stage 没有相应通信事件，也保留该 "
                 "子行（如 TP-AR、PP-P2P、ZeRO-AG/RS、DP-sync）—— 让用户看到"
                 "完整的通信结构 menu，便于跨配置/层数对比 / debug。"
                 "**不勾**就只显示有事件的行（紧凑视图）。"
                 "compute 行（Cube / FA / Vector）永远显示，跟此开关无关。",
        )

    # ─── 过滤 timeline 到选中 layer / mb / stage ─────
    layer_token = f"/L{layer_idx}/"
    layer_events = [
        e for e in result.timeline
        if layer_token in e.name
        and e.extras.get("mb_idx") == mb_idx
        and e.extras.get("stage_idx") == stage_idx
    ]

    # **iter-end comm 事件**（ZeRO-1/2/HSDP 末段同步）：这些事件名里没有
    # /L{i}/ 标签（不属于具体 layer），但有 mb_idx + stage_idx。属于"系统级
    # iter-end"事件，物理上发生在该 (mb, stage) 最后一个 bwd layer 之后。
    # 为了让 ZeRO-2 用户也能在 per-layer 视图看到自己的同步事件（之前完全
    # 被 layer_token 过滤掉），把它们补回 layer_events 并打 tag 单独处理时
    # 间平移。
    def _name_has_layer_id(name: str) -> bool:
        for tok in name.split("/"):
            if tok.startswith("L") and len(tok) > 1 and tok[1:].isdigit():
                return True
        return False

    iter_end_events = [
        e for e in result.timeline
        if not _name_has_layer_id(e.name)
        and e.node_type == "comm"
        and e.extras.get("mb_idx") == mb_idx
        and e.extras.get("stage_idx") == stage_idx
    ]
    # 用 id() 而不是 e in set 因为 TimelineEntry 没实现 __hash__
    iter_end_ids = {id(e) for e in iter_end_events}
    layer_events.extend(iter_end_events)

    if not layer_events:
        st.warning(
            f"L{layer_idx} / mb{mb_idx} / stage{stage_idx} 没找到 event。"
            "可能这个 (mb, stage, layer) 组合在 timeline 里被聚合了。"
        )
        return

    # ─── 分组到 stream sub-row ─────
    rows: dict[str, list] = {r: [] for r in PER_LAYER_ROWS}
    rows["comm-other"] = []
    for e in layer_events:
        if e.node_type == "comm":
            sub = comm_subrow(e)
            rows.setdefault(sub, []).append(e)
        else:
            rows.setdefault(e.stream, []).append(e)

    # 决定可见 row：
    #   - compute 行（tensorcore / flash_attn / vector）永远显示
    #   - comm + offload 行：show_all_comm_rows=True 时全显示（含空行，给
    #     用户完整 menu 视图）；False 时只显示有事件的（紧凑模式）
    #   - comm-other catch-all：永远只在有事件时显示
    _COMPUTE_ROWS = {"tensorcore", "flash_attn", "vector"}
    if show_all_comm_rows:
        visible_rows = list(PER_LAYER_ROWS)   # 保持原顺序，含所有 comm 子行
    else:
        visible_rows = [
            r for r in PER_LAYER_ROWS
            if rows.get(r) or r in _COMPUTE_ROWS
        ]
    if rows.get("comm-other"):
        visible_rows.append("comm-other")

    # ─── 可选 collapse_gap：紧凑视图（fwd 左移到 0、bwd 紧跟 fwd、iter-end 紧跟 bwd）─────
    # **注意**：fwd_events / bwd_events 的窗口计算要**排除 iter_end events**
    # —— 它们的 phase=bwd 但物理时间在 iter 末尾（~1500ms+），不属于当前 layer
    # 的 bwd 段。把它们算进 bwd_max 会让窗口往后撑很远（用 t_bwd_max 算 buffer
    # 时会出错；iter-end 自己也有独立 shift 逻辑）。
    fwd_events = [e for e in layer_events
                  if e.phase in ("fwd", "embed", "lm_head")
                  and id(e) not in iter_end_ids]
    bwd_events = [e for e in layer_events
                  if e.phase in ("bwd", "recompute")
                  and id(e) not in iter_end_ids]
    fwd_start_orig = min((e.start for e in fwd_events), default=0.0)
    fwd_end = max((e.end for e in fwd_events), default=0.0)
    bwd_start_orig = min((e.start for e in bwd_events), default=fwd_end)

    # collapse_gap=True：把 fwd 起点平移到 1ms 左边距，省得 x-axis 0..fwd_start
    # 一大段空白（fwd_start 是 wall-clock，layer L3 / L20 / L60 起点完全不同，
    # 不归零会让大 layer idx 左边大段空）。
    LEFT_MARGIN_SEC = 1e-3  # 1ms 左边距，避免事件贴 y-axis
    fwd_shift = 0.0
    bwd_shift = 0.0
    if collapse_gap and fwd_events:
        fwd_shift = LEFT_MARGIN_SEC - fwd_start_orig
        if bwd_events:
            gap_ms = 0.5e-3
            fwd_end_after_shift = fwd_end + fwd_shift
            bwd_shift = (fwd_end_after_shift + gap_ms) - bwd_start_orig

    # iter-end events 单独算 shift（collapse_gap=True 下放到 layer bwd_end 之后；
    # collapse_gap=False 保留物理时间，让 x-axis 自然延展到 iter 末尾让用户看到）
    iter_end_shift = 0.0
    if collapse_gap and iter_end_events:
        iter_end_min_orig = min(e.start for e in iter_end_events)
        # 当前 layer bwd_end 经 shift 后的位置 + 1ms gap
        if bwd_events:
            bwd_end_after_shift = max(e.end for e in bwd_events) + bwd_shift
        else:
            bwd_end_after_shift = fwd_end + fwd_shift + 1e-3
        iter_end_shift = (bwd_end_after_shift + 1e-3) - iter_end_min_orig

    def adjusted_time(e, t: float) -> float:
        if collapse_gap:
            if id(e) in iter_end_ids:
                return t + iter_end_shift
            if e.phase in ("bwd", "recompute"):
                return t + bwd_shift
            # fwd / embed / lm_head: 应用 fwd_shift 把 fwd 起点拉到 1ms 左边距
            return t + fwd_shift
        return t

    # ─── 计算当前 layer fwd / bwd 双窗口（RAW wall-clock）──────────────────
    # collapse_gap=False：直接 RAW 时间窗 [t_min..t_max]，所有 overlap 画原位
    # collapse_gap=True：fwd 段 [t_fwd_min..t_fwd_max] + bwd 段（平移 bwd_shift）。
    #   先用 RAW 过滤 overlap（落在 fwd 或 bwd 物理时间窗内），再按段映射到
    #   collapse 视图坐标。完全在中间 gap 内（1000ms+ 的其它 layer fwd ramp）
    #   不显示——gap 在 collapse 视图被隐藏，里面的 event 物理上跟当前 layer 不相邻。
    t_fwd_min = min((e.start for e in fwd_events), default=None)
    t_fwd_max = max((e.end for e in fwd_events), default=None)
    t_bwd_min = min((e.start for e in bwd_events), default=None)
    t_bwd_max = max((e.end for e in bwd_events), default=None)

    # ─── Buffer 扩展窗口（让前后 layer 在边界处用灰色"衔接"显示）─────
    # 用户反馈：当前 layer 的 ZeRO-3 AG/RS 在 fwd/bwd 边界时应该跟前后 layer
    # 的计算/通信掩盖。希望图里前后 layer 也以灰色"显示一部分"，让视觉上当前
    # layer 跟前后 layer 是衔接的。
    #
    # Buffer 按 UI 选项 overlap_buffer_ratio 控制（30% / 100% / 250%）。
    # distance-aware 灰度调色板（见下方 GRAY_BY_DISTANCE）让 L±1 深灰、L±2 中灰、
    # L±3+ 浅灰，视觉区分远近。
    # 方向规则：
    #   collapse_gap=False（真实 wall-clock）：fwd / bwd 四个方向都扩
    #   collapse_gap=True（fwd|gap|bwd 紧凑视图）：只向**外**扩（fwd 左边 +
    #     bwd 右边）—— 内部 fwd 右 / bwd 左已被 L 自己的 fwd→bwd transition
    #     占用，再扩会视觉重叠
    fwd_dur = (t_fwd_max - t_fwd_min) if t_fwd_min is not None else 0.0
    bwd_dur = (t_bwd_max - t_bwd_min) if t_bwd_min is not None else 0.0
    BUFFER_MIN_SEC = 2.0e-3
    buf_fwd = max(BUFFER_MIN_SEC, overlap_buffer_ratio * fwd_dur)
    buf_bwd = max(BUFFER_MIN_SEC, overlap_buffer_ratio * bwd_dur)
    # 内部边界 buffer（collapse_gap=True 时为 0 避免跟 L 自身 transition 视觉冲突）
    buf_fwd_right = 0.0 if collapse_gap else buf_fwd
    buf_bwd_left = 0.0 if collapse_gap else buf_bwd

    ext_fwd_min = (t_fwd_min - buf_fwd) if t_fwd_min is not None else None
    ext_fwd_max = (t_fwd_max + buf_fwd_right) if t_fwd_max is not None else None
    ext_bwd_min = (t_bwd_min - buf_bwd_left) if t_bwd_min is not None else None
    ext_bwd_max = (t_bwd_max + buf_bwd) if t_bwd_max is not None else None

    # ─── 收集相邻 layer 跟当前 layer 时间窗重叠的事件（灰色背景）─────
    # 用例：ZeRO-3 AG/RS prefetch 跨 layer overlap、DualPipe cross-mb 并发等
    # 这些事件渲染时用灰色 + opacity 0.45，先画（在底层），让 current layer 的
    # 实色 bar 覆盖在上面。
    # 数据结构：list of (event, elayer_idx, render_start_sec, render_end_sec)
    # render_*_sec 是已经按 collapse_gap 规则映射好的时间，渲染直接用。
    overlap_events: list = []
    if show_overlap_context:
        def _intersect(a_start, a_end, b_start, b_end):
            """[a_s, a_e] 跟 [b_s, b_e] 交集，无交集返 None。

            用 inclusive `<=`：边界相切（如 L+1 ZeRO-3 AG 起点 == L fwd 末端，
            零延迟 prefetch）也算"重叠"——这些紧邻 event 是 simulator 期望的
            优化 pattern，应该可见。
            """
            s = max(a_start, b_start)
            e_ = min(a_end, b_end)
            return (s, e_) if s <= e_ else None

        for e in result.timeline:
            if (e.extras.get("mb_idx") != mb_idx
                    or e.extras.get("stage_idx") != stage_idx):
                continue
            elayer = _layer_idx_from_name(e.name)
            if elayer is None or elayer == layer_idx:
                continue   # 跳过当前 layer + 没 layer id 的（embed/lm_head 等）

            # 截到 fwd 段**扩展**窗内的部分（如有）。collapse_gap=True 时 fwd 整段
            # 平移 fwd_shift（把 fwd 起点拉到 1ms 左边距），相邻 layer 的 overlap
            # 事件也要跟着 fwd_shift 走才能保持视觉对齐。collapse_gap=False 时
            # fwd_shift=0 等价于原位。
            if ext_fwd_min is not None:
                isect = _intersect(e.start, e.end, ext_fwd_min, ext_fwd_max)
                if isect:
                    overlap_events.append((
                        e, elayer,
                        isect[0] + fwd_shift,
                        isect[1] + fwd_shift,
                    ))
            # 截到 bwd 段**扩展**窗内的部分（如有），加 bwd_shift（collapse_gap=False 时
            # bwd_shift=0，等价于原位；collapse_gap=True 时 bwd_shift 把 bwd 段
            # 紧贴 fwd 末尾）
            if ext_bwd_min is not None:
                isect = _intersect(e.start, e.end, ext_bwd_min, ext_bwd_max)
                if isect:
                    overlap_events.append((
                        e, elayer,
                        isect[0] + bwd_shift,
                        isect[1] + bwd_shift,
                    ))

    # ─── 把相邻 layer 事件也分到 stream sub-row（用于 y 轴扩展）─────
    # 注意：current layer 的 visible_rows 已经计算过；overlap events 可能引入
    # 当前 layer 没用到的 sub-row（如 L 是 dense layer 没 EP-A2A 行，但 L+1 是
    # MoE layer 它的 EP-A2A 落在 L 时间窗内）→ 需要加这些行
    overlap_row_names: set[str] = set()
    for entry in overlap_events:
        e = entry[0]
        if e.node_type == "comm":
            sub = comm_subrow(e)
        else:
            sub = e.stream
        overlap_row_names.add(sub)
    # 把 overlap 引入的新 row 补到 visible_rows（按 PER_LAYER_ROWS 原始顺序）
    for r in PER_LAYER_ROWS:
        if r in overlap_row_names and r not in visible_rows:
            visible_rows.append(r)
    if "comm-other" in overlap_row_names and "comm-other" not in visible_rows:
        visible_rows.append("comm-other")

    # ─── 画 Plotly horizontal Gantt ─────
    fig = go.Figure()

    # **占位 trace** — 给 visible_rows 里每一行加一个零宽 / 透明 bar，确保
    # Plotly 把所有 row 都注册到 y-axis category 里。否则 categoryorder="array"
    # 只会排序"出现在数据里的 category"，空 row（如 ZeRO-AG when zero<3）会
    # 直接消失 —— 这是用户反馈"checkbox 勾了但空行还是不显示"的根因。
    #
    # 占位条件：base=0, x=0, opacity=0 → 视觉完全不可见，但 y='ROW_LABEL'
    # 让该 row 在 y-axis 上分到位置。
    placeholder_ys = [PER_LAYER_ROW_LABEL.get(r, r) for r in visible_rows]
    fig.add_trace(go.Bar(
        x=[0] * len(placeholder_ys),
        base=[0] * len(placeholder_ys),
        y=placeholder_ys,
        orientation="h",
        marker=dict(color="rgba(0,0,0,0)", line=dict(width=0)),
        opacity=0,
        hoverinfo="skip",
        showlegend=False,
        name="_row_placeholder",
    ))

    # **先画相邻 layer 事件（distance-aware 灰色 + 半透明）**，让当前 layer 的
    # 实色 bar 在 z 序覆盖上面。
    #
    # 灰度调色板按 |elayer - layer_idx| 距离区分远近：
    #   distance=1 (直接相邻 L±1): 深灰 + 较高不透明度（最相关）
    #   distance=2 (跨 2 layer):    中灰 + 中等不透明度
    #   distance=3 (跨 3 layer):    偏浅 + 较低不透明度
    #   distance≥4 (远):            最浅 + 最低不透明度
    GRAY_BY_DISTANCE = {
        1: ("#616161", 0.60),   # 深灰：直接前后 layer，最相关
        2: ("#9E9E9E", 0.45),   # 中灰：跨 2 layer
        3: ("#BDBDBD", 0.35),   # 偏浅：跨 3 layer
    }
    GRAY_FAR = ("#E0E0E0", 0.25)   # ≥ 4 layer 远端：最浅
    # 边界相切（如 L+1 ZeRO-3 AG start == L fwd end）的"零延迟 prefetch"事件
    # 截到 layer 窗内只剩 0-dur，渲染时会消失。给一个 minimum visual width 让它
    # 也能被看见（用户主要关心"有没有这事"而非精确占用）。
    MIN_OVERLAP_VIS_MS = 0.05
    # 排序：远 → 近，让近 layer 的 bar 渲染在远 layer 之上（多 layer 重叠时近的
    # 不被远的覆盖）
    overlap_events.sort(key=lambda x: -abs(x[1] - layer_idx))
    for e, elayer, render_start_sec, render_end_sec in overlap_events:
        if e.node_type == "comm":
            row_name = comm_subrow(e)
        else:
            row_name = e.stream
        start_ms = render_start_sec * 1e3
        dur_ms = max(render_end_sec - render_start_sec, 0) * 1e3
        # 0 dur (边界相切) 给一个 minimum width 让它可见
        if dur_ms < MIN_OVERLAP_VIS_MS:
            dur_ms = MIN_OVERLAP_VIS_MS
        short = op_short_name(e.name)
        distance = abs(elayer - layer_idx)
        layer_pos = "↤" if elayer < layer_idx else "↦"   # L-n vs L+n 指示
        gray_color, gray_opacity = GRAY_BY_DISTANCE.get(distance, GRAY_FAR)
        raw_dur = (e.end - e.start) * 1e3
        clipped_note = ""
        if dur_ms + 1e-6 < raw_dur:
            clipped_note = f" (截到 layer 窗内 {dur_ms:.3f}/{raw_dur:.3f}ms)"
        hover_overlap = (
            f"<b>[L{elayer} 重叠]</b> {e.name}<br>"
            f"distance from L{layer_idx}: {layer_pos} {distance} layer<br>"
            f"phase: {e.phase} | stream: {e.stream}<br>"
            f"op_class: {e.op_class}<br>"
            f"render start: {start_ms:.3f} ms · render dur: {dur_ms:.3f} ms"
            f"{clipped_note}<br>"
            f"wall-clock raw: [{e.start*1e3:.3f}, {e.end*1e3:.3f}] ms"
        )
        if e.node_type == "comm":
            nominal = float(e.extras.get("nominal_dur", e.end - e.start)) * 1e3
            hover_overlap += f"<br>nominal: {nominal:.3f} ms"
        # 远 layer 文本省略 op 名（避免视觉过密），只标 layer idx
        if distance <= 1:
            text_label = f"{layer_pos}L{elayer}·{short}"
        elif distance <= 2:
            text_label = f"{layer_pos}L{elayer}"
        else:
            text_label = ""   # 远 layer 只看颜色，hover 查详情
        fig.add_trace(go.Bar(
            base=[start_ms],
            x=[dur_ms],
            y=[PER_LAYER_ROW_LABEL.get(row_name, row_name)],
            orientation="h",
            marker=dict(
                color=gray_color,
                line=dict(color="white", width=0.3),
            ),
            opacity=gray_opacity,
            hovertext=hover_overlap,
            hoverinfo="text",
            text=[text_label] if dur_ms > 0.4 else [""],
            textposition="inside",
            textfont=dict(size=8, color="white"),
            showlegend=False,
            name=f"L{elayer}-overlap-d{distance}",
        ))

    for row_name in visible_rows:
        for e in rows[row_name]:
            is_iter_end = id(e) in iter_end_ids
            bound = classify_bound(e)
            color = BOUND_COLOR[bound]
            short = op_short_name(e.name)
            start_ms = adjusted_time(e, e.start) * 1e3
            dur_ms = max((e.end - e.start), 0) * 1e3

            # phase 标签（iter-end 用 ⏹ 跟普通 bwd 区分）
            if is_iter_end:
                phase_marker = "⏹"   # iter-end / 末段同步
            elif e.phase in ("fwd", "embed", "lm_head"):
                phase_marker = "↑"
            elif e.phase in ("bwd", "recompute"):
                phase_marker = "↓"
            else:
                phase_marker = ""

            hover = (
                f"<b>{e.name}</b><br>"
                f"phase: {e.phase} | stream: {e.stream}<br>"
                f"op_class: {e.op_class} | bound: <b>{bound}</b><br>"
                f"start: {start_ms:.3f} ms (wall-clock {e.start*1e3:.1f} ms)<br>"
                f"duration: {dur_ms:.3f} ms"
            )
            # **DD (2026-05)**: recompute 节点显示 layer 信息让用户知道是哪层 recompute
            if e.phase == "recompute" and e.extras:
                re_layer = e.extras.get("recompute_layer_idx")
                re_mode = e.extras.get("recompute_mode")
                if re_layer is not None:
                    hover += (
                        f"<br>recompute layer: <b>L{re_layer}</b> | "
                        f"mode: {re_mode}"
                    )
            if is_iter_end:
                iter_end_note = (
                    f"<br><i>不属于 L{layer_idx}；视图为紧凑显示已位移到 layer "
                    f"bwd 之后（real wall-clock: {e.start*1e3:.1f} ms）</i>"
                    if collapse_gap
                    else f"<br><i>不属于 L{layer_idx}（iter-end 系统事件）</i>"
                )
                hover = f"<b>⏹ iter-end 系统事件</b><br>{hover}{iter_end_note}"
            if e.node_type == "comm":
                # ── Comm 事件：加 nominal/overlap/scope/algo + **有效带宽 + CBU** ──
                nominal_dur_s = float(e.extras.get("nominal_dur", e.end - e.start))
                nominal_dur_ms = nominal_dur_s * 1e3
                overlap = float(e.extras.get("overlap_factor", 0))
                algorithm = e.extras.get("algorithm", "?")
                scope = e.extras.get("resolved_scope", "?")
                hover += (
                    f"<br>nominal: {nominal_dur_ms:.3f} ms | overlap: {overlap:.2f}<br>"
                    f"scope: {scope} | algo: {algorithm}"
                )
                # 算 有效算法带宽 + CBU（跟 op_utilization 一致）
                nominal_bytes = float(e.extras.get("nominal_bytes", e.mem_bytes))
                if nominal_dur_s > 0 and nominal_bytes > 0:
                    algo_bw_gbs = nominal_bytes / nominal_dur_s / 1e9
                    # CBU 分母：hier_* 用 inner tier，否则用 resolved_scope tier
                    target_tier_name = (
                        algorithm[len("hier_"):] if algorithm.startswith("hier_")
                        else scope
                    )
                    eff_bw = 0.0
                    if target_tier_name:
                        tier = next(
                            (t for t in cluster.tiers() if t.name == target_tier_name),
                            None,
                        )
                        if tier is not None:
                            eff_bw = tier.effective_bandwidth
                    if eff_bw > 0:
                        cbu_pct = nominal_bytes / (nominal_dur_s * eff_bw) * 100
                        hover += (
                            f"<br>有效带宽: <b>{algo_bw_gbs:.1f} GB/s</b> | "
                            f"CBU: <b>{cbu_pct:.1f}%</b> "
                            f"(总线 peak: {eff_bw/1e9:.0f} GB/s)"
                        )
                    else:
                        hover += f"<br>有效带宽: <b>{algo_bw_gbs:.1f} GB/s</b>"
            else:
                # ── Compute 事件 (cube/FA/vector)：加 MFU + MBU ──
                dur_s = e.end - e.start
                if dur_s > 0:
                    dtype = e.extras.get("dtype", "bf16")
                    spec = cluster.nodes[0].gpu_specs
                    # peak FLOPs by dtype
                    if dtype == "fp8" and spec.fp8_tflops is not None:
                        peak_f = spec.fp8_tflops * 1e12
                    elif dtype == "fp4" and getattr(spec, "fp4_tflops", None) is not None:
                        peak_f = spec.fp4_tflops * 1e12
                    elif dtype in ("bf16", "fp16"):
                        peak_f = spec.fp16_tflops * 1e12
                    elif dtype == "fp32":
                        peak_f = spec.fp32_tflops * 1e12
                    else:
                        peak_f = spec.fp16_tflops * 1e12
                    mfu_pct = (e.flops_useful / (dur_s * peak_f) * 100
                               if peak_f > 0 else 0.0)
                    # MBU 用 max(R, W) / (dur × BW) 而不是 (R+W) / (dur × BW)。
                    # 因为 HBM 控制器 R/W 双工，critical-path 上只看较慢方向；
                    # 用 R+W 会让对称 R=W 算子（rmsnorm 等）MBU >100%（虚高）。
                    # max(R,W) 让 MBU ≤ 100% 物理可解释。
                    mem_r = e.extras.get("mem_read_bytes")
                    mem_w = e.extras.get("mem_write_bytes")
                    if mem_r is not None and mem_w is not None:
                        mem_critical = max(mem_r, mem_w)
                    else:
                        # 老 event 没 R/W 分量，fallback: 用 mem_bytes/2 作 max 估计
                        mem_critical = e.mem_bytes / 2.0
                    mbu_pct = (mem_critical / (dur_s * spec.memory_bandwidth) * 100
                               if spec.memory_bandwidth > 0 else 0.0)
                    hover += (
                        f"<br>MFU: <b>{mfu_pct:.1f}%</b> "
                        f"(peak {peak_f/1e12:.0f} TFLOPS @ {dtype}) | "
                        f"MBU: <b>{mbu_pct:.1f}%</b> "
                        f"(HBM {spec.memory_bandwidth/1e12:.1f} TB/s)"
                    )

            # iter-end 事件 opacity 略低 + 加白色边框，视觉上跟 layer 自身的 comm
            # 事件分得更开（这是 iter-level 信息，不是 layer 内部的）
            bar_marker = (
                dict(
                    color=color,
                    line=dict(color="#FFD700", width=1.2),   # 金色边框
                    pattern=dict(shape=".", fgcolor="white", size=2, solidity=0.2),
                )
                if is_iter_end
                else dict(color=color, line=dict(color="white", width=0.5))
            )
            bar_text = (
                short + phase_marker
                if (dur_ms > 0.3 or is_iter_end)
                else ""
            )

            # exposed bar (实色)
            fig.add_trace(go.Bar(
                base=[start_ms],
                x=[max(dur_ms, 0.3) if is_iter_end else dur_ms],  # iter-end min 宽 0.3ms 可见
                y=[PER_LAYER_ROW_LABEL.get(row_name, row_name)],
                orientation="h",
                marker=bar_marker,
                opacity=0.85 if is_iter_end else 1.0,
                hovertext=hover,
                hoverinfo="text",
                text=[bar_text],
                textposition="inside",
                textfont=dict(size=9, color="white"),
                showlegend=False,
                name=row_name,
            ))

            # hidden bar (斜纹叠加) — 仅 comm event，且**跳过 iter-end 事件**：
            # iter-end ZeRO-2 RS/AG nominal ~109ms 远超 per-layer 视图（~10-20ms），
            # 画出来会盖满整个视图。这些事件的 hidden time 在 iter-level Gantt 看就够。
            if e.node_type == "comm" and not is_iter_end:
                nominal_sec = float(e.extras.get("nominal_dur", e.end - e.start))
                exposed_sec = e.end - e.start
                hidden_sec = max(0.0, nominal_sec - exposed_sec)
                if hidden_sec > 0:
                    hidden_ms = hidden_sec * 1e3
                    fig.add_trace(go.Bar(
                        base=[start_ms + dur_ms],
                        x=[hidden_ms],
                        y=[PER_LAYER_ROW_LABEL.get(row_name, row_name)],
                        orientation="h",
                        marker=dict(
                            color=color,
                            pattern=dict(shape="/", fgcolor="white", size=4, solidity=0.4),
                            line=dict(color="white", width=0.3),
                        ),
                        hovertext=(
                            f"hidden by compute: {hidden_ms:.3f} ms<br>"
                            f"(nominal {nominal_sec*1e3:.3f} ms - "
                            f"exposed {exposed_sec*1e3:.3f} ms)"
                        ),
                        hoverinfo="text",
                        opacity=0.55,
                        showlegend=False,
                    ))

    # ─── Layout ─────
    iter_label = (
        f"Layer L{layer_idx} ({'MoE' if model.is_moe and model.is_layer_moe(layer_idx) else 'dense'}) "
        f"· mb{mb_idx} / stage{stage_idx}"
    )
    if collapse_gap:
        iter_label += "  · fwd/bwd 合并（gap 隐藏）"
    fig.update_layout(
        title=iter_label,
        barmode="overlay",
        height=max(280, 38 * len(visible_rows) + 100),
        margin=dict(l=10, r=10, t=50, b=40),
        xaxis_title="时间 (ms)",
        yaxis=dict(
            categoryorder="array",
            categoryarray=[PER_LAYER_ROW_LABEL.get(r, r) for r in visible_rows][::-1],
        ),
        bargap=0.15,
    )
    st.plotly_chart(fig, width="stretch", key=f"{key_prefix}_pl_gantt")

    # ─── Summary metrics ─────
    sum_compute = sum(
        (e.end - e.start) for e in layer_events
        if e.node_type != "comm" and classify_bound(e) == "compute"
    ) * 1e3
    sum_memory = sum(
        (e.end - e.start) for e in layer_events if classify_bound(e) == "memory"
    ) * 1e3
    sum_comm_exposed = sum(
        (e.end - e.start) for e in layer_events if e.node_type == "comm"
    ) * 1e3
    sum_comm_hidden = sum(
        max(0, float(e.extras.get("nominal_dur", e.end - e.start)) - (e.end - e.start))
        for e in layer_events if e.node_type == "comm"
    ) * 1e3
    fwd_dur = (max((e.end for e in fwd_events), default=0)
               - min((e.start for e in fwd_events), default=0)) * 1e3 if fwd_events else 0
    bwd_dur = (max((e.end for e in bwd_events), default=0)
               - min((e.start for e in bwd_events), default=0)) * 1e3 if bwd_events else 0

    mc1, mc2, mc3, mc4 = st.columns(4)
    mc1.metric("Compute-bound", f"{sum_compute:.2f} ms")
    mc2.metric("Memory-bound", f"{sum_memory:.2f} ms")
    mc3.metric("Comm exposed", f"{sum_comm_exposed:.2f} ms")
    mc4.metric("Comm hidden", f"{sum_comm_hidden:.2f} ms")
    st.caption(
        f"📊 L{layer_idx} 内部：fwd span = {fwd_dur:.1f} ms · bwd span = {bwd_dur:.1f} ms · "
        f"events = {len(layer_events)} · 显示 row = {len(visible_rows)}"
    )

    # ─── 详细 events 表 ─────
    with st.expander(f"📋 L{layer_idx} 全部 events 表（{len(layer_events)} 行）", expanded=False):
        table = []
        for e in sorted(layer_events, key=lambda x: x.start):
            row_name = comm_subrow(e) if e.node_type == "comm" else e.stream
            bound = classify_bound(e)
            table.append({
                "t_start (ms)": f"{adjusted_time(e, e.start)*1e3:.3f}",
                "duration (ms)": f"{(e.end-e.start)*1e3:.3f}",
                "row": row_name,
                "phase": e.phase,
                "op": op_short_name(e.name),
                "bound": bound,
                "scope": str(e.extras.get("resolved_scope", "—") or "—"),
                "algorithm": str(e.extras.get("algorithm", "—") or "—"),
            })
        st.dataframe(
            table, width="stretch",
            height=min(36 * (len(table) + 1) + 10, 520),
        )


if __name__ == "__main__":
    st.set_page_config(page_title="Timeline (单 rank profiler)", layout="wide")
    st.title("Timeline (单 rank profiler 风格)")
    render()
