"""通信分解 dashboard —— 模仿 memory.py 的 per-component / per-stage 结构。

数据来源：跑一次 simulator → 从 result.timeline 提取所有 comm 事件 → 多维聚合。
"""

from __future__ import annotations

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from llmperf.configs.cluster_configs import CLUSTER_REGISTRY
from llmperf.configs.model_configs import MODEL_REGISTRY
from llmperf.dashboards.common import (
    COLORS,
    COMM_DIM_COLORS,
    COMM_OP_COLORS,
    cluster_default_index,
    comm_dim_color,
    comm_op_color,
    comm_tier_color,
    fmt_bytes,
    fmt_time,
    get_shared_config,
    model_default_index,
)
from llmperf.models.comm_breakdown import (
    CommBreakdown,
    estimate,
    format_rank_group_example,
)


def render(key_prefix: str = "comm_br") -> None:
    st.subheader("通信分解 (per-iter)")
    st.caption(
        "把整 iter 的 collective 通信按 op / 并行维度 / 拓扑 tier / phase 四个维度拆开 + "
        "时间轴 Gantt 看每个 collective 的起始/结束。**数据源**：模拟器跑完之后从 "
        "timeline 提取所有 comm 事件。"
    )

    shared = get_shared_config()
    if shared is not None:
        model_name, cluster_name, strategy, _rationale = shared
        st.caption("**使用左侧 sidebar 全局配置**（改配置请在 sidebar）")
        _render(key_prefix, model_name, cluster_name, strategy)
        return

    c1, c2 = st.columns(2)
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

    st.info(
        "未通过 sidebar 共享配置 — 用 auto_pick 启发式默认 strategy。"
        "完整 strategy 调节请通过 app.py 主 sidebar。"
    )
    from llmperf.core.strategy_search import auto_pick

    auto = auto_pick(MODEL_REGISTRY[model_name], CLUSTER_REGISTRY[cluster_name])
    _render(key_prefix, model_name, cluster_name, auto.strategy)


@st.cache_data(show_spinner="跑 simulator 提取 comm timeline...")
def _cached_estimate(model_name: str, cluster_name: str, strategy_dict: dict):
    """缓存 estimate 结果：(model, cluster, strategy_dict) → CommBreakdown."""
    from llmperf.configs.parallel_configs import ParallelStrategy

    model = MODEL_REGISTRY[model_name]
    cluster = CLUSTER_REGISTRY[cluster_name]
    strategy = ParallelStrategy(**strategy_dict)
    return estimate(model, cluster, strategy)


def _render(key_prefix: str, model_name: str, cluster_name: str, strategy) -> None:
    try:
        bd = _cached_estimate(model_name, cluster_name, strategy.model_dump())
    except Exception as e:
        st.error(f"通信分解失败: {e}")
        return

    if not bd.calls:
        st.warning("当前配置没有产生任何 collective（attn_dp=tp=pp=ep=1）。改配置后再来。")
        return

    # ─── 顶部 4 metric ───
    _render_top_metrics(bd)

    # ─── 时间轴 Gantt ───
    st.markdown("---")
    st.markdown("### 时间轴 Gantt（每个 collective 一条）")
    st.caption("用户重点视图：清楚看到每个 collective **从哪到哪、持续多久、跟 compute 重叠多少**。")
    _render_timeline(bd, key_prefix)

    # ─── 4 维度堆叠条 ───
    st.markdown("---")
    st.markdown("### 多维度拆解")
    cc1, cc2 = st.columns(2)
    with cc1:
        st.markdown("**按 collective op**")
        _render_bar_by_op(bd)
    with cc2:
        st.markdown("**按并行维度**")
        _render_bar_by_dim(bd)

    cc3, cc4 = st.columns(2)
    with cc3:
        st.markdown("**按拓扑 tier**")
        _render_bar_by_scope(bd)
    with cc4:
        st.markdown("**按 phase**")
        _render_bar_by_phase(bd)

    # ─── 带宽利用率表 ───
    st.markdown("---")
    st.markdown("### Tier 带宽利用率")
    _render_bw_table(bd)

    # ─── 明细表 drill-down ───
    st.markdown("---")
    with st.expander("📋 全量明细表（per-call drill-down）", expanded=False):
        _render_call_table(bd)

    # ─── caption ───
    st.caption(
        "**总 comm** = Σ 每个 collective 的 wall-clock（不同 stage / mb 同时发的会重复计）；"
        "**exposed comm** = critical-path 上未被任何 compute 覆盖的 comm 时长（这是真正"
        "拖慢 iter_time 的部分）。**Rank group example** 是这类 collective 里 *第 1 组* "
        "的参与 rank 列表，集群里同时存在 N_groups 组。"
    )


# ─────────────────────── individual sub-views ───────────────────────


def _render_top_metrics(bd: CommBreakdown) -> None:
    iter_ms = bd.iter_time * 1000
    total_ms = bd.total_comm_time * 1000
    exposed_ms = bd.exposed_comm_time * 1000
    bytes_str = fmt_bytes(bd.total_bytes)

    exposed_pct = bd.exposed_comm_time / bd.iter_time * 100 if bd.iter_time else 0
    if exposed_pct < 20:
        color = COLORS["high"]
        zh = "通信代价低"
    elif exposed_pct < 40:
        color = COLORS["medium"]
        zh = "通信偏多"
    else:
        color = COLORS["low"]
        zh = "通信瓶颈"

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("iter_time", fmt_time(bd.iter_time))
    m2.metric(
        "总 comm 时长",
        fmt_time(bd.total_comm_time),
        f"{total_ms/iter_ms*100:.1f}% × iter (Σ 不去重)",
    )
    m3.markdown(
        f"**Exposed comm**  \n"
        f"<span style='font-size:24px;font-weight:600'>{fmt_time(bd.exposed_comm_time)}</span>"
        f"  \n<span style='color:{color}'>{exposed_pct:.1f}% × iter — {zh}</span>",
        unsafe_allow_html=True,
    )
    m4.metric("总通信量", bytes_str, f"{len(bd.calls)} calls")


def _render_timeline(bd: CommBreakdown, key_prefix: str) -> None:
    group_by = st.radio(
        "分组维度",
        options=["按并行维度 (dim)", "按 op", "按拓扑 tier"],
        index=0,
        horizontal=True,
        key=f"{key_prefix}_tl_group",
    )
    if group_by.startswith("按并行"):
        cat_key, color_fn = "dim", comm_dim_color
    elif group_by == "按 op":
        cat_key, color_fn = "op", comm_op_color
    else:
        cat_key, color_fn = "scope", comm_tier_color

    # 限制条目：>2000 时按 duration 取 top-N 避免 plotly 卡死
    calls = bd.calls
    truncated = False
    if len(calls) > 2000:
        calls = sorted(calls, key=lambda c: -c.duration)[:2000]
        truncated = True

    fig = go.Figure()
    # 用 plotly.express 风格的 Gantt，但 go.Bar 手画更好控色
    bars_by_cat: dict[str, list] = {}
    for c in calls:
        cat = getattr(c, cat_key)
        bars_by_cat.setdefault(cat, []).append(c)

    # y 轴：每个分类一行；同一分类多 call 用 offset 微抖（这里直接同一行用透明度叠加）
    cat_order = sorted(bars_by_cat.keys())
    for cat in cat_order:
        cs = bars_by_cat[cat]
        starts = [c.start * 1000 for c in cs]
        widths = [(c.end - c.start) * 1000 for c in cs]
        hovers = [
            f"<b>{c.name}</b><br>"
            f"op={c.op} | dim={c.dim} | scope={c.scope}<br>"
            f"algorithm={c.algorithm}<br>"
            f"bytes/rank={fmt_bytes(c.bytes_per_rank)} | n_ranks={c.n_ranks}<br>"
            f"group: {format_rank_group_example(c.rank_group_example)} ({c.n_groups} groups total)<br>"
            f"duration={fmt_time(c.duration)} | nominal={fmt_time(c.nominal_duration)}<br>"
            f"overlap={c.overlap_factor*100:.0f}% | phase={c.phase}"
            for c in cs
        ]
        fig.add_trace(go.Bar(
            x=widths,
            y=[cat] * len(cs),
            base=starts,
            orientation="h",
            marker={"color": color_fn(cat), "line": {"width": 0}},
            hovertext=hovers,
            hoverinfo="text",
            name=cat,
            showlegend=False,
        ))

    # iter_time 红虚线
    fig.add_vline(
        x=bd.iter_time * 1000,
        line={"color": COLORS["low"], "dash": "dash", "width": 1.5},
        annotation_text=f"iter_end = {fmt_time(bd.iter_time)}",
        annotation_position="top",
    )

    fig.update_layout(
        barmode="overlay",
        height=80 + 32 * max(len(cat_order), 3),
        margin=dict(l=10, r=10, t=20, b=40),
        xaxis_title="time (ms)",
        yaxis_title=cat_key,
        plot_bgcolor="white",
    )
    fig.update_xaxes(showgrid=True, gridcolor="#ECEFF1")
    fig.update_yaxes(showgrid=False, autorange="reversed")
    st.plotly_chart(fig, use_container_width=True, key=f"{key_prefix}_tl")

    if truncated:
        st.caption(f"⚠️ 共 {len(bd.calls)} 个 collective，仅展示 duration top 2000 条。")


def _bar_chart_for(
    data: dict, color_fn, fig_key: str, sort_desc: bool = True,
) -> None:
    """通用：把 {cat: stats} 画成横条 + 数字标签。"""
    if not data:
        st.caption("（无数据）")
        return
    items = list(data.items())
    if sort_desc:
        items.sort(key=lambda kv: -kv[1].time)
    cats = [k for k, _ in items]
    times_ms = [v.time * 1000 for _, v in items]
    labels = [
        f"{fmt_time(v.time)}  ({v.calls} calls, {fmt_bytes(v.bytes)})"
        for _, v in items
    ]
    fig = go.Figure(go.Bar(
        x=times_ms, y=cats, orientation="h",
        marker={"color": [color_fn(c) for c in cats]},
        text=labels,
        # auto = plotly 在条够宽时塞 inside，太窄时 outside —— 避免标签
        # 跑到 plot area 之外被裁
        textposition="auto",
        insidetextanchor="end",       # 内嵌时贴右边缘，紧挨着 bar tip
        cliponaxis=False,             # 越界也不裁
        hovertemplate="%{y}: %{x:.2f} ms<extra></extra>",
    ))
    # 给 x 轴右侧留 ~35% 空间装 outside 标签，避免长标签被画面右边缘裁
    x_max = max(times_ms) if times_ms else 1.0
    fig.update_layout(
        height=80 + 30 * len(cats),
        margin=dict(l=10, r=20, t=20, b=30),
        xaxis_title="time (ms)",
        plot_bgcolor="white",
        showlegend=False,
        uniformtext={"mode": "show", "minsize": 11},
    )
    fig.update_xaxes(showgrid=True, gridcolor="#ECEFF1",
                     range=[0, x_max * 1.35])
    fig.update_yaxes(autorange="reversed")
    st.plotly_chart(fig, use_container_width=True, key=fig_key)


def _render_bar_by_op(bd: CommBreakdown) -> None:
    _bar_chart_for(bd.by_op, comm_op_color, "comm_by_op")


def _render_bar_by_dim(bd: CommBreakdown) -> None:
    _bar_chart_for(bd.by_dim, comm_dim_color, "comm_by_dim")


def _render_bar_by_scope(bd: CommBreakdown) -> None:
    _bar_chart_for(bd.by_scope, comm_tier_color, "comm_by_scope")


def _render_bar_by_phase(bd: CommBreakdown) -> None:
    # phase 没单独 palette，用 4 色循环
    phase_colors = {
        "fwd": "#1565C0", "bwd": "#EF6C00", "optim": "#6A1B9A",
        "embed": "#558B2F", "lm_head": "#0277BD", "recompute": "#9E9E9E",
    }
    _bar_chart_for(bd.by_phase, lambda p: phase_colors.get(p, "#757575"),
                   "comm_by_phase")


def _render_bw_table(bd: CommBreakdown) -> None:
    """按 tier 列出 bytes / time / achieved BW / peak BW / 利用率。"""
    if not bd.by_scope:
        return
    import pandas as pd

    rows = []
    for tier, stats in sorted(bd.by_scope.items(), key=lambda kv: -kv[1].time):
        peak_str = f"{stats.peak_bw/1e9:.1f} GB/s" if stats.peak_bw else "—"
        util_str = f"{stats.bw_util*100:.1f}%" if stats.bw_util is not None else "—"
        # 利用率颜色
        if stats.bw_util is None:
            util_color = ""
        elif stats.bw_util > 0.7:
            util_color = "background-color: #C8E6C9"   # 高利用率（绿）
        elif stats.bw_util > 0.3:
            util_color = "background-color: #FFF9C4"   # 中（黄）
        else:
            util_color = "background-color: #FFCDD2"   # 低（红）
        rows.append({
            "Tier": tier,
            "Calls": stats.calls,
            "Bytes (per rank, 总)": fmt_bytes(stats.bytes),
            "Time (wall-clock)": fmt_time(stats.time),
            "Nominal time": fmt_time(stats.nominal_time),
            "Achieved BW": f"{stats.achieved_bw/1e9:.1f} GB/s",
            "Peak BW": peak_str,
            "利用率": util_str,
            "_util_color": util_color,
        })
    df = pd.DataFrame(rows)

    # 简化版：直接 st.dataframe 不上色（streamlit 表格上色需要 styler，
    # 跟 use_container_width 配合不完美）
    st.dataframe(df.drop(columns=["_util_color"]), use_container_width=True, hide_index=True)


def _render_call_table(bd: CommBreakdown) -> None:
    """全量 call 明细表（按 duration 降序）。"""
    import pandas as pd

    sort_key = st.selectbox(
        "排序",
        options=["duration desc", "bytes desc", "start asc"],
        key="comm_calls_sort",
    )
    calls = list(bd.calls)
    if sort_key.startswith("duration"):
        calls.sort(key=lambda c: -c.duration)
    elif sort_key.startswith("bytes"):
        calls.sort(key=lambda c: -c.bytes_per_rank)
    else:
        calls.sort(key=lambda c: c.start)

    rows = []
    for c in calls[:500]:    # 上限 500 行，避免 streamlit 卡死
        rows.append({
            "name": c.name,
            "op": c.op,
            "dim": c.dim,
            "scope": c.scope,
            "algo": c.algorithm,
            "bytes/rank": fmt_bytes(c.bytes_per_rank),
            "n_ranks": c.n_ranks,
            "rank_group": format_rank_group_example(c.rank_group_example),
            "n_groups": c.n_groups,
            "start (ms)": round(c.start * 1000, 3),
            "duration (ms)": round(c.duration * 1000, 3),
            "nominal (ms)": round(c.nominal_duration * 1000, 3),
            "overlap": f"{c.overlap_factor*100:.0f}%",
            "phase": c.phase,
            "layer": c.layer_idx,
            "mb": c.mb_idx,
            "stage": c.stage_idx,
        })
    df = pd.DataFrame(rows)
    st.dataframe(df, use_container_width=True, hide_index=True, height=400)
    if len(bd.calls) > 500:
        st.caption(f"⚠️ 共 {len(bd.calls)} 条，仅展示前 500 行。")


if __name__ == "__main__":
    st.set_page_config(page_title="通信分解", layout="wide")
    st.title("通信分解")
    render()
