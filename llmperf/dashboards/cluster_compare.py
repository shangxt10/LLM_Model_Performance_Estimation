"""集群对比拆解 dashboard — 回答"为什么这几个集群在同一个模型上性能差异这么大"。

数据流：
  1. 用户在 🏆 模型 × 集群总览 多选 2+ 集群 → 点"集群对比拆解 →" 按钮
  2. session_state["__cluster_compare_state__"] = {model, clusters, seq_len, mb}
  3. 本 tab 读取该 state，复用 overview 已缓存的仿真结果，拆 timeline
  4. 出多维对比表 + 可视化 + 自动归因小结

镜像 scripts/diagnose_mfu_960_vs_950.py 的 5 项分析，但放进 dashboard 让用户
任意挑 2-N 个集群做诊断。
"""

from __future__ import annotations

from typing import Any

import plotly.graph_objects as go
import streamlit as st

from llmperf.configs.model_configs import MODEL_REGISTRY
from llmperf.dashboards.common import COLORS, fmt_bytes, fmt_time

_STATE_KEY = "__cluster_compare_state__"

# Per-stream 配色（沿用 timeline.py 主调）
_STREAM_COLORS = {
    "tensorcore": "#2962FF",
    "flash_attn": "#00BFA5",
    "vector": "#00C853",
    "comm": "#D50000",
    "other": "#9E9E9E",
}

_PHASE_COLORS = {
    "fwd": "#1565C0",
    "bwd": "#EF6C00",
    "optim": "#6A1B9A",
    "embed": "#558B2F",
    "lm_head": "#0277BD",
    "recompute": "#9E9E9E",
    "bubble": "#C62828",
    "straggler": "#F9A825",
    "hbm_contention": "#827717",
}


def render(key_prefix: str = "cmpcl") -> None:
    st.subheader("集群对比拆解")
    st.caption(
        "解释 \"这些集群为什么在同一个模型上性能差异这么大\" —— "
        "per-stream busy / bubble / pipeline 结构 / phase 全维度对比。"
        "数据来自 🏆 总览 tab 已跑过的仿真（cache 复用）。"
    )

    state: dict[str, Any] | None = st.session_state.get(_STATE_KEY)
    if not state:
        st.info(
            "👉 请回到 **🏆 模型 × 集群总览** tab，在结果表里勾选 **2 个或更多** 集群，"
            "然后点 \"🔬 集群对比拆解 →\" 跳过来。"
        )
        return

    model_name = state["model"]
    cluster_names = state["clusters"]
    seq_len = state["seq_len"]
    micro_batch = state["micro_batch"]
    # 继承 overview 的 sweep_picks 配置。state 没有该字段时退化到 () = 单候选（auto_pick）
    sweep_picks_items_raw = state.get("sweep_picks_items", ())
    # tuple-of-tuples (hashable)；元素 (dim, values)
    sweep_picks_items: tuple[tuple[str, tuple], ...] = tuple(
        (dim, tuple(vals)) for dim, vals in sweep_picks_items_raw if vals
    )
    token_budget = int(state.get("token_budget", 64 * 1024 * 1024))

    if len(cluster_names) < 2:
        st.warning("少于 2 个集群，无法对比。请回总览 tab 多选几个。")
        return

    # 重用 overview 已缓存的仿真结果——cache key 包含 sweep_picks_items，所以
    # 同样的 picks 配置会复用 overview tab 的 cache，无需重跑 simulator
    from llmperf.dashboards.overview import _simulate_model_on_clusters
    from llmperf.configs.cluster_configs import CLUSTER_REGISTRY

    all_clusters = tuple(CLUSTER_REGISTRY.keys())
    all_rows = _simulate_model_on_clusters(
        model_name, seq_len, micro_batch, all_clusters,
        token_budget=token_budget,
        sweep_picks_items=sweep_picks_items,
    )
    rows = [r for r in all_rows if r["cluster"] in cluster_names and r.get("legal")]

    if not rows:
        st.error("所选集群全部 OOM / 不合法，没数据可比。")
        return

    # 元信息条 + override 徽章（基于 sweep_picks 内容）
    override_badges = []
    if sweep_picks_items:
        # 简短列举：dim=val1,val2
        picks_summary = "; ".join(
            f"{dim}={','.join(str(v) for v in vals)}"
            for dim, vals in sweep_picks_items
        )
        override_badges.append(f"🔬 Picks: {picks_summary}")
    else:
        override_badges.append("🏁 auto_pick 单候选（未开 sweep）")
    override_suffix = (
        "  ·  " + "  ·  ".join(override_badges) if override_badges else ""
    )
    st.markdown(
        f"### **{model_name}** × {len(rows)} 集群对比  ·  seq_len={seq_len}"
        f"{override_suffix}"
    )
    cols = st.columns(min(len(rows), 4))
    for i, r in enumerate(rows):
        with cols[i % 4]:
            st.markdown(
                f"**{r['cluster']}**  \n"
                f"strategy: tp={r['strategy']['tp']} pp={r['pp']} "
                f"attn_dp={r['strategy']['attn_dp']} ep={r['strategy'].get('ep') or 1} "
                f"m={r['num_microbatches']}",
            )

    # ─── A. 核心指标对比表 ───
    st.markdown("---")
    st.markdown("### A. 核心指标对比")
    _render_summary_table(rows)

    # ─── B. Per-stage stream busy 分组柱状图 ───
    st.markdown("---")
    st.markdown("### B. Per-stage busy 拆解（每个 stage 内时间去哪了）")
    st.caption(
        "把 timeline 累计时长除以 pp 得到每个 stage 内 4 个 stream 各占多少 ms。"
        "**这是公允的横向对比尺度**——不受 pp 大小影响。"
    )
    _render_stream_chart(rows)

    # ─── C. Pipeline 结构 ───
    st.markdown("---")
    st.markdown("### C. Pipeline 结构（auto_pick 给的策略）")
    st.caption(
        "pipeline_slots = m + pp - 1。slots 越多，cube 摊薄到的时间槽越多，"
        "MFU% 越难做高。这是同模型不同集群 MFU 不可比的核心原因。"
    )
    _render_pipeline_chart(rows)

    # ─── D. Phase breakdown ───
    st.markdown("---")
    st.markdown("### D. Phase breakdown（fwd / bwd / optim / bubble / ...）")
    _render_phase_chart(rows)

    # ─── E. Stream 时间利用率 ───
    st.markdown("---")
    st.markdown("### E. Stream 时间利用率（busy / iter，每集群一列）")
    st.caption(
        "把 per-stage busy 除以 iter 得到\"每个 stage 内多少时间该 stream 在干活\"。"
        "**这是公允的硬件利用率横向比**——cube 利用率 70% 的集群在喂硬件方面"
        "比 cube 利用率 40% 的集群强，跟 MFU% 无关。"
    )
    _render_stream_util_chart(rows)

    # ─── F. 算法利用率（MFU / HFU / MBU）─────────────
    st.markdown("---")
    st.markdown("### F. 算法利用率（MFU / HFU / MBU / MFU 算子推演）")
    st.caption(
        "MFU/HFU/MBU 是\"做了多少 useful 计算 / 硬件能给的 peak\"——"
        "**有用的尺度，但跨代际比较时分母（peak）不同，要谨慎解读**。"
    )
    _render_algo_util_chart(rows)

    # ─── G. 自动归因小结 ───
    st.markdown("---")
    st.markdown("### G. 自动归因小结")
    _render_auto_summary(rows)

    # ─── 清除按钮 ───
    st.markdown("---")
    if st.button("🗑️ 清除选择，回总览", key=f"{key_prefix}_clear"):
        st.session_state.pop(_STATE_KEY, None)
        st.session_state["__active_tab__"] = "ov"
        st.rerun()


# ─────────────────────── sub-views ───────────────────────


def _render_summary_table(rows: list[dict]) -> None:
    import pandas as pd

    df_rows = []
    for r in rows:
        # 单卡有效算力 = MFU(BF16) × BF16 peak
        eff_t = r["mfu_bf16_pct"] / 100 * r["bf16_peak_per_die_T"]
        df_rows.append({
            "集群": r["cluster"],
            "GPU 数": r["total_gpus"],
            "BF16 peak/die (T)": f"{r['bf16_peak_per_die_T']:.0f}",
            "策略 (pp×m=slots)": f"{r['pp']}×{r['num_microbatches']}={r['pp']+r['num_microbatches']-1}",
            "iter (ms)": f"{r['iter_time_p50_ms']:.0f}",
            "MFU(BF16) %": f"{r['mfu_bf16_pct']:.2f}",
            "单卡有效算力 (T)": f"{eff_t:.0f}",
            "ideal cube iter (ms)": f"{r['ideal_cube_iter_s']*1000:.0f}",
            "bubble %": f"{r['phase_breakdown_s'].get('bubble', 0) / max(r['iter_time_p50_ms']/1000, 1e-9) * 100:.2f}",
        })
    df = pd.DataFrame(df_rows)
    st.dataframe(df, width="stretch", hide_index=True, height=80 + 36 * len(df_rows))

    # 排序解释
    best_iter = min(rows, key=lambda r: r["iter_time_p50_ms"])
    best_mfu = max(rows, key=lambda r: r["mfu_bf16_pct"])
    best_eff = max(rows, key=lambda r: r["mfu_bf16_pct"] / 100 * r["bf16_peak_per_die_T"])
    c1, c2, c3 = st.columns(3)
    c1.metric("🏆 iter 最快", best_iter["cluster"], f"{best_iter['iter_time_p50_ms']:.0f} ms")
    c2.metric("🏆 MFU% 最高", best_mfu["cluster"], f"{best_mfu['mfu_bf16_pct']:.1f}%")
    eff_val = best_eff["mfu_bf16_pct"]/100 * best_eff["bf16_peak_per_die_T"]
    c3.metric("🏆 单卡有效算力最高", best_eff["cluster"], f"{eff_val:.0f} TFLOPS")


def _render_stream_chart(rows: list[dict]) -> None:
    streams = ["tensorcore", "flash_attn", "vector", "comm"]
    cluster_names = [r["cluster"] for r in rows]

    mode = st.radio(
        "数值模式",
        options=["绝对时长 (ms)", "占 iter 百分比 (%)"],
        index=0,
        horizontal=True,
        key="cmpcl_stream_mode",
    )
    pct_mode = mode.startswith("占")

    fig = go.Figure()
    for s in streams:
        if pct_mode:
            # % of iter = stream_busy_per_stage / iter (per-stage wall-clock ≈ iter)
            vals = [
                r["stream_busy_per_stage"].get(s, 0) / max(r["iter_time_p50_ms"]/1000, 1e-9) * 100
                for r in rows
            ]
            text_fmt = [f"{v:.1f}%" for v in vals]
        else:
            vals = [r["stream_busy_per_stage"].get(s, 0) * 1000 for r in rows]
            text_fmt = [f"{v:.0f}" for v in vals]
        fig.add_trace(go.Bar(
            x=cluster_names, y=vals,
            name=s,
            marker={"color": _STREAM_COLORS.get(s, "#757575")},
            text=text_fmt,
            textposition="inside",
            insidetextanchor="middle",
        ))
    fig.update_layout(
        barmode="stack",
        yaxis_title="%" if pct_mode else "ms (per-stage cumulative)",
        height=420,
        margin=dict(l=10, r=10, t=20, b=80),
        plot_bgcolor="white",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02},
    )
    fig.update_xaxes(showgrid=False, tickangle=-15)
    fig.update_yaxes(showgrid=True, gridcolor="#ECEFF1")
    st.plotly_chart(fig, width="stretch", key="cmpcl_stream_chart")

    if pct_mode:
        st.caption(
            "💡 % 之和可能 > 100%（多 stream 并发，例如 cube + comm 同时跑）"
            "或 < 100%（有 idle / bubble 没被任何 stream 占用）。"
        )
    else:
        # 对比解读：哪个 stream 在不同集群差最多
        stream_ratios = {}
        for s in streams:
            vals = [r["stream_busy_per_stage"].get(s, 0) for r in rows]
            if max(vals) > 0:
                stream_ratios[s] = min(vals) / max(vals) if max(vals) > 0 else 1.0
        if stream_ratios:
            worst = min(stream_ratios.items(), key=lambda kv: kv[1])
            st.caption(
                f"💡 跨集群差距最大的 stream 是 **{worst[0]}**（最快/最慢 = {worst[1]:.2f}×）。"
                f"如果是 tensorcore/flash_attn → cube peak 差异；vector → HBM 带宽差异；"
                f"comm → 网络拓扑差异。"
            )


def _render_pipeline_chart(rows: list[dict]) -> None:
    cluster_names = [r["cluster"] for r in rows]
    pp_vals = [r["pp"] for r in rows]
    m_vals = [r["num_microbatches"] for r in rows]
    slots = [r["pp"] + r["num_microbatches"] - 1 for r in rows]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=cluster_names, y=pp_vals, name="pp (stages)",
        marker={"color": "#00838F"},
        text=[f"pp={v}" for v in pp_vals], textposition="inside",
    ))
    fig.add_trace(go.Bar(
        x=cluster_names, y=m_vals, name="num_microbatches",
        marker={"color": "#6A1B9A"},
        text=[f"m={v}" for v in m_vals], textposition="inside",
    ))
    fig.add_trace(go.Scatter(
        x=cluster_names, y=slots, name="pipeline slots (m+pp-1)",
        mode="lines+markers+text",
        marker={"color": "#D50000", "size": 12},
        line={"color": "#D50000", "width": 2},
        text=[f"{v}" for v in slots], textposition="top center",
        yaxis="y2",
    ))
    fig.update_layout(
        barmode="group",
        yaxis={"title": "pp / m (count)"},
        yaxis2={"title": "pipeline slots", "overlaying": "y", "side": "right",
                "showgrid": False},
        height=380,
        margin=dict(l=10, r=10, t=20, b=80),
        plot_bgcolor="white",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02},
    )
    fig.update_xaxes(showgrid=False, tickangle=-15)
    fig.update_yaxes(showgrid=True, gridcolor="#ECEFF1")
    st.plotly_chart(fig, width="stretch", key="cmpcl_pp_chart")


def _render_phase_chart(rows: list[dict]) -> None:
    """每个集群一个 stacked bar，每段是一个 phase。支持 ms / % 切换。"""
    cluster_names = [r["cluster"] for r in rows]
    all_phases = set()
    for r in rows:
        all_phases |= set(r["phase_breakdown_s"].keys())
    # 排序：fwd 在底，bubble/straggler 在顶（讨厌的东西放上面）
    phase_order = ["fwd", "bwd", "optim", "embed", "lm_head", "recompute",
                   "bubble", "straggler", "hbm_contention"]
    phase_order = [p for p in phase_order if p in all_phases]

    mode = st.radio(
        "数值模式",
        options=["绝对时长 (ms)", "占 iter 百分比 (%)"],
        index=0,
        horizontal=True,
        key="cmpcl_phase_mode",
    )
    pct_mode = mode.startswith("占")

    # Precompute per-cluster phase totals (per-stage ms)
    cluster_phase_ms: dict[str, dict[str, float]] = {}
    for r in rows:
        cluster_phase_ms[r["cluster"]] = {
            ph: r["phase_breakdown_s"].get(ph, 0.0) / max(r["pp"], 1) * 1000
            for ph in phase_order
        }
    # Each column's total ≈ iter_ms (since phase_breakdown sums to ~iter × pp)
    cluster_iter_ms = {r["cluster"]: r["iter_time_p50_ms"] for r in rows}

    fig = go.Figure()
    for ph in phase_order:
        if pct_mode:
            vals = [
                cluster_phase_ms[c][ph] / max(cluster_iter_ms[c], 1e-9) * 100
                for c in cluster_names
            ]
            text_fmt = [f"{v:.1f}%" if v > 2 else "" for v in vals]
        else:
            vals = [cluster_phase_ms[c][ph] for c in cluster_names]
            text_fmt = [f"{v:.0f}" if v > 30 else "" for v in vals]
        fig.add_trace(go.Bar(
            x=cluster_names, y=vals,
            name=ph,
            marker={"color": _PHASE_COLORS.get(ph, "#757575")},
            text=text_fmt,
            textposition="inside",
        ))
    fig.update_layout(
        barmode="stack",
        yaxis_title="%" if pct_mode else "ms (per-stage)",
        height=420,
        margin=dict(l=10, r=10, t=20, b=80),
        plot_bgcolor="white",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02},
    )
    fig.update_xaxes(showgrid=False, tickangle=-15)
    fig.update_yaxes(showgrid=True, gridcolor="#ECEFF1")
    st.plotly_chart(fig, width="stretch", key="cmpcl_phase_chart")

    if pct_mode:
        st.caption(
            "💡 每列 ≈ 100%（phase 之和约等于 iter_time × pp，归一化后是 iter 的百分比）。"
            "**bubble / straggler / hbm_contention 占比高 → 调度损耗大**。"
        )


def _render_stream_util_chart(rows: list[dict]) -> None:
    """Stream 时间利用率：busy_per_stage / iter，分 stream 分组 bar，每集群一列。"""
    streams = ["tensorcore", "flash_attn", "vector", "comm"]
    cluster_names = [r["cluster"] for r in rows]

    fig = go.Figure()
    for s in streams:
        util_vals = [
            r["stream_busy_per_stage"].get(s, 0)
            / max(r["iter_time_p50_ms"]/1000, 1e-9) * 100
            for r in rows
        ]
        fig.add_trace(go.Bar(
            x=cluster_names, y=util_vals,
            name=s,
            marker={"color": _STREAM_COLORS.get(s, "#757575")},
            text=[f"{v:.1f}%" for v in util_vals],
            textposition="outside",
        ))

    fig.update_layout(
        barmode="group",
        yaxis_title="busy / iter (%)",
        height=400,
        margin=dict(l=10, r=10, t=20, b=80),
        plot_bgcolor="white",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02},
    )
    fig.update_xaxes(showgrid=False, tickangle=-15)
    fig.update_yaxes(showgrid=True, gridcolor="#ECEFF1", rangemode="tozero")
    st.plotly_chart(fig, width="stretch", key="cmpcl_stream_util_chart")

    # 表格形式同步呈现
    import pandas as pd

    rows_t = []
    for r in rows:
        iter_s = r["iter_time_p50_ms"] / 1000
        row_t = {"集群": r["cluster"]}
        for s in streams:
            busy = r["stream_busy_per_stage"].get(s, 0)
            row_t[f"{s} 时间利用率"] = f"{busy / max(iter_s, 1e-9) * 100:.1f}%"
        # cube 时间利用率（tensorcore + flash_attn）—— MFU 的"时间维度"上界
        cube_busy = (r["stream_busy_per_stage"].get("tensorcore", 0)
                     + r["stream_busy_per_stage"].get("flash_attn", 0))
        row_t["cube+FA 时间利用率"] = f"{cube_busy / max(iter_s, 1e-9) * 100:.1f}%"
        rows_t.append(row_t)
    st.dataframe(pd.DataFrame(rows_t), width="stretch", hide_index=True,
                 height=60 + 36 * len(rows_t))


def _render_algo_util_chart(rows: list[dict]) -> None:
    """算法利用率：MFU / HFU / MBU / MFU 算子推演。"""
    metrics_to_show = [
        ("mfu_bf16_pct", "MFU (BF16)", "#1565C0"),
        ("hfu_pct", "HFU", "#EF6C00"),
        ("mbu_pct", "MBU", "#558B2F"),
        ("mfu_op_predicted_pct", "MFU 算子推演", "#6A1B9A"),
    ]
    cluster_names = [r["cluster"] for r in rows]

    fig = go.Figure()
    for key, label, color in metrics_to_show:
        vals = [min(r.get(key, 0), 100) for r in rows]   # 6N 偏估 / op_pred 可能 >100
        fig.add_trace(go.Bar(
            x=cluster_names, y=vals,
            name=label,
            marker={"color": color},
            text=[f"{v:.1f}%" for v in vals],
            textposition="outside",
        ))
    fig.update_layout(
        barmode="group",
        yaxis_title="%",
        height=400,
        margin=dict(l=10, r=10, t=20, b=80),
        plot_bgcolor="white",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02},
    )
    fig.update_xaxes(showgrid=False, tickangle=-15)
    fig.update_yaxes(showgrid=True, gridcolor="#ECEFF1", rangemode="tozero")
    st.plotly_chart(fig, width="stretch", key="cmpcl_algo_util_chart")


def _render_auto_summary(rows: list[dict]) -> None:
    """根据数据自动生成中文归因小结。"""
    # 按 iter_time 升序
    sorted_rows = sorted(rows, key=lambda r: r["iter_time_p50_ms"])
    fastest = sorted_rows[0]
    slowest = sorted_rows[-1]

    iter_ratio = fastest["iter_time_p50_ms"] / slowest["iter_time_p50_ms"]
    mfu_fastest = fastest["mfu_bf16_pct"]
    mfu_slowest = slowest["mfu_bf16_pct"]
    eff_fastest = mfu_fastest / 100 * fastest["bf16_peak_per_die_T"]
    eff_slowest = mfu_slowest / 100 * slowest["bf16_peak_per_die_T"]

    # 检查 pp / m 是否一致
    pp_vals = set(r["pp"] for r in rows)
    m_vals = set(r["num_microbatches"] for r in rows)
    same_strategy = (len(pp_vals) == 1 and len(m_vals) == 1)

    # 检查 cube peak 是否一致
    peak_vals = set(int(r["bf16_peak_per_die_T"]) for r in rows)
    same_peak = (len(peak_vals) == 1)

    bullets = []
    bullets.append(
        f"- **iter_time 最快**：{fastest['cluster']} ({fastest['iter_time_p50_ms']:.0f} ms)，"
        f"**最慢**：{slowest['cluster']} ({slowest['iter_time_p50_ms']:.0f} ms)。"
        f"快 {1/iter_ratio:.2f}×。"
    )
    bullets.append(
        f"- **MFU(BF16)**：{slowest['cluster']} {mfu_slowest:.1f}% > "
        f"{fastest['cluster']} {mfu_fastest:.1f}%——"
        f"看似矛盾，但**单卡有效算力**才是公允尺度："
        f"{fastest['cluster']} {eff_fastest:.0f} T/卡 vs "
        f"{slowest['cluster']} {eff_slowest:.0f} T/卡。"
    )

    if not same_peak:
        peak_str = ", ".join(
            f"{r['cluster']}:{r['bf16_peak_per_die_T']:.0f}T" for r in rows
        )
        bullets.append(
            f"- **cube peak 不同**：{peak_str}。"
            f"peak 越大，同样工作量摊到 peak 上的占比越小，MFU% 越低——这是 MFU 跨代际不可比的本质。"
        )

    if not same_strategy:
        slots_range = [r["pp"] + r["num_microbatches"] - 1 for r in rows]
        pp_str = ", ".join(str(p) for p in sorted(pp_vals))
        m_str = ", ".join(str(m) for m in sorted(m_vals))
        bullets.append(
            f"- **策略不同**：pp ∈ {{{pp_str}}}，m ∈ {{{m_str}}}，"
            f"pipeline slots 范围 {min(slots_range)}-{max(slots_range)}。"
            f"slots 多的集群 cube 被摊到更多时间槽，MFU% 被稀释。auto_pick 在不同 die 数下选 pp 不同——"
            f"`8192=2^13` 偏好 pp=8，`8064=14×576` 偏好 pp=14。"
        )
    else:
        bullets.append(
            f"- **策略一致** (pp={list(pp_vals)[0]}, m={list(m_vals)[0]})——"
            f"差异完全来自硬件（peak / HBM / 网络）。"
        )

    # Stream 差异最大的项
    streams = ["tensorcore", "flash_attn", "vector", "comm"]
    for s in streams:
        vals = [(r["cluster"], r["stream_busy_per_stage"].get(s, 0) * 1000) for r in rows]
        vals = [(c, v) for c, v in vals if v > 0.01]
        if len(vals) < 2:
            continue
        vmax = max(vals, key=lambda x: x[1])
        vmin = min(vals, key=lambda x: x[1])
        if vmax[1] / vmin[1] > 1.5:
            bullets.append(
                f"- **{s} 时长跨集群差异 {vmax[1]/vmin[1]:.2f}×**："
                f"{vmin[0]} {vmin[1]:.0f} ms/stage → {vmax[0]} {vmax[1]:.0f} ms/stage。"
            )

    st.markdown("\n".join(bullets))


if __name__ == "__main__":
    st.set_page_config(page_title="集群对比拆解", layout="wide")
    st.title("集群对比拆解")
    render()
