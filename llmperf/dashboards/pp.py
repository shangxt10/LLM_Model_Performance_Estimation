"""PP 调度对比 dashboard —— doc/dashboards/module_dashboards.md §5."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st


def _schedule_iter_time(
    sch: str, pp: int, m: int, tf: float, tb: float, v: int = 1
) -> tuple[float, float]:
    """返回 (iter_time_ms, bubble_ms)，公式见 doc/modeling/comm_model.md §6。"""
    if sch == "gpipe":
        iter_t = (m + pp - 1) * (tf + tb)
        bubble = (pp - 1) * (tf + tb)
    elif sch == "1f1b":
        iter_t = (m + pp - 1) * (tf + tb)
        bubble = (pp - 1) * (tf + tb)
    elif sch == "interleaved_1f1b":
        iter_t = (m + pp - 1) * (tf + tb)
        bubble = (pp - 1) * (tf + tb) / max(v, 1)
    elif sch == "zb1p":
        iter_t = m * (tf + tb) + (pp - 1) * 0.001
        bubble = (pp - 1) * 0.001
    elif sch == "zb2p":
        iter_t = m * (tf + tb)
        bubble = 0.0
    elif sch == "dualpipe":
        bubble = max(0.0, (pp / 2 - 1) * (tf + tb) / m * pp)
        iter_t = m * (tf + tb) + bubble
    else:
        raise ValueError(sch)
    return iter_t, bubble


def render(key_prefix: str = "pp") -> None:
    st.subheader("PP 调度对比")
    st.caption(
        "对比 GPipe / 1F1B / Interleaved / ZB-1P / ZB-2P / DualPipe 的 iter 耗时与气泡占比。"
        "公式见 doc/modeling/comm_model.md §6。"
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        pp = st.slider("PP 阶段数 pp_size", 2, 32, 8, key=f"{key_prefix}_pp")
    with c2:
        m = st.slider("microbatch 数 m", 1, 128, 16, key=f"{key_prefix}_m")
    with c3:
        num_chunks = st.slider("Interleaved chunk 数", 1, 8, 4, key=f"{key_prefix}_v")

    c4, c5, c6 = st.columns(3)
    with c4:
        t_fwd = st.number_input(
            "单 microbatch 前向耗时 (ms)", value=10.0, key=f"{key_prefix}_tf"
        )
    with c5:
        t_bwd = st.number_input(
            "单 microbatch 反向耗时 (ms)", value=20.0, key=f"{key_prefix}_tb"
        )
    with c6:
        schedule = st.selectbox(
            "查看的调度",
            ["gpipe", "1f1b", "interleaved_1f1b", "zb1p", "zb2p", "dualpipe"],
            key=f"{key_prefix}_sched",
        )

    iter_t, bubble = _schedule_iter_time(schedule, pp, m, t_fwd, t_bwd, num_chunks)

    m1, m2, m3 = st.columns(3)
    m1.metric("iter 耗时 (ms)", f"{iter_t:.1f}")
    m2.metric("气泡 (ms)", f"{bubble:.1f}", f"{bubble/max(iter_t,1)*100:.1f}%")
    m3.metric("in-flight microbatch 上限", min(pp, m))

    rows = []
    for sch in ["gpipe", "1f1b", "interleaved_1f1b", "zb1p", "zb2p", "dualpipe"]:
        t, b = _schedule_iter_time(sch, pp, m, t_fwd, t_bwd, num_chunks)
        rows.append((sch, t, b, b / max(t, 1) * 100))

    fig = go.Figure()
    fig.add_trace(go.Bar(
        name="iter 耗时", x=[r[0] for r in rows], y=[r[1] for r in rows],
        marker_color="#2962FF",
    ))
    fig.add_trace(go.Bar(
        name="气泡", x=[r[0] for r in rows], y=[r[2] for r in rows],
        marker_color="#D50000",
    ))
    fig.update_layout(
        title=f"各调度的 iter 耗时 / 气泡（pp={pp}, m={m}）",
        barmode="overlay",
        yaxis_title="耗时 (ms)",
        height=400,
    )
    st.plotly_chart(fig, width="stretch", key=f"{key_prefix}_bar")

    st.markdown("### 调度对比表")
    st.table([
        {
            "调度": r[0],
            "iter 耗时 (ms)": round(r[1], 2),
            "气泡 (ms)": round(r[2], 2),
            "气泡占比 %": round(r[3], 1),
        }
        for r in rows
    ])


if __name__ == "__main__":
    st.set_page_config(page_title="PP 调度对比", layout="wide")
    st.title("PP 调度对比")
    render()
