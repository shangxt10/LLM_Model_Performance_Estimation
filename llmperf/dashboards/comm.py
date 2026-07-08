"""通信建模 dashboard —— doc/dashboards/module_dashboards.md §3."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from llmperf.configs.cluster_configs import CLUSTER_REGISTRY
from llmperf.dashboards.common import (
    COLORS,
    cluster_default_index,
    fmt_bytes,
    fmt_time,
)
from llmperf.models.comm_model import CommModel


def render(key_prefix: str = "comm") -> None:
    st.subheader("通信建模 (comm_model)")
    st.caption(
        "集合通信算法对比。实现：doc/modeling/comm_model.md §4-§5。"
    )

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        clusters = list(CLUSTER_REGISTRY.keys())
        cluster_name = st.selectbox(
            "集群", clusters, index=cluster_default_index(clusters),
            key=f"{key_prefix}_cluster",
        )
    with c2:
        op = st.selectbox(
            "通信原语",
            ["allreduce", "allgather", "reducescatter", "broadcast", "alltoall", "p2p"],
            key=f"{key_prefix}_op",
        )
    with c3:
        scope = st.selectbox(
            "通信范围", ["intra_node", "inter_node"], key=f"{key_prefix}_scope"
        )
    with c4:
        n_ranks = st.slider("参与卡数", 2, 1024, 8, step=1, key=f"{key_prefix}_nranks")
    with c5:
        msg_log = st.slider(
            "消息大小 (log2 bytes)", 10, 32, 24, key=f"{key_prefix}_msg"
        )
    msg_bytes = 2**msg_log

    if op == "alltoall":
        balancing = st.selectbox(
            "MoE 负载均衡策略",
            ["aux_loss", "noaux_tc", "expert_choice"],
            key=f"{key_prefix}_bal",
        )
    else:
        balancing = None

    cluster = CLUSTER_REGISTRY[cluster_name]
    cm = CommModel(cluster)
    est = cm.estimate(
        op,
        n_ranks=n_ranks,
        bytes_per_rank=msg_bytes,
        scope=scope,  # type: ignore[arg-type]
        balancing_strategy=balancing,
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("耗时", fmt_time(est.duration))
    m2.metric("自动选优算法", est.algorithm)
    m3.metric("有效带宽", f"{(msg_bytes / max(est.duration, 1e-12))/1e9:.2f} GB/s")
    m4.metric("不均衡因子 skew", f"{est.skew:.2f}")

    st.markdown(f"**消息**：{fmt_bytes(msg_bytes)}  •  **范围**：{scope}")

    if op == "allreduce":
        from llmperf.models.comm_model import _tier_to_link

        xs = np.logspace(3, 12, 60)
        link = cm.intra if scope == "intra_node" else cm.inter
        algos: dict[str, list[float | None]] = {"ring": [], "rhd": [], "dbt": [], "nvls": []}
        # Hierarchical candidates per inner tier
        hier_inner_tiers = [
            t for t in cm.tiers
            if t.name != "intra_package"
            and t.domain_size < n_ranks
            and n_ranks % t.domain_size == 0
        ]
        for t in hier_inner_tiers:
            algos[f"hier_{t.name}"] = []
        for x in xs:
            algos["ring"].append(cm._ring_allreduce(n_ranks, x, link))
            algos["rhd"].append(cm._rhd_allreduce(n_ranks, x, link))
            algos["dbt"].append(cm._dbt_allreduce(n_ranks, x, link))
            v = cm._nvls_allreduce(n_ranks, x, link)
            algos["nvls"].append(v if v != float("inf") else None)
            for t in hier_inner_tiers:
                hv = cm._hierarchical_allreduce(
                    n_ranks, x, t.domain_size, _tier_to_link(t), link,
                )
                algos[f"hier_{t.name}"].append(hv if hv != float("inf") else None)

        fig = go.Figure()
        for algo, ys in algos.items():
            fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", name=algo))
        fig.update_xaxes(type="log", title="消息大小（字节）")
        fig.update_yaxes(type="log", title="耗时（秒）")
        fig.update_layout(
            title=f"AllReduce 各算法对比 —— {scope} 链路, n={n_ranks}",
            height=420,
        )
        st.plotly_chart(fig, width="stretch", key=f"{key_prefix}_lines")

        bar_t: dict[str, float] = {
            "ring": cm._ring_allreduce(n_ranks, msg_bytes, link),
            "rhd": cm._rhd_allreduce(n_ranks, msg_bytes, link),
            "dbt": cm._dbt_allreduce(n_ranks, msg_bytes, link),
            "nvls": cm._nvls_allreduce(n_ranks, msg_bytes, link),
        }
        for t in hier_inner_tiers:
            bar_t[f"hier_{t.name}"] = cm._hierarchical_allreduce(
                n_ranks, msg_bytes, t.domain_size, _tier_to_link(t), link,
            )
        bar_t = {k: v for k, v in bar_t.items() if v != float("inf")}
        fig2 = go.Figure(go.Bar(
            x=list(bar_t.keys()),
            y=[v * 1e3 for v in bar_t.values()],
            marker_color=[COLORS["comm"]] * len(bar_t),
        ))
        fig2.update_layout(
            title=f"该消息大小 ({fmt_bytes(msg_bytes)}) 下各算法耗时（自动选 **{est.algorithm}**）",
            yaxis_title="耗时 (ms)",
            height=320,
        )
        st.plotly_chart(fig2, width="stretch", key=f"{key_prefix}_bars")
        st.caption(
            "**hier_<tier>**：分层 AllReduce — 在 inner-tier 做 ReduceScatter，"
            "再在 outer-tier 做 AllReduce，最后在 inner-tier 做 AllGather。"
            "跨多 SuperPoD 时只有 M/inner_size 经过慢链路。"
        )


if __name__ == "__main__":
    st.set_page_config(page_title="通信建模", layout="wide")
    st.title("通信建模")
    render()
