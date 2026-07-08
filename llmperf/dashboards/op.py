"""算子建模 dashboard —— doc/dashboards/module_dashboards.md §2."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from llmperf.configs.cluster_configs import CLUSTER_REGISTRY
from llmperf.dashboards.common import COLORS, fmt_bytes, fmt_flops, fmt_time
from llmperf.models.op_model import OpModel


def render(key_prefix: str = "op") -> None:
    st.subheader("算子建模 (op_model)")
    st.caption(
        "单算子 FLOPs / 显存 / 耗时，平滑 roofline + util(shape, dtype, hw)。"
        "设计文档：op_model.md §1.1, §3, calibration.md。"
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        cluster_name = st.selectbox(
            "集群", list(CLUSTER_REGISTRY.keys()), key=f"{key_prefix}_cluster"
        )
    with c2:
        op_class = st.selectbox(
            "算子类型",
            ["gemm", "flash_attn", "rmsnorm", "swiglu", "embedding", "lm_head", "optimizer"],
            key=f"{key_prefix}_opclass",
        )
    with c3:
        dtype = st.selectbox(
            "数据类型", ["bf16", "fp8", "fp16", "fp32"], key=f"{key_prefix}_dtype"
        )

    cluster = CLUSTER_REGISTRY[cluster_name]
    gpu_type = cluster.nodes[0].gpu_type
    st.caption(f"GPU 型号：**{gpu_type}**")

    cs1, cs2, cs3, cs4 = st.columns(4)
    if op_class == "gemm":
        with cs1:
            M = st.slider("M (log2)", 6, 16, 12, key=f"{key_prefix}_M")
        with cs2:
            N = st.slider("N (log2)", 6, 16, 12, key=f"{key_prefix}_N")
        with cs3:
            K = st.slider("K (log2)", 6, 16, 12, key=f"{key_prefix}_K")
        shape_args = {"M": 2**M, "N": 2**N, "K": 2**K}
    elif op_class == "flash_attn":
        with cs1:
            B = st.slider("Batch", 1, 8, 1, key=f"{key_prefix}_B")
        with cs2:
            H = st.slider("Heads", 1, 128, 64, key=f"{key_prefix}_H")
        with cs3:
            S = st.slider("Seq len (log2)", 9, 17, 12, key=f"{key_prefix}_S")
        with cs4:
            d_h = st.slider("Head dim", 32, 256, 128, step=32, key=f"{key_prefix}_dh")
        causal = st.checkbox("Causal mask", value=True, key=f"{key_prefix}_causal")
        shape_args = {
            "batch": B, "heads": H, "seq_len": 2**S, "head_dim": d_h, "causal": causal,
        }
    elif op_class in ("rmsnorm", "swiglu"):
        with cs1:
            B = st.slider("Batch", 1, 8, 1, key=f"{key_prefix}_B2")
        with cs2:
            S = st.slider("Seq len (log2)", 9, 17, 12, key=f"{key_prefix}_S2")
        with cs3:
            D = st.slider("Hidden / FFN 维度", 1024, 32768, 8192, step=1024, key=f"{key_prefix}_D")
        shape_args = {
            "batch": B, "seq_len": 2**S,
            "hidden" if op_class == "rmsnorm" else "ffn": D,
        }
    elif op_class == "embedding":
        with cs1:
            B = st.slider("Batch", 1, 8, 1, key=f"{key_prefix}_B3")
        with cs2:
            S = st.slider("Seq len (log2)", 9, 17, 12, key=f"{key_prefix}_S3")
        with cs3:
            D = st.slider("Hidden 维度", 1024, 16384, 8192, step=1024, key=f"{key_prefix}_D2")
        shape_args = {"batch": B, "seq_len": 2**S, "hidden": D}
    elif op_class == "lm_head":
        with cs1:
            B = st.slider("Batch", 1, 8, 1, key=f"{key_prefix}_B4")
        with cs2:
            S = st.slider("Seq len (log2)", 9, 17, 12, key=f"{key_prefix}_S4")
        with cs3:
            D = st.slider("Hidden 维度", 1024, 16384, 8192, step=1024, key=f"{key_prefix}_D3")
        with cs4:
            V = st.slider("词表大小", 32000, 200000, 128256, step=1000, key=f"{key_prefix}_V")
        shape_args = {"batch": B, "seq_len": 2**S, "hidden": D, "vocab": V}
    else:  # optimizer
        with cs1:
            P = st.slider("参数量 (log10)", 6, 11, 9, key=f"{key_prefix}_P")
        shape_args = {"num_params": 10**P}

    op = OpModel(cluster.nodes[0].gpu_specs, gpu_type=gpu_type)
    method = getattr(op, op_class if op_class != "optimizer" else "optimizer_step")
    if op_class == "optimizer":
        est = method(**shape_args, dtype="fp32")
    else:
        est = method(**shape_args, dtype=dtype)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("FLOPs", fmt_flops(est.flops))
    m2.metric("HBM 访存", fmt_bytes(est.mem_bytes))
    m3.metric("耗时", fmt_time(est.duration))
    m4.metric("利用率 util", f"{est.util*100:.1f}%")

    st.markdown(f"**精度**：{est.dtype}  •  **算子**：{est.op_class}")

    # 传 op_class 让 peak_flops 区分 cube vs vector unit throughput
    peak = op.peak_flops(est.dtype, est.op_class)
    peak_bw = op.peak_bw
    ridge_intensity = peak / peak_bw

    intensity = est.flops / max(est.mem_bytes, 1)
    achieved_throughput = est.flops / max(est.duration - op.t_launch, 1e-12)

    xs = np.logspace(-1, 4, 200)
    ys = np.minimum(peak, xs * peak_bw)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=xs, y=ys, mode="lines", name="Roofline 上限",
        line=dict(color="black", width=2),
    ))
    fig.add_trace(go.Scatter(
        x=[intensity], y=[achieved_throughput],
        mode="markers", name="当前算子",
        marker=dict(size=14, color=COLORS["tensorcore"]),
    ))
    fig.add_trace(go.Scatter(
        x=[ridge_intensity, ridge_intensity], y=[1e10, peak],
        mode="lines", name="ridge 线",
        line=dict(dash="dash", color="gray"),
    ))
    fig.update_xaxes(type="log", title="算术强度（FLOPs / 字节）")
    fig.update_yaxes(type="log", title="吞吐（FLOPs/s）")
    fig.update_layout(
        title=f"Roofline —— peak={fmt_flops(peak)}/s, BW={fmt_bytes(peak_bw)}/s",
        height=480,
    )
    st.plotly_chart(fig, width="stretch", key=f"{key_prefix}_roofline")

    st.caption(
        "平滑 roofline (p=4)：t = (t_flops^p + t_mem^p)^(1/p) / util + t_launch。"
        f" util 来源：内置表 ({op_class}, {gpu_type}, {dtype})。"
        "trace 校准值在 M3 引入。"
    )


if __name__ == "__main__":
    st.set_page_config(page_title="算子建模", layout="wide")
    st.title("算子建模")
    render()
