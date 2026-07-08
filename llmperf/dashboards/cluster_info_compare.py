"""集群信息对比 dashboard —— 所有集群在一个页面里并排比规格。

跟 `cluster_info.py` 区别：
- `cluster_info`：**单个**集群的详细视图（容量分析、算力 vs 模型匹配等）
- `cluster_info_compare`（本模块）：**多集群**横向比较，纯表格形式，
  用于"我有 N 个候选集群，规格上哪个最适合训 X 模型"的快速对照。

5 个核心表：
  1. 拓扑概览：name / 总卡 / 节点数 / inter-connect / algo_efficiency
  2. GPU 算力：per-die TFLOPS（FP32/FP16/FP8/FP4）+ HBM BW/容量 + PCIe BW
  3. 节点内拓扑：gpus_per_node / intra-topology / intra BW & latency
  4. 拓扑层次：每个 cluster 的 tier 列表（domain_size / bandwidth / technology）
  5. 总算力：aggregate PFLOPS + 总 HBM 容量 + 总 HBM 带宽
"""

from __future__ import annotations

import streamlit as st

from llmperf.configs.cluster_configs import CLUSTER_REGISTRY


def _fmt_bw(bytes_per_s: float | None) -> str:
    """格式化带宽：自动选 TB/s / GB/s。"""
    if bytes_per_s is None or bytes_per_s <= 0:
        return "—"
    if bytes_per_s >= 1e12:
        return f"{bytes_per_s/1e12:.2f} TB/s"
    if bytes_per_s >= 1e9:
        return f"{bytes_per_s/1e9:.0f} GB/s"
    return f"{bytes_per_s/1e6:.0f} MB/s"


def _fmt_cap(bytes_: float | None) -> str:
    """格式化容量：TB / GB / MB。"""
    if bytes_ is None or bytes_ <= 0:
        return "—"
    if bytes_ >= 1e12:
        return f"{bytes_/1e12:.2f} TB"
    if bytes_ >= 1e9:
        return f"{bytes_/1e9:.0f} GB"
    return f"{bytes_/1e6:.0f} MB"


def _fmt_lat(seconds: float | None) -> str:
    """格式化延迟：µs。"""
    if seconds is None or seconds <= 0:
        return "—"
    return f"{seconds*1e6:.1f} µs"


def _fmt_tflops(tflops: float | None) -> str:
    if tflops is None or tflops <= 0:
        return "—"
    return f"{tflops:.0f} T"


def render(key_prefix: str = "cinfocmp") -> None:
    st.subheader("📊 集群信息对比")
    st.caption(
        "把 registry 里所有集群的规格放进同一张表横向对比，主要用来"
        "**快速选型** + **校对规格录入**（HBM BW、互联带宽、节点结构）。\n\n"
        "默认列出全部集群；上方多选框可缩到关心的子集。"
    )

    all_names = list(CLUSTER_REGISTRY.keys())
    selected = st.multiselect(
        f"集群（默认全选 {len(all_names)} 个）",
        all_names,
        default=all_names,
        key=f"{key_prefix}_subset",
        help="选择要对比的集群子集。空选 = 全选。",
    )
    if not selected:
        selected = all_names

    # 把选中的 cluster object 列出来
    clusters = [(n, CLUSTER_REGISTRY[n]) for n in selected]

    # ─────────────────── 1. 拓扑概览 ───────────────────
    st.markdown("### 1️⃣ 拓扑概览")
    st.caption(
        "总卡数 = 总 die 数（chiplet 平台 ≠ 总 package 数）。"
        "**FF (2026-05)**: 已删除 `comm_algo_efficiency` 字段, 现 single op "
        "bus 利用率上界 = `topology_tiers[].bw_utilization` 单一参数。"
    )
    overview_rows = []
    for n, c in clusters:
        node = c.nodes[0]
        overview_rows.append({
            "集群": n,
            "类型": c.cluster_type,
            "总 die": f"{c.total_dies:,}",
            "总 package": f"{c.total_gpus:,}",
            "die/package": c.nodes[0].gpu_specs.dies_per_package,
            "节点数": c.num_nodes,
            "GPU 型号": node.gpu_type,
            "inter-connect": c.inter_node_connect,
            "inter BW/die": _fmt_bw(c.inter_node_bandwidth),
            "inter latency": _fmt_lat(c.inter_node_latency),
            "in-network reduce": "✓" if c.supports_in_network_reduce else "—",
            "logical_single": "✓" if c.logical_as_single else "—",
        })
    st.dataframe(overview_rows, width="stretch", hide_index=True)

    # ─────────────────── 2. GPU 算力规格 ───────────────────
    st.markdown("### 2️⃣ GPU 算力规格（per-die）")
    st.caption(
        "所有 TFLOPS / 带宽 / 容量都是 **per-die**（chiplet 平台 ≠ per-package）。\n\n"
        "**算子按物理单元 4 分类**（Ascend AIC/AIV 命名扩展；归 cube vs vector 见括号）：\n"
        "- **AIC** (pure cube → cube)：`gemm` / `lm_head` —— 纯 matmul 无 epilogue\n"
        "- **MIX_AIC** (cube + vector 融合 → cube)：`flash_attn` / `mla_attn` / "
        "`moe_router` / `muon_optimizer` —— matmul + softmax/sigmoid/NS-poly 融合一个 kernel，"
        "FLOPs 由 matmul 主导\n"
        "- **MIX_AIV** (多 vector op 融合 → vector)：`rmsnorm` / `swiglu` / `rope` / "
        "`loss` / `embedding` / `optimizer (AdamW)` / `moe_combine`\n"
        "- **AIV** (pure 单 vector op → vector)：`add` / `mul` / `moe_alltoall_compute`\n\n"
        "**peak_flops 路由**：\n"
        "- **Cube path (AIC + MIX_AIC)**：用 `BF16/FP16 (cube)` / `FP8` / `FP4` —— Tensor Core 算力\n"
        "- **Vector path (AIV + MIX_AIV)**：用 `FP32 (vector)` 或 `BF16 (vector)`（packed "
        "math，≈ 2× FP32）。进一步看内部 compute dtype：\n"
        "  - **FP32 内部** (即便 AMP=BF16/FP8)：`RMSNorm` / `CE loss` / `optimizer` —— "
        "HF `LlamaRMSNorm` 明示 `hidden.to(torch.float32)`，PyTorch autocast 也把这些 op "
        "列入 fp32 forced set。cast 在 register 里（free），不影响 HBM IO。peak 用 `FP32 (vector)`。\n"
        "  - **BF16 内部**：`SwiGLU` / `RoPE` / `embedding` / `add` / `mul` / `moe_combine` "
        "/ `moe_dispatch` —— 真正 BF16 vector packed math。peak 用 `BF16 (vector)`。\n\n"
        "**HBM IO 由 storage dtype 决定**（不是 compute dtype）：BF16/FP8 AMP 下 vector op "
        "都是 BF16 storage（2 bytes/elem）；只有 amp_dtype=fp32 时 storage 才真是 FP32 (4 B)。\n\n"
        "HBM BW 决定 memory-bound op 上限（vector op 几乎都 memory-bound），HBM 容量"
        "决定能 fit 多大模型。"
    )
    compute_rows = []
    for n, c in clusters:
        spec = c.nodes[0].gpu_specs
        compute_rows.append({
            "集群": n,
            "GPU 型号": c.nodes[0].gpu_type,
            "FP32 (vector)": _fmt_tflops(spec.fp32_tflops),
            "BF16 (vector)": _fmt_tflops(spec.bf16_vector_tflops_effective),
            "FP16/BF16 (cube)": _fmt_tflops(spec.fp16_tflops),
            "FP8 (cube)": _fmt_tflops(spec.fp8_tflops),
            "FP4 (cube)": _fmt_tflops(spec.fp4_tflops),
            "HBM BW": _fmt_bw(spec.memory_bandwidth),
            "HBM 容量": _fmt_cap(spec.memory_capacity),
            "PCIe BW": _fmt_bw(spec.pcie_bandwidth),
            "launch_overhead": _fmt_lat(spec.launch_overhead),
        })
    st.dataframe(compute_rows, width="stretch", hide_index=True)

    # ─────────────────── 3. 节点内拓扑 ───────────────────
    st.markdown("### 3️⃣ 节点内拓扑")
    st.caption(
        "gpus_per_node 是**节点内的 package 数**（不是 die 数；chiplet 平台 die 数 = "
        "gpus_per_node × die/package）。"
        "**intra-node BW** 是节点内 die-die 单向带宽（NVLink mesh / UB switch 等），"
        "**uplinks** 是节点出口（IB / RoCE 卡数 × 每卡 BW）。"
    )
    node_rows = []
    for n, c in clusters:
        node = c.nodes[0]
        spec = node.gpu_specs
        node_rows.append({
            "集群": n,
            "gpus/node": node.gpus_per_node,
            "dies/node": node.gpus_per_node * spec.dies_per_package,
            "intra topology": node.intra_node_topology,
            "intra BW/die": _fmt_bw(node.intra_node_bandwidth),
            "intra latency": _fmt_lat(node.intra_node_latency),
            "uplinks/node": node.uplinks_per_node,
            "uplink BW/NIC": _fmt_bw(node.uplink_bandwidth_per_nic),
            "节点总上行": _fmt_bw(
                node.uplinks_per_node * node.uplink_bandwidth_per_nic
            ),
        })
    st.dataframe(node_rows, width="stretch", hide_index=True)

    # ─────────────────── 4. 拓扑层次 (tiers) ───────────────────
    st.markdown("### 4️⃣ 拓扑层次 (tiers)")
    st.caption(
        "每个 collective 的 BW/latency 取决于参与 ranks 的最小覆盖 tier。"
        "**effective BW** = nominal × tier.bw_utilization × _message_size_factor(M)。"
        "**SHARP** 列 = in-network reduce 支持（NVLS / Atlas UB-switch 都支持）。"
    )
    tier_rows = []
    for n, c in clusters:
        for t in c.tiers():
            tier_rows.append({
                "集群": n,
                "tier name": t.name,
                "domain_size (dies)": f"{t.domain_size:,}",
                "technology": t.technology,
                "nominal BW": _fmt_bw(t.bandwidth),
                "bw_util": f"{(t.bw_utilization or 0)*100:.0f}%",
                "effective BW": _fmt_bw(t.effective_bandwidth),
                "latency": _fmt_lat(t.latency),
                "SHARP": "✓" if t.supports_in_network_reduce else "—",
            })
    st.dataframe(tier_rows, width="stretch", hide_index=True)

    # ─────────────────── 5. 总算力 / 总显存 ───────────────────
    st.markdown("### 5️⃣ 集群总算力 / 总显存")
    st.caption(
        "Aggregate over total_dies。**总 PFLOPS** = per-die TFLOPS × total_dies / 1000。"
        "**总 HBM 容量** 决定可 fit 模型规模（参考：DSV3 671B BF16 master ~1.3 TB，"
        "全集群分摊后单 die 一般 < 10 GB）；**总 HBM BW** 是 memory-bound 上限。"
    )
    agg_rows = []
    for n, c in clusters:
        spec = c.nodes[0].gpu_specs
        nd = c.total_dies
        agg_rows.append({
            "集群": n,
            "总 die": f"{nd:,}",
            "总 FP16 PFLOPS": f"{spec.fp16_tflops * nd / 1000:.1f}",
            "总 FP8 PFLOPS": (
                f"{spec.fp8_tflops * nd / 1000:.1f}"
                if spec.fp8_tflops else "—"
            ),
            "总 FP4 PFLOPS": (
                f"{spec.fp4_tflops * nd / 1000:.1f}"
                if spec.fp4_tflops else "—"
            ),
            "总 HBM 容量": _fmt_cap(spec.memory_capacity * nd),
            "总 HBM BW": _fmt_bw(spec.memory_bandwidth * nd),
            "顶层 inter BW (聚合)": _fmt_bw(c.inter_node_bandwidth * nd),
        })
    st.dataframe(agg_rows, width="stretch", hide_index=True)

    # ─────────────────── 6. 数据来源置信度 ───────────────────
    st.markdown("### 6️⃣ 字段置信度（数据来源透明度）")
    st.caption(
        "每个集群的 `confidence` dict 标各字段的录入置信度："
        "**high** = 官方文档 / paper 实测，**medium** = 推算 / 早期 release，"
        "**low** = 占位 / 待校准。`*` = 全字段默认值。"
    )
    conf_rows = []
    for n, c in clusters:
        conf = c.confidence or {}
        # 按 confidence 等级聚合
        high_fields = [k for k, v in conf.items() if v == "high" and k != "*"]
        med_fields = [k for k, v in conf.items() if v == "medium" and k != "*"]
        low_fields = [k for k, v in conf.items() if v == "low" and k != "*"]
        default = conf.get("*", "medium")
        conf_rows.append({
            "集群": n,
            "默认 (*)": default,
            "high 字段": ", ".join(high_fields) or "—",
            "medium 字段": ", ".join(med_fields) or "—",
            "low 字段": ", ".join(low_fields) or "—",
        })
    st.dataframe(conf_rows, width="stretch", hide_index=True)

    # ─────────────────── 描述（说明性文字） ───────────────────
    with st.expander("📝 集群描述（descriptions）", expanded=False):
        for n, c in clusters:
            st.markdown(f"- **{n}**：{c.description}")
