"""Cluster configuration registry.

Mirrors doc/configs/cluster_configs.md §1 schema with N-tier topology upgrade
(M3-A): every cluster declares an ordered list of `TopologyTier` going
from innermost (chiplet die-to-die) outward to (inter-SuperPoD), and
the simulator picks a tier based on the rank count of each collective.

Per-die semantics (M3-A): GPUSpec.fp16_tflops / fp8_tflops / fp32_tflops /
memory_bandwidth / memory_capacity are now **per die**, not per package.
For traditional single-die packages (H100, A100, ...) per-die == per-package
so the numbers don't change. For chiplet packages (Ascend A3 = dual 910C
die per package) the per-die value is half of the package aggregate.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator

Confidence = Literal["high", "medium", "low"]


# ──────────────────────────── TopologyTier ────────────────────────────


# **Bandwidth utilization defaults by technology**（achievable / nominal）。
# 数值反映典型 collective workload 下的实测利用率，跟 nominal peak BW 之比。
# 在 LinkParams 创建时乘到 bandwidth 上（comm_model._from_tier），所有下游公式
# 自动吃这个折扣。
#
# 校准依据：
#   - NVLink mesh / NVSwitch: NCCL paper Fig 5 + 实测 ~75-85%
#   - UnifiedBus / UB switch (Atlas/Ascend): HCCL 实测 ~60-70%（switch ASIC +
#     collective scheduler 还在演进，跟 RoCE 一档；用户校准）
#   - IB / RoCE: NCCL/HCCL paper ~65-75%
#   - PCIe: DMA controller 实测 ~60-70%
_BW_UTIL_BY_TECH: dict[str, float] = {
    "nvlink_mesh":   0.80,
    "nvlink_switch": 0.80,
    "nvswitch":      0.80,
    "fullmesh":      0.80,
    "unifiedbus_v1": 0.65,   # 用户校准：Atlas/Ascend UB 实测
    "unifiedbus_v2": 0.65,
    "ub_switch":     0.65,
    "ub_mesh":       0.65,
    "infiniband":    0.70,
    "ib":            0.70,
    "roce":          0.70,
    "ethernet":      0.65,
    "pcie":          0.65,
    "serdes":        0.85,   # die-to-die SerDes, 短链路高效
    "none":          1.0,
}


class TopologyTier(BaseModel):
    """One tier of the cluster's interconnect hierarchy.

    Tiers are ordered from innermost (die-to-die in a chiplet) to outermost
    (cross-SuperPoD via RoCE/IB). The simulator picks the smallest tier
    whose `domain_size` covers the collective's participant count.
    """

    name: str
    domain_size: int                   # number of dies covered by this tier
    bandwidth: float                   # single-direction bytes/s/die (nominal peak)
    latency: float                     # seconds (single-hop)
    supports_in_network_reduce: bool = False
    technology: Literal[
        "serdes", "ub_mesh", "ub_switch", "fullmesh",
        "nvlink_mesh", "nvlink_switch", "nvswitch",
        "ib", "infiniband", "roce", "pcie", "ethernet",
        "unifiedbus_v1", "unifiedbus_v2", "none",
    ]
    # achievable / nominal BW ratio. None = 自动按 technology 查 _BW_UTIL_BY_TECH。
    # 显式覆盖（如某 cluster 已实测到不同值）就传 float。
    bw_utilization: float | None = None

    @model_validator(mode="after")
    def _fill_bw_util(self) -> TopologyTier:
        if self.bw_utilization is None:
            self.bw_utilization = _BW_UTIL_BY_TECH.get(self.technology, 0.75)
        return self

    @property
    def effective_bandwidth(self) -> float:
        """Achievable bandwidth = nominal × utilization. Used by comm_model."""
        return self.bandwidth * (self.bw_utilization or 1.0)


# ──────────────────────────── GPU / Node ────────────────────────────


class GPUSpec(BaseModel):
    """Per-die compute and memory specs."""

    fp4_tflops: float | None = None
    fp8_tflops: float | None = None
    fp16_tflops: float                 # = bf16 cube TFLOPS (per die)
    fp32_tflops: float                 # vector / CUDA-core FP32 (per die)
    # BF16 vector throughput（vector unit / CUDA-core 上跑 BF16，**不是 cube/tensor
    # core**）。物理：
    #   - NVIDIA CUDA core: BF16 ≈ 2× FP32（packed math，每周期 2 个 BF16 vs 1 FP32）
    #   - Ascend Vector unit: BF16 ≈ 2× FP32（同样的 packed math 关系）
    # 默认 None → caller 按 2× fp32 推算；某些 SoC 实测比例不同时可显式覆盖。
    # 用途：建模 vector op (rmsnorm/swiglu/rope/add/mul) 的 compute 上限。
    bf16_vector_tflops: float | None = None
    memory_bandwidth: float            # bytes/s per die
    memory_capacity: float             # bytes per die
    launch_overhead: float = 4e-6

    # PCIe / host link bandwidth (bytes/s, single-direction)。activation offload
    # / CPU pinned-memory swap 用这个。
    #   PCIe 4.0 x16 ≈ 32e9（Hopper 类）
    #   PCIe 5.0 x16 ≈ 64e9（Blackwell / Ascend 950+ / Atlas 960）
    pcie_bandwidth: float = 32e9

    # **(2026-05-29) host_memory_per_gpu_bytes 从 GPUSpec 移到 ClusterConfig**:
    # host 配比是集群级属性 (NUMA node / 整机内存), 不是 die 算力规格的一部分;
    # 同一款 GPU 在不同集群可配不同 host 内存。 见 ClusterConfig.host_memory_per_gpu_bytes。

    # chiplet
    dies_per_package: int = 1
    intra_package_link: dict | None = None  # {bandwidth, latency, tech} when chiplet

    @property
    def bf16_vector_tflops_effective(self) -> float:
        """BF16 vector 算力（effective）。
        显式 `bf16_vector_tflops` 优先；否则按 2× fp32 推算（CUDA core / Vector unit
        packed math 比例）。"""
        if self.bf16_vector_tflops is not None:
            return self.bf16_vector_tflops
        return self.fp32_tflops * 2.0


class NodeSpec(BaseModel):
    gpus_per_node: int                 # packages per node (NOT dies)
    gpu_type: str
    gpu_specs: GPUSpec
    intra_node_topology: Literal[
        "nvlink_mesh", "nvlink_switch", "pcie", "ub_mesh", "ub_switch", "fullmesh",
    ]
    intra_node_bandwidth: float        # bytes/s single-direction per die
    intra_node_latency: float
    uplinks_per_node: int
    uplink_bandwidth_per_nic: float


# ──────────────────────────── Cluster ────────────────────────────


class ClusterConfig(BaseModel):
    name: str
    description: str
    cluster_type: Literal["single_node", "superpod", "traditional_cluster"]
    nodes: list[NodeSpec]
    inter_node_connect: Literal[
        "infiniband", "roce", "ethernet",
        "unifiedbus_v1", "unifiedbus_v2", "nvlink_switch", "none",
    ]
    inter_node_bandwidth: float        # single-direction bytes/s/die
    inter_node_latency: float
    supports_in_network_reduce: bool
    num_nodes: int
    total_gpus: int                    # total packages (NOT dies)
    logical_as_single: bool

    # **(2026-05-29) host_memory_per_gpu_bytes 从 GPUSpec 移到这里**: Host (CPU)
    # 内存配比 per GPU/die, activation offload (d2h) 搬到这里, MemoryPool /
    # validate_strategy 用这个 cap 做 host OOM 检测。 host 配比是**集群级**属性
    # (整机 NUMA node 内存), 同款 GPU 在不同集群可配不同 host 内存, 所以放 cluster
    # 而非 die 算力规格。
    # 配比口径:
    #   - 昇腾 Ascend (Atlas 950/960 / A3 / HWJ690): 192 GB (= 默认)
    #   - NVIDIA H100/H200/H800 (PCIe Gen4 DGX): 192 GB
    #   - NVIDIA B300 (HBM3e + Grace CPU): 384 GB (cluster yaml 显式覆盖)
    # 默认 192 GB; 非 192 的集群在 cluster yaml 显式写 host_memory_per_gpu_bytes。
    host_memory_per_gpu_bytes: float = 192 * 1024**3

    # M3-A: explicit topology tiers (innermost → outermost). If None,
    # _resolve_tiers() auto-derives a 2-tier list from intra/inter fields.
    topology_tiers: list[TopologyTier] | None = None

    # **FF 修 (2026-05)**: 删除原 `comm_algo_efficiency` 字段 (NCCL/HCCL ring 算法
    # 实现 overhead 二次衰减), 合并为单一 `TopologyTier.bw_utilization` 一层衰减。
    # NVIDIA cluster yaml 改用显式 topology_tiers + bw_utilization=0.85 反映
    # NCCL single-op ~85% efficiency; Ascend yaml 不动 bw_utilization 但删 algo_eff
    # → single op bus 利用率上界 = bw_utilization 直接读 (不再 × 0.8)。

    confidence: dict[str, Confidence] = Field(default_factory=lambda: {"*": "medium"})

    @property
    def total_dies(self) -> int:
        return self.total_gpus * self.nodes[0].gpu_specs.dies_per_package

    def tiers(self) -> list[TopologyTier]:
        """Resolved topology tiers. Auto-derives a 2-tier list from intra/inter
        fields when `topology_tiers` is not explicitly set, for backward-compat
        with M0/M1/M2 cluster declarations."""
        if self.topology_tiers is not None:
            return self.topology_tiers

        gpus_per_node = self.nodes[0].gpus_per_node
        dies_per_pkg = self.nodes[0].gpu_specs.dies_per_package

        derived: list[TopologyTier] = []

        # Optional tier 0 — chiplet die-to-die (only when applicable)
        ipl = self.nodes[0].gpu_specs.intra_package_link
        if dies_per_pkg > 1 and ipl is not None:
            derived.append(TopologyTier(
                name="intra_package",
                domain_size=dies_per_pkg,
                bandwidth=ipl["bandwidth"],
                latency=ipl["latency"],
                supports_in_network_reduce=False,
                technology=ipl.get("tech", "serdes"),
            ))

        # Tier "intra_node" — covers all dies in one node (or one logical SuperPoD
        # when logical_as_single=True)
        if self.logical_as_single:
            intra_size = self.total_dies
        else:
            intra_size = gpus_per_node * dies_per_pkg
        derived.append(TopologyTier(
            name="intra_node",
            domain_size=intra_size,
            bandwidth=self.nodes[0].intra_node_bandwidth,
            latency=self.nodes[0].intra_node_latency,
            supports_in_network_reduce=self.supports_in_network_reduce,
            technology=self.nodes[0].intra_node_topology,
        ))

        # Tier "inter_node" — covers entire cluster
        if self.total_dies > intra_size:
            derived.append(TopologyTier(
                name="inter_node",
                domain_size=self.total_dies,
                bandwidth=self.inter_node_bandwidth,
                latency=self.inter_node_latency,
                supports_in_network_reduce=self.supports_in_network_reduce,
                technology=self.inter_node_connect if self.inter_node_connect != "none" else "ib",
            ))

        return derived


# ────────────────────────── GPU Specs (per-die) ──────────────────────────

H100_SXM5_SPECS = GPUSpec(
    fp8_tflops=1979,
    fp16_tflops=989,
    fp32_tflops=67,
    memory_bandwidth=3.35e12,
    memory_capacity=80e9,
    launch_overhead=4e-6,
    pcie_bandwidth=32e9,         # PCIe 4.0 x16 (Hopper)
)

# **F (2026-05) 清理**: 其它 GPU specs (H800/H200/B200/B300/A100/Ascend_*)
# 已迁 yaml (llmperf/configs/yaml/gpu_specs/), 不再 hardcode。
# 仅保 H100_SXM5_SPECS (上方) 给 H100_8GPU test fixture 用。


# ─────────────────────────── Cluster fixtures ───────────────────────────



H100_8GPU = ClusterConfig(
    name="H100_8xSXM5",
    description="8 卡 H100 SXM5 单节点",
    cluster_type="single_node",
    nodes=[NodeSpec(
        gpus_per_node=8, gpu_type="H100_SXM5", gpu_specs=H100_SXM5_SPECS,
        intra_node_topology="nvlink_mesh",
        intra_node_bandwidth=450e9, intra_node_latency=1.5e-6,
        uplinks_per_node=8, uplink_bandwidth_per_nic=50e9,
    )],
    inter_node_connect="infiniband",
    inter_node_bandwidth=50e9, inter_node_latency=5e-6,
    supports_in_network_reduce=True,
    num_nodes=1, total_gpus=8, logical_as_single=True,
    confidence={"*": "high"},
)


# **F (2026-05) 清理**: 其它 17 个 cluster (H800/H200/B300/Atlas_950DT/...)
# 已迁 yaml (llmperf/configs/yaml/clusters/), 不再 hardcode。 通过
# CLUSTER_REGISTRY["<name>"] 访问。
#
# 仅保 H100_8GPU (上方) 给 20+ 单元测试 fixture 用 (8 卡单 node baseline)。



# **E (2026-05) 重构**: CLUSTER_REGISTRY 改 lazy load from yaml
# 路径: llmperf/configs/yaml/clusters/*.yaml (一个 cluster 一个文件)
# 用户加新集群: 加 yaml 文件即可, 不需要改这里的 Python。
#
# 兼容性: 仍是 dict-like (REGISTRY[name] / 'name' in REGISTRY / list(REGISTRY) /
# .keys()/.values()/.items()), 现有 dashboard / tests 不动。
#
# 上方所有 H100_8GPU / H800_*_IB / ATLAS_*_*  ClusterConfig 实例仍存在
# (作 Python import / 单元测试 fixture 用), 跟 YAML 文件内容一致。 后续 PR
# 可清理 (用 yaml 当 source of truth) 但本 PR 保 backward compat。
from llmperf.configs._yaml_loader import (
    _LazyRegistry,
    all_cluster_names,
    load_cluster_config,
)

CLUSTER_REGISTRY: dict[str, ClusterConfig] = _LazyRegistry(  # type: ignore[assignment]
    all_cluster_names, load_cluster_config, "Cluster",
)
