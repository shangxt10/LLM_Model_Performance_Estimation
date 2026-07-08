"""DAG-based simulator v2 — 核心数据结构。

跟 v1 `compute_graph.ComputeNode` 的关系：
- ComputeNode (v1) 只有 `name / op_class / duration / flops / mem_bytes / extras` 等
  字段，**依赖关系靠 list 顺序 + extras["prefetch"] 隐式表达**，scheduler 用
  `prev_compute_end` 时间戳串行化。
- DagNode (v2) 加 `deps: tuple[str, ...]` 显式 DAG 边 + `rank_set: frozenset[int]`
  物理参与 die + `work_demand: ResourceDemand` 拆解到独占/共享资源 + `stream_kind`
  per (rank, kind) 精确 stream 归属 + `mb_idx` 2-mb 窗用。

设计依据：design `stream-h2d-stream-purrfect-stallman.md` §2 + §2b。

**Rank-symmetric 假设**：DAG 默认只显式模拟「代表 rank」（每个 PP stage 1 rank），
独占资源 (cube/vector/FA/host_dispatch) 占代表 rank 的 stream。HSDP xgroup AR /
collective 等多 rank op 用单个 comm 节点 + `rank_set` 字段（不展开 per-rank）。

详见 `doc/modeling/comm_placement.md` Phase 2（rank placement）+ `doc/仿真原理.md`。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

# ─── 类型 alias（跟 v1 compute_graph 对齐，方便互转）──────────────────────
NodeType = Literal["compute", "comm"]
Phase = Literal["fwd", "bwd", "optim", "embed", "lm_head", "recompute"]

# v2 stream 比 v1 多 1 个 host_dispatch（per-rank 独占，模拟 CUDA/CANN runtime
# serial dispatch）+ 1 个 copy（H2D/D2H offload）。共 6 种 stream kind。
StreamKind = Literal[
    "tensorcore",     # cube engine：gemm/lm_head/muon/moe_router
    "flash_attn",     # FA warpgroup：flash_attn/mla_attn（跟 cube+vector 互斥）
    "vector",         # CUDA core / Vector unit：rmsnorm/swiglu/rope/add/...
    "comm",           # NIC / inter-tier link：所有 collective + p2p
    "copy",           # PCIe H2D/D2H：activation offload swap
    "host_dispatch",  # host CUDA/CANN runtime serial dispatch（per-rank 独占）
]

# Primary resource：节点的 critical 维度，调度器据此判断 duration 由哪个资源决定。
# 独占类 (cube/vector/fa) 按 work/peak/util；共享类 (hbm/pcie/nic/tier) 按 fair share。
PrimaryResource = Literal["cube", "vector", "fa", "hbm", "pcie", "nic", "tier"]


# ─────────────────────── 资源描述 ───────────────────────
@dataclass(frozen=True)
class StreamId:
    """per (rank, kind) 一条独占 stream queue。

    scheduler 用 `dict[StreamId, float]` 维护 `stream_avail` 时间戳；FA mutex 跨
    (rank, tensorcore) + (rank, vector) + (rank, flash_attn) 三条 stream 同步推进。
    """
    rank: int        # die index ∈ [0, cluster.total_dies)
    kind: StreamKind


@dataclass
class ResourceDemand:
    """单 DagNode 的资源需求画像（独占类是 flops，共享类是 bytes）。

    所有字段默认 0；只填非 0 的资源。例：
    - gemm node：`cube_flops=2MNK, hbm_bytes=(MK+KN+MN)·dtype`
    - rmsnorm node：`vector_flops=4·BSd, hbm_bytes=3·BSd·dtype` (vector + 重 HBM)
    - alltoall node：`nic_bytes + tier_bytes[outer_tier]=collective bytes`
    - h2d copy node：`pcie_bytes=activation bytes`
    - launch_event node：所有 0（占 host_dispatch stream `launch_overhead` 时长）
    """
    # ── 独占资源（阻塞 stream）──
    cube_flops: float = 0.0       # tensorcore stream（gemm/lm_head/muon/router）
    vector_flops: float = 0.0     # vector stream（rmsnorm/swiglu/rope/...）
    fa_flops: float = 0.0         # flash_attn stream（FA/MLA）
    # ── 共享资源（参与 fair share）──
    hbm_bytes: float = 0.0        # per-die HBM 带宽池
    pcie_bytes: float = 0.0       # per-die PCIe H2D/D2H 池
    nic_bytes: float = 0.0        # per-node NIC uplink 池
    # 跨 tier 链路：dict 设计支持 hier 算法（inner+outer 各占一份）；
    # 非 hier op 用单 entry，key = tier name (e.g. "switch_64" / "inter_superpod_8192")
    tier_bytes: dict[str, float] = field(default_factory=dict)


# ─────────────────────── DAG 节点 ───────────────────────
@dataclass
class DagNode:
    """v2 DAG 节点 —— 替代 v1 ComputeNode。

    跟 v1 ComputeNode 的字段对照：

    | v1 ComputeNode | v2 DagNode | 备注 |
    |---|---|---|
    | `name` | `node_id` | v2 强制 unique within Dag（含 mb_idx 前缀） |
    | `op_class` | `op_class` | 同 |
    | `node_type` | `node_type` | 同 (compute/comm) |
    | `stream` (str) | `stream_kind` (Literal) | v2 加 host_dispatch + copy |
    | `phase` | `phase` | 同 |
    | `duration` | `duration` | 同（nominal，来自 OpModel/CommModel） |
    | `flops_useful / flops_hw` | 同上 | 仍保留给 MFU 计算 |
    | `mem_bytes` | `mem_bytes` | 同（兼容 v1 metrics） |
    | `extras` (dict) | `extras` (dict) + 显式字段 | v1 隐式依赖 extras["prefetch"] 等；v2 提到顶层字段 |
    | — | `deps: tuple[str, ...]` | **新增**：显式 DAG 边 |
    | — | `rank_set: frozenset[int]` | **新增**：参与 die 集合 |
    | — | `work_demand: ResourceDemand` | **新增**：资源画像 |
    | — | `primary_resource` | **新增**：critical 维度 |
    | — | `mb_idx: int` | **新增**：2-mb 窗用 (0 or 1) |
    | — | `layer_idx: int | None` | **新增**：解析层号 |
    """

    # ── 标识 ──
    node_id: str                   # unique within Dag，格式 "mb{idx}/L{layer}/{op}_{phase}"
    op_class: str                  # gemm / flash_attn / mla_attn / alltoall / allreduce / ...
    node_type: NodeType            # compute or comm
    phase: Phase
    stream_kind: StreamKind        # per-stream 调度归属

    # ── 物理参与方 ──
    rank_set: frozenset[int]       # 参与 die 集合：compute 通常单 rank；comm 多 rank
    mb_idx: int                    # microbatch index (0 or 1 for 2-mb window)
    layer_idx: int | None = None   # transformer layer 编号；None for embed/lm_head/optim
    # **Phase 0 (2026-05) 真实多 stage DAG 地基**: PP stage 编号 (0..pp-1)。 PP=1 时
    # 恒为 0。 多 stage DAG (build_v2_pipeline_dag) 里同 layer 可属不同 stage; simulator
    # 按 stage_idx 把每节点的显存/host 占用路由到对应 die 的 MemoryPool (Phase 5),
    # 调度按 stage 分流 (rep_rank 已隐含, 此字段让路由不必解析 node_id)。
    stage_idx: int = 0

    # ── 时间 / 工作量 ──
    duration: float = 0.0          # nominal duration (s)，复用 OpModel/CommModel
    flops_useful: float = 0.0      # 进 MFU 分子的 flops（vector op = 0）
    flops_hw: float = 0.0          # 进 HFU 分子的 flops（含 recompute）
    mem_bytes: float = 0.0         # 总 HBM IO bytes（向后兼容 v1 metrics）

    # ── 资源画像（§2b 核心新增）──
    work_demand: ResourceDemand = field(default_factory=ResourceDemand)
    primary_resource: PrimaryResource = "cube"  # 默认 cube；按 op_class 填

    # ── 依赖（显式 DAG 边）──
    deps: tuple[str, ...] = ()     # 上游 node_id；空 tuple 表示 entry node

    # **EEE-1/2 修 (2026-05-27)**: MemoryObject lifecycle 抽象 — 节点声明消费
    # (inputs) + 产生 (outputs) 的 MemoryObject obj_id 列表。 v2 adapter 从 v1
    # ComputeNode.inputs/outputs 透传。 默认 () 空 tuple, simulator 走 aggregate
    # bytes 路径不读这俩字段 (向后兼容)。 enable_memory_lifecycle=True 时 simulator
    # 调 MemoryPool: op activate → alloc outputs + add_ref inputs, deactivate →
    # release_ref inputs。 见 llmperf.core.memory_object docstring。
    inputs: tuple[str, ...] = ()
    outputs: tuple[str, ...] = ()

    # ── 扩展 ──
    extras: dict = field(default_factory=dict)


# ─────────────────────── DAG 容器 ───────────────────────
@dataclass
class Dag:
    """完整 DAG：节点字典 + 入口 / 出口 + rank placement。

    DAG 通常对应「1 个 PP stage × 1-2 个 microbatch」（single-mb 或 2-mb 窗）。
    多 PP stage / 多 mb 的 outer scheduling 由 simulator_dag.run() 的 outer-loop
    公式串起来，不展开成 full m×pp DAG（详见 plan §3 single-mb + 2-mb 窗）。
    """
    nodes: dict[str, DagNode]                # by node_id, dict 保 insertion order
    entry_ids: tuple[str, ...]               # 入度 0 节点（root）
    exit_ids: tuple[str, ...]                # 出度 0 节点（sink）
    rank_placement: "RankPlacement | None" = None  # 物理 rank → die 映射；构造期可后填

    def children_of(self, node_id: str) -> list[str]:
        """正向边：哪些 node 把 node_id 列在 deps 里。

        实现策略：第一次调用时建反向 index 缓存。N=6000 一次扫秒级。
        """
        cache = getattr(self, "_children_cache", None)
        if cache is None:
            cache = {nid: [] for nid in self.nodes}
            for nid, node in self.nodes.items():
                for dep in node.deps:
                    if dep in cache:
                        cache[dep].append(nid)
            object.__setattr__(self, "_children_cache", cache)
        return cache.get(node_id, [])

    def validate(self) -> list[str]:
        """检查 DAG 完整性：deps 都在 nodes 内、无 cycle、entry/exit 计算正确。

        返回错误列表（空 = 健康）。不抛异常，让 caller 自己决定 fail 程度。
        """
        errors: list[str] = []
        # 1. deps 都在 nodes 内
        for nid, node in self.nodes.items():
            for dep in node.deps:
                if dep not in self.nodes:
                    errors.append(f"node {nid!r} has unknown dep {dep!r}")
        # 2. entry/exit 一致性
        in_degree = {nid: 0 for nid in self.nodes}
        out_degree = {nid: 0 for nid in self.nodes}
        for nid, node in self.nodes.items():
            for dep in node.deps:
                if dep in in_degree:
                    in_degree[nid] += 1
                    out_degree[dep] += 1
        actual_entries = frozenset(n for n, d in in_degree.items() if d == 0)
        actual_exits = frozenset(n for n, d in out_degree.items() if d == 0)
        if actual_entries != frozenset(self.entry_ids):
            errors.append(
                f"entry_ids mismatch: declared {sorted(self.entry_ids)} "
                f"vs actual {sorted(actual_entries)}"
            )
        if actual_exits != frozenset(self.exit_ids):
            errors.append(
                f"exit_ids mismatch: declared {sorted(self.exit_ids)} "
                f"vs actual {sorted(actual_exits)}"
            )
        # 3. cycle 检测 —— **迭代式 Kahn 拓扑排序**（不是递归 DFS）。
        # **2026-05 修**: 真实多 stage/mb pipeline DAG (build_v2_pipeline_dag) 链深
        # 可 >1000 (pp×W 个 stage 串联), 递归 DFS 会 RecursionError。 改 Kahn:
        # 按 in-degree 逐个剥离, 排不完即有 cycle (剩 in-degree>0 的就是环上节点)。
        from collections import deque as _deque
        _indeg = {nid: 0 for nid in self.nodes}
        _children: dict[str, list[str]] = {nid: [] for nid in self.nodes}
        for nid, node in self.nodes.items():
            for dep in node.deps:
                if dep in _indeg:
                    _indeg[nid] += 1
                    _children[dep].append(nid)
        _queue = _deque(nid for nid, d in _indeg.items() if d == 0)
        _sorted = 0
        while _queue:
            x = _queue.popleft()
            _sorted += 1
            for ch in _children[x]:
                _indeg[ch] -= 1
                if _indeg[ch] == 0:
                    _queue.append(ch)
        if _sorted != len(self.nodes):
            _stuck = [nid for nid, d in _indeg.items() if d > 0]
            errors.append(
                f"cycle detected: {len(_stuck)} node(s) unsortable "
                f"(e.g. {sorted(_stuck)[:3]})"
            )
        return errors


# ─────────────────────── Rank placement ───────────────────────
# 完整实现见 `rank_placement.py`；这里只 forward-declare 给 Dag 字段引用
@dataclass
class RankPlacement:
    """rank_id → 物理 die_id 映射 + dim 分组反推。

    构造算法（贪心，详见 rank_placement.py）：按 dim_priority `[tp, ep, sp, dp, pp]`
    从小到大 tier 填，让最难掩盖的通信（TP/SP）独占最快 tier。

    `resolve_collective_tiers(rank_set)` 给定一组 rank（参与某 collective 的 die 集合），
    反推 (smallest_containing_tier_name, needs_disable_hier)，自动修 HSDP xgroup AR
    跨 outer domain 时的 hier 物理不可达问题（comm_placement.md G3）。
    """
    # rank_id → {dim_name: group_idx} (e.g. rank 5 → {"pp": 0, "dp": 5, "tp": 0, ...})
    rank_to_dims: dict[int, dict[str, int]]
    # rank_id → physical die index
    rank_to_die: dict[int, int]
    # (dim_name, group_idx) → 参与该 group 的 rank 集合
    # e.g. ("ep", 0) → frozenset({die_0, die_1, ..., die_63}) for EP group 0
    dim_to_ranks: dict[tuple[str, int], frozenset[int]]

    def resolve_collective_tiers(
        self, rank_set: frozenset[int],
    ) -> tuple[str, bool]:
        """返回 (smallest_containing_tier_name, needs_disable_hier)。

        实现在 rank_placement.py。这里 stub 让 dataclass 类型完整。
        """
        # 由 rank_placement.py monkey-patch 真实实现；或者 user 自己调
        # placement.resolve_collective_tiers(...)
        raise NotImplementedError(
            "RankPlacement.resolve_collective_tiers requires "
            "llmperf.core.rank_placement.attach_resolver(placement, cluster). "
            "构造 RankPlacement 后必须先 attach 才能 resolve。"
        )


__all__ = [
    "NodeType",
    "Phase",
    "StreamKind",
    "PrimaryResource",
    "StreamId",
    "ResourceDemand",
    "DagNode",
    "Dag",
    "RankPlacement",
]
