"""Collective-communication time estimator (M3-A scope).

Implements doc/modeling/comm_model.md §4 (Ring/RHD/DBT/NVLS AllReduce + AllGather/RS),
§5 (All-to-All with capacity factor and skew), §6.5b (PP P2P), and basic
NIC-sharing via the cluster's `nic_oversubscription` factor.

M3-A upgrade: takes ordered `topology_tiers` from the cluster (innermost
to outermost) and picks the smallest tier whose `domain_size` covers the
collective's rank count. The legacy `scope` parameter (`"intra_package"` /
`"intra_node"` / `"inter_node"`) is preserved as an explicit override.

Selection is dynamic min-time over valid algorithms (NCCL 2.24-style); no
fixed thresholds. Curves loaded from `calibration/builtin/` arrive in M3
calibration milestone (separate work).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

from llmperf.configs.cluster_configs import ClusterConfig, TopologyTier

CollectiveOp = Literal[
    "allreduce", "allgather", "reducescatter", "broadcast", "alltoall", "p2p"
]
LinkScope = Literal["intra_package", "intra_node", "inter_node"]


@dataclass(frozen=True)
class LinkParams:
    alpha: float  # latency, seconds
    beta: float  # peak bandwidth, bytes/s
    supports_in_network_reduce: bool = False  # NVLS / SHARP


@dataclass
class CommEstimate:
    op: CollectiveOp
    n_ranks: int
    bytes: float
    duration: float
    algorithm: str
    scope: str               # name of selected tier
    skew: float = 1.0        # for AlltoAll only


# Capacity-factor / skew defaults (doc/modeling/comm_model.md §5.2)
_LBF_BY_STRATEGY = {
    "aux_loss": 0.85,
    "noaux_tc": 0.95,
    "expert_choice": 1.00,
    None: 0.85,
}


def _message_size_factor(M: float) -> float:
    """Message-size dependent achievable-BW factor, normalized so peak = 1.0
    at M > 100 MB (steady-state bandwidth-bound).

    Based on NCCL paper Fig 4 + HCCL public benchmark curves（典型 ring AR
    BW utilization vs message size）:
      M ≤ 100 KB    → 0.33  (latency-bound deep ramp; α 项 dominates)
      100 KB–1 MB   → 0.33 → 0.55 (linear ramp)
      1 MB–10 MB    → 0.55 → 0.89 (linear ramp)
      10 MB–100 MB  → 0.89 → 1.00 (linear ramp)
      M > 100 MB    → 1.00 (bandwidth-bound steady state)

    跟 A 的 tier-level bw_utilization 配合：
      total_effective = bw_utilization × _message_size_factor(M)
    例：NVLink 400 GB/s × 25 MB AR
      = 400 × 0.80 × 0.95 ≈ 304 GB/s (NCCL paper 实测吻合)
    例：RoCE 50 GB/s × 100 KB p2p
      = 50 × 0.70 × 0.33 ≈ 11.6 GB/s (匹配实测小消息低效)
    """
    M_MB = M / 1e6
    if M_MB <= 0.1:
        return 0.33
    if M_MB <= 1.0:
        return 0.33 + 0.22 * (M_MB - 0.1) / 0.9
    if M_MB <= 10.0:
        return 0.55 + 0.34 * (M_MB - 1.0) / 9.0
    if M_MB <= 100.0:
        return 0.89 + 0.11 * (M_MB - 10.0) / 90.0
    return 1.0


def _bw_term(M: float, beta: float) -> float:
    """Message-size-aware bandwidth term: M / (beta × msg_size_factor(M))。

    替换原本所有 `M / link.beta` 的直接除法，把 message-size 利用率曲线
    内化进 BW 项。小消息时分母被打折（消息越小，achievable BW 越低），
    大消息（>100MB）维持原始 beta。
    """
    if M <= 0:
        return 0.0
    return M / (beta * _message_size_factor(M))


def _cluster_vendor(cluster: ClusterConfig) -> str:
    """Infer collective-library vendor from cluster's technology mix。

    返回 "nccl" / "hccl" / "generic"。决定 `estimate()` 的 tiebreaker：
    - NCCL (NVIDIA H800/H100/B300): 大消息偏 NVLS，小消息偏 ring
    - HCCL (Ascend Atlas 950/960): 全部偏 hier（hier_AR / hier_AG / hier_RS）
    - generic (老 RoCE-only / mixed): 维持 min-time，无 tiebreaker
    """
    # 看 intra-node topology 主导
    intra = cluster.nodes[0].intra_node_topology if cluster.nodes else ""
    if "nvlink" in intra:
        return "nccl"
    if "ub_" in intra or "unifiedbus" in intra:
        return "hccl"
    # fallback: 看 inter-node
    if "unifiedbus" in cluster.inter_node_connect:
        return "hccl"
    return "generic"


def _tier_to_link(tier: TopologyTier) -> LinkParams:
    """Build LinkParams from a TopologyTier.

    `beta` is **effective** bandwidth = nominal × bw_utilization。所有下游公式
    都用 `link.beta`，所以这一处乘上利用率就让 ring/RHD/DBT/NVLS/hier 全部
    自动吃 nominal→achievable 折扣，不用改公式。

    tier.bw_utilization 由 TopologyTier model_validator 根据 technology 自动
    填（NVLink 0.80 / UB 0.65 / RoCE 0.70 等），也可以显式覆盖。
    """
    return LinkParams(
        alpha=tier.latency,
        beta=tier.effective_bandwidth,
        supports_in_network_reduce=tier.supports_in_network_reduce,
    )


class CommModel:
    """Estimates collective-communication time on a given cluster."""

    def __init__(self, cluster: ClusterConfig) -> None:
        self.cluster = cluster
        self.tiers: list[TopologyTier] = cluster.tiers()

        # Legacy convenience attributes used by existing tests / dashboards.
        # `intra_pkg` = chiplet die-to-die tier (if any)
        # `intra`     = tier just covering all dies in a node / SuperPoD
        # `inter`     = outermost tier
        intra_pkg_tier = next(
            (t for t in self.tiers if t.name == "intra_package"), None
        )
        if intra_pkg_tier:
            self.intra_pkg = _tier_to_link(intra_pkg_tier)
        else:
            # No chiplet → fall back to next tier
            self.intra_pkg = _tier_to_link(self.tiers[0])

        # First non-package tier is treated as "intra"
        non_pkg_tiers = [t for t in self.tiers if t.name != "intra_package"]
        self.intra = _tier_to_link(non_pkg_tiers[0]) if non_pkg_tiers else _tier_to_link(self.tiers[0])
        # "inter" prefers an explicit non-intra outermost tier; if topology
        # has only one logical tier (e.g. single_node clusters), fall back
        # to the cluster's explicit inter_node_* fields so cross-node
        # references still work.
        if len(non_pkg_tiers) >= 2:
            self.inter = _tier_to_link(non_pkg_tiers[-1])
        else:
            # Fallback: 没有显式 inter tier 时用 cluster.inter_node_* 字段。
            # 应用 default utilization 跟 _BW_UTIL_BY_TECH 一致：按 inter_node_connect
            # technology 查表，没匹配的 fallback 0.70。
            from llmperf.configs.cluster_configs import _BW_UTIL_BY_TECH
            inter_util = _BW_UTIL_BY_TECH.get(cluster.inter_node_connect, 0.70)
            self.inter = LinkParams(
                alpha=cluster.inter_node_latency,
                beta=cluster.inter_node_bandwidth * inter_util,
                supports_in_network_reduce=cluster.supports_in_network_reduce,
            )

        node = cluster.nodes[0]
        self.gpus_per_node = node.gpus_per_node
        self.dies_per_package = node.gpu_specs.dies_per_package
        # Vendor (NCCL/HCCL/generic) 影响算法选择 tiebreaker
        self.vendor = _cluster_vendor(cluster)

    @staticmethod
    def _pick_with_vendor_preference(
        candidates: dict[str, float], vendor: str, M: float,
    ) -> tuple[str, float]:
        """Pick algorithm from candidates。

        默认 min-time。当多个算法在 min_time 的 1.10× 容差内时，按 vendor
        偏好选：
        - hccl: 偏 hier_* (Huawei HCCL 实际默认走 hier)
        - nccl: M>4MB 偏 nvls / M<4MB 偏 ring (NVIDIA NCCL 默认)
        - generic: 不偏，直接 min-time

        Tiebreaker 不放宽真实 duration，只影响 algorithm 选谁；duration 用
        被选算法的实际 time（不打折）。
        """
        # 过滤 inf (不适用的算法)
        valid = {k: v for k, v in candidates.items() if v != float("inf")}
        if not valid:
            return min(candidates.items(), key=lambda kv: kv[1])
        min_dur = min(valid.values())
        TIE_BAND = 1.10
        near_min = {k: v for k, v in valid.items() if v <= min_dur * TIE_BAND}

        # Vendor 偏好
        if vendor == "hccl":
            # 找第一个 hier_* 候选
            for k, v in near_min.items():
                if k.startswith("hier_"):
                    return k, v
        elif vendor == "nccl":
            # 大消息 (M > 4 MB) 偏 NVLS，小消息偏 ring
            preferred = "nvls" if M > 4e6 else "ring"
            if preferred in near_min:
                return preferred, near_min[preferred]
            # NVLS 不可用时，nccl 也偏 ring（NCCL 默认）
            if "ring" in near_min:
                return "ring", near_min["ring"]

        # generic 或没匹配 → min-time
        return min(valid.items(), key=lambda kv: kv[1])

    # ─── tier picker (M3-A) ───
    def _pick_tier(self, n_ranks: int) -> TopologyTier:
        """Smallest tier whose domain_size ≥ n_ranks. Falls back to outermost."""
        for t in self.tiers:
            if n_ranks <= t.domain_size:
                return t
        return self.tiers[-1]

    def _resolve_link(
        self, n_ranks: int, scope: LinkScope | str | None,
    ) -> tuple[LinkParams, str]:
        """If scope is None or "auto", pick by n_ranks. Else honor explicit scope."""
        if scope in (None, "auto"):
            tier = self._pick_tier(n_ranks)
            return _tier_to_link(tier), tier.name
        # Legacy named-scope path
        if scope == "intra_package":
            return self.intra_pkg, "intra_package"
        if scope == "intra_node":
            return self.intra, "intra_node"
        if scope == "inter_node":
            return self.inter, "inter_node"
        # Otherwise scope might be a tier name
        for t in self.tiers:
            if t.name == scope:
                return _tier_to_link(t), t.name
        # Unknown scope → fall back to picking by n_ranks
        tier = self._pick_tier(n_ranks)
        return _tier_to_link(tier), tier.name

    # ─── primitives ───
    @staticmethod
    def _ring_allreduce(n: int, M: float, link: LinkParams) -> float:
        """Ring AllReduce: 2·(n-1)/n · M/B + 2·(n-1)·α  (design §4.1)."""
        if n <= 1 or M <= 0:
            return 0.0
        return 2.0 * (n - 1) / n * _bw_term(M, link.beta) + 2.0 * (n - 1) * link.alpha

    @staticmethod
    def _rhd_allreduce(n: int, M: float, link: LinkParams) -> float:
        """Recursive halving-doubling: 2·log2(n)·α + 2·(n-1)/n·M/B (§4.2)."""
        if n <= 1 or M <= 0:
            return 0.0
        return (
            2.0 * math.log2(n) * link.alpha
            + 2.0 * (n - 1) / n * _bw_term(M, link.beta)
        )

    @staticmethod
    def _dbt_allreduce(n: int, M: float, link: LinkParams) -> float:
        """Double-binary-tree: 2·log2(n)·α + 2·M/B (§4.3)."""
        if n <= 1 or M <= 0:
            return 0.0
        return 2.0 * math.log2(n) * link.alpha + 2.0 * _bw_term(M, link.beta)

    @staticmethod
    def _nvls_allreduce(n: int, M: float, link: LinkParams) -> float:
        """In-network reduce (NVLS / SHARP): α_switch + M/B  (§4.4).

        Conservatively use 2·α to model switch hop. Only valid when the
        link supports in-network reduction and message ≥ 4 MB.
        """
        if n <= 1 or M <= 0 or M < 4 * 1024 * 1024 or not link.supports_in_network_reduce:
            return float("inf")
        return 2.0 * link.alpha + _bw_term(M, link.beta)

    @staticmethod
    def _hierarchical_allreduce(
        n_ranks: int, M: float,
        inner_size: int,
        link_inner: LinkParams, link_outer: LinkParams,
    ) -> float:
        """Two-step hierarchical AllReduce: intra ReduceScatter + inter
        AllReduce + intra AllGather. NCCL/HCCL implement this when the
        ring/tree topology is laid out hierarchically across tiers; for
        large n_ranks crossing slow outer tiers, only M/inner_size needs
        to traverse the slow link instead of the full M.
        """
        if (
            n_ranks <= 1 or M <= 0 or inner_size <= 1 or inner_size >= n_ranks
            or n_ranks % inner_size != 0
        ):
            return float("inf")
        outer_size = n_ranks // inner_size
        # 1) Intra-tier ReduceScatter, each rank ends up with M/inner_size
        t_rs = (
            (inner_size - 1) / inner_size * _bw_term(M, link_inner.beta)
            + (inner_size - 1) * link_inner.alpha
        )
        # 2) Inter-tier AllReduce on M/inner_size payload (try ring & RHD)
        m_outer = M / inner_size
        if outer_size <= 1:
            t_ar_outer = 0.0
        else:
            ring_outer = (
                2.0 * (outer_size - 1) / outer_size * _bw_term(m_outer, link_outer.beta)
                + 2.0 * (outer_size - 1) * link_outer.alpha
            )
            rhd_outer = (
                2.0 * math.log2(outer_size) * link_outer.alpha
                + 2.0 * (outer_size - 1) / outer_size * _bw_term(m_outer, link_outer.beta)
            )
            t_ar_outer = min(ring_outer, rhd_outer)
        # 3) Intra-tier AllGather
        t_ag = (
            (inner_size - 1) / inner_size * _bw_term(M, link_inner.beta)
            + (inner_size - 1) * link_inner.alpha
        )
        return t_rs + t_ar_outer + t_ag

    @staticmethod
    def _allgather_ring(n: int, M: float, link: LinkParams) -> float:
        """AllGather: (n-1)/n · M/B + (n-1)·α (§4.6).

        M 是 "AG 后每 rank 持有的总数据量"（即 inner_shard × n），不是输入 shard
        per rank。每 rank ring 内 send/recv (n-1)/n · M 字节。
        """
        if n <= 1 or M <= 0:
            return 0.0
        return (n - 1) / n * _bw_term(M, link.beta) + (n - 1) * link.alpha

    @staticmethod
    def _hierarchical_allgather(
        n_ranks: int, M: float,
        inner_size: int,
        link_inner: LinkParams, link_outer: LinkParams,
    ) -> float:
        """Two-step hierarchical AllGather: intra-AG within inner tier first,
        then inter-AG across outer tier. NCCL/HCCL 实际算法。

        2D 拓扑：n = inner × outer，每 rank 初始持 M/n shard，AG 后持 M。
        - Step 1 (intra-AG within inner group): 每 inner group 内 AG。
          group 内 total data = inner × M/n = M/outer。
          每 rank ring time = (inner-1)/inner × (M/outer) / B_intra。
        - Step 2 (inter-AG across outer groups): 同 intra 位置的 outer ranks 间 AG。
          outer 间 total data = outer × M/outer = M。
          每 rank ring time = (outer-1)/outer × M / B_outer。

        关键优化：intra 步骤 traffic 是 M/outer（小），主成本是 inter 步骤；
        vs 单层 ring AG over n 全部走 outer link 传 M。
        """
        if (
            n_ranks <= 1 or M <= 0 or inner_size <= 1 or inner_size >= n_ranks
            or n_ranks % inner_size != 0
        ):
            return float("inf")
        outer_size = n_ranks // inner_size
        intra_M = M / outer_size
        t_intra = (
            (inner_size - 1) / inner_size * _bw_term(intra_M, link_inner.beta)
            + (inner_size - 1) * link_inner.alpha
        )
        t_inter = (
            (outer_size - 1) / outer_size * _bw_term(M, link_outer.beta)
            + (outer_size - 1) * link_outer.alpha
        )
        return t_intra + t_inter

    @staticmethod
    def _hierarchical_reducescatter(
        n_ranks: int, M: float,
        inner_size: int,
        link_inner: LinkParams, link_outer: LinkParams,
    ) -> float:
        """Two-step hierarchical ReduceScatter（hier-AG 的反向）。

        每 rank 初始持 M，RS 后每 rank 持 M/n（带 reduce 累加值）。
        - Step 1 (inter-RS first): outer ranks RS over M data each。
          每 rank time = (outer-1)/outer × M / B_outer。
        - Step 2 (intra-RS): inner group RS over remaining M/outer data each。
          每 rank time = (inner-1)/inner × (M/outer) / B_intra。

        总 time 跟 hier-AG 对称（bytes 流向相反，时间相同）。
        """
        if (
            n_ranks <= 1 or M <= 0 or inner_size <= 1 or inner_size >= n_ranks
            or n_ranks % inner_size != 0
        ):
            return float("inf")
        outer_size = n_ranks // inner_size
        intra_M = M / outer_size
        t_inter = (
            (outer_size - 1) / outer_size * _bw_term(M, link_outer.beta)
            + (outer_size - 1) * link_outer.alpha
        )
        t_intra = (
            (inner_size - 1) / inner_size * _bw_term(intra_M, link_inner.beta)
            + (inner_size - 1) * link_inner.alpha
        )
        return t_inter + t_intra

    @staticmethod
    def _broadcast_pipeline(n: int, M: float, link: LinkParams) -> float:
        """Pipeline tree broadcast: M/B + (log2(n) + n - 1)·α (§4.7)."""
        if n <= 1 or M <= 0:
            return 0.0
        return _bw_term(M, link.beta) + (math.log2(n) + n - 1) * link.alpha

    # ─── All-to-All with capacity / skew (design §5) ───
    @staticmethod
    def _alltoall(n: int, M: float, link: LinkParams, skew: float = 1.0) -> float:
        """Naive single-tier all-to-all: (n-1) · (α + M/(n·B)).

        每对 ranks 直接走 link，不利用 hierarchical 拓扑。适合 single-tier
        cluster；多 tier cluster 用 `_hierarchical_alltoall`。

        Plus skew penalty: t *= skew, padding overhead 0.10·(skew-1)·M/B.
        """
        if n <= 1 or M <= 0:
            return 0.0
        # 每对 ranks 实际发送 M/n bytes（n-1 pairs），用该 size 算 BW 利用率
        per_pair_M = M / n
        base = (n - 1) * (link.alpha + _bw_term(per_pair_M, link.beta))
        padding_overhead = 0.10 * max(0.0, skew - 1) * _bw_term(M, link.beta)
        return base * skew + padding_overhead

    @staticmethod
    def _hierarchical_alltoall(
        n_ranks: int, M: float,
        inner_size: int,
        link_inner: LinkParams, link_outer: LinkParams,
        skew: float = 1.0,
    ) -> float:
        """Two-step hierarchical alltoall（NCCL/HCCL 实际算法）：
        - Step 1 (intra-a2a within inner group): 每 inner_size 内做 a2a，per-rank
          bytes ≈ (inner-1)/inner × M（标准 ring a2a 公式）
        - Step 2 (inter-a2a across outer groups, cooperative): outer 间 a2a，
          但 **inner ranks 共担 outer 传输负担** → per-rank inter-link bytes ≈
          M / inner_size（而非 M）。这是 hier-a2a 节省 slow inter-link 的核心。

        实测对比 (DSV3 ep=256 × H800: M=0.5GB, inner=8, outer=32)：
        - naive: 11-13ms (M 全程走 inter-link 50 GB/s)
        - hier:  ~2.5ms (inter 部分只走 M/8 ≈ 60MB)
        - 改善 ~5×

        skew (load imbalance) 跟 naive 一样直接乘 total。
        """
        if (
            n_ranks <= 1 or M <= 0 or inner_size <= 1 or inner_size >= n_ranks
            or n_ranks % inner_size != 0
        ):
            return float("inf")
        outer_size = n_ranks // inner_size
        # Step 1: intra-tier a2a, per-rank ring time
        t_intra = (
            (inner_size - 1) / inner_size * _bw_term(M, link_inner.beta)
            + (inner_size - 1) * link_inner.alpha
        )
        # Step 2: inter-tier a2a with cooperative sharing — per-rank inter bytes
        # 是 M/inner（每 inner rank 只 carry 1/inner 的 inter 流量）
        inter_M = M / inner_size
        t_inter = (
            (outer_size - 1) / outer_size * _bw_term(inter_M, link_outer.beta)
            + (outer_size - 1) * link_outer.alpha
        )
        padding_overhead = 0.10 * max(0.0, skew - 1) * _bw_term(M, link_outer.beta)
        return (t_intra + t_inter) * skew + padding_overhead

    @staticmethod
    def _p2p(M: float, link: LinkParams) -> float:
        """Point-to-point send/recv: α + M/B。

        Note: 老版本有 `eff_factor = M / (M + 64KB)` 小消息惩罚，被
        `_bw_term` 的 `_message_size_factor` 取代——后者数据来源更可靠
        (NCCL paper benchmark 曲线) 且跟所有 collective 统一。
        """
        if M <= 0:
            return 0.0
        return link.alpha + _bw_term(M, link.beta)

    # ─── high-level entry point ───
    def estimate(
        self,
        op: CollectiveOp,
        n_ranks: int,
        bytes_per_rank: float,
        scope: LinkScope | str | None = None,
        balancing_strategy: str | None = None,
        load_balance_factor: float | None = None,
        disable_hier: bool = False,
        rank_set: frozenset[int] | None = None,
        placement=None,  # RankPlacement | None
    ) -> CommEstimate:
        """Estimate collective duration.

        Args:
            disable_hier: when True, **skip all hier_* algorithm candidates**
                and only consider ring/rhd/dbt/nvls/naive on the chosen
                scope's link. Use this for collectives whose participating
                ranks are **non-contiguous** in the topology — e.g. HSDP
                cross-group AR has `num_replicas` group leaders spread across
                multiple outermost domains (8 SuperPoDs × 16 leaders each),
                so a `hier_switch_64` candidate is mathematically valid
                (`128 % 64 == 0`) but **physically unreachable** — no 64-rank
                subset of the leader set is co-located in a single switch_64
                domain. Setting `disable_hier=True` forces the estimator to
                use ring on the outer link, matching physics.

                See doc/modeling/comm_placement.md §2.2 and §3 (Phase 1) for the
                broader placement framework. Default False keeps existing
                behavior for collectives with assumed contiguous placement
                (TP AR / EP A2A within a single switch_64 / superpod_1024).
            rank_set: 参与该 collective 的 die id 集合 (frozenset[int])。**v2
                可选**：传了 + placement 不为 None 时，自动调
                `placement.resolve_collective_tiers(rank_set)` 反推 scope +
                disable_hier，覆盖 caller 显式传的 scope/disable_hier 值。这是
                Phase D placement bug 修复机制（HSDP xgroup AR / PP P2P /
                cross-pod EP A2A 三类不再依赖 caller 显式标 scope）。v1 caller
                不传，行为不变。
            placement: RankPlacement 实例（来自 rank_placement.assign_placement）。
                跟 rank_set 配合使用；缺一不可（rank_set 没 placement 没法反推）。
        """
        # Phase D：rank_set + placement → 自动反推 scope + disable_hier
        if rank_set is not None and placement is not None:
            try:
                resolved_scope, resolved_dh = placement.resolve_collective_tiers(rank_set)
                scope = resolved_scope
                disable_hier = disable_hier or resolved_dh
            except Exception:
                # placement 未 attach_resolver / rank_set 含未知 rank → 退回 caller 值
                pass

        link, scope_name = self._resolve_link(n_ranks, scope)

        algo: str
        skew = 1.0

        if op == "allreduce":
            candidates: dict[str, float] = {
                "ring": self._ring_allreduce(n_ranks, bytes_per_rank, link),
                "rhd": self._rhd_allreduce(n_ranks, bytes_per_rank, link),
                "dbt": self._dbt_allreduce(n_ranks, bytes_per_rank, link),
                "nvls": self._nvls_allreduce(n_ranks, bytes_per_rank, link),
            }
            # Hierarchical AR: each inner tier covering < n_ranks ranks
            # becomes a candidate inner_size. Skip intra_package (chiplet
            # die-to-die is not part of any collective ring).
            # Skip entirely if `disable_hier=True` (non-contiguous placement —
            # see docstring + doc/modeling/comm_placement.md §2.2).
            if not disable_hier:
                for inner_tier in self.tiers:
                    if inner_tier.name == "intra_package":
                        continue
                    if inner_tier.domain_size >= n_ranks:
                        continue
                    if n_ranks % inner_tier.domain_size != 0:
                        continue
                    candidates[f"hier_{inner_tier.name}"] = (
                        self._hierarchical_allreduce(
                            n_ranks, bytes_per_rank,
                            inner_tier.domain_size,
                            _tier_to_link(inner_tier),
                            link,
                        )
                    )
            algo, t = self._pick_with_vendor_preference(
                candidates, self.vendor, bytes_per_rank,
            )
        elif op in ("allgather", "reducescatter"):
            # 跟 AR 同套路：先取 ring 作 baseline，再枚举每个 inner tier 作 hier 候选，
            # 取 min。这样让 ZeRO-3 layer AG/RS、HSDP cross-group 等 collective 走
            # hier 算法，跨慢链路 (IB / inter-superpod) 时不再传完整 M 字节。
            candidates: dict[str, float] = {
                "ring": self._allgather_ring(n_ranks, bytes_per_rank, link),
            }
            hier_fn = (
                self._hierarchical_allgather if op == "allgather"
                else self._hierarchical_reducescatter
            )
            if not disable_hier:
                for inner_tier in self.tiers:
                    if inner_tier.name == "intra_package":
                        continue
                    if inner_tier.domain_size >= n_ranks:
                        continue
                    if n_ranks % inner_tier.domain_size != 0:
                        continue
                    candidates[f"hier_{inner_tier.name}"] = hier_fn(
                        n_ranks, bytes_per_rank,
                        inner_tier.domain_size,
                        _tier_to_link(inner_tier),
                        link,
                    )
            algo, t = self._pick_with_vendor_preference(
                candidates, self.vendor, bytes_per_rank,
            )
        elif op == "broadcast":
            t = self._broadcast_pipeline(n_ranks, bytes_per_rank, link)
            algo = "pipeline_tree"
        elif op == "alltoall":
            lbf = load_balance_factor or _LBF_BY_STRATEGY.get(balancing_strategy, 0.85)
            skew = 1.0 / max(lbf, 0.5)
            # naive 作 baseline；多 tier 集群额外加 hier 候选
            candidates = {
                "naive": self._alltoall(n_ranks, bytes_per_rank, link, skew=skew),
            }
            if not disable_hier:
                for inner_tier in self.tiers:
                    if inner_tier.name == "intra_package":
                        continue
                    if inner_tier.domain_size >= n_ranks:
                        continue
                    if n_ranks % inner_tier.domain_size != 0:
                        continue
                    candidates[f"hier_{inner_tier.name}"] = self._hierarchical_alltoall(
                        n_ranks, bytes_per_rank,
                        inner_tier.domain_size,
                        _tier_to_link(inner_tier),
                        link,
                        skew=skew,
                    )
            algo, t = self._pick_with_vendor_preference(
                candidates, self.vendor, bytes_per_rank,
            )
        elif op == "p2p":
            t = self._p2p(bytes_per_rank, link)
            algo = "p2p"
        else:
            raise ValueError(f"unsupported op {op}")

        # **FF 修 (2026-05)**: 删除原 `comm_algo_efficiency` 二次衰减 (HCCL/NCCL
        # ring 算法实现 overhead), 合并到 per-tier `bw_utilization` 单一衰减。
        # NVIDIA cluster yaml 加 bw_utilization=0.85 反映 NCCL single-op
        # ~85% efficiency; Ascend yaml 保持 bw_utilization (0.65 intra / 0.7 RoCE
        # / 0.85 serdes), 删 algo_eff=0.8 后 single op 上界涨 25%。
        # 用户原意: simulator 只有一层 efficiency parameter, 不要两层叠加。

        return CommEstimate(
            op=op,
            n_ranks=n_ranks,
            bytes=bytes_per_rank,
            duration=t,
            algorithm=algo,
            scope=scope_name,
            skew=skew,
        )
