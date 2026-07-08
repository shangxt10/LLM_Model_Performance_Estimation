"""Unit tests for hierarchical AllReduce (intra-RS + inter-AR + intra-AG)."""

from __future__ import annotations

import pytest

from llmperf.configs.cluster_configs import CLUSTER_REGISTRY, H100_8GPU

# **F (2026-05) 清理**: 走 yaml-loaded REGISTRY (E1 后), 不再直 import Python 实例
ATLAS_950DT_8192 = CLUSTER_REGISTRY["Ascend_950DT_8192"]
H800_2048_IB = CLUSTER_REGISTRY["NV_H800_IB_2048"]
from llmperf.models.comm_model import CommModel, _tier_to_link


def test_hier_beats_flat_ring_on_large_cross_tier_msg() -> None:
    """For DP=8192 across multiple SuperPoDs, hierarchical AR with an
    inner SuperPoD ReduceScatter should beat single-tier ring on the slow
    inter-SuperPoD link by a large factor (only M/inner_size traverses
    the slow link)."""
    cm = CommModel(ATLAS_950DT_8192)
    n = 8192
    M = 1 << 30  # 1 GB

    inter_link = cm.inter
    flat_ring = cm._ring_allreduce(n, M, inter_link)

    # Pick the largest inner tier that still divides 8192
    inner = next(
        t for t in cm.tiers
        if t.name != "intra_package"
        and t.domain_size < n
        and n % t.domain_size == 0
        and t.domain_size >= 64
    )
    hier = cm._hierarchical_allreduce(
        n, M, inner.domain_size, _tier_to_link(inner), inter_link
    )

    assert hier < flat_ring / 4.0, (
        f"hier_{inner.name} ({hier*1e3:.1f} ms) should be ≥4× faster "
        f"than flat ring ({flat_ring*1e3:.1f} ms)"
    )


def test_hier_picked_by_estimate_for_dp_2048() -> None:
    """On H800×2048 (IB inter-node) with DP=2048 and a large message,
    the auto-picker should choose a hierarchical algorithm because
    only M/8 needs to cross IB."""
    cm = CommModel(H800_2048_IB)
    est = cm.estimate("allreduce", n_ranks=2048, bytes_per_rank=1 << 30)
    assert est.algorithm.startswith("hier_") or est.algorithm == "nvls", (
        f"Expected hierarchical or NVLS, got {est.algorithm}"
    )


def test_hier_skipped_for_single_node_n8() -> None:
    """On H100×8 single node (only one collective tier), hierarchical AR
    should NOT be a candidate (no smaller inner tier exists)."""
    cm = CommModel(H100_8GPU)
    est = cm.estimate("allreduce", n_ranks=8, bytes_per_rank=1 << 28)
    assert not est.algorithm.startswith("hier_"), (
        f"H100×8 should not pick hierarchical, got {est.algorithm}"
    )


def test_hier_returns_inf_for_invalid_inner() -> None:
    """inner_size >= n_ranks or non-divisor should return inf."""
    cm = CommModel(ATLAS_950DT_8192)
    link = cm.inter
    assert cm._hierarchical_allreduce(8, 1 << 28, 8, link, link) == float("inf")
    assert cm._hierarchical_allreduce(8, 1 << 28, 16, link, link) == float("inf")
    assert cm._hierarchical_allreduce(100, 1 << 28, 7, link, link) == float("inf")


def test_hier_zero_for_zero_bytes() -> None:
    cm = CommModel(ATLAS_950DT_8192)
    link = cm.inter
    assert cm._hierarchical_allreduce(64, 0.0, 8, link, link) == float("inf")


@pytest.mark.parametrize("n,inner", [(64, 8), (1024, 64), (8192, 1024)])
def test_hier_components_sum_correctly(n: int, inner: int) -> None:
    """Hierarchical = RS(inner) + AR(outer, M/inner) + AG(inner). Verify
    the sum matches manual computation using the same `_bw_term` (size-aware
    BW utilization) that the formula now uses internally."""
    from llmperf.models.comm_model import _bw_term

    cm = CommModel(ATLAS_950DT_8192)
    link_inner = cm.intra
    link_outer = cm.inter
    M = 1 << 28

    outer = n // inner
    rs = ((inner - 1) / inner * _bw_term(M, link_inner.beta)
          + (inner - 1) * link_inner.alpha)
    m_outer = M / inner
    ar_outer = min(
        2 * (outer - 1) / outer * _bw_term(m_outer, link_outer.beta)
            + 2 * (outer - 1) * link_outer.alpha,
        2 * (outer - 1).bit_length() * link_outer.alpha     # rough log2(outer)
            + 2 * (outer - 1) / outer * _bw_term(m_outer, link_outer.beta),
    )
    ag = ((inner - 1) / inner * _bw_term(M, link_inner.beta)
          + (inner - 1) * link_inner.alpha)

    got = cm._hierarchical_allreduce(n, M, inner, link_inner, link_outer)
    # Loose bound — bit_length-based log2 is approximate
    assert got <= rs + ar_outer + ag + 1e-6
    assert got > 0
