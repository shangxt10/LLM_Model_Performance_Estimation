"""Unit tests for comm_model collective formulas (doc/modeling/comm_model.md §4)."""

from __future__ import annotations

import math

import pytest

from llmperf.configs.cluster_configs import H100_8GPU
from llmperf.models.comm_model import CommModel


@pytest.fixture
def cm() -> CommModel:
    return CommModel(H100_8GPU)


def test_ring_allreduce_formula(cm: CommModel) -> None:
    """Ring AllReduce: 2·(n-1)/n · M/B + 2·(n-1)·α."""
    n = 8
    M = 1e8  # 100 MB
    expected = 2 * (n - 1) / n * M / cm.intra.beta + 2 * (n - 1) * cm.intra.alpha
    assert math.isclose(
        cm._ring_allreduce(n, M, cm.intra), expected, rel_tol=1e-9
    )


def test_allreduce_picks_min_algo(cm: CommModel) -> None:
    """Auto-select picks the algorithm with the smallest time."""
    est_small = cm.estimate("allreduce", n_ranks=8, bytes_per_rank=64 * 1024)
    est_large = cm.estimate("allreduce", n_ranks=8, bytes_per_rank=1e9)
    assert est_small.algorithm in ("ring", "rhd", "dbt", "nvls")
    assert est_large.algorithm in ("ring", "rhd", "dbt", "nvls")
    # For very small msg, RHD or DBT should win (latency-dominated)
    assert est_small.algorithm in ("rhd", "dbt")
    # For very large msg, on a SHARP-capable cluster NVLS wins
    assert est_large.algorithm == "nvls"


def test_allreduce_zero_cost_with_one_rank(cm: CommModel) -> None:
    est = cm.estimate("allreduce", n_ranks=1, bytes_per_rank=1e9)
    assert est.duration == 0.0


def test_allgather_one_pass(cm: CommModel) -> None:
    n = 8
    M = 1e8
    est = cm.estimate("allgather", n_ranks=n, bytes_per_rank=M)
    expected = (n - 1) / n * M / cm.intra.beta + (n - 1) * cm.intra.alpha
    assert math.isclose(est.duration, expected, rel_tol=1e-9)


def test_intra_vs_inter_scope_uses_different_link(cm: CommModel) -> None:
    intra = cm.estimate("allreduce", n_ranks=8, bytes_per_rank=1e8, scope="intra_node")
    inter = cm.estimate("allreduce", n_ranks=8, bytes_per_rank=1e8, scope="inter_node")
    # intra (NVLink 450 GB/s) much faster than inter (IB NDR 50 GB/s)
    assert intra.duration < inter.duration
