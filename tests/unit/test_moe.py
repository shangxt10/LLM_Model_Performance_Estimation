"""Unit tests for MoE routing + dispatch (doc/modeling/op_model.md §3.4 + comm §5.2)."""

from __future__ import annotations

import pytest

from llmperf.configs.cluster_configs import H100_8GPU
from llmperf.configs.model_configs import MODEL_REGISTRY

DEEPSEEK_V3 = MODEL_REGISTRY["DeepSeekV3-BF16"]   # legacy alias (F 清理)
from llmperf.models.comm_model import CommModel
from llmperf.models.memory_model import (
    _count_active_params,
    _count_params,
    _count_params_expert,
    _count_params_non_expert,
)
from llmperf.models.op_model import OpModel


@pytest.fixture
def op() -> OpModel:
    spec = H100_8GPU.nodes[0].gpu_specs
    return OpModel(spec, gpu_type="H100_SXM5")


def test_router_flops_scales_with_n_experts(op: OpModel) -> None:
    e1 = op.moe_router(1, 4096, 7168, num_routed_experts=128)
    e2 = op.moe_router(1, 4096, 7168, num_routed_experts=256)
    # FLOPs roughly doubles when n_experts doubles (the linear projection part)
    assert e2.flops > e1.flops * 1.8


def test_a2a_skew_increases_time(op: OpModel) -> None:
    """Lower load_balance_factor → larger skew → longer a2a time."""
    cm = CommModel(H100_8GPU)
    bal = cm.estimate("alltoall", n_ranks=8, bytes_per_rank=1e8, load_balance_factor=1.0)
    skewed = cm.estimate("alltoall", n_ranks=8, bytes_per_rank=1e8, load_balance_factor=0.5)
    assert skewed.duration > bal.duration


def test_a2a_balancing_strategy_table() -> None:
    """noaux_tc default LBF (DeepSeek style) yields lower skew than aux_loss."""
    cm = CommModel(H100_8GPU)
    aux = cm.estimate("alltoall", n_ranks=8, bytes_per_rank=1e8, balancing_strategy="aux_loss")
    noaux = cm.estimate("alltoall", n_ranks=8, bytes_per_rank=1e8, balancing_strategy="noaux_tc")
    assert noaux.duration < aux.duration


def test_deepseek_v3_param_count_total_in_range() -> None:
    """DeepSeek V3 total params ≈ 671B (paper)."""
    p = _count_params(DEEPSEEK_V3)
    assert 600e9 < p < 750e9, f"got {p/1e9:.1f}B"


def test_deepseek_v3_active_params_in_range() -> None:
    """DeepSeek V3 active per token ≈ 37B (paper)."""
    a = _count_active_params(DEEPSEEK_V3)
    assert 30e9 < a < 50e9, f"got {a/1e9:.1f}B"


def test_expert_vs_non_expert_param_split_consistent() -> None:
    """expert + non_expert == total."""
    total = _count_params(DEEPSEEK_V3)
    expert = _count_params_expert(DEEPSEEK_V3)
    non_expert = _count_params_non_expert(DEEPSEEK_V3)
    assert abs((expert + non_expert) - total) < 1, "split must equal total"
    assert expert > 0 and non_expert > 0


def test_active_params_for_dense_equals_total() -> None:
    """For non-MoE models, active == total."""
    from llmperf.configs.model_configs import LLAMA3_8B
    assert _count_active_params(LLAMA3_8B) == _count_params(LLAMA3_8B)
