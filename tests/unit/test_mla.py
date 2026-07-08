"""Unit tests for MLA op (doc/modeling/op_model.md §3.3)."""

from __future__ import annotations

import pytest

from llmperf.configs.cluster_configs import H100_8GPU
from llmperf.models.op_model import OpModel


@pytest.fixture
def op() -> OpModel:
    spec = H100_8GPU.nodes[0].gpu_specs
    return OpModel(spec, gpu_type="H100_SXM5")


def test_mla_block_emits_all_substeps(op: OpModel) -> None:
    """MLA block returns the 7 named sub-estimates."""
    parts = op.mla_block(
        batch=1,
        seq_len=4096,
        hidden=7168,
        num_heads=128,
        q_lora_rank=1536,
        kv_lora_rank=512,
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
        v_head_dim=128,
    )
    # 加 q_norm + kv_norm (DSV3 §3.3) 后 mla_block 共 9 个子算子
    assert set(parts.keys()) == {
        "c_q", "q_norm", "q_nope_up", "q_rope_up",
        "c_kv", "kv_norm", "kv_up",
        "fa_core", "out_proj",
    }
    for name, est in parts.items():
        # q_norm / kv_norm 是 rmsnorm，flops 不 == 0 但 IO-bound
        assert est.flops >= 0
        assert est.duration > 0


def test_mla_c_q_flops_matches_2bskq(op: OpModel) -> None:
    """c_q FLOPs = 2 · B·S · q_lora_rank · hidden."""
    B, S, d = 1, 4096, 7168
    q_lora = 1536
    parts = op.mla_block(
        batch=B, seq_len=S, hidden=d, num_heads=128,
        q_lora_rank=q_lora, kv_lora_rank=512,
        qk_nope_head_dim=128, qk_rope_head_dim=64, v_head_dim=128,
    )
    expected = 2 * B * S * d * q_lora
    assert parts["c_q"].flops == expected


def test_mla_fa_core_dominated_by_qk_when_long_seq(op: OpModel) -> None:
    """For long seq, the attention core's S² term dominates."""
    parts_short = op.mla_block(
        batch=1, seq_len=512, hidden=7168, num_heads=128,
        q_lora_rank=1536, kv_lora_rank=512,
        qk_nope_head_dim=128, qk_rope_head_dim=64, v_head_dim=128,
    )
    parts_long = op.mla_block(
        batch=1, seq_len=8192, hidden=7168, num_heads=128,
        q_lora_rank=1536, kv_lora_rank=512,
        qk_nope_head_dim=128, qk_rope_head_dim=64, v_head_dim=128,
    )
    # FA-core scales O(S²); other gemms scale O(S). Ratio of FA grows.
    short_ratio = parts_short["fa_core"].flops / parts_short["c_q"].flops
    long_ratio = parts_long["fa_core"].flops / parts_long["c_q"].flops
    assert long_ratio > short_ratio * 4  # 16x increase in S² vs S, allow slack
