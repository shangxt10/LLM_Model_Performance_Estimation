"""组件级显存细分测试（doc/modeling/parallel_strategy.md §3 拆 attention vs MoE/FFN）.

验证：
- Σ 组件 param ≈ param_bytes（误差 <1%，rmsnorm/tied-embed 边界）
- attention + ffn activation = activation_bytes（精确）
- MoE 模型 expert 字节 / EP 缩
- pp_send + pp_recv = pp_buffer_bytes (pp>1)
"""

from __future__ import annotations

from llmperf.configs.cluster_configs import CLUSTER_REGISTRY, H100_8GPU
from llmperf.configs.model_configs import LLAMA3_70B, MODEL_REGISTRY

H800_2048_IB = CLUSTER_REGISTRY["NV_H800_IB_2048"]
DEEPSEEK_V3 = MODEL_REGISTRY["DeepSeekV3-BF16"]
from llmperf.configs.parallel_configs import ParallelStrategy
from llmperf.models.memory_model import MemoryModel


def test_param_components_sum_matches_total_dense() -> None:
    """Llama-3-70B (dense) — Σ 组件 param ≈ param_bytes."""
    mm = MemoryModel(H100_8GPU)
    s = ParallelStrategy(attn_dp=1, tp=8, zero_stage=1, amp_dtype="bf16")
    m = mm.estimate(LLAMA3_70B, s)
    components_sum = (
        m.param_attention_bytes
        + m.param_dense_ffn_bytes
        + m.param_moe_expert_bytes
        + m.param_router_bytes
        + m.param_embed_lm_head_bytes
        + m.param_norm_bytes
        + m.param_mtp_bytes        # 新增：MTP heads (DSV3 §5)
    )
    rel_err = abs(components_sum - m.param_bytes) / max(m.param_bytes, 1.0)
    assert rel_err < 0.01, (
        f"组件之和 {components_sum/1e9:.2f} GB vs total {m.param_bytes/1e9:.2f} GB, "
        f"相对误差 {rel_err*100:.2f}% > 1%"
    )


def test_param_components_sum_matches_total_moe() -> None:
    """DSV3 (MoE) — Σ 组件 param ≈ param_bytes."""
    mm = MemoryModel(H800_2048_IB)
    s = ParallelStrategy(
        attn_dp=128, tp=8, pp=1, ep=32, zero_stage=2,
        amp_dtype="bf16", num_microbatches=1,
    )
    m = mm.estimate(DEEPSEEK_V3, s)
    components_sum = (
        m.param_attention_bytes
        + m.param_dense_ffn_bytes
        + m.param_moe_expert_bytes
        + m.param_router_bytes
        + m.param_embed_lm_head_bytes
        + m.param_norm_bytes
        + m.param_mtp_bytes        # 新增：MTP heads (DSV3 §5)
    )
    rel_err = abs(components_sum - m.param_bytes) / max(m.param_bytes, 1.0)
    assert rel_err < 0.01, (
        f"DSV3 组件之和 {components_sum/1e9:.2f} GB vs total {m.param_bytes/1e9:.2f} GB, "
        f"误差 {rel_err*100:.2f}%"
    )


def test_activation_split_matches_legacy() -> None:
    """activation_attention + activation_ffn = activation_bytes（精确，因为
    Σ 公式系数 = 10 + 24/tp 与 _ACT_BASE_COEF + _ACT_TP_COEF/tp 一致）."""
    mm = MemoryModel(H100_8GPU)
    s = ParallelStrategy(attn_dp=1, tp=8, zero_stage=1, amp_dtype="bf16")
    m = mm.estimate(LLAMA3_70B, s)
    total = m.activation_attention_bytes + m.activation_ffn_bytes
    rel_err = abs(total - m.activation_bytes) / max(m.activation_bytes, 1.0)
    assert rel_err < 1e-9, (
        f"attn {m.activation_attention_bytes/1e9:.3f} + ffn "
        f"{m.activation_ffn_bytes/1e9:.3f} ≠ total "
        f"{m.activation_bytes/1e9:.3f}"
    )


def test_moe_expert_scales_with_ep() -> None:
    """MoE expert 字节随 EP 线性缩小（router/attn 不变）."""
    mm = MemoryModel(H800_2048_IB)
    s_ep8 = ParallelStrategy(
        attn_dp=128, tp=8, pp=1, ep=8, zero_stage=2,
        amp_dtype="bf16", num_microbatches=1,
    )
    s_ep32 = ParallelStrategy(
        attn_dp=128, tp=8, pp=1, ep=32, zero_stage=2,
        amp_dtype="bf16", num_microbatches=1,
    )
    m8 = mm.estimate(DEEPSEEK_V3, s_ep8)
    m32 = mm.estimate(DEEPSEEK_V3, s_ep32)
    # expert 应该 4× 缩
    ratio = m8.param_moe_expert_bytes / max(m32.param_moe_expert_bytes, 1.0)
    assert 3.5 < ratio < 4.5, f"expert 字节 EP 8→32 应缩 4×，实测 {ratio:.2f}×"
    # Attention 不受 EP 影响
    assert abs(m8.param_attention_bytes - m32.param_attention_bytes) < 1e6


def test_dense_model_no_moe_components() -> None:
    """纯 dense 模型 (Llama-3-70B) — moe_expert / router 应为 0."""
    mm = MemoryModel(H100_8GPU)
    s = ParallelStrategy(attn_dp=1, tp=8, zero_stage=1, amp_dtype="bf16")
    m = mm.estimate(LLAMA3_70B, s)
    assert m.param_moe_expert_bytes == 0.0
    assert m.param_router_bytes == 0.0
    assert m.param_dense_ffn_bytes > 0
    assert m.param_attention_bytes > 0


def test_pp_send_recv_split() -> None:
    """pp_send + pp_recv = pp_buffer_bytes (pp>1)，pp=1 时全 0."""
    mm = MemoryModel(H800_2048_IB)
    s_pp4 = ParallelStrategy(
        attn_dp=8, tp=8, pp=4, ep=None, zero_stage=2,
        amp_dtype="bf16", num_microbatches=8,
    )
    m4 = mm.estimate(LLAMA3_70B, s_pp4)
    assert m4.pp_send_bytes > 0
    assert m4.pp_recv_bytes > 0
    assert abs(m4.pp_send_bytes + m4.pp_recv_bytes - m4.pp_buffer_bytes) < 1.0

    s_pp1 = ParallelStrategy(
        attn_dp=8, tp=8, pp=1, zero_stage=2, amp_dtype="bf16",
    )
    m1 = mm.estimate(LLAMA3_70B, s_pp1)
    assert m1.pp_send_bytes == 0.0
    assert m1.pp_recv_bytes == 0.0
    assert m1.pp_buffer_bytes == 0.0


def test_transparency_fields_populated() -> None:
    """activation_per_layer_per_mb / inflight / recompute_factor 都被填."""
    mm = MemoryModel(H100_8GPU)
    s = ParallelStrategy(
        attn_dp=1, tp=8, pp=2, num_microbatches=4,
        zero_stage=1, recompute="sublayer", amp_dtype="bf16",
    )
    m = mm.estimate(LLAMA3_70B, s)
    assert m.activation_per_layer_per_mb_bytes > 0
    assert m.inflight_microbatches == 2  # min(pp=2, num_mb=4)
    assert m.recompute_factor_used == 0.6   # sublayer
    assert m.layers_per_stage == LLAMA3_70B.num_layers // 2
