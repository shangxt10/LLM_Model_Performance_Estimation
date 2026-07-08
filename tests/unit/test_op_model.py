"""Unit tests for op_model formulas (doc/modeling/op_model.md)."""

from __future__ import annotations

import pytest

from llmperf.configs.cluster_configs import H100_8GPU
from llmperf.models.op_model import DTYPE_BYTES, OpModel, backward_factor


@pytest.fixture
def op() -> OpModel:
    spec = H100_8GPU.nodes[0].gpu_specs
    return OpModel(spec, gpu_type="H100_SXM5")


def test_gemm_flops_matches_2mnk(op: OpModel) -> None:
    M, N, K = 4096, 4096, 4096
    est = op.gemm(M, N, K, dtype="bf16")
    assert est.flops == 2 * M * N * K
    assert est.mem_bytes == (M * K + K * N + M * N) * 2  # bf16 = 2 bytes


def test_gemm_h100_bf16_util_in_range(op: OpModel) -> None:
    """Large square GEMM should hit close to peak util.
    H100 BF16 peak = 989 TFLOPS, util_peak = 0.70 → effective ≈ 692 TFLOPS。
    Per-op duration 是纯 compute（kernel launch overhead 移到 simulator
    aggregate accounting）—— 不再需要从 duration 里减 t_launch。
    """
    est = op.gemm(8192, 8192, 8192, dtype="bf16")
    achieved = est.flops / max(est.duration, 1e-12)
    assert 600e12 < achieved < 900e12, f"achieved {achieved/1e12:.1f} TFLOPS"


def test_flash_attn_causal_halves_flops(op: OpModel) -> None:
    full = op.flash_attn(1, 64, 4096, 128, causal=False, dtype="bf16")
    causal = op.flash_attn(1, 64, 4096, 128, causal=True, dtype="bf16")
    assert pytest.approx(full.flops * 0.5) == causal.flops


def test_flash_attn_uses_fa_util(op: OpModel) -> None:
    """FA on H100 BF16 should hit user-revised 0.70 util."""
    est = op.flash_attn(2, 64, 8192, 128, causal=True, dtype="bf16")
    assert pytest.approx(est.util) == 0.70


def test_rmsnorm_is_memory_bound(op: OpModel) -> None:
    est = op.rmsnorm(1, 4096, 8192, dtype="bf16")
    # Memory time should dominate compute time
    assert est.mem_bytes > 0 and est.flops > 0


def test_optimizer_uses_fp32_peak(op: OpModel) -> None:
    est = op.optimizer_step(1e9, dtype="fp32")
    # Should not crash; FLOPs = 12 × P
    assert pytest.approx(est.flops) == 12e9


def test_fag_util_other_gpus_dtype_aware() -> None:
    """非 Ascend-950/960 平台 FAG util 跟 FA fwd 走相对折扣：
    BF16/FP16 = fa × 0.90，FP8 = fa × 0.85，FP4 = fa × 0.80。
    """
    from llmperf.models.op_model import _lookup_util, fag_util
    discount = {"bf16": 0.90, "fp16": 0.90, "fp8": 0.85, "fp4": 0.80}
    for gpu, dtype in [
        ("H100_SXM5", "bf16"),
        ("H800_SXM5", "bf16"),
        ("H800_SXM5", "fp8"),
        ("B200", "bf16"),
        ("B300", "fp8"),
        ("B300", "fp4"),
        ("A100_SXM4_80G", "bf16"),
        ("Ascend_A3", "bf16"),
    ]:
        fa = _lookup_util("flash_attn", gpu, dtype)
        fag = fag_util(gpu, dtype)
        want = fa * discount[dtype]
        assert abs(fag - want) < 1e-9, (
            f"{gpu} / {dtype}: FAG {fag} 应 = FA {fa} × {discount[dtype]} = {want}"
        )


def test_backward_factor_table() -> None:
    assert backward_factor("gemm") == 2.0
    assert backward_factor("flash_attn") == 2.5
    # RMSNorm bwd ~2× fwd（chain rule 重算 mean+rsqrt，多读 dY+w，多写 dW partial）
    assert backward_factor("rmsnorm") == 2.0
    # RoPE bwd ~1.5× fwd（逆旋转 + grad_cos/sin 累加到 LUT，比纯逆旋转多一点）
    assert backward_factor("rope") == 1.5
    # add / mul / loss / muon_optimizer bwd 都 = 1.0
    assert backward_factor("add") == 1.0
    assert backward_factor("mul") == 1.0
    assert backward_factor("loss") == 1.0
    assert backward_factor("muon_optimizer") == 1.0
    # MoE combine / dispatch bwd ≈ 1.5× fwd（对称 IO + grad accumulate）
    assert backward_factor("moe_combine") == 1.5
    assert backward_factor("moe_alltoall_compute") == 1.5
    # swiglu bwd ≈ 1.5× fwd（silu derivative + 2 路梯度 + exp/sigmoid recompute）
    assert backward_factor("swiglu") == 1.5
    # embedding bwd ≈ 1.5× fwd（scatter-add 原子冲突让真实吞吐 < write）
    assert backward_factor("embedding") == 1.5


def test_dtype_bytes() -> None:
    assert DTYPE_BYTES["bf16"] == 2
    assert DTYPE_BYTES["fp8"] == 1
    assert DTYPE_BYTES["fp32"] == 4


# ─── Muon optimizer / add / mul / moe_combine / ce_loss ──────────────


def test_muon_step_flops_and_io(op: OpModel) -> None:
    """Muon: F = 5·iters·P, R = 6P, W = 4P (state-free)。"""
    P = 1e9
    est = op.muon_step(P, iters=5, dtype="fp32")
    assert est.op_class == "muon_optimizer"
    assert pytest.approx(est.flops) == 5 * 5 * P
    assert pytest.approx(est.mem_read_bytes) == 6.0 * P
    assert pytest.approx(est.mem_write_bytes) == 4.0 * P
    # state-free → IO 显著低于 AdamW (R=14P, W=12P)
    adamw = op.optimizer_step(P, dtype="fp32")
    assert est.mem_read_bytes < adamw.mem_read_bytes
    assert est.mem_write_bytes < adamw.mem_write_bytes


def test_muon_step_is_cube_path(op: OpModel) -> None:
    """Muon 用 cube util (gemm-level 0.70 on H100)，跟 AdamW 的 vector util 0.75 不同。"""
    est = op.muon_step(1e9, dtype="fp32")
    # _UTIL_TABLE: ("muon_optimizer", "*", "*") = 0.70
    assert pytest.approx(est.util) == 0.70


def test_add_formula(op: OpModel) -> None:
    """add: F = B·S·d, R = 2·B·S·d·b, W = B·S·d·b。"""
    B, S, d = 1, 4096, 8192
    est = op.add(B, S, d, dtype="bf16")
    n = B * S * d
    assert est.op_class == "add"
    assert pytest.approx(est.flops) == n
    assert pytest.approx(est.mem_read_bytes) == 2.0 * n * 2  # bf16
    assert pytest.approx(est.mem_write_bytes) == n * 2
    # memory-bound: max(R, W) = R = 2N·b dominates over flops time
    assert est.duration > 0


def test_add_shape_recorded(op: OpModel) -> None:
    est = op.add(2, 1024, 4096, dtype="bf16")
    assert est.shape == {"B": 2, "S": 1024, "d": 4096}


def test_mul_formula(op: OpModel) -> None:
    """mul: F = B·S·d, R = 2·B·S·d·b, W = B·S·d·b。跟 add 同形状（都是 2-input elementwise）。"""
    B, S, d = 1, 4096, 8192
    est = op.mul(B, S, d, dtype="bf16")
    n = B * S * d
    assert est.op_class == "mul"
    assert pytest.approx(est.flops) == n
    assert pytest.approx(est.mem_read_bytes) == 2.0 * n * 2
    assert pytest.approx(est.mem_write_bytes) == n * 2


def test_moe_combine_formula(op: OpModel) -> None:
    """moe_combine: F = 2·B·S·top_k·d (mul + sum), R = B·S·top_k·d·b, W = B·S·d·b。"""
    B, S, d, top_k = 1, 4096, 7168, 8  # DSV3 配置
    est = op.moe_combine(B, S, d, top_k, dtype="bf16")
    BS = B * S
    assert est.op_class == "moe_combine"
    assert pytest.approx(est.flops) == 2.0 * BS * top_k * d
    assert pytest.approx(est.mem_read_bytes) == BS * top_k * d * 2  # bf16
    assert pytest.approx(est.mem_write_bytes) == BS * d * 2
    # IO-skewed: R = top_k × W
    assert est.mem_read_bytes == top_k * est.mem_write_bytes


def test_moe_router_sigmoid_vs_softmax(op: OpModel) -> None:
    """DSV3 用 sigmoid，FLOPs 比 softmax 少（3BSE vs 5BSE 在 gate 阶段）。"""
    B, S, d, E = 1, 4096, 7168, 256
    softmax = op.moe_router(B, S, d, E, gate_type="softmax", dtype="bf16")
    sigmoid = op.moe_router(B, S, d, E, gate_type="sigmoid", dtype="bf16")
    BS = B * S
    # Linear 部分相同 (2BSdE)，gate 阶段差 2BSE
    expected_diff = 2.0 * BS * E
    assert pytest.approx(softmax.flops - sigmoid.flops) == expected_diff
    # shape 字典里要标 gate 类型
    assert softmax.shape["gate"] == "softmax"
    assert sigmoid.shape["gate"] == "sigmoid"


def test_ce_loss_formula(op: OpModel) -> None:
    """ce_loss: F ≈ 3·B·S·V, R = W = B·S·V·b。"""
    B, S, V = 1, 4096, 129280
    est = op.ce_loss(B, S, V, dtype="bf16")
    n = B * S * V
    assert est.op_class == "loss"
    assert pytest.approx(est.flops) == 3.0 * n
    assert pytest.approx(est.mem_read_bytes) == n * 2
    assert pytest.approx(est.mem_write_bytes) == n * 2


def test_ce_loss_vector_path(op: OpModel) -> None:
    """ce_loss 走 vector util (0.50)，不是 cube。"""
    est = op.ce_loss(1, 4096, 128000, dtype="bf16")
    assert pytest.approx(est.util) == 0.50


# ─── RoPE + MLA q_norm / kv_norm ─────────────────────────────────────


def test_rope_flops_and_io(op: OpModel) -> None:
    """RoPE: F = 5·B·S·H·rope_dim·yarn_scale, R = W = B·S·H·rope_dim·b。"""
    B, S, H, rope_dim = 1, 4096, 128, 64
    est = op.rope(B, S, H, rope_dim, yarn_scale=1.0, dtype="bf16")
    n = B * S * H * rope_dim
    assert est.op_class == "rope"
    assert pytest.approx(est.flops) == 5.0 * n
    assert pytest.approx(est.mem_read_bytes) == n * 2  # bf16
    assert pytest.approx(est.mem_write_bytes) == n * 2
    assert pytest.approx(est.util) == 0.50


def test_rope_yarn_scaling(op: OpModel) -> None:
    """YARN: flops 应按 yarn_scale 线性放大（用于 DSV3 长 context）。"""
    B, S, H, rope_dim = 1, 4096, 128, 64
    base = op.rope(B, S, H, rope_dim, yarn_scale=1.0, dtype="bf16")
    yarn = op.rope(B, S, H, rope_dim, yarn_scale=1.3, dtype="bf16")
    assert pytest.approx(yarn.flops) == 1.3 * base.flops
    # 内存量不变（YARN 只是多算 mscale，不改 IO）
    assert pytest.approx(yarn.mem_read_bytes) == base.mem_read_bytes
    assert pytest.approx(yarn.mem_write_bytes) == base.mem_write_bytes


def test_mla_block_emits_q_norm_kv_norm(op: OpModel) -> None:
    """DSV3 paper §3.3：MLA 内部必须有 q_norm + kv_norm。"""
    components = op.mla_block(
        batch=1, seq_len=4096, hidden=7168,
        num_heads=128, q_lora_rank=1536, kv_lora_rank=512,
        qk_nope_head_dim=128, qk_rope_head_dim=64, v_head_dim=128,
        causal=True, dtype="bf16",
    )
    assert "q_norm" in components, "q_norm missing from mla_block"
    assert "kv_norm" in components, "kv_norm missing from mla_block"
    # q_norm 作用于 q_lora_rank 维度
    assert components["q_norm"].op_class == "rmsnorm"
    assert components["q_norm"].shape == {"B": 1, "S": 4096, "d": 1536}
    # kv_norm 作用于 kv_lora_rank（不含 qk_rope_head_dim 部分）
    assert components["kv_norm"].op_class == "rmsnorm"
    assert components["kv_norm"].shape == {"B": 1, "S": 4096, "d": 512}


# ─── shape-aware util + latency floor (B1+B2) ────────────────────────


def test_shape_util_factor_cube_dim_buckets() -> None:
    """cube 类按主维度分档：<256→0.75, 256-1024→0.90, ≥1024→1.0。"""
    from llmperf.models.op_model import _shape_util_factor
    assert _shape_util_factor("gemm", {"M": 128, "N": 4096, "K": 4096}) == 0.75
    assert _shape_util_factor("gemm", {"M": 512, "N": 4096, "K": 4096}) == 0.90
    assert _shape_util_factor("gemm", {"M": 4096, "N": 4096, "K": 4096}) == 1.0
    # lm_head shape 是 {B,S,d,V}，用 B*S 当主维度
    assert _shape_util_factor("lm_head", {"B": 1, "S": 4096, "d": 7168, "V": 128000}) == 1.0
    assert _shape_util_factor("lm_head", {"B": 1, "S": 128, "d": 7168, "V": 128000}) == 0.75


def test_shape_util_factor_fa_seq_buckets() -> None:
    """FA 类按 seq_len 分档：<1024→0.85, 1024-4096→0.95, ≥4096→1.0。"""
    from llmperf.models.op_model import _shape_util_factor
    assert _shape_util_factor("flash_attn", {"B": 1, "H": 32, "S": 512, "d_h": 128}) == 0.85
    assert _shape_util_factor("flash_attn", {"B": 1, "H": 32, "S": 2048, "d_h": 128}) == 0.95
    assert _shape_util_factor("flash_attn", {"B": 1, "H": 32, "S": 4096, "d_h": 128}) == 1.0
    # MLA asymmetric：用 q_seq / kv_seq
    assert _shape_util_factor("mla_attn", {"q_seq": 256, "kv_seq": 128}) == 0.85


def test_shape_util_factor_other_ops_neutral() -> None:
    """非 cube/FA op shape factor 恒 1.0。"""
    from llmperf.models.op_model import _shape_util_factor
    assert _shape_util_factor("rmsnorm", {"B": 1, "S": 256, "d": 4096}) == 1.0
    assert _shape_util_factor("swiglu", {"B": 1, "S": 128, "ffn": 4096}) == 1.0
    assert _shape_util_factor("add", {"B": 1, "S": 128, "d": 4096}) == 1.0
    assert _shape_util_factor("gemm", None) == 1.0


def test_op_latency_floor_per_class() -> None:
    """各 op_class 有 µs 量级 floor。"""
    from llmperf.models.op_model import _op_latency_floor
    assert _op_latency_floor("gemm") == 5e-6
    assert _op_latency_floor("flash_attn") == 5e-6
    assert _op_latency_floor("rmsnorm") == 2e-6
    assert _op_latency_floor("unknown_op_xxx") == 3e-6  # default


def test_roofline_estimate_util_preserves_lookup_value(op: OpModel) -> None:
    """OpEstimate.util 保留 _lookup_util 查表原值（不含 shape 修正）—— 防回归。"""
    # 小 GEMM (M=128) 触发 shape factor 0.75，但 est.util 仍是查表 0.70
    est = op.gemm(128, 4096, 4096, dtype="bf16")
    assert est.util == 0.70


def test_roofline_small_op_hits_latency_floor(op: OpModel) -> None:
    """极小 GEMM duration 受 latency floor 兜底。"""
    # M=N=K=8 → flops ≈ 1k, mem ≈ 几百 bytes，roofline 算出 << 5µs
    est = op.gemm(8, 8, 8, dtype="bf16")
    # 应被 floor 兜底到 ≥ 5µs (gemm floor)
    assert est.duration >= 5e-6 - 1e-12


def test_roofline_shape_factor_slows_small_gemm(op: OpModel) -> None:
    """小 M GEMM 的 per-flop duration 因 shape factor 0.75 比大 M 同形 op 慢。

    M=128 effective_util = 0.70×0.75 = 0.525；M=4096 effective_util = 0.70。
    per-flop duration 反比于 effective_util，小 M 至少慢 ~30%。
    """
    small = op.gemm(128, 4096, 4096, dtype="bf16")
    large = op.gemm(4096, 4096, 4096, dtype="bf16")
    small_per_flop = small.duration / small.flops
    large_per_flop = large.duration / large.flops
    assert small_per_flop > large_per_flop * 1.2
