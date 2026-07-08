"""Unit tests for memory_model breakdown (doc/modeling/parallel_strategy.md §3)."""

from __future__ import annotations

from llmperf.configs.cluster_configs import H100_8GPU
from llmperf.configs.model_configs import LLAMA3_70B
from llmperf.configs.parallel_configs import ParallelStrategy
from llmperf.models.memory_model import (
    MemoryModel,
    _count_dense_params,
    _inflight_for_stage,
)


def test_llama3_70b_total_params_in_range() -> None:
    """Param count for Llama-3-70B should be ~70B."""
    p = _count_dense_params(LLAMA3_70B)
    assert 60e9 < p < 80e9, f"got {p/1e9:.1f}B"


def test_zero_3_shrinks_param_shard() -> None:
    mm = MemoryModel(H100_8GPU)
    s0 = ParallelStrategy(attn_dp=8, tp=1, zero_stage=0, amp_dtype="bf16")
    s3 = ParallelStrategy(attn_dp=8, tp=1, zero_stage=3, amp_dtype="bf16")
    m0 = mm.estimate(LLAMA3_70B, s0)
    m3 = mm.estimate(LLAMA3_70B, s3)
    # Zero-3 should reduce param shard by ~8×
    assert m3.param_bytes < m0.param_bytes / 4


def test_master_weights_listed_separately() -> None:
    mm = MemoryModel(H100_8GPU)
    s = ParallelStrategy(attn_dp=1, tp=8, zero_stage=1, amp_dtype="bf16")
    m = mm.estimate(LLAMA3_70B, s)
    assert m.master_bytes > 0


def test_fragmentation_adds_extra() -> None:
    mm = MemoryModel(H100_8GPU)
    s = ParallelStrategy(attn_dp=1, tp=8, zero_stage=1, amp_dtype="bf16")
    m = mm.estimate(LLAMA3_70B, s, fragmentation_factor=1.10)
    assert m.fragmentation_extra > 0


def test_recompute_full_reduces_activation_dramatically() -> None:
    mm = MemoryModel(H100_8GPU)
    none_s = ParallelStrategy(attn_dp=1, tp=8, zero_stage=1, recompute="none", amp_dtype="bf16")
    full_s = ParallelStrategy(attn_dp=1, tp=8, zero_stage=1, recompute="full", amp_dtype="bf16")
    none_m = mm.estimate(LLAMA3_70B, none_s)
    full_m = mm.estimate(LLAMA3_70B, full_s)
    # Full recompute keeps only ~15% of activations (FA assumed; 5/34 ratio)
    # 之前测试值 1/10 假设 full=0.05；现在 full=0.15 (Megatron-FA-realistic)
    assert full_m.activation_bytes < none_m.activation_bytes / 5


# ─── Per-stage inflight + schedule-aware activation ─────────────────────────


def test_per_stage_inflight_1f1b_staircase() -> None:
    """1F1B: stage_i 在 warmup 末持有 min(pp-i, m) 份激活（经典 Megatron 阶梯）。"""
    pp, m = 4, 8
    got = [_inflight_for_stage(i, pp, m, "1f1b") for i in range(pp)]
    assert got == [4, 3, 2, 1]


def test_dualpipe_matches_1f1b_per_paper() -> None:
    """DSV3 paper §3.4: DualPipe activation memory "comparable to ZB1P"，
    即 ≈ 1F1B（双向流水 chunks 切半，per stage 总量没有翻倍）。"""
    pp, m = 4, 8
    got_dp = [_inflight_for_stage(i, pp, m, "dualpipe") for i in range(pp)]
    got_1f = [_inflight_for_stage(i, pp, m, "1f1b") for i in range(pp)]
    assert got_dp == got_1f
    assert got_dp == [4, 3, 2, 1]


def test_interleaved_scales_with_chunks() -> None:
    """Interleaved 1F1B v chunks: warmup 期 inflight ≈ base × (1+(v-1)/v)，cap m。"""
    pp, m, v = 4, 8, 2
    base = [min(pp - i, m) for i in range(pp)]   # [4, 3, 2, 1]
    got = [_inflight_for_stage(i, pp, m, "interleaved_1f1b", v) for i in range(pp)]
    # base × 1.5 = [6, 4.5, 3, 1.5] → round → [6, 4 or 5, 3, 2]
    assert got[0] == 6                            # 4 × 1.5
    assert got[1] in (4, 5)                       # 3 × 1.5 round
    assert got[2] == 3                            # 2 × 1.5
    assert got[3] == 2                            # 1 × 1.5 round to 2
    # cap to m: tiny m
    capped = [_inflight_for_stage(i, 4, 2, "interleaved_1f1b", 4) for i in range(4)]
    assert all(x <= 2 for x in capped)


def test_bottleneck_is_stage0_for_1f1b() -> None:
    """1F1B 下 bottleneck = stage 0（最重 inflight），activation_bytes
    应等于 per_stage_activation_bytes 的最大值。"""
    mm = MemoryModel(H100_8GPU)
    s = ParallelStrategy(
        attn_dp=1, tp=4, pp=4, zero_stage=1, amp_dtype="bf16",
        num_microbatches=8, pp_schedule="1f1b",
    )
    bd = mm.estimate(LLAMA3_70B, s)
    assert len(bd.per_stage_activation_bytes) == 4
    assert bd.activation_bytes == max(bd.per_stage_activation_bytes)
    # Stage 0 应是 bottleneck（持最多 inflight）
    argmax = max(
        range(len(bd.per_stage_activation_bytes)),
        key=lambda i: bd.per_stage_activation_bytes[i],
    )
    assert argmax == 0
    # per_stage_inflight 应是阶梯
    assert bd.per_stage_inflight == [4, 3, 2, 1]


def test_back_compat_scalar_inflight() -> None:
    """1F1B + num_chunks=1：标量 inflight_microbatches == max(per_stage_inflight)
    == min(pp, m)，且新代码不破坏现有 scalar 接口。"""
    mm = MemoryModel(H100_8GPU)
    s = ParallelStrategy(
        attn_dp=1, tp=4, pp=4, zero_stage=1, amp_dtype="bf16",
        num_microbatches=8, pp_schedule="1f1b", num_chunks=1,
    )
    bd = mm.estimate(LLAMA3_70B, s)
    assert bd.inflight_microbatches == max(bd.per_stage_inflight)
    assert bd.inflight_microbatches == min(s.pp, s.num_microbatches)


def test_pp1_path_single_element_lists() -> None:
    """PP=1：per_stage_* lists 长度 1，不抛；inflight=1。"""
    mm = MemoryModel(H100_8GPU)
    s = ParallelStrategy(attn_dp=1, tp=8, pp=1, zero_stage=1, amp_dtype="bf16")
    bd = mm.estimate(LLAMA3_70B, s)
    assert len(bd.per_stage_activation_bytes) == 1
    assert len(bd.per_stage_inflight) == 1
    assert bd.per_stage_inflight[0] == 1
    assert bd.per_stage_activation_bytes[0] == bd.activation_bytes


def test_gpipe_inflates_activation_vs_1f1b() -> None:
    """GPipe 全 warmup 期持 m 份激活，每 stage 都是 m（不阶梯）。
    pp=4, m=8 时 GPipe 每 stage inflight=8，1F1B 是 [4,3,2,1]，所以 GPipe
    总 activation 应明显高于 1F1B。验证 dashboard 切 schedule 真的有效。"""
    mm = MemoryModel(H100_8GPU)
    s_1f1b = ParallelStrategy(
        attn_dp=1, tp=4, pp=4, zero_stage=1, amp_dtype="bf16",
        num_microbatches=8, pp_schedule="1f1b",
    )
    s_gp = ParallelStrategy(
        attn_dp=1, tp=4, pp=4, zero_stage=1, amp_dtype="bf16",
        num_microbatches=8, pp_schedule="gpipe",
    )
    bd_1 = mm.estimate(LLAMA3_70B, s_1f1b)
    bd_g = mm.estimate(LLAMA3_70B, s_gp)
    # Stage 0 在 GPipe 下 inflight 8（1F1B 是 4），激活翻倍
    assert bd_g.per_stage_inflight == [8, 8, 8, 8]
    assert bd_g.per_stage_activation_bytes[0] > 1.8 * bd_1.per_stage_activation_bytes[0]
    assert bd_g.activation_bytes > bd_1.activation_bytes
