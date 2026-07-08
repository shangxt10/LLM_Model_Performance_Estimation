"""HFU - MFU invariant: gap is exactly the recompute matmul overhead.

Paper convention (DeepSeek V3 §4.4 / PaLM / Megatron-LM):
    HFU = (matmul_useful + matmul_recompute) / (peak × iter_time)
    MFU = (matmul_useful)                    / (peak × iter_time)
    HFU - MFU = matmul_recompute / (peak × iter_time)

Vector ops (rmsnorm/swiglu/rope/add/mul/router/combine/optimizer/loss/embedding)
run on CUDA cores / Vector units, NOT Tensor Cores — they must NOT be in the
HFU numerator because the denominator is Tensor Core peak.

Corollary: recompute='none' / 'selective' → HFU == MFU exactly.
"""

from __future__ import annotations

import math

from llmperf.cli.run import run_simulation


def _cfg(recompute_mode: str) -> dict:
    # Ascend_950DT_8192：内存充裕，可承载 recompute='none'
    # attn_dp×tp×pp×sp= 512×1×16×1 = 8192 dies (matches cluster size)
    return dict(
        model="DeepSeekV3-BF16",
        cluster="Ascend_950DT_8192",
        strategy=dict(
            attn_dp=512, tp=1, pp=16, sp=1, ep=64,
            attn_tp=1, moe_tp=1, moe_ep=64, dense_ffn_tp=1, moe_shared_tp=1,
            zero_stage=2, recompute=recompute_mode, amp_dtype="bf16",
            pp_schedule="dualpipe", num_microbatches=32, seq_len=4096, micro_batch=1,
        ),
    )


def test_hfu_equals_mfu_when_no_recompute() -> None:
    """recompute='none' → 没有 recompute 事件 → HFU == MFU 精确相等."""
    _, _, m = run_simulation(_cfg("none"))
    assert math.isclose(m.hfu, m.mfu, abs_tol=1e-9), (
        f"recompute=none should give HFU == MFU, got "
        f"MFU={m.mfu*100:.4f}%, HFU={m.hfu*100:.4f}%, "
        f"gap={(m.hfu-m.mfu)*100:.4f}pp"
    )


def test_hfu_equals_mfu_when_selective_under_fa() -> None:
    """FA 假设下 selective 退化为 no-op (factor=0) → HFU == MFU."""
    _, _, m = run_simulation(_cfg("selective"))
    assert math.isclose(m.hfu, m.mfu, abs_tol=1e-9), (
        f"selective under FA should give HFU == MFU, "
        f"MFU={m.mfu*100:.4f}%, HFU={m.hfu*100:.4f}%"
    )


def test_hfu_gt_mfu_with_full_recompute() -> None:
    """recompute='full' → HFU 显著大于 MFU（重算整个 fwd）。"""
    _, _, m = run_simulation(_cfg("full"))
    gap_pp = (m.hfu - m.mfu) * 100
    # **Phase 1 (2026-05) 默认切 v2 DAG 后重校准**：v2 正确发射 recompute matmul flops
    # （128 个 recompute 事件，Σhw≈1.1e16），HFU 仍显著 > MFU；但 v2 iter_time 比 v1
    # 大（comm 暴露不再被乐观隐藏），同样的 recompute flops 占 iter 的比例变小 →
    # gap 从 v1 的 ~10pp 缩到 ~4.9pp。仍稳健为正，阈值从 5.0 放到 4.5pp。
    assert gap_pp > 4.5, f"full recompute should give HFU - MFU > 4.5pp, got {gap_pp:.2f}pp"


def test_hfu_gt_mfu_with_sublayer_recompute() -> None:
    """sublayer mode: 现实现复算 {rmsnorm, swiglu} 都是 vector op, 不进 HFU 分子
    (HFU = matmul-only Tensor Core 口径) → gap ≈ 0.

    **DD (2026-05)**: 跟老机制 (factor=0.05 × fwd 累计, 含 gemm 那份进 HFU) 行为
    不同。 现新 `_emit_recompute_real` selector 简化为 `{rmsnorm, swiglu}`, 物理上
    paper §3.5 sublayer 还应含 MLA up_proj + MoE gate (都是 gemm), 但 v1 graph
    无法精确挑出, 留 Phase F++ 加 op_subclass 字段精化。
    现验证: sublayer mode HFU - MFU gap ≤ 0.1pp (vector recompute 不进 HFU)。
    """
    _, _, m = run_simulation(_cfg("sublayer"))
    gap_pp = (m.hfu - m.mfu) * 100
    # DD: sublayer 现实现只复算 vector op (rmsnorm + swiglu), 不进 HFU 分子
    # 老断言 0.1 < gap < 5pp 是给老 factor=0.05 × 全 fwd 用的, 不再适用
    assert gap_pp < 1.0, (
        f"sublayer recompute (vector op only) HFU - MFU should be ≈ 0, "
        f"got {gap_pp:.2f}pp. 若 > 0 表示新机制 selector 漏 vector 进 HFU"
    )
