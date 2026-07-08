"""OOO 修 (2026-05-28) 已 revert + QQQ 加测试 (2026-05-28):

OOO 之前加 MFU/HFU `min(1.0, ...)` cap, 但用户批评是掩耳盗铃 (实际是 v2 simulator
缺 straggler tax 让 iter 偏短 → MFU 偏高, cap 在 100% 也仍偏)。 OOO revert 后真实
modeling 修待 PPP (v2 加 straggler tax)。

本测试仅保 sanity: cli/run.py 跑实际 strategy 不 raise (v1 path 有 straggler tax,
MFU 应在合理范围, 不严格 cap)。
"""

from __future__ import annotations


def test_compute_metrics_real_run_returns_mfu() -> None:
    """端到端: 跑 DSV3-Paper × H800 真实 strategy 不 raise, mfu/hfu 字段返回有效数字。"""
    from llmperf.cli.run import run_simulation

    cfg = {
        "model": "DeepSeekV3-Paper",
        "cluster": "NV_H800_IB_8192",
        "strategy": dict(
            attn_dp=2048, tp=1, pp=4, sp=1, ep=256, attn_tp=1,
            moe_tp=1, moe_ep=256, moe_shared_tp=1, dense_ffn_tp=1, moe_dp=8,
            pp_schedule="dualpipe", num_chunks=1,
            zero_stage=3, recompute="sublayer", amp_dtype="bf16",
            offload_activations=False,
            domino_ep=False, domino_chunks=1,
            micro_batch=1, num_microbatches=16, seq_len=4096,
        ),
    }
    val, result, metrics = run_simulation(cfg)
    # mfu/hfu 是 float 不 raise
    assert isinstance(metrics.mfu, float)
    assert isinstance(metrics.mfu_bf16, float)
    assert isinstance(metrics.hfu, float)
    # 物理 sanity: v1 (cli 默认) 有 straggler tax, MFU 应 ≤ 1.0 (实际 ~45-65%)
    assert metrics.mfu < 1.5, f"mfu={metrics.mfu} 偏离物理太远 (v1 path)"
    assert metrics.mfu_bf16 < 1.5
