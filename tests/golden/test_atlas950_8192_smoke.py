"""昇腾 Atlas 950 8192 die 集群 smoke 验证 (DeepSeek V3 FP8)."""

from __future__ import annotations

from pathlib import Path

import yaml

from llmperf.cli.run import run_simulation

CONFIG = Path(__file__).resolve().parents[2] / "examples" / "deepseekv3_atlas950_8192.yaml"


def test_atlas950_8192_smoke() -> None:
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    val, result, metrics = run_simulation(cfg)
    print(
        f"\nDeepSeek V3 / Atlas 950 8192:"
        f"\n  iter_time   P50={metrics.iter_time*1000:.1f} ms"
        f"\n  MFU FP8     explicit={metrics.mfu*100:.1f}%   6N={metrics.mfu_6N*100:.1f}%"
        f"\n  MFU BF16    explicit={metrics.mfu_bf16*100:.1f}%   6N={metrics.mfu_6N_bf16*100:.1f}%"
        f"\n  tokens/gpu/s {metrics.tokens_per_sec_per_gpu:,.0f}"
        f"\n  memory      {val.memory.total/1e9:.1f} GB ({val.memory_status})"
    )
    assert val.legal, val.reasons
    assert metrics.iter_time > 0
    # YAML strategy 是 **auto_pick_best 选出来的**：tp=1 pp=1 ep=256 attn_dp=8192
    # z=3 HSDP(g=64) recompute=none bf16 (1F1B + nmb=1)。
    # 关键校准：**ep_a2a overlap 是 physics-derived**（不再 hardcode 0.80）：
    #   - pp=1 + nmb=1 → 没有 cross-mb hide budget
    #   - 仅 shared_expert 藏 dispatch a2a，combine_hide = 0
    #   - shared/dispatch ≈ 0.89/3.08 = 28.9% → 整体 ep_a2a hide ~14-20%
    # A5 cube 0.95 / FA 0.85 / FAG 0.6 → MFU 落在 ~57-63% 区间（比 hardcoded 0.80
    # 的旧 67-68% 低 ~8pp，反映真实 1F1B + pp=1 的 a2a 暴露物理）。
    assert 0.55 <= metrics.mfu_bf16 <= 0.66, (
        f"mfu_bf16={metrics.mfu_bf16:.3f} 漂出 [0.55, 0.66]——检查 ep_a2a physics "
        f"overlap / FAG util / ZeRO-3 通信 等改动"
    )
    # iter_time：~4.2s (gbs=8192 seq × 4096 tok = 33.6M tok/iter, ~7.9M tok/s)
    assert metrics.iter_time < 6.0, f"iter_time={metrics.iter_time:.1f}s 异常偏高"
    # tokens/gpu/s 下限：A5 BF16 peak 432 TFLOPS × ~0.59 / 222 GFLOP/tok ≈ 1150，
    # 但 metric 是 per-package（=per-die for 950DT）—— 经验值 ~950-1050
    assert metrics.tokens_per_sec_per_gpu > 800, (
        f"tokens/gpu/s={metrics.tokens_per_sec_per_gpu:.0f} 偏低"
    )
    assert val.memory_status in ("safe", "swap")
