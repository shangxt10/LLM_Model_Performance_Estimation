"""M1 smoke golden: DeepSeek V3 on H800×2048 with paper-style strategy.

This is a *smoke* test — we don't assert MFU lands at the paper's 33%
number yet (M2 will tighten with calibration + DualPipe). For M1 we
verify:
  1. The strategy is legal (memory fits, validators pass)
  2. The simulator runs to completion
  3. The output numbers are plausible (positive iter time, MFU ∈ [10%, 50%])
"""

from __future__ import annotations

from pathlib import Path

import yaml

from llmperf.cli.run import run_simulation

CONFIG = Path(__file__).resolve().parents[2] / "examples" / "deepseekv3_h800x2048.yaml"


def test_deepseekv3_h800x2048_smoke() -> None:
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    val, result, metrics = run_simulation(cfg)

    print(
        f"\nDeepSeekV3 / H800×2048:"
        f"\n  iter_time   P50={metrics.iter_time*1000:.1f} ms  P95={result.iter_time_p95*1000:.1f} ms"
        f"\n  MFU (FP8)   explicit={metrics.mfu*100:.1f}%   6N={metrics.mfu_6N*100:.1f}%"
        f"\n  MFU (BF16)  explicit={metrics.mfu_bf16*100:.1f}%   6N={metrics.mfu_6N_bf16*100:.1f}%"
        f"\n  bubble      {result.bubble_time*1000:.1f} ms"
        f"\n  memory      {val.memory.total/1e9:.1f} GB ({val.memory_status})"
        f"\n  active      {metrics.active_params/1e9:.1f}B / total {metrics.total_params/1e9:.1f}B"
        f"\n  paper       33.0% (BF16-normalized convention)"
    )

    assert val.legal, f"strategy invalid: {val.reasons}"
    assert val.memory_status in ("safe", "swap")
    assert metrics.iter_time > 0

    # The DeepSeek V3 paper reports 33.04% MFU on H800×2048 BF16-norm.
    # 保守 DualPipe 公式 (m × (t_fwd+t_bwd) + bubble) 之后，我们的模型
    # 不再过度乐观；在 cube util 0.70 / FA util 0.70 + ZeRO-2 + bf16
    # 配置下，DSV3 H800 落在 25-35%，恰好覆盖 paper anchor。
    assert 0.20 <= metrics.mfu_bf16 <= 0.45, (
        f"BF16-normalized MFU {metrics.mfu_bf16*100:.1f}% out of [20%, 45%] "
        f"vs paper's 33.0%"
    )
    # With BF16 lock, native == bf16-norm.
    assert 0.20 <= metrics.mfu <= 0.45


def test_deepseekv3_active_vs_total_params() -> None:
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    _, _, metrics = run_simulation(cfg)
    # Paper: 671B total, 37B active per token
    assert 600e9 < metrics.total_params < 750e9
    assert 30e9 < metrics.active_params < 50e9
    # Active-fraction is ~5%
    assert metrics.active_params / metrics.total_params < 0.10
