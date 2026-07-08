"""Verify MFU dual-convention: native (active dtype) vs BF16-normalized.

Design ref: metrics.md §3.2 — "应同时给出 MFU_native 和 MFU_bf16 归一化值".
Papers like DeepSeek V3 report MFU vs BF16 peak even when training in FP8.
"""

from __future__ import annotations

import math
from pathlib import Path

import yaml

from llmperf.cli.run import run_simulation


def test_fp8_training_bf16_norm_is_double_native() -> None:
    """When training in FP8 on a chip whose FP8 peak = 2× BF16 peak (H800,
    H100, H200, B200), MFU_bf16 should be ≈ 2× MFU_native exactly.

    Tested via direct strategy override (the example YAML is locked to
    BF16 — see strategy_search BF16 lock).
    """
    cfg = yaml.safe_load(
        Path("examples/deepseekv3_h800x2048.yaml").read_text(encoding="utf-8")
    )
    cfg["strategy"]["amp_dtype"] = "fp8"
    _, _, m = run_simulation(cfg)
    # H800 FP8/BF16 peak ratio = 1979/989 ≈ 2.00
    ratio = m.mfu_bf16 / max(m.mfu, 1e-12)
    assert math.isclose(ratio, 2.00, rel_tol=2e-3), (
        f"BF16/native ratio expected ≈ 2.00 for H800 FP8 training, got {ratio:.4f}"
    )


def test_bf16_training_bf16_norm_equals_native() -> None:
    """When training in BF16, the two MFUs should be equal."""
    cfg = yaml.safe_load(
        Path("examples/deepseekv3_h800x2048.yaml").read_text(encoding="utf-8")
    )
    cfg["strategy"]["amp_dtype"] = "bf16"
    _, _, m = run_simulation(cfg)
    assert math.isclose(m.mfu, m.mfu_bf16, rel_tol=1e-9)
