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


def test_fp4_training_bf16_norm_is_four_times_native_on_970dt() -> None:
    """Ascend_970DT FP4 peak is 4x BF16 peak, so BF16-normalized MFU should
    be 4x native FP4 MFU.
    """
    from llmperf.configs.cluster_configs import CLUSTER_REGISTRY
    from llmperf.configs.model_configs import MODEL_REGISTRY
    from llmperf.core.strategy_search import auto_pick

    model = MODEL_REGISTRY["DeepSeekV4-Pro-20T-Paper"]
    cluster = CLUSTER_REGISTRY["Ascend_970DT_8192"]
    auto = auto_pick(model, cluster, seq_len=4096, token_budget=64 * 1024 * 1024)

    assert auto.strategy.amp_dtype == "fp4"
    cfg = {
        "model": "DeepSeekV4-Pro-20T-Paper",
        "cluster": "Ascend_970DT_8192",
        "strategy": auto.strategy.model_dump(),
    }
    _, _, metrics = run_simulation(cfg)

    ratio = metrics.mfu_bf16 / max(metrics.mfu, 1e-12)
    assert math.isclose(ratio, 4.0, rel_tol=2e-3), (
        f"BF16/native ratio expected 4.00 for Ascend_970DT FP4 training, "
        f"got {ratio:.4f}"
    )
