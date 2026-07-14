"""Smoke tests for Ascend_970DT specs and cluster simulation."""

from __future__ import annotations

from llmperf.cli.run import run_simulation
from llmperf.configs.cluster_configs import CLUSTER_REGISTRY
from llmperf.configs.model_configs import MODEL_REGISTRY
from llmperf.core.strategy_search import auto_pick


def test_ascend970dt_8192_auto_pick_and_simulation_smoke() -> None:
    model = MODEL_REGISTRY["DeepSeekV3-BF16"]
    cluster = CLUSTER_REGISTRY["Ascend_970DT_8192"]
    auto = auto_pick(model, cluster, seq_len=4096, token_budget=64 * 1024 * 1024)

    assert auto.strategy.pp >= 1
    assert auto.strategy.moe_ep >= 1
    assert auto.strategy.num_microbatches >= 1

    cfg = {
        "model": "DeepSeekV3-BF16",
        "cluster": "Ascend_970DT_8192",
        "strategy": auto.strategy.model_dump(),
    }
    val, result, metrics = run_simulation(cfg)

    assert val.legal, val.reasons
    assert val.memory_status in ("safe", "swap")
    assert result.iter_time_p50 > 0
    assert metrics.mfu_bf16 > 0
