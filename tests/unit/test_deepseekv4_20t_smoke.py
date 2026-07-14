"""Smoke tests for DeepSeekV4-Pro-20T variants."""

from __future__ import annotations

from llmperf.cli.run import run_simulation
from llmperf.configs.cluster_configs import CLUSTER_REGISTRY
from llmperf.configs.model_configs import MODEL_REGISTRY
from llmperf.core.strategy_search import auto_pick


def test_deepseekv4_pro_20t_registered_and_fields() -> None:
    assert "DeepSeekV4-Pro-20T-BF16" in MODEL_REGISTRY
    m = MODEL_REGISTRY["DeepSeekV4-Pro-20T-BF16"]

    assert m.attn_type == "csa_hca"
    assert m.hidden_size == 10752
    assert m.num_layers == 120
    assert m.num_attention_heads == 192
    assert m.head_dim == 512
    assert m.q_lora_rank == 2304
    assert m.o_lora_rank == 1536
    assert m.num_routed_experts == 2048
    assert m.num_shared_experts == 1
    assert m.top_k == 45
    assert m.moe_intermediate_size == 2560
    assert m.ffn_hidden_size == 27648
    assert m.csa_hca is not None
    assert m.csa_hca.index_n_heads == 96
    assert len(m.compress_ratios or []) == m.num_layers + m.mtp_modules
    assert len(m.is_moe_per_layer or []) == m.num_layers


def test_deepseekv4_pro_20t_paper_precision_fields() -> None:
    assert "DeepSeekV4-Pro-20T-Paper" in MODEL_REGISTRY
    paper = MODEL_REGISTRY["DeepSeekV4-Pro-20T-Paper"]
    bf16 = MODEL_REGISTRY["DeepSeekV4-Pro-20T-BF16"]

    assert paper.attn_type == bf16.attn_type
    assert paper.hidden_size == bf16.hidden_size
    assert paper.num_layers == bf16.num_layers
    assert paper.num_attention_heads == bf16.num_attention_heads
    assert paper.num_routed_experts == bf16.num_routed_experts
    assert paper.top_k == bf16.top_k
    assert paper.moe_intermediate_size == bf16.moe_intermediate_size
    assert paper.ffn_hidden_size == bf16.ffn_hidden_size
    assert paper.q_lora_rank == bf16.q_lora_rank
    assert paper.o_lora_rank == bf16.o_lora_rank
    assert paper.csa_hca is not None
    assert paper.csa_hca.index_n_heads == 96
    assert paper.expert_qat_dtype == "fp4"
    assert paper.indexer_qat_dtype == "fp4"
    assert paper.paper_amp_dtype == "fp4"


def test_deepseekv4_pro_20t_auto_pick_and_simulation_smoke() -> None:
    m = MODEL_REGISTRY["DeepSeekV4-Pro-20T-BF16"]
    c = CLUSTER_REGISTRY["Ascend_950DT_8192"]
    auto = auto_pick(m, c, seq_len=4096, token_budget=64 * 1024 * 1024)

    assert auto.strategy.pp >= 1
    assert auto.strategy.moe_ep >= 1
    assert auto.strategy.num_microbatches >= 1

    cfg = {
        "model": "DeepSeekV4-Pro-20T-BF16",
        "cluster": "Ascend_950DT_8192",
        "strategy": auto.strategy.model_dump(),
    }
    val, result, metrics = run_simulation(cfg)

    assert val.legal, val.reasons
    assert val.memory_status in ("safe", "swap")
    assert result.iter_time_p50 > 0
    assert metrics.mfu_bf16 > 0


def test_deepseekv4_pro_20t_paper_auto_pick_and_simulation_smoke() -> None:
    m = MODEL_REGISTRY["DeepSeekV4-Pro-20T-Paper"]
    c = CLUSTER_REGISTRY["Ascend_970DT_8192"]
    auto = auto_pick(m, c, seq_len=4096, token_budget=64 * 1024 * 1024)

    assert auto.strategy.amp_dtype == "fp4"
    assert auto.strategy.pp >= 1
    assert auto.strategy.moe_ep >= 1
    assert auto.strategy.num_microbatches >= 1

    cfg = {
        "model": "DeepSeekV4-Pro-20T-Paper",
        "cluster": "Ascend_970DT_8192",
        "strategy": auto.strategy.model_dump(),
    }
    val, result, metrics = run_simulation(cfg)

    assert val.legal, val.reasons
    assert val.memory_status in ("safe", "swap")
    assert result.iter_time_p50 > 0
    assert metrics.mfu_bf16 > 0
    assert metrics.mfu < metrics.mfu_bf16
