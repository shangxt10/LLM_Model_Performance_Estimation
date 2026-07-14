"""Smoke tests for final DeepSeekV4 X-20T variants."""

from __future__ import annotations

import pytest

from llmperf.cli.run import run_simulation
from llmperf.configs.cluster_configs import CLUSTER_REGISTRY
from llmperf.configs.model_configs import MODEL_REGISTRY
from llmperf.core.compute_graph import build_graph
from llmperf.core.strategy_search import auto_pick
from llmperf.models.memory_model import _count_active_params, _count_dense_params
from llmperf.models.op_model import OpModel


VARIANTS = {
    "v1": {
        "layers": 96,
        "hidden": 12288,
        "experts": 2048,
        "top_k": 23,
        "moe_intermediate": 2752,
    },
    "v2": {
        "layers": 120,
        "hidden": 12288,
        "experts": 2048,
        "top_k": 16,
        "moe_intermediate": 2201,
    },
    "v3": {
        "layers": 120,
        "hidden": 12288,
        "experts": 2048,
        "top_k": 88,
        "moe_intermediate": 2202,
    },
}

EXTENDED_BF16_VARIANTS = {
    "v4": {
        "engram_params": 4_000_000_000_000.0,
        "kv_mirror_reuse_ratio": 0.0,
    },
    "v5": {
        "engram_params": 0.0,
        "kv_mirror_reuse_ratio": 0.15625,
    },
    "v6": {
        "engram_params": 0.0,
        "kv_mirror_reuse_ratio": 0.25,
    },
}


@pytest.mark.parametrize("variant,expected", VARIANTS.items())
def test_deepseekv4_x20t_bf16_registered_and_fields(
    variant: str, expected: dict[str, int]
) -> None:
    name = f"DeepSeekV4-X-20T-{variant}-BF16"
    assert name in MODEL_REGISTRY
    m = MODEL_REGISTRY[name]

    assert m.attn_type == "csa_hca"
    assert m.hidden_size == expected["hidden"]
    assert m.num_layers == expected["layers"]
    assert m.num_attention_heads == 192
    assert m.head_dim == 512
    assert m.q_lora_rank == 2304
    assert m.o_lora_rank == 1536
    assert m.num_routed_experts == expected["experts"]
    assert m.num_shared_experts == 1
    assert m.top_k == expected["top_k"]
    assert m.moe_intermediate_size == expected["moe_intermediate"]
    assert m.csa_hca is not None
    assert m.csa_hca.index_n_heads == 64
    assert len(m.compress_ratios or []) == m.num_layers + m.mtp_modules
    assert len(m.is_moe_per_layer or []) == m.num_layers
    assert m.expert_qat_dtype is None
    assert m.indexer_qat_dtype is None
    assert m.paper_amp_dtype == "bf16"


@pytest.mark.parametrize("variant", sorted(VARIANTS))
def test_deepseekv4_x20t_paper_matches_bf16_architecture(variant: str) -> None:
    paper = MODEL_REGISTRY[f"DeepSeekV4-X-20T-{variant}-Paper"]
    bf16 = MODEL_REGISTRY[f"DeepSeekV4-X-20T-{variant}-BF16"]

    assert paper.attn_type == bf16.attn_type
    assert paper.hidden_size == bf16.hidden_size
    assert paper.num_layers == bf16.num_layers
    assert paper.num_attention_heads == bf16.num_attention_heads
    assert paper.num_routed_experts == bf16.num_routed_experts
    assert paper.top_k == bf16.top_k
    assert paper.moe_intermediate_size == bf16.moe_intermediate_size
    assert paper.q_lora_rank == bf16.q_lora_rank
    assert paper.o_lora_rank == bf16.o_lora_rank
    assert paper.csa_hca == bf16.csa_hca
    assert paper.expert_qat_dtype == "fp4"
    assert paper.indexer_qat_dtype == "fp4"
    assert paper.paper_amp_dtype == "fp4"


@pytest.mark.parametrize("variant", sorted(VARIANTS))
def test_deepseekv4_x20t_bf16_simulation_smoke(variant: str) -> None:
    model_name = f"DeepSeekV4-X-20T-{variant}-BF16"
    model = MODEL_REGISTRY[model_name]
    cluster = CLUSTER_REGISTRY["Ascend_950DT_8192"]
    auto = auto_pick(model, cluster, seq_len=4096, token_budget=64 * 1024 * 1024)

    cfg = {
        "model": model_name,
        "cluster": "Ascend_950DT_8192",
        "strategy": auto.strategy.model_dump(),
    }
    val, result, metrics = run_simulation(cfg)

    assert val.legal, val.reasons
    assert val.memory_status in ("safe", "swap")
    assert result.iter_time_p50 > 0
    assert metrics.mfu_bf16 > 0


def test_deepseekv4_x20t_v3_paper_simulation_smoke() -> None:
    model_name = "DeepSeekV4-X-20T-v3-Paper"
    model = MODEL_REGISTRY[model_name]
    cluster = CLUSTER_REGISTRY["Ascend_970DT_8192"]
    auto = auto_pick(model, cluster, seq_len=4096, token_budget=64 * 1024 * 1024)

    assert auto.strategy.amp_dtype == "fp4"

    cfg = {
        "model": model_name,
        "cluster": "Ascend_970DT_8192",
        "strategy": auto.strategy.model_dump(),
    }
    val, result, metrics = run_simulation(cfg)

    assert val.legal, val.reasons
    assert val.memory_status in ("safe", "swap")
    assert result.iter_time_p50 > 0
    assert metrics.mfu_bf16 > 0
    assert metrics.mfu < metrics.mfu_bf16


@pytest.mark.parametrize("variant,expected", EXTENDED_BF16_VARIANTS.items())
def test_deepseekv4_x20t_extended_bf16_fields(
    variant: str, expected: dict[str, float]
) -> None:
    base = MODEL_REGISTRY["DeepSeekV4-X-20T-v1-BF16"]
    model = MODEL_REGISTRY[f"DeepSeekV4-X-20T-{variant}-BF16"]

    assert model.hidden_size == base.hidden_size
    assert model.num_layers == base.num_layers
    assert model.num_routed_experts == base.num_routed_experts
    assert model.top_k == base.top_k
    assert model.moe_intermediate_size == base.moe_intermediate_size
    assert model.engram_params == expected["engram_params"]
    assert model.kv_mirror_reuse_ratio == expected["kv_mirror_reuse_ratio"]

    if variant == "v4":
        assert _count_dense_params(model) == _count_dense_params(base) + int(
            expected["engram_params"]
        )
        assert _count_active_params(model) == _count_active_params(base)


@pytest.mark.parametrize("variant,expected", EXTENDED_BF16_VARIANTS.items())
def test_deepseekv4_x20t_extended_paper_registered_without_simulation(
    variant: str, expected: dict[str, float]
) -> None:
    paper = MODEL_REGISTRY[f"DeepSeekV4-X-20T-{variant}-Paper"]
    bf16 = MODEL_REGISTRY[f"DeepSeekV4-X-20T-{variant}-BF16"]

    assert paper.hidden_size == bf16.hidden_size
    assert paper.num_layers == bf16.num_layers
    assert paper.num_routed_experts == bf16.num_routed_experts
    assert paper.top_k == bf16.top_k
    assert paper.moe_intermediate_size == bf16.moe_intermediate_size
    assert paper.engram_params == expected["engram_params"]
    assert paper.kv_mirror_reuse_ratio == expected["kv_mirror_reuse_ratio"]
    assert paper.expert_qat_dtype == "fp4"
    assert paper.indexer_qat_dtype == "fp4"
    assert paper.paper_amp_dtype == "fp4"


@pytest.mark.parametrize("variant", sorted(EXTENDED_BF16_VARIANTS))
def test_deepseekv4_x20t_extended_bf16_simulation_smoke(variant: str) -> None:
    model_name = f"DeepSeekV4-X-20T-{variant}-BF16"
    model = MODEL_REGISTRY[model_name]
    cluster = CLUSTER_REGISTRY["Ascend_970DT_8192"]
    auto = auto_pick(model, cluster, seq_len=4096, token_budget=64 * 1024 * 1024)

    cfg = {
        "model": model_name,
        "cluster": "Ascend_970DT_8192",
        "strategy": auto.strategy.model_dump(),
    }
    val, result, metrics = run_simulation(cfg)

    assert val.legal, val.reasons
    assert val.memory_status in ("safe", "swap")
    assert result.iter_time_p50 > 0
    assert metrics.mfu_bf16 > 0


def test_kv_mirror_does_not_scale_main_attention_core() -> None:
    cluster = CLUSTER_REGISTRY["Ascend_970DT_8192"]
    op = OpModel(cluster.nodes[0].gpu_specs, cluster.nodes[0].gpu_type)

    base = MODEL_REGISTRY["DeepSeekV4-X-20T-v1-BF16"]
    mirror = MODEL_REGISTRY["DeepSeekV4-X-20T-v6-BF16"]
    strategy = auto_pick(
        base, cluster, seq_len=4096, token_budget=64 * 1024 * 1024
    ).strategy

    base_graph = build_graph(base, strategy, op, stage_idx=0)
    mirror_graph = build_graph(mirror, strategy, op, stage_idx=0)

    def fwd_sum(graph, needles: tuple[str, ...], attr: str) -> float:
        return sum(
            float(getattr(node, attr))
            for node in graph.nodes
            if node.phase == "fwd" and any(needle in node.name for needle in needles)
        )

    main_attention = ("csa_sparse_fa_fwd", "hca_dense_mqa_fwd")
    kv_side = (
        "csa_hca_kv_",
        "csa_hca_kv_compress_combine_fwd",
        "csa_indexer_kv_",
        "csa_indexer_kv_combine_fwd",
        "sliding_window_kv_proj_fwd",
    )

    assert fwd_sum(mirror_graph, main_attention, "duration") == pytest.approx(
        fwd_sum(base_graph, main_attention, "duration")
    )
    assert fwd_sum(mirror_graph, main_attention, "flops_useful") == pytest.approx(
        fwd_sum(base_graph, main_attention, "flops_useful")
    )
    assert fwd_sum(mirror_graph, kv_side, "duration") < fwd_sum(
        base_graph, kv_side, "duration"
    )
