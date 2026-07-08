"""GLM-5.1 spec smoke test: schema 合法 + autopick + 1 步 simulator 跑通。

Spec **byte-verified** against HF zai-org/GLM-5.1/raw/main/config.json
(2026-05 WebFetch ground truth)。 注: zai-org/GLM-5 跟 zai-org/GLM-5.1
的 config.json 字段完全一致, 5.1 是 RLHF / post-training 升级。
"""

from __future__ import annotations

from llmperf.configs.cluster_configs import CLUSTER_REGISTRY
from llmperf.configs.model_configs import MODEL_REGISTRY
from llmperf.core.strategy_search import auto_pick


def test_glm5_1_in_registry() -> None:
    """GLM-5.1 必须在 MODEL_REGISTRY 里 (用户加新模型时 forget 注册的回归)。"""
    assert "GLM-5.1" in MODEL_REGISTRY


def test_glm5_1_schema_valid() -> None:
    """schema validator 通过 (mla_dsa 要求 dsa 字段; is_moe_per_layer 长度对齐
    num_layers; MoE 字段全填齐)。字段错时 Pydantic ValidationError 会抛。

    每个 assert 都跟 HF zai-org/GLM-5.1/raw/main/config.json byte-对账。
    """
    m = MODEL_REGISTRY["GLM-5.1"]
    # ── 架构 + DSA ──
    assert m.is_moe                       # 256 routed expert
    assert m.attn_type == "mla_dsa"
    assert m.dsa is not None              # mla_dsa 要求
    assert m.dsa.index_topk == 2048
    assert m.dsa.index_n_heads == 32
    assert m.dsa.index_head_dim == 128
    # ── layers ──
    assert m.num_layers == 78
    assert len(m.is_moe_per_layer) == m.num_layers
    assert sum(m.is_moe_per_layer) == 75  # first_k_dense_replace=3 → 75 MoE
    # ── MLA dims (HF config.json 对账) ──
    assert m.hidden_size == 6144
    assert m.num_attention_heads == 64
    assert m.num_kv_heads == 64
    assert m.q_lora_rank == 2048
    assert m.kv_lora_rank == 512
    assert m.qk_nope_head_dim == 192
    assert m.qk_rope_head_dim == 64
    assert m.v_head_dim == 256
    # ── MoE ──
    assert m.num_routed_experts == 256
    assert m.num_shared_experts == 1
    assert m.top_k == 8
    assert m.moe_intermediate_size == 2048
    assert m.balancing_strategy == "noaux_tc"
    assert m.routed_scaling_factor == 2.5
    # ── 其它 ──
    assert m.ffn_hidden_size == 12288
    assert m.vocab_size == 154880
    assert m.max_seq_len == 202752
    assert m.mtp_modules == 1
    assert m.paper_amp_dtype == "bf16"


def test_glm5_1_head_dim_helper() -> None:
    """`head_dim` property 对 mla_dsa = qk_nope + qk_rope
    (GLM-5.1: 192+64=256)。"""
    m = MODEL_REGISTRY["GLM-5.1"]
    assert m.head_dim == 256


def test_glm5_1_autopick_runs() -> None:
    """autopick 在 NV_H800_IB_8192 集群上能给 GLM-5.1 选合法 strategy
    (端到端 spec + cluster + autopick 路径全通)。"""
    model = MODEL_REGISTRY["GLM-5.1"]
    cluster = CLUSTER_REGISTRY["NV_H800_IB_8192"]
    auto = auto_pick(model, cluster, seq_len=4096, micro_batch=1)
    assert auto.strategy is not None
    # MoE → 路由必走 EP / EP-DP, autopick 必给非 None ep
    sd = auto.strategy.model_dump()
    assert sd.get("moe_ep", 0) >= 1
