"""Kimi-K2.6 spec smoke test: schema 合法 + autopick + 1 步 simulator 跑通。

Spec **byte-verified** against HF moonshotai/Kimi-K2.6/raw/main/config.json
(text_config 部分, 2026-05 WebFetch ground truth)。

Kimi-K2.6 (Moonshot AI, 2026-04-20): 1T 总参数 / 32B 激活 MoE + MLA, 256K context,
native INT4 quantization。 Architecture 跟 DeepSeek V3 同源
(`KimiK25ForConditionalGeneration` 底层 = `DeepseekV3ForCausalLM`)。

K2.6 vs K2 (v2.0) 差异: context 256K vs 128K, 加 vision encoder (MoonViT 400M,
simulator 不建模), INT4 native quantization (simulator 跑 bf16 训练精度)。
"""

from __future__ import annotations

from llmperf.configs.cluster_configs import CLUSTER_REGISTRY
from llmperf.configs.model_configs import MODEL_REGISTRY
from llmperf.core.strategy_search import auto_pick


def test_kimi_k2_6_in_registry() -> None:
    """Kimi-K2.6 必须在 MODEL_REGISTRY 里 (用户加新模型时 forget 注册的回归)。"""
    assert "Kimi-K2.6" in MODEL_REGISTRY


def test_kimi_k2_6_schema_valid() -> None:
    """schema validator 通过 (mla 不要求 dsa; is_moe_per_layer 长度对齐 num_layers;
    MoE 字段全填齐)。 每个 assert 都跟 HF Kimi-K2.6 config.json text_config 对账。
    """
    m = MODEL_REGISTRY["Kimi-K2.6"]
    # ── 架构 (MLA, 无 DSA) ──
    assert m.is_moe                       # 384 routed expert
    assert m.attn_type == "mla"
    assert m.dsa is None                  # K2/K2.6 没用 DSA
    # ── layers (first_k_dense_replace=1) ──
    assert m.num_layers == 61
    assert len(m.is_moe_per_layer) == m.num_layers
    assert sum(m.is_moe_per_layer) == 60  # 1 dense + 60 MoE
    # ── MLA dims (HF config.json 对账) ──
    assert m.hidden_size == 7168
    assert m.num_attention_heads == 64
    assert m.num_kv_heads == 64
    assert m.q_lora_rank == 1536
    assert m.kv_lora_rank == 512
    assert m.qk_nope_head_dim == 128
    assert m.qk_rope_head_dim == 64
    assert m.v_head_dim == 128
    # ── MoE ──
    assert m.num_routed_experts == 384
    assert m.num_shared_experts == 1
    assert m.top_k == 8
    assert m.moe_intermediate_size == 2048
    assert m.balancing_strategy == "noaux_tc"
    # K2.6 routed_scaling_factor 2.827 (vs DSV3 2.5, GLM-5.1 2.5)
    assert m.routed_scaling_factor == 2.827
    # ── 其它 ──
    assert m.ffn_hidden_size == 18432     # dense FFN intermediate_size
    assert m.vocab_size == 163840
    assert m.max_seq_len == 262144        # 256K context (K2.6 specific)
    assert m.mtp_modules == 0             # K2/K2.6 无 MTP (vs DSV3=1)
    assert m.paper_amp_dtype == "bf16"


def test_kimi_k2_6_head_dim_helper() -> None:
    """`head_dim` property 对 mla = qk_nope + qk_rope (K2.6: 128+64=192)。"""
    m = MODEL_REGISTRY["Kimi-K2.6"]
    assert m.head_dim == 192


def test_kimi_k2_6_autopick_runs() -> None:
    """autopick 在 NV_H800_IB_8192 集群上能给 Kimi-K2.6 选合法 strategy
    (端到端 spec + cluster + autopick 路径全通)。"""
    model = MODEL_REGISTRY["Kimi-K2.6"]
    cluster = CLUSTER_REGISTRY["NV_H800_IB_8192"]
    auto = auto_pick(model, cluster, seq_len=4096, micro_batch=1)
    assert auto.strategy is not None
    # MoE → 路由必走 EP / EP-DP, autopick 必给非 None ep
    sd = auto.strategy.model_dump()
    assert sd.get("moe_ep", 0) >= 1
