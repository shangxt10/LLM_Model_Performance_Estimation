"""fake-kimi-10T spec smoke test: schema 合法 + autopick + 参数 sanity。

**注: 这是 hypothetical 模型** (用户要求设计 Kimi-K2.6 演进, ~10T 总参数,
用来探索 simulator 在 next-gen 大模型 scaling 上的 perf 行为)。 无真实
release source, 设计 documented in yaml 顶部 + plan v2-bug-plan §R。

Architecture 跟 Kimi-K2.6 同源 (MLA + MoE noaux_tc), scaling 主要靠 1024
routed expert (vs K2.6 384) + 88 layers (vs 61) + hidden 12288 (vs 7168)。
"""

from __future__ import annotations

import pytest

from llmperf.configs.cluster_configs import CLUSTER_REGISTRY
from llmperf.configs.model_configs import MODEL_REGISTRY
from llmperf.core.strategy_search import auto_pick
from llmperf.models.memory_model import _count_active_params, _count_dense_params

# **III 修 (2026-05-28)**: fake-kimi-10T yaml 移到 secret/ 后, 没 yaml 的 clone 跳过
# 整个 module (跟 tests/unit/secret/ 同 guard 模式, 仅放 tests/unit 顶层方便 dev 跑)。
pytestmark = pytest.mark.skipif(
    "fake-kimi-10T" not in MODEL_REGISTRY,
    reason="fake-kimi-10T 在 secret/ 目录, 公开 clone 跳过",
)


def test_fake_kimi_10t_in_registry() -> None:
    """fake-kimi-10T 必须在 MODEL_REGISTRY 里。"""
    assert "fake-kimi-10T" in MODEL_REGISTRY


def test_fake_kimi_10t_schema_valid() -> None:
    """schema validator 通过 + 关键字段对账设计 (跟 yaml 顶部 design table 一致)。"""
    m = MODEL_REGISTRY["fake-kimi-10T"]
    # ── 架构 (MLA, 无 DSA, K2.6 同源) ──
    assert m.is_moe
    assert m.attn_type == "mla"
    assert m.dsa is None
    # ── layers (1 dense + 87 MoE) ──
    assert m.num_layers == 88
    assert len(m.is_moe_per_layer) == m.num_layers
    assert sum(m.is_moe_per_layer) == 87
    # ── MLA dims (按 K2.6 scale up) ──
    assert m.hidden_size == 12288
    assert m.num_attention_heads == 96
    assert m.num_kv_heads == 96
    assert m.q_lora_rank == 2048
    assert m.kv_lora_rank == 768
    assert m.qk_nope_head_dim == 128
    assert m.qk_rope_head_dim == 64
    assert m.v_head_dim == 128
    # ── MoE (主 scaling 维度: 1024 expert, top_k 10) ──
    assert m.num_routed_experts == 1024
    assert m.num_shared_experts == 2
    assert m.top_k == 10
    assert m.moe_intermediate_size == 3072
    assert m.balancing_strategy == "noaux_tc"
    assert m.routed_scaling_factor == 2.827
    # ── 其它 (1M context, MTP=1) ──
    assert m.ffn_hidden_size == 24576
    assert m.vocab_size == 200000
    assert m.max_seq_len == 1048576       # 1M context
    assert m.mtp_modules == 1
    assert m.paper_amp_dtype == "bf16"


def test_fake_kimi_10t_head_dim_helper() -> None:
    """`head_dim` property = qk_nope + qk_rope = 128 + 64 = 192."""
    m = MODEL_REGISTRY["fake-kimi-10T"]
    assert m.head_dim == 192


def test_fake_kimi_10t_param_count_near_10t() -> None:
    """总参数 ~10T (设计 target ±5%); activated ~140-150B (sparser than K2.6)."""
    m = MODEL_REGISTRY["fake-kimi-10T"]
    total = _count_dense_params(m)
    active = _count_active_params(m)
    # Total: 10T ±5%
    assert 9.5e12 < total < 10.5e12, (
        f"total params {total/1e12:.3f}T 偏离 10T target (>5%)"
    )
    # Activated: 130-160B (top_k=10 × 1024 expert ≈ 1% selection)
    assert 130e9 < active < 160e9, (
        f"activated {active/1e9:.1f}B 偏离 design 140-150B 范围"
    )
    # Sparsity ratio: 60-80× (设计 72×, K2.6 31×)
    ratio = total / active
    assert 60.0 < ratio < 80.0, (
        f"sparsity {ratio:.1f}x 偏离 design 72× (60-80 接受)"
    )


def test_fake_kimi_10t_autopick_runs() -> None:
    """autopick 在 NV_H800_IB_8192 集群上能给 fake-kimi-10T 选合法 strategy。"""
    model = MODEL_REGISTRY["fake-kimi-10T"]
    cluster = CLUSTER_REGISTRY["NV_H800_IB_8192"]
    # micro_batch=1 + seq_len=4096 (短 seq 防 OOM/超慢)
    auto = auto_pick(model, cluster, seq_len=4096, micro_batch=1)
    assert auto.strategy is not None
    sd = auto.strategy.model_dump()
    # MoE → 路由必走 EP
    assert sd.get("moe_ep", 0) >= 1
    # 10T 模型大概率需要 pp + 高 ep (memory pressure 大)
    assert sd.get("pp", 1) >= 1
