"""Model configuration registry.

Field names and default values mirror doc/configs/model_configs.md §2 (v0.3 schema).
M0 ships only the configs needed for the Llama-3-70B golden case plus
DeepSeek V3 / V3.2-Exp / Kimi K2 placeholders for downstream milestones.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator

AttnType = Literal["mha", "gqa", "mla", "mla_dsa", "irope", "csa_hca"]
Confidence = Literal["high", "medium", "low"]


class DSAConfig(BaseModel):
    """DeepSeek Sparse Attention parameters (V3.2-Exp)."""

    index_n_heads: int
    index_head_dim: int
    index_topk: int


class CSAHCAConfig(BaseModel):
    """V4 hybrid attention 配置（DSV4 paper §3.2-3.3）。

    每 layer 按 `ModelConfig.compress_ratios[i]` 决定走 CSA 还是 HCA：
    - **CSA (Compressed Sparse Attention)**：中等压缩 (m=csa_compress_m, 默认 4)
      + DSA-like indexer 选 top-k token + sparse FA。适合"局部 + 关键 token"。
    - **HCA (Heavily Compressed Attention)**：重压缩 (m'=hca_compress_m, 默认 128)
      KV → 1/128，然后跑 dense MQA。适合"全局粗糙信息"。
    交替堆叠让 1M context 既快又准。
    """

    csa_compress_m: int = 4
    hca_compress_m: int = 128
    # Lightning indexer (用于 CSA 选 top-k)
    index_n_heads: int
    index_head_dim: int
    index_topk: int
    sliding_window: int = 128


class ModelConfig(BaseModel):
    name: str
    attn_type: AttnType

    hidden_size: int
    num_layers: int
    num_attention_heads: int
    vocab_size: int
    max_seq_len: int
    normalization: Literal["RMSNorm", "LayerNorm"] = "RMSNorm"
    activation: Literal["SwiGLU", "GeGLU", "ReLU", "GELU"] = "SwiGLU"
    tie_word_embeddings: bool = False

    # MHA / GQA
    num_kv_heads: int | None = None

    # MLA-specific
    q_lora_rank: int | None = None
    kv_lora_rank: int | None = None
    qk_nope_head_dim: int | None = None
    qk_rope_head_dim: int | None = None
    v_head_dim: int | None = None

    # DSA-specific (attn_type == "mla_dsa")
    dsa: DSAConfig | None = None

    # V4 CSA + HCA hybrid attention (attn_type == "csa_hca")
    csa_hca: CSAHCAConfig | None = None
    # Per-layer attention pattern：值 == csa_hca.csa_compress_m → CSA layer，
    # 值 == csa_hca.hca_compress_m → HCA layer。len 应 == num_layers。
    compress_ratios: list[int] | None = None
    # V4 新引入的 output projection LoRA rank（替代 V3 MLA 的 o_proj 直接走 hidden）
    o_lora_rank: int | None = None

    # V4 Manifold-Constrained Hyper-Connections (mHC，DSV4 §3.4，arxiv:2512.24880)
    # 替代标准残差：每层 +1 个 Sinkhorn-Knopp vector op。hc_mult=4 (V4 默认),
    # hc_sinkhorn_iters=20 (Newton-Schulz 迭代轮数).
    hc_mult: int | None = None
    hc_sinkhorn_iters: int | None = None

    # V4 QAT 字段（DSV4 §3.5）：训练阶段对 expert 和 indexer QK path 跑 FP4
    # fake-quant，master 直接存 FP4（0.5 bytes/param 节省显存）。fwd 用 FP4
    # 算子如硬件支持，否则 fallback FP8。bwd 始终在高精度。
    # 注：FP4 不是 amp_dtype 的选项，是 QAT-only 字段，跟 strategy.amp_dtype 正交。
    expert_qat_dtype: Literal["fp4", "fp8"] | None = None
    indexer_qat_dtype: Literal["fp4", "fp8"] | None = None

    # V4 优化器（DSV4 §3.5）：Muon 替代 AdamW 给 majority 参数省 m+v 两份动量。
    # muon_hybrid：experts/attn/dense_gemm 走 Muon (optim state ≈ 0)，
    #              embed/lm_head/RMSNorm/biases 走 AdamW (8 bytes/param)。
    # Caveat: Muon 需要 full grad matrix → 跟 ZeRO-1 兼容性差，Muon params 的
    # grad 不能在 dp 维度 shard（memory_model 会处理）。
    optimizer: Literal["adamw", "muon", "muon_hybrid"] = "adamw"

    # V4 MoE 路由配置（HF config 取的真实值）
    routed_scaling_factor: float | None = None
    sliding_window: int | None = None

    # iRoPE-specific
    attn_layer_pattern: list[str] | None = None
    chunk_size: int | None = None

    # FFN — dense layer
    ffn_hidden_size: int

    # MoE
    is_moe_per_layer: list[bool] | None = None
    num_routed_experts: int | None = None
    num_shared_experts: int | None = None
    top_k: int | None = None
    moe_intermediate_size: int | None = None
    capacity_factor: float = 1.25
    balancing_strategy: Literal["aux_loss", "noaux_tc", "expert_choice"] | None = None
    # MoE 专家不均衡度（observed），定义：tokens 最多的专家比平均专家多 moe_imbalance 比例。
    # 例：moe_imbalance=0.20 → 最热专家拿 1.20 × avg_tokens。
    #
    # 跟 capacity_factor 的关系：capacity_factor 是路由层的**强制上限**（>cap 的 token
    # 被丢），moe_imbalance 是**实际观测**的不均衡。simulator 把 routed expert 算力
    # 和 a2a 流量按下面"有效不均衡因子"放大：
    #   eff = max(capacity_factor, 1.0 + moe_imbalance)
    # 解读：
    #   - 0.0：完全均衡（仅作 sanity 用，生产几乎不可能达到）
    #   - **0.20（默认）**：业内常见水位，DSV3 paper §2.1.2 aux-loss-free 路由
    #     report device-level imbalance < 0.2，对应这个量级
    #   - aux-loss 路由：通常 5-15%
    #   - expert_choice：保证 ≈ 0
    #
    # 影响：moe_routed_{gate,up,swiglu,down} 的 tokens 维 ×eff，moe_a2a 和
    # moe_a2a_reverse 的 bytes ×eff。moe_combine / dispatch 本身不变（每 token
    # 固定 top_k 个 slot），但通过 a2a 慢传染下来。
    #
    # **dashboard sidebar 可交互覆写**（runtime）：用户在 sidebar 调滑块的值会通过
    # cfg["model_overrides"] 注入到 run_simulation，覆盖这里的默认值。
    moe_imbalance: float = 0.20

    # MTP
    mtp_modules: int = 0

    # FP8
    fp8_native: bool = False
    fp8_scaling_mode: Literal["delayed", "online_per_tensor", "block_mxfp8"] | None = None

    # Analytical research knobs. Engram is modeled as a globally sharded sparse
    # memory table; KV Mirror reduces the K/V and indexer side of CSA/HCA.
    engram_params: float = 0.0
    kv_mirror_reuse_ratio: float = 0.0

    # **论文报告的训练 AMP dtype**（informational + auto_pick/sidebar 默认值）。
    # 这是 paper 实际跑训练时用的精度策略（不是硬件支持的最低精度），跟
    # `strategy.amp_dtype` 配合使用：
    #   - None         → 不强制（用 strategy.amp_dtype，通常 bf16）
    #   - "fp8"        → DSV3 / V4-Flash paper §3.3 (block_mxfp8 主 GEMM + BF16 其它)
    #   - "fp4"        → V4-Pro hybrid (arxiv 2603.02731): routed expert FP4 + 其它 FP8
    #   - "bf16"       → 显式标记"不开启低精度的对照组"（DSV3-BF16 / V4-Pro-BF16 用）
    # auto_pick / dashboard sidebar 在用户未显式选 amp_dtype 时会优先取这个值。
    # 一个 architecture 可有两个 variant 共存（DeepSeekV3-Paper + DeepSeekV3-BF16），
    # 架构字段完全相同，仅 paper_amp_dtype 不同——便于"低精度 vs BF16 对照"对比。
    paper_amp_dtype: Literal["fp4", "fp8", "bf16"] | None = None

    # confidence
    confidence: dict[str, Confidence] = Field(default_factory=lambda: {"*": "medium"})

    # ─── derived helpers ───
    @property
    def head_dim(self) -> int:
        """Effective per-head dim (used for FA core)."""
        if self.attn_type == "csa_hca":
            # V4 HF config 给的合并 head_dim=512（不拆 nope/rope/v）。
            # Fallback：如果未来加 V4 变体没明示 head_dim，按 hidden/heads 算
            return 512
        if self.attn_type in ("mla", "mla_dsa"):
            assert self.qk_nope_head_dim is not None and self.qk_rope_head_dim is not None
            return self.qk_nope_head_dim + self.qk_rope_head_dim
        return self.hidden_size // self.num_attention_heads

    @property
    def is_moe(self) -> bool:
        return self.num_routed_experts is not None and self.num_routed_experts > 0

    def is_layer_moe(self, layer_idx: int) -> bool:
        if not self.is_moe:
            return False
        assert self.is_moe_per_layer is not None
        return self.is_moe_per_layer[layer_idx]

    @model_validator(mode="after")
    def _check_consistency(self) -> ModelConfig:
        if self.attn_type == "gqa":
            assert self.num_kv_heads is not None and self.num_kv_heads <= self.num_attention_heads
        if self.attn_type == "mla_dsa":
            assert self.dsa is not None, "mla_dsa requires `dsa` config"
        if self.attn_type == "csa_hca":
            assert self.csa_hca is not None, "csa_hca requires `csa_hca` config"
            assert self.compress_ratios is not None, (
                "csa_hca requires `compress_ratios` (per-layer pattern)"
            )
            # V4 HF config 的 compress_ratios 长度 = num_layers + mtp_modules
            # （MTP block 也是 transformer block 结构，所以也参与 compress
            # pattern）。我们的 schema 允许 ==num_layers 或 ==num_layers+mtp_modules。
            expected_lengths = {self.num_layers, self.num_layers + (self.mtp_modules or 0)}
            assert len(self.compress_ratios) in expected_lengths, (
                f"compress_ratios len ({len(self.compress_ratios)}) must equal "
                f"num_layers ({self.num_layers}) or num_layers + mtp_modules "
                f"({self.num_layers + (self.mtp_modules or 0)})"
            )
        if self.attn_type == "irope":
            assert self.attn_layer_pattern is not None
            assert len(self.attn_layer_pattern) == self.num_layers
        if self.is_moe:
            assert self.is_moe_per_layer is not None
            assert len(self.is_moe_per_layer) == self.num_layers
            assert self.top_k is not None
            assert self.moe_intermediate_size is not None
        assert self.engram_params >= 0.0
        assert 0.0 <= self.kv_mirror_reuse_ratio < 1.0
        return self


# ─── Predefined registry ───
#
# Internal-only fixtures (LLAMA3_8B / LLAMA3_70B / KIMI_K2) live below but are
# NOT in MODEL_REGISTRY — they exist purely for unit-test coverage of dense
# / non-MLA / aux-loss-balancing paths. Dashboard users never see them.

LLAMA3_8B = ModelConfig(
    name="Llama-3-8B",
    attn_type="gqa",
    hidden_size=4096,
    num_layers=32,
    num_attention_heads=32,
    num_kv_heads=8,
    vocab_size=128256,
    max_seq_len=8192,
    ffn_hidden_size=14336,
    confidence={"*": "high"},
)

LLAMA3_70B = ModelConfig(
    name="Llama-3-70B",
    attn_type="gqa",
    hidden_size=8192,
    num_layers=80,
    num_attention_heads=64,
    num_kv_heads=8,
    vocab_size=128256,
    max_seq_len=8192,
    ffn_hidden_size=28672,
    confidence={"*": "high"},
)

# **F (2026-05) 清理**: DSV3 / DSV4 / GLM-5.1 model 定义已迁 yaml
# (llmperf/configs/yaml/models/), 不再 hardcode。 通过
# `MODEL_REGISTRY["DeepSeekV3-Paper"]` etc. 访问。
#
# 类定义 (ModelConfig / DSAConfig / CSAHCAConfig) 仍在本文件上方,
# loader 反序列化 yaml → ModelConfig 实例。
#
# 仍保留 (test fixture only, NOT in MODEL_REGISTRY):
#   - LLAMA3_8B / LLAMA3_70B (dense GQA test 用)
#   - KIMI_K2 (aux_loss balancing 测试 fixture)


# Internal-only fixture (aux_loss balancing path test coverage). Not exposed.
KIMI_K2 = ModelConfig(
    name="KimiK2",
    attn_type="mla",
    hidden_size=7168,
    num_layers=61,
    num_attention_heads=64,
    num_kv_heads=64,
    vocab_size=163840,
    max_seq_len=131072,
    q_lora_rank=1536,
    kv_lora_rank=512,
    qk_nope_head_dim=128,
    qk_rope_head_dim=64,
    v_head_dim=128,
    ffn_hidden_size=18432,
    is_moe_per_layer=[False] * 1 + [True] * 60,
    num_routed_experts=384,
    num_shared_experts=1,
    top_k=8,
    moe_intermediate_size=2048,
    capacity_factor=1.25,
    balancing_strategy="aux_loss",
    confidence={"*": "high"},
)

# ─── GLM-5.1 (Z.ai, 2026-04) ───────────────────────────────────
# 744B MoE + MLA + DSA, BF16 原生训练 (跟 DSV3-Paper 的 FP8 不同)。
# Specs **byte-verified** against HF zai-org/GLM-5.1/raw/main/config.json
# (ground truth via WebFetch)。 注: GLM-5 (2026-02) 跟 GLM-5.1 (2026-04)
# 的 config.json 字段完全一致, 5.1 是 RLHF / post-training 升级 —
# simulator 视角下两者无法区分。 注册名用最新 GLM-5.1。
#
# 5.0 paper: arxiv 2602.15763 "GLM-5: Vibe Coding to Agentic Engineering"
# 5.1 release: Z.ai blog 2026-04-08 (SWE-Bench Pro 58.4 top global leaderboard,
#              ~94.6% of Claude Opus 4.6 coding performance)
#
# 架构同 DeepSeek V3.2-Exp 路线 (MLA + DSA + 路由 MoE), 主要差异:
#   - hidden 6144 (vs DSV3 7168), layers 78 (vs 61), heads 64 (vs 128)
#   - qk_nope 192 / v_head 256 (vs DSV3 128 / 128) — head_dim 更大
#   - DSA index_n_heads=32 (vs DSV3.2-Exp 64), index_topk=2048 一致
#   - 训练 BF16 原生 (vs DSV3-Paper FP8 block_mxfp8) → paper_amp_dtype=bf16
#   - 训练硬件: Huawei Ascend 910B (vs DSV3 H800)
GLM_5_1 = ModelConfig(
    name="GLM-5.1",
    attn_type="mla_dsa",
    hidden_size=6144,
    num_layers=78,
    num_attention_heads=64,
    num_kv_heads=64,
    vocab_size=154880,
    max_seq_len=202752,
    q_lora_rank=2048,
    kv_lora_rank=512,
    qk_nope_head_dim=192,
    qk_rope_head_dim=64,
    v_head_dim=256,
    dsa=DSAConfig(
        index_n_heads=32,
        index_head_dim=128,
        index_topk=2048,
    ),
    ffn_hidden_size=12288,
    is_moe_per_layer=[False] * 3 + [True] * 75,
    num_routed_experts=256,
    num_shared_experts=1,
    top_k=8,
    moe_intermediate_size=2048,
    capacity_factor=1.0,
    balancing_strategy="noaux_tc",
    routed_scaling_factor=2.5,
    mtp_modules=1,
    paper_amp_dtype="bf16",
    confidence={"*": "high"},
)


# **E (2026-05) 重构**: MODEL_REGISTRY 改 lazy load from yaml
# 路径: llmperf/configs/yaml/models/*.yaml (一个 model 一个文件)
# 用户加新模型: 加 yaml 文件即可, 不需要改这里的 Python。
#
# 兼容性: 仍是 dict-like (REGISTRY[name] / 'name' in REGISTRY / list(REGISTRY) /
# .keys()/.values()/.items()), 现有 dashboard / tests 不动。
#
# 上方 LLAMA3_8B / LLAMA3_70B / KIMI_K2 + DSV3/V4 系列 ModelConfig 实例仍存在
# (Python import + 单元测试 fixture), 跟 YAML 文件内容一致。 后续 PR 可清理。
from llmperf.configs._yaml_loader import (
    _LazyRegistry,
    all_model_names,
    load_model_config,
)

MODEL_REGISTRY: dict[str, ModelConfig] = _LazyRegistry(  # type: ignore[assignment]
    all_model_names, load_model_config, "Model",
)
