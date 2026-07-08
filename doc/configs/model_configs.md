# 模型配置模块详细设计

> v0.3 update: 所有 DeepSeek / Kimi / Qwen3 / Llama4 数值由公开 HF config.json 校对（2026-05）。

## 1. 配置原则
- 每个字段标注 `confidence ∈ {high, medium, low}`，仿真器输出取所有用到字段的最低 confidence。
- 注意力机制必须显式声明：`attn_type ∈ {mha, gqa, mla, mla_dsa, irope}`，五者切分规则、显存、KV cache 截然不同。
- MoE 模型必须区分 `num_routed_experts` / `num_shared_experts` / `top_k` / `moe_intermediate_size` / `capacity_factor` / `balancing_strategy`。

---

## 2. 配置 schema

```python
{
    "name": str,
    "attn_type": "mha" | "gqa" | "mla" | "mla_dsa" | "irope",

    # 通用
    "hidden_size": int,
    "num_layers": int,
    "num_attention_heads": int,
    "vocab_size": int,
    "max_seq_len": int,                # 模型理论最大序列长度（推理用）；训练 seq 通常 4k-8k 单独配
    "normalization": "RMSNorm" | "LayerNorm",
    "activation": "SwiGLU" | "GeGLU" | "ReLU" | "GELU",
    "tie_word_embeddings": bool,

    # MHA / GQA 专用
    "num_kv_heads": int | None,

    # MLA 专用（attn_type ∈ {"mla", "mla_dsa"}）
    "q_lora_rank": int | None,
    "kv_lora_rank": int | None,
    "qk_nope_head_dim": int | None,
    "qk_rope_head_dim": int | None,
    "v_head_dim": int | None,

    # DSA 专用（attn_type == "mla_dsa"）
    "dsa": {
        "index_n_heads": int,
        "index_head_dim": int,
        "index_topk": int,
    } | None,

    # iRoPE 专用（attn_type == "irope"，Llama 4）
    "attn_layer_pattern": list[str],   # 长度 = num_layers，每层 attn 模式
                                       # ∈ {full, causal, sliding_W, chunked_W, nope_full}
    "chunk_size": int | None,          # chunked attention 窗口

    # FFN
    "ffn_hidden_size": int,            # dense 层 FFN
    "is_moe_per_layer": list[bool] | None,
    "num_routed_experts": int | None,
    "num_shared_experts": int | None,
    "top_k": int | None,
    "moe_intermediate_size": int | None,
    "capacity_factor": float,           # 默认 1.25
    "balancing_strategy": "aux_loss" | "noaux_tc" | "expert_choice",   # 默认 aux_loss

    # MTP (Multi-Token Prediction)
    "mtp_modules": int,                # 0=无；DeepSeek V3 = 1

    # FP8 训练（可选）
    "fp8_native": bool,                 # 模型原生 FP8 训练
    "fp8_scaling_mode": "delayed" | "online_per_tensor" | "block_mxfp8" | None,

    # confidence per field
    "confidence": dict[str, "high" | "medium" | "low"],
}
```

---

## 3. 预定义模型（数值经 HF config.json 校对）

### 3.1 DeepSeek V3 (HF: deepseek-ai/DeepSeek-V3)

```python
DEEPSEEK_V3 = {
    "name": "DeepSeekV3",
    "attn_type": "mla",
    "hidden_size": 7168,
    "num_layers": 61,                       # 3 dense + 58 MoE
    "num_attention_heads": 128,
    "num_kv_heads": 128,                    # MLA 内部仍维护 128 head，但通过 lora 压缩 KV
    "vocab_size": 129280,
    "max_seq_len": 163840,                  # YaRN 40x scaling，base 128k
    "normalization": "RMSNorm",
    "activation": "SwiGLU",
    "tie_word_embeddings": False,

    "q_lora_rank": 1536,
    "kv_lora_rank": 512,
    "qk_nope_head_dim": 128,
    "qk_rope_head_dim": 64,
    "v_head_dim": 128,

    "ffn_hidden_size": 18432,               # dense 层 FFN（first_k_dense_replace=3）
    "is_moe_per_layer": [False]*3 + [True]*58,
    "num_routed_experts": 256,
    "num_shared_experts": 1,
    "top_k": 8,
    "moe_intermediate_size": 2048,
    "capacity_factor": 1.0,                 # DeepSeek V3 无 token drop（aux-free balancing）
    "balancing_strategy": "noaux_tc",

    "mtp_modules": 1,
    "fp8_native": True,
    "fp8_scaling_mode": "block_mxfp8",      # DeepSeek V3 自定义 fine-grained 块缩放

    "confidence": { "*": "high" },          # 全部经 HF config.json 校对
}
```

### 3.2 DeepSeek V3.2-Exp (HF: deepseek-ai/DeepSeek-V3.2-Exp)

> **关键升级**：在 V3 基础上加 DSA（DeepSeek Sparse Attention）。

```python
DEEPSEEK_V3_2 = {
    **DEEPSEEK_V3,
    "name": "DeepSeekV3.2-Exp",
    "attn_type": "mla_dsa",
    "dsa": {
        "index_n_heads": 64,
        "index_head_dim": 128,
        "index_topk": 2048,
    },
    "confidence": { "*": "high" },
}
```
其他字段（layer 数、专家数、MLA 维度）与 V3 完全一致——V3.2 仅替换 attention 实现。

### 3.3 Kimi K2-Instruct (HF: moonshotai/Kimi-K2-Instruct)

> **修正**：之前猜测 num_heads=128，实际为 64；专家数 384 而非 256；vocab 比 V3 大很多。

```python
KIMI_K2 = {
    "name": "KimiK2",
    "attn_type": "mla",
    "hidden_size": 7168,
    "num_layers": 61,                       # 1 dense + 60 MoE (first_k_dense_replace=1)
    "num_attention_heads": 64,              # 注意：不是 128！
    "num_kv_heads": 64,
    "vocab_size": 163840,
    "max_seq_len": 131072,
    "normalization": "RMSNorm",
    "activation": "SwiGLU",
    "tie_word_embeddings": False,

    "q_lora_rank": 1536,
    "kv_lora_rank": 512,
    "qk_nope_head_dim": 128,
    "qk_rope_head_dim": 64,
    "v_head_dim": 128,

    "ffn_hidden_size": 18432,
    "is_moe_per_layer": [False]*1 + [True]*60,
    "num_routed_experts": 384,
    "num_shared_experts": 1,
    "top_k": 8,
    "moe_intermediate_size": 2048,
    "capacity_factor": 1.25,
    "balancing_strategy": "aux_loss",

    "mtp_modules": 0,                       # K2 无 MTP

    "confidence": { "*": "high" },
}
```

### 3.4 Qwen3-235B-A22B (HF: Qwen/Qwen3-235B-A22B)

```python
QWEN3_235B = {
    "name": "Qwen3-235B-A22B",
    "attn_type": "gqa",
    "hidden_size": 4096,
    "num_layers": 94,
    "num_attention_heads": 64,
    "num_kv_heads": 4,                      # GQA
    "vocab_size": 151936,
    "max_seq_len": 40960,
    "normalization": "RMSNorm",
    "activation": "SwiGLU",
    "tie_word_embeddings": False,

    "ffn_hidden_size": 12288,               # 不存在 dense 层（is_moe_per_layer 全 True）
    "is_moe_per_layer": [True]*94,
    "num_routed_experts": 128,
    "num_shared_experts": 0,
    "top_k": 8,
    "moe_intermediate_size": 1536,
    "capacity_factor": 1.25,
    "balancing_strategy": "aux_loss",

    "mtp_modules": 0,
    "confidence": { "*": "high" },
}
```

### 3.5 Llama 4 Scout / Maverick (Meta, 2025-04 release)

> **iRoPE** 架构：1:3 比例交错全局 NoPE 与 chunked RoPE 局部注意力。

```python
LLAMA4_SCOUT = {
    "name": "Llama-4-Scout-17B-16E",
    "attn_type": "irope",
    "hidden_size": 5120,
    "num_layers": 48,
    "num_attention_heads": 40,
    "num_kv_heads": 8,                      # GQA
    "vocab_size": 202048,
    "max_seq_len": 10485760,                # 10M
    "normalization": "RMSNorm",
    "activation": "SwiGLU",
    "tie_word_embeddings": False,

    # iRoPE：每 4 层 1 层 nope_full，3 层 chunked(W=8192)
    "attn_layer_pattern": [
        "nope_full" if i % 4 == 0 else "chunked_8192"
        for i in range(48)
    ],
    "chunk_size": 8192,

    "ffn_hidden_size": 16384,
    "is_moe_per_layer": [i % 2 == 1 for i in range(48)],   # 交错 dense/MoE
    "num_routed_experts": 16,
    "num_shared_experts": 1,
    "top_k": 1,
    "moe_intermediate_size": 8192,
    "capacity_factor": 1.0,
    "balancing_strategy": "expert_choice",

    "mtp_modules": 0,
    "confidence": {
        "*": "medium",                      # Meta 未公开全部细节，部分推断
        "num_layers": "high", "hidden_size": "high",
        "num_routed_experts": "high", "top_k": "high",
    },
}

LLAMA4_MAVERICK = {
    **LLAMA4_SCOUT,
    "name": "Llama-4-Maverick-17B-128E",
    "num_layers": 48,
    "num_routed_experts": 128,
    "max_seq_len": 1048576,                 # 1M
    "attn_layer_pattern": [
        "nope_full" if i % 4 == 0 else "chunked_8192"
        for i in range(48)
    ],
    "confidence": { "*": "medium" },
}
```

### 3.6 Llama 3 70B（dense GQA，对比 baseline）
```python
LLAMA3_70B = {
    "name": "Llama-3-70B",
    "attn_type": "gqa",
    "hidden_size": 8192,
    "num_layers": 80,
    "num_attention_heads": 64,
    "num_kv_heads": 8,
    "vocab_size": 128256,
    "max_seq_len": 8192,
    "normalization": "RMSNorm",
    "activation": "SwiGLU",
    "tie_word_embeddings": False,
    "ffn_hidden_size": 28672,
    "is_moe_per_layer": None,
    "num_routed_experts": None,
    "num_shared_experts": None, "top_k": None, "moe_intermediate_size": None,
    "capacity_factor": None, "balancing_strategy": None,
    "mtp_modules": 0,
    "confidence": { "*": "high" },
}
```

---

## 4. 派生量（仿真器自动计算）

```
total_params       = embedding + per_layer * num_layers + lm_head
                     # embedding = vocab * d
                     # lm_head    = vocab * d (若不 tie)
active_params_moe  = dense_share + (top_k + num_shared) / num_routed * routed_share
total_train_flops  = 6 * active_params * total_tokens          # 经验 6N 口径
                  ≈ explicit_op_sum                            # 详细累加口径
```

> 报告 MFU 时同时给出 `mfu_6N` 和 `mfu_explicit`，业界对比常用 6N。

---

## 5. 来源
| 模型 | 来源 |
|---|---|
| DeepSeek V3 | [config.json](https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/main/config.json), [tech report](https://arxiv.org/abs/2412.19437) |
| DeepSeek V3.2-Exp | [config.json](https://huggingface.co/deepseek-ai/DeepSeek-V3.2-Exp/blob/main/config.json), [tech report](https://arxiv.org/abs/2512.02556) |
| Kimi K2 | [config.json](https://huggingface.co/moonshotai/Kimi-K2-Instruct/blob/main/config.json) |
| Qwen3 235B | [config.json](https://huggingface.co/Qwen/Qwen3-235B-A22B/blob/main/config.json) |
| Llama 4 | [Meta blog](https://ai.meta.com/blog/llama-4-multimodal-intelligence/), [HF](https://huggingface.co/blog/llama4-release) |
