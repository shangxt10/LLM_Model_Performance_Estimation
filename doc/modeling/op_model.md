# 算子建模模块详细设计

## 0. 设计目标
对每个算子估算 **前向 / 反向 / 重计算** 三种语义下的 `(FLOPs, memory_access, time)` 三元组，作为仿真引擎的最小执行单元。

> 所有公式中的 `seq_len` 均指**实际训练序列长度**（4k/8k/...），与模型配置中的 `max_seq_len` 解耦。

---

## 1. 单算子时间模型

### 1.1 平滑 Roofline（替代 max-roofline）

经典 `t = max(t_flops, t_mem)` 在 ridge point 附近误差最大（实测可达 30%）。改用平滑过渡：

```
t_kernel = (t_flops^p + t_mem^p)^(1/p) / util(op, shape, hw) + t_launch
```

- `p` 默认 4（实测 NVIDIA / 昇腾 GEMM 拟合最优区间为 [3, 6]）
- `t_flops = FLOPs / peak_flops(dtype)`
- `t_mem   = bytes / peak_bw`
- `t_launch` 见 §1.3
- `util` 见 §1.2

### 1.2 利用率作为形状函数 util(op, shape, hw)

> 常数 util（0.85 / 0.92 等）对小 GEMM、奇形 tile 误差极大，必须按形状建模。

#### GEMM 类（Linear / QKV / FFN up/down）
```
util_gemm(M, N, K, dtype, hw) =
    util_peak(dtype, hw) *
    eff_tile(M, N, K) *
    eff_kdim(K) *
    eff_wave(M, N, hw)
```
- `util_peak`：见下表（dtype × 硬件）
- `eff_tile = min(1, M/Mt) * min(1, N/Nt)`，`(Mt, Nt)` 为硬件最优 tile（H100 BF16 默认 128×256）
- `eff_kdim = 1 - exp(-K/Kmin)`，`Kmin` 默认 64（K 太小则 mainloop 流水起不来）
- `eff_wave = (waves_used / ceil(waves_used))`，`waves_used = M*N / (Mt*Nt*num_sm)`

#### util_peak 默认表（fused 实现，按公开基准修正）
| 算子 | H100 BF16 | H100 FP8 | H200 BF16 | B200 BF16 | A100 BF16 | 昇腾 950DT FP16 |
|---|---|---|---|---|---|---|
| Linear / GEMM (大) | 0.78 | 0.72 | 0.78 | 0.75 | 0.72 | 0.70 |
| **FlashAttention-3** | **0.85** | **0.65** | 0.85 | 0.78 | — | — |
| FlashAttention-2 | 0.35 | — | 0.35 | — | 0.45 | 0.40 |
| DSA (V3.2)        | 0.55 | 0.50 | 0.55 | 0.55 | — | — |
| Sliding Attn (W=4k) | 0.70 | 0.65 | 0.70 | 0.70 | 0.60 | 0.55 |
| Elementwise (RMSNorm/SwiGLU) | 0.85 | 0.85 | 0.85 | 0.82 | 0.82 | 0.80 |
| Embedding Lookup | 0.40 | 0.40 | 0.40 | 0.40 | 0.35 | 0.30 |
| MoE gather/scatter | 0.50 | 0.50 | 0.55 | 0.55 | 0.45 | 0.40 |
| Optimizer (AdamW) | 0.75 | — | 0.78 | 0.78 | 0.72 | 0.70 |

> FA-3 vs FA-2：H100 上 FA-3 BF16 实测 75-85% util（740-840 TFLOPS），FP8 ≈ 65% util（1.2-1.3 PFLOPS）；FA-2 仅 35% util。版本由 hardware × cuda-version × FA-version 共同决定，calibration db 按这三元组分桶。

> 这些值是**首次仿真的初值**；实际值由 calibration 模块（见 `calibration.md`）按真实 profiler trace 拟合后覆写。

### 1.3 Kernel launch overhead
```
t_launch = launch_overhead(hw)
```
| 硬件 | 默认 launch 开销 |
|---|---|
| H100 / A100 | 4 µs |
| 昇腾 A3 / 950DT | 6 µs |
| CUDA Graph 启用 | 0.5 µs |

对小张量（<1 MB）element-wise 算子，launch 常占 30%+，必须显式建模。

---

## 2. 混合精度规则

| 算子 | 默认精度 | FLOPs / Mem 计数依据 |
|---|---|---|
| Linear / GEMM | FP8 或 BF16 | 按选择精度计 FLOPs，权重按 1 byte (FP8) / 2 bytes (BF16) |
| Attention Score + Softmax | FP32 累加 | FLOPs 用 FP32 峰值，访存按 BF16 |
| Elementwise (SwiGLU/RMSNorm/Residual) | BF16 | 按 BF16 |
| 优化器 (AdamW) | FP32 master + state | 按 FP32 |

每个算子的 FLOPs 与硬件峰值算力**按算子自身精度匹配**，禁止全模型用单一峰值。

---

## 3. 算子前向公式

### 3.1 Linear (M, K) × (K, N)
```
FLOPs_fwd = 2 * M * N * K
mem_fwd   = M*K + K*N + M*N           # 输入 + 权重 + 输出（元素数，再乘 dtype size）
```

### 3.2 标准 MHA / GQA Attention
（保留作 baseline；GQA 限制 `tp ≤ num_kv_heads`，否则 KV 需复制）

#### QKV Projection
- MHA: 3 个 Linear(d, d)
- GQA: Q=Linear(d,d), K=V=Linear(d, d·kv_h/q_h)，FLOPs = `(1 + 2·kv_h/q_h) * 2·B·S·d²`

#### Attention Core（FlashAttention-2 实际访存）
> 关键修正：FA 不物化 `S×S` 注意力矩阵，HBM 访存是 O(B·H·S·d)，不是 O(B·H·S²)。

```
FLOPs_fa  = 4 * B * H * S² * d_h        # Q@K + softmax·V，causal 时再 ×0.5
mem_fa_io = B·S·d * 4                   # Q,K,V,O 各一份 HBM 读/写
mem_fa_smem = O(Bc * Br * d)            # tile 内 SRAM，不计 HBM
```

`util_fa` 用 §1.2 表里的 FlashAttention 行。**不要**用 GEMM util 估 FA。

#### Output Projection
Linear(d, d)。

### 3.3 MLA（Multi-head Latent Attention，DeepSeek V2/V3/V4）

> **关键：DeepSeek V3 用的是 MLA 不是 GQA**。MLA 用低秩压缩 KV，推理时 KV cache 大小由 `kv_lora_rank + qk_rope_head_dim` 决定，而非 `num_kv_heads * head_dim`。训练态计算量与 MHA 接近，但访存量、TP 切分规则差异巨大。

**MLA 关键参数**
```
q_lora_rank        # Q 低秩压缩维度，DeepSeek V3 = 1536
kv_lora_rank       # KV 低秩压缩维度，DeepSeek V3 = 512
qk_nope_head_dim   # 无位置编码的 QK head 维度，= 128
qk_rope_head_dim   # RoPE 解耦 head 维度，= 64
v_head_dim         # V head 维度，= 128
num_heads          # = 128
```

**前向计算图**
```
# 1) 下投影压缩
c_q  = Linear(d, q_lora_rank)              x:(B,S,d)  -> (B,S,1536)
c_kv = Linear(d, kv_lora_rank + qk_rope_head_dim)   -> (B,S,576)

# 2) Q 上投影（拆 nope/rope 两部分）
q_nope = Linear(q_lora_rank, num_heads * qk_nope_head_dim)
q_rope = Linear(q_lora_rank, num_heads * qk_rope_head_dim)
RoPE(q_rope)

# 3) K 共享 RoPE 单独路径
k_rope = c_kv[:, :, kv_lora_rank:]          # 已含 RoPE 维
RoPE(k_rope) -> 广播到所有 head

# 4) K/V 上投影
kv_up = Linear(kv_lora_rank, num_heads * (qk_nope_head_dim + v_head_dim))
k_nope, v = split(kv_up)

# 5) 拼接 head_dim
q = concat([q_nope, q_rope], dim=-1)        # head_dim = 192
k = concat([k_nope, broadcast(k_rope)], dim=-1)
out = FlashAttention(q, k, v)               # head_dim_v = 128
out = Linear(num_heads * v_head_dim, d)
```

**FLOPs / Memory 估算**
| 子步骤 | FLOPs | 备注 |
|---|---|---|
| c_q 下投影 | 2·B·S·d·1536 | |
| c_kv 下投影 | 2·B·S·d·576 | |
| q_nope 上投影 | 2·B·S·1536·H·128 | |
| q_rope 上投影 | 2·B·S·1536·H·64 | |
| kv_up 上投影 | 2·B·S·512·H·256 | k_nope+v |
| FA core | 2·B·H·S²·192 + 2·B·H·S²·128 | 含 nope+rope/causal 按需 ×0.5 |
| Out proj | 2·B·S·H·128·d | |

> MLA 在 TP 下：c_q/c_kv 走列切分需要 AllGather；上投影走列切分；FA 在 head 维 TP；Out 行切分 + AllReduce。

### 3.3a DSA（DeepSeek Sparse Attention，V3.2-Exp）

DSA 在 MLA 之上加 **Lightning Indexer + Top-k 选择器**，把 attention 复杂度从 O(L²) 降到 O(L·k)。

```
# 步骤 1: Lightning Indexer
q_idx = Linear(d, index_n_heads * index_head_dim)         # H_idx=64, d_idx=128
k_idx = Linear(d, index_head_dim)                          # 单个共享 K
score = ReLU(q_idx @ k_idx.T) @ learned_weights            # B, H_idx, S, S → B, S, S
top_k_tokens = topk(score, k=index_topk)                   # k=2048

# 步骤 2: 标准 MLA 但只看 top-k 个 KV
out = MLA_attn(q, k_selected, v_selected)                  # 只对 top-k 做 attention
```

| 子步 | FLOPs | Memory |
|---|---|---|
| Lightning indexer Q | 2·B·S·d·(H_idx·d_idx) | param + activation |
| Indexer attention   | 2·B·H_idx·S²·d_idx       | O(B·H_idx·S²) 但 d_idx 小 |
| ReLU + softmax-free 评分 | B·H_idx·S² | 低开销 |
| Top-k 选择          | B·S·log(S) | gather 不规则 |
| **Sparse MLA core** | **2·B·H·S·k·(d_h_total)** | **远小于 dense 的 2·B·H·S²·d_h** |
| Out proj | 2·B·S·H·v_head_dim·d | param + activation |

长上下文（S ≥ 64k）下 DSA 比 MLA 快 5-30 倍。配置层加 `dsa: {index_n_heads, index_head_dim, index_topk}` 触发此分支。

### 3.3b Sliding Window / Chunked Attention（Mistral / Gemma / Llama 4）

模型可在每层指定 `attn_pattern ∈ {full, causal, sliding(W), chunked(W), nope_full, nope_chunked}`：

```
sliding(W):  每个 token 只看自身前 W 个token
             FLOPs = 2·B·H·S·min(S, W)·d_h
             Memory ≈ FA 模式同上但 KV cache 限制在 W

chunked(W):  序列切成 ⌈S/W⌉ 个 chunk，chunk 内 attention
             FLOPs = 2·B·H·W²·⌈S/W⌉·d_h  =  2·B·H·S·W·d_h
             比 sliding 更便宜
```

iRoPE（Llama 4）：每 4 层中 1 层用 `nope_full`（无 RoPE 全局 attention），3 层用 `chunked(W=8192)`。模型配置带 `attn_layer_pattern: list[str]`，op_model 按层查找。

### 3.4 FFN

#### Dense SwiGLU
```
gate, up = Linear(d, ffn), Linear(d, ffn)
y = silu(gate) * up
out = Linear(ffn, d)
FLOPs = 2 * (2·B·S·d·ffn) + 2·B·S·d·ffn       # 含 silu 和 element-wise mul
silu FLOPs ≈ 4·B·S·ffn   (exp + add + div + mul)
```

#### MoE FFN（含共享专家，DeepSeek 风格）
```
# 路由
logits = Linear(d, num_routed_experts)
top_k_idx, weights = topk(softmax(logits), k)

# 共享专家（每 token 必跑）
y_shared = SwiGLU_FFN(x, dim=moe_intermediate_size * num_shared_experts)

# 路由专家（每 token 跑 top_k 个）
y_routed = sum_{e in top_k} weights_e * SwiGLU_FFN_e(x)

out = y_shared + y_routed
```
| 项 | FLOPs | 备注 |
|---|---|---|
| Router | 2·B·S·d·E_routed | |
| Shared FFN | 3·2·B·S·d·d_share | d_share = num_shared * moe_inter |
| Routed FFN | top_k · 3·2·B·S·d·moe_inter | 理想均衡 |
| 不均衡惩罚 | × `1 / load_balance_factor` | 见 comm_model.md MoE 章 |
| gather/scatter | 2·B·S·d (读) + 2·B·S·top_k·d (写) | 不规则访存，util 低 |

### 3.5 RMSNorm
```
FLOPs ≈ 4·B·S·d
mem   ≈ 3·B·S·d   (读 x、读 weight、写 y)
util  = 0.85（fused）
```

### 3.6 Embedding & LM head

#### Embedding Lookup（修正访存特征）
```
FLOPs = 0
mem   = B·S + B·S·d                         # 索引 + gather 后输出
util  = 0.40                                # 稀疏 gather 远低于密集 elementwise
```
作为独立 op_class（`embedding`），不要按 elementwise(util=0.85) 估。

#### LM Head（含 vocab parallel）
```
FLOPs = 2·B·S·d·V
mem   = B·S·d + d·V + B·S·V                # 输入 + 权重 + 输出 logits
```
TP 下 vocab parallel 切分：
```
W_lm: [d, V/tp]                             # 沿 vocab 维列切
local_logits = X @ W_lm                     # 形状 [B, S, V/tp]
loss 计算需要 AllReduce(local_max) + AllReduce(local_sumexp)，2 次小消息
权重更新 grad_W 在 TP 内保持切分
```
显存收益：vocab 大时（DeepSeek V3 = 129280, Kimi K2 = 163840）单卡 LM head 权重从 d·V 降到 d·V/tp，必开。

### 3.7 FP8 Scaling 开销

FP8 训练每张量/每块 amax 收集与 scale 更新有 measurable 开销：
```
fp8_overhead_factor(mode) = {
    "delayed_scaling":  0.02,           # Transformer Engine 默认，开销最小
    "online_per_tensor": 0.06,          # 实时收集 amax，慢但更稳
    "block_scaling_mxfp8": 0.01,        # 硬件支持 32-element 块
}
fp8_throughput_gain   = 1.4 (典型)      # 相对 BF16
```
op_model 内：当 dtype 为 fp8/mxfp8 时，`t_kernel *= (1 + fp8_overhead_factor(mode))`。

---

## 4. 反向计算 FLOPs / Memory

> 旧文档完全缺反向，必须补。

### 4.1 通用规则（每个 weight 算子）
对 `y = x @ W`：
```
反向 FLOPs:
  dx = dy @ W.T       -> 2·B·S·N·K       (输出梯度 → 输入梯度)
  dW = x.T @ dy       -> 2·B·S·N·K       (输出梯度 → 权重梯度)
反向 FLOPs ≈ 2 × 前向 FLOPs
```

### 4.1a TP 反向 weight gradient AllReduce
对 TP 行切分层（attention output proj、FFN_down）：
```
反向计算 dW 后，需要 AllReduce(grad_W) 跨 TP rank
通信量 = sizeof(W) (注：是按行切分后的本地权重大小，× tp 即原权重)
```
对 TP 列切分层（QKV、FFN_up）：grad_W 保留切分，无需 AllReduce；但 dx 需要 AllReduce。

仿真器 / parallel_mapper 必须显式插入这条边，否则 backward 时间被低估 5-15%。

### 4.2 Attention 反向
- 标准 attention：物化 `S×S`，反向访存 ≈ 2.5× 前向访存。
- FlashAttention 反向：重算 attention（占 ~25% 额外 FLOPs），HBM 访存仍 O(B·H·S·d)。
- MLA 反向：低秩矩阵的链式法则需逐层算 `dc_q / dc_kv`，FLOPs ≈ 2× 前向，访存 ≈ 1.5× 前向。

### 4.3 总计公式
```
total_fwd_flops = sum_layers(layer_fwd_flops) + lm_head_flops
total_bwd_flops ≈ 2 × total_fwd_flops          # 不含重计算
total_recomp_flops = recompute_factor × total_fwd_flops    # 选择性 0.3，全量 1.0
total_train_flops = total_fwd_flops + total_bwd_flops + total_recomp_flops
```

> **注意区分 MFU vs HFU**：MFU 只算 `fwd + bwd`，HFU 加上 `recomp`。详见 metrics.md。

---

## 5. 优化器

### AdamW 单步
```
FLOPs ≈ 12 × num_local_params           # 13 个 element-wise 运算近似
mem   = 16 × num_local_params bytes     # m,v(FP32) + grad(BF16/FP8) + master_w(FP32)
                                         # 8 reads + 8 writes（含 master copy）
```
> ZeRO-1/2/3 下 `num_local_params` 按切分缩减，详见 parallel_strategy.md §3。

---

## 6. 算子默认融合策略

| 默认 fused 组合 | 节省的 HBM 访存 |
|---|---|
| RMSNorm + Linear (QKV/Up) | 1× hidden state |
| SwiGLU = silu+mul+down 拼成 fused | 2× 中间 ffn |
| Attention = QK·softmax·V (FlashAttention) | O(S²·H) |
| Residual + RMSNorm | 1× hidden state |
| Optimizer step + master copy update | 1× param |

每个融合开关可独立关闭，开关状态进入 calibration db 的 key。
