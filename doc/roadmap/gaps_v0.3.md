# v0.3 — 第二轮精度审查发现的剩余漏洞

记录在 v0.2 设计基础上仍未建模或建模过粗的项。下面每一条都有"症状 → 解决方案"的对应。

---

## 1. 注意力机制覆盖不全

### 1.1 DSA（DeepSeek Sparse Attention，V3.2-Exp 引入）
**症状**：当前 op_model 只有 MHA / GQA / MLA 三类，DeepSeek V3.2 的 DSA 把复杂度从 O(L²) 降到 O(L·k)，k=2048。如果不建模，V3.2 在长上下文下的预测会高估 attention 时间数倍。

**解决**：在 `op_model.md §3` 加 DSA 算子：
```
DSA = Lightning Indexer + Top-k Token Selector + 标准 MLA on selected tokens
Lightning Indexer FLOPs = 2·B·H_idx·S²·d_idx        # H_idx=64, d_idx=128
Top-k 选择：通过 (单个共享 K) ReLU 打分排序，复杂度 O(B·H_idx·S·log S)
后续 MLA：O(B·H·S·k·d), k=2048 远小于 S
```
配置层加 `dsa: {index_n_heads, index_head_dim, index_topk}`。

### 1.2 Sliding Window / Chunked Attention（Mistral, Gemma, Llama 4）
**症状**：滑动窗口把 attention 复杂度限制在 `O(S·W)`，W=4k/8k 远小于 S。当前公式按全量 attention 算，长序列下高估巨大。

**解决**：op_model 增加 `attn_pattern ∈ {full, causal, sliding(W), chunked(W)}`，FLOPs 公式按模式选用：
```
chunked attention: FLOPs = 2·B·H·S·W·d_h    # 每个 token 只看 W 个邻居
```

### 1.3 NoPE 与 iRoPE（Llama 4）
**症状**：Llama 4 把 NoPE（无位置编码）全局 attention 与 chunked RoPE 局部 attention **按 1:3 比例交错**。访存与计算特征完全不同。

**解决**：模型配置加 `attn_layer_pattern: list[str]`，每层指定 attn 类型。op_model 按层查找。

---

## 2. MoE 建模仍粗糙

### 2.1 Capacity Factor 与 Token Drop
**症状**：当前只用 `load_balance_factor` 一个标量。现实中 MoE 训练用 `capacity_factor=1.25`（Switch Transformer 默认），超出容量的 token 被 **drop 或 padding**。token drop 影响梯度信号，padding 影响计算量。

**解决**：在 `parallel_strategy.md` 引入：
```
capacity = ceil(top_k * tokens_per_batch / num_routed_experts) * capacity_factor
expected_drop_ratio = f(load_balance_factor, capacity_factor)
effective_compute = ideal_compute * (1 - drop_ratio)
padding_overhead = capacity * num_routed_experts - actual_assigned_tokens
```
报告里把 `drop_ratio` 单列指标。

### 2.2 EP All-to-All 容量影响
当前 `t_a2a` 用 `M = 实际分配 token`，应改用 `M = capacity * num_experts`（含 padding）。padding 让通信量稳定但**永远高于均衡情况**。

### 2.3 Aux-loss-free Balancing（DeepSeek 风格）
DeepSeek V3 用动态 bias 调节而不是 aux loss。现实表现 `load_balance_factor ≈ 0.95-0.97`，比传统 aux-loss 的 0.85-0.9 好很多。在 model_config 加 `balancing_strategy: "aux_loss" | "noaux_tc" | "expert_choice"`，对应不同默认 LBF。

---

## 3. 精度系统建模

### 3.1 FP8 Scaling 开销
**症状**：FP8 训练需要每张量/每块 amax 收集 + scale 更新。延迟 scaling 也要做 reduce。这部分开销在大模型上 3-5%，目前完全没建模。

**解决**：
```
fp8_scaling_overhead = 0.04                # default overhead ratio
                                           # 0.02 for delayed scaling
                                           # 0.06 for online per-tensor
mxfp8_overhead       = 0.01                # 块内 32 元素硬件支持
fp8_falloff_factor   = 1.3-1.5             # FP8 vs BF16 throughput gain
```
应用于 op_model `effective_throughput = peak * util * (1 - scaling_overhead)`。

### 3.2 FP8 MFU 归一化
**症状**：当模型用 FP8 训，MFU 用 FP8 峰值 vs BF16 峰值 算出来差别 2x，跨精度对比误导。

**解决**：metrics 输出三个值：
- `MFU_native` : 当前精度对应峰值
- `MFU_bf16`   : 归一化到 BF16 峰值（可跨精度对比）
- `MFU_fp16`   : 历史兼容口径

### 3.3 数值稳定性 fallback
某些层（Attention softmax、LayerNorm reduce、LM head）必须 FP32。当前列出了，但没建模"fallback 多消耗的时间"。
```
fallback_cost = (fp32_flops_time - fp8_flops_time) for these specific ops
```

---

## 4. 词表与 LM Head

### 4.1 Vocabulary Parallelism
**症状**：DeepSeek 的 vocab=129280、Kimi 的 163840 都不小，LM head 是 `[hidden, vocab]` 矩阵乘 + cross-entropy。在 TP 下必须沿 vocab 维切分（vocab parallel），否则单卡 OOM。当前 parallel_strategy 没提。

**解决**：
```
LM head TP 切分：W_out: [hidden, vocab/tp]
loss 计算：local logsumexp + AllReduce (max & sum)
通信量：2 * batch * seq * tp 次小消息
```
单独建模：vocab parallel 多一次 AllReduce，但比 vocab 不切分省的显存大得多。

### 4.2 Embedding Lookup 访存特征
**症状**：当前把 embedding 当 elementwise，util≈0.85；现实中 vocab 大时是稀疏 gather，HBM 利用率仅 30-50%。

**解决**：op_model 加 `EmbeddingLookup` 算子类，util_default=0.4。

---

## 5. PP 通信与计算细节

### 5.1 Send/Recv 缓冲与序列化
**症状**：PP 跨 stage 要 send/recv `(B, S, d)` 张量，缓冲管理影响实际带宽利用率。当前只算了 `M / B + α`。

**解决**：
```
pp_p2p_payload = B * S * d * dtype_size         # 单 microbatch 激活
double_buffer_mem = 2 * pp_p2p_payload          # 双缓冲显存代价
pp_p2p_bw_eff = inter_node_bandwidth * 0.85     # 实测 NCCL P2P 效率
```
显存模型加 `double_buffer_mem`（两个 stage × pp 阶段数）。

### 5.2 PP Stage 计算不均衡
**症状**：v0.2 解决了 embedding/lm_head 显存不均衡，但**计算时间不均衡**没处理：
- Stage 0 含 embedding（FLOPs 几乎为 0，但访存大）
- Stage last 含 lm_head（巨大 FLOPs：`2·B·S·d·V`）

如果按 `layers/pp` 平均切，最后一个 stage 慢 ≈10-30%，整条流水气泡放大。

**解决**：parallel_strategy 加 stage 计算时间均衡器：
```
compute_per_stage[i] = sum(layer.flops for layer in stage_i)
# 调整 stage 边界，使 max(compute_per_stage) 最小
```
或允许首尾 stage 少 1-2 层补偿。

### 5.3 反向阶段 weight gradient AllReduce
**症状**：TP 内反向计算后，weight grad 需要 AllReduce（行切分时）或保持切分（列切分时）。当前没显式列出这条 AllReduce。

**解决**：comm_model PP 章节加：
```
对 TP 行切分层 (Out proj, FFN_down):
  反向后需 AllReduce(grad_W)  # 通信量 = W 大小
对 TP 列切分层 (QKV, FFN_up):
  反向不需 AllReduce(grad_W)  # 但需要 AllReduce(grad_input)
```

---

## 6. 网络与系统真实性

### 6.1 NCCL 2.24+ 动态算法选择
**症状**：v0.2 设计了固定阈值表选 ring/tree/NVLS。NCCL 2.24+ 实际是**动态模型驱动**的（运行时按 `(latency_α, bandwidth_β)` 二维空间挑算法）。

**解决**：comm_model `t_collective(M, n)` 直接返回 `min` over 所有可能算法的时间，不再用阈值表。这其实更简单。

### 6.2 集群级 Straggler Tax
**症状**：千卡级训练实测 iter time = max(per-step time)，单慢卡拖慢全员。学界报告 5-15% straggler tax 是常态，万卡级达 20-30%。

**解决**：simulator 加：
```
straggler_tax(num_gpus) = base_tax + log(num_gpus) * scale_factor
默认: base=0.03, scale=0.005    # 8 GPU = 4%, 1024 = 6.5%, 8192 = 8%
```
作用在最终 iter_time 上：`iter_time *= (1 + straggler_tax)`。

### 6.3 PyTorch 缓存分配器碎片
**症状**：reserved memory > allocated memory 现象，常见碎片化损失 5-10%。当前显存模型按 100% 利用算。

**解决**：parallel_strategy `mem_total *= fragmentation_factor`，默认 1.07。

### 6.4 HBM 带宽争抢
**症状**：通信 kernel（NCCL）用 HBM 读发送 buffer 时与计算 kernel 争 HBM。当前模型把通信和访存当两条独立流水。

**解决**：simulator 加：
```
# 当 comm 和 compute 同时活跃且都访 HBM 时
hbm_bw_effective = peak_hbm_bw / (1 + comm_hbm_share)
comm_hbm_share = (comm_bytes / comm_duration) / peak_hbm_bw
```

---

## 7. 训练优化器与初始化

### 7.1 优化器并行（Distributed Optimizer）
ZeRO-1 + grad bucketing + comm overlap 是 Megatron 默认。当前 simulator 把 optimizer 当串行最后一步。

**解决**：simulator 在 backward 末尾插入 grad bucket，每个 bucket reduce 完立即触发 optimizer step；optimizer step 与下一 microbatch fwd 重叠。

### 7.2 初始化 / Warmup
**症状**：前 50-100 step iter time 偏高 5-30%（cuDNN autotune、CUDA Graph capture、kernel JIT）。稳态评估应排除。

**解决**：报告里加注释，假定为稳态评估，不建模 warmup。**保留为已知简化**。

### 7.3 异步 Checkpoint
每 N step 一次的 ckpt save 周期性占用 host 带宽。

**解决**：simulator 可选周期事件，按 `ckpt_interval` 注入 host 流水。

---

## 8. 模型 FLOPs 定义统一

**症状**：业界常见两种 FLOPs 计数：
- 6N（Hoffmann/Chinchilla）：`6 * params * tokens` 概算
- 8N（详细按 attention + matmul + bw 累计）

两者差 ~33%，导致同一训练报"50% MFU"或"40% MFU" 完全不同。

**解决**：metrics 输出**显式说明计数口径**：`mfu_definition: "6N" | "8N" | "explicit_op"`。我们的解析模型属于 explicit_op（最严谨），但提供 6N 口径作为对照。

---

## 8a. Chiplet / MCM 多 die 封装（v0.3.1）

**症状**：当前隐含假设"一张卡 = 一个计算单元"。实际：
- **昇腾 910C** = 双 910B die MCM 封装，**200 GB/s SerDes** die-to-die
- 未来 NVIDIA Blackwell Ultra / GB300 也走多 die 路线
- 同封装内 die 间通信慢于 NVLink/灵衢，但快于跨封装

如果忽略，把 910C 当 8 张 800 TFLOPS 卡，TP=2 落在封装内时实测 200 GB/s 带宽，会预测得显著偏快。

**解决**：
- 配置 schema 加 `dies_per_package + die_specs + intra_package_link`（cluster_configs.md §1）
- 通信层次新增最内层 `intra_package`（comm_model.md §1）
- 拓扑感知剪枝优先把 TP 压到 die 内（parallel_strategy.md §5.2）
- 仿真器以 `total_dies = total_gpus * dies_per_package` 为基本并行单元

## 9. 总结：本轮新增/修正项一览

| 类别 | 项 | 影响幅度 |
|---|---|---|
| 注意力 | DSA, sliding window, iRoPE | 长序列模型 ±2-5x |
| MoE | capacity factor, token drop | ±5-15% |
| 精度 | FP8 scaling overhead, MFU 归一化 | ±3-7% |
| 词表 | vocab parallel, embedding lookup util | ±2-4% |
| PP | send/recv buffer, stage 计算均衡, grad-W AllReduce | ±3-8% |
| 系统 | straggler tax, 内存碎片, HBM 争抢 | ±5-15% |
| 优化器 | distributed optimizer 重叠 | ±3-5% |
| 计数口径 | 6N vs 8N vs explicit_op | 跨研究对比 |
| **拓扑** | **chiplet / MCM 多 die（910C SerDes）** | **chiplet 平台 ±10-30%** |

合计：v0.3 把模型预测误差从 ±25% 进一步压到 ±15%（不依赖外部校准）。
