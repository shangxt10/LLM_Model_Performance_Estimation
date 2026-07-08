# 并行策略映射模块详细设计

## 1. 并行策略配置

```python
{
    "dp": int,             # 数据并行度
    "tp": int,             # 张量并行度
    "pp": int,             # 流水线并行度
    "ep": int | None,      # 专家并行度（MoE 专用）
    "sp": bool,            # 序列并行（必须基于 TP，sp 实际是 TP 沿 seq 维的扩展）
    "cp": int,             # 上下文并行度（长序列拆 seq 维），默认 1
    "pp_schedule": str,    # "gpipe" | "1f1b" | "interleaved_1f1b" | "zb1p" | "zb2p" | "dualpipe"
    "num_chunks": int,     # interleaved chunk 数
    "zero_stage": int,     # 0 / 1 / 2 / 3
    "recompute": str,      # "none" | "selective" | "full" | "fine_grained"
    "amp_dtype": str,      # "fp8" | "bf16" | "fp16" | "fp32"
}
```

总 GPU 数：`dp * tp * pp * cp`，且 `dp % ep == 0`（EP 是 DP 维内的二次切分）。

---

## 2. TP / SP / CP 切分规则

### 2.1 TP 上限修正
```
tp ≤ num_kv_heads          # 而非 num_attention_heads
                           # GQA/MHA 都按 KV 头限制；超过则需复制 KV，得不偿失
```
对 MLA：`tp ≤ num_heads`，且 `q_lora_rank` / `kv_lora_rank` 不切分（保持低秩瓶颈完整）。

### 2.2 标准 TP 列/行切分
- 列切分：`W: [d, d_out/tp]`，输出在最后维切片，需 AllGather 或保持切分
- 行切分：`W: [d/tp, d_out]`，输出需 AllReduce 求和

Transformer 块：QKV 列切分 → FA（head 维 TP）→ Out 行切分（AllReduce）；FFN_up 列切分 → SwiGLU → FFN_down 行切分（AllReduce）。

### 2.3 序列并行 SP（必开，配合 TP）
- TP 切的是隐藏维，**RMSNorm / Dropout / Residual 在隐藏维不可切分** → 这些层激活需要全量持有
- SP 沿 seq 维切分：`activation: [B, S/tp, d]`
- 在 TP-region 入口加 AllGather(seq)，出口加 ReduceScatter(seq)
- 通信量与原 AllReduce 等价但**激活显存降为 1/tp**，长序列下必开

```
SP 激活显存系数 = 1/tp        (相比仅 TP 的 ×1)
SP 通信量 = TP-AllReduce 通信量    (二者等价，AllGather + ReduceScatter = AllReduce)
```

### 2.4 上下文并行 CP（长序列）
当 `S` 极长（≥ 32k）时，单卡注意力计算/激活均无法承受。CP 沿 seq 维切到不同 GPU，attention 内部用 Ring-Attention 跨 CP 组通信。
```
每卡 attention FLOPs = 总 FLOPs / cp
每 step Ring P2P 通信量 = (cp - 1) * (B * S/cp * d) * dtype_size
```
约束：`cp` 与 `tp` 正交，可同时启用；`cp * tp ≤ num_heads`（head 维总切分上限）。

---

## 3. 显存模型（修正与补全）

### 3.1 单卡总显存
```
mem_total = mem_param + mem_grad + mem_optim + mem_master
          + mem_act + mem_comm_buf + mem_kv_cache_train_aux
```

### 3.2 参数 / 梯度 / 优化器状态

设 `P` 为模型总参数数，记 `shard(zero)` 为 ZeRO 切分系数：

| ZeRO | 参数 shard | 梯度 shard | 优化器状态 shard | master weight shard |
|---|---|---|---|---|
| 0 | `P/(tp*ep)` | `P/(tp*ep)` | `P/(tp*ep)` | `P/(tp*ep)` |
| 1 | `P/(tp*ep)` | `P/(tp*ep)` | `P/(dp*tp*ep)` | `P/(dp*tp*ep)` |
| 2 | `P/(tp*ep)` | `P/(dp*tp*ep)` | `P/(dp*tp*ep)` | `P/(dp*tp*ep)` |
| 3 | `P/(dp*tp*ep)` | `P/(dp*tp*ep)` | `P/(dp*tp*ep)` | `P/(dp*tp*ep)` |

字节占用（混合精度 BF16 计算 + FP32 master）：
```
mem_param  = shard_param  * 2          # BF16
mem_grad   = shard_grad   * 2          # BF16 (或 FP32 累积)
mem_optim  = shard_optim  * 8          # m, v 各 FP32
mem_master = shard_master * 4          # FP32 master copy（旧文档遗漏！）
```
PP 不再二次切分参数（PP 是按 layer 切，已体现在 `P` 按 stage 缩减）：
```
P_per_stage = P_per_layer * (num_layers / pp) + embedding_share
```

### 3.3 PP Stage 不均衡（显存 + 计算）

#### 显存不均衡
第 0 stage 多 input embedding，最后一个 stage 多 lm_head（除非 tie_word_embeddings=True 且首尾在同一 stage）：
```
extra_first  = vocab_size * d * 2 bytes
extra_last   = vocab_size * d * 2 bytes
```

#### 计算不均衡（v0.3 新增）
- Stage 0：embedding lookup FLOPs 几乎为 0，但访存大；纯算第 1 层 transformer
- Stage last：含 lm_head FLOPs `2·B·S·d·V`，约等于一层完整 transformer 的 30-100%

按 `layers/pp` 平均切，最后一个 stage 慢 10-30%，整条流水气泡放大。

**对策**：stage 边界自动均衡器
```
target = total_compute / pp
逐 stage 累加 layer.flops，超过 target 即切边界
首尾 stage 为补偿 embedding/lm_head 各少分 0.3-1 层（视 V/d 比例）
```
parallel_mapper 在 PP 阶段划分时调用此均衡器。

### 3.4 激活显存（关键修正）

**旧公式 `每层激活 * (层数/pp) * num_microbatches` 仅对 GPipe 成立**。

```
峰值 in-flight microbatch 数 = {
    GPipe:           num_microbatches
    1F1B:            min(pp, num_microbatches)
    Interleaved:     min(pp * num_chunks, num_microbatches) / num_chunks   # 实际更复杂，简化按 pp
    ZB-1P / ZB-2P:   ≈ pp
    DualPipe:        2 * pp                                                 # 双向流水代价
}

mem_act_per_stage = act_per_layer_per_microbatch
                  * layers_per_stage
                  * recompute_factor
                  * inflight_mb
                  / (tp * sp_factor * cp)

sp_factor = tp if SP enabled else 1
```

`act_per_layer_per_microbatch` 单层激活字节数（BF16）：
```
≈ B * S * d * (10 + 24/tp)  bytes        # Megatron 公式经典估算
                                          # 含 LayerNorm input、QKV input、attention probs、FFN input 等
```

`recompute_factor`：
| 模式 | recompute_factor | 反向额外 FLOPs |
|---|---|---|
| none | 1.00 | +0 |
| selective（仅 attention） | 0.30 | +0.10 × fwd |
| full | 0.05 | +1.00 × fwd |
| fine_grained（指定层） | 由用户指定 | 按比例 |

### 3.5 通信缓存
```
mem_comm_buf = max(allreduce_msg, alltoall_msg, p2p_msg) * 2     # 双 buffer
```
通常 1–4 GB，固定预留。

### 3.5b PP Send/Recv 双缓冲（v0.3 修正）
中间 PP stage 同时持有上行/下行缓冲：
```
mem_pp_buf = 2 * micro_batch * seq_len * hidden * dtype_size      # 双缓冲
            * (1 if stage in {first, last} else 2)               # 中间 stage ×2
```
对 PP=8、seq=8k、hidden=7168、bf16 的中间 stage：`2 * 1 * 8192 * 7168 * 2 * 2 ≈ 470 MB`。

### 3.5c PyTorch 缓存分配器碎片
现实中 reserved memory > allocated memory，碎片化损失：
```
fragmentation_factor = 1.07     # 默认 7% 损失
mem_total_with_frag  = mem_total * fragmentation_factor
```
长 seq + 频繁 microbatch 切换场景可达 1.10-1.15。

### 3.6 Vocabulary Parallelism（vocab TP）

LM head 形状为 `[hidden, vocab]`，vocab 大（DeepSeek 129280、Kimi 163840）时单卡 OOM 风险高。TP 必须沿 vocab 维切分：
```
W_lm: [d, V/tp]
单卡权重 = d * V / tp                       # 节省 (tp-1)/tp
loss 计算需 2 次小 AllReduce(max + sumexp)，通信量约 B*S*tp，几乎可忽略
```
开关：`vocab_parallel: bool`（默认 True 当 `tp > 1 and vocab > 32k`）。

---

## 4. 显存校验与降级规则

```
threshold_safe   = 0.85 * gpu_mem_capacity
threshold_swap   = 0.95 * gpu_mem_capacity      # 略调整：0.98 太接近 OOM
threshold_oom    = 1.00 * gpu_mem_capacity
```

| 区间 | 处理 |
|---|---|
| `mem_total ≤ threshold_safe` | 无损，正常仿真 |
| `safe < mem_total ≤ swap` | activation offload 启用，反向触发 PCIe swap，按 `mem_bw_swap = pcie_bw * 0.6` 折算访存时间 |
| `mem_total > threshold_oom` | 策略不合法，过滤 |

> 旧文档把 swap 直接当 PCIe (32 GB/s) 替代 HBM，过激；现实是 DeepSpeed offload 走异步 prefetch，effective bandwidth 折损约 40-60%。

---

## 5. 拓扑感知最优策略搜索

### 5.1 目标 / 约束
| 目标（可选其一） | 约束 |
|---|---|
| max throughput / MFU | 总 GPU ≤ N |
| min cost (GPU-hour) | 显存不 OOM |
| min latency / iter | min MFU 阈值 |
|  | `dp % ep == 0` |
|  | `tp ≤ num_kv_heads` (MLA 时为 num_heads) |
|  | `pp ≤ num_layers / 2`（每 stage ≥ 2 层） |

### 5.2 拓扑感知剪枝（替代暴力）

旧设计枚举 `dp×tp×pp×ep×schedule×zero×recompute`，对 1024 GPU 量级搜索空间 > 10⁵。改为**层级剪枝**，从最内层资源向外逐级分配高频通信：

1. **TP 优先压到 intra_package**（chiplet 内）：`tp ∈ {1, dies_per_package}` 是最快的选择。910C 上 `tp=2` 落在同封装两个 die 之间。
2. **TP 第二选：intra_node（封装到封装）**：`tp ≤ gpus_per_node × dies_per_package`，但要付封装到封装链路代价。
3. **EP 优先在节点内 / 超节点域内**：`ep ≤ superpod_size`。
4. **PP 跨节点**：PP 通信只是 P2P send/recv，跨节点最便宜。
5. **DP 最外层**：跨整个集群，AllReduce 用 SHARP/NVLS 加速。

剪枝后枚举顺序：
```
total_dies = total_gpus * dies_per_package

for tp in valid_factors(total_dies) ∩ [1, num_kv_heads]:
    tp_zone = classify_zone(tp, dies_per_package, gpus_per_node, superpod_size)
    # tp_zone ∈ {intra_package, intra_node, intra_superpod, inter_node}
    if tp_zone == "inter_node": skip   # TP 永不出节点

  for ep in valid_factors(total_dies / tp) ∩ [1, num_routed_experts]:
    for pp in valid_factors(num_nodes) ∩ [1, num_layers/2]:
      dp = total_dies / (tp * pp * ep)
      for schedule, zero, recompute in small_grid:
          evaluate(...)
```

经验上空间从 10⁵ → 10² 量级。chiplet 平台（910C）上多一层选择空间：`tp=2` 走 intra_package 还是 intra_node 由 200 GB/s SerDes vs 灵衢 1.0 实测带宽决定，仿真器自动比较。

### 5.3 输出
返回 Top-N 合法策略，每条带 `(MFU, throughput, mem_per_gpu, iter_time, bottleneck_label, confidence_interval)`。

---

## 6. 与配置层的契约
所有参数从 `model_config + cluster_config + parallel_config` 决定，不允许仿真器内部硬编码。
非法策略由本模块在仿真前过滤，仿真引擎只接受已校验过的策略。
