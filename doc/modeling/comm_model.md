# 通信建模模块详细设计

## 0. 输出契约
对每个集合通信原语返回 `(t_comm, bytes_per_link, num_steps)`，其中 `t_comm` 已含算法与拓扑差异。所有公式都假设 **bandwidth = 单卡可用单向带宽**（双向链路按方向折半），**latency = 端到端 half-RTT**。

---

## 1. 通信层次默认参数

通信层次从最内到最外四层：**intra_package → intra_node → intra_superpod → inter_node**

| 层次 | 链路 | 单向带宽 | 延迟 | 适用 |
|---|---|---|---|---|
| intra_package | Ascend 910C SerDes | 200 GB/s | ~0.5 µs | chiplet 双 die 间 |
| intra_package | （未来 GB300 多 die） | TBD | — | NVIDIA 多 die 封装 |
| intra_node | NVLink 4 (H100 SXM5) | 450 GB/s | 1.5 µs | 节点内卡间 |
| intra_node | NVLink 5 (B200 NVL72) | 900 GB/s | 1.0 µs | NVL72 域内 |
| intra_node | 灵衢 1.0 (Ascend A3 / 910C 跨封装) | ~40-400 GB/s | 3.0 µs | 节点内 |
| intra_node | 灵衢 2.0 (Ascend 950DT) | 2.0 TB/s | 2.1 µs | 超节点内卡间 |
| intra_node | PCIe 5.0 x16 | 32 GB/s | 5 µs | host-device / 跨域 |
| inter_node | InfiniBand NDR (400G) | 50 GB/s | 5 µs | 节点间 |
| inter_node | RoCEv2 (200G) | 25 GB/s | 8 µs | 节点间 |

### 1.1 intra_package（chiplet 内）通信特征
- 出现在 `cluster_config.gpu_specs.dies_per_package > 1` 时
- 公式与 §2 一致，但用 `intra_package_link.{bandwidth, latency}`
- 调度器把同封装内 die 当成 "最近的两张卡"，TP=2 应优先压到这一层
- chiplet 链路通常**不支持** in-network reduce，只能走 ring/p2p

---

## 2. 点到点通信
```
t_p2p = α + M / B_eff
B_eff = bandwidth * eff_msg(M)
eff_msg(M) = M / (M + M_overhead)   # 默认 M_overhead = 64 KB
```
小消息 (<64 KB) 实际带宽显著低于峰值，必须按 `eff_msg` 折扣。

---

## 3. NIC 共享与并发竞争

> 旧文档默认每卡独占带宽，与现实严重不符。

```
B_per_gpu = total_link_bw / max(1, gpus_sharing_link / num_links)
```
- H100 8 卡服务器：8 GPU 共享 8 张 IB NDR ≈ 1:1，无竞争
- 昇腾 A3 8 卡：节点内 8 卡共享 N 条灵衢上行，需查 `cluster_config.uplinks_per_node`
- 多组并发通信（如 DP-AllReduce + EP-All-to-All 同时进行）：可用带宽除以并发组数（最坏情况），由仿真器动态决定

---

## 4. 集合通信公式

设参与者数 `n`，消息大小 `M`，链路 `(α, B)`。

### 4.1 Ring AllReduce（修正后）
```
t_ring_ar = 2 * (n-1)/n * M/B + 2 * (n-1) * α
         ≈ 2*M/B  + 2*(n-1)*α   (n 大时)
```
> 旧公式漏掉 `(n-1)/n` 修正因子，会高估带宽项 ~12% (n=8)。

### 4.2 Recursive Halving-Doubling AllReduce（NCCL 默认 small msg）
```
t_rhd_ar = 2 * log2(n) * α + 2 * (n-1)/n * M/B
```

### 4.3 Double Binary Tree AllReduce（NCCL 大集群默认）
```
t_dbt_ar = 2 * log2(n) * α + 2 * M/B
```

### 4.4 NVLS / SHARP In-network AllReduce
```
t_nvls_ar = α_switch + M/(B * (n-1)/n)
         ≈ M/B  (n 大时，单趟即可)
```
- 适用 NVSwitch + NVLink Sharp（H100 NVL72）、灵衢 SHARP-like
- 触发条件：cluster_config 标识 `inter_node_connect ∈ {nvlink_switch, unifiedbus_v2}` 且 `M ≥ 4 MB`

### 4.5 算法选择（NCCL 2.24+ 风格的动态选择）

NCCL 2.24+ 已经放弃固定阈值表，运行时按 `(α_algo, β_algo, n_ranks)` 二维空间挑算法。我们的仿真器对齐这个行为：
```
algo = argmin_{a in valid_algos(n)} t_a(M, n)
```
不再用阈值表硬编码——直接对四个候选公式取最小。`valid_algos` 由拓扑决定：
- nvls 仅在 NVSwitch / 灵衢 SHARP 域且 M ≥ 4 MB 时可用
- nvls_tree 仅在 multi-NVL-domain 时
- ring/rhd/dbt 总是可用

默认锚点参数（可被 calibration 覆写）：
| 链路 | 算法 | α (µs) | β (GB/s) | 备注 |
|---|---|---|---|---|
| NVLink 4 (H100) | ring | 1.5 | 380 | per pair |
| NVLink 4 (H100) | tree | 1.8 | 320 |  |
| NVLink 4 (H100) | nvls | 2.0 | 700 | M ≥ 4MB |
| NVLink 5 (B200) | ring | 1.0 | 760 |  |
| NVLink 5 (B200) | nvls | 1.5 | 1500 |  |
| 灵衢 2.0 | ring | 2.1 | 1800 |  |
| 灵衢 2.0 | nvls (SHARP-like) | 2.5 | 3500 |  |
| IB NDR | ring | 5.0 | 45 |  |
| IB NDR | dbt | 6.0 | 50 | 跨节点优势 |

### 4.6 AllGather / ReduceScatter
```
t_allgather    = (n-1)/n * M/B + (n-1) * α
t_reducescatter = (n-1)/n * M/B + (n-1) * α
```
> AllReduce = ReduceScatter + AllGather，故 `t_ar = 2 × t_rs`。

### 4.7 Broadcast
```
t_bcast_pipeline = (M/B) + (log2(n) + n - 1) * α     # NCCL pipeline tree
```

---

## 5. All-to-All（MoE / EP 关键）

### 5.1 朴素 a2a
```
t_a2a = (n-1) * (α + M/(n*B))
     ≈ M/B + (n-1)*α        (n 大时)
```

### 5.2 容量因子 + 不均衡惩罚（MoE 路由热点）
现实 MoE 训练用 **capacity factor** 控制 token 在 a2a 中的传输量：
```
capacity_per_expert = ceil(top_k * tokens_per_dp_batch / num_routed_experts) * capacity_factor
M_a2a = capacity_per_expert * num_routed_experts * d * dtype_size  # 含 padding
```
default `capacity_factor = 1.25`（Switch Transformer 行业默认）。

不均衡情况下 a2a 通信量稳定（按 capacity 算），但**计算端**有 token drop / padding 损失：
```
expected_drop_ratio = max(0, 1 - capacity_factor / load_balance_skew)
effective_compute   = ideal_compute * (1 - drop_ratio)
```

`load_balance_skew` 取自 model_config 的 `balancing_strategy`：
| 策略 | 默认 LBF | skew |
|---|---|---|
| aux_loss (Switch / classic) | 0.85 | 1.18 |
| **noaux_tc (DeepSeek V3 aux-free)** | **0.95** | **1.05** |
| expert_choice (Google) | 1.00 | 1.00 |

### 5.3 分层 a2a（节点内 a2a → 节点间 a2a）
当 EP 跨节点时 NCCL 自动分层，节点内走 NVLink、节点间走 IB：
```
t_a2a_hier = max( t_a2a_intra, t_a2a_inter * inter_nodes/total_nodes )
```

---

## 6. 流水线并行气泡建模

设 `pp = 流水阶段数`, `m = microbatch 数`, `t_f, t_b` = 单 microbatch 前/后向耗时。

### 6.1 GPipe
```
T_total = (m + pp - 1) * (t_f + t_b)
bubble_ratio = (pp - 1) / (m + pp - 1)
```

### 6.2 1F1B
```
T_total = (m + pp - 1) * (t_f + t_b)        # 总耗时同 GPipe
peak_activation_microbatches = pp           # 显存峰值仅 pp 个 microbatch（关键改进）
```

### 6.3 Interleaved 1F1B（chunks = v）
```
bubble_time = (pp - 1)/v * (t_f + t_b)
```
代价：通信次数 ×v。

### 6.4 Zero-Bubble PP（ZB-1P / ZB-2P）
将后向拆为 `B_input_grad` 和 `B_weight_grad`，利用 weight grad 可异步：
```
ZB-1P: bubble ≈ (pp - 1) * α_pp     # 仅剩通信延迟项
ZB-2P: bubble ≈ 0                    # 理论零气泡，要求 t_b_w ≈ t_b_x
```
约束：需要 `m ≥ pp`；显存峰值与 1F1B 相当。

### 6.5 DualPipe（DeepSeek V3 实际所用）
双向流水：从两端同时灌入 microbatch，前向/后向流方向相反，把通信完全藏到对端计算里。
```
bubble_time ≈ (pp/2 - 1) * (t_f + t_b) / m    # 气泡减半
显存代价: ×2（同时持有两条流水的激活）
通信代价: 每 stage 多一组 P2P send/recv
```
仿真器需要按 `schedule ∈ {gpipe, 1f1b, interleaved, zb1p, zb2p, dualpipe}` 选公式。

### 6.5b PP Send/Recv 缓冲与有效带宽
跨 stage 的 P2P 传输：
```
pp_p2p_payload  = micro_batch * seq_len * hidden * dtype_size       # 单消息体积
pp_p2p_bw_eff   = link_bw * 0.85                                     # NCCL P2P 实测利用率
double_buffer_mem = 2 * pp_p2p_payload                              # 双缓冲，每 stage 各一份
```
显存模型必须把 `double_buffer_mem` 计入（v0.2 漏掉），中间 stage 各 ×2。

### 6.6 跨节点延迟增量
```
inter_pp_extra = (pp - 1) * α_inter_node
```
- 仅当 PP 阶段跨节点时叠加
- 超节点 (logical_as_single=True) 仍要算这项，因为灵衢 µs 级延迟 ×PP 阶段数仍可累计百微秒

---

## 7. 通信-计算重叠模型（v2：从调度涌现、几何反推）

**v2 不乘 hide-ratio 系数。** comm 与 compute 落在 DAG 的不同 stream 上，事件驱动调度
按数据依赖 + 资源可用性并发执行——重叠是**调度的自然结果**，不是输入参数。单条 collective
的实际重叠在仿真**之后**从 timeline 几何反推
（[models/comm_breakdown.py](../../llmperf/models/comm_breakdown.py)）：
```
span     = comm.end − comm.start                  # 该 comm 的墙钟跨度
exposed  = span 中未被任何 compute 区间覆盖的部分   # 几何差集 comm ∖ ∪compute
overlap_factor = 1 − exposed / span ∈ [0, 1]      # 实际被 compute 盖住的比例（输出，非输入）
```

顶层 `exposed_comm_time` 同口径（所有 comm 区间几何减去 compute 覆盖，版本无关）。
**v2 没有 per-comm 的 hide-ratio 标量。**

> **历史**：v1 解析模型曾按场景乘一个 `eff_overlap` 系数
> （`t_actual = t_serial − eff_overlap × min(t_compute, t_comm)`，系数 calibration 拟合、每条边查表），
> 已于 Phase 2 随 `core/simulator.py` 删除。下表数字现仅作**各 collective「重叠潜力」的物理直觉**
> （解释"为什么某类通信容易/难被藏"），**不再是被乘的系数**：

| collective | 重叠潜力 | 物理原因 |
|---|---|---|
| Backward + DP-AllReduce | 高（~0.85） | bwd 期间 grad 持续累积，async + bucketing 给足并发窗口 |
| **TP-AllReduce fwd** | **极低（~0.10）** | critical path 强依赖——下个 norm 必须等 AR 完成 |
| **TP-AllReduce bwd** | **低（~0.20）** | grad-W 与 grad-X 可并发，略好于 fwd |
| EP All-to-All + 共享专家 | 高（~0.80） | DualPipe + shared expert 给并发（DeepSeek paper §3.4） |
| PP P2P + 计算 | 极高（~0.95） | 跨 stage 消息小、独立 NIC，几乎完全藏 |
| ZeRO-3 AG/RS（superpod 内） | 中-高（0.50–0.85） | layer prefetch budget 充足时上限高 |
| ZeRO-3 AG/RS（跨 superpod / IB） | 受限（≤0.40） | 慢链路上 chunked AG 仍暴露 |

v2 里这些潜力**间接**体现为调度结果：把 comm 排到能与之并发的 compute 旁边的 stream——
TP-AR fwd 卡 critical path、几乎无可并发 compute，自然反推出低 `overlap_factor`；
PP P2P 与下游 stage compute 天然错开，自然高。

---

## 8. 双层效率折扣的口径

通信时间最终公式有 **三层** efficiency 因子，必须分清楚以免重复打折：

```
t_collective = algorithmic_formula(n, M, α, β_eff) / comm_algo_efficiency
β_eff        = β_nominal × bw_utilization(tier, M)
bw_utilization(tier, M) = tier.bw_utilization × _message_size_factor(M)
```

| 层级 | 字段 / 函数 | 物理含义 | 典型值 |
|---|---|---|---|
| **(a) BW utilization (steady-state)** | `TopologyTier.bw_utilization` | nominal → achievable peak（协议头、流控、ECC） | NVLink 0.80 / UB 0.65 / RoCE 0.70 |
| **(b) Message-size factor** | `_message_size_factor(M)` | 小消息延迟约束 → 等效 BW 下降 | 0.33 (≤100KB) → 1.0 (≥100MB) |
| **(c) Algorithm-library efficiency** | `ClusterConfig.comm_algo_efficiency` | 算法实现成熟度（HCCL 比 NCCL 落后多少） | NCCL 1.00 / HCCL 0.80 |

**不要重复打折**：以上三层互相**正交**——
- (a) 是硬件链路稳态可达带宽（跟消息无关）；
- (b) 是消息大小相关的有效带宽降权（跟算法无关，跟硬件无关）；
- (c) 是算法库实现质量（跟硬件、消息大小都无关）。

仿真器实现位置：
- (a) 在 `TopologyTier.effective_bandwidth` property 里（`bandwidth × bw_utilization`）；
- (b) 在 `comm_model._bw_term()` 里通过 `_message_size_factor(M)` 应用；
- (c) 在 `comm_model.estimate()` 末尾 `t = t / efficiency` 应用。

如果未来想加 (d) congestion / 并发竞争因子（多 collective 同时跑），需保证它跟 (a)(b)(c) 也正交，建议放在 simulator 调度阶段而不是 comm_model 内部。
