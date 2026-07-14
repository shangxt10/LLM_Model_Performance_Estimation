# Ascend 970DT / 8192 集群设计指导汇总报告

生成日期：2026-07-12  
主分析口径：DeepSeekV4 / X-20T Paper 训练，序列长度以 16K 为主，兼看 4K、32K、128K 与 BF16 fallback 压力。

## 1. 结论摘要

基于当前已有仿真，Ascend 970DT 单芯片和 8192 集群的主要矛盾不是 HBM 容量，也不是 HBM 带宽，而是通信与并行调度，尤其是 MoE EP all-to-all、SP/CP 长序列通信、PP 跨域通信和跨 SuperPod collective。

对 970DT 芯片：

- 需要扩充：片间通信注入能力、A2A/collective offload、低延迟同步路径、网络协议/调度协同。
- 可降低：Paper 训练目标下 HBM 容量可从 288GB 降到 128-144GB 档；HBM 带宽可从 14.4TB/s 降到约 7-8TB/s 档；继续单纯堆 FP4/Cube 峰值的优先级低于增强互联。
- 不建议过度降低：若必须兼容 BF16 fallback、非 Paper 训练、消融或更保守重计算策略，HBM 容量应保留 224-256GB 以上。

对 8192 集群：

- 需要扩充：跨 SuperPod 带宽、EP all-to-all 网络层级、SP/CP 长序列通信效率、topology-aware rank placement。
- 可降低或暂停堆叠：在网络不升级的前提下，继续扩大集群规模、继续堆总 HBM 容量和单芯片算力的收益有限。
- 当前 50GB/s inter_superpod 是 128K 和大规模 EP 场景的核心短板。

对 V1-V6 趋势：

- V1/V4/V5/V6 是效率主线，16K Paper 下 HBM 峰值约 70-71GB，native MFU 约 30.7%。
- V2/V3 不是可忽略变体，而是设计余量约束。16K Paper 下 V2/V3 HBM 峰值约 85.7GB；V3 通信占比约 50.9%，是通信压力最大样本。
- KV Mirror v5/v6 对训练整体收益有限。它节省的是 KV/cache-like 或 attention/KV 状态上界，但当前瓶颈仍在 MoE/EP 通信，不在 KV/indexer 侧。

## 2. 数据与图表来源

本报告汇总以下已有产物：

- 4K Paper 仿真：`ascend970dt_deepseekv4_x20t_paper_simulation.csv`
- 4K BF16 仿真：`ascend970dt_deepseekv4_x20t_bf16_simulation.csv`
- 4K-128K Paper/BF16 长序列仿真：`ascend970dt_deepseekv4_x20t_longseq_simulation.csv`
- BF16 长序列策略重扫：`ascend970dt_longseq_resweep_winners.csv`
- 对应报告：
  - `ascend970dt_deepseekv4_x20t_paper_report.md`
  - `ascend970dt_deepseekv4_x20t_bf16_report.md`
  - `ascend970dt_deepseekv4_x20t_longseq_report.md`
  - `ascend970dt_longseq_resweep_report.md`

已有图表汇总如下。

### 4K Paper 模型图表

![Paper metrics](ascend970dt_deepseekv4_x20t_paper_metrics.png)

![Paper latency breakdown](ascend970dt_deepseekv4_x20t_paper_latency_breakdown.png)

![Paper busy share](ascend970dt_deepseekv4_x20t_paper_busy_share.png)

![Paper memory](ascend970dt_deepseekv4_x20t_paper_memory.png)

### 4K BF16 模型图表

![BF16 metrics](ascend970dt_deepseekv4_x20t_bf16_metrics.png)

![BF16 latency breakdown](ascend970dt_deepseekv4_x20t_bf16_latency_breakdown.png)

![BF16 busy share](ascend970dt_deepseekv4_x20t_bf16_busy_share.png)

![BF16 memory](ascend970dt_deepseekv4_x20t_bf16_memory.png)

### 长序列图表

![Paper long sequence iter](ascend970dt_longseq_paper_iter.png)

![Paper long sequence MFU](ascend970dt_longseq_paper_mfu.png)

![Paper long sequence memory](ascend970dt_longseq_paper_memory.png)

![BF16 long sequence iter](ascend970dt_longseq_bf16_iter.png)

![BF16 long sequence MFU](ascend970dt_longseq_bf16_mfu.png)

![BF16 long sequence memory](ascend970dt_longseq_bf16_memory.png)

![KV mirror](ascend970dt_longseq_kv_mirror.png)

## 3. Paper 16K 主口径结果

16K 是本报告主判断口径。当前 Paper 模型在 970DT_8192 上的关键数据如下。

| 模型 | iter ms | native MFU | MBU | HBM 峰值 | 计算忙碌 | 通信忙碌 | 策略摘要 |
|---|---:|---:|---:|---:|---:|---:|---|
| DeepSeekV4-Pro-Paper | 20,078.8 | 6.56% | 5.69% | 24.5GB | 17.2% | 82.8% | PP=8, SP=4, EP=128, zero=1, sublayer |
| X-20T-v1-Paper | 25,277.4 | 30.72% | 21.35% | 70.6GB | 56.6% | 43.4% | PP=8, SP=4, EP=256, zero=1, sublayer |
| X-20T-v2-Paper | 21,583.0 | 29.45% | 23.53% | 85.7GB | 55.2% | 44.8% | PP=8, SP=4, EP=256, zero=1, sublayer |
| X-20T-v3-Paper | 89,399.4 | 27.68% | 21.71% | 85.7GB | 49.1% | 50.9% | PP=8, SP=4, EP=256, zero=1, sublayer |
| X-20T-v4-Paper | 25,277.4 | 30.72% | 21.35% | 70.9GB | 56.6% | 43.4% | PP=8, SP=4, EP=256, zero=1, sublayer |
| X-20T-v5-Paper | 25,220.4 | 30.72% | 21.32% | 70.6GB | 56.6% | 43.4% | PP=8, SP=4, EP=256, zero=1, sublayer |
| X-20T-v6-Paper | 25,186.3 | 30.72% | 21.30% | 70.6GB | 56.6% | 43.4% | PP=8, SP=4, EP=256, zero=1, sublayer |

### 3.1 逻辑推导

1. HBM 容量没有被打满。  
   970DT 当前配置为 288GB。Paper 16K 下，X-20T 主流变体峰值约 70-71GB，V2/V3 压力变体约 85.7GB。即使按照 V2/V3 加 30% 工程余量，也约为 111GB。

2. HBM 带宽没有被打满。  
   Paper 16K 下 MBU 约 21%-24%，平均约 19.5%。这说明 14.4TB/s 对 Paper 16K 训练是富余资源。

3. 通信已经是主约束。  
   X-20T 主流变体通信忙碌约 43%，V3 高激活版本约 51%，Pro 约 83%。通信比例高于 HBM 带宽压力，也高于容量压力。

4. V2/V3 决定工程余量。  
   如果只看 V1/V5/V6，会得出 96GB 级 HBM 也许够用的结论；但 V2/V3 把峰值推到 85.7GB，因此合理下限应提高到 128GB 档。

## 4. Paper 128K 长序列压力

128K 用于观察未来长上下文扩展，不作为主容量设计点，但用于验证趋势。

| 模型 | iter ms | native MFU | MBU | HBM 峰值 | 通信忙碌 | 策略摘要 |
|---|---:|---:|---:|---:|---:|---|
| DeepSeekV4-Pro-Paper | 104,802.8 | 11.38% | 8.65% | 32.4GB | 70.4% | PP=8, SP=32, EP=32 |
| X-20T-v1-Paper | 457,347.9 | 1.76% | 1.23% | 111.4GB | 87.5% | PP=8, SP=32, EP=32 |
| X-20T-v2-Paper | 405,037.8 | 1.66% | 1.32% | 111.0GB | 88.9% | PP=8, SP=32, EP=32 |
| X-20T-v3-Paper | 2,053,063.4 | 1.22% | 0.96% | 111.1GB | 88.9% | PP=8, SP=32, EP=32 |
| X-20T-v4-Paper | 457,347.9 | 1.76% | 1.23% | 111.7GB | 87.5% | PP=8, SP=32, EP=32 |
| X-20T-v5-Paper | 456,656.8 | 1.76% | 1.23% | 111.4GB | 87.6% | PP=8, SP=32, EP=32 |
| X-20T-v6-Paper | 456,242.4 | 1.75% | 1.23% | 111.4GB | 87.6% | PP=8, SP=32, EP=32 |

### 4.1 逻辑推导

128K 时 HBM 峰值只升到约 111-112GB，但通信忙碌升到 87%-89%，MFU 明显下降。这说明长序列不是优先把 HBM 容量和 HBM 带宽打爆，而是先把 SP/CP 通信、EP 并行粒度和跨域 collective 拖成瓶颈。

因此，面向 128K 的设计优先级仍是互联与并行调度，而不是把 HBM 容量继续堆到 288GB。

## 5. BF16 fallback 压力：作为保守边界

BF16 不是本报告主目标，但它决定是否能把硬件做成 Paper-only 专用芯片。

16K BF16 策略重扫 winner：

| 模型 | iter ms | MFU BF16 | MBU | HBM 峰值 | 计算忙碌 | 通信忙碌 | 策略摘要 |
|---|---:|---:|---:|---:|---:|---:|---|
| DeepSeekV4-Pro-BF16 | 2,989.2 | 44.18% | 13.43% | 284.2GB | 47.2% | 52.8% | PP=1, SP=1, EP=128, zero=1 |
| X-20T-v1-BF16 | 49,282.0 | 32.89% | 8.66% | 185.7GB | 35.7% | 64.3% | PP=4, SP=4, EP=512, zero=1 |
| X-20T-v2-BF16 | 43,742.0 | 30.24% | 9.06% | 218.0GB | 34.0% | 66.0% | PP=4, SP=4, EP=512, zero=1 |
| X-20T-v3-BF16 | 217,049.3 | 23.60% | 7.38% | 218.0GB | 29.0% | 71.0% | PP=4, SP=4, EP=512, zero=1 |
| X-20T-v4-BF16 | 49,282.0 | 32.89% | 8.66% | 186.8GB | 35.7% | 64.3% | PP=4, SP=4, EP=512, zero=1 |
| X-20T-v5-BF16 | 49,246.9 | 32.84% | 8.62% | 185.7GB | 35.6% | 64.4% | PP=4, SP=4, EP=512, zero=1 |
| X-20T-v6-BF16 | 49,244.9 | 32.79% | 8.60% | 185.7GB | 35.6% | 64.4% | PP=4, SP=4, EP=512, zero=1 |

### 5.1 逻辑推导

如果芯片必须支持 BF16 fallback，128GB HBM 不够。BF16 16K 中 Pro 可到 284GB，X-20T v2/v3 可到 218GB。因此：

- Paper-only 产品：128-144GB 可以成立。
- Paper + BF16 fallback 产品：建议 256GB 起步，保守保留 288GB。
- 如果未来训练都转向 FP4/FP8 Paper 路径，则 288GB 显得冗余。

## 6. V1-V6 趋势分析

### 6.1 V1：基准 X-20T

16K Paper 下 HBM 约 70.6GB，native MFU 约 30.7%，通信约 43.4%。这是主流效率参照。

### 6.2 V2：超稀疏

V2 的 active/计算形态更轻，但 HBM 峰值上升到 85.7GB，MBU 也上升到 23.5%。这说明超稀疏不是单纯减负，它会带来状态、索引、调度或稀疏结构相关开销。V2 是 HBM 容量/带宽余量的重要约束。

### 6.3 V3：高激活

V3 16K Paper 下通信忙碌约 50.9%，iter 约为 V1 的 3.5 倍，是网络和 EP/A2A 压力样本。V3 强化了一个结论：未来模型变体如果提高激活专家数或 token routing 压力，互联会比 HBM 更先成为瓶颈。

### 6.4 V4：Engram

V4 相比 V1 主要增加持久状态，16K Paper 下 HBM 只从 70.6GB 到 70.9GB，性能几乎不变。说明当前 Engram 建模下，它不是芯片容量主导项。

### 6.5 V5/V6：KV Mirror

V5/V6 16K Paper 端到端收益很小。128K 时 KV-cache-like 节省会随序列增长，但训练总瓶颈仍在通信。KV Mirror 对推理或 KV-cache 长驻场景可能重要，但对当前训练仿真不是主导设计维度。

## 7. Ascend 970DT 芯片设计指导

### 7.1 需要扩充的维度

| 维度 | 建议 | 理由 |
|---|---|---|
| 片间通信注入带宽 | 提升 | 16K Paper 通信忙碌 43%-51%，128K Paper 通信忙碌 87%-89% |
| A2A/collective offload | 提升 | MoE EP all-to-all 是 X-20T 主瓶颈之一 |
| 低延迟同步/调度 | 提升 | Pro 小 active 参数时通信比例极高，说明小粒度同步成本明显 |
| 网络协议与软件协同 | 提升 | SP/CP、EP、HSDP、PP rank placement 对性能影响大 |

### 7.2 可以降低或不必继续堆的维度

| 维度 | 建议 | 理由 |
|---|---|---|
| HBM 容量 | Paper-only 可降到 128-144GB | Paper 16K 最大约 85.7GB，128K 最大约 111.7GB |
| HBM 带宽 | 可降到 7-8TB/s 档 | Paper 16K MBU 约 21%-24%，14.4TB/s 明显富余 |
| FP4/Cube 峰值继续堆叠 | 优先级低于通信 | native MFU 约 28%-31%，继续加算力会被通信吸收 |
| PCIe/CPU offload 作为主路径 | 不建议依赖 | Paper 16K winner 不需要 offload，通信已经是瓶颈 |

### 7.3 HBM 容量建议

| 产品目标 | 建议 HBM 容量 | 判断 |
|---|---:|---|
| Paper 16K 专用 | 128GB/die | 覆盖 V2/V3 85.7GB + 约 49% 余量 |
| Paper 16K + 128K 兼容 | 144GB/die | 覆盖 128K 约 111.7GB + 约 29% 余量 |
| Paper + BF16 fallback | 256GB/die | 覆盖 X-20T BF16 218GB，Pro BF16 284GB 不完全覆盖 |
| 完整 BF16 fallback / 研究型 | 288GB/die | 当前配置合理 |

结论：如果 970DT 定位为 Paper/FP4 训练芯片，288GB 可以降；更均衡建议是 144GB。若必须兼容 BF16 fallback，不建议降到 144GB。

### 7.4 HBM 带宽建议

当前 14.4TB/s 在 Paper 16K 下 MBU 约 21%-24%。粗略按线性放大估计：

| HBM 带宽 | Paper 16K 等效 MBU | 判断 |
|---:|---:|---|
| 14.4TB/s | 21%-24% | 当前富余 |
| 9.6TB/s | 32%-36% | 较安全 |
| 7.2TB/s | 42%-48% | 可接受的降本点 |
| 4.8TB/s | 63%-72% | 开始危险，长序列/BF16 容易转为 HBM 瓶颈 |

结论：可以用低带宽显存替代一部分 HBM，但建议不要低于 7-8TB/s 档。若降到 4-5TB/s，会把当前非瓶颈的 HBM 带宽变成新瓶颈。

## 8. 8192 集群设计指导

### 8.1 需要扩充的维度

| 维度 | 建议 | 理由 |
|---|---|---|
| inter_superpod 带宽 | 显著提升 | 当前 50GB/s，128K Paper 通信占比 87%-89% |
| superpod 间 all-to-all | 显著提升 | EP 组缩小/跨域后，MoE token routing 压力放大 |
| collective offload / in-network reduce | 提升 | 当前 inter_superpod 不支持 in-network reduce |
| rank placement | 强化 | PP/SP/EP/HSDP rank 组合决定是否跨慢链路 |
| 通信并发 fair-share | 强化建模与实现 | 多 collective 并发时网络被共享，理想 overlap 会过于乐观 |

### 8.2 可以降低或暂停扩张的维度

| 维度 | 建议 | 理由 |
|---|---|---|
| 单纯扩大 die 数 | 暂停作为主优化项 | 网络不升级时，规模扩大可能进一步拉低 MFU |
| 集群总 HBM 容量 | 可降低 | Paper 训练 per-die HBM 峰值远低于 288GB |
| 只增加单芯片算力 | 优先级较低 | 通信已经吞掉大量端到端收益 |

### 8.3 集群拓扑建议

当前 8192 拓扑：

- switch_64：400GB/s
- superpod_1024：200GB/s
- inter_superpod_8192：50GB/s

建议方向：

1. inter_superpod 从 50GB/s 提升到至少 100GB/s，理想 200GB/s。  
   这是 128K 和大 EP/SP 场景的首要短板。

2. 让 EP all-to-all 尽量留在 1024 域或更快域。  
   如果模型趋势继续增加 expert 数和 routing 压力，跨 SuperPod A2A 会成为硬瓶颈。

3. 对 PP=8、SP=4/32 的常见长序列策略做 topology-aware placement。  
   不能只看 rank 数，要看 rank 是否物理连续、是否跨最慢 tier。

4. 支持 A2A 与 AG/RS 的网络公平调度。  
   未来 FSDP/EP/SP 通信会并发，不能假设无限重叠。

## 9. 对“HBM 可以继续降低吗”的回答

可以，但只在 Paper 路径下成立。

### 9.1 以 Paper 16K 为主

可以从 288GB 降到 128GB。  
理由：最重 V2/V3 是 85.7GB，128GB 有约 42GB 余量，约 49% buffer。

### 9.2 兼顾 Paper 128K

建议降到 144GB，不建议 128GB。  
理由：Paper 128K X-20T 峰值约 111-112GB，128GB 只有约 15% 余量，工程上偏紧。

### 9.3 兼顾 BF16 fallback

不能降到 128/144GB。  
理由：BF16 16K X-20T v2/v3 约 218GB，Pro 可达 284GB。此时 256GB 是较低保守点，288GB 才完整覆盖当前仿真样本。

## 10. 对“低带宽显存能不能代替”的回答

可以部分替代，但不能无限降。

Paper 16K 下 HBM 带宽利用率不高，因此从 14.4TB/s 降到 7-8TB/s 是可考虑的降本方向。这样释放出来的面积/功耗，应优先投入到互联、A2A、collective offload 和网络注入能力。

不建议降到 4-5TB/s，原因是：

- V2 的 MBU 已经到 23.5%，降带宽后会接近 70%。
- BF16 fallback 虽然当前 MBU 不高，但显存容量压力大，若同时降容量和带宽，风险叠加。
- 长序列下虽然通信先爆，但 HBM 带宽过低会让重计算、activation 与 offload 策略更难调。

## 11. 最终设计建议

### 11.1 Paper 训练优化版 970DT

推荐：

- HBM：144GB/die
- HBM 带宽：7-8TB/s
- FP4/Cube：保持当前量级即可，优先不要继续大幅堆
- 重点增强：片间网络注入、A2A/collective offload、低延迟同步

适用：

- DeepSeekV4/X-20T Paper 训练
- 16K 为主，兼顾一定 128K
- 不把 BF16 fallback 作为核心需求

### 11.2 通用训练/研究版 970DT

推荐：

- HBM：256-288GB/die
- HBM 带宽：9.6-14.4TB/s
- 重点增强：仍然是互联，但容量不能砍太多

适用：

- BF16 fallback
- 大量消融实验
- 尚未完全稳定的模型结构探索

### 11.3 8192 集群

推荐：

- inter_superpod：从 50GB/s 提升到 100-200GB/s
- superpod 内 A2A：增强，并尽量让 EP 组留在快速域
- 支持 collective offload / in-network reduce
- 做 topology-aware rank placement，特别是 EP/SP/PP/HSDP 联合布局
- 在网络未升级前，不建议把“继续扩大规模”作为主性能路线

## 12. 后续建议仿真

为了把设计建议从“方向判断”变成“量化规格”，建议继续补以下 sweep：

1. inter_superpod 带宽：50 / 100 / 200GB/s。
2. HBM 容量：96 / 128 / 144 / 192 / 256 / 288GB。
3. HBM 带宽：4.8 / 7.2 / 9.6 / 14.4TB/s。
4. EP 组大小：64 / 128 / 256 / 512 / 1024。
5. Paper 16K + Paper 128K + BF16 fallback 三口径统一跑同一套硬件变体。

这些 sweep 可以直接给出“每增加 1GB/s 网络带宽、每增加 1TB/s HBM 带宽、每增加 1GB HBM 容量”的边际收益，从而把芯片面积和集群成本分配做成量化决策。
