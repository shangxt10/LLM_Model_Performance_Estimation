# Ascend_970DT_8192 DeepSeekV4/X-20T Paper 训练仿真报告

集群：`Ascend_970DT_8192`；序列长度 seq_len=4096；token_budget=67,108,864；单 die HBM=14.4 TB/s、288 GB。

说明：
- 本报告运行 Paper 模型路径，auto_pick 会使用 `paper_amp_dtype=fp4`，并启用专家与 indexer 的 FP4 QAT 字段。
- `MFU BF16` 仍按 BF16 峰值归一化，方便和 BF16 报告横向比较；`native MFU` 按当前训练精度的原生峰值归一化，本报告中即 FP4 峰值口径。
- v4/v5/v6 仍是分析近似：Engram 按全局切分稀疏表计入 HBM；KV Mirror 只缩放 CSA/HCA 的 K/V 与 indexer 侧工作量。
- `exposed_compute_ms` 和 `exposed_comm_ms` 是按 PP 归一后的 timeline 忙碌时间；`phase_total_ms` 是 DAG 阶段总时长参考值。

## 总览

| 模型 | AMP | 单 iter 时间 ms | MFU BF16 | native MFU | HFU | MBU | 显存峰值 GB | 显存状态 | 主要瓶颈 | 推荐并行策略 |
|---|---|---:|---:|---:|---:|---:|---:|---|---|---|
| DeepSeekV4-Pro-Paper | fp4 | 6616.7 | 19.64% | 4.91% | 4.91% | 4.53% | 24.3 | 安全 | 片内/域内通信 | TP=1, PP=8, EP=128, DP=1024, CP/SP=1/1, attn_tp=1, moe_tp=1, moe_ep=128, zero=1, recompute=sublayer, amp=fp4, nmb=32 |
| DeepSeekV4-X-20T-v1-Paper | fp4 | 6423.6 | 120.38% | 30.10% | 30.10% | 21.64% | 62.7 | 安全 | 片内/域内通信 | TP=1, PP=8, EP=1024, DP=1024, CP/SP=1/1, attn_tp=1, moe_tp=1, moe_ep=1024, zero=1, recompute=sublayer, amp=fp4, nmb=32 |
| DeepSeekV4-X-20T-v2-Paper | fp4 | 5490.4 | 115.03% | 28.76% | 28.76% | 24.01% | 77.7 | 安全 | 片内/域内通信 | TP=1, PP=8, EP=1024, DP=1024, CP/SP=1/1, attn_tp=1, moe_tp=1, moe_ep=1024, zero=1, recompute=sublayer, amp=fp4, nmb=32 |
| DeepSeekV4-X-20T-v3-Paper | fp4 | 23692.3 | 104.27% | 26.07% | 26.07% | 20.68% | 77.7 | 安全 | 片内/域内通信 | TP=1, PP=8, EP=1024, DP=1024, CP/SP=1/1, attn_tp=1, moe_tp=1, moe_ep=1024, zero=1, recompute=sublayer, amp=fp4, nmb=32 |
| DeepSeekV4-X-20T-v4-Paper | fp4 | 6423.6 | 120.38% | 30.10% | 30.10% | 21.64% | 63.0 | 安全 | 片内/域内通信 | TP=1, PP=8, EP=1024, DP=1024, CP/SP=1/1, attn_tp=1, moe_tp=1, moe_ep=1024, zero=1, recompute=sublayer, amp=fp4, nmb=32 |
| DeepSeekV4-X-20T-v5-Paper | fp4 | 6413.0 | 120.36% | 30.09% | 30.09% | 21.59% | 62.7 | 安全 | 片内/域内通信 | TP=1, PP=8, EP=1024, DP=1024, CP/SP=1/1, attn_tp=1, moe_tp=1, moe_ep=1024, zero=1, recompute=sublayer, amp=fp4, nmb=32 |
| DeepSeekV4-X-20T-v6-Paper | fp4 | 6406.6 | 120.34% | 30.08% | 30.08% | 21.56% | 62.7 | 安全 | 片内/域内通信 | TP=1, PP=8, EP=1024, DP=1024, CP/SP=1/1, attn_tp=1, moe_tp=1, moe_ep=1024, zero=1, recompute=sublayer, amp=fp4, nmb=32 |

## 相比 DeepSeekV4-Pro-Paper 的变化

| 模型 | 单 iter 时间变化 | MFU BF16 变化 | native MFU 变化 | 激活参数量 | 计算忙碌占比 | 通信忙碌占比 | HBM 争用时间 |
|---|---:|---:|---:|---:|---:|---:|---:|
| DeepSeekV4-X-20T-v1-Paper | -2.9% | +100.74 pp | +25.19 pp | 268B | 54.6% | 45.4% | 160.5 ms |
| DeepSeekV4-X-20T-v2-Paper | -17.0% | +95.39 pp | +23.85 pp | 208B | 52.1% | 47.9% | 149.3 ms |
| DeepSeekV4-X-20T-v3-Paper | +258.1% | +84.62 pp | +21.16 pp | 910B | 47.2% | 52.8% | 634.0 ms |
| DeepSeekV4-X-20T-v4-Paper | -2.9% | +100.74 pp | +25.19 pp | 268B | 54.6% | 45.4% | 160.5 ms |
| DeepSeekV4-X-20T-v5-Paper | -3.1% | +100.71 pp | +25.18 pp | 268B | 54.5% | 45.5% | 167.9 ms |
| DeepSeekV4-X-20T-v6-Paper | -3.2% | +100.70 pp | +25.17 pp | 268B | 54.5% | 45.5% | 160.6 ms |

## 相比对应 BF16 模型的变化

| Paper 模型 | BF16 对照 | iter 加速 | MFU BF16 变化 | native MFU 变化 | 显存峰值变化 |
|---|---|---:|---:|---:|---:|
| DeepSeekV4-Pro-Paper | DeepSeekV4-Pro-BF16 | 2.90x | +12.87 pp | -1.86 pp | -11.4 GB |
| DeepSeekV4-X-20T-v1-Paper | DeepSeekV4-X-20T-v1-BF16 | 2.88x | +78.64 pp | -11.65 pp | -29.1 GB |
| DeepSeekV4-X-20T-v2-Paper | DeepSeekV4-X-20T-v2-BF16 | 3.02x | +76.92 pp | -9.35 pp | -32.6 GB |
| DeepSeekV4-X-20T-v3-Paper | DeepSeekV4-X-20T-v3-BF16 | 3.47x | +74.19 pp | -4.01 pp | -32.6 GB |
| DeepSeekV4-X-20T-v4-Paper | DeepSeekV4-X-20T-v4-BF16 | 2.88x | +78.64 pp | -11.65 pp | -29.9 GB |
| DeepSeekV4-X-20T-v5-Paper | DeepSeekV4-X-20T-v5-BF16 | 2.89x | +78.67 pp | -11.60 pp | -29.1 GB |
| DeepSeekV4-X-20T-v6-Paper | DeepSeekV4-X-20T-v6-BF16 | 2.89x | +78.69 pp | -11.56 pp | -29.1 GB |

## 瓶颈解读

- `DeepSeekV4-Pro-Paper`：通信主导；主要忙碌算子：gemm:10.2%; flash_attn:3.9%; swiglu:0.7%; moe_combine:0.5%; moe_alltoall_compute:0.5%。
- `DeepSeekV4-X-20T-v1-Paper`：混合瓶颈；主要忙碌算子：gemm:69.7%; flash_attn:9.0%; moe_combine:4.8%; moe_alltoall_compute:4.8%; swiglu:3.0%。
- `DeepSeekV4-X-20T-v2-Paper`：混合瓶颈；主要忙碌算子：gemm:63.8%; flash_attn:12.4%; moe_combine:4.9%; moe_alltoall_compute:4.9%; moe_router:2.6%。
- `DeepSeekV4-X-20T-v3-Paper`：通信主导；主要忙碌算子：gemm:63.8%; moe_combine:6.2%; moe_alltoall_compute:6.2%; swiglu:3.0%; flash_attn:2.9%。
- `DeepSeekV4-X-20T-v4-Paper`：混合瓶颈；主要忙碌算子：gemm:69.7%; flash_attn:9.0%; moe_combine:4.8%; moe_alltoall_compute:4.8%; swiglu:3.0%。
- `DeepSeekV4-X-20T-v5-Paper`：混合瓶颈；主要忙碌算子：gemm:69.6%; flash_attn:9.0%; moe_combine:4.8%; moe_alltoall_compute:4.8%; swiglu:3.0%。
- `DeepSeekV4-X-20T-v6-Paper`：混合瓶颈；主要忙碌算子：gemm:69.6%; flash_attn:9.0%; moe_combine:4.8%; moe_alltoall_compute:4.8%; swiglu:3.0%。

## 结论

- Paper 路径把主训练精度切到 FP4 后，计算侧时长显著下降，但 8192 die 规模下通信仍是主要限制因素。
- DeepSeekV4-Pro-Paper 的 active params 仍只有约 36.5B，模型计算粒度偏小，所以即使 FP4 提升计算峰值，整体仍更容易被通信和并行调度限制。
- X-20T-v1/v2 通过更大的激活计算量更好地填充 970DT 的计算资源，MFU BF16 显著高于 Pro；v2 计算更轻、iter 更短，但通信占比仍高。
- X-20T-v3 是高激活方案，active params 接近 910B，A2A 与专家通信压力最大，端到端 iter_time 明显拉长，是网络/EP 拓扑最敏感的压力测试。
- X-20T-v4 的 4T Engram 主要增加持久显存，不增加稠密 optimizer 扫描，因此本建模下 iter_time 与 v1 基本一致；显存峰值小幅增加。
- X-20T-v5/v6 的 KV Mirror 会降低 attention K/V 与 indexer 侧工作量，但这些模型当前 MoE/通信占主导，端到端收益有限。

<!-- charts:start -->
## 图表

![核心指标对比](ascend970dt_deepseekv4_x20t_paper_metrics.png)

![计算/通信忙碌占比](ascend970dt_deepseekv4_x20t_paper_busy_share.png)

![时间分量对比](ascend970dt_deepseekv4_x20t_paper_latency_breakdown.png)

![显存峰值对比](ascend970dt_deepseekv4_x20t_paper_memory.png)

<!-- charts:end -->
CSV: `output/ascend970dt_deepseekv4_x20t_paper_simulation.csv`
