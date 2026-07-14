# Ascend_970DT_8192 DeepSeekV4/X-20T BF16 训练仿真报告

集群：`Ascend_970DT_8192`；序列长度 seq_len=4096；token_budget=67,108,864；单 die HBM=14.4 TB/s、288 GB。

说明：
- v4/v5/v6 属于分析近似模型。Engram 按全局切分的稀疏表建模；KV Mirror 只缩放 CSA/HCA 的 K/V 与 indexer 侧工作量。
- Paper 模型路径已经注册，但本次按要求只运行 BF16 模型仿真，不运行 Paper 仿真。
- `exposed_compute_ms` 和 `exposed_comm_ms` 是按 PP 归一后的 timeline 忙碌时间；`phase_total_ms` 保留 DAG 中 `fwd+bwd+recompute+optim` 的阶段总时长，作为参考口径。

## 总览

| 模型 | 单 iter 时间 ms | MFU BF16 | native MFU | HFU | MBU | 显存峰值 GB | 显存状态 | 主要瓶颈 | 推荐并行策略 |
|---|---:|---:|---:|---:|---:|---:|---|---|---|
| DeepSeekV4-Pro-BF16 | 19188.0 | 6.77% | 6.77% | 6.77% | 2.30% | 35.7 | 安全 | 片内/域内通信 | TP=1, PP=8, EP=128, DP=1024, CP/SP=1/1, attn_tp=1, moe_tp=1, moe_ep=128, zero=1, recompute=sublayer, nmb=32 |
| DeepSeekV4-X-20T-v1-BF16 | 18524.6 | 41.74% | 41.74% | 41.74% | 11.84% | 91.8 | 安全 | 片内/域内通信 | TP=1, PP=8, EP=1024, DP=1024, CP/SP=1/1, attn_tp=1, moe_tp=1, moe_ep=1024, zero=1, recompute=sublayer, nmb=32 |
| DeepSeekV4-X-20T-v2-BF16 | 16572.7 | 38.11% | 38.11% | 38.11% | 12.45% | 110.3 | 安全 | 片内/域内通信 | TP=1, PP=8, EP=1024, DP=1024, CP/SP=1/1, attn_tp=1, moe_tp=1, moe_ep=1024, zero=1, recompute=sublayer, nmb=32 |
| DeepSeekV4-X-20T-v3-BF16 | 82123.4 | 30.08% | 30.08% | 30.08% | 9.81% | 110.3 | 安全 | 片内/域内通信 | TP=1, PP=8, EP=1024, DP=1024, CP/SP=1/1, attn_tp=1, moe_tp=1, moe_ep=1024, zero=1, recompute=sublayer, nmb=32 |
| DeepSeekV4-X-20T-v4-BF16 | 18524.6 | 41.74% | 41.74% | 41.74% | 11.84% | 92.9 | 安全 | 片内/域内通信 | TP=1, PP=8, EP=1024, DP=1024, CP/SP=1/1, attn_tp=1, moe_tp=1, moe_ep=1024, zero=1, recompute=sublayer, nmb=32 |
| DeepSeekV4-X-20T-v5-BF16 | 18515.1 | 41.69% | 41.69% | 41.69% | 11.80% | 91.8 | 安全 | 片内/域内通信 | TP=1, PP=8, EP=1024, DP=1024, CP/SP=1/1, attn_tp=1, moe_tp=1, moe_ep=1024, zero=1, recompute=sublayer, nmb=32 |
| DeepSeekV4-X-20T-v6-BF16 | 18512.3 | 41.65% | 41.65% | 41.65% | 11.77% | 91.8 | 安全 | 片内/域内通信 | TP=1, PP=8, EP=1024, DP=1024, CP/SP=1/1, attn_tp=1, moe_tp=1, moe_ep=1024, zero=1, recompute=sublayer, nmb=32 |

## 相比 DeepSeekV4-Pro-BF16 的变化

| 模型 | 单 iter 时间变化 | MFU BF16 变化 | native MFU 变化 | 激活参数量 | 计算忙碌占比 | 通信忙碌占比 | HBM 争用时间 |
|---|---:|---:|---:|---:|---:|---:|---:|
| DeepSeekV4-X-20T-v1-BF16 | -3.5% | +34.97 pp | +34.97 pp | 268B | 35.5% | 64.5% | 275.6 ms |
| DeepSeekV4-X-20T-v2-BF16 | -13.6% | +31.34 pp | +31.34 pp | 208B | 33.7% | 66.3% | 323.5 ms |
| DeepSeekV4-X-20T-v3-BF16 | +328.0% | +23.31 pp | +23.31 pp | 910B | 28.7% | 71.3% | 1134.7 ms |
| DeepSeekV4-X-20T-v4-BF16 | -3.5% | +34.97 pp | +34.97 pp | 268B | 35.5% | 64.5% | 275.6 ms |
| DeepSeekV4-X-20T-v5-BF16 | -3.5% | +34.91 pp | +34.91 pp | 268B | 35.5% | 64.5% | 273.5 ms |
| DeepSeekV4-X-20T-v6-BF16 | -3.5% | +34.87 pp | +34.87 pp | 268B | 35.4% | 64.6% | 262.4 ms |

## 瓶颈解读

- `DeepSeekV4-Pro-BF16`：通信主导；主要忙碌算子：gemm:7.0%; flash_attn:1.3%; swiglu:0.2%; moe_combine:0.2%; moe_alltoall_compute:0.2%。
- `DeepSeekV4-X-20T-v1-BF16`：通信主导；主要忙碌算子：gemm:48.3%; flash_attn:3.1%; moe_combine:1.7%; moe_alltoall_compute:1.7%; swiglu:1.1%。
- `DeepSeekV4-X-20T-v2-BF16`：通信主导；主要忙碌算子：gemm:42.2%; flash_attn:4.1%; moe_combine:1.6%; moe_alltoall_compute:1.6%; moe_router:0.9%。
- `DeepSeekV4-X-20T-v3-BF16`：通信主导；主要忙碌算子：gemm:36.8%; moe_combine:1.8%; moe_alltoall_compute:1.8%; swiglu:0.9%; flash_attn:0.8%。
- `DeepSeekV4-X-20T-v4-BF16`：通信主导；主要忙碌算子：gemm:48.3%; flash_attn:3.1%; moe_combine:1.7%; moe_alltoall_compute:1.7%; swiglu:1.1%。
- `DeepSeekV4-X-20T-v5-BF16`：通信主导；主要忙碌算子：gemm:48.2%; flash_attn:3.1%; moe_combine:1.7%; moe_alltoall_compute:1.7%; swiglu:1.1%。
- `DeepSeekV4-X-20T-v6-BF16`：通信主导；主要忙碌算子：gemm:48.2%; flash_attn:3.1%; moe_combine:1.7%; moe_alltoall_compute:1.7%; swiglu:1.0%。

## Ascend_970DT 性能瓶颈点

- 跨模型最主要的压力来自 MoE 专家通信；当激活专家数或 top-k 增大后，跨 superpod 通信会更快成为主导瓶颈。
- 在 seq_len=4096 的短序列设置下，14.4 TB/s HBM 让 MBU 维持在较低水平；HBM 争用更多体现为算子重叠压力，而不是单纯带宽打满。
- v3 高激活版本显著放大 routed expert 计算和 A2A 流量，是这组模型里对 970DT 网络与 EP 拓扑压力最大的方案。
- KV Mirror v5/v6 主要降低 attention 侧 K/V 与 indexer 工作量；在这些 MoE 占主导的 X-20T 方案中，端到端收益有限。若上下文长度继续拉长，attention 占比升高后收益会更明显。

<!-- charts:start -->
## 图表

![核心指标对比](ascend970dt_deepseekv4_x20t_bf16_metrics.png)

![计算/通信忙碌占比](ascend970dt_deepseekv4_x20t_bf16_busy_share.png)

![时间分量对比](ascend970dt_deepseekv4_x20t_bf16_latency_breakdown.png)

![显存峰值对比](ascend970dt_deepseekv4_x20t_bf16_memory.png)

<!-- charts:end -->
CSV: `output/ascend970dt_deepseekv4_x20t_bf16_simulation.csv`
