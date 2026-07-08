# 指标计算模块详细设计

## 1. 三个核心利用率指标

### 1.1 MFU (Model FLOPs Utilization)
仅算前向 + 反向中"对模型有用"的 FLOPs，**不含重计算**：
```
useful_flops = total_fwd_flops + total_bwd_flops
MFU = useful_flops / (peak_flops_aggregate * iter_time)
```

### 1.2 HFU (Hardware FLOPs Utilization)
含重计算，用于评估硬件本身忙不忙：
```
hw_flops = useful_flops + recompute_flops
HFU = hw_flops / (peak_flops_aggregate * iter_time)
```
> 启用全重计算时 HFU 会比 MFU 高约 33%（多算一遍前向）。两者都报，能区分"模型有效"和"硬件有效"。

### 1.3 MBU (Memory Bandwidth Utilization)
```
MBU = total_hbm_bytes / (peak_hbm_bandwidth_aggregate * iter_time)
```
小模型大 batch 下常常是 MBU 接近 80% 而 MFU 仅 20%，必须报。

---

## 2. peak_flops_aggregate 的算法（混合精度场景）

旧公式分子分母单位不一致，重写为**按算子时间加权的有效峰值**：

```
peak_flops_aggregate(t) = Σ_op (op.peak_flops_at_op_dtype * op.duration) / iter_time * num_gpus
```

等价表述（更直观）：
```
For each op_event e with dtype d, contribution = e.flops / peak_flops(hw, d)
total_busy_time = Σ contribution
MFU = total_busy_time / (iter_time * num_gpus)        # "硬件理想跑满需要的时间 / 实际时间"
```

单精度场景：直接用对应 dtype 峰值算力，无需加权。

---

## 3. 吞吐与 Token 计数

### 3.1 通用
```
batch_size_global = micro_batch * num_microbatches * dp
tokens_per_iter   = batch_size_global * seq_len_train
throughput_tokens_per_sec = tokens_per_iter / iter_time
```

### 3.2 MoE 专用（区分 active/total params）
- "经济性"指标用 `active_params`（每 token 实际跑过的参数）
- "训练等效算力"用 `6 * active_params * tokens_per_sec` 估算 PFLOPS

```
active_param_ratio = active_params / total_params
mfu_active = (6 * active_params * tokens_per_sec) / peak_flops_aggregate
```

报告中应同时列：
```
total_params, active_params, active_param_ratio,
tokens/sec, samples/sec, useful_PFLOPS, hw_PFLOPS
```

---

## 4. 瓶颈分析

四类资源占比按关键路径累计：
```
ratio_compute_tc  = sum_critical_path(events.stream==tensorcore) / iter_time
ratio_compute_vec = sum_critical_path(events.stream==vector) / iter_time
ratio_comm_intra  = sum_critical_path(events on intra-node links) / iter_time
ratio_comm_inter  = sum_critical_path(events on inter-node links) / iter_time
ratio_bubble      = (iter_time - busy_time_avg) / iter_time
ratio_memcpy      = sum_critical_path(events.stream==memcpy) / iter_time
ratio_host        = sum_critical_path(events.stream==host) / iter_time
```

`busy_time_avg = mean over GPU of sum(event.duration on that GPU)`。

派生指标：
| 指标 | 公式 |
|---|---|
| 计算-通信比 | `(ratio_compute_tc + ratio_compute_vec) / (ratio_comm_intra + ratio_comm_inter)` |
| 跨节点通信占比 | `ratio_comm_inter / (ratio_comm_intra + ratio_comm_inter)` |
| 气泡占比 | `ratio_bubble` |
| swap 损失 | `(iter_time_with_swap - iter_time_without_swap) / iter_time` |
| 最瓶颈算子 | argmax over op type of cumulative critical-path duration |
| 最瓶颈 GPU | argmax over gpu of busy_time |

---

## 5. 不确定性传播

```
result.confidence = min(
    min(field.confidence for field in used_model_fields),
    min(field.confidence for field in used_cluster_fields),
    calibration.confidence_for_this_op_class,
)

# P50 / P95 区间来自仿真器的分布采样
result.iter_time_range = (p50, p95)
result.mfu_range       = (mfu_at_p50, mfu_at_p95)
```

输出报告头部突出展示 `confidence` 标签：
- `high`：可作决策依据
- `medium`：用于排序、对比
- `low`：仅做灵敏度分析，禁止单点引用

---

## 6. 报告模板（关键字段）

```
============================================
Model: DeepSeekV3       Cluster: Ascend_950DT_1024
Strategy: dp=8 tp=4 pp=8 ep=8 zero=1 schedule=dualpipe recompute=selective
Confidence: medium
============================================
[Throughput]
  iter_time            : 6.42 s  (P50)  /  7.21 s (P95)
  tokens/sec/global    : 1.31 M
  tokens/sec/gpu       : 1280
[Utilization]
  MFU (active)         : 41.3%
  HFU                  : 49.7%
  MBU                  : 28.5%
[Bottleneck]
  TC compute           : 38%
  Vec compute          : 9%
  Comm intra-node      : 12%
  Comm inter-node      : 11%
  Bubble               : 24%
  Memcpy / Host        : 6%
  Top op               : MoE All-to-All  (18% of critical path)
  Top GPU              : rank 256 (busy 92%)
[Memory]
  Peak per-GPU         : 121.4 GB / 144 GB  (84%)
  Activation share     : 51%
  Param/Grad/Optim     : 36%
  Comm buffer          : 13%
============================================
```
