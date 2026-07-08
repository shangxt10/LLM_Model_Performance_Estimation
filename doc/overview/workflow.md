# 工作流程

## 1. 单次仿真

```
1) 用户输入
   - 模型选择（DeepSeek V3 / Llama-3 / Qwen3 / ...）
   - 集群选择（H100×8 / NVL72 / Ascend_950DT_1024 / ...）
   - 训练精度（fp8 / bf16 / fp16 / fp32）
   - 训练 seq_len（4k / 8k / 32k 等，与模型 max_seq_len 解耦）
   - 并行策略（dp / tp / sp / cp / pp / ep / zero / pp_schedule / recompute）
   - global batch / micro batch / num_microbatches

2) 策略校验
   - tp ≤ num_kv_heads（或 MLA 的 num_heads）
   - dp % ep == 0
   - 显存预估（含 master weights / SP/CP 折减 / 1F1B 激活峰值）
   - OOM / swap / safe 区间判定

3) 计算图构建
   - 按 layer 展开（含 dense / MoE 层差异）
   - 区分 fwd / bwd / recompute 节点
   - 含 MTP 模块（如有）

4) 并行映射
   - TP 列/行切分
   - SP 在 RMSNorm/Dropout 处插 AllGather/ReduceScatter
   - CP 在 attention 处插 Ring 通信
   - PP 按 stage 划分 + 调度（GPipe/1F1B/ZB/DualPipe）
   - DP-AllReduce / EP-All-to-All 插入

5) 多 stream 事件驱动仿真
   - TC / Vec / Comm / Mem / Host 五条流水线
   - 通信-计算重叠按事件类型动态判定
   - 时长支持 P50 / P95 双采样

6) 输出
   - iter_time（P50 / P95）
   - MFU / HFU / MBU
   - throughput（tokens/s, samples/s）
   - 瓶颈分类占比 + 最瓶颈算子 + 最瓶颈 GPU
   - 三轨时间线 + 拓扑分布图
   - confidence 标签
```

## 2. Sweep 模式（多策略对比）
```
固定 model + cluster + seq_len，自动枚举 valid 并行策略集合：
  for tp in valid_tp:
    for ep in valid_ep:
      for pp in valid_pp:
        for schedule in {1f1b, zb1p, dualpipe}:
          for recompute in {none, selective, full}:
            evaluate(...)
返回 Top-N 按 MFU / 吞吐 / 显存等多目标排序，输出对比表。
```

## 3. Diff 模式（双策略对比）
```
固定 model + cluster，比较策略 A vs B，按算子 / 通信 / 气泡 三类列出绝对差与相对差，
直观展示 "为什么 A 快 / B 慢"。
```

## 4. 校准回路（可选）
```
1) 跑一次真实训练 K 个 step，导出 profiler trace
2) calibration.ingest_trace(path) → 写入 KV 数据库
3) 重新仿真 → 误差从默认 ±25% 收敛到 ±10%
4) CI 上 golden case 自动回归
```
