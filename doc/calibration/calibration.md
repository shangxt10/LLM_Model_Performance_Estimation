# 校准与内置基准库（self-sufficient mode）

## 0. 设计原则
**系统必须开箱即用**——用户只要导入新硬件 spec / 新模型架构，就能直接评估，不依赖外部 profiler trace。

校准模块由两层组成：
1. **内置基准库（Built-in Reference DB）**：随系统发布的高置信度数据集，覆盖主流 (硬件 × 模型 × 算子 × 形状) 桶。**每次仿真先查这里**。
2. **用户校准（可选）**：若用户有自己的 profiler trace，可注入覆写默认值，进一步提升精度。

误差预期：
| 模式 | 典型误差 |
|---|---|
| 默认表（v0.2 实现） | ±25% |
| **内置基准库（v0.3，无外部依赖）** | **±12-15%** |
| 内置 + 用户 trace 校准 | ±5-8% |

---

## 1. 内置基准库内容

### 1.1 来源
| 数据来源 | 覆盖项 |
|---|---|
| **NVIDIA Megatron-LM 官方 perf 表** | A100/H100 GPT-3 175B、Llama 系列 MFU 锚点 |
| **DeepSeek V3 技术报告** | H800 FP8 实测 34.2% MFU + DualPipe 实测气泡率 |
| **FlashAttention-3 论文** | H100 BF16 75-85% util、FP8 60-65% util |
| **NCCL 官方 perf 表** | 各 collective × 节点数 × msg 大小的 (α, β) |
| **vendor whitepaper** | NVIDIA/华为给定算子在指定 shape 下的标称吞吐 |
| **公开 profiler dump** | HuggingFace Open-Optimizer、EleutherAI 项目 |

### 1.2 文件布局
```
calibration/builtin/
├── manifest.yaml                     # 版本号、源数据时间戳、覆盖矩阵
├── op_curves/
│   ├── h100_bf16_gemm.json           # util(M,N,K) 拟合曲线参数
│   ├── h100_fp8_gemm.json
│   ├── h100_bf16_flashattn.json
│   ├── h100_fp8_flashattn.json
│   ├── h200_*.json
│   ├── b200_*.json
│   ├── a100_*.json
│   ├── ascend910c_*.json
│   └── ascend950dt_*.json
├── comm_curves/
│   ├── nvlink4_allreduce.json        # (α, β, n_ranks_pivot)
│   ├── nvlink5_allreduce.json
│   ├── ib_ndr_allreduce.json
│   ├── unifiedbus_v2_allreduce.json
│   └── ...
├── pp_schedules/
│   ├── 1f1b.json                     # bubble_ratio(pp, m) 实测拟合
│   ├── zb1p.json
│   └── dualpipe.json
└── golden_runs/
    ├── llama3_70b_h100x8.json        # 端到端已知 MFU
    ├── deepseekv3_h800.json
    ├── gpt3_175b_a100x1024.json
    └── qwen3_235b_h100x16.json
```

### 1.3 曲线参数化（每个 JSON 内容）

#### op_curves（GEMM 示例）
```json
{
  "op_class": "gemm",
  "hw": "H100_SXM5",
  "dtype": "bf16",
  "version": "2026.05",
  "source": ["megatron-lm-perf-2025q4", "transformer-engine-2.3"],
  "params": {
    "util_peak": 0.78,
    "Mt": 128, "Nt": 256, "Kmin": 64,
    "small_K_penalty_curve": [...]
  },
  "anchors": [
    {"M": 4096, "N": 4096, "K": 4096, "util_observed": 0.79, "n_samples": 32},
    {"M": 1024, "N": 1024, "K": 1024, "util_observed": 0.62, "n_samples": 16},
    {"M": 8192, "N": 8192, "K": 256, "util_observed": 0.45, "n_samples": 8}
  ],
  "confidence": "high"
}
```

#### comm_curves（AllReduce 示例）
```json
{
  "primitive": "allreduce",
  "link": "nvlink4_intra_h100",
  "version": "2026.05",
  "source": ["nccl-tests-2.24"],
  "algorithms": {
    "ring":  {"alpha_us": 1.5, "beta_gbs": 380, "valid_n": [2, 16]},
    "tree":  {"alpha_us": 1.8, "beta_gbs": 320, "valid_n": [2, 8]},
    "nvls":  {"alpha_us": 2.0, "beta_gbs": 700, "valid_n": [4, 16], "min_msg": 4194304}
  },
  "selection_policy": "auto_min",     # 仿真器查询时取 min over algos
  "confidence": "high"
}
```

#### golden_runs（端到端锚点）
```json
{
  "name": "llama3_70b_h100x8",
  "model": "Llama-3-70B",
  "cluster": "H100_8xSXM5",
  "strategy": {"dp": 1, "tp": 8, "pp": 1, "zero": 1, "recompute": "selective"},
  "global_batch": 64, "seq_len": 4096,
  "measured": {
    "iter_time_s": 5.8,
    "mfu_native_pct": 51.2,
    "tokens_per_sec": 45200
  },
  "source": "ml-engineering training perf table 2025-Q4",
  "confidence": "high"
}
```

---

## 2. 自适应外推（新硬件 / 新模型）

当用户导入**未在内置库中**的硬件或模型时：

### 2.1 新硬件外推规则
按"近邻硬件 + 物理参数缩放"：
```
nearest_hw = argmax_similarity(new_hw, builtin_hw_set)
similarity = match(architecture_family, sm_count, mem_bandwidth, peak_flops_dtype)

util_curve_new = util_curve_nearest *
                 scale_compute(new.peak_flops / nearest.peak_flops, intensity) *
                 scale_memory(new.bw / nearest.bw, intensity)
confidence = "low"   # 自动降为 low
```

举例：B200 → 没数据时，用 H200 曲线 + 缩放因子（B200 算力 2.5x, BW 1.7x）外推。

### 2.2 新模型外推规则
按"架构族 + 形状重组"：
```
arch_family = classify(new_model, {
    "dense_dec": Llama-3 系,
    "moe_gqa":   Qwen3, Mixtral 系,
    "moe_mla":   DeepSeek, Kimi 系,
    "moe_dsa":   DeepSeek V3.2 系,
    "irope_moe": Llama 4 系,
    "ssm":       Mamba 系
})
# 同族模型的算子序列 + util 行为高度可复用
```

### 2.3 置信度自动传播
```
confidence_final = min(
    op_curve.confidence,
    comm_curve.confidence,
    golden_run.confidence_if_match,
    extrapolation.confidence_modifier
)
```

---

## 3. 用户可选：导入自己的 trace

只在用户希望进一步降低误差时启用：
```
1. 跑 K 个 step（K≥10）真实训练，导出 profiler trace
2. calib.ingest_trace(path) → 覆写到 user_overrides/
3. 仿真器查询顺序：user_overrides → builtin → extrapolation
```

输入支持：
| 平台 | 工具 | 提取项 |
|---|---|---|
| NVIDIA | Nsight Systems / torch.profiler | kernel name, dur, shape, dtype, achieved_occupancy |
| 昇腾 | CANN profiler / msprof | op name, start/end, tiling, HBM bytes |
| 通用 | PyTorch trace.json (Chrome) | name, dur, args.input_dims |
| 通信 | NCCL_DEBUG=INFO 日志 | op, msg_size, n_ranks, algo, dur |

---

## 4. 形状分桶规则（与 v0.2 一致）

```
op_class:    gemm | flash_attn | dsa | sliding_attn | rmsnorm | swiglu |
             allreduce | allgather | reducescatter | a2a | p2p
shape_bucket (gemm):    (M_log2_round, N_log2_round, K_log2_round)
shape_bucket (attn):    (B*H_round, S_log2_round, d_h)
shape_bucket (collect): (msg_log2, n_ranks_log2)
桶宽:                    log2 步长 0.5
```

---

## 5. 查询接口（仿真器视角）

```python
# 仿真器内每个事件估算时间时调用
def estimate(op_class, shape, dtype, hw, fused=True):
    # Step 1: user override?
    rec = user_db.get(op_class, shape, dtype, hw)
    if rec: return rec.duration, "user"

    # Step 2: builtin exact match?
    rec = builtin_db.get(op_class, shape, dtype, hw)
    if rec: return rec.duration, "builtin"

    # Step 3: builtin nearest hardware extrapolation?
    rec = builtin_db.extrapolate(op_class, shape, dtype, hw)
    if rec: return rec.duration, "extrapolated"

    # Step 4: pure analytical fallback
    return analytical_default(op_class, shape, dtype, hw), "analytical"
```

返回的来源 tag 会进 `confidence` 计算：user > builtin > extrapolated > analytical。

---

## 6. 内置库的维护

- **版本化**：`manifest.yaml` 中 `version: 2026.05.07`，每季度刷新一次。
- **数据来源审计**：每条 anchor 必须有 `source` 字段，便于回溯。
- **CI 回归**：每次 PR 改动 builtin/，自动跑 `golden_runs/` 集合，预测 vs 锚点误差 > 10% 阻塞合并。
- **抗漂移**：CUDA / NCCL / CANN 大版本变化时新建子目录，旧版仍可用。

---

## 7. 与 v0.2 的关系

v0.2 的 calibration 假设"用户必须先跑 trace 才有可信结果"。v0.3 把这个假设**降级为可选优化**：
- 默认路径完全不需要外部数据，靠内置库 + 解析模型即可
- trace 校准从"必选"变成"锦上添花"

这与用户需求"导入新硬件/模型即可直接评估"对齐。
