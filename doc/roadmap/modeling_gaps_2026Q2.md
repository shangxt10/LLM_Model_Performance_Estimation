# 仿真器现存建模 Gap 清单（2026-05）

跟随 [doc/仿真原理.md](../doc/仿真原理.md) 的 8 层结构，列出"硬编码 + 仅对某个
paper-specific config 校准"类的 gap —— 用户提的「a2a hide ratio 只 DualPipe
推断、pp=1 时全错」就是这一类的典型代表。

每条按 **影响 / 物理推导 / 修复路径 / 优先级** 给出。优先级判据：

- **高**：当前 autopick winner 配置就 hit 该 bug，会让 MFU 数字偏差 > 1pp
- **中**：跨 cluster / 跨 model 时 hit 该 bug
- **低**：只在特殊配置 hit 或修了对 MFU 影响 < 0.5pp

---

> ⚠️ **Phase 2 更新（2026-05）**：下文 **G1 / G4 / G6 / G7 / G10 / G12** 指向的
> `core/simulator.py`（v1 hide-ratio 模型）已**物理删除**——`_OVERLAP` /
> `_compute_ep_a2a_physics_overlap` / `DUALPIPE_OVERLAP_MULTIPLIER` / `ZERO3_MAX_HIDE` /
> `_JITTER` 等手调系数在 v2 已不存在（overlap 改由多 stream 调度**涌现**，见
> [modeling/simulator.md](../modeling/simulator.md) §1）。这些条目保留作**历史校准记录**，
> 文中 `simulator.py:行号` 仅存于 git 历史、不再是可点链接。
> （**G5 / G8 / G9 / G11** 指向 strategy_search / op_model / parallel_mapper / mfu，仍有效。）

## 高优先级（autopick winner 已 hit）

### G1. EP a2a `combine_hide` 在 pp=1 OR nmb=1 时硬编码为 0

**位置（v1，已删）**：`simulator.py:_compute_ep_a2a_physics_overlap`

**现状**：

```python
combine_hide_intra = 0.0    # 永远 0
if sched == "dualpipe" and pp >= 2 and nmb >= 2:
    combine_hide_cross = dualpipe_budget / combine_per_layer  # 只这里 > 0
# else combine_hide_cross 也是 0
```

DSV3 autopick winner（pp=1, nmb=1）→ `combine_hide = 0`，**每层 combine a2a 全
暴露在 critical path**。

**物理推导**：单 mb / 单 stage 下，layer `i` 的 combine 完成后，layer `i+1` 才能
**开始执行**，但 layer `i+1` 的早期 vector 操作（input_layernorm + qkv_proj
launch）实际可以跟 layer `i` 的 combine 写回内存**并发**：

- combine 输出准备好部分 token 后，host 已经可以下发 next-layer kernel
- 模型推断 NCCL/HCCL stream 跟 compute stream 物理独立，最差也能 hide ~10-20%

**影响**：DSV3 / 950DT autopick 配置下，EP a2a 占 comm 总 143/223 ms（64%）。
combine 部分 ~71 ms 完全暴露 → 若实际 hide 30%，iter_time 应再短 ~21 ms，MFU
应 +0.4 pp。

**修复**：

```python
# 单 mb 单 stage 仍有 cross-layer prefetch 机会
# 物理 hide budget = min(next_layer.input_layernorm_dur + qkv_launch, combine_dur)
SINGLE_MB_CROSS_LAYER_HIDE = 0.20  # 经验值，比 dualpipe_budget 保守
if not (sched == "dualpipe" and pp >= 2 and nmb >= 2):
    combine_hide_cross = SINGLE_MB_CROSS_LAYER_HIDE
```

更严谨：从 graph 实测取 next-layer 早期 op 的累计时间作 budget，跟 `dualpipe_budget`
同样的物理推导套路。

---

### G2. MFU 分子漏掉 `muon_optimizer` 和 `moe_router` 的 cube FLOPs

**位置**：[`mfu.py:101`](../llmperf/metrics/mfu.py#L101)

```python
_MATMUL_OPS = {"gemm", "lm_head", "flash_attn", "mla_attn"}
```

但 `_stream_for` ([compute_graph.py:143](../llmperf/core/compute_graph.py#L143))：

```python
if op_class in ("gemm", "lm_head", "muon_optimizer", "moe_router"):
    return "tensorcore"   # ← muon + router 也跑 cube
```

**不一致**：muon_optimizer 跟 moe_router 跑在 tensorcore stream（cube engine），
分母用 cube peak，但分子排除它们的 FLOPs。

**物理推导**：

- **`muon_optimizer`** Newton-Schulz iter 主体是 `X @ X.T` matmul，确实跑 cube。
  Muon paper 默认 5 iters，每 iter ~5 ops/param → 25P flops/iter。对 V4-Pro
  (671B params, ZeRO-1)，per-iter optimizer flops ≈ 25 × 82M (local) ≈ 2 TFLOPS
  → 5 ms @ 432 TF。
- **`moe_router`** 是 `X @ W_router` (B·S·d → B·S·E)，对 DSV3 (BS=4k, d=7168,
  E=256) ≈ 0.6 GFLOPS / token × 4k tokens × 58 MoE layers × 2 (fwd+bwd) ≈
  280 TFLOPS / iter → 0.7 ms。

两者都 < 1% iter，但 **muon_optimizer 在 V4-Flash/Pro 上比例显著放大**（Muon
hybrid 默认 99% params 走 Muon）。

**影响**：

- DSV3-BF16 (AdamW)：muon flops = 0，影响 0
- DSV4-Pro (Muon hybrid)：muon flops 可能 5-10% of cube total → MFU 当前**低
  估 1-2 pp**

**修复**：

```python
_MATMUL_OPS = {"gemm", "lm_head", "flash_attn", "mla_attn",
               "muon_optimizer", "moe_router"}
```

跟 `_stream_for` 的 tensorcore 列表对齐。注意 `moe_router` flops 内部还有
sigmoid+topk 的 vector 部分 (5·BS·E)，但相比 Linear 部分 (2·BS·d·E) 可忽略
(`E/d ≈ 256/7168 ≈ 1/28`)。

---

### G3. PP P2P / DP grad AR scope=None，跨 outer 时 mis-routed

**位置**：

- [`parallel_mapper.py:167`](../llmperf/core/parallel_mapper.py#L167) — PP P2P
- [`parallel_mapper.py:353`](../llmperf/core/parallel_mapper.py#L353) — DP grad AR
- [`parallel_mapper.py:337`](../llmperf/core/parallel_mapper.py#L337) — single_bucket_time

**现状**：所有这些 `scope=None`，comm_model 按 n_ranks 自动选 tier。

**问题**：跟 2026-05 修过的 HSDP xgroup AR 同款 bug：

- **PP P2P n_ranks=2**：auto-pick 选最快 tier (switch_64)，但**实际 PP 相邻
  stage 的 rank 可能跨 outer domain**。DSV3 pp=8 on 950DT_8192 → 每 stage 1024
  dies = 1 SuperPoD；相邻 stage 跨 SuperPoD 走 RoCE 50 GB/s，不是 switch_64
  400 GB/s。当前模型把 PP P2P 算成 fastest tier 时间，**严重低估** ~8×。
- **DP grad AR n_ranks=attn_dp**：跟 HSDP xgroup AR 同样问题，跨多 SuperPoD 时
  hier_switch_64 inner subgroup 物理不可达
- **single_bucket_time**：bucket floor 计算也按 None 选 tier，同样误差

**物理推导**：rank placement 决定了 collective 实际跨哪几层 tier。当前 model
完全没 placement 概念，只看 n_ranks 数字。

**影响**：

- DSV3 / autopick winner 是 pp=1，所以 PP P2P bug 不 hit。但 pp>1 配置（DSV3
  paper、V4 部分配置）会 hit。
- DP grad AR：ZeRO-1/2 配置 hit。当前 autopick 选 ZeRO-3 + HSDP，所以**不 hit**；
  但 force `--zero=1` 或 attn_dp 小的场景 hit。

**修复**：

跟 HSDP xgroup AR 修复同样套路 —— 显式传 outermost / 合适 tier scope：

- **PP P2P**：placement 知道 PP 维度的 rank 跨度，传对应 outer tier
- **DP grad AR**：跟 HSDP xgroup AR 一样的 outermost + `disable_hier=True`（当
  attn_dp > fast_domain 时）

完整方案见 [doc/modeling/comm_placement.md](comm_placement.md) Phase 2。

---

## 中优先级（跨配置 / 跨硬件时 hit）

### G4. `_OVERLAP` 系数全 NCCL-on-NVIDIA 校准，没分 GPU 类型

**位置（v1，已删）**：`simulator.py:_OVERLAP`

```python
_OVERLAP = {
    "tp_ar_fwd": 0.10,   # DSV3-like config (TP=8, attn_dp=128)
    "tp_ar_bwd": 0.20,
    "pp_p2p":    0.95,   # NCCL with infinite cross-stage compute
    "zero3_ag":  0.50,   # NCCL prefetch
    "zero3_rs":  0.50,
    "bwd_dp_ar": 0.85,   # NCCL bucketing
}
```

**问题**：

- 所有数字来自 NCCL + Hopper-class GPU 实测
- Ascend HCCL 实现成熟度有 `cluster.comm_algo_efficiency` 因子做 algorithm 端的
  调整，但 hide ratio 这里没分硬件
- HCCL 在 prefetch 这块当前比 NCCL 落后 ~10-15%（实测）

**物理推导**：

- NCCL 的 stream multiplexing 比 HCCL 成熟
- HCCL prefetch 在某些 collective 类型上有 sync barrier，让 hide ratio 上不去
- B200 / B300 由于更大的 NVLink BW，hide ratio 反而能更高

**影响**：

- Ascend 950DT/PR/A3/960：当前用 NCCL 值，**MFU 可能偏乐观 0.5-1 pp**
- B300：可能偏保守 0.5-1 pp

**修复**：把 `_OVERLAP` 改成 `dict[(gpu_family, op), float]` lookup，没匹配
fallback 到现行默认。需要给 Ascend / B200 / B300 各做一组实测校准。

---

### G5. autopick 候选不 sweep `ep / sp / hsdp_group_size`

**位置**：[`strategy_search._collect_sweep_candidates`](../llmperf/core/strategy_search.py#L533)

**现状**：

```python
for tp in tp_set:          # {1, 2, 4, 8}
    for zero in (1, 2, 3):
        for recompute in ("selective", "sublayer", "full"):
            for offload in (False, True):
                # ep, sp, hsdp_group_size 都用 auto_pick 推出的固定值
```

`ep` 完全锁死在 `auto_pick` 推的那个值（基于 `_largest_common_divisor_le` 启发），
但对 MoE 模型 ep 选择对 EP A2A 带宽利用率影响极大：

- ep=64 fits 在 switch_64 → 400 GB/s 内层
- ep=256 跨 4 个 switch_64 → 走 superpod_1024 + hier_switch_64 → 200 GB/s
- ep=1024 在 1 个 SuperPoD 内 → 200 GB/s
- ep > 1024 跨 SuperPoD → 50 GB/s 慢链

同理 `hsdp_group_size` 也是写死 (`auto_pick` 选 cap_in_fast_domain)，但实际
hsdp_g=64 vs 1024 在前面 [scripts/diag_hsdp_effect.py](../scripts/diag_hsdp_effect.py)
显示**iter 差 63 ms**（1.7%）。

**影响**：可能错过 MFU 高 1-3 pp 的配置。DSV3 autopick winner ep=256 已经较优，
但其它 MoE 模型 / 配置可能 winner 是 ep=64 + 不同 dp。

**修复**：把 `ep ∈ ep_set(model)` 加进 sweep 维度。代价：candidates 数 ~3×。
跑时间从 30 s → 90 s（接受）。

---

### G6. `DUALPIPE_OVERLAP_MULTIPLIER = 3.0` 仅 DSV3 paper 校准

**位置（v1，已删）**：`simulator.py:189`

```python
DUALPIPE_OVERLAP_MULTIPLIER = 3.0   # DSV3 paper §3.4 H800 实测 0.80 hide
```

**问题**：这个常数把"单 mb 的 compute"放大 3× 当作"等效 hide budget"，反映
DualPipe 双向流水让多 mb 之间 a2a 可以互相藏。3.0 是从 DSV3 paper 反推的：

- single-mb compute / nominal_a2a ≈ 0.30 (DSV3 在 H800 paper config)
- paper 报 hide = 0.80
- 0.80 / 0.30 ≈ 2.67 ≈ 3.0

对其他 schedule（ZB-1P / ZB-2P / interleaved 1F1B）这个乘数完全不同，但代码
里所有非默认 schedule 都用同一个 3.0。

**影响**：跑 V4 with ZB-2P 或 interleaved 1F1B 时，hide ratio 偏差未知（无校准
数据）。

**修复**：按 schedule 拆 `_DUALPIPE_MULTIPLIER`，至少标注 `# only calibrated for
dualpipe` 警告。

---

### G7. ZeRO-3 `MAX_HIDE = 0.85 / 0.40` 跨 outer cap 校准只对 RoCE

**位置（v1，已删）**：`simulator.py:196-197`

```python
ZERO3_MAX_HIDE = 0.85                # NCCL intra-superpod
ZERO3_MAX_HIDE_CROSS_OUTER = 0.40    # 跨 RoCE 50 GB/s 上限
```

**问题**：0.40 是"50 GB/s RoCE 上 chunked AG prefetch 物理事实"——但 950DT-DY 集群
RoCE 是 100 GB/s（×2），HWJ690 RoCE 还是 50 GB/s，B200 NVLink switch 8 卡内
900 GB/s。这条数字不能 one-size-fits-all。

**影响**：高带宽 RoCE / NVLink switch 集群 ZeRO-3 跨 superpod 时偏保守（应 >0.40）；
慢链路集群（A3 部分）偏乐观。

**修复**：把 cap 从绝对值改成 `f(outer_bandwidth)`，比如
`min(0.85, 0.40 × (outer_bw / 50e9))`。

---

## 低优先级（小影响 / 已部分补偿）

### G8. `ROOFLINE_P = 4.0` magic number

**位置**：[`op_model.py:61`](../llmperf/models/op_model.py#L61)

平滑参数没物理依据，纯调参。Roofline 论文用 p=∞（硬切），实测一般 p=2~4 都
OK。p=4 是"靠近硬切但有一点点平滑"，没问题但缺 doc。

### G9. PyTorch DDP bucket size 25 MB 硬编码

**位置**：[`parallel_mapper.py:319`](../llmperf/core/parallel_mapper.py#L319)

```python
bucket_count = max(1, int(per_rank_iter_bytes / 25e6))   # PyTorch DDP 默认
```

实际 HCCL bucket size 跟 PyTorch DDP 默认不同（Ascend 50 MB）；MindSpore 也不同。
影响：bucket_floor 估算精度。

### G10. `_JITTER` per op_class 写死

**位置（v1，已删）**：`simulator.py:_JITTER`

每个 op_class 写一个 jitter 系数（gemm: 1.05, alltoall: 1.40），但没硬件 / dtype
区分。FP8 GEMM 在 H100 比 BF16 jitter 高（量化噪声），当前模型一视同仁。

### G11. `tokens_per_sec_per_gpu` 用 `cluster.total_gpus` (packages)

**位置**：[`mfu.py:188`](../llmperf/metrics/mfu.py#L188)

chiplet 平台（A3 = 2 dies/package）报 per-package 而不是 per-die。注释说是有
意（"closer to user expectation"），但跟 MFU 用 per-die 不一致，dashboard 容易
误读。

### G12. `_compute_ep_a2a_physics_overlap` 物理 MAX_HIDE = 0.90 写死

**位置（v1，已删）**：`simulator.py:385`

```python
MAX_HIDE = 0.90    # chunked execution / sync points 让 100% 藏不可能
```

数字没硬件 / collective size 维度，但绝对值不极端，影响小。

---

## 还没扫到的层

- **op_model._UTIL_TABLE 的 `*` wildcard 项**：vector op (add/mul/loss/rope/
  moe_combine) 用 `(_, "*", "*"): 0.50` wildcard，没硬件特化——之前已在
  memory `project_vector_op_modeling_gap.md` 单独记
- **memory_model 的 `expert / (attn_dp × moe_ep)` 切分**：之前已讨论
- **strategy_validator 的 OOM 阈值（85% safe / 100% swap / >100% oom）**：经
  验值，没说明出处
- **comm_model 的 `comm_algo_efficiency` 单值因子**：每个 cluster 一个标量，
  实际不同 collective 在不同算法成熟度不同

---

## 建议修复顺序

1. **G2 (MFU 漏 muon/router) 跟 G1 (combine_hide single-mb)** —— 直接改 set /
   加 SINGLE_MB_CROSS_LAYER_HIDE 常数，10 行代码 + 2 个 unit test，对当前 autopick
   winner 影响立竿见影
2. **G3 (PP P2P / DP grad AR scope)** —— 跟 HSDP xgroup AR 修法同款，加 explicit
   scope+disable_hier，复用 [`doc/modeling/comm_placement.md`](comm_placement.md) Phase 1
   框架
3. **G5 (sweep ep)** —— 候选数 3×，跑时间增加可接受，可能找到更好的 winner
4. **G4 (NCCL vs HCCL hide 系数)** —— 需要 Ascend 实测校准数据，工作量大但准确性
   提升明显
5. **G6/G7** —— 等 G4 一起做（都是 hide ratio 校准范畴）
6. **G8-G12** —— bug fix backlog，不阻塞 MFU 估算准确性
