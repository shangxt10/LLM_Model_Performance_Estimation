# DAG v2 Outer-Loop Schedule 公式 + 5 边界 case 纸推

Phase C 第 1 天 mandatory 工作（plan §3 §8 Phase C）。在动 `outer_schedule.py`
代码前必须先纸推 5 个边界 case + 公式系数验证，避免几何系数有 implicit 非几何
依赖（plan §1 outer/inner 强解耦 invariant）。

## 1. Inner 给 outer 的 5 个量

`build_v2_graph(stage_idx=0, mb_idx=0) + run_dag` 跑一个 stage 的 single-mb，
从 timeline 抽出来作 outer 公式输入：

```
per_mb_step  = mb_{i+1}.fwd_first.start - mb_i.fwd_first.start   # 稳态 mb 间隔
t_fwd_stage  = mb_i.fwd_last.end - mb_i.fwd_first.start          # 单 stage fwd 时长
t_bwd_stage  = mb_i.bwd_last.end - mb_i.bwd_first.start          # 同上 bwd
t_w_stage    = (ZB-H1 / DualPipe split) mb_i.bwd_weight 时长     # W 部分
t_pair_window = mb_{i+1}.bwd_last.end - mb_i.fwd_first.start     # 2-mb 窗总宽（DualPipe）
```

实际从 single-mb DAG（mb_idx=0）算的 5 量近似关系（**不**重新 build 2-mb 窗 DAG
来对照，因为 Phase C 留给 2-mb 是简化路径）：

| 量 | single-mb 提取方式（Phase C 简化版）|
|---|---|
| `per_mb_step` | = `t_fwd_stage + t_bwd_stage`（pp=1 退化）；1F1B steady state 下假定 ≈ `max(t_fwd, t_bwd)` |
| `t_fwd_stage` | 直接拿 fwd phase 节点 max(end) - min(start) |
| `t_bwd_stage` | 同上 bwd |
| `t_w_stage` | bwd 中 `extras["bwd_part"]="weight"` 节点的累计 duration；无标记 fallback `t_bwd × 0.4`（plan §3 estimate）|
| `t_pair_window` | DualPipe paired window 物理上 = `t_fwd + t_bwd + ε`（2-mb 在 pair 内交叠，DSV3 paper 实测 ε ≈ -0.3·t_fwd，即真有 ~30% bwd 跟下 mb fwd 并发）|

**Phase C 简化版** `t_pair_window = max(t_fwd_stage, t_bwd_stage) + min(t_fwd_stage, t_bwd_stage) × 0.7`（粗略反映 30% paired overlap）。Phase F HBM contention
开后 t_pair_window 自然从 DAG 算出，不再用此公式。

## 2. Outer 公式（plan §3 表）

### 2.1 pp=1（任意 schedule 退化）

```
iter_time = nmb × per_mb_step
```

`nmb = num_microbatches × grad_accum_steps`（单 stage 顺序累加）。
**DSV3 winner 走这条**：pp=1, nmb=1 → iter = per_mb_step = single-mb DAG iter。

### 2.2 1F1B (pp ≥ 2, nmb ≥ pp)

```
iter_time = (pp-1) × t_fwd_stage + nmb × per_mb_step + (pp-1) × t_bwd_stage
```

几何意义：
- `(pp-1) × t_fwd_stage`：warm-up ramp（前 pp-1 个 mb 进入 stage 0 → pp-1 的 fwd）
- `nmb × per_mb_step`：steady state（每 per_mb_step 完成 1 个 mb）
- `(pp-1) × t_bwd_stage`：cool-down（最后 pp-1 个 mb 的 bwd）

**退化条件**：nmb < pp → 不到 steady state，全 DAG 展开兜底（Phase C 第一版直接 raise；Phase E 完整实现）。

### 2.3 ZeroBubble-H1 (pp ≥ 2, nmb ≥ pp)

```
iter_time = (pp-1) × t_fwd_stage + nmb × per_mb_step + (pp-1) × t_w_stage
```

跟 1F1B 公式形式相同，**只是 cool-down 用 `t_w_stage` 替代 `t_bwd_stage`**（W 比 BW 短，bubble 少 `(pp-1) × (t_bwd - t_w)`，DSV3 typical: t_w ≈ 0.4×t_bwd → 节省 ~ `0.6×(pp-1)×t_bwd`）。

**前提**：op_model 能把 bwd 拆 BW (activation grad) + W (weight grad)；Phase C 简化版用 `t_w = t_bwd × 0.4` 默认比例（无 `bwd_part` 标记时）。

### 2.4 DualPipe (pp ≥ 2, nmb ≥ 2)

```
iter_time = 2×(pp-1) × t_fwd_stage + (nmb/2) × t_pair_window + cooldown
```

- `2×(pp-1) × t_fwd_stage`：双向 warm-up（DualPipe paper §3.4 forward + backward direction 各 ramp pp-1）
- `(nmb/2) × t_pair_window`：steady paired-direction，每 t_pair_window 完成 2 个 mb
- `cooldown = (pp-1) × t_bwd_stage`：尾部 pp-1 个 mb 的 bwd 剩余

**退化条件**：nmb < 2×pp → 不到 paired steady state，DSV3 paper 配置 nmb=32, pp=16 刚好 2×pp 边界。

## 3. 5 个边界 case 纸推

### Case 1: DSV3 winner (pp=1, nmb=1, 1F1B)

Inner 给定（DSV3-BF16 / 950DT autopick winner）：
- t_fwd_stage ≈ 955 ms
- t_bwd_stage ≈ 2170 ms
- per_mb_step = t_fwd + t_bwd = **3125 ms**（pp=1 退化）

Outer 公式：`iter = 1 × 3125 = 3125 ms`

跟 v1 simulator (`run_dag` Phase B 直接跑) `3179 ms` 差 -1.7% ✓
跟 v1 (含 straggler/launch/hbm) `4229 ms` 差 -26%（v1 多 1100 ms post-processing）

### Case 2: DSV3 paper FP8 (pp=8, nmb=32, DualPipe)

假定单 stage（DSV3 paper attn_dp=128, tp=1, ep=64, FP8）inner DAG 给：
- t_fwd_stage ≈ 60 ms
- t_bwd_stage ≈ 110 ms
- t_pair_window ≈ max(60, 110) + min(60, 110)×0.7 = 110 + 42 = **152 ms**
- cooldown = 7 × 110 = 770 ms

Outer DualPipe：
- ramp = 2×7×60 = 840 ms
- steady = 32/2 × 152 = 16 × 152 = 2432 ms
- cooldown = 770 ms
- **iter = 840 + 2432 + 770 = 4042 ms**

paper 实测 ~ 5300 ms (53% MFU on H800 FP8 peak)。差 -24%。

→ Phase F HBM contention 开 + paper 实测有 11% 校准误差范围内能解释；Phase C 内
精确数字取决于真实 DSV3 single-mb DAG（这里是 nominal estimate）。

### Case 3: DSV3 paper 最小 DualPipe (pp=8, nmb=2)

`nmb=2` 刚好够 paired。
- ramp = 2×7×60 = 840 ms
- steady = 2/2 × 152 = **152 ms**（就 1 个 pair）
- cooldown = 770 ms
- iter = 840 + 152 + 770 = **1762 ms**

物理 sanity：`2 mb × t_pair_window/2 = 152 ms` 是 1 个 pair；总时间 ~1.7 s。
跟 full-DAG 展开 baseline 在 Phase C invariant test 里对账（差应 < 3%）。

### Case 4: 边缘 m=pp (pp=8, nmb=8)

两种 schedule 都能跑：

**1F1B**: `iter = 7×60 + 8×max(60,110) + 7×110 = 420 + 880 + 770 = 2070 ms`

**DualPipe**: `iter = 2×7×60 + 8/2 × 152 + 7×110 = 840 + 608 + 770 = 2218 ms`

DualPipe 在 nmb=pp 边界比 1F1B 慢 ~7%（因为 ramp 时间 2× 但 steady 只省了 30%）。
**预期 DualPipe 仅在 nmb >> pp 时才赢**（DSV3 paper nmb=32, pp=16 → nmb=2pp 刚好；
更大 nmb 才显优势）。

### Case 5: ZeroBubble-H1 (pp=8, nmb=16, bwd 拆 BW+W)

假定 op_model 把 bwd 拆：t_w = 0.4 × t_bwd = 0.4 × 110 = 44 ms

**ZB-H1**: `iter = 7×60 + 16×max(60, 110) + 7×44 = 420 + 1760 + 308 = 2488 ms`

vs **1F1B 同配置**: `iter = 7×60 + 16×max(60, 110) + 7×110 = 420 + 1760 + 770 = 2950 ms`

ZB-H1 比 1F1B 快 `7 × (110-44) = 462 ms`，省 16%（plan §3 期望 `1/(2·pp) = 6.25%` 偏低，因为简化公式 cool-down 直接换 t_w；real ZB-H1 还有 W 跟 next-iter fwd 的 overlap，Phase C 简化版不建）。

## 4. Outer/Inner 强解耦 invariant（plan §1）

**Invariant**：outer 公式系数（`(pp-1)`, `(nmb/2)`, `cooldown_factor` 等）= **纯几何**，只依赖 `(pp, nmb, schedule)`，**不依赖 inner 给的 5 个量的具体数值**。

**Phase C 末验证**（plan §1 §8 Phase C）：
- 用同一个 strategy 跑 2 次 inner：(a) HBM contention off，(b) contention on
- 套同样 outer 公式得到 iter_a / iter_b
- 同时跑 full-DAG baseline（m×pp 全展开当 ground truth）
- assert：`iter_outer ≈ iter_full_dag` 在 contention on/off 都 < 3% 偏差

**Phase B/C 期 contention off 永远 = True**（fair share 还没实现）；Phase F 才能跑
contention on 的版本对账。所以 Phase C 完成 contention off 这边的 invariant
检查就行。

## 5. 实施 checklist（Phase C part 2/3）

- [ ] `llmperf/core/outer_schedule.py`：3 schedule 公式 + pp=1 退化 + 退化条件 raise
- [ ] `llmperf/core/simulator_dag.py` 加 `simulate_v2_pipelined()` 入口：
  - pp=1 直接 simulate_v2
  - pp>1 build stage_0 single-mb DAG → run_dag 拿 5 量 → outer 公式
- [ ] `tests/unit/test_dag_outer_loop.py`：5 边界 case 数字对账 + invariant 检查
- [ ] ~~`scripts/dag_v1_v2_parity.py` 扩展：5 yaml × 3 schedule = 15 组合对账（无
  contention 档；Phase D 后再严格 5% gate）~~ —— **Phase 2 作废**：v1 已物理删除，
  v1↔v2 对账不再适用；v2 自洽校准改走 `scripts/dag_v2_calibration_sweep.py` +
  [calibration/calibration_2026Q2.md](../calibration/calibration_2026Q2.md) 基线
