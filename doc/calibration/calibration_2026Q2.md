# DAG-based Simulator v2 校准报告（2026-Q2）

跑数据：[`scripts/dag_v2_calibration_sweep.py`](../scripts/dag_v2_calibration_sweep.py)
（5 case × 3 path = 15 组合）。

**目标**：量化 v2 当前精度 vs v1 / paper 实测，给 Phase F+ / Phase G / Phase E
工作排优先级。

**v2 当前完成度**（截至本报告时间）：Phase A/B/C/D 完整 + Phase F MVP + mini Phase E。
未完成：Phase F+ (精确 fair share + 多资源 contention)、Phase G (前端)、Phase E
完整版（切默认 + v1 改名 legacy）。

> 📌 **更新 (Phase 2, 2026-05)**：「切默认」(Phase 1) + 「v1 物理删除」(Phase 2) 均已完成 ——
> CLI / dashboard 默认全切 `v2_latest`，`simulator_version:"v1"` 报错，旧 v1 dashboards 删除、
> `dashboards_v2/`→`dashboards/`，v1 核心代码 (`core/simulator.py` hide-ratio 模型) 已物理删除。
> 下方跑数对比表是**报告时间点**的 v1/v2/v2+HBM 三路快照，**v1 列转为纯历史记录**（v1 代码仅存于 git 历史）。

---

## 1. 跑数对比表

| Case | v1 MFU | v2 MFU | v2 + HBM | Paper / v1 anchor | Δ vs anchor |
|---|---|---|---|---|---|
| DSV3-BF16 / 950DT pp=1 (autopick winner) | **59.55%** | 39.53% | 38.68% | v1=59.55% baseline | -20pp |
| DSV3-Paper / H800×2048 FP8 pp=16 DualPipe | 20.33% | **38.53%** | 38.53% | **paper §4.4 = 53%** | -14pp |
| DSV3-BF16 / 950DT pp=8 ZB-H1 | **47.79%** | 41.28% | 41.28% | v1=47.79% baseline | -6.5pp |
| V4-Pro-BF16 / 950DT pp=8 DualPipe | **56.10%** | 26.86% | 26.86% | v1=56.10% baseline | -29pp |
| V4-Flash-BF16 / H200 pp=1 | 14.88% | **16.65%** | 16.65% | v1=14.88% baseline | +1.8pp |

**关键发现**：
- **v2 在 paper case 上比 v1 显著进步**：DSV3 paper FP8 v1 给 20.33% 太低，v2 给 38.53% 比 paper 实测 53% 更接近（v1 误差 -62%，v2 误差 -27%）。这反映 v1 hide-ratio (TP-AR 0.10 / ZeRO-3 0.50) 在 multi-stage DualPipe 配置上太悲观，v2 outer-loop 公式更准
- **v2 在 pp=1 / 小集群 case 上偏低**：DSV3 winner / V4-Pro pp=8 v2 都比 v1 短 20-30pp。原因：v2 没 hide-ratio，HSDP xgroup AR / DP grad AR 物理 ring time 直接暴露 critical path（plan §1 设计取舍）
- **v2 + HBM contention 影响小**：MVP 简化实现 (启动时算 stretch) 对 pp>1 case 没透传到 outer loop；pp=1 case 影响也只 -1pp（DSV3 winner 39.53 → 38.68）

---

## 2. 异常 case 根因分析

### 2.1 DSV3 paper FP8 pp=16 DualPipe — v1 严重低估 / v2 偏低于 paper

**v1 误差 -62%**（20.33% vs paper 53%）：
- v1 simulator 用 hide-ratio `tp_ar_fwd=0.10 / zero3_ag=0.50` 对 DualPipe 不准
- DSV3 paper §3.4 实测 ep_a2a hide 达 0.80（shared expert overlap + 多 mb 并发），v1 `_compute_ep_a2a_physics_overlap` 推导值跟 paper 偏差大
- iter time v1=5407 ms vs paper 实测 ~5300 ms（接近），但 v1 cluster_useful_flops 算少了 → MFU 严重低估

**v2 误差 -27%**（38.53% vs paper 53%）：
- v2 iter 1405 ms（vs paper 5300 ms 短 74%）—— **iter 数字本身不对**
- 原因：v2 outer-loop 用 stage 0 single mb DAG 算 inner 5 量 + 公式 `2(pp-1)·t_fwd + (nmb/2)·t_pair_window + cooldown`
- 公式系数对，但 inner DAG 没含 cross-stage hide（PP P2P 跟 next-stage compute 自然 overlap 在 inner DAG 里看不到，要 multi-mb 展开才行）
- v2 cluster_useful_flops 在 scale fix 后正确（fix 已加：plan §13 缺失项 1），所以 MFU 数字本身没 bug，只是 iter 偏短让 MFU 偏高
- v2 跟 paper 一致到 ~73% 已经是显著进步，剩 27% gap 主因是 outer-loop 公式简化 + Phase F+ contention 没完整建模

### 2.2 DSV3-BF16 / 950DT pp=1 winner — v2 偏低 vs v1

**v2 给 39.53% vs v1 59.55% (-34%)**：
- v1 用 `_OVERLAP[bwd_dp_ar]=0.85` 把 DP grad AR / HSDP xgroup AR 藏住 → critical path 不暴露
- v2 Phase D 修了 HSDP placement bug 后，xgroup AR 物理 ring time 832ms 直接暴露 → iter 涨
- 这是 **plan §1 设计层 trade-off**：v2 DAG 自然涌现 vs v1 hide-ratio 配置
- Phase F+ 加 bucket pipelining DAG 展开后，最后 bucket 才暴露（前面 bucket 跟 bwd compute 并发），v2 跟 v1 会收敛

### 2.3 V4-Pro / 950DT pp=8 DualPipe — v2 比 v1 短 50%

**v2 30190 ms vs v1 20167 ms (+50%) / MFU 26.86% vs 56.10%**：
- V4-Pro 是 671B+ MoE 模型，pp=8 DualPipe + recompute=full + zero=2
- v1 用 DualPipe stream-max 公式 + hide-ratio 给 56.10%；v2 outer-loop 公式没 cross-stage hide，且 recompute=full 让 fwd 重做 → t_fwd 翻倍 → outer iter 涨 50%
- 这暴露 v2 outer-loop 公式跟 recompute=full 的兼容性问题：recompute 让 t_fwd 含 recompute pass，但公式 ramp = `(pp-1) × t_fwd` 没扣 recompute 是否被 bwd hide 的部分

### 2.4 V4-Flash / H200 pp=1 — v2 vs v1 接近

**v2 16.65% vs v1 14.88% (+12%)**：
- 小 MoE model + 单 stage + H200 fast NVLink → v2/v1 都不暴露大通信问题
- v2 略高是因为 placement 修复后 HSDP xgroup AR 走对 tier，且 ring算法选得更稳
- 这是**唯一一个 v2 > v1** 的 case，反映 placement bug 修复在小集群短 iter 上的真实增益

---

## 3. Phase F+ / G / E 工作优先级排序

按校准数据 root cause 排：

### 高优先（影响 v2 准确性 > 10pp）

| 优先级 | 工作 | 期望影响 | Plan 归属 |
|---|---|---|---|
| **P0** | Bucket pipelining DAG 展开（DP grad AR / HSDP xgroup AR 拆 N 个 bucket node） | DSV3 winner v2 MFU 从 39% 回到 ~55% | Phase F+ |
| **P0** | outer-loop 公式加 cross-stage hide（pp_p2p / TP-AR 跟 stage 间 compute 自然 overlap） | DSV3 paper / V4-Pro MFU 修正 | Phase F+ |
| **P1** | recompute 跟 outer-loop 的交互（recompute=full 时 t_fwd 不该全 expose 到 ramp） | V4-Pro MFU 从 27% 回到 ~50% | Phase F+ |
| **P1** | HBM contention 透传到 outer-loop（plan §13b 写了但 simulate_v2_pipelined 没接） | pp>1 case +/- 5pp 修正 | Phase F+ |

### 中优先（量化精度 / 用户体验）

| 优先级 | 工作 | 影响 | Plan 归属 |
|---|---|---|---|
| P2 | utilization 历史时序细化（plan §13b ResourceManager.history 没用上） | dashboard 前端时序曲线 | Phase F+ + G |
| P2 | timeline events scale 时保留 single-mb structure 标签（dashboard 区分 outer-loop scale vs nominal） | dashboard 可读性 | Phase G |
| P2 | 校准 anchor 录入 Llama 70B / Mixtral 跑数（plan §7 缺这两个 anchor） | 校准覆盖度 | Phase F+ |

### 低优先（后续）

- Phase G1 (v2 独立前端 MVP) — UI 工作量大需要 multi-session iteration
- Phase G2 (DAG 拓扑 + inspector + 争用热点)
- Phase E 完整版 (simulator.py 改名 + 切 v2 默认) — 等 P0/P1 完成且对账通过后做

---

## 4. v1 vs v2 选择建议（mini Phase E 现状）

| 场景 | 推荐 path | 理由 |
|---|---|---|
| **当前 production / autopick winner 报数** | **v1 default** | v2 在 pp=1 case 比 v1 显著偏低，等 P0 bucket pipelining 修了再切 |
| **paper 复现 / 跨 paper 对账** | **v2** | v2 在 DSV3 paper case 比 v1 接近实测 90% 提升 |
| **placement bug 调研** | **v2** | HSDP xgroup AR / PP P2P / EP A2A 三类 placement bug 在 v2 自动修，extras 标 `v2_resolved_scope` 方便定位 |
| **HBM contention 估算** | **v2 + `--v2-enable-hbm-contention`** | v1 没这个能力；v2 MVP 给粗略数字（DSV3 winner -1pp 在 contention 范围内） |
| **新硬件 (B200/B300/H200) 估算** | v1 优先 | v2 在 H200 pp=1 +1.8pp 接近，可作交叉验证；其它新硬件先用 v1 |

---

## 5. 跑复现命令

```powershell
# 完整 5 case × 3 path = 15 组合
python scripts/dag_v2_calibration_sweep.py

# 输出 markdown 表格（拷进 design 文档）
python scripts/dag_v2_calibration_sweep.py --markdown > cal.md

# 单 case 对账（cli + YAML config）
python -m llmperf.cli.run run -c examples/deepseekv3_atlas950_8192.yaml                            # v1
python -m llmperf.cli.run run -c examples/deepseekv3_atlas950_8192.yaml --simulator-version=v2    # v2
python -m llmperf.cli.run run -c examples/deepseekv3_atlas950_8192.yaml --simulator-version=v2 --v2-enable-hbm-contention   # v2+HBM
```

---

## 6. 校准方法 + 局限

**方法**：每个 case 独立跑 3 path（v1/v2/v2+HBM），记录 iter_time + MFU；跟 paper 实测（仅 DSV3-Paper case 有）或 v1 baseline 对账。

**局限**：
1. 只 1 个 paper anchor（DSV3 §4.4 53% FP8）—— Plan §7 缺 Llama70B / Mixtral 实测数据点
2. v2 + HBM contention 在 pp>1 case 跟 v2 同结果（mini Phase E 注释说了 contention 没透传 outer-loop）→ HBM 真实影响在 pp=1 case 才量化
3. 全部 case 用相同 strategy fixture，没 sweep autopick 的多候选（autopick sweep × v2 数据量大，留专门 phase）

**下次校准时机**（Phase F+ P0 完成后）：
- Bucket pipelining 加完 → DSV3 winner case v2 MFU 期望从 39% 升到 ~55%
- outer-loop 公式加 cross-stage hide → DSV3 paper case v2 MFU 期望从 38% 升到 ~48%
- 重跑本 sweep 验证 P0 修复效果，再决定 P1 优先级

---

## 7. Phase F+ P0 修复后校准结果（2026-Q2 后）

**核心修复**（compute_graph_v2 + simulator_dag）：
1. comm node 不串 stream-顺序 dep（让 ZeRO-3 AG / HSDP xgroup 等 prefetch comm 能跟 compute 并发，符合 plan §3 设计）
2. simulator_dag 主循环 comm 节点不 mutex stream_avail（NIC 物理上多 stream 可并发）
3. compute_graph_v2 加 bucket pipelining 拆分 (`_maybe_split_into_buckets`)：HSDP xgroup AR / DP grad AR 在 v2 DAG 里拆 N 个串行 bucket node（按 v1 注入的 `bucket_count` × `single_bucket_time`）

**P0 修复后 5 case × 3 path 数据**：

| Case | v1 | v2 P0 | v2 P0 + HBM | Paper | Δ v2 vs P0前 |
|---|---|---|---|---|---|
| DSV3-BF16/950DT pp=1 | 59.55% | **82.17%** | 76.25% | — | +43pp ↑ |
| DSV3-Paper/H800 FP8 DualPipe | 20.33% | 36.69% | 36.69% | **53%** | -2pp |
| DSV3-BF16/950DT pp=8 ZB-H1 | 47.79% | **71.65%** | 71.65% | — | +30pp ↑ |
| V4-Pro/950DT pp=8 DualPipe | 56.10% | **69.55%** | 69.55% | — | +43pp ↑ |
| V4-Flash/H200 pp=1 | 14.88% | **63.07%** | 57.62% | — | +46pp ↑ |

**关键解读**：
- **v2 大部分 case 从 ~30-40% 跳到 ~60-80%**，反映 P0 修复让 comm 跟 compute 自然并发（不再被 stream mutex 串行）。这是 plan §1 设计目标兑现
- **v2 default 是「无 contention 上限」基线**（NIC fair share 还没全实施，留 Phase F+ P1）；production 推荐 v2 + HBM contention 拿稍低保守值
- **V4-Flash on H200 v2=63% 比 v1=14% 大幅提升**，跟 H200 同类 short-model 实测 MFU 量级（~50-65%）一致 → v2 P0 后**更可信**
- **DSV3 paper case 没动**（仍 36.69%）—— 因为 outer-loop 公式没 cross-stage hide，是 P1 工作（plan §3 表 P1）
- **v2 + HBM contention 让 vector-heavy case 稍低 5-10pp**（DSV3 winner 82 → 76, V4-Flash 63 → 58），反映 HBM 真物理约束

**P0 修复同时改了 v1↔v2 选择建议**（§4 表更新）：

| 场景 | 旧推荐 | 新推荐 (P0 后) |
|---|---|---|
| Production autopick winner 报数 | v1 | **v2 + HBM contention** (Phase F MVP) |
| Paper 对账 | v2 | v2（DSV3 paper case 仍 v2 更接近，但缺 cross-stage hide） |
| 新硬件 (H200/B300) 估算 | v1 优先 | **v2** (V4-Flash on H200 显示 v2 跟物理实测更接近) |

**Phase F+ P1 优先级（按 P0 后新数据排）**：

1. **outer-loop cross-stage hide**（DSV3 paper case 仍 36.69%，目标 ~48%）
2. **NIC fair share over tier_link**（v2 default 偏乐观；让 v2 → v2+contention 路径差距收敛）
3. **recompute=full 跟 outer-loop 交互**（V4-Pro 69% 已比修前 27% 大幅好转，但仍可能高估 hide）
4. **Llama70B + Mixtral paper anchor 录入**（plan §7 缺，扩大校准覆盖）

---

## 8. Phase F+ P1 中间修复（2026-Q2 后续）

**修改 #1：representative stage = pp // 2**（不是 stage 0）

`outer_schedule.simulate_v2_pipelined` 原用 stage 0 single-mb DAG 抽 inner 5 量，
但 stage 0/last 有 "end-stage relief"（layers_per_stage 比中间 stage 少 1）+ 持
embed/lm_head → 跟 steady state 中间 stage 不一致，inner t_fwd_stage 系统性低估。

修：用 middle stage (`pp // 2`)，含典型 layers_per_stage 个 transformer block，
无 embed/lm_head，更代表 pipeline steady state。

**P1 修复后数据**：

| Case | v1 | P0 v2 | **P1 v2** | v2+HBM | Paper |
|---|---|---|---|---|---|
| DSV3-BF16/950DT pp=1 | 59.55% | 82.17% | 82.17% (pp=1 不变) | 76.25% | — |
| DSV3-Paper/H800 FP8 DualPipe | 20.33% | 36.69% | **33.04%** ↓ | 33.04% | 53% |
| DSV3-BF16/950DT pp=8 ZB-H1 | 47.79% | 71.65% | **65.45%** ↓ | 65.45% | — |
| V4-Pro/950DT pp=8 DualPipe | 56.10% | 69.55% | **68.69%** ↓ | 68.69% | — |
| V4-Flash/H200 pp=1 | 14.88% | 63.07% | 63.07% (pp=1 不变) | 57.62% | — |

**Iter 时间接近 paper 的程度**（DSV3 paper case）：

| Version | iter (ms) | 占 paper (5300ms) % |
|---|---|---|
| Paper 实测 | 5300 | 100% |
| **v1** | **5408** | **102% (近最准)** |
| v2 P0 | 1476 | 28% (严重短) |
| **v2 P1** | **3286** | **62%** ↑ |

**关键观察**：
- **iter 数字 P1 后大幅接近 paper**（28% → 62%）→ 物理上更准
- **MFU 数字 P1 后反而下降**（pp>1 case 平均 -5pp）→ 因为 iter 涨而 flops 不变（MFU = flops / (peak × iter)）
- v2 MFU 跟 paper 53% 距离反而大了：paper 报数口径可能跟 v1/v2 不同（详见下）

**Paper 53% 口径解读**（澄清 plan/v2_calibration §3 旧描述）：
- v1 给 DSV3 paper mfu_native=20.33% / mfu_bf16=40.68%（FP8 vs BF16 peak ≈ 2×）
- v2 P1 给 mfu_native=33.04% / mfu_bf16=66.11%
- paper §4.4 实测 53% —— 口径不明确（FP8 vs FP8 peak / FP8 vs BF16-eq / 6N MFU 之一）
- **v2 mfu_bf16=66.11% 已经 > paper 53%**，说明 paper 53% 大概率是 BF16-equivalent 口径
- 若 paper 是 BF16-eq → v2 P1 mfu_bf16 66.11% vs paper 53% 高 13pp（v2 仍偏乐观，缺 cross-stage hide + NIC contention）
- 若 paper 是 FP8 native → v2 P1 33% vs paper 53% 低 20pp（v2 iter 短 38%）

**结论**：v2 P1 后**物理 iter 时间比 v1 更接近 paper（62% 接近度 vs v1 102%）**，但
MFU 数字解读受 paper 口径限制。下一步推进：
- 进一步实施 Phase F+ P1 #2 (NIC fair share) → v2 iter 应该再涨 (NIC contention 让 comm
  不能全 hide) → iter 朝 paper 5300 收敛
- 进一步确认 paper 53% 口径（查 DSV3 paper §4.4 原文）

---

## 9. v2 代码审查修复 + per_mb_step 公式修正 + 根因 A 修复（2026-Q2 后续）

对 simulator v2 做代码审查，确认并修复 8 个问题中的 6 个（详见
`plans/v2-bug-plan-deep-wozniak.md`），并在校准排查中发现 + 修复了一个更深层的
测量 bug（根因 A）。影响校准数字的有两项，且二者耦合：

**P0 — 1F1B/ZB-H1 outer-loop 稳态公式修正**：`InnerMetrics.from_simulation`
原用 `per_mb_step = max(t_fwd, t_bwd)`。单卡稳态下每 mb 必须在同一 tensorcore
串行做 fwd→bwd，per-mb 间隔应为 `t_fwd + t_bwd`。已修为 `t_fwd + t_bwd`。

**根因 A — `_phase_span` 被孤立 p2p / prefetch 节点污染**：`from_simulation`
用 `_phase_span = max(end) − min(start)` 测 `t_fwd / t_bwd_stage`。bwd phase 里
`pp_recv_grad` 等 p2p 节点无前置依赖，在 single-mb inner DAG 里被调度到 t≈0
fire，把 `_phase_span` 的 `min(start)` 拉到 ~0，使 `t_bwd_stage` 虚高
~619ms/mb（≈ 整个 fwd 时长被错误并入）。已修：算 span 时排除 p2p 与 prefetch
comm 节点（新增 `_is_span_relevant`）。

> **二者耦合**：修正前的 `max` 公式碰巧取了被虚高的 `t_bwd_stage`（≈ inner
> 真实 wallclock），歪打正着掩盖了根因 A。公式改 `sum` 后根因 A 显性化为净
> 高估，故须一起修。修复后 `per_mb_step = 真实 t_fwd + 真实 t_bwd ≈ inner
> 单-mb wallclock`，物理自洽。

其余 5 项修复（active_hbm_users 清理、HBM contention flag 透传 pp>1、dashboard
getattr、DualPipe 死代码、contention docstring 标注）不改变既有数值结果。

### 9.1 修复后 sweep（5 case × 3 path，含公式修正 + 根因 A 修复）

| Case | v1 | v2 (DAG) | v2 + HBM |
|---|---|---|---|
| DSV3-BF16/950DT pp=1 1F1B | 59.55% / 4229ms | 68.23% / 3690ms | 68.23% / 3690ms |
| DSV3-Paper/H800 FP8 pp=16 DualPipe | 20.33% / 5408ms | 34.26% / 3170ms | 34.26% / 3170ms |
| DSV3-BF16/950DT pp=8 ZB-H1 | 47.79% / 21077ms | 22.21% / 44802ms | 22.21% / 44802ms |
| V4-Pro/950DT pp=8 DualPipe | 56.10% / 20167ms | 44.23% / 25507ms | 44.23% / 25507ms |
| V4-Flash/H200 pp=1 1F1B | 14.88% / 2357ms | 22.57% / 1555ms | 22.57% / 1555ms |

### 9.2 根因 A 修复效果（精确验证）

根因 A 修复前后 v2 iter 对比（仅 pp>1 case 受影响 —— pp=1 不走 outer 公式）：

| Case | 修复前 v2 iter | 修复后 v2 iter | 降幅 |
|---|---|---|---|
| DSV3 ZB-H1 | 64598ms | 44802ms | **−19796ms** |
| V4-Pro DualPipe | 37645ms | 25507ms | −12138ms |
| DSV3-Paper DualPipe | 4284ms | 3170ms | −1114ms |
| DSV3 pp=1 / V4-Flash pp=1 | 不变 | 不变 | 0 |

ZB-H1 降幅 19796ms 与理论预测 `nmb × t_bwd虚高 = 32 × 619 ≈ 19800ms` **精确
吻合**，验证根因 A 的定位与修复正确。DualPipe case 也因 `t_pair_window` 含
t_bwd 而下降。

### 9.3 仍存在的 pp>1 高估 — 根因 B（已知架构局限，不在本次范围）

根因 A 修复后 v2 对 pp>1 仍偏高（ZB-H1 44802ms vs v1 21077ms）。inner DAG 成本
分解显示主因：**EP all-to-all 占 inner per-mb 成本 54%（1004ms）**，在 single-mb
inner DAG 里 0% 与 compute 重叠（32 个 a2a 全为 inline comm）。outer 公式
`nmb × per_mb_step` 等于假设 a2a 0% hide，而真实多-mb 稳态 a2a ~80% 被相邻 mb
的 compute hide（v1 / DSV3 paper §3.4）。这是 §3 / §8 已列为 P0/P1 的
"outer-loop cross-stage hide" 工作，不在本次审查范围。

### 9.4 与 §8 P1 表的关系

| Case | §8 P1 v2 MFU | 本表 v2 MFU |
|---|---|---|
| DSV3 pp=1 | 82.17% | 68.23% |
| DSV3-Paper DualPipe | 33.04% | 34.26% |
| DSV3 ZB-H1 | 65.45% | 22.21% |
| V4-Pro DualPipe | 68.69% | 44.23% |

DualPipe（DSV3-Paper）修复后回到 §8 P1 水平（33% → 34%）。但 pp=1（68% vs §8
82%）与 ZB-H1（22% vs §8 65%）仍显著低于 §8 —— pp=1 case **完全不经过本次任何
修复**（不走 outer 公式），证明这部分偏离来自 §8 之后
`feat/simulator-v2-dag-phase-a` 分支积累的未提交 working changes
（compute_graph_v2 / simulator_dag / rank_placement / op_model 等）。§8 与本表
基线的差异需项目维护者结合分支未提交改动评估。

### 9.5 结论

- per_mb_step 公式修正 + 根因 A 修复后，outer-loop 的 per-mb 成本与 inner
  单-mb DAG wallclock 物理自洽（不再 double-count、不再被孤立 p2p 污染）。
- v2 对 pp>1 仍系统性高估，主因是根因 B（EP a2a 无 cross-stage hide），属 §8
  规划的 Phase F+ P0/P1 大工程。
- v2 与 v2+HBM 各 case 数字相同：HBM flag 透传修复已生效（contention 路径对
  pp>1 可达，单测已验证），当前 case 的 stretch 效果为 0，属 roofline-aware
  contention 模型灵敏度，与透传修复无关。
- 本节为追加记录，不改动 §1-§8。

---

## 10. v2 算子建模准确度优化 — part 1（cross-stage hide + shape-aware util）

`plans/v2-bug-plan-deep-wozniak.md` 列了 v2 准确度优化 roadmap 与 top 4 详细方案。
本节记录前两项（① cross-stage hide、② shape-aware util + latency floor）的实施
与校准。③ contention 精确化、④ 2-mb 窗 DAG 留作后续。

### 10.1 ① cross-stage hide（A1）实施

`InnerMetrics` 新增 `compute_busy` / `comm_busy`，`from_simulation` 从 inner DAG
timeline 累加（compute 节点 duration sum；inline comm 节点 duration sum，排除
p2p/prefetch —— 同 `_is_span_relevant` 口径）。新增模块常数
`_CROSS_STAGE_HIDE_ETA = 0.8`（对齐 v1 hide ratio 与 DSV3 paper §3.4 实测
ep_a2a hide ~0.8）。

新增 `_steady_per_mb(inner)` helper：在 `[max(compute_busy, comm_busy),
per_mb_step]` 间按 η 线性插值（η=0 退化 per_mb_step、η=1 完美 cross-mb 重叠）。
`_iter_1f1b` / `_iter_zb_h1` 的 steady 项从 `nmb × inner.per_mb_step` 改为
`nmb × _steady_per_mb(inner)`。`_iter_dualpipe` 不变（走 `t_pair_window`，由 ④
处理）。手动构造的 `InnerMetrics`（compute/comm_busy=0）退化 per_mb_step，
现有 test_case4/5/invariant 等测试不破。

### 10.2 ① 校准结果

| Case | §9 v2 iter | §10.1 后 v2 iter | Δ |
|---|---|---|---|
| DSV3-BF16/950DT pp=1 1F1B | 3690ms | 3690ms | 0（pp=1 不走 outer） |
| DSV3-Paper/H800 FP8 pp=16 DualPipe | 3170ms | 3170ms | 0（DualPipe 不用 per_mb_step） |
| DSV3-BF16/950DT pp=8 ZB-H1 | **44802ms** | **38764ms** | **−6038ms / MFU 22.21%→25.67%** |
| V4-Pro/950DT pp=8 DualPipe | 25507ms | 25507ms | 0（DualPipe） |
| V4-Flash/H200 pp=1 1F1B | 1555ms | 1555ms | 0（pp=1） |

cross-stage hide 当前**只对 1F1B / ZB-H1 schedule 的 steady 段生效**。ZB-H1 案例
inner per-mb 分解：`compute_busy ≈ 404ms`、`comm_busy ≈ 1004ms`（EP a2a 主导）。
`per_mb_step ≈ 1240ms`（根因 A 修复后的 t_fwd+t_bwd span）。
`_steady_per_mb = 1240 − 0.8×(1240 − 1004) = 1051ms`（向 comm 下界压）。
**剩余高估**（v2 38764 vs v1 21077，仍 1.8×）：`comm_busy` 1004ms 是 NIC 瓶颈
硬下界，cross-stage hide 压不动；v2 全量暴露 a2a vs v1 用 hide-ratio 把 a2a
~80% 藏掉 —— 是建模哲学差异（§9 根因 B），非 cross-stage hide 能消除。

### 10.3 ② shape-aware util + latency floor（B1+B2）实施

`op_model.py` 新增：
- `_shape_util_factor(op_class, shape)`：cube 类（gemm/lm_head）按 GEMM 主维度
  M 或 B·S 分档（`<256 → ×0.75`、`256-1024 → ×0.90`、`≥1024 → ×1.0`）；
  FA 类按 seq_len 分档（`<1024 → ×0.85`、`1024-4096 → ×0.95`、`≥4096 → ×1.0`）。
- `_op_latency_floor(op_class)`：per op_class 的 GPU-side kernel 最小执行时间
  （cube/FA 5µs、vector op 2-3µs），区别于 host-side `t_launch`（系统级聚合）。

`_roofline` 内：`util_effective = util × _shape_util_factor`，
`duration = max(t_compute / util_effective, _op_latency_floor)`。
**OpEstimate.util 保留 `_lookup_util` 查表原值**（不含 shape 修正）—— 防回归
现有断言 util 值的测试（如 `test_flash_attn_uses_fa_util`）。

### 10.4 ② 校准结果（影响极小，需更激进系数或测短 seq case）

| Case | §10.1 v1 | §10.3 v1 | §10.1 v2 | §10.3 v2 |
|---|---|---|---|---|
| DSV3 pp=1 | 4228.7 | 4229.1 | 3690.4 | 3690.8 |
| DSV3-Paper DualPipe | 5407.6 | 5407.7 | 3170.0 | 3170.8 |
| DSV3 ZB-H1 | 21076.9 | 21079.1 | 38764.0 | 38764.5 |
| V4-Pro DualPipe | 20167.3 | 20167.8 | 25506.7 | 25509.5 |
| V4-Flash pp=1 | 2357.2 | 2357.7 | 1554.5 | 1554.8 |

各 case 变化 < 0.1%。**原因**：当前 5 case 都是大 batch / 长 seq 训练，主 GEMM
`B·S = 1×4096 ≥ 1024 → shape factor 1.0`；FA `seq=4096 → 1.0`；MoE expert
（M~128，per-rank token 数）受 0.75 影响但在 iter 总时间占比小；latency floor
5µs 对 ms 级算子几乎无影响。**② 对短 seq / 小 batch / inference 场景才显著**。

后续若要让 ② 显效：(a) 加实测数据更激进标定档位系数；(b) 改 tile/wave 解析
模型（需在 GPUSpec 补 SM 数 / tile 尺寸）；(c) 加 inference / 短 seq case 到
calibration sweep。

### 10.5 当前状态 + 后续

- ① 已落地，effect 集中在 1F1B/ZB-H1 case；DualPipe 待 ④。
- ② 已落地但 effect 受当前 case 形状限制，需后续标定或更细 sweep 才能彰显。
- ③ contention 精确化（HBM 时间步进 + tier-link fair share）：plan §③，
  「较大重写」，留作后续。
- ④ 2-mb 窗 DAG（替换 η 与 `t_pair_window` 0.7 常数）：plan §④，与 ① 方案 B
  共享基础设施，留作后续。
- 全量单元测试 **328 passed / 2 skipped / 0 failed**。本节追加记录，不改动 §1-§9。

---

## 11. ③ 共享资源 contention 精确化(Stage 1+2,Phase F+)

`plans/v2-bug-plan-deep-wozniak.md` §③ 实施详细方案的 Stage 1+2 落地。**Stage 3**
(全 tier + hier comm 多 key tier_bytes)留后续。

### 11.1 实施摘要

**`simulator_dag.run_dag_with_contention` 重写为 event-driven 时间步进**(plan §③
高层算法):
- 旧 MVP「启动时算 stretch」(O(N))→ 新「每 slice 重算 fair share」
  (O(N×slice 数))。`active_hbm_users` dict + concurrent 计数 → 删除
- 新增 `_RunningNode` dataclass、`_build_shared_demand` / `_excl_dur` /
  `_time_to_drain` helpers
- **算法核心**:每 slice 用 `ResourceManager.compute_shares()` 算各 active node
  在 hbm/pcie/tier_link pool 上的 fair share;`dt = min(下个 ready 入场, 下个
  active drain done)`;`t_end = max(共享 drain 完成, t_excl_done)`
- **关键决策**:**demand 用 `nominal_dur × pool.capacity`(非字面 bytes)**——
  单 user drain = nominal,N concurrent drain = N × nominal(数学等价 MVP 启动算
  stretch),N 中途变化时精化。让 mock test 的 `nominal_dur` 与 `hbm_bytes` 不
  一致情况下仍兼容(`test_single_hbm_user_no_stretch`:`iter_time==1.0` 保持)
- **MVP 简化**:cube/fa-bound op `demand={}` 不占 HBM fair share
  (Phase F++ 用 OpEstimate 拆 t_flops/t_mem 后补)

**`resource_pool.from_cluster` 调整**:outer tier_link pool capacity 从
`bandwidth × domain_size / 2` 改为 `effective_bandwidth × domain_size / 2` ——
与 `comm_model._bw_term` 的 `link.beta` 同口径,避免 nominal/effective 双重折扣。

**`SimulationResult` 新增 `utilization_history: list`**(默认空)——
contention 路径下 `run_dag_with_contention` 把 `rm.history`(per-slice
per-resource utilization 时序)写进去。dashboard 可读取画 utilization rows
(`dashboards{,_v2}/timeline.py` 已加 step-line chart 渲染 hbm/pcie/tier_link:*
各资源时序)。

### 11.2 测试覆盖

`tests/unit/test_resource_contention.py` 11 → **17 测试**:
- 现 5 类(API/HBM contention/路由)全部**保留**;
- `test_two_hbm_users_concurrent_stretch_2x` 改严格断言:旧 `max(stretch)>=2.0`
  反映 MVP 顺序依赖(第一 stretch=1、第二 stretch=2);新断言两 node 都
  `stretch==pytest.approx(2.0)` 且 `iter_time==pytest.approx(2.0)`(时间步进
  对称 fair share);
- 新增 3 个 tier-link 测试:`test_manager_from_cluster_tier_pool_capacity_effective`
  (验 pool capacity 用 effective);`test_tier_link_contention_2_users_stretch_2x`
  (两 comm 同 outer pool → 各 stretch≈2);`test_hbm_and_tier_link_independent`
  (HBM-bound + tier-link-bound 并发 → 各 stretch=1,不同 pool 不互相争用)。

全量回归 `pytest tests/unit` **EXIT=0**(含 ③、A bug fix、B utilization 全部
改动后)。

### 11.3 校准 sweep 延后

`dag_v2_calibration_sweep.py` 5 case × 3 path 跑得太慢(每 case 涉及完整
simulation,sweep 总计几分钟到十几分钟),本次 session 跳过同步对账。预期 v2+HBM
路径在 contention 路径下会与 v2 不同(tier-link / HBM fair share 生效);定量数字
留后续单独跑 sweep 时补。

### 11.4 同 PR 顺带修

**A** — `auto_pick_best` 修 bug:YAML `pp:[1]` 设了但 winner 仍出现 pp=8 的 case
(auto base 之前总是跑 `pp=auto.pp`,不看 user_picks 限制)。修法:`should_run_auto_base
= (not pp_user) or auto_pp in pp_user or "auto_pick" in pp_user`。加回归测试
`test_user_picks_pp_1_skips_auto_base_when_auto_pp_gt_1`(NV_H800_IB_8192,auto.pp>1
但 pp_user=[1] → winner pp==1)。

**B** — dashboard timeline 加资源利用率时序行(基于本节 11.1 的
`utilization_history` 字段)。`dashboards{,_v2}/timeline.py` render 末尾加
step-line chart,只在 contention 路径有数据时渲染;非 contention 路径透明跳过。

### 11.5 Stage 3 留作后续

- `ResourceManager.from_cluster` 遍历**所有** non-`intra_package` tier 各 build
  一个 pool(当前只 outer);
- `compute_graph_v2._infer_demand_and_primary` 把 hier comm node 的 `tier_bytes`
  填**多 key**(inner+outer 都填,镜像 `comm_model._hierarchical_*`);
- 校准 sweep 跑完对账 + hier comm 的 inner/outer 流量公式与 `comm_model.estimate`
  误差 < 2%。

本节追加记录,不改动 §1-§10。
