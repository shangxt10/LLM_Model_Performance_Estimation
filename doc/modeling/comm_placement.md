# Comm dim → Tier Placement 策略

把不同通信类型按 **掩盖能力 + 带宽需求** 安排到拓扑里合适的 tier，避免难掩
盖的 critical-path collective 跑慢链路、易掩盖的 collective 占用稀缺快带宽。

本文档：

- §1 对各通信类型的物理特性分类
- §2 当前实现现状（已经做了什么、缺什么）
- §3 改进方案分 4 个 phase
- §4 校准与对账方法

---

## 1. 通信类型分类

按 **(掩盖能力 × 带宽需求 × 频次)** 三维划分：

| dim | 通信 | 频次 | hide ratio | per-iter 总量 | 物理带宽需求 | 推荐 tier |
|---|---|---|---|---|---|---|
| `tp` | TP AR (fwd) | per-layer ×2-4 | **0.10** | 大 (act size × L) | **极高** | **最快非 intra_package** |
| `tp` | TP AR (bwd) | per-layer ×2-4 | **0.20** | 大 | 极高 | 同上 |
| `tp` | TP grad-W AR | iter 末 ×L | low | param size | 中 | 任意（已 hide） |
| `sp` | SP/CP collective | per-attn-layer | 0.85 | 中 | 中高 | 最快非 intra_package |
| `ep` | EP A2A (dispatch+combine) | per-MoE-layer | **0.80** (DualPipe) | **大** (act × top_k × L_moe) | **极高** | **最快 fits 的 tier**（policy: `FASTEST_THAT_FITS`） |
| `pp` | PP P2P | per-mb-boundary | 0.95 | 小 (per-stage act) | 低 | 任意（n_ranks=2 用最快） |
| `dp` | DP grad AR (ZeRO-1) | iter 末 | 0.85 | param size × dtype | 中 | 外层（已 hide） |
| `dp` | ZeRO-3 layer AG | per-layer (prefetch) | 0.50–0.85 | param size / L | 中 | 跟着 hsdp_group 内 |
| `dp` | ZeRO-3 layer RS | per-layer (prefetch) | 0.50–0.85 | param size / L | 中 | 同上 |
| `hsdp` | HSDP cross-group AR | iter 末 ×1 | 0.85 | param size / hsdp_g | 中 | **最外层 tier** |

> 注：表中 `hide ratio` 是**各 collective 的「重叠潜力」先验**，用于 placement 推理
> （难藏的占快 tier）。v2 不把它当系数乘——实际 overlap 由仿真后从 timeline 几何反推
> （见 [comm_model.md §7](comm_model.md)）。

**关键观察**：

- **`hide ratio` 是单次 collective 能藏到多少 compute 时间后面的比例**，不是
  绝对藏多少。同样 0.20 hide 比例：TP AR fwd 一次 5ms，藏掉 1ms 暴露 4ms；
  HSDP xgroup AR 一次 200ms，藏掉 40ms 仍暴露 160ms。所以 hide ratio 高的
  collective 不必抢快 tier，但单次量大的 collective 即使 hide ratio 高也要管。
- **`per-iter 总量` × `(1 - hide)` ≈ 暴露时间**。critical path 是按暴露时间排
  的——TP AR fwd 总量再小，0.90 不能 hide 让它每层都暴露，累加起来跟一次 200ms
  的 HSDP xgroup AR 量级相当。
- **`tp` 是唯一一个"per-layer × 多次"且 hide 比例 < 0.30 的**——所以 TP AR 在
  3-tier 拓扑下**必须**占最快 tier，否则 MFU 直接打骨折。
- **EP A2A 也属"必须最快"档**：虽然 DualPipe 给 0.80 hide ratio，但单次量是
  `act × top_k × dtype`（DSV3 top_k=8 → activation × 8 字节），且 **per-MoE-layer
  triggered + 2 次 (dispatch + combine)** × L_moe（DSV3 = 58 MoE 层）= 总量
  跟 TP AR 同数量级甚至更大。把 EP 放外层会让 0.20 暴露部分直接拖慢 iter。
  - 但 EP 组 size 通常 > switch_64 domain（DSV3 ep=64 刚好 fit；ep=256 跨 4 个
    switch_64 进 superpod_1024），所以 placement policy 是 **`FASTEST_THAT_FITS`**：
    最小能容纳 n_ranks 的 tier。EP=64 → switch_64；EP=256 → superpod_1024；
    EP=2048 → inter_superpod。**永远不要把 EP 强制放在不能容纳它的 tier 上**
    （否则物理不可达，hier 算法用错带宽，duration 严重低估）。

---

## 2. 当前实现现状

### 2.1 哪些 placement 已经做对了

| dim | 注入位置 | 当前 scope | 实际选中 tier (950DT_8192) | 物理合理性 |
|---|---|---|---|---|
| `tp` | `_tp_allreduce_node` ([compute_graph.py:295](../llmperf/core/compute_graph.py#L295)) | `"intra_node"` | `switch_64` (400 GB/s) | ✓ comm_model.self.intra fallback 到 fastest non-pkg tier |
| `ep` | `_alltoall_node` ([compute_graph.py:315](../llmperf/core/compute_graph.py#L315)) | `"intra_node"` | EP≤64 → switch_64；EP>64 → 自动选更大 tier | ⚠️ legacy scope name `intra_node` 隐式 OK，**语义易误导** |
| `pp` | parallel_mapper | `None` (auto-pick) | n_ranks=2 → switch_64 | ✓ |
| `hsdp` AG/RS | parallel_mapper `_inject_zero3_*` | `None` | n_ranks=hsdp_group_size → 匹配 tier | ✓ |
| `hsdp` xgroup AR | parallel_mapper:466 | `outermost_tier_name` ★ | inter_superpod_8192 | ✓（2026-05 修） |

★ 2026-05 修：[`parallel_mapper.py:432-486`](../llmperf/core/parallel_mapper.py#L432) 把
HSDP cross-group AR 的 scope 显式锁到 outermost，不再让 comm_model 按 n_ranks
误选 superpod_1024。

### 2.2 现存的具体不一致

1. **scope 名 `"intra_node"` 跟物理含义脱钩**：legacy 2-tier 集群里 intra_node ==
   node 内；多 tier 集群（950 系列）里 comm_model `self.intra` 是 "fastest non-pkg
   tier"。当一个 collective n_ranks 超过 `self.intra.domain_size` 时，`_resolve_link`
   仍然强制返回 `self.intra` link，**物理不可达**（comm_model.py:243-244：
   `return self.intra, "intra_node"`，没 fallback）。

2. **comm_model 的 hier 候选只看 `inner_tier.domain_size` 数字**，不知道实际
   rank placement。HSDP xgroup AR 修了 outer scope 后，`algorithm` 仍报
   `hier_switch_64` —— 128 个 group leader 物理上不在任何 switch_64 domain 内，
   但公式上 `128 % 64 == 0` 让 hier 候选被采纳。同类问题：cross-PP-stage 的
   P2P 跨多个 SuperPoD 时、跨 SuperPoD 的 EP A2A（如 ep=512 在 950DT_8192）等。

3. **TP / EP / SP placement 没有 explicit policy**：现在依靠 helper 默认参数
   写死 `"intra_node"` + comm_model fallback 的 `self.intra`，间接成立但脆弱。
   如果有人加一个新拓扑 tier 或改 `self.intra` 选择逻辑，TP/EP 会突然走错 tier
   而不报错。

4. **strategy_search 选 attn_dp / tp / ep / hsdp_group_size 时没把 placement
   纳入搜索维度**：只对 hsdp_group_size 用了"fastest non-outer tier domain"启
   发，TP / EP / SP 都是按 model.attn_type 写死。autopick 不会发现"ep=128
   in switch_64 fully ≪ ep=256 in superpod_1024 hier"这种 placement-driven 优化。

---

## 3. 改进方案（4 phase）

### Phase 1 — placement policy 显式化（小改）

把 helper 默认 scope `"intra_node"` 替换成 **placement policy name**，由 comm_model
按 policy + n_ranks 解析到具体 tier。

新接口：

```python
class CommPlacementPolicy(str, Enum):
    FASTEST              = "fastest"              # TP, SP — n_ranks 必然 fit 在最快 tier
    FASTEST_THAT_FITS    = "fastest_that_fits"    # EP — 最小能容纳 n_ranks 的 tier
    OUTERMOST            = "outermost"            # HSDP xgroup AR, TP grad-W AR
    AUTO_BY_NRANKS       = "auto_by_nranks"       # legacy alias of FASTEST_THAT_FITS
    NON_CONTIGUOUS       = "non_contiguous"       # rank set 跨多 outer domain，
                                                  # 禁用 hier 候选只用 outer ring
```

`_resolve_link(scope, n_ranks)` 按 policy + n_ranks 解析到具体 tier：

- `FASTEST`：取最快非 intra_package tier；若 n_ranks > tier.domain_size **报错**
  （不该 silently fallback；调用方要保证 n_ranks ≤ fastest tier domain）
- `FASTEST_THAT_FITS`：取最小能容纳 n_ranks 的 tier（== 现行 `_pick_tier`）；
  EP/PP/任何 group size 可能大于 fastest tier domain 的 collective 用这个
- `OUTERMOST`：取最外层 tier
- `NON_CONTIGUOUS`：取 outermost + 设 `disable_hier=True` flag

实施步骤：

1. `comm_model.py` 加 placement policy 解析 + `disable_hier` flag
2. `compute_graph.py` `_tp_allreduce_node` / `_alltoall_node` 默认改 policy 名
3. `parallel_mapper.py` HSDP xgroup AR 用 `NON_CONTIGUOUS`（修当前 hier_switch_64 误用）
4. legacy `"intra_node"` / `"inter_node"` 仍保留 backward-compat，但内部 deprecate
   warning

预期影响：

- TP AR / EP A2A 不变（已经走对 tier）
- HSDP xgroup AR 算法从 `hier_switch_64` 改为 `ring` on inter_superpod，nominal
  时间从 ~200 ms 升到 ~830 ms（物理真实）
- iter_time 影响（DSV3 autopick）：bwd 时间 2400 ms 仍能 hide 住 830 ms，
  MFU **不变**；但小模型 / 大 batch / 短 bwd 场景会显化

### Phase 2 — rank placement 显式建模（中改）

引入 **`RankPlacement`** 数据结构：rank ID → (pp_idx, dp_idx, tp_idx, ep_idx,
sp_idx) → physical die_idx。

伪代码（贪心填充）：

```python
def assign_ranks(strategy, cluster) -> dict[tuple, int]:
    """按 dim_priority 顺序，把每个 dim 的子组填到能容纳它的最小 tier 里。"""
    dim_priority = [
        ("tp", strategy.tp,   CommPlacementPolicy.FASTEST),
        ("ep", strategy.moe_ep, CommPlacementPolicy.SECOND_FASTEST),
        ("sp", strategy.sp,   CommPlacementPolicy.FASTEST),
        ("pp", strategy.pp,   CommPlacementPolicy.AUTO_BY_NRANKS),
        ("dp", strategy.attn_dp, CommPlacementPolicy.OUTERMOST),
    ]
    # 按 priority + tier 从小到大贪心放
    ...
    return rank_id → die_idx mapping
```

`comm_model.estimate` 接受 **rank_set: set[int]** 参数（不只是 n_ranks 数字），
按真实 rank set 在 tier 之间的 spanning 计算时间，hier 候选基于实际分布。

### Phase 3 — autopick 把 placement 纳入搜索维度（中改）

`strategy_search._collect_sweep_candidates` 加 placement axis：

- 同样的 `(attn_dp, tp, ep, sp)` 数字下，**多种 placement** 可能：
  - placement A：tp 占 switch_64 + ep 占 superpod_1024
  - placement B：tp 占 superpod_1024 + ep 占 switch_64
  - placement C：tp 跨 switch + ep 顺时针填充
- 每种 placement 各跑一次 simulator，取 MFU 最高 + 物理可行的。

需要 strategy_validator 加 placement constraint check（dim 子组必须在某 tier
内连续）。

### Phase 4 — placement-aware strategy_search 启发式

不必枚举所有 placement，而是基于 §1 表格的物理优先级直接选：

```python
def derive_placement_from_strategy(s, cluster):
    placement = {}
    for dim, group_size, policy in dim_priority:
        tier = find_smallest_tier_that_fits(group_size, cluster, policy)
        placement[dim] = tier
        # mark these ranks as "used by dim"，下个 dim 在剩余 tier 里找
```

这样 autopick 不增加搜索维度但 placement 自动按物理最优分配。

---

## 4. 校准与对账方法

### 4.1 现有诊断脚本（已有）

- [`scripts/diag_comm_placement.py`](../scripts/diag_comm_placement.py) — 列出
  当前 autopick 下每个 dim 的 resolved_scope + algorithm
- [`scripts/diag_hsdp_xgroup.py`](../scripts/diag_hsdp_xgroup.py) — HSDP xgroup AR
  物理 ring time vs comm_model nominal 对账
- [`scripts/diag_hsdp_effect.py`](../scripts/diag_hsdp_effect.py) — HSDP 不同
  group_size 的 iter_time / MFU 扫描

### 4.2 新增校准 case

每改一个 phase，至少跑 **3 个 case** 对账：

1. **DSV3 paper 2048 H800** (pp=16, ep=64, attn_dp=128)：跨多 SuperPoD，
   placement 影响显化
2. **DSV3-BF16 / 950DT_8192** (autopick, pp=1, ep=256)：当前 autopick 默认
3. **Mixtral on 950DT_8192** (attn_tp=8, moe_tp=1, ep=4)：attn_tp ≠ moe_tp
   场景，placement 物理不可达 hier 候选最容易暴露

每个 case 对比：

- iter_time / MFU
- comm by dim（dim×scope×algorithm breakdown）
- 物理 ring time 手算 vs comm_model nominal

### 4.3 物理可达性 unit test

加 `tests/unit/test_placement_physical.py`：

- 给定 (cluster, strategy)，枚举所有 collective 的 (n_ranks, resolved_scope,
  algorithm)
- 用 placement 派生计算每个 collective 的物理 rank set
- assert algorithm 选中的 inner subgroup 物理上确实在同 tier 内（hier_switch_64
  要求每 64 连续 rank 同 switch_64 domain，否则不可达）

---

## 5. 实施优先级

**立即（Phase 1，~半天工作量）**：
- comm_model 加 `disable_hier` flag
- parallel_mapper HSDP xgroup AR 设 `disable_hier=True`
- 加 `tests/unit/test_hsdp_xgroup_no_hier.py` 锁住「HSDP xgroup AR algorithm
  必然是 ring，不能是 hier_*」

**短期（Phase 2，1-2 周）**：
- `RankPlacement` 数据结构
- `comm_model.estimate(rank_set=...)` 接口
- 现有 helper 改造

**中期（Phase 3-4，1-2 月）**：
- autopick placement 搜索 / 启发式
- placement-aware tests + golden 更新
