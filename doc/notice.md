# 项目命名与口径约定（避免歧义）

本文件记录跨 design 文档 / 代码 / dashboard 都必须严格遵守的命名约定。
**新增条款时追加，不要删除旧条款** —— 历史 commit / 文档可能仍在用旧叫法。

---

## 1. DP 维度必须用 `attn_dp` 或 `moe_dp`，不准裸用 `dp`

**原因**：MoE + EP 下「dp」有两种语义，混用会让 ZeRO shard 公式 / activation 切分 /
GBS 计算口径全部错位（见 `scripts/diag_optim_shard_semantics.py` 的对账案例）。

**约定**：

- `attn_dp` = 一个 PP stage 内 **attention 的 data-parallel rank 数**。
  Attention 在这 attn_dp 个 rank 上各自算各自的 micro-batch。
- `moe_dp` = **字段定义** = `attn_dp / moe_ep`（在 `ParallelStrategy` 里 derived）。
  含义：「同一个 EP group 内、忽略 TP/SP 时的 attn rank 复制份数」。
- **字段层 invariant**：`moe_dp × moe_ep == attn_dp`
  （在 `ParallelStrategy._check` assert 强制；这是**纯字段算术**，永远成立）。

**禁止**：

- 代码 / 注释 / 文档 / dashboard label 里**不要**写裸 `dp`、`dp_size`、`data_parallel`
  这种含混叫法。如果指的是 attention DP 就写 `attn_dp`；如果指的是 MoE DP 就写
  `moe_dp`；如果同时指两个（如 GBS = attn_dp × MBS）就显式写两个分量。
- 旧 YAML 字段 `dp:` 已废弃（仍 backward-compat 解析，但内部立即翻译成 `attn_dp`）。

**关键警告 — `moe_dp` 字段 ≠ 物理 expert 副本数（tp/sp 存在时）**：

字段层 invariant 永远成立，但**物理意义**只在 `tp = sp = 1` 且 `attn_tp = moe_tp` 时跟
moe_dp 字段一致。tp/sp 或 component-TP 不一致时，物理副本数偏离 moe_dp 字段。

物理公式：

```
active_per_stage          = attn_dp × tp × sp
expert_replication_phys   = active_per_stage / (moe_ep × moe_tp)
                          = attn_dp × tp × sp / (moe_ep × moe_tp)
```

`expert_replication_phys == moe_dp(field)` ⟺ `tp × sp == moe_tp`（即 attention 维度借
出来的 rank 全用来给 MoE 切 expert-TP，没有富余复制份数）。

典型反例（见 [scripts/diag_invariant_with_tp_sp.py](../scripts/diag_invariant_with_tp_sp.py)）：

| Case | attn_dp | tp | sp | moe_ep | attn_tp | moe_tp | moe_dp 字段 | 物理副本 |
|---|---|---|---|---|---|---|---|---|
| DSV3 paper / autopick | 128 / 8192 | 1 | 1 | 64 / 256 | 1 | 1 | 2 / 32 | 2 / 32 ✓ |
| Llama70B dense TP | 16 | 8 | 1 | 4 | 8 | 8 | 4 | 4 ✓ |
| Mixtral attn_tp≠moe_tp | 16 | 8 | 1 | 4 | 8 | 1 | 4 | **32**（8× 差） |
| 长 seq SP=4 | 32 | 1 | 4 | 16 | 1 | 1 | 2 | **8**（4× 差） |
| tp+sp 同开 | 64 | 4 | 2 | 32 | 1 | 1 | 2 | **16**（8× 差） |

**所以任何把 moe_dp 当成「物理 expert 副本数」的代码 / 推导都必须复核**，否则在
Mixtral / 长 seq SP / tp+sp 配置下会算错（包括 ZeRO+EP shard 公式、grad AR scope、
HSDP group_size 选择等）。如果业务确实需要物理副本数，**新增一个显式字段**
`expert_replication`（按上面公式算）或在 helper 函数里就地展开，**不要复用 moe_dp**。

**特别提醒 — ZeRO + EP 切分公式（待维护者确认）**：

[`compute_graph.py:1289-1300`](../llmperf/core/compute_graph.py#L1289) 和
[`memory_model.py:567`](../llmperf/models/memory_model.py#L567) 当前对 expert optim
state 切分用了 `expert / (attn_dp × moe_tp × moe_ep)`。

物理推导（仅 `tp=sp=1, attn_tp=moe_tp=1` 下）应该是 `expert / attn_dp`，差 `moe_ep`
倍。在带 tp/sp 的一般情况下，物理推导也更复杂——见上面表格。

doc/modeling/parallel_strategy.md §3.2 表格里的 `P/(dp×tp×ep)` 公式没明确 `dp` 是 `attn_dp`
还是 `moe_dp`，**这是当前不一致的根源**。需要维护者拍板语义，再修代码（或确认代码
deliberate）。详见 `scripts/diag_optim_shard_semantics.py` 的对账案例。

---

## 2. TP / SP 维度必须用 component 具名字段，不准裸用 `tp` / `sp`

**原因**：跟 §1 同理 —— MoE + GQA 混合模型下，不同 component (attention / MoE expert /
MoE shared expert / dense FFN) 的 TP/SP 切法可以**完全不同**。Mixtral 风格甚至明确要求
`attn_tp = tp` 但 `moe_tp = 1`（intra-expert 不切 TP）。裸 `tp` 在代码里出现时永远说不清
是哪个 component 的。

**约定**：

- **TP 必须具名**，从下列字段中选一个明确写出：
  - `attn_tp` —— attention QKV / O proj 的 TP 切（按 num_heads 切）
  - `moe_tp` —— routed expert 内部的 intra-expert TP（DSV3=1, Mixtral=1, dense-TP-MoE=tp）
  - `moe_shared_tp` —— shared expert 的 TP（通常跟 moe_tp 一致）
  - `dense_ffn_tp` —— 非 MoE 层（如 DSV3 前 3 层 dense FFN）的 TP
- **SP 必须具名**：
  - `attn_sp` —— attention 维度的 sequence parallel 切（ring-attention / Ulysses 风格）
  - **MoE expert 没有 SP 概念**：expert 是 per-token routing，不存在 seq 维切分。
    任何代码里"moe_sp"或"expert_sp"都是误用，应该删掉或改成 1。
- **全局 `tp` / `sp` 字段保留** 但**只能在 `ParallelStrategy._fill_components`
  里作为 component 字段未显式指定时的默认 inheritance source 使用**。
  业务代码（compute_graph / memory_model / parallel_mapper / dashboard / metric）
  **必须读 component 版字段**，不准直接读 `strategy.tp` / `strategy.sp`。
- 旧 YAML 字段 `tp:` / `sp:` / `cp:` 已废弃（仍 backward-compat 解析为 global tp/sp，
  但内部立即派生出 component 版）。

**禁止**：

- 代码里 `strategy.tp`、`s.tp`、`s.sp`、`self.tp` 等裸引用（除了上面说的 inheritance
  resolver 内部）。grep 检查：`grep -rn '\.tp\b\|\.sp\b' llmperf/ --include='*.py'`
  得到的每一行都要确认是否能换成 component 版。
- 文档 / dashboard label 写 "tp=8 sp=4" 而不带 component 前缀。
- design 公式里写 "P/(dp×tp×ep)" 而不说 `tp` 是 `attn_tp` 还是 `moe_tp`。

**待办行动**：

1. **新增字段 `attn_sp`**：当前 `ParallelStrategy` 只有全局 `sp`，按本约定应该派生出
   `attn_sp`（默认 = sp，inheritance 同 attn_tp）。MoE expert 不引入字段（恒等于无 SP）。
2. **grep + 替换**所有 `.tp` / `.sp` 裸引用为 component 版（除 resolver 内部）。
3. **跟 §1 的 expert_replication 公式联动更新**：物理副本数公式里 `tp` 必须改为
   `moe_tp`（expert 是按 moe_tp 切的，不是按 attn_tp）：
   ```
   expert_replication_phys = attn_dp × moe_tp × ... / (moe_ep × moe_tp) = attn_dp / moe_ep × ...
   ```
   旧表格里 "tp" 都隐含成了 attn_tp，需要按 component 重新审视。

---

## 3. 后续条款占位

后续如有新的命名/口径约定（MBS/GBS 算法、active_dies vs total_dies、precision policy
等）继续追加在下面。
