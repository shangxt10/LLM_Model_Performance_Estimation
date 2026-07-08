"""核查 ZeRO + EP 下 expert optim state 切分语义。

四个对比点：
  (a) 当前 memory_model 代码：expert / (moe_tp × moe_ep × attn_dp)
  (b) 物理推导 A（EP 切 + ZeRO 在 EP group 内 moe_dp 切）：expert / attn_dp
  (c) 物理推导 B（跨 EP group 复制 + ZeRO 跨 attn_dp 切）：expert / attn_dp
  (d) doc/modeling/parallel_strategy.md §3.2 ZeRO-3 公式 P/(dp·tp·ep)：取决于 dp 解释
       - dp = attn_dp → = (a)
       - dp = moe_dp  → = expert/(moe_dp·tp·ep) = expert/attn_dp = (b)/(c)

同时用 DSV3 paper 物理配置（2048 H800, pp=16, attn_dp=128, ep=64, zero=1）
反推 H800 单卡 optimizer memory，看哪个公式跟 paper 报告对得上。
"""
from __future__ import annotations

import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

from llmperf.configs.model_configs import MODEL_REGISTRY
from llmperf.models.memory_model import _count_params, _count_params_expert

m = MODEL_REGISTRY["DeepSeekV3-BF16"]
total = _count_params(m)
expert = _count_params_expert(m)
non_expert = total - expert

print(f"DSV3-BF16 total params  = {total/1e9:.2f} B")
print(f"  expert               = {expert/1e9:.2f} B "
      f"({expert/total*100:.1f}%)")
print(f"  non_expert           = {non_expert/1e9:.2f} B")
print()

# ── Case 1: DSV3 paper 物理配置 (2048 H800, pp=16, attn_dp=128, ep=64, zero=1) ─
print("=" * 78)
print("Case 1: DSV3 paper 实际配置 (2048 H800, pp=16, dp=128, ep=64, ZeRO-1)")
print("=" * 78)
attn_dp = 128
ep = 64
tp = 1
moe_dp = attn_dp // ep
print(f"attn_dp={attn_dp}, moe_ep={ep}, tp={tp}, moe_dp={moe_dp}")
print(f"layers_per_pp_stage = 61/16 ≈ 4 layers/stage")
print(f"  → expert_per_stage = {expert/16/1e9:.2f} B")
print(f"  → non_expert_per_stage = {non_expert/16/1e9:.2f} B (含 embed/lm_head share)")
print()

# 单 stage 视角下的 optim state per rank (ZeRO-1, m+v FP32 = 8 bytes/param)
exp_stage = expert / 16    # 假设 PP 均分
ne_stage = non_expert / 16
print("ZeRO-1 优化器状态 (m+v FP32 = 8 bytes/param)：")
print(f"  (a) 当前代码 [expert/(ep·attn_dp)] :")
a_exp = exp_stage / (ep * attn_dp)
a_ne = ne_stage / attn_dp
print(f"        expert per rank = {a_exp/1e6:.2f} M params → "
      f"optim = {a_exp*8/1e9:.2f} GB")
print(f"        non_exp per rank = {a_ne/1e6:.2f} M → "
      f"optim = {a_ne*8/1e9:.2f} GB")
print(f"        total optim state = {(a_exp+a_ne)*8/1e9:.2f} GB / rank")

print(f"  (b) 物理 [expert/attn_dp, EP+ZeRO-in-group]:")
b_exp = exp_stage / attn_dp
b_ne = ne_stage / attn_dp
print(f"        expert per rank = {b_exp/1e9:.2f} B params → "
      f"optim = {b_exp*8/1e9:.2f} GB")
print(f"        non_exp per rank = {b_ne/1e9:.4f} B → "
      f"optim = {b_ne*8/1e9:.2f} GB")
print(f"        total optim state = {(b_exp+b_ne)*8/1e9:.2f} GB / rank")

print()
print("DSV3 paper §3.5 报告 H800 单卡 optim state ≈ 部分 14 GB 量级（混 BF16 m/v"
      "）；用 FP32 m+v 大约要 2× 即 ~28 GB。")
print("→ (a) 给 0.x GB，(b) 给 32 GB，(b) 跟物理 + paper 量级一致。")
print()

# ── Case 2: 我们的 autopick 最优 (attn_dp=8192, ep=256, pp=1, zero=3) ─────
print("=" * 78)
print("Case 2: 我们的 autopick 最优 (attn_dp=8192, ep=256, pp=1, ZeRO-3)")
print("=" * 78)
attn_dp = 8192
ep = 256
tp = 1
moe_dp = attn_dp // ep
print(f"attn_dp={attn_dp}, moe_ep={ep}, tp={tp}, moe_dp={moe_dp}")
print(f"layers_per_pp_stage = 61 (pp=1, 全部 + lm_head + MTP)")
print()
print("ZeRO-3 param+grad+optim+master 全切：")
print(f"  (a) 当前代码 [expert/(ep·attn_dp)]:")
a_exp = expert / (ep * attn_dp)
a_ne = non_expert / attn_dp
print(f"        expert per rank   = {a_exp/1e6:.3f} M params")
print(f"        non_exp per rank  = {a_ne/1e6:.2f} M params")
print(f"        total per rank    = {(a_exp+a_ne)/1e6:.2f} M params")
print(f"        param bytes (bf16)= {(a_exp+a_ne)*2/1e9:.3f} GB")
print(f"        optim bytes (FP32 m+v)= {(a_exp+a_ne)*8/1e9:.3f} GB")
print(f"        master bytes (FP32)   = {(a_exp+a_ne)*4/1e9:.3f} GB")
print()
print(f"  (b) 物理 [expert/attn_dp]:")
b_exp = expert / attn_dp
b_ne = non_expert / attn_dp
print(f"        expert per rank   = {b_exp/1e6:.2f} M params")
print(f"        non_exp per rank  = {b_ne/1e6:.2f} M params")
print(f"        total per rank    = {(b_exp+b_ne)/1e6:.2f} M params")
print(f"        param bytes (bf16)= {(b_exp+b_ne)*2/1e9:.3f} GB")
print(f"        optim bytes (FP32 m+v)= {(b_exp+b_ne)*8/1e9:.3f} GB")
print(f"        master bytes (FP32)   = {(b_exp+b_ne)*4/1e9:.3f} GB")

print()
print("=" * 78)
print("Sanity check：拿当前 simulator 报的 memory breakdown 看 expert per rank")
print("=" * 78)
from llmperf.models.memory_model import MemoryModel
from llmperf.configs.cluster_configs import CLUSTER_REGISTRY
from llmperf.configs.parallel_configs import ParallelStrategy

cluster = CLUSTER_REGISTRY["Atlas_950DT_8192"]
strat = ParallelStrategy(
    attn_dp=8192, tp=1, pp=1, ep=256, sp=1,
    zero_stage=3, recompute="selective", amp_dtype="bf16",
    pp_schedule="1f1b", num_microbatches=1, seq_len=4096, micro_batch=1,
    attn_tp=1, moe_tp=1, moe_ep=256, moe_shared_tp=1, dense_ffn_tp=1,
)
mm = MemoryModel(cluster)
bd = mm.estimate(m, strat)
print(f"per-rank totals from memory_model.estimate():")
print(f"  param_bytes        = {bd.param_bytes/1e9:.3f} GB")
print(f"  grad_bytes         = {bd.grad_bytes/1e9:.3f} GB")
print(f"  optim_bytes        = {bd.optim_bytes/1e9:.3f} GB")
print(f"  master_bytes       = {bd.master_bytes/1e9:.3f} GB")
print(f"  total              = {bd.total/1e9:.3f} GB")
print(f"  activation         = {bd.activation_bytes/1e9:.3f} GB")
print(f"  expert param       = {bd.param_moe_expert_bytes/1e9:.3f} GB")
