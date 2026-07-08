"""DSV3-BF16 / 950DT autopick 下，列出每个维度的 collective 实际 resolved scope，
检查是不是 TP/EP/SP 等"难掩盖"通信都走了最快 tier，DP/HSDP 是不是可以挤到外层。
"""
from __future__ import annotations

import io
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

from llmperf.configs.cluster_configs import CLUSTER_REGISTRY
from llmperf.configs.model_configs import MODEL_REGISTRY
from llmperf.core.strategy_search import auto_pick_best

cluster = CLUSTER_REGISTRY["Atlas_950DT_8192"]
print(f"Cluster tiers:")
for t in cluster.tiers():
    print(f"  {t.name:<28} domain={t.domain_size:>5} BW={t.bandwidth/1e9:>5.0f} GB/s lat={t.latency*1e6:.1f}us")

res = auto_pick_best(MODEL_REGISTRY["DeepSeekV3-BF16"], cluster)
s = res.strategy
print(f"\nStrategy: attn_dp={s.attn_dp} tp={s.tp} pp={s.pp} ep={s.moe_ep} "
      f"sp={s.sp} zero={s.zero_stage} hsdp_g={s.hsdp_group_size}")

# 按 (dim, op_class, resolved_scope, n_ranks) 聚合
print()
print("=" * 88)
print(f"{'dim':<8} {'op_class':<15} {'n_ranks':>8} {'resolved_scope':<28} "
      f"{'algorithm':<22} {'#events':>8} {'tot ms':>8}")
print("=" * 88)
agg = defaultdict(lambda: [0, 0.0])
for e in res.sim_result.timeline:
    if e.node_type != "comm":
        continue
    dim = (e.extras or {}).get("dim", "?")
    n_r = (e.extras or {}).get("n_ranks", "?")
    scope = (e.extras or {}).get("resolved_scope", "?")
    algo = (e.extras or {}).get("algorithm", "?")
    key = (dim, e.op_class, n_r, scope, algo)
    agg[key][0] += 1
    agg[key][1] += e.end - e.start
for key, (cnt, tot) in sorted(agg.items(), key=lambda kv: (kv[0][0], -kv[1][1])):
    dim, op, n_r, scope, algo = key
    print(f"{str(dim):<8} {op:<15} {str(n_r):>8} {scope:<28} "
          f"{str(algo):<22} {cnt:>8} {tot*1000:>8.2f}")

# 期望对照：理想 placement
print()
print("=" * 78)
print("理想 placement (按 hide-ability + 带宽需求)：")
print("=" * 78)
print("""
难掩盖 (优先占最快 tier) ──────────────────────────────────────────────
  TP AR     (per-layer fwd/bwd, hide 0.10/0.20)   → switch_64  (400 GB/s)
  SP/CP     (per-layer attn, hide 0.85)            → switch_64  (400 GB/s)
中等掩盖 (第二快 tier) ────────────────────────────────────────────────
  EP A2A    (per-MoE-layer, hide 0.80 via DualPipe) → superpod_1024 (200 GB/s)
  PP P2P    (cross-stage, hide 0.95)              → 任意够大 (n_ranks=2 用最快)
易掩盖 (放外层就好) ───────────────────────────────────────────────────
  ZeRO-3 AG/RS    (per-layer prefetch, hide 0.50-0.85)
                                                   → 同 dp 范围 / inter_superpod
  DP grad AR (ZeRO-1)                              → inter_superpod (50 GB/s)
  HSDP xgroup AR (iter 末, hide 0.85)             → inter_superpod
  TP grad-W AR (iter 末)                           → inter_superpod
""")
