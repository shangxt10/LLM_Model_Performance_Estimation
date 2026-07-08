"""检查 DSV3-BF16 / 950DT autopick 下 HSDP 是否选中、是否真的省 comm 时间。

三组对比：
  (A) autopick 原始 (可能含 hsdp_group_size)
  (B) 强制 hsdp_group_size=None（纯 FSDP 跨全 attn_dp）
  (C) 把 zero 改成 1 / 2（对比 ZeRO-3 + HSDP 跟 ZeRO-1 哪个 iter 更快）

各组都打印：iter_time / MFU / comm_time / hsdp_xgroup AR 数量。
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
from llmperf.configs.parallel_configs import ParallelStrategy
from llmperf.core.strategy_search import auto_pick_best
from llmperf.cli.run import run_simulation

model = MODEL_REGISTRY["DeepSeekV3-BF16"]
cluster = CLUSTER_REGISTRY["Atlas_950DT_8192"]


def summarize(label: str, sim, m, strat: ParallelStrategy) -> None:
    print(f"\n── {label}")
    print(f"   strategy: zero={strat.zero_stage} hsdp_group_size={strat.hsdp_group_size}")
    print(f"   iter_time = {sim.iter_time*1000:.2f} ms")
    print(f"   MFU       = {m.mfu*100:.2f} %")
    # comm time breakdown
    comm_total = sum(e.end - e.start for e in sim.timeline if e.stream == "comm")
    print(f"   comm total = {comm_total*1000:.2f} ms")
    # 按 op_class 拆 comm
    by_op = defaultdict(lambda: [0.0, 0])
    for e in sim.timeline:
        if e.stream == "comm":
            d = e.end - e.start
            by_op[e.op_class][0] += d
            by_op[e.op_class][1] += 1
    print(f"   comm by op_class:")
    for op, (d, n) in sorted(by_op.items(), key=lambda kv: -kv[1][0]):
        print(f"     {op:<15} {d*1000:>10.2f} ms  ({n:>4} events)")
    # HSDP cross-group AR specifically
    hsdp_evts = [e for e in sim.timeline
                 if e.extras and e.extras.get("hsdp_xgroup")]
    if hsdp_evts:
        d = sum(e.end - e.start for e in hsdp_evts)
        print(f"   ▶ HSDP xgroup AR: {len(hsdp_evts)} events, {d*1000:.2f} ms")
        for e in hsdp_evts:
            n_r = e.extras.get("n_ranks", "?")
            bc = e.extras.get("bucket_count", "?")
            sbt = e.extras.get("single_bucket_time", 0)
            print(f"     mem={e.mem_bytes/1e9:.3f} GB n_ranks={n_r} "
                  f"bucket_count={bc} single_bucket={sbt*1000:.2f}ms "
                  f"dur={(e.end-e.start)*1000:.3f}ms")
    else:
        print(f"   ▶ HSDP xgroup AR: (none — hsdp 没起作用)")
    # ZeRO-3 AG/RS scope check
    z3_evts = [e for e in sim.timeline
               if e.extras and (e.extras.get("zero3") or "zero3" in e.name.lower())]
    if z3_evts:
        # show first AG and RS
        ags = [e for e in z3_evts if e.op_class == "allgather"]
        rss = [e for e in z3_evts if e.op_class == "reducescatter"]
        if ags:
            e = ags[0]
            print(f"     [ZeRO3 AG sample] n_ranks={e.extras.get('n_ranks')} "
                  f"mem={e.mem_bytes/1e9:.3f} GB dur={(e.end-e.start)*1000:.3f}ms")
        if rss:
            e = rss[0]
            print(f"     [ZeRO3 RS sample] n_ranks={e.extras.get('n_ranks')} "
                  f"mem={e.mem_bytes/1e9:.3f} GB dur={(e.end-e.start)*1000:.3f}ms")


# ─── (A) autopick winner ─────────────────────────────────────────────────────
print("=" * 78)
print("(A) autopick winner")
print("=" * 78)
res = auto_pick_best(model, cluster, seq_len=4096, micro_batch=1)
print(f"rationale: {res.rationale}")
print(f"candidates_summary: {res.candidates_summary}")
summarize("autopick winner", res.sim_result, res.metrics, res.strategy)

# ─── 对照组：强制 hsdp_group_size=None vs 不同值 ────────────────────────────
print()
print("=" * 78)
print("(B) 用 winner 的 strategy 但显式枚举 hsdp_group_size")
print("=" * 78)
base = res.strategy.model_dump()
# 只在 zero=3 时 HSDP 有意义；先确认 winner 是 zero=3
print(f"winner zero_stage = {base['zero_stage']}")
if base["zero_stage"] != 3:
    print("winner 不是 ZeRO-3 → 手动 force zero=3 + 不同 hsdp_group_size 测一组")
    base["zero_stage"] = 3

# 几个有意义的 hsdp_group_size 候选：None (纯 FSDP), 64 (super-pod 内), 1024 (一个 SuperPoD)
# attn_dp = 8192, 必须整除
hsdp_candidates = [None, 64, 1024, 8192]
for g in hsdp_candidates:
    sd = dict(base)
    sd["hsdp_group_size"] = g
    # group_size 必须 ≤ attn_dp 且整除
    if g is not None and (g > sd["attn_dp"] or sd["attn_dp"] % g != 0):
        print(f"\n── hsdp_group_size={g}: SKIP (不整除 attn_dp={sd['attn_dp']})")
        continue
    cfg = {"model": "DeepSeekV3-BF16",
           "cluster": "Atlas_950DT_8192",
           "strategy": sd}
    try:
        val, sim, m_ = run_simulation(cfg)
        st = ParallelStrategy(**{k: v for k, v in sd.items()
                                 if k in ParallelStrategy.model_fields})
        label = f"hsdp_group_size={g}" + (
            "  (=attn_dp → 等价纯 FSDP)" if g == sd["attn_dp"] else ""
        ) + (
            "  (=None → 纯 FSDP 跨全 attn_dp)" if g is None else ""
        )
        summarize(label, sim, m_, st)
    except SystemExit as e:
        print(f"\n── hsdp_group_size={g}: SystemExit ({e})")
