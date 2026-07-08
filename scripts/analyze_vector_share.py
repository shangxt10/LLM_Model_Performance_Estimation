"""DSV3-BF16 on Atlas_950DT_8192：autopick 最优策略下 vector 算子占比分析。

输出：
  1. winner strategy + 关键 metrics
  2. 按 op_class 汇总 duration（compute-only，不含 comm）
  3. 走 vector core 的 op 单独汇总占比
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

MODEL_KEY = "DeepSeekV3-BF16"
CLUSTER_KEY = "Atlas_950DT_8192"

VECTOR_OPS = {
    "rmsnorm", "swiglu", "rope", "add", "mul",
    "loss", "moe_combine", "moe_alltoall_compute",
    "moe_router", "embedding", "optimizer",
}
CUBE_OPS = {"gemm", "lm_head", "muon_optimizer"}
ATTN_OPS = {"flash_attn", "mla_attn"}


def main() -> None:
    model = MODEL_REGISTRY[MODEL_KEY]
    cluster = CLUSTER_REGISTRY[CLUSTER_KEY]
    res = auto_pick_best(
        model, cluster,
        seq_len=4096, micro_batch=1, pp_mode="auto",
    )

    print("=" * 78)
    print(f"MODEL   : {MODEL_KEY}")
    print(f"CLUSTER : {CLUSTER_KEY}  (total_dies={cluster.total_dies})")
    print("=" * 78)
    print(f"Winner rationale: {res.rationale}")
    print(f"Top-3 candidates: {res.candidates_summary}")
    print()
    s = res.strategy
    print("Strategy:")
    print(
        f"  attn_dp={s.attn_dp} tp={s.tp} pp={s.pp} ep={s.ep} sp={s.sp} "
        f"zero={s.zero_stage} recompute={s.recompute} amp={s.amp_dtype} "
        f"sched={s.pp_schedule} mbs={s.micro_batch} nmb={s.num_microbatches}"
    )
    if res.metrics is None:
        print("[ERROR] metrics is None — sim failed")
        return
    m = res.metrics
    sim = res.sim_result
    print()
    print("Key metrics:")
    print(f"  iter_time = {sim.iter_time*1000:.3f} ms")
    print(f"  MFU       = {m.mfu*100:.2f} %")
    print(f"  HFU       = {m.hfu*100:.2f} %")
    print(f"  MBU       = {m.mbu*100:.2f} %")
    print(f"  bottleneck= {sim.bottleneck_class}")

    # ─── op_class duration aggregation ───
    by_op_class: dict[str, float] = defaultdict(float)
    by_op_class_flops: dict[str, float] = defaultdict(float)
    by_op_class_bytes: dict[str, float] = defaultdict(float)
    by_op_class_count: dict[str, int] = defaultdict(int)
    total_compute_time = 0.0
    for e in sim.timeline:
        if e.stream in ("tensorcore", "flash_attn", "vector"):
            dur = e.end - e.start
            by_op_class[e.op_class] += dur
            by_op_class_flops[e.op_class] += e.flops_useful
            by_op_class_bytes[e.op_class] += e.mem_bytes
            by_op_class_count[e.op_class] += 1
            total_compute_time += dur

    print()
    print("=" * 78)
    print(f"Per-op_class compute duration  (sum across timeline, "
          f"total_compute={total_compute_time*1000:.2f} ms)")
    print("=" * 78)
    rows = sorted(by_op_class.items(), key=lambda kv: -kv[1])
    iter_t = sim.iter_time
    print(f"{'op_class':<28} {'dur(ms)':>10} {'%compute':>9} "
          f"{'%iter':>8} {'#events':>8} {'~util':>7}")
    for op, dur in rows:
        cnt = by_op_class_count[op]
        flops = by_op_class_flops[op]
        # rough realized util backed out from event sum
        bytes_ = by_op_class_bytes[op]
        print(f"{op:<28} {dur*1000:>10.3f} {dur/total_compute_time*100:>8.2f}% "
              f"{dur/iter_t*100:>7.2f}% {cnt:>8} "
              f"{(flops/dur/1e12 if dur > 0 else 0):>7.1f} "  # TFLOPS achieved (loose)
              )

    # ─── 三大类聚合 ───
    cube_t = sum(d for op, d in by_op_class.items() if op in CUBE_OPS)
    attn_t = sum(d for op, d in by_op_class.items() if op in ATTN_OPS)
    vec_t = sum(d for op, d in by_op_class.items() if op in VECTOR_OPS)
    other_t = total_compute_time - cube_t - attn_t - vec_t
    print()
    print("Class summary (compute-only):")
    print(f"  cube (gemm + lm_head + muon)     {cube_t*1000:>10.2f} ms  "
          f"{cube_t/total_compute_time*100:>5.2f}%  iter={cube_t/iter_t*100:>5.2f}%")
    print(f"  attention (flash_attn / mla_attn){attn_t*1000:>10.2f} ms  "
          f"{attn_t/total_compute_time*100:>5.2f}%  iter={attn_t/iter_t*100:>5.2f}%")
    print(f"  vector (rmsnorm/swiglu/rope/...) {vec_t*1000:>10.2f} ms  "
          f"{vec_t/total_compute_time*100:>5.2f}%  iter={vec_t/iter_t*100:>5.2f}%")
    if abs(other_t) > 1e-9:
        print(f"  other                            {other_t*1000:>10.2f} ms  "
              f"{other_t/total_compute_time*100:>5.2f}%")

    # ─── stream check ───
    by_stream: dict[str, float] = defaultdict(float)
    for e in sim.timeline:
        by_stream[e.stream] += (e.end - e.start)
    print()
    print("By stream (raw timeline sum, 含 comm/other lane)：")
    for stream, dur in sorted(by_stream.items(), key=lambda kv: -kv[1]):
        print(f"  {stream:<14} {dur*1000:>10.2f} ms")

    # ─── vector ops × phase breakdown ───
    print()
    print("=" * 78)
    print("Vector ops × phase  (ms)：")
    print("=" * 78)
    by_op_phase: dict[tuple[str, str], float] = defaultdict(float)
    by_op_phase_cnt: dict[tuple[str, str], int] = defaultdict(int)
    for e in sim.timeline:
        if e.op_class in VECTOR_OPS:
            by_op_phase[(e.op_class, e.phase)] += e.end - e.start
            by_op_phase_cnt[(e.op_class, e.phase)] += 1
    ops_seen = sorted({op for op, _ in by_op_phase}, key=lambda o: -by_op_class[o])
    phases = ["fwd", "bwd", "recompute", "optim", "embed", "lm_head"]
    print(f"{'op_class':<24} " + " ".join(f"{p:>10}" for p in phases) + f" {'total':>10}")
    for op in ops_seen:
        cells = []
        total = 0.0
        for p in phases:
            d = by_op_phase.get((op, p), 0.0)
            n = by_op_phase_cnt.get((op, p), 0)
            total += d
            cells.append(f"{d*1000:>7.2f}({n:>2})" if d > 0 else f"{'':>10}")
        print(f"{op:<24} " + " ".join(cells) + f" {total*1000:>10.2f}")

    # ─── 估算每个 vector op 的 BW 利用率，跟 util 表项对比 ───
    print()
    print("=" * 78)
    print("Vector op 实测 BW utilization (mem_bytes/dur / per-die peak_BW)：")
    print("=" * 78)
    peak_bw = cluster.nodes[0].gpu_specs.memory_bandwidth
    n_dies = cluster.total_dies
    print(f"per-die peak_BW = {peak_bw/1e12:.2f} TB/s")
    print(f"{'op':<24} {'mem(GB)':>10} {'dur(ms)':>10} {'#evt':>6} "
          f"{'BW eff/evt':>12} {'util_tab':>10}")
    from llmperf.models.op_model import _lookup_util
    gpu_t = cluster.nodes[0].gpu_type
    for op in ops_seen:
        dur = by_op_class[op]
        n = by_op_class_count[op]
        mem = by_op_class_bytes[op]
        if dur <= 0 or n == 0:
            continue
        # average per-event BW efficiency (vs single-die peak)
        per_evt_dur = dur / n
        per_evt_mem = mem / n
        eff = (per_evt_mem / per_evt_dur) / peak_bw if per_evt_dur > 0 else 0
        util_tab = _lookup_util(op, gpu_t, "bf16")
        print(f"{op:<24} {mem/1e9:>10.2f} {dur*1000:>10.2f} {n:>6} "
              f"{eff*100:>11.1f}% {util_tab:>10.2f}")


if __name__ == "__main__":
    main()
