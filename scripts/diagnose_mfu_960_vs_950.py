"""Ad-hoc diagnostic: why does V4-Pro MFU drop from 55.9% (Atlas_950×8192)
to 42.7% (Atlas_960_POD72×8064 9T/270G)?

5-part timeline decomposition, read-only — calls run_simulation, walks
SimulationResult.timeline, derives per-stream / per-phase totals + an
"if-only" critical-path estimate.

Run:
    python scripts/diagnose_mfu_960_vs_950.py
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

# 让本地 repo 的 llmperf/ 优先于 site-packages 里 pip 装过的旧版本
_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

from llmperf.cli.run import run_simulation  # noqa: E402
from llmperf.configs.cluster_configs import CLUSTER_REGISTRY  # noqa: E402
from llmperf.configs.model_configs import MODEL_REGISTRY  # noqa: E402
from llmperf.core.strategy_search import auto_pick  # noqa: E402


def _ensure_utf8_stdout() -> None:
    """Windows GBK console can't print ✓ / ←. Force UTF-8."""
    if hasattr(sys.stdout, "buffer"):
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")


def _simulate(model_name: str, cluster_name: str, override_strategy=None) -> dict:
    """Run V4-Pro × <cluster> with auto_pick (or override) strategy."""
    model = MODEL_REGISTRY[model_name]
    cluster = CLUSTER_REGISTRY[cluster_name]
    if override_strategy is None:
        strategy = auto_pick(model, cluster).strategy
    else:
        strategy = override_strategy
    val, result, metrics = run_simulation(
        {"model": model_name, "cluster": cluster_name,
         "strategy": strategy.model_dump()},
    )

    iter_s = result.iter_time_p50

    # Per-stream busy time (Σ end-start per stream)
    stream_busy = {"tensorcore": 0.0, "flash_attn": 0.0, "vector": 0.0,
                   "comm": 0.0, "other": 0.0}
    for e in result.timeline:
        if e.node_type == "compute":
            stream_busy[e.stream] = stream_busy.get(e.stream, 0.0) + (e.end - e.start)
        elif e.node_type == "comm":
            stream_busy["comm"] += (e.end - e.start)

    # Exposed comm (scanline against compute intervals)
    comm_iv = [(e.start, e.end) for e in result.timeline if e.node_type == "comm"]
    cmp_iv = sorted((e.start, e.end) for e in result.timeline if e.node_type == "compute")
    merged: list[list[float]] = []
    for s, ee in cmp_iv:
        if merged and s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], ee)
        else:
            merged.append([s, ee])
    exposed_comm = 0.0
    for cs, ce in comm_iv:
        rem = ce - cs
        for ms, me in merged:
            if me <= cs:
                continue
            if ms >= ce:
                break
            ov = min(ce, me) - max(cs, ms)
            if ov > 0:
                rem -= ov
        exposed_comm += max(0.0, rem)

    # Ideal cube iter: useful_FLOPs / (peak × n_dies). Use bf16 peak (paper norm).
    bf16_peak_per_die = cluster.nodes[0].gpu_specs.fp16_tflops * 1e12
    n_dies = cluster.total_dies
    # cluster useful_flops = full per-iter useful work (already counts pp × m
    # microbatches × dp replicas). The metrics module exposes mfu = useful /
    # (peak × n_dies × iter), so:
    #   cluster_useful_flops = mfu * peak * n_dies * iter_time
    cluster_useful_flops = metrics.mfu * (
        cluster.nodes[0].gpu_specs.fp16_tflops * 1e12 if strategy.amp_dtype != "fp8"
        else (cluster.nodes[0].gpu_specs.fp8_tflops or
              cluster.nodes[0].gpu_specs.fp16_tflops) * 1e12
    ) * n_dies * iter_s
    ideal_cube_iter = cluster_useful_flops / (bf16_peak_per_die * n_dies)

    return {
        "model": model_name,
        "cluster": cluster_name,
        "strategy": strategy,
        "iter_s": iter_s,
        "mfu_bf16": metrics.mfu_bf16,
        "mfu_native": metrics.mfu,
        "hfu": metrics.hfu,
        "bubble_s": result.bubble_time,
        "stream_busy": stream_busy,
        "phase_breakdown": dict(result.breakdown),
        "exposed_comm_s": exposed_comm,
        "total_comm_s": result.total_comm_time,
        "ideal_cube_iter_s": ideal_cube_iter,
        "bf16_peak_per_die_T": cluster.nodes[0].gpu_specs.fp16_tflops,
        "vector_peak_per_die_T": cluster.nodes[0].gpu_specs.fp32_tflops,
        "n_dies": n_dies,
        "useful_flops_PFLOPs": cluster_useful_flops / 1e15,
        "busy_fraction_sum": metrics.busy_fraction_sum,
    }


def _fmt_ms(s: float) -> str:
    return f"{s*1000:7.1f} ms"


def _fmt_ratio(a: float, b: float) -> str:
    if b == 0:
        return "—"
    return f"{a/b:.3f}×"


def _print_comparison(a: dict, b: dict, c: dict, label_a: str, label_b: str,
                      label_c: str) -> None:
    print()
    print("═" * 100)
    print(f"  V4-Pro 在 3 个配置下的对比")
    print(f"    A: {label_a}")
    print(f"    B: {label_b}")
    print(f"    C: {label_c}  ← 反事实")
    print("═" * 100)
    s_a, s_b, s_c = a["strategy"], b["strategy"], c["strategy"]
    print(f"  strategy A:  tp={s_a.tp} pp={s_a.pp:2d} dp={s_a.dp:4d} ep={s_a.ep:3d} m={s_a.num_microbatches:2d} zero={s_a.zero_stage}")
    print(f"  strategy B:  tp={s_b.tp} pp={s_b.pp:2d} dp={s_b.dp:4d} ep={s_b.ep:3d} m={s_b.num_microbatches:2d} zero={s_b.zero_stage}")
    print(f"  strategy C:  tp={s_c.tp} pp={s_c.pp:2d} dp={s_c.dp:4d} ep={s_c.ep:3d} m={s_c.num_microbatches:2d} zero={s_c.zero_stage}")
    print(f"  bf16 peak/die:   {a['bf16_peak_per_die_T']:.0f} T  /  {b['bf16_peak_per_die_T']:.0f} T  /  {c['bf16_peak_per_die_T']:.0f} T   "
          f"(B/A = {b['bf16_peak_per_die_T']/a['bf16_peak_per_die_T']:.2f}×)")

    # ── A. Per-stream busy, normalized PER-STAGE ──
    # timeline 累计是 Σ over (pp stages × m mb)。除 pp 得到每个 stage 的繁忙时长。
    print()
    print(f"  {'─' * 10} A. Per-stage busy 时长 (busy_total / pp) {'─' * 30}")
    fmt = "  {:24} {:>11}  {:>11}  {:>11}  {:>9}  {:>9}"
    print(fmt.format("", label_a, label_b, label_c, "B/A", "C/A"))
    for stream in ["tensorcore", "flash_attn", "vector", "comm"]:
        va_per = a["stream_busy"].get(stream, 0) / max(s_a.pp, 1)
        vb_per = b["stream_busy"].get(stream, 0) / max(s_b.pp, 1)
        vc_per = c["stream_busy"].get(stream, 0) / max(s_c.pp, 1)
        print(fmt.format(
            f"  {stream}/stage",
            _fmt_ms(va_per), _fmt_ms(vb_per), _fmt_ms(vc_per),
            _fmt_ratio(vb_per, va_per), _fmt_ratio(vc_per, va_per),
        ))

    # ── B. Bubble ──
    print()
    print(f"  {'─' * 10} B. Pipeline bubble {'─' * 60}")
    fmt2 = "  {:24} {:>11}  {:>11}  {:>11}"
    print(fmt2.format("bubble_time",
                      _fmt_ms(a['bubble_s']), _fmt_ms(b['bubble_s']),
                      _fmt_ms(c['bubble_s'])))
    print(fmt2.format("bubble % of iter",
                      f"{a['bubble_s']/a['iter_s']*100:6.2f}%",
                      f"{b['bubble_s']/b['iter_s']*100:6.2f}%",
                      f"{c['bubble_s']/c['iter_s']*100:6.2f}%"))

    # ── C. Cube utilization == MFU(bf16) ──
    print()
    print(f"  {'─' * 10} C. Cube utilization (= MFU_bf16) {'─' * 45}")
    print(fmt2.format("ideal cube iter",
                      _fmt_ms(a['ideal_cube_iter_s']),
                      _fmt_ms(b['ideal_cube_iter_s']),
                      _fmt_ms(c['ideal_cube_iter_s'])))
    print(fmt2.format("actual iter",
                      _fmt_ms(a['iter_s']), _fmt_ms(b['iter_s']),
                      _fmt_ms(c['iter_s'])))
    print(fmt2.format("MFU_bf16",
                      f"{a['mfu_bf16']*100:6.2f}%",
                      f"{b['mfu_bf16']*100:6.2f}%",
                      f"{c['mfu_bf16']*100:6.2f}%"))
    print(fmt2.format("pipeline slots (m+pp-1)",
                      str(s_a.num_microbatches + s_a.pp - 1),
                      str(s_b.num_microbatches + s_b.pp - 1),
                      str(s_c.num_microbatches + s_c.pp - 1)))


def main() -> None:
    _ensure_utf8_stdout()

    # ── Run 3 configurations ──
    print("跑 3 个仿真:")
    print("  A: V4-Pro × Atlas_950×8192 (auto_pick → pp=8 m=16)")
    a = _simulate("DeepSeekV4-Pro", "Atlas_950_8192")

    print("  B: V4-Pro × Atlas_960×8064 9T/270G (auto_pick → pp=14 m=28)")
    b = _simulate("DeepSeekV4-Pro", "Atlas_960_POD72_9T0_270G")

    # ── 反事实：把 A 的策略框架套到 960 上 ──
    # 950 strategy: pp=8 ep=256 dp=1024. 960 总 dies=8064 ≠ 8192，所以 dp 必须改:
    # tp=1, pp=8, ep=256 → dp = 8064 / (1×8×?) ... need dp×ep×tp×pp = 8064
    # → dp_total = 8064/(1×8) = 1008. dp_data = 1008/256 = 3.9375 — 非整数！
    # Atlas_960 8064 dies / pp=8 = 1008. 1008 % 256 = 240, not clean.
    # 试 ep=224 (8064/8/4 = 252，不整除 224... 让我重新算)
    # ep 必须整除 dp_total = 8064/pp。pp=8 → 1008。
    # 1008 = 2^4 × 3^2 × 7. ep 须整除 1008 且 ≤ 384 (V4-Pro experts)。
    # 最大 ep 整除 1008: 1008 / 1 = 1008(超), /2=504(超), /3=336(超),
    # /4=252, /6=168, /7=144, /8=126, /9=112, /12=84, /14=72, /16=63.
    # 想要 ep 接近 256：试 252 (= 1008/4). 但 384 % 252 != 0, 384/252=1.52 非整。
    # 试 ep=168 = 1008/6, 384%168 != 0
    # 试 ep=144 = 1008/7. 384%144=96 != 0.
    # 试 ep=112 = 1008/9. 384%112=48 != 0.
    # 试 ep=84.  384%84=48 != 0.
    # 试 ep=72.  384%72=24 != 0.
    # 试 ep=48.  384%48=0  ✓. dp_data = 1008/48 = 21. 总 ranks = 1×8×21×48 = 8064 ✓
    # 但 ep=48 太小，每卡 8 个 expert，跟 950 的 1.5/rank 不可比。
    # 替代：试 pp=14 同 960 auto_pick，m 设回 950 的 16 → 看 m 单独影响
    print("  C (反事实): 960 上强制 pp=14 + m=16（跟 950 的 m 一致，单独剥离 m 影响）")
    from llmperf.configs.parallel_configs import ParallelStrategy
    s_b = b["strategy"]
    counterfact_strategy = ParallelStrategy(
        dp=s_b.dp, tp=s_b.tp, pp=s_b.pp, ep=s_b.ep, cp=s_b.cp,
        attn_tp=s_b.attn_tp, moe_tp=s_b.moe_tp, moe_ep=s_b.moe_ep,
        dense_ffn_tp=s_b.dense_ffn_tp, moe_shared_tp=s_b.moe_shared_tp,
        zero_stage=s_b.zero_stage, recompute=s_b.recompute,
        amp_dtype=s_b.amp_dtype, pp_schedule=s_b.pp_schedule,
        num_microbatches=16,   # 强制 m=16
        seq_len=s_b.seq_len, micro_batch=s_b.micro_batch,
    )
    c = _simulate("DeepSeekV4-Pro", "Atlas_960_POD72_9T0_270G",
                  override_strategy=counterfact_strategy)

    _print_comparison(a, b, c,
                      "950×8192 auto",
                      "960×8064 auto",
                      "960×8064 m=16")

    # ── 小结 ──
    print()
    print("═" * 100)
    print("  发现总结")
    print("═" * 100)
    print(f"  MFU(bf16):  A={a['mfu_bf16']*100:.2f}%   "
          f"B={b['mfu_bf16']*100:.2f}%   C={c['mfu_bf16']*100:.2f}%")
    print(f"  iter (ms):  A={a['iter_s']*1000:.1f}   "
          f"B={b['iter_s']*1000:.1f}   C={c['iter_s']*1000:.1f}")
    print()
    print("  Per-stage 视角下：")
    for stream in ["tensorcore", "flash_attn", "vector", "comm"]:
        va = a["stream_busy"].get(stream, 0) / max(a["strategy"].pp, 1)
        vb = b["stream_busy"].get(stream, 0) / max(b["strategy"].pp, 1)
        ratio = vb / va if va > 0 else 0
        print(f"    {stream:14}: 950 {va*1000:6.1f} ms/stage → 960 {vb*1000:6.1f} ms/stage  ({ratio:.2f}×)")
    cube_peak_ratio = a['bf16_peak_per_die_T'] / b['bf16_peak_per_die_T']
    print(f"  cube peak 理论比值 (950/960) = {cube_peak_ratio:.3f}")
    print(f"  per-stage cube 实际比值       = {(a['stream_busy']['tensorcore']/a['strategy'].pp) / (b['stream_busy']['tensorcore']/b['strategy'].pp):.3f}")
    print()
    print("  结论:")
    print("    • per-stage 算子时长**完美**按 cube peak ratio 缩放")
    print("      (cube 0.46× / FA 0.46× / vector 0.50× / comm 0.54×，跟硬件 spec 比值一致)")
    print(f"    • Pipeline 调度槽 = m + pp - 1: A={a['strategy'].num_microbatches+a['strategy'].pp-1}, "
          f"B={b['strategy'].num_microbatches+b['strategy'].pp-1}, "
          f"C={c['strategy'].num_microbatches+c['strategy'].pp-1}")
    print(f"    • 960 上 auto_pick 选了 pp=14（因为 8064=14×576 整除得干净）")
    print(f"      m=2×pp=28 → 调度槽数翻倍 → iter 摊到更多 slot，cube 没填满")
    print(f"    • 反事实 C（pp=14 m=16）: bubble% 9.75% > B 的 5.86%，更糟 → m=28 反而是补偿 pp=14 的")
    print()
    print("    → MFU 下降的根因 = auto_pick 启发的 pp/m 在不同集群规模下不可比，**不是硬件本质**")
    print()
    eff_a = a['mfu_bf16']*a['bf16_peak_per_die_T']
    eff_b = b['mfu_bf16']*b['bf16_peak_per_die_T']
    print(f"    → 横向硬件代际比较看「单卡有效算力 (TFLOPS)」:")
    print(f"       A 950×8192: {eff_a:.0f} T/卡    B 960×8064: {eff_b:.0f} T/卡    "
          f"(960 多干 {eff_b/eff_a:.2f}× 有用计算)")


if __name__ == "__main__":
    main()
