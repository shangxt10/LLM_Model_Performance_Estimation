from __future__ import annotations

import csv
from pathlib import Path

from llmperf.cli.run import run_simulation
from llmperf.configs.cluster_configs import CLUSTER_REGISTRY
from llmperf.configs.model_configs import MODEL_REGISTRY
from llmperf.core.strategy_search import auto_pick
from report_charts import add_charts_to_report


CLUSTER = "Ascend_970DT_8192"
SEQ_LEN = 4096
TOKEN_BUDGET = 64 * 1024 * 1024

MODELS = [
    "DeepSeekV4-Pro-Paper",
    "DeepSeekV4-X-20T-v1-Paper",
    "DeepSeekV4-X-20T-v2-Paper",
    "DeepSeekV4-X-20T-v3-Paper",
    "DeepSeekV4-X-20T-v4-Paper",
    "DeepSeekV4-X-20T-v5-Paper",
    "DeepSeekV4-X-20T-v6-Paper",
]


def _timeline_busy(result, strategy):
    pp = max(int(strategy.pp), 1)
    compute = 0.0
    comm = 0.0
    kernel_other = 0.0
    by_stream = {}
    by_op = {}
    for evt in result.timeline:
        scale = float(evt.extras.get("v2_outer_scale", 1.0))
        dur = max(float(evt.end - evt.start), 0.0) * scale / pp
        if evt.node_type == "compute":
            compute += dur
            by_op[evt.op_class] = by_op.get(evt.op_class, 0.0) + dur
        elif evt.node_type == "comm":
            comm += dur
        if evt.stream == "other":
            kernel_other += dur
        by_stream[evt.stream] = by_stream.get(evt.stream, 0.0) + dur
    return compute, comm, kernel_other, by_stream, by_op


def _strategy_summary(s) -> str:
    return (
        f"TP={s.tp}, PP={s.pp}, EP={s.ep}, DP={s.attn_dp}, "
        f"CP/SP={getattr(s, 'cp', 1)}/{s.sp}, "
        f"attn_tp={s.attn_tp}, moe_tp={s.moe_tp}, moe_ep={s.moe_ep}, "
        f"zero={s.zero_stage}, recompute={s.recompute}, "
        f"amp={s.amp_dtype}, nmb={s.num_microbatches}"
    )


def _memory_status_zh(status: str) -> str:
    return {
        "safe": "安全",
        "swap": "发生 swap",
        "oom": "OOM",
    }.get(status, status)


def _bottleneck_zh(name: str) -> str:
    return {
        "comm_intra": "片内/域内通信",
        "comm_inter": "跨节点/跨域通信",
        "compute": "计算",
        "memory": "HBM/内存",
        "balanced": "混合",
    }.get(name, name)


def _classify_bottleneck(row: dict) -> str:
    if row["comm_busy_share_pct"] >= 50:
        return "通信主导"
    if row["hbm_contention_busy_ms"] / max(row["iter_time_ms"], 1e-9) > 0.2:
        return "对 HBM 争用敏感"
    if row["cube_util_equiv_pct"] > row["inter_superpod_link_util_equiv_pct"]:
        return "对 Cube/GEMM 计算敏感"
    return "混合瓶颈"


def _read_bf16_rows(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return {row["model"]: row for row in csv.DictReader(f)}


def _float(row: dict, key: str) -> float:
    return float(row[key])


def main() -> None:
    cluster = CLUSTER_REGISTRY[CLUSTER]
    rows = []

    for model_name in MODELS:
        model = MODEL_REGISTRY[model_name]
        picked = auto_pick(
            model,
            cluster,
            seq_len=SEQ_LEN,
            token_budget=TOKEN_BUDGET,
        )
        strategy = picked.strategy
        cfg = {
            "model": model_name,
            "cluster": CLUSTER,
            "strategy": strategy.model_dump(),
            "v2_enable_hbm_contention": True,
        }
        val, result, metrics = run_simulation(cfg)
        compute_busy, comm_busy, kernel_other, by_stream, by_op = _timeline_busy(
            result, strategy
        )
        iter_time = float(result.iter_time_p50)
        total_busy = compute_busy + comm_busy
        compute_share = compute_busy / total_busy if total_busy > 0 else 0.0
        comm_share = comm_busy / total_busy if total_busy > 0 else 0.0

        bd = result.breakdown
        pp_bubble = float(getattr(result, "bubble_time", 0.0) or bd.get("bubble", 0.0))
        straggler = float(bd.get("straggler", 0.0))
        hbm_busy = float(bd.get("v2_hbm_contention_busy", 0.0))
        phase_total = float(
            bd.get("fwd", 0.0)
            + bd.get("bwd", 0.0)
            + bd.get("recompute", 0.0)
            + bd.get("optim", 0.0)
        )
        hbm_peak = float(
            bd.get("pp_max_die_hbm_peak_gb", 0.0)
            or val.memory.total / 1e9
        )
        oom_or_swap = val.memory_status in ("oom", "swap")
        top_ops = sorted(by_op.items(), key=lambda x: x[1], reverse=True)[:5]

        rows.append(
            {
                "model": model_name,
                "amp_dtype": strategy.amp_dtype,
                "iter_time_ms": iter_time * 1000,
                "mfu_bf16_pct": metrics.mfu_bf16 * 100,
                "native_mfu_pct": metrics.mfu * 100,
                "hfu_pct": metrics.hfu * 100,
                "mbu_pct": metrics.mbu * 100,
                "tokens_per_sec_per_gpu": metrics.tokens_per_sec_per_gpu,
                "total_params_T": metrics.total_params / 1e12,
                "active_params_B": metrics.active_params / 1e9,
                "exposed_compute_ms": compute_busy * 1000,
                "exposed_comm_ms": comm_busy * 1000,
                "phase_total_ms": phase_total * 1000,
                "hbm_contention_busy_ms": hbm_busy * 1000,
                "pp_bubble_ms": pp_bubble * 1000,
                "straggler_ms": straggler * 1000,
                "kernel_host_overhead_ms": kernel_other * 1000,
                "memory_peak_gb": hbm_peak,
                "memory_status": val.memory_status,
                "oom_or_swap": oom_or_swap,
                "bottleneck": result.bottleneck_class,
                "compute_busy_share_pct": compute_share * 100,
                "comm_busy_share_pct": comm_share * 100,
                "hbm_util_equiv_pct": by_stream.get("hbm", 0.0) / iter_time * 100
                if iter_time > 0
                else 0.0,
                "cube_util_equiv_pct": float(bd.get("v2_util_cube", 0.0))
                / iter_time
                * 100
                if iter_time > 0
                else 0.0,
                "vector_util_equiv_pct": float(bd.get("v2_util_vector", 0.0))
                / iter_time
                * 100
                if iter_time > 0
                else 0.0,
                "inter_superpod_link_util_equiv_pct": float(
                    bd.get("v2_util_tier_link:inter_superpod_8192", 0.0)
                )
                / iter_time
                * 100
                if iter_time > 0
                else 0.0,
                "strategy": _strategy_summary(strategy),
                "top_ops_by_busy": "; ".join(
                    f"{name}:{dur / iter_time * 100:.1f}%" if iter_time > 0 else name
                    for name, dur in top_ops
                ),
            }
        )

    out_dir = Path("output")
    out_dir.mkdir(exist_ok=True)
    csv_path = out_dir / "ascend970dt_deepseekv4_x20t_paper_simulation.csv"
    md_path = out_dir / "ascend970dt_deepseekv4_x20t_paper_report.md"

    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    bf16_rows = _read_bf16_rows(
        out_dir / "ascend970dt_deepseekv4_x20t_bf16_simulation.csv"
    )
    base = rows[0]
    lines = [
        "# Ascend_970DT_8192 DeepSeekV4/X-20T Paper 训练仿真报告",
        "",
        f"集群：`{CLUSTER}`；序列长度 seq_len={SEQ_LEN}；"
        f"token_budget={TOKEN_BUDGET:,}；单 die HBM=14.4 TB/s、288 GB。",
        "",
        "说明：",
        "- 本报告运行 Paper 模型路径，auto_pick 会使用 `paper_amp_dtype=fp4`，并启用专家与 indexer 的 FP4 QAT 字段。",
        "- `MFU BF16` 仍按 BF16 峰值归一化，方便和 BF16 报告横向比较；`native MFU` 按当前训练精度的原生峰值归一化，本报告中即 FP4 峰值口径。",
        "- v4/v5/v6 仍是分析近似：Engram 按全局切分稀疏表计入 HBM；KV Mirror 只缩放 CSA/HCA 的 K/V 与 indexer 侧工作量。",
        "- `exposed_compute_ms` 和 `exposed_comm_ms` 是按 PP 归一后的 timeline 忙碌时间；`phase_total_ms` 是 DAG 阶段总时长参考值。",
        "",
        "## 总览",
        "",
        "| 模型 | AMP | 单 iter 时间 ms | MFU BF16 | native MFU | HFU | MBU | 显存峰值 GB | 显存状态 | 主要瓶颈 | 推荐并行策略 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['model']} | {r['amp_dtype']} | {r['iter_time_ms']:.1f} | "
            f"{r['mfu_bf16_pct']:.2f}% | {r['native_mfu_pct']:.2f}% | "
            f"{r['hfu_pct']:.2f}% | {r['mbu_pct']:.2f}% | "
            f"{r['memory_peak_gb']:.1f} | {_memory_status_zh(r['memory_status'])} | "
            f"{_bottleneck_zh(r['bottleneck'])} | {r['strategy']} |"
        )

    lines += [
        "",
        "## 相比 DeepSeekV4-Pro-Paper 的变化",
        "",
        "| 模型 | 单 iter 时间变化 | MFU BF16 变化 | native MFU 变化 | 激活参数量 | 计算忙碌占比 | 通信忙碌占比 | HBM 争用时间 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows[1:]:
        lines.append(
            f"| {r['model']} | "
            f"{(r['iter_time_ms'] / base['iter_time_ms'] - 1) * 100:+.1f}% | "
            f"{r['mfu_bf16_pct'] - base['mfu_bf16_pct']:+.2f} pp | "
            f"{r['native_mfu_pct'] - base['native_mfu_pct']:+.2f} pp | "
            f"{r['active_params_B']:.0f}B | "
            f"{r['compute_busy_share_pct']:.1f}% | "
            f"{r['comm_busy_share_pct']:.1f}% | "
            f"{r['hbm_contention_busy_ms']:.1f} ms |"
        )

    if bf16_rows:
        lines += [
            "",
            "## 相比对应 BF16 模型的变化",
            "",
            "| Paper 模型 | BF16 对照 | iter 加速 | MFU BF16 变化 | native MFU 变化 | 显存峰值变化 |",
            "|---|---|---:|---:|---:|---:|",
        ]
        for r in rows:
            bf16_name = r["model"].replace("-Paper", "-BF16")
            b = bf16_rows.get(bf16_name)
            if not b:
                continue
            speedup = _float(b, "iter_time_ms") / r["iter_time_ms"]
            lines.append(
                f"| {r['model']} | {bf16_name} | {speedup:.2f}x | "
                f"{r['mfu_bf16_pct'] - _float(b, 'mfu_bf16_pct'):+.2f} pp | "
                f"{r['native_mfu_pct'] - _float(b, 'native_mfu_pct'):+.2f} pp | "
                f"{r['memory_peak_gb'] - _float(b, 'memory_peak_gb'):+.1f} GB |"
            )

    lines += [
        "",
        "## 瓶颈解读",
        "",
    ]
    for r in rows:
        lines.append(
            f"- `{r['model']}`：{_classify_bottleneck(r)}；"
            f"主要忙碌算子：{r['top_ops_by_busy']}。"
        )

    lines += [
        "",
        "## 结论",
        "",
        "- Paper 路径把主训练精度切到 FP4 后，计算侧时长显著下降，但 8192 die 规模下通信仍是主要限制因素。",
        "- DeepSeekV4-Pro-Paper 的 active params 仍只有约 36.5B，模型计算粒度偏小，所以即使 FP4 提升计算峰值，整体仍更容易被通信和并行调度限制。",
        "- X-20T-v1/v2 通过更大的激活计算量更好地填充 970DT 的计算资源，MFU BF16 显著高于 Pro；v2 计算更轻、iter 更短，但通信占比仍高。",
        "- X-20T-v3 是高激活方案，active params 接近 910B，A2A 与专家通信压力最大，端到端 iter_time 明显拉长，是网络/EP 拓扑最敏感的压力测试。",
        "- X-20T-v4 的 4T Engram 主要增加持久显存，不增加稠密 optimizer 扫描，因此本建模下 iter_time 与 v1 基本一致；显存峰值小幅增加。",
        "- X-20T-v5/v6 的 KV Mirror 会降低 attention K/V 与 indexer 侧工作量，但这些模型当前 MoE/通信占主导，端到端收益有限。",
        "",
        f"CSV: `{csv_path.as_posix()}`",
    ]

    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    add_charts_to_report(
        csv_path,
        md_path,
        title="图表",
        prefix="ascend970dt_deepseekv4_x20t_paper",
    )
    print(csv_path)
    print(md_path)


if __name__ == "__main__":
    main()
