from __future__ import annotations

import csv
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from llmperf.cli.run import run_simulation
from llmperf.configs.cluster_configs import CLUSTER_REGISTRY
from llmperf.configs.model_configs import MODEL_REGISTRY
from llmperf.configs.parallel_configs import ParallelStrategy
from llmperf.core.strategy_search import auto_pick
from llmperf.models.op_model import DTYPE_BYTES
from report_common import display_model_name, kv_cache_estimate_gb, short_model_name


CLUSTER = "Ascend_970DT_8192"
SEQ_LENS = [4096, 16384, 32768, 131072]
TOKEN_BUDGET = 64 * 1024 * 1024

MODELS = [
    "DeepSeekV4-Pro-BF16",
    "DeepSeekV4-X-20T-v1-BF16",
    "DeepSeekV4-X-20T-v2-BF16",
    "DeepSeekV4-X-20T-v3-BF16",
    "DeepSeekV4-X-20T-v4-BF16",
    "DeepSeekV4-X-20T-v5-BF16",
    "DeepSeekV4-X-20T-v6-BF16",
    "DeepSeekV4-Pro-Paper",
    "DeepSeekV4-X-20T-v1-Paper",
    "DeepSeekV4-X-20T-v2-Paper",
    "DeepSeekV4-X-20T-v3-Paper",
    "DeepSeekV4-X-20T-v4-Paper",
    "DeepSeekV4-X-20T-v5-Paper",
    "DeepSeekV4-X-20T-v6-Paper",
]

CHART_MODELS = [
    "DeepSeekV4-Pro-BF16",
    "DeepSeekV4-X-20T-v1-BF16",
    "DeepSeekV4-X-20T-v3-BF16",
    "DeepSeekV4-X-20T-v5-BF16",
    "DeepSeekV4-X-20T-v6-BF16",
    "DeepSeekV4-Pro-Paper",
    "DeepSeekV4-X-20T-v1-Paper",
    "DeepSeekV4-X-20T-v3-Paper",
    "DeepSeekV4-X-20T-v5-Paper",
    "DeepSeekV4-X-20T-v6-Paper",
]

W = 1600
H = 1050
PAD = 72
BG = (255, 255, 255)
FG = (28, 33, 40)
MUTED = (100, 112, 128)
GRID = (226, 231, 237)
COLORS = [
    (39, 110, 241),
    (238, 137, 45),
    (16, 150, 136),
    (126, 87, 194),
    (215, 82, 82),
    (70, 130, 90),
    (155, 100, 25),
]


def _font(size: int, bold: bool = False):
    candidates = [
        "C:/Windows/Fonts/msyhbd.ttc" if bold else "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/simhei.ttf",
        "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


FONT_TITLE = _font(34, True)
FONT_SUB = _font(22)
FONT_LABEL = _font(17)
FONT_SMALL = _font(14)
FONT_BOLD = _font(17, True)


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


def _precision(model_name: str) -> str:
    return "Paper" if model_name.endswith("-Paper") else "BF16"


def _memory_status_zh(status: str) -> str:
    return {"safe": "安全", "swap": "发生 swap", "oom": "OOM"}.get(status, status)


def _bottleneck_zh(name: str) -> str:
    return {
        "comm_intra": "片内/域内通信",
        "comm_inter": "跨节点/跨域通信",
        "compute": "计算",
        "memory": "HBM/内存",
        "balanced": "混合",
    }.get(name, name)


def _nice_max(value: float) -> float:
    if value <= 0:
        return 1.0
    exp = math.floor(math.log10(value))
    base = 10**exp
    for m in (1, 2, 5, 10):
        if value <= m * base:
            return m * base
    return 10 * base


def _largest_factor_le(limit: int, *numbers: int) -> int:
    limit = max(int(limit), 1)
    for value in range(limit, 0, -1):
        if all(n % value == 0 for n in numbers if n > 0):
            return value
    return 1


def _longseq_strategy(model, strategy: ParallelStrategy, seq_len: int) -> ParallelStrategy:
    """Free rank space for SP/CP when long-context activation would dominate."""
    if seq_len <= 4096:
        return strategy

    sp_target = max(1, seq_len // 4096)
    rank_space = int(strategy.attn_dp) * int(strategy.sp)
    sp = _largest_factor_le(min(sp_target, rank_space), rank_space)
    if sp <= 1:
        return strategy

    attn_dp = max(rank_space // sp, 1)
    num_experts = int(getattr(model, "num_routed_experts", 1) or 1)
    ep_limit = min(int(strategy.ep), attn_dp, num_experts)
    ep = _largest_factor_le(ep_limit, attn_dp, num_experts)
    if ep < 1:
        ep = 1

    return strategy.model_copy(
        update={
            "attn_dp": attn_dp,
            "sp": sp,
            "ep": ep,
            "moe_ep": ep,
            "seq_len": seq_len,
        }
    )


def _draw_line_chart(
    rows: list[dict],
    precision: str,
    key: str,
    title: str,
    unit: str,
    out_path: Path,
    lower_is_better: bool = False,
) -> None:
    chart_rows = [
        r for r in rows
        if r["precision"] == precision and r["model"] in CHART_MODELS
        and r.get("error", "") == ""
    ]
    by_model: dict[str, list[dict]] = {}
    for row in chart_rows:
        by_model.setdefault(row["model"], []).append(row)
    for values in by_model.values():
        values.sort(key=lambda r: int(r["seq_len"]))

    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    d.text((PAD, 42), title, font=FONT_TITLE, fill=FG)
    d.text(
        (PAD, 84),
        f"{precision}; {'lower is better' if lower_is_better else 'higher is better'}",
        font=FONT_SUB,
        fill=MUTED,
    )

    left, right = 170, W - 420
    top, bottom = 150, H - 140
    seqs = SEQ_LENS
    values = [float(r[key]) for r in chart_rows if r.get("error", "") == ""]
    max_v = _nice_max(max(values) * 1.08 if values else 1.0)

    for i in range(6):
        y = bottom - (bottom - top) * i / 5
        d.line([(left, y), (right, y)], fill=GRID, width=1)
        d.text((left - 12, y), f"{max_v * i / 5:.0f}", font=FONT_SMALL, fill=MUTED, anchor="rm")
    for idx, seq in enumerate(seqs):
        x = left + (right - left) * idx / max(len(seqs) - 1, 1)
        d.line([(x, top), (x, bottom)], fill=GRID, width=1)
        d.text((x, bottom + 16), f"{seq // 1024}K", font=FONT_LABEL, fill=FG, anchor="ma")

    n_series = max(len(by_model), 1)
    for idx, (model, series) in enumerate(by_model.items()):
        color = COLORS[idx % len(COLORS)]
        x_jitter = (idx - (n_series - 1) / 2) * 5.0
        points = []
        for row in series:
            seq_idx = seqs.index(int(row["seq_len"]))
            x = left + (right - left) * seq_idx / max(len(seqs) - 1, 1) + x_jitter
            y = bottom - (bottom - top) * float(row[key]) / max_v
            points.append((x, y))
        if len(points) >= 2:
            d.line(points, fill=color, width=4)
        for x, y in points:
            d.ellipse((x - 5, y - 5, x + 5, y + 5), fill=color)

        legend_y = top + idx * 34
        legend_x = right + 36
        d.line([(legend_x, legend_y), (legend_x + 30, legend_y)], fill=color, width=4)
        d.text((legend_x + 42, legend_y), short_model_name(model), font=FONT_SMALL, fill=FG, anchor="lm")

    d.line([(left, bottom), (right, bottom)], fill=MUTED, width=2)
    d.line([(left, top), (left, bottom)], fill=MUTED, width=2)
    d.text((right, bottom + 52), "seq_len", font=FONT_LABEL, fill=MUTED, anchor="rm")
    d.text((left, top - 28), unit, font=FONT_LABEL, fill=MUTED, anchor="lm")
    img.save(out_path)


def _draw_kv_chart(rows: list[dict], out_path: Path) -> None:
    chart_rows = [
        r for r in rows
        if "X-20T-v5" in r["model"] or "X-20T-v6" in r["model"]
        if r.get("error", "") == ""
    ]
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    d.text((PAD, 42), "KV Mirror saved KV-cache estimate", font=FONT_TITLE, fill=FG)
    d.text((PAD, 84), "Per-die estimate; training attention-state upper bound is reported in CSV", font=FONT_SUB, fill=MUTED)

    left, right = 180, W - 420
    top, bottom = 150, H - 140
    max_v = _nice_max(max(float(r["kv_cache_saved_est_gb"]) for r in chart_rows) * 1.2)
    for i in range(6):
        y = bottom - (bottom - top) * i / 5
        d.line([(left, y), (right, y)], fill=GRID, width=1)
        d.text((left - 12, y), f"{max_v * i / 5:.3f}", font=FONT_SMALL, fill=MUTED, anchor="rm")
    for idx, seq in enumerate(SEQ_LENS):
        x = left + (right - left) * idx / max(len(SEQ_LENS) - 1, 1)
        d.line([(x, top), (x, bottom)], fill=GRID, width=1)
        d.text((x, bottom + 16), f"{seq // 1024}K", font=FONT_LABEL, fill=FG, anchor="ma")

    by_model: dict[str, list[dict]] = {}
    for row in chart_rows:
        by_model.setdefault(row["model"], []).append(row)
    n_series = max(len(by_model), 1)
    for idx, (model, series) in enumerate(sorted(by_model.items())):
        color = COLORS[idx % len(COLORS)]
        x_jitter = (idx - (n_series - 1) / 2) * 5.0
        series.sort(key=lambda r: int(r["seq_len"]))
        points = []
        for row in series:
            seq_idx = SEQ_LENS.index(int(row["seq_len"]))
            x = left + (right - left) * seq_idx / max(len(SEQ_LENS) - 1, 1) + x_jitter
            y = bottom - (bottom - top) * float(row["kv_cache_saved_est_gb"]) / max_v
            points.append((x, y))
        if len(points) >= 2:
            d.line(points, fill=color, width=4)
        for x, y in points:
            d.ellipse((x - 5, y - 5, x + 5, y + 5), fill=color)
        legend_y = top + idx * 32
        legend_x = right + 36
        d.line([(legend_x, legend_y), (legend_x + 30, legend_y)], fill=color, width=4)
        d.text((legend_x + 42, legend_y), short_model_name(model), font=FONT_SMALL, fill=FG, anchor="lm")

    d.line([(left, bottom), (right, bottom)], fill=MUTED, width=2)
    d.line([(left, top), (left, bottom)], fill=MUTED, width=2)
    d.text((left, top - 28), "GB", font=FONT_LABEL, fill=MUTED, anchor="lm")
    img.save(out_path)


def _write_charts(rows: list[dict], out_dir: Path) -> list[Path]:
    paths = [
        out_dir / "ascend970dt_longseq_bf16_iter.png",
        out_dir / "ascend970dt_longseq_bf16_mfu.png",
        out_dir / "ascend970dt_longseq_bf16_memory.png",
        out_dir / "ascend970dt_longseq_paper_iter.png",
        out_dir / "ascend970dt_longseq_paper_mfu.png",
        out_dir / "ascend970dt_longseq_paper_memory.png",
        out_dir / "ascend970dt_longseq_kv_mirror.png",
    ]
    _draw_line_chart(rows, "BF16", "iter_time_ms", "Long sequence iter time", "ms", paths[0], True)
    _draw_line_chart(rows, "BF16", "mfu_bf16_pct", "Long sequence MFU BF16", "%", paths[1])
    _draw_line_chart(rows, "BF16", "memory_peak_gb", "Long sequence HBM peak", "GB", paths[2], True)
    _draw_line_chart(rows, "Paper", "iter_time_ms", "Long sequence iter time", "ms", paths[3], True)
    _draw_line_chart(rows, "Paper", "mfu_bf16_pct", "Long sequence MFU BF16", "%", paths[4])
    _draw_line_chart(rows, "Paper", "memory_peak_gb", "Long sequence HBM peak", "GB", paths[5], True)
    _draw_kv_chart(rows, paths[6])
    return paths


def _best_rows(rows: list[dict], precision: str, seq_len: int) -> list[dict]:
    return [
        r for r in rows
        if r["precision"] == precision and int(r["seq_len"]) == seq_len
    ]


def main() -> None:
    cluster = CLUSTER_REGISTRY[CLUSTER]
    rows: list[dict] = []

    for seq_len in SEQ_LENS:
        for model_name in MODELS:
            model = MODEL_REGISTRY[model_name]
            picked = auto_pick(
                model,
                cluster,
                seq_len=seq_len,
                token_budget=TOKEN_BUDGET,
            )
            strategy = _longseq_strategy(model, picked.strategy, seq_len)
            cfg = {
                "model": model_name,
                "cluster": CLUSTER,
                "strategy": strategy.model_dump(),
                "v2_enable_hbm_contention": True,
            }
            try:
                val, result, metrics = run_simulation(cfg)
            except SystemExit as exc:
                rows.append(
                    {
                        "model": model_name,
                        "display_model": display_model_name(model_name),
                        "precision": _precision(model_name),
                        "seq_len": seq_len,
                        "amp_dtype": strategy.amp_dtype,
                        "iter_time_ms": 0.0,
                        "mfu_bf16_pct": 0.0,
                        "native_mfu_pct": 0.0,
                        "hfu_pct": 0.0,
                        "mbu_pct": 0.0,
                        "tokens_per_sec_per_gpu": 0.0,
                        "total_params_T": 0.0,
                        "active_params_B": 0.0,
                        "exposed_compute_ms": 0.0,
                        "exposed_comm_ms": 0.0,
                        "hbm_contention_busy_ms": 0.0,
                        "pp_bubble_ms": 0.0,
                        "straggler_ms": 0.0,
                        "kernel_host_overhead_ms": 0.0,
                        "memory_peak_gb": 0.0,
                        "engram_memory_gb": 0.0,
                        "kv_mirror_reuse_pct": float(
                            getattr(model, "kv_mirror_reuse_ratio", 0.0)
                        )
                        * 100,
                        "kv_cache_base_est_gb": 0.0,
                        "kv_cache_saved_est_gb": 0.0,
                        "kv_side_state_saved_upper_est_gb": 0.0,
                        "memory_status": "invalid",
                        "oom_or_swap": True,
                        "bottleneck": "invalid",
                        "compute_busy_share_pct": 0.0,
                        "comm_busy_share_pct": 0.0,
                        "hbm_util_equiv_pct": 0.0,
                        "cube_util_equiv_pct": 0.0,
                        "vector_util_equiv_pct": 0.0,
                        "inter_superpod_link_util_equiv_pct": 0.0,
                        "strategy": _strategy_summary(strategy),
                        "top_ops_by_busy": "",
                        "error": str(exc).replace("\n", " "),
                    }
                )
                continue
            compute_busy, comm_busy, kernel_other, by_stream, by_op = _timeline_busy(
                result, strategy
            )
            iter_time = float(result.iter_time_p50)
            total_busy = compute_busy + comm_busy
            compute_share = compute_busy / total_busy if total_busy > 0 else 0.0
            comm_share = comm_busy / total_busy if total_busy > 0 else 0.0
            bd = result.breakdown
            hbm_peak = float(
                bd.get("pp_max_die_hbm_peak_gb", 0.0)
                or val.memory.total / 1e9
            )
            dtype_bytes = DTYPE_BYTES[strategy.amp_dtype]
            kv_base, kv_saved, kv_upper = kv_cache_estimate_gb(
                model, strategy, val.memory, seq_len, dtype_bytes
            )
            top_ops = sorted(by_op.items(), key=lambda x: x[1], reverse=True)[:5]
            rows.append(
                {
                    "model": model_name,
                    "display_model": display_model_name(model_name),
                    "precision": _precision(model_name),
                    "seq_len": seq_len,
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
                    "hbm_contention_busy_ms": float(bd.get("v2_hbm_contention_busy", 0.0)) * 1000,
                    "pp_bubble_ms": float(getattr(result, "bubble_time", 0.0) or bd.get("bubble", 0.0)) * 1000,
                    "straggler_ms": float(bd.get("straggler", 0.0)) * 1000,
                    "kernel_host_overhead_ms": kernel_other * 1000,
                    "memory_peak_gb": hbm_peak,
                    "engram_memory_gb": float(val.memory.param_engram_bytes) / 1e9,
                    "kv_mirror_reuse_pct": float(getattr(model, "kv_mirror_reuse_ratio", 0.0)) * 100,
                    "kv_cache_base_est_gb": kv_base,
                    "kv_cache_saved_est_gb": kv_saved,
                    "kv_side_state_saved_upper_est_gb": kv_upper,
                    "memory_status": val.memory_status,
                    "oom_or_swap": val.memory_status in ("oom", "swap"),
                    "bottleneck": result.bottleneck_class,
                    "compute_busy_share_pct": compute_share * 100,
                    "comm_busy_share_pct": comm_share * 100,
                    "hbm_util_equiv_pct": by_stream.get("hbm", 0.0) / iter_time * 100 if iter_time > 0 else 0.0,
                    "cube_util_equiv_pct": float(bd.get("v2_util_cube", 0.0)) / iter_time * 100 if iter_time > 0 else 0.0,
                    "vector_util_equiv_pct": float(bd.get("v2_util_vector", 0.0)) / iter_time * 100 if iter_time > 0 else 0.0,
                    "inter_superpod_link_util_equiv_pct": float(
                        bd.get("v2_util_tier_link:inter_superpod_8192", 0.0)
                    ) / iter_time * 100 if iter_time > 0 else 0.0,
                    "strategy": _strategy_summary(strategy),
                    "top_ops_by_busy": "; ".join(
                        f"{name}:{dur / iter_time * 100:.1f}%" if iter_time > 0 else name
                        for name, dur in top_ops
                    ),
                    "error": "",
                }
            )

    out_dir = Path("output")
    out_dir.mkdir(exist_ok=True)
    csv_path = out_dir / "ascend970dt_deepseekv4_x20t_longseq_simulation.csv"
    md_path = out_dir / "ascend970dt_deepseekv4_x20t_longseq_report.md"

    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    chart_paths = _write_charts(rows, out_dir)

    lines = [
        "# Ascend_970DT_8192 DeepSeekV4/X-20T 长序列训练仿真报告",
        "",
        f"集群：`{CLUSTER}`；序列长度：4K / 16K / 32K / 128K；"
        f"固定 token_budget={TOKEN_BUDGET:,}；单 die HBM=14.4 TB/s、288 GB。",
        "",
        "说明：",
        "- 本报告采用固定 token_budget 口径，长序列下 auto_pick 会相应调整每步 batch/并行策略。",
        "- 覆盖 BF16 与 Paper 两条路径；Paper 路径使用 `paper_amp_dtype=fp4`。",
        "- KV cache 为 MQA/CSA-HCA 的 K/V cache 等价估算；训练显存主要由 activation/recompute 状态决定，所以同时给出 attention/KV 状态节省上界。",
        "",
        "## 图表",
        "",
    ]
    for path in chart_paths:
        lines += [f"![{path.stem}]({path.name})", ""]

    lines += [
        "## 128K 长序列总览",
        "",
        "| 精度 | 模型 | iter ms | MFU BF16 | native MFU | MBU | 显存 GB | 状态 | 计算占比 | 通信占比 | 策略 |",
        "|---|---|---:|---:|---:|---:|---:|---|---:|---:|---|",
    ]
    for precision in ("BF16", "Paper"):
        for r in _best_rows(rows, precision, 131072):
            if r.get("error"):
                lines.append(
                    f"| {precision} | {r['display_model']} | - | - | - | - | - | "
                    f"不可行 | - | - | {r['error']} |"
                )
            else:
                lines.append(
                    f"| {precision} | {r['display_model']} | {r['iter_time_ms']:.1f} | "
                    f"{r['mfu_bf16_pct']:.2f}% | {r['native_mfu_pct']:.2f}% | "
                    f"{r['mbu_pct']:.2f}% | {r['memory_peak_gb']:.1f} | "
                    f"{_memory_status_zh(r['memory_status'])} | "
                    f"{r['compute_busy_share_pct']:.1f}% | {r['comm_busy_share_pct']:.1f}% | "
                    f"{r['strategy']} |"
                )

    lines += [
        "",
        "## KV Mirror / Engram 长序列内存分析",
        "",
        "| 精度 | seq_len | 模型 | Engram 单 die 显存 | KV Mirror 复用 | KV cache 基线估算 | KV cache 节省估算 | attention/KV 状态节省上界 |",
        "|---|---:|---|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        if "X-20T-v4" not in r["model"] and "X-20T-v5" not in r["model"] and "X-20T-v6" not in r["model"]:
            continue
        lines.append(
            f"| {r['precision']} | {int(r['seq_len']) // 1024}K | {r['display_model']} | "
            f"{r['engram_memory_gb']:.2f} GB | {r['kv_mirror_reuse_pct']:.1f}% | "
            f"{r['kv_cache_base_est_gb']:.3f} GB | {r['kv_cache_saved_est_gb']:.3f} GB | "
            f"{r['kv_side_state_saved_upper_est_gb']:.2f} GB |"
        )

    lines += [
        "",
        "## 结论",
        "",
        "- 4K 到 128K 的 sweep 可以观察 attention/KV 相关压力是否从 MoE 通信中浮现出来。",
        "- 如果 v5/v6 在 128K 仍只带来很小收益，说明当前瓶颈仍主要在 MoE/EP/A2A 通信，而不是 KV 或 indexer 侧。",
        "- v4 的 Engram 主要表现为单 die 持久显存增加；由于按稀疏表建模且不参与稠密 optimizer 扫描，长序列下 iter_time 仍应接近 v1。",
        "- 芯片设计上，若长序列下 MBU/HBM contention 明显上升，应优先增加 HBM 带宽和容量；若通信占比仍高，优先增强互联、A2A offload 和跨 superpod 带宽；只有计算占比显著上升时，继续增加 Cube/FP4/FP8 峰值才会直接提高 MFU。",
        "",
        f"CSV: `{csv_path.as_posix()}`",
    ]

    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(csv_path)
    print(md_path)


if __name__ == "__main__":
    main()
