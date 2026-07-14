from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from llmperf.cli.run import run_simulation
from llmperf.configs.cluster_configs import CLUSTER_REGISTRY
from llmperf.configs.model_configs import MODEL_REGISTRY
from llmperf.configs.parallel_configs import ParallelStrategy
from llmperf.core.strategy_search import auto_pick
from llmperf.core.strategy_validator import validate_strategy
from llmperf.models.op_model import DTYPE_BYTES
from scripts.report_common import display_model_name, kv_cache_estimate_gb


CLUSTER = "Ascend_970DT_8192"
SEQ_LENS = [16_384, 32_768, 65_536, 131_072]
TOKEN_BUDGET = 64 * 1024 * 1024

MODELS = [
    "DeepSeekV4-Pro-BF16",
    "DeepSeekV4-X-20T-v1-BF16",
    "DeepSeekV4-X-20T-v2-BF16",
    "DeepSeekV4-X-20T-v3-BF16",
    "DeepSeekV4-X-20T-v4-BF16",
    "DeepSeekV4-X-20T-v5-BF16",
    "DeepSeekV4-X-20T-v6-BF16",
]

PP_CANDIDATES = [1, 4, 8]
ZERO_CANDIDATES = [1, 2, 3]
RECOMPUTE_CANDIDATES = ["none", "selective", "sublayer", "full"]
OFFLOAD_CANDIDATES = [False, True]


@dataclass(frozen=True)
class Candidate:
    model: str
    seq_len: int
    strategy: dict[str, Any]
    tag: str


def _largest_factor_le(limit: int, *numbers: int) -> int:
    limit = max(int(limit), 1)
    for value in range(limit, 0, -1):
        if all(n % value == 0 for n in numbers if n > 0):
            return value
    return 1


def _sp_candidates(seq_len: int) -> list[int]:
    values = {
        max(1, seq_len // 4096),
        max(1, seq_len // 8192),
        max(1, seq_len // 16384),
    }
    return sorted(values, reverse=True)


def _nmb_for_token_budget(seq_len: int, attn_dp: int) -> int:
    target_sequences = max(1, TOKEN_BUDGET // max(seq_len, 1))
    return max(1, min(32, target_sequences // max(attn_dp, 1)))


def _strategy_summary(s: ParallelStrategy) -> str:
    return (
        f"pp={s.pp} sp={s.sp} dp={s.attn_dp} ep={s.moe_ep} "
        f"z={s.zero_stage} rc={s.recompute} off={s.offload_activations} "
        f"nmb={s.num_microbatches} hsdp={s.hsdp_group_size}"
    )


def _timeline_busy(result, strategy: ParallelStrategy) -> tuple[float, float, dict[str, float], dict[str, float]]:
    pp = max(int(strategy.pp), 1)
    compute = 0.0
    comm = 0.0
    by_stream: dict[str, float] = {}
    by_op: dict[str, float] = {}
    for evt in result.timeline:
        scale = float(evt.extras.get("v2_outer_scale", 1.0))
        dur = max(float(evt.end - evt.start), 0.0) * scale / pp
        if evt.node_type == "compute":
            compute += dur
            by_op[evt.op_class] = by_op.get(evt.op_class, 0.0) + dur
        elif evt.node_type == "comm":
            comm += dur
        by_stream[evt.stream] = by_stream.get(evt.stream, 0.0) + dur
    return compute, comm, by_stream, by_op


def _make_candidates(model_name: str, seq_len: int) -> list[Candidate]:
    model = MODEL_REGISTRY[model_name]
    cluster = CLUSTER_REGISTRY[CLUSTER]
    base = auto_pick(
        model,
        cluster,
        seq_len=seq_len,
        token_budget=TOKEN_BUDGET,
    ).strategy.model_dump()

    total_dies = int(cluster.total_dies)
    num_experts = int(getattr(model, "num_routed_experts", 1) or 1)
    candidates: list[Candidate] = []
    seen: set[tuple] = set()

    for pp in PP_CANDIDATES:
        for sp in _sp_candidates(seq_len):
            if total_dies % (pp * sp) != 0:
                continue
            attn_dp = total_dies // (pp * sp)
            ep = _largest_factor_le(min(attn_dp, num_experts), attn_dp, num_experts)
            moe_dp = max(1, attn_dp // max(ep, 1))
            nmb = _nmb_for_token_budget(seq_len, attn_dp)
            for zero in ZERO_CANDIDATES:
                if zero == 3:
                    hsdp_group_size = _largest_factor_le(min(attn_dp, 64), attn_dp)
                else:
                    hsdp_group_size = None
                for recompute in RECOMPUTE_CANDIDATES:
                    for offload in OFFLOAD_CANDIDATES:
                        sd = dict(base)
                        sd.update(
                            {
                                "attn_dp": attn_dp,
                                "tp": 1,
                                "pp": pp,
                                "sp": sp,
                                "ep": ep,
                                "attn_tp": 1,
                                "moe_tp": 1,
                                "moe_ep": ep,
                                "moe_dp": moe_dp,
                                "moe_shared_tp": 1,
                                "dense_ffn_tp": 1,
                                "zero_stage": zero,
                                "hsdp_group_size": hsdp_group_size,
                                "recompute": recompute,
                                "offload_activations": offload,
                                "micro_batch": 1,
                                "num_microbatches": nmb,
                                "seq_len": seq_len,
                                "amp_dtype": "bf16",
                            }
                        )
                        key = (
                            pp,
                            sp,
                            attn_dp,
                            ep,
                            zero,
                            hsdp_group_size,
                            recompute,
                            offload,
                            nmb,
                        )
                        if key in seen:
                            continue
                        seen.add(key)
                        tag = (
                            f"pp{pp}_sp{sp}_z{zero}_{recompute}"
                            f"_{'off' if offload else 'nooff'}"
                        )
                        candidates.append(Candidate(model_name, seq_len, sd, tag))
    return candidates


def _validate_candidates(candidates: list[Candidate]) -> tuple[list[dict[str, Any]], list[Candidate]]:
    cluster = CLUSTER_REGISTRY[CLUSTER]
    all_rows: list[dict[str, Any]] = []
    legal: list[Candidate] = []
    for cand in candidates:
        model = MODEL_REGISTRY[cand.model]
        try:
            strategy = ParallelStrategy(**cand.strategy)
            val = validate_strategy(model, cluster, strategy)
            legal_flag = bool(val.legal and val.memory_status in ("safe", "swap"))
            if legal_flag:
                legal.append(cand)
            reasons = "; ".join(val.reasons)
            memory_total_gb = val.memory.total / 1e9
            activation_gb = val.memory.activation_bytes / 1e9
        except Exception as exc:  # noqa: BLE001
            strategy = None
            legal_flag = False
            reasons = str(exc)
            memory_total_gb = 0.0
            activation_gb = 0.0

        sd = cand.strategy
        all_rows.append(
            {
                "model": cand.model,
                "seq_len": cand.seq_len,
                "tag": cand.tag,
                "candidate_legal": legal_flag,
                "validation_error": reasons,
                "memory_estimate_gb": memory_total_gb,
                "activation_estimate_gb": activation_gb,
                "pp": sd.get("pp"),
                "sp": sd.get("sp"),
                "attn_dp": sd.get("attn_dp"),
                "ep": sd.get("moe_ep"),
                "zero": sd.get("zero_stage"),
                "hsdp_group_size": sd.get("hsdp_group_size"),
                "recompute": sd.get("recompute"),
                "offload": sd.get("offload_activations"),
                "num_microbatches": sd.get("num_microbatches"),
                "strategy": _strategy_summary(strategy) if strategy else "",
            }
        )
    return all_rows, legal


def _candidate_sort_key(cand: Candidate) -> tuple:
    rc_rank = {"none": 0, "selective": 1, "sublayer": 2, "full": 3}
    sd = cand.strategy
    # Prefer candidates that are likely fast, then let full simulation rank them.
    return (
        bool(sd["offload_activations"]),
        rc_rank.get(str(sd["recompute"]), 9),
        int(sd["zero_stage"]),
        int(sd["sp"]),
        int(sd["pp"]),
    )


def _select_to_run(legal: list[Candidate], max_per_cell: int) -> list[Candidate]:
    if len(legal) <= max_per_cell:
        return sorted(legal, key=_candidate_sort_key)

    picked: dict[tuple, Candidate] = {}
    # Keep coverage across the requested dimensions.
    for cand in sorted(legal, key=_candidate_sort_key):
        sd = cand.strategy
        key = (sd["sp"], sd["recompute"], sd["offload_activations"])
        picked.setdefault(key, cand)

    selected = list(picked.values())
    for cand in sorted(legal, key=_candidate_sort_key):
        if len(selected) >= max_per_cell:
            break
        if cand not in selected:
            selected.append(cand)
    return selected[:max_per_cell]


def _run_candidates(candidates: list[Candidate]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for cand in candidates:
        model = MODEL_REGISTRY[cand.model]
        cfg = {
            "model": cand.model,
            "cluster": CLUSTER,
            "strategy": cand.strategy,
            "v2_enable_hbm_contention": True,
        }
        strategy = ParallelStrategy(**cand.strategy)
        try:
            val, result, metrics = run_simulation(cfg)
            iter_time = float(result.iter_time_p50)
            compute_busy, comm_busy, by_stream, by_op = _timeline_busy(result, strategy)
            total_busy = compute_busy + comm_busy
            dtype_bytes = DTYPE_BYTES[strategy.amp_dtype]
            kv_base, kv_saved, kv_upper = kv_cache_estimate_gb(
                model,
                strategy,
                val.memory,
                cand.seq_len,
                dtype_bytes,
            )
            top_ops = sorted(by_op.items(), key=lambda item: item[1], reverse=True)[:5]
            rows.append(
                {
                    "model": cand.model,
                    "display_model": display_model_name(cand.model),
                    "seq_len": cand.seq_len,
                    "tag": cand.tag,
                    "ran": True,
                    "error": "",
                    "iter_time_ms": iter_time * 1000,
                    "mfu_bf16_pct": metrics.mfu_bf16 * 100,
                    "native_mfu_pct": metrics.mfu * 100,
                    "hfu_pct": metrics.hfu * 100,
                    "mbu_pct": metrics.mbu * 100,
                    "tokens_per_sec_per_gpu": metrics.tokens_per_sec_per_gpu,
                    "memory_peak_gb": (
                        float(result.breakdown.get("pp_max_die_hbm_peak_gb", 0.0))
                        or val.memory.total / 1e9
                    ),
                    "activation_estimate_gb": val.memory.activation_bytes / 1e9,
                    "engram_memory_gb": float(val.memory.param_engram_bytes) / 1e9,
                    "kv_mirror_reuse_pct": float(getattr(model, "kv_mirror_reuse_ratio", 0.0) or 0.0) * 100,
                    "kv_cache_base_est_gb": kv_base,
                    "kv_cache_saved_est_gb": kv_saved,
                    "kv_side_state_saved_upper_est_gb": kv_upper,
                    "memory_status": val.memory_status,
                    "bottleneck": result.bottleneck_class,
                    "compute_busy_share_pct": (
                        compute_busy / total_busy * 100 if total_busy > 0 else 0.0
                    ),
                    "comm_busy_share_pct": (
                        comm_busy / total_busy * 100 if total_busy > 0 else 0.0
                    ),
                    "hbm_contention_busy_ms": float(
                        result.breakdown.get("v2_hbm_contention_busy", 0.0)
                    )
                    * 1000,
                    "hbm_util_equiv_pct": (
                        by_stream.get("hbm", 0.0) / iter_time * 100
                        if iter_time > 0
                        else 0.0
                    ),
                    "top_ops_by_busy": "; ".join(
                        f"{name}:{dur / iter_time * 100:.1f}%"
                        if iter_time > 0
                        else name
                        for name, dur in top_ops
                    ),
                    "strategy": _strategy_summary(strategy),
                    "pp": strategy.pp,
                    "sp": strategy.sp,
                    "attn_dp": strategy.attn_dp,
                    "ep": strategy.moe_ep,
                    "zero": strategy.zero_stage,
                    "hsdp_group_size": strategy.hsdp_group_size,
                    "recompute": strategy.recompute,
                    "offload": strategy.offload_activations,
                    "num_microbatches": strategy.num_microbatches,
                }
            )
        except Exception as exc:  # noqa: BLE001
            rows.append(
                {
                    "model": cand.model,
                    "display_model": display_model_name(cand.model),
                    "seq_len": cand.seq_len,
                    "tag": cand.tag,
                    "ran": False,
                    "error": str(exc).replace("\n", " "),
                    "strategy": _strategy_summary(strategy),
                    "pp": strategy.pp,
                    "sp": strategy.sp,
                    "attn_dp": strategy.attn_dp,
                    "ep": strategy.moe_ep,
                    "zero": strategy.zero_stage,
                    "hsdp_group_size": strategy.hsdp_group_size,
                    "recompute": strategy.recompute,
                    "offload": strategy.offload_activations,
                    "num_microbatches": strategy.num_microbatches,
                }
            )
    return rows


def _best_rows(run_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for row in run_rows:
        if row.get("ran") is True:
            grouped[(str(row["model"]), int(row["seq_len"]))].append(row)
    winners: list[dict[str, Any]] = []
    for key in sorted(grouped):
        rows = grouped[key]
        rows.sort(
            key=lambda r: (
                float(r.get("mfu_bf16_pct", 0.0)),
                not bool(r.get("offload", False)),
            ),
            reverse=True,
        )
        winners.append(rows[0])
    return winners


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _write_report(
    path: Path,
    validation_rows: list[dict[str, Any]],
    run_rows: list[dict[str, Any]],
    winners: list[dict[str, Any]],
    max_per_cell: int,
) -> None:
    feasibility: dict[tuple[str, int], tuple[int, int]] = {}
    grouped_validation: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for row in validation_rows:
        grouped_validation[(str(row["model"]), int(row["seq_len"]))].append(row)
    for key, rows in grouped_validation.items():
        feasible = sum(1 for row in rows if str(row["candidate_legal"]).lower() == "true")
        feasibility[key] = (feasible, len(rows))

    lines = [
        "# Ascend_970DT_8192 Long-Sequence Strategy Resweep",
        "",
        f"Models: {len(MODELS)} BF16 configs; seq_len={SEQ_LENS}; max full DAG runs per model/seq={max_per_cell}.",
        "",
        "The script first validates the full candidate grid, then runs a capped representative subset of legal candidates.",
        "",
        "## Best Simulated Strategies",
        "",
        "| model | seq | iter ms | MFU BF16 | MBU | HBM peak GB | comm busy | compute busy | strategy |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in winners:
        lines.append(
            f"| {row['display_model']} | {int(row['seq_len']) // 1024}K | "
            f"{float(row['iter_time_ms']):.1f} | {float(row['mfu_bf16_pct']):.2f}% | "
            f"{float(row['mbu_pct']):.2f}% | {float(row['memory_peak_gb']):.1f} | "
            f"{float(row['comm_busy_share_pct']):.1f}% | "
            f"{float(row['compute_busy_share_pct']):.1f}% | {row['strategy']} |"
        )

    lines += [
        "",
        "## Feasibility",
        "",
        "| model | seq | legal candidates | full DAG runs |",
        "|---|---:|---:|---:|",
    ]
    run_count: dict[tuple[str, int], int] = defaultdict(int)
    for row in run_rows:
        if row.get("ran") is True:
            run_count[(str(row["model"]), int(row["seq_len"]))] += 1
    for key in sorted(feasibility):
        model, seq_len = key
        feasible, total = feasibility[key]
        lines.append(
            f"| {display_model_name(model)} | {seq_len // 1024}K | "
            f"{feasible}/{total} | {run_count.get(key, 0)} |"
        )

    kv_rows = [
        row
        for row in winners
        if "X-20T-v5" in str(row["model"]) or "X-20T-v6" in str(row["model"])
    ]
    if kv_rows:
        lines += [
            "",
            "## KV Mirror Winners",
            "",
            "| model | seq | reuse | KV-cache saved est GB | attention/KV state saved upper GB | HBM peak GB |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for row in kv_rows:
            lines.append(
                f"| {row['display_model']} | {int(row['seq_len']) // 1024}K | "
                f"{float(row['kv_mirror_reuse_pct']):.1f}% | "
                f"{float(row['kv_cache_saved_est_gb']):.3f} | "
                f"{float(row['kv_side_state_saved_upper_est_gb']):.2f} | "
                f"{float(row['memory_peak_gb']):.1f} |"
            )

    lines += [
        "",
        "## Notes",
        "",
        "- `sp` is the simulator's current name for sequence/context parallelism; the old `cp` field is an alias.",
        "- `memory_peak_gb` comes from the v2 DAG result when available; validation-only memory estimates are in the candidates CSV.",
        "- Rows are selected by BF16 MFU among the fully simulated representative candidates, not by validation-only estimates.",
        "",
        "CSV outputs:",
        "- `output/ascend970dt_longseq_resweep_candidates.csv`",
        "- `output/ascend970dt_longseq_resweep_runs.csv`",
        "- `output/ascend970dt_longseq_resweep_winners.csv`",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-per-cell", type=int, default=24)
    parser.add_argument("--models", nargs="*", default=MODELS)
    args = parser.parse_args()

    all_validation_rows: list[dict[str, Any]] = []
    all_run_rows: list[dict[str, Any]] = []

    for model_name in args.models:
        for seq_len in SEQ_LENS:
            candidates = _make_candidates(model_name, seq_len)
            validation_rows, legal = _validate_candidates(candidates)
            all_validation_rows.extend(validation_rows)
            selected = _select_to_run(legal, max(1, args.max_per_cell))
            all_run_rows.extend(_run_candidates(selected))
            print(
                f"{model_name} seq={seq_len}: "
                f"legal={len(legal)}/{len(candidates)} run={len(selected)}",
                flush=True,
            )

    winners = _best_rows(all_run_rows)

    out_dir = Path("output")
    out_dir.mkdir(exist_ok=True)
    candidates_path = out_dir / "ascend970dt_longseq_resweep_candidates.csv"
    runs_path = out_dir / "ascend970dt_longseq_resweep_runs.csv"
    winners_path = out_dir / "ascend970dt_longseq_resweep_winners.csv"
    report_path = out_dir / "ascend970dt_longseq_resweep_report.md"

    _write_csv(candidates_path, all_validation_rows)
    _write_csv(runs_path, all_run_rows)
    _write_csv(winners_path, winners)
    _write_report(report_path, all_validation_rows, all_run_rows, winners, args.max_per_cell)

    print(candidates_path)
    print(runs_path)
    print(winners_path)
    print(report_path)


if __name__ == "__main__":
    main()
