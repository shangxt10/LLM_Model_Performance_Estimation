"""Phase F+ 校准 sweep：5 case × 3 path (v1 / v2 / v2+HBM) = 15 组合。

跟 dag_v2_parity_sweep.py 区别：
- parity_sweep 跑 4 case × 3 schedule = 12，目的是验证 outer-loop 公式 ordering
- calibration_sweep 跑 5 case × 3 simulator-path = 15，目的是对账 paper 实测 +
  量化 v2 当前精度 + 给 Phase F+ 工作排优先级

输出格式：markdown 表格 + 每条 case 的 root cause 注释，可直接拷到
doc/calibration/calibration_2026Q2.md。

跑法：
  python scripts/dag_v2_calibration_sweep.py
  python scripts/dag_v2_calibration_sweep.py --markdown > /tmp/cal.md
"""
from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

from llmperf.cli.run import run_simulation


# (case_label, model_key, cluster_key, strategy_dict, paper_anchor)
# paper_anchor: (iter_ms, mfu_pct, mfu_口径) or None
_CASES: list[tuple[str, str, str, dict, tuple | None]] = [
    (
        "DSV3-BF16 / 950DT autopick winner (pp=1)",
        "DeepSeekV3-BF16", "Atlas_950DT_8192",
        {
            "attn_dp": 8192, "tp": 1, "pp": 1, "ep": 256, "sp": 1,
            "zero_stage": 3, "recompute": "selective", "amp_dtype": "bf16",
            "pp_schedule": "1f1b", "num_microbatches": 1, "seq_len": 4096,
            "micro_batch": 1, "attn_tp": 1, "moe_tp": 1, "moe_ep": 256,
            "moe_shared_tp": 1, "dense_ffn_tp": 1, "hsdp_group_size": 64,
        },
        None,   # 无 paper 实测；用 v1 = 67% 当 internal baseline
    ),
    (
        "DSV3-Paper / H800×2048 FP8 (pp=16 DualPipe)",
        "DeepSeekV3-Paper", "H800_2048xIB",
        {
            "attn_dp": 128, "tp": 1, "pp": 16, "ep": 64, "sp": 1,
            "zero_stage": 1, "recompute": "sublayer", "amp_dtype": "fp8",
            "pp_schedule": "dualpipe", "num_microbatches": 32, "seq_len": 4096,
            "micro_batch": 1, "attn_tp": 1, "moe_tp": 1, "moe_ep": 64,
            "moe_shared_tp": 1, "dense_ffn_tp": 1,
        },
        (None, 53.0, "FP8 vs FP8 peak (paper §4.4)"),
    ),
    (
        "DSV3-BF16 / 950DT pp=8 ZB-H1",
        "DeepSeekV3-BF16", "Atlas_950DT_8192",
        {
            "attn_dp": 1024, "tp": 1, "pp": 8, "ep": 128, "sp": 1,
            "zero_stage": 2, "recompute": "sublayer", "amp_dtype": "bf16",
            "pp_schedule": "zb1p", "num_microbatches": 32, "seq_len": 4096,
            "micro_batch": 1, "attn_tp": 1, "moe_tp": 1, "moe_ep": 128,
            "moe_shared_tp": 1, "dense_ffn_tp": 1,
        },
        None,
    ),
    (
        "V4-Pro-BF16 / 950DT pp=8 DualPipe",
        "DeepSeekV4-Pro-BF16", "Atlas_950DT_8192",
        {
            "attn_dp": 1024, "tp": 1, "pp": 8, "ep": 128, "sp": 1,
            "zero_stage": 2, "recompute": "full", "amp_dtype": "bf16",
            "pp_schedule": "dualpipe", "num_microbatches": 32, "seq_len": 4096,
            "micro_batch": 1, "attn_tp": 1, "moe_tp": 1, "moe_ep": 128,
            "moe_shared_tp": 1, "dense_ffn_tp": 1,
        },
        None,
    ),
    (
        "V4-Flash-BF16 / H200 pp=1",
        "DeepSeekV4-Flash-BF16", "H200_8192xIB",
        {
            "attn_dp": 8192, "tp": 1, "pp": 1, "ep": 64, "sp": 1,
            "zero_stage": 3, "recompute": "selective", "amp_dtype": "bf16",
            "pp_schedule": "1f1b", "num_microbatches": 1, "seq_len": 4096,
            "micro_batch": 1, "attn_tp": 1, "moe_tp": 1, "moe_ep": 64,
            "moe_shared_tp": 1, "dense_ffn_tp": 1,
        },
        None,
    ),
]


def _run_path(model_key: str, cluster_key: str, sd: dict,
              version: str, hbm: bool) -> dict:
    """跑一条 path，返回 metrics dict (iter_ms, mfu_pct, mfu_bf16_pct, error)。"""
    cfg = {
        "model": model_key,
        "cluster": cluster_key,
        "strategy": dict(sd),
        "simulator_version": version,
        "v2_enable_hbm_contention": hbm,
    }
    try:
        val, sim, m = run_simulation(cfg)
        return {
            "iter_ms": sim.iter_time * 1000,
            "mfu_pct": m.mfu * 100,
            "mfu_bf16_pct": m.mfu_bf16 * 100,
            "memory_status": getattr(val, "memory_status", "?"),
            "error": None,
        }
    except SystemExit as e:
        return {"error": str(e)}
    except Exception as e:  # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--markdown", "-m", action="store_true",
                        help="输出 markdown 格式（可拷进 design 文档）")
    args = parser.parse_args()

    if args.markdown:
        print("# v2 calibration sweep")
        print()
        print("5 case × 3 path = 15 组合，每条 case 单独成块。")
        print()

    for case_label, model_key, cluster_key, sd, anchor in _CASES:
        if args.markdown:
            print(f"## {case_label}")
            print()
            print(f"**Config**: `{model_key}` / `{cluster_key}` / pp={sd['pp']} "
                  f"nmb={sd['num_microbatches']} z={sd['zero_stage']} "
                  f"sched={sd['pp_schedule']}")
            print()
        else:
            print("=" * 100)
            print(f"# {case_label}")
            print(f"  {model_key} / {cluster_key} / pp={sd['pp']} "
                  f"nmb={sd['num_microbatches']}")
            print("=" * 100)

        # paper anchor
        if anchor:
            iter_p, mfu_p, kou_jing = anchor
            if args.markdown:
                print(f"- **Paper anchor**: iter≈{iter_p or 'N/A'} ms, "
                      f"MFU **{mfu_p:.1f}%** ({kou_jing})")
                print()
            else:
                print(f"Paper anchor: MFU {mfu_p:.1f}% ({kou_jing})")

        # 跑 3 path
        rows = [
            ("v1 default", _run_path(model_key, cluster_key, sd, "v1", False)),
            ("v2 (DAG)", _run_path(model_key, cluster_key, sd, "v2", False)),
            ("v2 + HBM contention", _run_path(model_key, cluster_key, sd, "v2", True)),
        ]

        if args.markdown:
            print("| Path | iter (ms) | MFU (%) | MFU BF16 (%) | vs v1 |")
            print("|---|---|---|---|---|")
        else:
            print(f"\n{'path':<24} {'iter (ms)':>12} {'MFU':>8} {'MFU_bf16':>10} {'vs v1':>10}")
            print("-" * 70)

        v1_iter = rows[0][1].get("iter_ms")
        for label, r in rows:
            if r.get("error"):
                if args.markdown:
                    print(f"| {label} | ERROR | — | — | — |")
                else:
                    print(f"{label:<24} ERROR: {r['error'][:50]}")
                continue
            diff = ""
            if v1_iter and r["iter_ms"] != v1_iter:
                d = (r["iter_ms"] - v1_iter) / v1_iter * 100
                diff = f"{d:+.1f}%"
            if args.markdown:
                print(f"| {label} | {r['iter_ms']:.1f} | "
                      f"{r['mfu_pct']:.2f} | {r['mfu_bf16_pct']:.2f} | {diff} |")
            else:
                print(f"{label:<24} {r['iter_ms']:>12.1f} "
                      f"{r['mfu_pct']:>7.2f}% {r['mfu_bf16_pct']:>9.2f}% "
                      f"{diff:>10}")

        if args.markdown:
            print()


if __name__ == "__main__":
    main()
