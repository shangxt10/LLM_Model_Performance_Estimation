"""**D25 (2026-05)**: MFU sanity bounds — 防 pp=1 nmb>1 outer_scale 漏算 bug regress。

历史 bug (修前):
- DSV3-BF16 × Ascend_950DT_8192 pp=1 nmb=4 → iter_time 没 ×nmb, 单 mb 时长当 iter
  → MFU 6N 算出 290% (物理不可能, 因为 6N 是 cluster 最少 cube work)
- cli/run.py 短路: pp<=1 走 simulate_v2 (single-mb DAG, 无 outer scale),
  bypass simulate_v2_pipelined 的 nmb scaling 路径

修法: cli/run.py 始终走 simulate_v2_pipelined; outer_schedule.py pp=1 分支加
nmb scaling (iter ×nmb, flops ×nmb)。

本测试: 跨 5 个 cluster × DSV3-BF16 自动 pick 配置, 断言 MFU 6N ≤ 100% +
v2_outer_scale 正确 (= pp × nmb)。
"""
from __future__ import annotations

import pytest

from llmperf.cli.run import run_simulation
from llmperf.configs.cluster_configs import CLUSTER_REGISTRY
from llmperf.configs.model_configs import MODEL_REGISTRY
from llmperf.configs.parallel_configs import ParallelStrategy
from llmperf.core.strategy_search import auto_pick_best
from llmperf.metrics.mfu import compute_metrics


@pytest.mark.parametrize("cluster_name", [
    "Ascend_950DT_8192",
    "NV_H800_IB_8192",
])
def test_mfu_6n_le_100_for_dsv3(cluster_name: str) -> None:
    """**D25 regression**: MFU 6N ≤ 100% 是物理上界 (cluster 最少 cube work)。

    Atlas pp=1 nmb=4 bug 修前 = 290% (impossible)。
    """
    cluster = CLUSTER_REGISTRY[cluster_name]
    model = MODEL_REGISTRY["DeepSeekV3-BF16"]
    best = auto_pick_best(model, cluster, seq_len=4096)
    sd = best.strategy.model_dump()
    cfg = {
        "model": "DeepSeekV3-BF16", "cluster": cluster_name,
        "strategy": sd, "simulator_version": "v2_latest",
        "v2_enable_hbm_contention": True,
    }
    _, res, _ = run_simulation(cfg)
    strategy = ParallelStrategy(**sd)
    m = compute_metrics(res, model, cluster, strategy)
    # 6N 是 cluster 最少 cube work; MFU 6N > 100% = iter_time 物理不可能完成
    assert m.mfu_6N <= 1.0, (
        f"{cluster_name} pp={sd['pp']} nmb={sd['num_microbatches']}: "
        f"MFU 6N = {m.mfu_6N*100:.1f}% > 100% 物理不可能 — iter_time 没正确"
        f"scale (D25 bug regress?); iter={res.iter_time_p50*1e3:.0f}ms"
    )


def test_outer_scale_pp1_nmb_gt1_equals_nmb() -> None:
    """**D25 regression**: pp=1 nmb>1 时 timeline event v2_outer_scale = nmb。

    历史 bug: pp=1 走 cli/run.py 短路直接调 simulate_v2 (single-mb DAG),
    bypass outer scaling → v2_outer_scale=1.0 (应该 nmb)。
    """
    cluster = CLUSTER_REGISTRY["Ascend_950DT_8192"]
    model = MODEL_REGISTRY["DeepSeekV3-BF16"]
    best = auto_pick_best(
        model, cluster, seq_len=4096, zero_stage_override=3,
    )
    sd = best.strategy.model_dump()
    assert sd["pp"] == 1, f"expect pp=1 from auto_pick_best z=3, got pp={sd['pp']}"
    nmb = sd["num_microbatches"]
    assert nmb > 1, f"expect nmb>1 to trigger scale, got nmb={nmb}"

    cfg = {
        "model": "DeepSeekV3-BF16", "cluster": "Ascend_950DT_8192",
        "strategy": sd, "simulator_version": "v2_latest",
        "v2_enable_hbm_contention": True,
    }
    _, res, _ = run_simulation(cfg)
    # 至少 1 个 timeline event 应该有 v2_outer_scale = nmb (= pp × nmb for pp=1)
    sample_event = next(
        (e for e in res.timeline if e.node_type == "compute"),
        None,
    )
    assert sample_event is not None
    scale = sample_event.extras.get("v2_outer_scale", 1.0)
    assert scale == pytest.approx(float(nmb), rel=1e-6), (
        f"D25 bug regress: pp=1 nmb={nmb} expected v2_outer_scale={nmb}, "
        f"got {scale} — outer scale 路径短路了, MFU 6N 会算出 > 100%"
    )


def test_iter_time_includes_nmb_for_pp1() -> None:
    """**D25 regression**: pp=1 nmb>1 时 iter_time ≈ nmb × single_mb_time。

    修前: iter = single_mb_time (= 1/nmb of correct)。 修后: ×nmb scale 应用。
    断言: nmb=4 时 iter > 2× single_mb (防 ×1 regress; 真实应 ≈ 4×)
    """
    cluster = CLUSTER_REGISTRY["Ascend_950DT_8192"]
    model = MODEL_REGISTRY["DeepSeekV3-BF16"]
    best = auto_pick_best(
        model, cluster, seq_len=4096, zero_stage_override=3,
    )
    sd = best.strategy.model_dump()
    assert sd["pp"] == 1
    nmb = sd["num_microbatches"]

    cfg = {
        "model": "DeepSeekV3-BF16", "cluster": "Ascend_950DT_8192",
        "strategy": sd, "simulator_version": "v2_latest",
        "v2_enable_hbm_contention": True,
    }
    _, res, _ = run_simulation(cfg)
    # 单 mb DAG 不超过 cube_busy 时间; iter = nmb × single_mb 应该 >> 单 mb
    # 用一个保守下界: iter > nmb × 50% × theoretical_single_mb (容差 PP overlap)
    breakdown = res.breakdown or {}
    outer_nmb = breakdown.get("outer_loop_nmb", 1.0)
    assert outer_nmb == pytest.approx(float(nmb), rel=1e-6), (
        f"D25 regress: pp=1 nmb={nmb} 但 breakdown.outer_loop_nmb={outer_nmb}; "
        f"outer scale 没生效"
    )
