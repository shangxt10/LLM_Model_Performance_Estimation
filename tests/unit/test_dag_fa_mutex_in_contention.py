"""**H (2026-05)**: `run_dag_with_contention` FA mutex 失效 → MFU > 100% 物理违规 regression.

历史背景:
- PR #45 (③ Stage 1+2) 重写 contention 路径为时间步进, 引入 stream mutex bug:
  activate 阶段 check 了 `_earliest_stream_avail` 但**没推进** stream_avail,
  只在 deactivate 时推 → 同 t_now 多个 cube/FA op 都 see 一样的 "stale"
  stream_avail, 都通过, FA mutex 失效。
- PR #51 (G2) 修了 swiglu_bwd 过度 dep on down_bwd_weight (物理对), 但解开 dep
  链让 mla_fa_core_bwd 不再串行等 mla_out_proj_bwd_weight → 暴露此 stream mutex
  bug → cube/FA 真物理并发 → iter 偏短 36%, MFU 71% → 97%, 某 cluster MFU
  突破 100% 物理上界 (103.32%, 用户截图发现).
- H1 修: activate 阶段立即推 stream_avail 到 nominal_end, 让同 t_now 后续
  cube/FA op 见 stream busy → t_start 推迟 → FA mutex 严格生效.
- H2 修: `_advance_stream_avail` 用 max() 防御 H1 后两次推时 actual t_end 偶尔回退.

本测试**长期保**: contention 路径下 cube/FA 不能 timeline overlap (FA mutex 物理),
全部 cluster MFU ≤ 100% (物理上界).

**LL 修 (2026-05)**: 本公开版只跑公开 cluster (Ascend_950DT_8192 / NV_H800_IB_8192),
内部 cluster regression case 放 `tests/unit/secret/test_dag_fa_mutex_in_contention_internal.py`。
"""
from __future__ import annotations

import pytest

from llmperf.cli.run import run_simulation
from llmperf.configs.cluster_configs import CLUSTER_REGISTRY
from llmperf.configs.model_configs import MODEL_REGISTRY
from llmperf.core.strategy_search import auto_pick_best


def _gemm_mla_overlap_total(timeline) -> float:
    """算 gemm/lm_head (cube) 跟 mla_attn/flash_attn (FA) 的 timeline overlap 总时长 (s)."""
    gemm = sorted(
        [e for e in timeline if e.op_class in ("gemm", "lm_head")],
        key=lambda x: x.start,
    )
    mla = sorted(
        [e for e in timeline if e.op_class in ("mla_attn", "flash_attn")],
        key=lambda x: x.start,
    )
    overlap_total = 0.0
    for me in mla:
        for ge in gemm:
            if ge.start < me.end and ge.end > me.start:
                overlap_total += min(ge.end, me.end) - max(ge.start, me.start)
            if ge.start > me.end:
                break
    return overlap_total


@pytest.mark.parametrize("cluster_name", ["Ascend_950DT_8192", "NV_H800_IB_8192"])
def test_fa_cube_no_overlap_in_contention_path(cluster_name: str) -> None:
    """**H regression**: DSV3 × {Atlas, H800} with contention: cube (gemm/lm_head)
    跟 FA (mla_attn/flash_attn) 不能 timeline overlap (FA mutex 物理).

    修前 (bug): Ascend_950DT_8192 overlap = 152.57ms (FA mutex 失效).
    修后: overlap < 1ms (容差给整 cluster 累加 + 浮点).
    """
    cluster = CLUSTER_REGISTRY[cluster_name]
    model = MODEL_REGISTRY["DeepSeekV3-BF16"]
    best = auto_pick_best(model, cluster, seq_len=4096)
    cfg = {
        "model": "DeepSeekV3-BF16", "cluster": cluster_name,
        "strategy": best.strategy.model_dump(),
        "simulator_version": "v2_latest",
        "v2_enable_hbm_contention": True,
    }
    _, res, _ = run_simulation(cfg)
    overlap = _gemm_mla_overlap_total(res.timeline)
    assert overlap < 1e-3, (
        f"H regress: {cluster_name} contention path 下 cube↔FA overlap "
        f"{overlap*1e3:.4f}ms 违 FA mutex (应 ~0)"
    )


@pytest.mark.parametrize("cluster_name", ["Ascend_950DT_8192", "NV_H800_IB_8192"])
def test_mfu_le_100_pct_physical_bound(cluster_name: str) -> None:
    """**H regression**: DSV3-BF16 × 各 cluster MFU 必 ≤ 100% (物理上界).

    修前 (bug): 某 cluster MFU 103.32% (物理违规).
    修后: 全部 cluster MFU < 100%.

    用户截图 (2026-05-25) 报告内部 cluster MFU 103.32%, 是 H bug 的直接
    可见 symptom。 这条测试任何 simulator 改动让 MFU 突破物理上界都 fail。
    """
    cluster = CLUSTER_REGISTRY[cluster_name]
    model = MODEL_REGISTRY["DeepSeekV3-BF16"]
    best = auto_pick_best(model, cluster, seq_len=4096)
    cfg = {
        "model": "DeepSeekV3-BF16", "cluster": cluster_name,
        "strategy": best.strategy.model_dump(),
        "simulator_version": "v2_latest",
        "v2_enable_hbm_contention": True,
    }
    _, _, m = run_simulation(cfg)
    assert m.mfu <= 1.0, (
        f"H regress: {cluster_name} MFU {m.mfu*100:.2f}% > 100% 物理违规 "
        f"(util_table 0.95 上界都不该突破)"
    )
    assert m.mfu_bf16 <= 1.0, (
        f"H regress: {cluster_name} MFU_bf16 {m.mfu_bf16*100:.2f}% > 100%"
    )
