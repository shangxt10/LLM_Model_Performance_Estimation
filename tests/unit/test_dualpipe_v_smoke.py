"""V (2026-05): DualPipe-V Cut-in-half PP schedule smoke tests.

DualPipe-V = V-shape derived from DualPipe via "cut-in-half" procedure
(DeepSeek DualPipe repo)。 paper Table 1 关键特性:
- Bubble 公式: ((pp-1)/2) × (F&B+B-3W) vs dualpipe (pp/2-1)·... 略大 ~16% on pp=8
- Activation: (d+1)/2 — vs dualpipe d+1, 减半 (主优势)
- PP comm: 2× — vs dualpipe 1× (cut-in-half 让单 rank 跟 2 neighbor 通信)

Source: github.com/deepseek-ai/DualPipe, huggingface.co/blog/ufotalent/cut-in-half
"""
from __future__ import annotations

import pytest

from llmperf.configs.autopick_candidates import load_autopick_candidates
from llmperf.configs.parallel_configs import ParallelStrategy
from llmperf.core.outer_schedule import (
    InnerMetrics,
    _iter_dualpipe,
    _iter_dualpipe_v,
    outer_iter_time,
)
from llmperf.models.memory_model import _inflight_for_stage


def _mk_inner(t_fwd: float = 0.10, t_bwd: float = 0.20) -> InnerMetrics:
    """构造合成 InnerMetrics, 跟 dualpipe / dualpipe_v 公式参数对应。"""
    return InnerMetrics(
        t_fwd_stage=t_fwd, t_bwd_stage=t_bwd,
        t_w_stage=t_bwd * 0.4, per_mb_step=t_fwd + t_bwd,
        t_pair_window=max(t_fwd, t_bwd) + 0.7 * min(t_fwd, t_bwd),
        single_mb_iter=t_fwd + t_bwd,
    )


# ─── 1. PPSchedule Literal 支持 dualpipe_v ─────────────────────────────


def test_dualpipe_v_in_pp_schedule_literal() -> None:
    """**V regression**: ParallelStrategy(pp_schedule='dualpipe_v') 不抛 ValidationError."""
    sd = ParallelStrategy(
        attn_dp=8, tp=1, pp=8, sp=1, moe_ep=1,
        num_microbatches=32, seq_len=4096, micro_batch=1,
        attn_tp=1, moe_tp=1, moe_shared_tp=1, dense_ffn_tp=1,
        pp_schedule="dualpipe_v",   # NEW
    )
    assert sd.pp_schedule == "dualpipe_v"


# ─── 2. iter 公式: V-shape extra bubble ─────────────────────────────────


def test_dualpipe_v_iter_larger_than_dualpipe_by_bubble() -> None:
    """**V regression**: pp=8 nmb=32, dualpipe_v iter > dualpipe (V-shape bubble
    项 ((pp-1)/2 × (t_fwd+t_bwd) 额外)。"""
    inner = _mk_inner(t_fwd=0.10, t_bwd=0.20)
    iter_dual = _iter_dualpipe(pp=8, nmb=32, inner=inner)
    iter_v = _iter_dualpipe_v(pp=8, nmb=32, inner=inner)
    # V-shape 加 v_bubble = ((pp-1)/2) × (t_fwd+t_bwd) = 3.5 × 0.30 = 1.05s
    # dualpipe 没这项, 但 dualpipe ramp = 2(pp-1)×t_fwd = 14×0.10=1.40s
    # dualpipe_v ramp = (pp-1)×t_fwd = 7×0.10=0.70s
    # 净差: v_iter - dual_iter = (0.70-1.40) + 1.05 = +0.35s (dualpipe_v 略大)
    delta = iter_v - iter_dual
    assert delta > 0, (
        f"dualpipe_v iter ({iter_v:.3f}s) 应 > dualpipe ({iter_dual:.3f}s), "
        f"delta={delta:.3f}s"
    )


def test_dualpipe_v_steady_same_as_dualpipe() -> None:
    """**V regression**: large nmb case, steady (n_pair × t_pair_window) dominate,
    dualpipe_v 跟 dualpipe 相对差异 < 20% (steady 占比大让 ramp/bubble 影响小)。"""
    inner = _mk_inner(t_fwd=0.10, t_bwd=0.20)
    iter_dual = _iter_dualpipe(pp=8, nmb=256, inner=inner)
    iter_v = _iter_dualpipe_v(pp=8, nmb=256, inner=inner)
    relative_diff = abs(iter_v - iter_dual) / iter_dual
    assert relative_diff < 0.20, (
        f"large nmb case, dualpipe_v 跟 dualpipe iter 相对差异 "
        f"{relative_diff*100:.1f}% 应 < 20% (steady dominate), "
        f"dual={iter_dual:.2f}s, v={iter_v:.2f}s"
    )


def test_dualpipe_v_via_outer_iter_time() -> None:
    """**V regression**: outer_iter_time() 路由 dualpipe_v 走 _iter_dualpipe_v."""
    inner = _mk_inner()
    direct = _iter_dualpipe_v(pp=8, nmb=32, inner=inner)
    via_outer = outer_iter_time(pp=8, nmb=32, schedule="dualpipe_v", inner=inner)
    assert via_outer == pytest.approx(direct, rel=1e-9), (
        f"outer_iter_time(schedule='dualpipe_v') 应 = _iter_dualpipe_v() direct, "
        f"got via_outer={via_outer:.6f}s direct={direct:.6f}s"
    )


# ─── 3. memory 减半 ─────────────────────────────────────────────────────


def test_dualpipe_v_memory_halved_vs_dualpipe() -> None:
    """**V regression**: _inflight_for_stage(dualpipe_v) ≈ dualpipe / 2.

    Per paper Table 1: activation = (d+1)/2 vs dualpipe d+1。
    simplified: base // 2 (per stage base = min(pp-stage_idx, m))。
    """
    pp, m = 8, 32
    for stage_idx in range(pp):
        base = min(pp - stage_idx, m)
        dual = _inflight_for_stage(
            stage_idx=stage_idx, pp=pp, m=m,
            schedule="dualpipe", num_chunks=1,
        )
        v = _inflight_for_stage(
            stage_idx=stage_idx, pp=pp, m=m,
            schedule="dualpipe_v", num_chunks=1,
        )
        assert dual == base, f"dualpipe stage {stage_idx}: {dual} != {base}"
        assert v == max(1, base // 2), (
            f"dualpipe_v stage {stage_idx}: {v} != max(1, {base}//2={base//2})"
        )
        # 关键 assertion: dualpipe_v <= dualpipe (memory 减半 or 持平 if base=1)
        assert v <= dual, (
            f"dualpipe_v stage {stage_idx} memory {v} should <= dualpipe {dual}"
        )


# ─── 4. PP p2p payload 加倍 ─────────────────────────────────────────────


def test_dualpipe_v_pp_p2p_payload_doubled() -> None:
    """**V regression**: build v1 graph dualpipe_v vs dualpipe, assert
    pp_send_fwd.mem_bytes(dualpipe_v) == 2 × pp_send_fwd.mem_bytes(dualpipe).

    Paper Table 1: PP comm column dualpipe=1× dualpipe_v=2×。 simplified 用 payload
    × 2 反映 (timeline 上单 event 但 dur 加倍 via comm_model.estimate)。
    """
    from llmperf.configs.cluster_configs import CLUSTER_REGISTRY
    from llmperf.configs.model_configs import MODEL_REGISTRY
    from llmperf.core.parallel_mapper import map_strategy
    from llmperf.models.op_model import OpModel

    cluster = CLUSTER_REGISTRY["NV_H800_IB_8192"]
    model = MODEL_REGISTRY["DeepSeekV3-BF16"]
    op = OpModel(cluster.nodes[0].gpu_specs, gpu_type=cluster.nodes[0].gpu_type)

    common_kwargs = dict(
        attn_dp=1024, tp=1, pp=8, sp=1, moe_ep=128, ep=128,
        zero_stage=1, num_microbatches=32, seq_len=4096, micro_batch=1,
        attn_tp=1, moe_tp=1, moe_shared_tp=1, dense_ffn_tp=1,
    )
    strat_dual = ParallelStrategy(**common_kwargs, pp_schedule="dualpipe")
    strat_v = ParallelStrategy(**common_kwargs, pp_schedule="dualpipe_v")

    staged_dual = map_strategy(cluster, model, strat_dual, op)
    staged_v = map_strategy(cluster, model, strat_v, op)

    def _find_p2p_send_bytes(staged) -> float:
        for sg in staged.stages:
            for n in sg.nodes:
                if "pp_send_fwd" in n.name:
                    return n.mem_bytes
        return 0.0

    bytes_dual = _find_p2p_send_bytes(staged_dual)
    bytes_v = _find_p2p_send_bytes(staged_v)
    assert bytes_dual > 0, "应找到 pp_send_fwd node in dualpipe staged"
    assert bytes_v > 0, "应找到 pp_send_fwd node in dualpipe_v staged"
    ratio = bytes_v / bytes_dual
    assert ratio == pytest.approx(2.0, rel=1e-6), (
        f"V regress: dualpipe_v pp_send_fwd.mem_bytes 应 = 2 × dualpipe, "
        f"got {bytes_v:.3e} / {bytes_dual:.3e} = {ratio:.4f}"
    )


# ─── 5. yaml options 含 dualpipe_v ──────────────────────────────────────


def test_autopick_yaml_supports_dualpipe_v() -> None:
    """**V regression**: autopick_candidates.yaml pp_schedule.options 含 dualpipe_v."""
    cfg = load_autopick_candidates()
    options = cfg.pp_schedule.options
    assert "dualpipe_v" in options, (
        f"yaml pp_schedule.options 应含 'dualpipe_v', got {options}"
    )
