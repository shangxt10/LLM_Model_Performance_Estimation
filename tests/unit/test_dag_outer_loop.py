"""Phase C 单元测试：outer schedule 5 边界 case + invariant + 3 schedule 覆盖。

设计文档：doc/roadmap/dag_v2_outer_loop.md + plan §3 §1 invariant。

测试分 3 组：
1. **5 边界 case 公式数字对账**（design §3 case 1-5）
2. **3 schedule 系数纯几何 invariant**：固定 (pp, nmb) 改 inner 数值，验证 outer
   公式系数不依赖 inner 数值
3. **simulate_v2_pipelined 端到端**：pp=1 跑通 + pp>1 路径 + schedule fallback
"""
from __future__ import annotations

import pytest

from llmperf.core.outer_schedule import (
    InnerMetrics,
    outer_iter_time,
    simulate_v2_pipelined,
)


# ─────────────────────── helpers ───────────────────────


def _inner_dsv3_winner() -> InnerMetrics:
    """DSV3 winner inner（design §3 case 1）。"""
    return InnerMetrics(
        t_fwd_stage=0.955,    # 955 ms
        t_bwd_stage=2.170,    # 2170 ms
        t_w_stage=0.868,      # 0.4 × 2170 = 868 ms
        per_mb_step=3.125,    # t_fwd + t_bwd = 0.955 + 2.170
        t_pair_window=2.838,  # max(2170,955) + min × 0.7 = 2170 + 668.5
        single_mb_iter=3.125, # fwd + bwd = 955 + 2170
    )


def _inner_dsv3_paper() -> InnerMetrics:
    """DSV3 paper 估算 inner（design §3 case 2-4）。"""
    return InnerMetrics(
        t_fwd_stage=0.060,    # 60 ms
        t_bwd_stage=0.110,    # 110 ms
        t_w_stage=0.044,      # 0.4 × 110 = 44 ms
        per_mb_step=0.170,    # t_fwd + t_bwd = 0.060 + 0.110
        t_pair_window=0.152,  # max(110,60) + min × 0.7 = 110 + 42
        single_mb_iter=0.170, # 60 + 110
    )


# ─────────────────────── 5 边界 case 数字对账 ───────────────────────


def test_case1_pp1_nmb1_dsv3_winner():
    """Case 1: pp=1, nmb=1 (DSV3 winner) → outer 退化 = fwd + bwd = 3125 ms。"""
    inner = _inner_dsv3_winner()
    iter_t = outer_iter_time(pp=1, nmb=1, schedule="1f1b", inner=inner)
    assert iter_t == pytest.approx(3.125, rel=1e-6)


def test_case2_pp8_nmb32_dualpipe():
    """Case 2: pp=8, nmb=32, DualPipe (DSV3 paper FP8) → 4042 ms。"""
    inner = _inner_dsv3_paper()
    iter_t = outer_iter_time(pp=8, nmb=32, schedule="dualpipe", inner=inner)
    # design §3 case 2:
    # ramp = 2×7×60 = 840
    # steady = 32/2 × 152 = 16 × 152 = 2432
    # cooldown = 7×110 = 770
    # total = 4042 ms
    assert iter_t == pytest.approx(4.042, rel=1e-3)


def test_case3_pp8_nmb2_dualpipe():
    """Case 3: pp=8, nmb=2, DualPipe 最小 paired case → 1762 ms。"""
    inner = _inner_dsv3_paper()
    iter_t = outer_iter_time(pp=8, nmb=2, schedule="dualpipe", inner=inner)
    # ramp 840 + steady 152 + cooldown 770 = 1762 ms
    assert iter_t == pytest.approx(1.762, rel=1e-3)


def test_case4_pp8_nmb8_1f1b_vs_dualpipe():
    """Case 4: pp=8, nmb=8 边缘 m=pp → DualPipe 双向流水即便边缘也快于 1F1B。"""
    inner = _inner_dsv3_paper()
    iter_1f1b = outer_iter_time(pp=8, nmb=8, schedule="1f1b", inner=inner)
    iter_dual = outer_iter_time(pp=8, nmb=8, schedule="dualpipe", inner=inner)
    # 1F1B: ramp 7×60 + steady 8×(60+110) + cooldown 7×110
    #     = 420 + 1360 + 770 = 2550 ms
    # DualPipe: 2×7×60 + 4×152 + 7×110 = 840 + 608 + 770 = 2218 ms
    assert iter_1f1b == pytest.approx(2.550, rel=1e-3)
    assert iter_dual == pytest.approx(2.218, rel=1e-3)
    # DualPipe paired 双向流水即使在 m=pp 边缘也快于 1F1B
    assert iter_dual < iter_1f1b


def test_case5_zb_h1_saves_bubble_vs_1f1b():
    """Case 5: pp=8, nmb=16, ZB-H1 → 比 1F1B 省 (pp-1)(t_bwd-t_w) = 462 ms。"""
    inner = _inner_dsv3_paper()
    iter_zb = outer_iter_time(pp=8, nmb=16, schedule="zerobubble_h1", inner=inner)
    iter_1f1b = outer_iter_time(pp=8, nmb=16, schedule="1f1b", inner=inner)
    # steady = 16×(60+110) = 2720 ms（单卡每 mb 串行 fwd+bwd）
    # ZB-H1: ramp 7×60 + steady 2720 + cooldown 7×44 = 420 + 2720 + 308 = 3448 ms
    # 1F1B:  ramp 7×60 + steady 2720 + cooldown 7×110 = 420 + 2720 + 770 = 3910 ms
    assert iter_zb == pytest.approx(3.448, rel=1e-3)
    assert iter_1f1b == pytest.approx(3.910, rel=1e-3)
    # ZB-H1 比 1F1B 省 (pp-1)*(t_bwd - t_w) = 7 × (110-44) = 462 ms
    assert iter_1f1b - iter_zb == pytest.approx(0.462, rel=1e-3)


def test_1f1b_steady_uses_fwd_plus_bwd_not_max():
    """回归：1F1B steady 段 per-mb 间隔 = t_fwd+t_bwd（单卡串行 fwd→bwd），不是 max。

    曾用 max(t_fwd,t_bwd) 系统性低估 steady ≈ nmb×min(t_fwd,t_bwd)。
    """
    inner = _inner_dsv3_paper()  # t_fwd=0.060, t_bwd=0.110
    pp, nmb = 8, 32
    iter_t = outer_iter_time(pp=pp, nmb=nmb, schedule="1f1b", inner=inner)
    ramp = (pp - 1) * inner.t_fwd_stage
    cooldown = (pp - 1) * inner.t_bwd_stage
    steady = iter_t - ramp - cooldown
    fwd_plus_bwd = inner.t_fwd_stage + inner.t_bwd_stage
    assert steady == pytest.approx(nmb * fwd_plus_bwd, rel=1e-9)
    # steady 必须严格大于用 max 的旧（错误）口径
    assert steady > nmb * max(inner.t_fwd_stage, inner.t_bwd_stage)


# ─────────────────────── cross-stage hide（A1）───────────────────────


def test_steady_per_mb_no_busy_falls_back_to_per_mb_step():
    """compute_busy/comm_busy 未提供（=0）→ _steady_per_mb 退化为 per_mb_step。"""
    from llmperf.core.outer_schedule import _steady_per_mb
    inner = _inner_dsv3_paper()  # helper 不带 busy
    assert _steady_per_mb(inner) == pytest.approx(inner.per_mb_step)


def test_steady_per_mb_interpolates_between_bound_and_per_mb_step():
    """带 busy 时 _steady_per_mb 在 [max(C,M), per_mb_step] 间按 η 线性插值。"""
    from llmperf.core.outer_schedule import _CROSS_STAGE_HIDE_ETA, _steady_per_mb
    inner = InnerMetrics(
        t_fwd_stage=0.4, t_bwd_stage=0.6, t_w_stage=0.24,
        per_mb_step=1.0, t_pair_window=0.8, single_mb_iter=1.0,
        compute_busy=0.3, comm_busy=0.8,
    )
    # 下界 = max(0.3, 0.8) = 0.8；上界 = per_mb_step = 1.0
    expected = 1.0 - _CROSS_STAGE_HIDE_ETA * (1.0 - 0.8)
    assert _steady_per_mb(inner) == pytest.approx(expected)
    assert 0.8 <= _steady_per_mb(inner) <= 1.0


def test_iter_1f1b_cross_stage_hide_shrinks_steady():
    """带 busy 的 InnerMetrics 走 1F1B → cross-stage hide 使 steady 段变小。"""
    from llmperf.core.outer_schedule import _steady_per_mb
    base = InnerMetrics(
        t_fwd_stage=0.4, t_bwd_stage=0.6, t_w_stage=0.24,
        per_mb_step=1.0, t_pair_window=0.8, single_mb_iter=1.0,
    )
    with_busy = InnerMetrics(
        t_fwd_stage=0.4, t_bwd_stage=0.6, t_w_stage=0.24,
        per_mb_step=1.0, t_pair_window=0.8, single_mb_iter=1.0,
        compute_busy=0.3, comm_busy=0.8,
    )
    iter_no_hide = outer_iter_time(pp=8, nmb=32, schedule="1f1b", inner=base)
    iter_hide = outer_iter_time(pp=8, nmb=32, schedule="1f1b", inner=with_busy)
    assert iter_hide < iter_no_hide
    # ramp/cooldown 不变，差额 = nmb × (per_mb_step − steady_per_mb)
    assert iter_no_hide - iter_hide == pytest.approx(
        32 * (base.per_mb_step - _steady_per_mb(with_busy))
    )


# ─────────────────────── invariant: 系数纯几何 ───────────────────────


def test_outer_coefficients_are_geometric_only_1f1b():
    """1F1B 公式系数 (pp-1) / nmb / (pp-1) **不依赖 inner 数值**。

    plan §1 invariant：缩放 inner 5 量 k× 后，outer iter 也严格 k×。
    """
    inner_base = _inner_dsv3_paper()
    inner_scaled = InnerMetrics(
        t_fwd_stage=inner_base.t_fwd_stage * 3.0,
        t_bwd_stage=inner_base.t_bwd_stage * 3.0,
        t_w_stage=inner_base.t_w_stage * 3.0,
        per_mb_step=inner_base.per_mb_step * 3.0,
        t_pair_window=inner_base.t_pair_window * 3.0,
        single_mb_iter=inner_base.single_mb_iter * 3.0,
    )
    iter_base = outer_iter_time(pp=8, nmb=32, schedule="1f1b", inner=inner_base)
    iter_scaled = outer_iter_time(pp=8, nmb=32, schedule="1f1b", inner=inner_scaled)
    # iter 应该严格 3×（系数纯几何）
    assert iter_scaled == pytest.approx(iter_base * 3.0, rel=1e-9)


def test_outer_coefficients_are_geometric_only_dualpipe():
    inner_base = _inner_dsv3_paper()
    inner_scaled = InnerMetrics(
        t_fwd_stage=inner_base.t_fwd_stage * 0.5,
        t_bwd_stage=inner_base.t_bwd_stage * 0.5,
        t_w_stage=inner_base.t_w_stage * 0.5,
        per_mb_step=inner_base.per_mb_step * 0.5,
        t_pair_window=inner_base.t_pair_window * 0.5,
        single_mb_iter=inner_base.single_mb_iter * 0.5,
    )
    iter_base = outer_iter_time(pp=8, nmb=32, schedule="dualpipe", inner=inner_base)
    iter_scaled = outer_iter_time(pp=8, nmb=32, schedule="dualpipe", inner=inner_scaled)
    assert iter_scaled == pytest.approx(iter_base * 0.5, rel=1e-9)


def test_outer_coefficients_are_geometric_only_zb_h1():
    inner_base = _inner_dsv3_paper()
    inner_scaled = InnerMetrics(
        t_fwd_stage=inner_base.t_fwd_stage * 2.5,
        t_bwd_stage=inner_base.t_bwd_stage * 2.5,
        t_w_stage=inner_base.t_w_stage * 2.5,
        per_mb_step=inner_base.per_mb_step * 2.5,
        t_pair_window=inner_base.t_pair_window * 2.5,
        single_mb_iter=inner_base.single_mb_iter * 2.5,
    )
    iter_base = outer_iter_time(pp=8, nmb=32, schedule="zerobubble_h1", inner=inner_base)
    iter_scaled = outer_iter_time(pp=8, nmb=32, schedule="zerobubble_h1", inner=inner_scaled)
    assert iter_scaled == pytest.approx(iter_base * 2.5, rel=1e-9)


# ─────────────────────── 退化条件 + raise ───────────────────────


def test_1f1b_nmb_lt_pp_raises():
    """1F1B nmb < pp 未到 steady state，Phase C raise，Phase E full DAG 兜底。"""
    inner = _inner_dsv3_paper()
    with pytest.raises(NotImplementedError, match="nmb=4 < pp=8"):
        outer_iter_time(pp=8, nmb=4, schedule="1f1b", inner=inner)


def test_dualpipe_nmb1_raises_or_fallback():
    """DualPipe nmb=1 没法 pair 也 < pp 时 raise。"""
    inner = _inner_dsv3_paper()
    with pytest.raises(NotImplementedError):
        outer_iter_time(pp=8, nmb=1, schedule="dualpipe", inner=inner)


def test_unsupported_schedule_raises():
    """GPipe / Interleaved / ZB-2P 用户决定不实现 → raise ValueError。"""
    inner = _inner_dsv3_paper()
    for sched in ("gpipe", "interleaved_1f1b", "zerobubble_h2"):
        with pytest.raises(ValueError, match="v2 不支持"):
            outer_iter_time(pp=8, nmb=32, schedule=sched, inner=inner)


# ─────────────────────── InnerMetrics.from_simulation ───────────────────────


def test_from_simulation_extracts_phases():
    """InnerMetrics.from_simulation 从 SimulationResult 抽 5 量正确。"""
    from llmperf.core.dag_types import Dag, DagNode, ResourceDemand
    from llmperf.core.simulator_dag import run_dag

    def _node(nid, phase, duration, deps=()):
        return DagNode(
            node_id=nid, op_class="gemm", node_type="compute", phase=phase,
            stream_kind="tensorcore", rank_set=frozenset({0}), mb_idx=0,
            duration=duration, deps=deps, work_demand=ResourceDemand(),
        )

    # 简单 DAG: 2 fwd + 2 bwd
    nodes = {
        "f1": _node("f1", "fwd", 1.0),
        "f2": _node("f2", "fwd", 2.0, deps=("f1",)),
        "b1": _node("b1", "bwd", 3.0, deps=("f2",)),
        "b2": _node("b2", "bwd", 1.5, deps=("b1",)),
    }
    dag = Dag(nodes=nodes, entry_ids=("f1",), exit_ids=("b2",))
    result = run_dag(dag)
    inner = InnerMetrics.from_simulation(result)
    # t_fwd_stage = f2.end - f1.start = 3.0 - 0 = 3.0
    assert inner.t_fwd_stage == pytest.approx(3.0)
    # t_bwd_stage = b2.end - b1.start = 7.5 - 3.0 = 4.5
    assert inner.t_bwd_stage == pytest.approx(4.5)
    # t_w_stage fallback = bwd × 0.4 = 1.8
    assert inner.t_w_stage == pytest.approx(1.8)
    # per_mb_step = t_fwd + t_bwd = 3.0 + 4.5 = 7.5（单卡串行 fwd→bwd）
    assert inner.per_mb_step == pytest.approx(7.5)
    # compute_busy = 所有 compute 节点 duration 和 = 1+2+3+1.5 = 7.5
    assert inner.compute_busy == pytest.approx(7.5)
    # 合成 DAG 无 comm 节点 → comm_busy = 0
    assert inner.comm_busy == pytest.approx(0.0)


def test_from_simulation_uses_bwd_part_weight_label():
    """有 extras["bwd_part"]="weight" 标记时用真实 W 时长，不 fallback 0.4。"""
    from llmperf.core.dag_types import Dag, DagNode, ResourceDemand
    from llmperf.core.simulator_dag import run_dag

    def _node(nid, phase, duration, deps=(), extras=None):
        return DagNode(
            node_id=nid, op_class="gemm", node_type="compute", phase=phase,
            stream_kind="tensorcore", rank_set=frozenset({0}), mb_idx=0,
            duration=duration, deps=deps,
            work_demand=ResourceDemand(),
            extras=extras or {},
        )

    nodes = {
        "f": _node("f", "fwd", 1.0),
        "bw_input": _node("bw_input", "bwd", 2.0, deps=("f",),
                          extras={"bwd_part": "input"}),
        "bw_weight": _node("bw_weight", "bwd", 0.8, deps=("bw_input",),
                           extras={"bwd_part": "weight"}),
    }
    dag = Dag(nodes=nodes, entry_ids=("f",), exit_ids=("bw_weight",))
    result = run_dag(dag)
    inner = InnerMetrics.from_simulation(result)
    # 用标记的 weight node 累计 = 0.8（不是 fallback 0.4×bwd_total）
    assert inner.t_w_stage == pytest.approx(0.8)


# ─────────────────────── simulate_v2_pipelined 端到端 ───────────────────────


def test_simulate_v2_pipelined_pp1_falls_back_to_single_mb():
    """pp=1 直接复用 simulate_v2（Phase B 路径），不走 outer 公式。"""
    from llmperf.configs.cluster_configs import CLUSTER_REGISTRY
    from llmperf.configs.model_configs import MODEL_REGISTRY
    from llmperf.configs.parallel_configs import ParallelStrategy

    model = MODEL_REGISTRY["DeepSeekV3-BF16"]
    cluster = CLUSTER_REGISTRY["Ascend_950DT_8192"]
    strategy = ParallelStrategy(
        attn_dp=8192, tp=1, pp=1, ep=256, sp=1,
        zero_stage=3, recompute="selective", amp_dtype="bf16",
        pp_schedule="1f1b", num_microbatches=1, seq_len=4096, micro_batch=1,
        attn_tp=1, moe_tp=1, moe_ep=256, moe_shared_tp=1, dense_ffn_tp=1,
        hsdp_group_size=64,
    )
    result = simulate_v2_pipelined(model, cluster, strategy)
    # pp=1 → outer 退化为 single-mb DAG iter。Phase D 接 parallel_mapper 后，
    # ZeRO-3 layer AG/RS / HSDP xgroup AR / DP grad AR 都注入到 DAG，v2 没
    # hide-ratio 时所有 comm 都暴露到 critical path（v1 有 hide-ratio 跟 bucket
    # pipelining 把 grad AR / xgroup AR 藏住）。所以 v2 iter > v1 iter (~ 6-9 s)
    # 是 Phase D 当前预期；Phase F 加 contention fair share + bucket DAG 展开
    # 后会跟 v1 收敛。
    assert result.iter_time > 0
    assert result.iter_time < 20.0  # 宽松上限


def test_simulate_v2_pipelined_pp8_paper_dualpipe_runs():
    """pp=8 DSV3 paper FP8 DualPipe 跑通；iter_time 落在 paper 实测 量级 (~5 s)。"""
    from llmperf.configs.cluster_configs import CLUSTER_REGISTRY
    from llmperf.configs.model_configs import MODEL_REGISTRY
    from llmperf.configs.parallel_configs import ParallelStrategy

    model = MODEL_REGISTRY["DeepSeekV3-Paper"]
    cluster = CLUSTER_REGISTRY["NV_H800_IB_2048"]
    strategy = ParallelStrategy(
        attn_dp=128, tp=1, pp=16, ep=64, sp=1,
        zero_stage=1, recompute="sublayer", amp_dtype="fp8",
        pp_schedule="dualpipe", num_microbatches=32, seq_len=4096, micro_batch=1,
        attn_tp=1, moe_tp=1, moe_ep=64, moe_shared_tp=1, dense_ffn_tp=1,
    )
    result = simulate_v2_pipelined(model, cluster, strategy)
    # paper 实测 ~5300 ms (53% MFU)；Phase C 简化 + 无 contention 期望 < 10 s
    assert result.iter_time > 0
    assert result.iter_time < 30.0  # 极宽松上限
    # outer-loop breakdown 字段被写入
    assert "outer_loop_pp" in result.breakdown
    assert result.breakdown["outer_loop_pp"] == 16
    assert "inner_t_fwd_stage" in result.breakdown


def test_simulate_v2_pipelined_unsupported_schedule_falls_back():
    """GPipe schedule 在 v2 不支持 → fallback 到 inner × nmb 不抛。"""
    from llmperf.configs.cluster_configs import CLUSTER_REGISTRY
    from llmperf.configs.model_configs import MODEL_REGISTRY
    from llmperf.configs.parallel_configs import ParallelStrategy

    model = MODEL_REGISTRY["DeepSeekV3-BF16"]
    cluster = CLUSTER_REGISTRY["Ascend_950DT_8192"]
    strategy = ParallelStrategy(
        attn_dp=1024, tp=1, pp=8, ep=128, sp=1,
        zero_stage=2, recompute="sublayer", amp_dtype="bf16",
        pp_schedule="gpipe", num_microbatches=32, seq_len=4096, micro_batch=1,
        attn_tp=1, moe_tp=1, moe_ep=128, moe_shared_tp=1, dense_ffn_tp=1,
    )
    result = simulate_v2_pipelined(model, cluster, strategy)
    # fallback 不抛
    assert result.iter_time > 0
    # fallback 标记落到 breakdown
    assert "outer_loop_fallback_reason" in result.breakdown


def test_simulate_v2_pipelined_pp_gt1_hbm_contention_flows_through():
    """pp>1 时 enable_hbm_contention 经 opts 透传到 inner DAG。

    回归 cli/run.py 曾有的缺口：simulate_v2_pipelined 不收 opts，pp>1 +
    HBM contention 静默失效（"v2+HBM" 与 "v2" 结果相同）。
    """
    from llmperf.configs.cluster_configs import CLUSTER_REGISTRY
    from llmperf.configs.model_configs import MODEL_REGISTRY
    from llmperf.configs.parallel_configs import ParallelStrategy
    from llmperf.core.simulator_dag import V2RunOptions

    model = MODEL_REGISTRY["DeepSeekV3-BF16"]
    cluster = CLUSTER_REGISTRY["Ascend_950DT_8192"]
    strategy = ParallelStrategy(
        attn_dp=1024, tp=1, pp=8, ep=128, sp=1,
        zero_stage=2, recompute="sublayer", amp_dtype="bf16",
        pp_schedule="zb1p", num_microbatches=32, seq_len=4096, micro_batch=1,
        attn_tp=1, moe_tp=1, moe_ep=128, moe_shared_tp=1, dense_ffn_tp=1,
    )
    res_off = simulate_v2_pipelined(
        model, cluster, strategy,
        opts=V2RunOptions(enable_hbm_contention=False),
    )
    res_on = simulate_v2_pipelined(
        model, cluster, strategy,
        opts=V2RunOptions(enable_hbm_contention=True),
    )
    # contention 路径被 inner DAG 走到（透传生效的硬证据）
    assert "v2_hbm_contention_enabled" in res_on.breakdown
    assert "v2_hbm_contention_enabled" not in res_off.breakdown
    # contention 只 stretch memory-bound op，iter 不会显著变快。
    # **H 修后容差**: 修前严格 `>= res_off` (mutex 失效让 contention 路径数字偏低,
    # 显得 contention "拖慢"); H 修后两路 stream mutex 严格一致, HBM stretch
    # 在 DSV3 × Atlas case 微乎其微 (HBM 不是 bottleneck), 两个数字几乎相同,
    # 调度顺序差异 (critical path heap tiebreak + stream avail 状态差异) 可让
    # contention 路径浮点级偶尔略短。 容差 1% 物理意图保留。
    tol = max(1e-3, 0.01 * res_off.iter_time)
    assert res_on.iter_time >= res_off.iter_time - tol, (
        f"contention iter {res_on.iter_time:.4f} < no-contention "
        f"{res_off.iter_time:.4f} - {tol:.4f} (容差 1%): HBM stretch 不该让 iter "
        f"显著缩短"
    )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
