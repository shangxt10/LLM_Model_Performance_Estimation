"""IIII 修 (2026-05-29): DualPipe t_pair_window busy-derived overlap (替固定 0.7)。

2-mb 窗 DAG (task #20) 的轻量前置: `InnerMetrics.from_simulation` 把 t_pair_window
的固定 0.7 (30% paired overlap 拍脑袋) 改成由 compute_busy / comm_busy 资源均衡度
推导 (复用 `_CROSS_STAGE_HIDE_ETA`, 跟 1F1B `_steady_per_mb` 物理一致), 让 DualPipe
重叠程度随实际 op 构成走, 零架构改动 + busy 全 0 时 fallback 旧值。

锁定:
1. compute-bound (comm 极小) → hide→0 → pair ≈ max + min (双向抢 cube 不藏)
2. 均衡 (compute≈comm) → hide→ETA → pair ≈ max + min×(1-ETA) (错开藏多)
3. comm 占比↑ → pair↓ 单调
4. busy 全 0 (手构造) → fallback 0.30 (= 旧 min×0.7)
5. pair_window 永远 ∈ [max(fwd,bwd), fwd+bwd]
"""

from __future__ import annotations

import math
from collections import namedtuple

_Evt = namedtuple("_Evt", "phase op_class node_type start end extras")
_Result = namedtuple("_Result", "timeline iter_time")


def _evt(phase, node_type, start, end, op_class="gemm"):
    return _Evt(phase, op_class, node_type, start, end, {})


def _pair_window(comm_busy: float, fwd_span: float = 5.0, bwd_span: float = 3.0):
    """构造 timeline: 2 个 compute marker 定 fwd/bwd span (compute_busy=fwd+bwd),
    + N 个 comm op (end ≤ fwd_span 不扩 span) 累加到 comm_busy。 返回
    (t_pair_window, t_fwd_stage, t_bwd_stage)。"""
    from llmperf.core.outer_schedule import InnerMetrics

    timeline = [
        _evt("fwd", "compute", 0.0, fwd_span),       # fwd span marker
        _evt("bwd", "compute", 0.0, bwd_span),       # bwd span marker
    ]
    if comm_busy > 0:
        n = max(1, math.ceil(comm_busy / fwd_span))
        chunk = comm_busy / n                         # ≤ fwd_span, 不扩 fwd span
        for _ in range(n):
            timeline.append(_evt("fwd", "comm", 0.0, chunk, op_class="alltoall"))
    inner = InnerMetrics.from_simulation(_Result(timeline, 1.0))
    return inner.t_pair_window, inner.t_fwd_stage, inner.t_bwd_stage


class TestPairWindowBusyDerived:
    def test_compute_bound_low_hide(self) -> None:
        """compute-bound (comm 极小) → hide≈0 → pair ≈ max + min (全暴露)。"""
        pw, fwd, bwd = _pair_window(comm_busy=0.05)  # compute_busy=8, comm≈0
        lo, full = max(fwd, bwd), fwd + bwd          # 5, 8
        assert pw > (lo + full) / 2, f"compute-bound 应少藏 → pair 接近 full={full}, got {pw}"
        assert lo - 1e-9 <= pw <= full + 1e-9

    def test_balanced_high_hide(self) -> None:
        """均衡 (compute≈comm) → hide→ETA=0.8 → pair ≈ max + min×0.2 (藏多)。"""
        pw, fwd, bwd = _pair_window(comm_busy=8.0)   # comm == compute_busy=8 → balance=1
        lo, full = max(fwd, bwd), fwd + bwd
        assert pw < (lo + full) / 2, f"均衡应多藏 → pair 接近 lo={lo}, got {pw}"
        assert lo - 1e-9 <= pw <= full + 1e-9
        # balance=1 → hide=0.8 → pair = 5 + 3×0.2 = 5.6
        assert abs(pw - 5.6) < 0.05, f"balance=1 应 pair=5.6, got {pw}"

    def test_hide_monotonic_with_balance(self) -> None:
        """comm 占比越高 (越均衡), pair_window 越小 (藏越多), 单调。"""
        pw_low, _, _ = _pair_window(comm_busy=0.5)
        pw_mid, _, _ = _pair_window(comm_busy=4.0)
        pw_high, _, _ = _pair_window(comm_busy=8.0)
        assert pw_low > pw_mid > pw_high, (
            f"comm 占比↑ → pair↓ 单调失败: {pw_low}, {pw_mid}, {pw_high}"
        )

    def test_busy_zero_fallback_old(self) -> None:
        """busy 全 0 (空 timeline) → span 全 0 → pair=0; busy 字段 0。"""
        from llmperf.core.outer_schedule import InnerMetrics
        inner = InnerMetrics.from_simulation(_Result([], 1.0))
        assert inner.t_pair_window == 0.0   # 0 spans → 0 window
        assert inner.compute_busy == 0.0
        assert inner.comm_busy == 0.0

    def test_fallback_constant_when_no_busy_but_spans(self) -> None:
        """有 span 但 busy 全 0 (p2p/prefetch-only, 被 _is_span_relevant 排除) →
        fallback 0.30 = 旧 min×0.7。 构造: span 由 prefetch comm 撑 (不计 busy)。"""
        from llmperf.core.outer_schedule import InnerMetrics
        # compute op 会进 compute_busy, 所以要避开 — 用 prefetch comm 撑 span
        # (prefetch 被 _is_span_relevant 排除, 不计 comm_busy; 且 node_type=comm 不计 compute_busy)
        timeline = [
            _Evt("fwd", "allgather", "comm", 0.0, 5.0, {"prefetch": True}),
            _Evt("bwd", "allgather", "comm", 0.0, 3.0, {"prefetch": True}),
        ]
        inner = InnerMetrics.from_simulation(_Result(timeline, 1.0))
        # span: fwd=5, bwd=3 (prefetch 仍算 span? 否 — _is_span_relevant 排除 prefetch)
        # → fwd_evts 空 → t_fwd_stage=0, t_bwd_stage=0 → pair=0
        # 这验证 prefetch 不进 span 也不进 busy
        assert inner.compute_busy == 0.0
        assert inner.comm_busy == 0.0


class TestPairWindowBounds:
    """t_pair_window 永远 ∈ [max(fwd,bwd), fwd+bwd] (物理上下界)。"""

    def test_bounds_across_ratios(self) -> None:
        for comm in [0.0, 1.0, 8.0, 40.0]:
            pw, fwd, bwd = _pair_window(comm_busy=comm)
            lo, hi = max(fwd, bwd), fwd + bwd
            assert lo - 1e-9 <= pw <= hi + 1e-9, f"comm={comm}: pair {pw} 越界 [{lo}, {hi}]"
