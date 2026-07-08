"""Timeline 渲染 sanity 测试 (timeline.py)。

验证 `_aggregate_consecutive`：**D18 (2026-05)** 后不再合并相邻同类 op，每个 op
独立成 trace，但仍把每个 op 的原始 name 收进 extras["_member_names"]（给下游
hover 代码兼容）。

注：旧版还测过 v1 hide-ratio 的 comm "ghost+tail" 渲染（nominal_dur/exposed_dur
按 hide-ratio 反推）。Phase 1 v1 已移除、v2 用涌现式 overlap（无 per-event
exposed 标量），该渲染路径在 v2 下不触发，相关测试已删。
"""

from __future__ import annotations

from llmperf.core.sim_result import TimelineEntry
from llmperf.dashboards.timeline import _aggregate_consecutive


def _entry(name: str, start: float, end: float, *, stream="tensorcore",
           op_class="gemm", phase="fwd") -> TimelineEntry:
    return TimelineEntry(
        name=name, phase=phase, op_class=op_class, node_type="compute",
        stream=stream, start=start, end=end,
        flops_useful=0.0, flops_hw=0.0, mem_bytes=0.0, extras={},
    )


def test_aggregate_consecutive_keeps_each_op_separate() -> None:
    """**D18**: 3 个相邻同类 ffn gemm 不再合并 —— 每个独立成 trace，各自
    _member_names = [自己的原始 name]（用户能看到单 op 时序，而非 "gemm×3" 大块）。
    """
    timeline = [
        _entry("mb0/L0/ffn_gate_fwd", 0.0, 1.0),
        _entry("mb0/L0/ffn_up_fwd", 1.0, 2.0),
        _entry("mb0/L0/ffn_down_fwd", 2.0, 3.0),
    ]
    out = _aggregate_consecutive(timeline)
    assert len(out) == 3, "D18 后相邻同类 op 不再合并，应保持 3 个独立 trace"
    assert [e.name for e in out] == [
        "mb0/L0/ffn_gate_fwd", "mb0/L0/ffn_up_fwd", "mb0/L0/ffn_down_fwd",
    ]
    for e in out:
        assert e.extras["_member_names"] == [e.name], (
            f"每个 trace 的 _member_names 应 = [自己的 name]，"
            f"got {e.extras.get('_member_names')}"
        )


def test_aggregate_single_event_keeps_member_name() -> None:
    """单个事件聚合后 _member_names 也应该有 1 项 = 原 name。"""
    timeline = [_entry("mb0/L3/mla_out_proj_fwd", 0.0, 1.0)]
    out = _aggregate_consecutive(timeline)
    assert len(out) == 1
    assert out[0].extras["_member_names"] == ["mb0/L3/mla_out_proj_fwd"]


def test_aggregate_breaks_on_different_op_class() -> None:
    """不同 op_class 各自独立 trace。"""
    timeline = [
        _entry("a", 0.0, 1.0, op_class="gemm"),
        _entry("b", 1.0, 2.0, op_class="rmsnorm", stream="vector"),
    ]
    out = _aggregate_consecutive(timeline)
    assert len(out) == 2
