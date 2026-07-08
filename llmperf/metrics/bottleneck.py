"""Critical-path / bottleneck analysis (doc/calibration/metrics.md §4)."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from llmperf.core.sim_result import SimulationResult


@dataclass
class BottleneckReport:
    by_phase: dict[str, float]
    by_op_class: dict[str, float]
    by_stream: dict[str, float]
    top_op: str
    top_op_share: float
    top_phase: str
    top_phase_share: float


def analyze(sim: SimulationResult) -> BottleneckReport:
    by_phase: dict[str, float] = defaultdict(float)
    by_op_class: dict[str, float] = defaultdict(float)
    by_stream: dict[str, float] = defaultdict(float)

    for entry in sim.timeline:
        dur = max(entry.end - entry.start, 0.0)
        by_phase[entry.phase] += dur
        by_op_class[entry.op_class] += dur
        by_stream[entry.stream] += dur

    total = sim.iter_time_p50 if sim.iter_time_p50 > 0 else 1.0

    if by_op_class:
        top_op, top_op_dur = max(by_op_class.items(), key=lambda kv: kv[1])
    else:
        top_op, top_op_dur = "unknown", 0.0
    if by_phase:
        top_phase, top_phase_dur = max(by_phase.items(), key=lambda kv: kv[1])
    else:
        top_phase, top_phase_dur = "unknown", 0.0

    return BottleneckReport(
        by_phase=dict(by_phase),
        by_op_class=dict(by_op_class),
        by_stream=dict(by_stream),
        top_op=top_op,
        top_op_share=top_op_dur / total,
        top_phase=top_phase,
        top_phase_share=top_phase_dur / total,
    )
