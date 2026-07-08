"""DAG v2 outer-loop schedule 公式（Phase C 第 1 版）。

设计依据：doc/roadmap/dag_v2_outer_loop.md + plan §3。

**两层调度**架构（plan §1）：
- Inner DAG（2-mb 窗，物理）：所有 hide ratio 自然涌现
- Outer schedule（闭式公式，纯几何）：本文件，3 schedule + pp=1 退化

**Outer/Inner 强解耦 invariant**：本文件公式系数 = 纯几何，**只依赖
(pp, nmb, schedule)**，不依赖 inner 5 量具体数值。Phase C 末跑 contention on/off
× full-DAG baseline 三重对账验证（plan §1 invariant）。

**Phase C 简化版**（plan §3）：
- t_w_stage 没 `bwd_part="weight"` 标记时 fallback `t_bwd × 0.4`
- t_pair_window = `max(t_fwd, t_bwd) + min(t_fwd, t_bwd) × 0.7`（粗略反映 30%
  paired overlap；Phase F 真 2-mb 窗 DAG 算出）

3 schedule (1F1B / ZeroBubble-H1 / DualPipe) + pp=1 退化 = 4 路径。其它 v1
schedule (GPipe / Interleaved-1F1B / ZB-2P) 用户决定 v2 **不支持**：caller 走
其它路径时本模块 raise 给上层 fallback。
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Literal

from llmperf.core.dag_types import Dag
from llmperf.core.sim_result import SimulationResult
from llmperf.core.simulator_dag import V2RunOptions, simulate_dag


SupportedSchedule = Literal["1f1b", "dualpipe", "dualpipe_v", "zerobubble_h1"]


@dataclass
class InnerMetrics:
    """从 single-mb DAG 提取的量（doc/roadmap/dag_v2_outer_loop.md §1）。"""

    t_fwd_stage: float       # 单 stage fwd 时长 (s)
    t_bwd_stage: float       # 单 stage bwd 时长 (s)
    t_w_stage: float         # bwd 中 weight grad 部分（ZB-H1/DualPipe 用）
    per_mb_step: float       # 稳态 mb 间隔 = t_fwd + t_bwd（单卡串行 fwd→bwd）
    t_pair_window: float     # 2-mb 窗总宽（DualPipe 用）
    single_mb_iter: float    # 单 mb DAG iter_time（= max(end) - min(start)）
    # cross-stage hide 用（A1）：inner DAG 内 compute / inline-comm 的 busy 时长
    # （各节点 duration 求和，非 span）。稳态相邻 mb 的 comm 与 compute 在独立
    # 硬件上可流水重叠，per-mb 吞吐下界 = max(compute_busy, comm_busy)。
    # 默认 0：手动构造、未提供时 _steady_per_mb 退化为 per_mb_step（不做 hide）。
    compute_busy: float = 0.0
    comm_busy: float = 0.0

    @classmethod
    def from_simulation(
        cls, result: SimulationResult, *, bwd_w_ratio: float = 0.4,
        t_fwd_iso: float | None = None, t_bwd_iso: float | None = None,
    ) -> InnerMetrics:
        """从 v2 SimulationResult 抽 5 量。

        Args:
            bwd_w_ratio: 没 `bwd_part="weight"` 标记时 fallback 比例。DSV3
                typical 0.4（weight grad gemm 占 bwd 总时长约 40%）。
            t_fwd_iso / t_bwd_iso: **隔离**单方向 span（s），由 caller 用
                fwd-only / bwd-only 子图单独仿真测得（见 `_isolated_phase_spans`）。
                **VVVV 修 (2026-05-29)**：single-mb inner DAG 把 fwd 与 bwd
                **并发**调度（建模 DualPipe 稳态双向占用），导致从 full timeline 直接
                测的 fwd/bwd phase span 互相**污染** —— 尤其 per-iteration 的
                grad-sync 集合通信（ZeRO-2/3 在 bwd phase 注入，跑在 fwd 旁边抢带宽）
                会把 fwd span 撑大，且 ZeRO-2/3 撑大程度不同 → 反转 zero3 应慢于 zero2
                的物理关系。`t_fwd/t_bwd_stage` 的语义是「单方向 stage 时长」（ramp 是
                纯 fwd 填充、cooldown 是纯 bwd 排空、pair_window 的两输入也应是各方向
                独立时长），跨方向 overlap 由 hide factor（`t_pair_window` /
                `_steady_per_mb`）**单独**建模。因此优先用隔离 span 作 t_fwd/t_bwd；
                未提供（手构造 / 老 caller）时 fallback 到 contended phase span，
                不破老单测。
        """
        timeline = result.timeline
        # 算 phase span 时排除 p2p / prefetch comm（见 _is_span_relevant）：
        # 这类节点在 single-mb inner DAG 里会被调度到任意早的时刻（如
        # pp_recv_grad p2p 可 t≈0 fire），污染 _phase_span 的 min(start)，
        # 让 t_fwd / t_bwd 虚高。
        fwd_evts = [
            e for e in timeline
            if e.phase == "fwd" and _is_span_relevant(e)
        ]
        bwd_evts = [
            e for e in timeline
            if e.phase == "bwd" and _is_span_relevant(e)
        ]

        # contended span = full timeline 直接测（fwd/bwd 并发，含跨 phase 污染）。
        # 隔离 span 由 caller 单独仿真子图测得；提供则优先用（去污染），见上 docstring。
        t_fwd_contended = _phase_span(fwd_evts)
        t_bwd_contended = _phase_span(bwd_evts)
        t_fwd_stage = t_fwd_iso if t_fwd_iso is not None else t_fwd_contended
        t_bwd_stage = t_bwd_iso if t_bwd_iso is not None else t_bwd_contended

        # t_w_stage：用 extras["bwd_part"]="weight" 标记的累计 duration；
        # 没标记 fallback bwd_w_ratio × t_bwd
        w_evts = [
            e for e in bwd_evts if e.extras.get("bwd_part") == "weight"
        ]
        if w_evts:
            t_w_stage = sum(e.end - e.start for e in w_evts)
        else:
            t_w_stage = t_bwd_stage * bwd_w_ratio

        # per_mb_step：1F1B/ZB-H1 稳态下单卡每个 microbatch 的间隔。单卡在同一
        # tensorcore 上必须串行做 fwd 再 bwd，pipeline 不改变单卡总 work，所以
        # per-mb 间隔 = t_fwd + t_bwd（pp=1 与 pp>1 一致；pp>1 的 pipeline
        # bubble 由 outer 公式的 ramp/cooldown 项单独计入，不进 steady 段）。
        per_mb_step = t_fwd_stage + t_bwd_stage

        # cross-stage hide（A1）：compute / inline-comm 的 busy 时长（各节点
        # duration 求和）。inline comm 排除 p2p / prefetch（同 _is_span_relevant
        # 口径）—— 它们走独立 channel、本就与 compute 并发，不计入需被 cross-mb
        # hide 的量。
        compute_busy = sum(
            e.end - e.start for e in timeline if e.node_type == "compute"
        )
        comm_busy = sum(
            e.end - e.start for e in timeline
            if e.node_type == "comm" and _is_span_relevant(e)
        )

        # t_pair_window：DualPipe 双向 paired-direction 一对 mb 的净宽度。
        # **IIII 修 (2026-05-29)**: 从固定 0.7 (拍脑袋 30% paired overlap) 改成
        # busy-derived overlap, 跟 1F1B `_steady_per_mb` 共用 `_CROSS_STAGE_HIDE_ETA`,
        # 让重叠程度随实际 op 构成 (compute vs comm 资源错开度) 走, 而非常数。
        # 这是 2-mb 窗 DAG (task #20) 的轻量前置 — 不 build 2-mb 图, 用 single-mb
        # busy 比例近似双向重叠, 拿一部分精度收益 + 零架构改动。
        #
        # 物理: DualPipe 双向把较短方向 (fwd 或 bwd) 藏进较长方向, 能藏多少取决于
        # 两类资源 (cube/FA compute vs NIC comm) 的均衡度 — 越均衡越能并发重叠:
        #   balance   = min(compute_busy, comm_busy) / max(...)  ∈ [0, 1]
        #   hide_frac = ETA × balance
        # - compute-bound (comm_busy 小) → balance→0 → hide→0 → pair = max + min
        #   (双向都抢 cube, 几乎不能重叠, 比旧 0.7 更保守 = iter 更长, 物理更真)
        # - compute≈comm 均衡 → balance→1 → hide→ETA=0.8 → pair = max + min×0.2
        #   (compute/comm 错开, 大部分藏, 比旧 0.7 藏更多)
        # busy 全 0 (手构造 InnerMetrics, 不从 timeline 抽) → fallback 0.30
        # (= 旧 min × 0.7), 不破老单测。 任一 busy 非零即走 busy-derived
        # (comm_busy=0 → balance=0 → hide=0, 纯 compute pipeline 双向不藏, 连续无跳变)。
        _busy_denom = max(compute_busy, comm_busy)
        if _busy_denom > 0.0:
            _balance = min(compute_busy, comm_busy) / _busy_denom
            _pair_hide_frac = _CROSS_STAGE_HIDE_ETA * _balance
        else:
            _pair_hide_frac = 0.30
        t_pair_window = (
            max(t_fwd_stage, t_bwd_stage)
            + min(t_fwd_stage, t_bwd_stage) * (1.0 - _pair_hide_frac)
        )

        return cls(
            t_fwd_stage=t_fwd_stage,
            t_bwd_stage=t_bwd_stage,
            t_w_stage=t_w_stage,
            per_mb_step=per_mb_step,
            t_pair_window=t_pair_window,
            single_mb_iter=result.iter_time,
            compute_busy=compute_busy,
            comm_busy=comm_busy,
        )


def _is_span_relevant(evt) -> bool:
    """phase span 测量是否该计入该 timeline entry。

    排除 p2p 与 prefetch comm：这类节点在 single-mb inner DAG 里无跨-mb /
    跨-stage 约束，会被调度到任意早的时刻（如 pp_recv_grad p2p 可 t≈0 fire），
    其 start/end 不代表真实 pipeline 时序，会污染 _phase_span 的 min(start) /
    max(end)。t_fwd / t_bwd span 应反映 compute + inline comm 主体；p2p 与
    cross-stage overlap 由 outer 公式的 ramp / cooldown 单独承载。
    """
    if evt.op_class == "p2p":
        return False
    if evt.extras.get("prefetch"):
        return False
    return True


def _phase_span(evts: list) -> float:
    """phase 节点的 span = max(end) - min(start)。空列表返回 0。"""
    if not evts:
        return 0.0
    start = min(e.start for e in evts)
    end = max(e.end for e in evts)
    return end - start


def _phase_subgraph(dag: Dag, phase: str) -> Dag:
    """从 inner DAG 抽出只含 `phase` 节点的子图（剪掉指向被丢弃节点的 deps，
    重算 entry/exit）。

    **VVVV 修 (2026-05-29)**：single-mb inner DAG 把 fwd 与 bwd 并发调度（建模
    DualPipe 稳态双向占用）。直接在 full timeline 上测 fwd/bwd phase span 会被
    另一方向的并发节点（尤其 per-iteration grad-sync 集合通信）污染。单独仿真
    fwd-only / bwd-only 子图即得「纯单方向」span —— 这才是 ramp（纯 fwd 填充）/
    cooldown（纯 bwd 排空）/ t_pair_window 两输入应有的语义。跨方向 overlap 由
    hide factor 单独建模，不应混进单方向 span 测量。
    """
    keep = {nid: n for nid, n in dag.nodes.items() if n.phase == phase}
    new_nodes = {}
    for nid, n in keep.items():
        new_deps = tuple(d for d in n.deps if d in keep)
        new_nodes[nid] = dataclasses.replace(n, deps=new_deps)
    child: dict[str, list[str]] = {nid: [] for nid in new_nodes}
    for nid, n in new_nodes.items():
        for d in n.deps:
            child[d].append(nid)
    entry = tuple(nid for nid, n in new_nodes.items() if not n.deps)
    exit_ = tuple(nid for nid in new_nodes if not child[nid])
    return Dag(
        nodes=new_nodes, entry_ids=entry, exit_ids=exit_,
        rank_placement=dag.rank_placement,
    )


def _isolated_phase_spans(
    dag: Dag, *, opts: V2RunOptions, cluster,
) -> tuple[float, float]:
    """分别仿真 fwd-only / bwd-only 子图, 量「单方向」span → (t_fwd, t_bwd)。

    用与 full inner sim 相同的 `opts` / `cluster` 路由（contention on/off 一致），
    使隔离 span 与 contended span 在同一物理假设下可比。空子图返回 0。
    """
    spans: list[float] = []
    for phase in ("fwd", "bwd"):
        sub = _phase_subgraph(dag, phase)
        if not sub.nodes:
            spans.append(0.0)
            continue
        sub_result = simulate_dag(sub, opts=opts, cluster=cluster)
        evts = [
            e for e in sub_result.timeline
            if e.phase == phase and _is_span_relevant(e)
        ]
        spans.append(_phase_span(evts))
    return spans[0], spans[1]


# cross-stage hide 效率 η（A1）：1F1B/ZB-H1 稳态下，相邻 microbatch 的 comm 与
# compute 在独立硬件（NIC vs compute engine）上可流水重叠。η=0 → comm 完全暴露
# （退化为 single-mb 串行 per_mb_step）；η=1 → 完美重叠（per-mb 趋近瓶颈资源
# busy）。初值 0.8 对齐 v1 hide ratio 与 DSV3 paper §3.4 实测 ep_a2a hide ~0.8；
# 校准 sweep 可重标定。
_CROSS_STAGE_HIDE_ETA = 0.8


def _steady_per_mb(inner: InnerMetrics) -> float:
    """1F1B/ZB-H1 稳态单 mb 间隔，含 cross-stage hide（A1）。

    single-mb inner DAG 测出的 `per_mb_step` 是「无 cross-mb 重叠」上界；完美
    cross-mb 流水下相邻 mb 的非瓶颈资源藏进瓶颈资源，per-mb 趋近下界
    `max(compute_busy, comm_busy)`。在上下界间按 η 线性插值。

    compute_busy / comm_busy 都为 0（手动构造、未从 timeline 抽取）时退化为
    per_mb_step —— 不做 hide。
    """
    pms = inner.per_mb_step
    if inner.compute_busy <= 0.0 and inner.comm_busy <= 0.0:
        return pms
    # cross-mb overlap 下界 = 瓶颈资源 busy；clamp 不超过 per_mb_step 上界
    lower = min(max(inner.compute_busy, inner.comm_busy), pms)
    return pms - _CROSS_STAGE_HIDE_ETA * (pms - lower)


# ─────────────────────── outer 公式 ───────────────────────


def outer_iter_time(
    pp: int,
    nmb: int,
    schedule: str,
    inner: InnerMetrics,
) -> float:
    """主入口：套 outer 公式算 iter_time（pp × nmb 个 mb-stage 的几何串）。

    Args:
        pp: pipeline parallel size
        nmb: number of microbatches (× grad_accum_steps 如有)
        schedule: "1f1b" / "dualpipe" / "zerobubble_h1" / 其它字符串
        inner: 来自 InnerMetrics.from_simulation 的 5 量

    Returns:
        outer iter time (s)

    Raises:
        ValueError: schedule 不支持（GPipe / Interleaved / ZB-2P 等用户决定 v2 不实现）
    """
    pp = max(pp, 1)
    nmb = max(nmb, 1)

    # pp=1 退化：任意 schedule 都顺序累加（per_mb_step 已是 t_fwd+t_bwd）
    if pp == 1:
        return nmb * inner.per_mb_step

    # pp>1：分 3 schedule。命名兼容 v1 ParallelStrategy schema
    # (zb1p == zerobubble_h1; zb2p / interleaved_1f1b / gpipe v2 不支持)
    sched_norm = schedule.lower()
    if sched_norm == "1f1b":
        return _iter_1f1b(pp, nmb, inner)
    if sched_norm in ("zerobubble_h1", "zb1p"):
        return _iter_zb_h1(pp, nmb, inner)
    if sched_norm == "dualpipe":
        return _iter_dualpipe(pp, nmb, inner)
    if sched_norm == "dualpipe_v":
        return _iter_dualpipe_v(pp, nmb, inner)

    # 其它 schedule 用户决定 v2 不支持
    raise ValueError(
        f"schedule {schedule!r} v2 不支持。v2 只实现 1f1b / zb1p(zerobubble_h1) /"
        " dualpipe / dualpipe_v（plan §3, plan V）。caller 应该 fallback 1f1b 或调"
        " v1 simulator。"
    )


# ─────────────────────── 3 schedule 闭式公式 ───────────────────────


def _iter_1f1b(pp: int, nmb: int, inner: InnerMetrics) -> float:
    """1F1B：`(pp-1) × t_fwd + nmb × per_mb_step + (pp-1) × t_bwd`。

    nmb < pp 时未到 steady state，Phase C 第一版直接 raise；Phase E 用 full DAG 兜底。
    """
    if nmb < pp:
        raise NotImplementedError(
            f"1F1B nmb={nmb} < pp={pp} 未到 steady state；Phase E 用 full DAG 兜底。"
        )
    ramp = (pp - 1) * inner.t_fwd_stage
    steady = nmb * _steady_per_mb(inner)
    cooldown = (pp - 1) * inner.t_bwd_stage
    return ramp + steady + cooldown


def _iter_zb_h1(pp: int, nmb: int, inner: InnerMetrics) -> float:
    """ZeroBubble-H1：cool-down 用 t_w (weight grad) 替代 t_bwd，节省 (pp-1)(t_bwd-t_w)。"""
    if nmb < pp:
        raise NotImplementedError(
            f"ZB-H1 nmb={nmb} < pp={pp} 未到 steady state；Phase E 用 full DAG 兜底。"
        )
    ramp = (pp - 1) * inner.t_fwd_stage
    steady = nmb * _steady_per_mb(inner)
    cooldown = (pp - 1) * inner.t_w_stage
    return ramp + steady + cooldown


def _iter_dualpipe(pp: int, nmb: int, inner: InnerMetrics) -> float:
    """DualPipe：双向 paired-direction。`2(pp-1)·t_fwd + (nmb/2)·t_pair_window + (pp-1)·t_bwd`。

    nmb < 2 无法 pair。此处 pp ≥ 2（pp=1 在 outer_iter_time 已退化），故
    nmb < 2 必然 < pp 未到 steady state，直接 raise。Phase E 用 full DAG 兜底。
    """
    if nmb < 2:
        raise NotImplementedError(
            f"DualPipe nmb={nmb} < 2 且 < pp={pp} 未到 steady state；Phase E full DAG 兜底。"
        )
    ramp = 2 * (pp - 1) * inner.t_fwd_stage
    # nmb/2 个 pair，每 pair t_pair_window
    n_pair = nmb / 2.0
    steady = n_pair * inner.t_pair_window
    cooldown = (pp - 1) * inner.t_bwd_stage
    return ramp + steady + cooldown


def _iter_dualpipe_v(pp: int, nmb: int, inner: InnerMetrics) -> float:
    """**V 修 (2026-05)**: DualPipe-V Cut-in-half (DeepSeek DualPipe repo).

    V-shape derived from DualPipe via "cut-in-half" procedure. Paper Table 1:
    - Bubble: ((pp-1)/2)·(F&B+B-3W) — vs dualpipe (pp/2-1)·... 略大 ~16% on pp=8
    - Activation: (d+1)/2 — vs dualpipe d+1 (memory 减半, 在 memory_model 处理)
    - PP comm: 2× — vs dualpipe 1× (在 parallel_mapper 加倍 p2p payload)
    - Steady throughput 跟 dualpipe 同 (V-shape 不损失 steady efficiency)

    公式 (跟 dualpipe 同形式但 ramp/bubble 反映 V-shape (pp-1)/2 项):
      ramp     = (pp - 1) × t_fwd_stage              # 跟 dualpipe 单向 ramp 同
      steady   = (nmb / 2) × t_pair_window           # same as dualpipe
      cooldown = (pp - 1) × t_bwd_stage              # same as dualpipe
      v_bubble = ((pp - 1) / 2) × (t_fwd + t_bwd)   # V-shape extra bubble

    EP=1 时进一步退化为 ZB-V (bubble 更小, 留 Phase F++)。
    """
    if nmb < 2:
        raise NotImplementedError(
            f"DualPipe-V nmb={nmb} < 2 未到 steady state; Phase E full DAG 兜底。"
        )
    ramp = (pp - 1) * inner.t_fwd_stage           # V-shape 单向 ramp (不是 2× 因为 cut-in-half)
    n_pair = nmb / 2.0
    steady = n_pair * inner.t_pair_window         # steady 同 dualpipe
    cooldown = (pp - 1) * inner.t_bwd_stage
    v_bubble = ((pp - 1) / 2.0) * (inner.t_fwd_stage + inner.t_bwd_stage)
    return ramp + steady + cooldown + v_bubble


# ─────────────────────── 端到端入口 ───────────────────────


def _apply_straggler_tax_v2(result, n_gpus: int) -> None:
    """**PPP 修 (2026-05-29)**: cluster-level straggler tax (沿用原始设计
    公式, design §1.5)。

        tax(n) = 0.03 + log10(max(n, 1)) × 0.015

    千卡级集群慢卡尾延迟惩罚 (8192-GPU ≈ +8.87%)。 v2 simulator 之前没 apply,
    导致 iter 偏短 + MFU 偏高 (OOO min(1.0) cap 掩盖, 已 revert)。 在 outer entry
    `simulate_v2_pipelined` 调一次 (cluster-level), in-place 改 result.iter_time_*
    + 记 breakdown["straggler"] 让用户看到惩罚拆解。
    """
    import math as _m

    tax = 0.03 + _m.log10(max(int(n_gpus), 1)) * 0.015
    if tax <= 0 or result.iter_time_p50 <= 0:
        return
    # straggler 时长 = 加 tax 后的增量 (相对 pre-tax iter)
    delta_p50 = result.iter_time_p50 * tax
    result.iter_time_p50 *= 1.0 + tax
    result.iter_time_p95 *= 1.0 + tax
    result.breakdown["straggler"] = (
        result.breakdown.get("straggler", 0.0) + delta_p50
    )
    result.breakdown["straggler_tax_frac"] = tax


def _extrapolate_pipeline_iter(result, W: int, nmb: int) -> float:
    """**Phase 4**: 把 W-mb 窗的真实 pipelined span 外推到 full nmb。

    pipeline span(W) ≈ warmup(fill) + W·b + cooldown(drain), b = 稳态 inter-mb 间隔。
    full nmb: iter ≈ span(W) + (nmb - W)·b。 b 从窗内 per-mb 完成时刻估:
    b = (最后 mb 完成 - 第一个 mb 完成) / (W-1)。 nmb≤W 时窗已含全部 mb → 精确返回 span。
    """
    span = float(result.iter_time_p50)
    if nmb <= W or W <= 1:
        return span
    import re as _re
    # 稳态 inter-mb 间隔 b = **瓶颈 stage 的 per-mb compute 时间**。
    # 流水稳态吞吐受最慢 stage 限: 每多 1 个 mb, 整 iter 多 b。 故
    # b = max over stages of (该 stage 窗内 compute 总时长 / W)。
    # (不用「per-mb 最后节点完成时刻差」—— 那被各 mb 共享的 optimizer/grad-sync 尾巴
    #  拉到几乎同时完成 → 退化成 0, 外推失效。)
    stage_busy: dict[int, float] = {}
    for e in result.timeline:
        if e.node_type != "compute":
            continue
        m = _re.search(r"/s(\d+)/", e.name)
        if not m:
            continue
        s = int(m.group(1))
        stage_busy[s] = stage_busy.get(s, 0.0) + (e.end - e.start)
    if not stage_busy:
        return span
    b = max(stage_busy.values()) / float(W)   # 瓶颈 stage per-mb 时间
    if b <= 0:
        return span
    return span + (nmb - W) * b


def _simulate_pp_multistage(model, cluster, strategy, *, opts, pp: int, nmb: int):
    """**Phase 4 (opt-in)**: 真实多 stage/mb pipeline 仿真 (pp≤8)。

    build_v2_pipeline_dag 真跑跨 stage 流水 → iter = 真实 pipelined span 外推 full nmb。
    **scaling 原子修**: pipeline DAG 已含全部 pp stage × W mb, 故 timeline flops
    scale = **nmb/W** (不是 pp·nmb) —— 防 pp× double-count; 且用真实 per-stage flops
    求和 (含 embed/lm_head 不均衡), 比单代表 stage ×pp 更准 (Phase 6 同口径)。
    """
    import dataclasses as _dc

    from llmperf.core.compute_graph_v2 import build_v2_pipeline_dag
    from llmperf.models.op_model import OpModel

    # **Phase 5**: 真实多 stage DAG 里在飞 mb 是**真节点** (W 窗内多 mb), 显存
    # backpressure 让真实在飞数自然涌现 → 关掉 single-stage 路径的 inflight_scale
    # hack (那是给单 mb DAG 估 pp/2 个在飞用的, 这里会 double-count)。
    if float(getattr(opts, "inflight_scale", 1.0)) != 1.0:
        opts = _dc.replace(opts, inflight_scale=1.0)

    op = OpModel(cluster.nodes[0].gpu_specs, gpu_type=cluster.nodes[0].gpu_type)
    # W 跟 build_v2_pipeline_dag 默认一致 (None → min(nmb, max(2,pp))), 显式算供外推。
    win = getattr(opts, "pp_multistage_window", None)
    W = max(1, min(int(win) if win else max(2, pp), nmb))
    dag = build_v2_pipeline_dag(
        model, cluster, strategy, op, window=W,
        enable_memory_lifecycle=bool(getattr(opts, "enable_memory_lifecycle", False)),
        enable_fine_grained_offload=bool(getattr(opts, "enable_fine_grained_offload", False)),
        fine_grained_offload_min_size_bytes=float(
            getattr(opts, "fine_grained_offload_min_size_bytes", 100e6)
        ),
    )
    result = simulate_dag(dag, opts=opts, cluster=cluster)
    span_W = float(result.iter_time_p50)
    iter_t = _extrapolate_pipeline_iter(result, W, nmb)
    result.iter_time_p50 = iter_t
    result.iter_time_p95 = iter_t * 1.10
    result.breakdown["outer_loop_pp"] = float(pp)
    result.breakdown["outer_loop_nmb"] = float(nmb)
    result.breakdown["pp_multistage"] = 1.0
    result.breakdown["pp_multistage_window"] = float(W)
    result.breakdown["pp_multistage_span_W_ms"] = span_W * 1e3

    # **scaling 原子 (Phase 4)**: DAG 已含 pp stage × W mb → scale = nmb/W。
    scale = float(nmb) / float(W)
    if scale != 1.0:
        for e in result.timeline:
            e.extras["v2_nominal_flops_useful"] = e.flops_useful
            e.extras["v2_nominal_flops_hw"] = e.flops_hw
            e.extras["v2_nominal_mem_bytes"] = e.mem_bytes
            e.extras["v2_outer_scale"] = scale
            e.flops_useful *= scale
            e.flops_hw *= scale
            e.mem_bytes *= scale
        result.total_useful_flops *= scale
        result.total_hw_flops *= scale
        result.total_mem_bytes *= scale
        result.breakdown["v2_outer_flops_scale"] = scale

    if bool(getattr(opts, "enable_straggler_tax", True)):
        _apply_straggler_tax_v2(result, n_gpus=cluster.total_gpus)
    return result


def simulate_v2_pipelined(
    model,
    cluster,
    strategy,
    *,
    confidence: str = "medium",
    opts: V2RunOptions | None = None,
):
    """v2 端到端入口（pp ≥ 1）：build single-stage DAG + run + outer-loop 公式。

    pp=1 case 直接复用 simulate_v2（同 Phase B 路径）。pp>1 走 inner + outer：
    1. build stage 0 single-mb DAG (rank-symmetric 假设 stage 间结构同)
    2. simulate_dag 拿 inner 5 量（opts.enable_hbm_contention 时走 contention 路径）
    3. outer 公式套 iter_time

    Args:
        confidence: 便利参数；仅在 opts 为 None 时用于构造默认 V2RunOptions。
        opts: v2 运行选项（含 enable_hbm_contention）。传入则 inner DAG 按 opts
            路由 Phase B / Phase F，HBM contention 对 pp=1 与 pp>1 都生效。

    返回的 SimulationResult.iter_time 是 outer 算出的，但 timeline / breakdown
    / total_flops 等仍是 inner single-stage single-mb 数据（不展开 m×pp 个 mb-stage
    避免 timeline 炸图；dashboard 用 timeline 展示典型 mb，用 iter_time 算 MFU）。
    """
    from llmperf.core.compute_graph_v2 import build_v2_graph
    from llmperf.core.simulator_dag import simulate_v2 as _simulate_single

    if opts is None:
        opts = V2RunOptions(confidence=confidence)

    pp = max(strategy.pp, 1)
    nmb = max(strategy.num_microbatches * strategy.grad_accum_steps, 1)
    sched = strategy.pp_schedule.lower()

    # pp=1: 仍跑 single-mb DAG, 但要把 iter_time + flops/mem 按 nmb 放大
    # **D25 (2026-05) bug 修**: 之前 pp=1 直接 return inner_result, iter_time =
    # single_mb_time (只 1 个 mb), 但 nmb micro-batches 在 pp=1 下是 **串行跑**
    # (无 PP overlap), 真实 iter = nmb × single_mb_time。 同样 flops/mem 也要
    # scale 让 metrics 算 cluster total 正确。 之前没 scale → Atlas pp=1 nmb=4
    # 的 v2_outer_scale=1.0 (应该 4.0), iter_time 偏短 4×, MFU 6N 算出 > 100%
    # 物理不可能 (3.06e19 6N work / 1.04e19 cluster capacity = 294%)。
    if pp == 1:
        inner_result = _simulate_single(model, cluster, strategy, opts=opts)
        if nmb > 1:
            scale = float(nmb)
            # iter scale: nmb 个 mb 串行
            iter_t = inner_result.iter_time_p50 * nmb
            inner_result.iter_time_p50 = iter_t
            inner_result.iter_time_p95 = iter_t * 1.10
            # flops/mem scale (跟 pp>1 line 357 同逻辑, 让 metrics sum 拿 cluster total)
            for e in inner_result.timeline:
                e.extras["v2_nominal_flops_useful"] = e.flops_useful
                e.extras["v2_nominal_flops_hw"] = e.flops_hw
                e.extras["v2_nominal_mem_bytes"] = e.mem_bytes
                e.extras["v2_outer_scale"] = scale
                e.flops_useful *= scale
                e.flops_hw *= scale
                e.mem_bytes *= scale
            inner_result.total_useful_flops *= scale
            inner_result.total_hw_flops *= scale
            inner_result.total_mem_bytes *= scale
            inner_result.breakdown["outer_loop_nmb"] = float(nmb)
            inner_result.breakdown["outer_loop_pp"] = 1.0
            inner_result.breakdown["v2_outer_flops_scale"] = scale
        # **PPP (2026-05-29)**: cluster-level straggler tax (pp=1 路径)
        if bool(getattr(opts, "enable_straggler_tax", True)):
            _apply_straggler_tax_v2(inner_result, n_gpus=cluster.total_gpus)
        return inner_result

    # pp>1
    # **Phase 4 (2026-05, opt-in)**: pp≤8 + opts.enable_pp_multistage → 真实多 stage
    # pipeline 仿真 (build_v2_pipeline_dag 真跑); 任何失败 / pp>8 → fallback 闭式安全垫。
    if bool(getattr(opts, "enable_pp_multistage", False)) and pp <= 8:
        try:
            return _simulate_pp_multistage(
                model, cluster, strategy, opts=opts, pp=pp, nmb=nmb,
            )
        except Exception as e:  # noqa: BLE001 — 真跑失败一律退闭式 (不崩 dashboard)
            import logging
            logging.getLogger(__name__).warning(
                "pp_multistage 真跑失败 (%s: %s), fallback 闭式 bubble 公式",
                type(e).__name__, e,
            )

    # inner DAG + outer 闭式公式 (默认路径 / fallback)
    # **Phase F+ P1 重要修正**：用 middle stage (pp//2) 而不是 stage 0 作 inner
    # 代表。stage 0/last 有 "end-stage relief"（layer 数比中间 stage 少 1）+ 持
    # embed/lm_head 不均衡，跟代表 stage compute 量不一致 → 用 stage 0 算 inner
    # t_fwd 太短让 outer iter 系统性低估。
    # 中间 stage 含典型 layers_per_stage 个 transformer block (无 embed/lm_head)，
    # 更代表 steady state pipeline 时长。
    # 例：DSV3-Paper pp=16 num_layers=61 → middle stage 持 4 layer，stage 0 持
    # 3 layer + embed (边缘 relief)，t_fwd 差 ~30%
    representative_stage = max(0, pp // 2)
    from llmperf.models.op_model import OpModel
    op = OpModel(cluster.nodes[0].gpu_specs, gpu_type=cluster.nodes[0].gpu_type)
    inner_dag = build_v2_graph(
        model, cluster, strategy, op,
        stage_idx=representative_stage, mb_idx=0,
        enable_memory_lifecycle=bool(getattr(opts, "enable_memory_lifecycle", False)),
        enable_fine_grained_offload=bool(getattr(opts, "enable_fine_grained_offload", False)),
        fine_grained_offload_min_size_bytes=float(
            getattr(opts, "fine_grained_offload_min_size_bytes", 100e6)
        ),
    )
    # inner DAG 按 opts 路由：默认 run_dag；opts.enable_hbm_contention 时走
    # run_dag_with_contention，InnerMetrics 从 stretched timeline 抽量。
    inner_result = simulate_dag(inner_dag, opts=opts, cluster=cluster)
    # **VVVV 修 (2026-05-29)**：single-mb DAG 把 fwd/bwd 并发调度，full timeline
    # 直接测的 fwd/bwd span 互相污染（per-iteration grad-sync 撑大 fwd，且 ZeRO
    # stage 不同撑大程度不同 → 反转 zero3 应慢于 zero2）。单独仿真 fwd-only /
    # bwd-only 子图量「纯单方向」span 喂 from_simulation，去污染（ramp/cooldown/
    # pair_window 都用单方向 span，跨方向 overlap 仍由 hide factor 单独建模）。
    iso_fwd, iso_bwd = _isolated_phase_spans(inner_dag, opts=opts, cluster=cluster)
    inner_metrics = InnerMetrics.from_simulation(
        inner_result, t_fwd_iso=iso_fwd, t_bwd_iso=iso_bwd,
    )

    try:
        iter_t = outer_iter_time(pp, nmb, sched, inner_metrics)
    except (ValueError, NotImplementedError) as e:
        # schedule v2 不支持 / 退化 case → fallback 到 single mb iter × nmb（保守）
        iter_t = inner_metrics.single_mb_iter * nmb
        inner_result.breakdown["outer_loop_fallback_reason"] = str(e)  # type: ignore[assignment]

    # 把 outer iter 覆盖回 inner SimulationResult
    inner_result.iter_time_p50 = iter_t
    inner_result.iter_time_p95 = iter_t * 1.10
    inner_result.breakdown["outer_loop_pp"] = float(pp)
    inner_result.breakdown["outer_loop_nmb"] = float(nmb)
    inner_result.breakdown["inner_t_fwd_stage"] = inner_metrics.t_fwd_stage
    inner_result.breakdown["inner_t_bwd_stage"] = inner_metrics.t_bwd_stage
    inner_result.breakdown["inner_per_mb_step"] = inner_metrics.per_mb_step
    inner_result.breakdown["inner_t_pair_window"] = inner_metrics.t_pair_window

    # **B11 修正 (Phase F++)**：events 的 flops/mem 仍需 scale 让 metrics/mfu.py
    # 的 `sum(e.flops_useful for e in timeline)` 得到 cluster 级 total（v1 metrics
    # 路径硬编码 sum, 不读 total_useful_flops 字段, 不动 metrics 模块）。
    # **但** 把原 nominal 值存到 extras['v2_nominal_*'], 让 dashboard hover 显示
    # 真实 single-op nominal 而非 scaled 值 → 解决 misleading 数字问题。
    # 同步 scale totals 让 dashboard summary 一致。
    scale = float(pp * nmb)
    if scale > 1.0:
        for e in inner_result.timeline:
            # 存原 nominal 到 extras (dashboard hover 用)
            e.extras["v2_nominal_flops_useful"] = e.flops_useful
            e.extras["v2_nominal_flops_hw"] = e.flops_hw
            e.extras["v2_nominal_mem_bytes"] = e.mem_bytes
            e.extras["v2_outer_scale"] = scale
            # scale event 字段 (metrics 用 sum 算 cluster_total)
            e.flops_useful *= scale
            e.flops_hw *= scale
            e.mem_bytes *= scale
        # totals 同步 scale (dashboard summary read)
        inner_result.total_useful_flops *= scale
        inner_result.total_hw_flops *= scale
        inner_result.total_mem_bytes *= scale
        inner_result.breakdown["v2_outer_flops_scale"] = scale

    # **PPP (2026-05-29)**: cluster-level straggler tax (pp>1 路径)
    if bool(getattr(opts, "enable_straggler_tax", True)):
        _apply_straggler_tax_v2(inner_result, n_gpus=cluster.total_gpus)

    return inner_result


__all__ = [
    "InnerMetrics",
    "outer_iter_time",
    "simulate_v2_pipelined",
    "SupportedSchedule",
]
