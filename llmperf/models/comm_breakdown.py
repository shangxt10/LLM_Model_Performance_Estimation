"""Per-iteration 通信分解 (Communication Breakdown).

提取 simulator 跑完之后的 timeline 里所有 comm 事件，按多维度（op /
parallelism dim / topology tier / phase）聚合 + 给出 per-call 明细，
配合 dashboards/comm_breakdown.py 做"训练一个 iter 通信花在哪了"的可视化。

为什么从 timeline 提取而不是直接走 compute_graph：
  - 已经 run 过 simulator，timeline 里有真实 start/end（含 overlap 调度）
  - extras 里有 algorithm / resolved_scope / nominal_dur / exposed_dur 等
    simulator 算好的 enriched 字段（compute_graph 阶段没有）
  - 时间轴 Gantt 必须基于 timeline 数据
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from llmperf.configs.cluster_configs import ClusterConfig
from llmperf.configs.model_configs import ModelConfig
from llmperf.configs.parallel_configs import ParallelStrategy

# ─────────────────────────── data model ───────────────────────────


@dataclass
class CommCallRecord:
    """单次 collective 调用的全量信息（一行明细表）。"""

    name: str                        # e.g. "mb2/stage4/L3/attn_tp_allreduce"
    op: str                          # "allreduce" / "allgather" / "reducescatter" / "alltoall" / "p2p"
    dim: str                         # "tp" / "dp" / "ep" / "pp" / "hsdp" / "unknown"
    scope: str                       # 实际选中的 tier name
    requested_scope: str | None      # node 上声明的 scope（None = auto）

    bytes_per_rank: float            # 单 rank 发送 / 接收的 message 大小
    n_ranks: int                     # collective 组大小
    rank_group_example: list[int]    # 示例组的 rank 列表（最多 8 个，多则省略）
    n_groups: int                    # 集群里同类 collective 一共有多少组

    duration: float                  # exposed wall-clock from timeline
    nominal_duration: float          # 不考虑 overlap 的"裸 collective" 时长
    overlap_factor: float            # 0..1: 被 compute 覆盖的比例（simulator 已算）

    start: float                     # iter 内相对时间 (s)
    end: float                       # iter 内相对时间 (s)

    algorithm: str                   # "ring" / "rhd" / "dbt" / "nvls" / "hierarchical"
    phase: str                       # "fwd" / "bwd" / "optim" / "embed" / "lm_head" / "recompute"

    layer_idx: int | None            # 从 name 反解
    mb_idx: int | None
    stage_idx: int | None


@dataclass
class CommCategoryStats:
    """按某一维度（op / dim / scope / phase）聚合后的小结。"""

    bytes: float = 0.0              # Σ bytes_per_rank（不乘 n_ranks，这是单 rank 视角）
    time: float = 0.0               # Σ duration（exposed）
    nominal_time: float = 0.0       # Σ nominal_duration（unoverlapped）
    calls: int = 0
    achieved_bw: float = 0.0        # bytes / nominal_time（"算法带宽"）
    peak_bw: float | None = None    # 仅 by_scope 有意义（该 tier 的物理带宽）
    bw_util: float | None = None    # achieved / peak


@dataclass
class CommBreakdown:
    """整 iter 通信分解的顶层结果。"""

    iter_time: float
    total_comm_time: float          # Σ duration（exposed），多 stream 不去重
    nominal_comm_time: float        # Σ nominal_duration（如果完全不 overlap 的总和）
    exposed_comm_time: float        # 严格关键路径上未被任何 compute 覆盖的 comm 时长
    total_bytes: float              # Σ bytes_per_rank × n_ranks

    by_op: dict[str, CommCategoryStats] = field(default_factory=dict)
    by_dim: dict[str, CommCategoryStats] = field(default_factory=dict)
    by_scope: dict[str, CommCategoryStats] = field(default_factory=dict)
    by_phase: dict[str, CommCategoryStats] = field(default_factory=dict)

    calls: list[CommCallRecord] = field(default_factory=list)

    # 元信息：tier 物理带宽（用于 by_scope 的利用率列）
    tier_peak_bw: dict[str, float] = field(default_factory=dict)
    total_ranks: int = 0
    # CommModel 算的 bytes 视角：'algorithm bandwidth' 是 bytes_per_rank / time
    # 但每个算法 effective_bw = bytes_per_rank / time × tier_factor 不同
    # 为简化，by_scope 的 peak_bw 直接用 tier.bandwidth（per-die）


# ─────────────────────── rank group derivation ───────────────────────


def _compute_rank_group(
    dim: str,
    n_ranks: int,
    strategy: ParallelStrategy,
    *,
    stage_idx: int = 0,
) -> tuple[list[int], int]:
    """根据 (dim, n_ranks, strategy) 推算一个示例 rank 组 + 总组数。

    Rank 编排约定（与 PyTorch DDP / Megatron 一致）：
      rank = pp_idx × (dp × tp) + dp_idx × tp + tp_idx
    （即 TP 最内层 contiguous，然后 DP，最外层 PP）

    对应 collective 组：
      - TP 组：固定 (pp_idx, dp_idx)，tp_idx 走完 → 连续 tp 个 rank
      - DP 组：固定 (pp_idx, tp_idx)，dp_idx 走完 → stride=tp，跨 dp 个 rank
      - EP 组：DP 的子集，逻辑同 DP（n_ranks=ep ≤ dp）
      - PP 组：固定 (dp_idx, tp_idx)，pp_idx 走完 → stride=dp×tp，2 个 rank（相邻 stage）
      - HSDP 组：DP 的子组，stride=tp，size=hsdp_group_size

    返回 (示例组的 rank 列表, 总组数)。
    """
    tp = max(strategy.tp, 1)
    dp = max(strategy.attn_dp, 1)
    pp = max(strategy.pp, 1)
    total = tp * dp * pp

    if dim == "tp":
        # ranks 0..tp-1 形成一个 TP 组
        ex = list(range(min(n_ranks, tp)))
        n_groups = total // max(n_ranks, 1)
        return ex, n_groups
    if dim in ("dp", "hsdp"):
        # 一个 DP/HSDP 组：固定 tp_idx=0, pp_idx=0，dp_idx 走 n_ranks 步
        ex = [i * tp for i in range(min(n_ranks, dp))]
        n_groups = total // max(n_ranks, 1)
        return ex, n_groups
    if dim == "ep":
        # EP 组同 DP 组的子集（EP shard DP）
        ex = [i * tp for i in range(min(n_ranks, dp))]
        n_groups = total // max(n_ranks, 1)
        return ex, n_groups
    if dim == "pp":
        # PP P2P：相邻两个 stage 的对应 rank。给一个示例 (stage 0 ↔ stage 1, rank 0)
        ex = [stage_idx * dp * tp, (stage_idx + 1) * dp * tp]
        # 一对 PP P2P 在每个 (dp, tp) 位置发生 → dp×tp 对，每对 2 ranks
        n_groups = dp * tp
        return ex, n_groups
    # 未知 dim：保守返回 first n_ranks
    return list(range(min(n_ranks, total))), max(1, total // max(n_ranks, 1))


def _parse_layer_idx(name: str) -> int | None:
    """从事件名抽 layer idx，e.g. "mb2/stage4/L3/attn_tp_allreduce" → 3。"""
    m = re.search(r"/L(\d+)/", name)
    if m:
        return int(m.group(1))
    m = re.match(r"L(\d+)/", name)
    if m:
        return int(m.group(1))
    return None


def _parse_mb_stage(name: str) -> tuple[int | None, int | None]:
    """从事件名抽 (mb_idx, stage_idx)。

    v2 node_id 形如 ``mb{mb}/s{stage}/n{seq}/{op}``（compute_graph_v2 编码）；
    v1 offload 事件形如 ``mb{mb}/stage{stage}/...``。两种都兼容。
    extras 缺 mb_idx/stage_idx 时（v2 常规 comm 不写）从名字回填，避免明细表列空。
    """
    mb = stage = None
    m = re.search(r"(?:^|/)mb(\d+)(?:/|$)", name)
    if m:
        mb = int(m.group(1))
    m = re.search(r"/s(?:tage)?(\d+)(?:/|$)", name)
    if m:
        stage = int(m.group(1))
    return mb, stage


# ─────────────────────── exposed-time scanline ───────────────────────


def _merge_intervals(
    intervals: list[tuple[float, float]],
) -> list[list[float]]:
    """把区间合并成 disjoint set（升序）。"""
    merged: list[list[float]] = []
    for s, e in sorted(intervals):
        if merged and s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return merged


def _exposed_for_interval(
    cs: float, ce: float, merged_compute: list[list[float]],
) -> float:
    """单个 comm 区间 [cs, ce] 未被（已合并的）compute 覆盖的时长。"""
    if ce <= cs:
        return 0.0
    remaining = ce - cs
    for ms, me in merged_compute:
        if me <= cs:
            continue
        if ms >= ce:
            break
        overlap = min(ce, me) - max(cs, ms)
        if overlap > 0:
            remaining -= overlap
    return max(0.0, remaining)


def _compute_exposed_comm_time(
    comm_intervals: list[tuple[float, float]],
    compute_intervals: list[tuple[float, float]],
) -> float:
    """严格关键路径上未被 compute 覆盖的 comm 时长 = Σ_comm - overlap(comm, compute).

    简化做法：
      1. 把所有 compute 区间合并成 disjoint set
      2. 对每个 comm 区间，减去与 compute 区间的交集
      3. 累加余下部分
    O((m+n) log(m+n))，对几千条 timeline 足够快。

    注：跟 v1/v2 无关（纯 interval 几何）；多 stream 并发的 comm 各自独立累加
    （不去重），与 total_comm_time 口径一致。
    """
    if not comm_intervals:
        return 0.0
    merged = _merge_intervals(compute_intervals)
    return sum(
        _exposed_for_interval(cs, ce, merged) for cs, ce in comm_intervals
    )


# ─────────────────────── main entry ───────────────────────


def _resolve_tier_peak_bw(cluster: ClusterConfig) -> dict[str, float]:
    """{tier_name: per-die bandwidth (B/s)} —— 给 by_scope 算利用率用。"""
    out: dict[str, float] = {}
    for t in cluster.tiers():
        out[t.name] = float(t.bandwidth)
    return out


def estimate(
    model: ModelConfig,
    cluster: ClusterConfig,
    strategy: ParallelStrategy,
) -> CommBreakdown:
    """主入口：跑 v2 DAG simulator → 从 result.timeline 提取并聚合 comm。

    返回 `CommBreakdown`，包含 by_op / by_dim / by_scope / by_phase 4 维聚合
    + per-call 明细 + 顶层 total / exposed metrics。

    **W2 (2026-05-29) v2 迁移**：原走已移除的 v1 hide-ratio 模型（绕过 simulator_version
    路由）。现统一走 `simulate_v2_pipelined`，per-comm 派生值按 v2 仿真结果重算：
    - `nominal_duration` ← extras["v2_nominal_duration"]（plain run_dag + contention
      路径都写）；回退 v1 `nominal_dur`，再回退 wall-clock span。
    - `overlap_factor` ← 1 − exposed/span，exposed = 该 comm 区间未被 compute 覆盖
      的部分（几何，跟顶层 exposed_comm_time 同口径）。v2 无 per-comm hide-ratio 标量。
    - `scope` ← extras["v2_resolved_scope"]（compute_graph_v2 写）回退 v1 `resolved_scope`
      回退 requested scope。
    - `achieved_bw`/`bw_util` 在 `_group_by` 里由 bytes/Σnominal 派生，无需改。
    顶层 `exposed_comm_time` 仍由 interval 几何算（版本无关）。
    """
    # Lazy imports to avoid pulling cli at module load time
    from llmperf.core.outer_schedule import simulate_v2_pipelined
    from llmperf.core.strategy_validator import validate_strategy

    val = validate_strategy(model, cluster, strategy)
    if not val.legal:
        raise ValueError(
            "Strategy invalid:\n  " + "\n  ".join(val.reasons)
        )
    result = simulate_v2_pipelined(
        model, cluster, strategy, confidence=val.confidence,
    )

    iter_time = float(result.iter_time_p50)
    tier_peak = _resolve_tier_peak_bw(cluster)
    total_ranks = cluster.total_dies

    # 第 1 趟：分离 comm / compute 区间（overlap_factor 需先有全部 compute 区间）
    comm_events = []
    comm_intervals: list[tuple[float, float]] = []
    compute_intervals: list[tuple[float, float]] = []
    for e in result.timeline:
        if e.node_type == "comm":
            comm_intervals.append((float(e.start), float(e.end)))
            comm_events.append(e)
        elif e.node_type == "compute":
            compute_intervals.append((float(e.start), float(e.end)))

    merged_compute = _merge_intervals(compute_intervals)

    # 第 2 趟：构造 per-call 明细（per-comm exposed 用预合并的 compute 区间）
    calls: list[CommCallRecord] = []
    for e in comm_events:
        extras = e.extras or {}
        dim = extras.get("dim", "unknown")
        requested_scope = extras.get("scope")
        # v2: 优先 v2_resolved_scope（compute_graph_v2 重算）, 回退 v1 resolved_scope
        resolved_scope = (
            extras.get("v2_resolved_scope")
            or extras.get("resolved_scope")
            or requested_scope
            or "unknown"
        )
        algorithm = extras.get("algorithm", "unknown")
        n_ranks = int(extras.get("n_ranks", 1) or 1)
        span = float(e.end - e.start)
        # nominal：v2 (plain + contention) 都写 v2_nominal_duration；回退 v1 nominal_dur
        nominal_dur = float(
            extras.get("v2_nominal_duration")
            or extras.get("nominal_dur")
            or span
        )
        # bytes_per_rank：用 comm 的 message size。**注意 v2 把 e.mem_bytes ×(pp·nmb)**
        # 给 metrics sum 用（outer_schedule scale），故必须读未缩放源：v1 nominal_bytes
        # → v2 v2_nominal_mem_bytes（scale 前原值）→ 最后才回退 e.mem_bytes（仅 scale=1
        # 时正确）。否则 achieved_bw / bw_util 会被放大 ~256×。
        nb = extras.get("nominal_bytes")
        if nb is None:
            nb = extras.get("v2_nominal_mem_bytes")
        if nb is None:
            nb = e.mem_bytes
        nominal_bytes = float(nb)
        # per-comm exposed（几何）→ overlap_factor = 被 compute 覆盖的比例 ∈ [0,1]
        exposed = _exposed_for_interval(
            float(e.start), float(e.end), merged_compute,
        )
        overlap_factor = (1.0 - exposed / span) if span > 0 else 0.0
        overlap_factor = max(0.0, min(1.0, overlap_factor))
        # mb/stage：v2 常规 comm extras 不写, 从 node_id 回填（回退 extras）
        name_mb, name_stage = _parse_mb_stage(e.name)
        mb_idx = extras.get("mb_idx", name_mb)
        stage_idx = extras.get("stage_idx", name_stage)

        example, n_groups = _compute_rank_group(
            dim, n_ranks, strategy, stage_idx=int(stage_idx or 0),
        )

        calls.append(CommCallRecord(
            name=e.name,
            op=e.op_class,
            dim=str(dim),
            scope=str(resolved_scope),
            requested_scope=requested_scope if isinstance(requested_scope, str) else None,
            bytes_per_rank=float(nominal_bytes),
            n_ranks=n_ranks,
            rank_group_example=example,
            n_groups=n_groups,
            duration=span,
            nominal_duration=nominal_dur,
            overlap_factor=overlap_factor,
            start=float(e.start),
            end=float(e.end),
            algorithm=str(algorithm),
            phase=str(e.phase),
            layer_idx=_parse_layer_idx(e.name),
            mb_idx=int(mb_idx) if mb_idx is not None else None,
            stage_idx=int(stage_idx) if stage_idx is not None else None,
        ))

    # ── 顶层聚合 ──
    total_comm_time = sum(c.duration for c in calls)
    nominal_comm_time = sum(c.nominal_duration for c in calls)
    total_bytes = sum(c.bytes_per_rank * c.n_ranks for c in calls)
    exposed_comm_time = _compute_exposed_comm_time(comm_intervals, compute_intervals)

    # ── group-by 聚合 ──
    def _group_by(key_fn) -> dict[str, CommCategoryStats]:
        bucket: dict[str, CommCategoryStats] = {}
        for c in calls:
            k = key_fn(c)
            s = bucket.setdefault(k, CommCategoryStats())
            s.bytes += c.bytes_per_rank
            s.time += c.duration
            s.nominal_time += c.nominal_duration
            s.calls += 1
        for k, s in bucket.items():
            if s.nominal_time > 0:
                s.achieved_bw = s.bytes / s.nominal_time
        return bucket

    by_op = _group_by(lambda c: c.op)
    by_dim = _group_by(lambda c: c.dim)
    by_scope = _group_by(lambda c: c.scope)
    by_phase = _group_by(lambda c: c.phase)

    # by_scope 加 peak / util
    for tier_name, stats in by_scope.items():
        peak = tier_peak.get(tier_name)
        stats.peak_bw = peak
        if peak and peak > 0 and stats.achieved_bw > 0:
            stats.bw_util = stats.achieved_bw / peak

    return CommBreakdown(
        iter_time=iter_time,
        total_comm_time=total_comm_time,
        nominal_comm_time=nominal_comm_time,
        exposed_comm_time=exposed_comm_time,
        total_bytes=total_bytes,
        by_op=by_op,
        by_dim=by_dim,
        by_scope=by_scope,
        by_phase=by_phase,
        calls=calls,
        tier_peak_bw=tier_peak,
        total_ranks=total_ranks,
    )


def format_rank_group_example(ranks: list[int], max_show: int = 6) -> str:
    """把 rank 列表格式化成 'ranks 0..7' / 'ranks {0, +8, ..., 24}' 等可读串。"""
    if not ranks:
        return "—"
    if len(ranks) == 1:
        return f"ranks {ranks[0]}"
    # 连续 → 用 'ranks A..B' 格式
    if ranks == list(range(ranks[0], ranks[0] + len(ranks))):
        return f"ranks {ranks[0]}..{ranks[-1]}"
    # 等差（步长 > 1，否则上面 contiguous 分支已捕获）→ '{start, +step, ..., end}'
    if (
        len(ranks) >= 3
        and len(set(ranks[i + 1] - ranks[i] for i in range(len(ranks) - 1))) == 1
    ):
        step = ranks[1] - ranks[0]
        return f"ranks {{{ranks[0]}, +{step}, ..., {ranks[-1]}}}"
    # 短列表 → 逗号
    if len(ranks) <= max_show:
        return "ranks " + ", ".join(str(r) for r in ranks)
    head = ", ".join(str(r) for r in ranks[:max_show])
    return f"ranks {head}, ... ({len(ranks)} total)"
