"""仿真结果 schema —— v1/v2 共享（从 `core/simulator.py` 抽离）。

`TimelineEntry` + `SimulationResult` 原本定义在 v1 `core/simulator.py`，却被 v2 核心
（`simulator_dag.py` / `outer_schedule.py`）与 metrics（`mfu.py` / `bottleneck.py`）import。
为让 v2 成为唯一仿真路径、并最终物理删除 v1 `Simulator`，把这两个 dataclass 抽到独立模块：

- 纯 stdlib + 基础类型，不依赖 simulator 内部任何符号（`Simulator` / `_OVERLAP` / helper），
  因此无循环 import 风险。
- v1 `simulator.py` 反向从本模块 import 这两个类（Phase 1 期间 v1 代码仍可运行）。
- v2 核心 / metrics / dashboard / tests 也都从这里 import schema，不再触碰 `core.simulator`。
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class TimelineEntry:
    name: str
    phase: str
    op_class: str
    node_type: str
    stream: str
    start: float
    end: float
    flops_useful: float
    flops_hw: float
    mem_bytes: float
    extras: dict = field(default_factory=dict)


@dataclass
class SimulationResult:
    iter_time_p50: float
    iter_time_p95: float
    timeline: list[TimelineEntry]
    breakdown: dict[str, float]  # phase → seconds
    bottleneck_class: str         # compute_tc / compute_vec / comm_intra / comm_inter / bubble
    total_useful_flops: float
    total_hw_flops: float
    total_mem_bytes: float
    total_comm_time: float
    bubble_time: float
    confidence: str
    # Phase F+ Stage 1+2:contention 路径(opts.enable_hbm_contention=True)输出
    # event-driven slice 推进的 per-resource utilization 时序。每元素 =
    # (t_start, t_end, {resource_name: utilization_0_to_1})。非 contention 路径
    # 留空 list(向后兼容,v1 path 不写)。dashboard timeline 可读取画 utilization
    # 时序 row(cube/vector/HBM/PCIe/tier_link 等)。
    utilization_history: list = field(default_factory=list)

    # **VV 修 (2026-05-27)**: HBM 容量利用率时序 (= occupied bytes per time slice)。
    # 事件驱动: simulator main loop 在每个节点 activate / deactivate 时累加显存
    # delta (fwd activation +/-, bwd 释放 -, offload h2d/d2h +/-, comm buffer +/-,
    # recompute 短临时 +/-)。 每元素 = (t_start, t_end, occupied_bytes)。
    # dashboard timeline 取 occupied / hbm_capacity = 占用比例 (0..1), 加新
    # `util_hbm_capacity` lane (顶部第一行 heatmap)。
    memory_occupancy_history: list = field(default_factory=list)
    # **DDD 修 (2026-05-27)**: Host (CPU) 内存累加时序 (offload activations).
    # d2h (GPU→host) deactivate +per_layer (host 累加),
    # h2d (host→GPU) activate -per_layer (host 释放)。
    # 每元素 = (t_start, t_end, host_delta_bytes), dashboard timeline 加
    # `util_host_mem` lane (host_total = 192 GB per GPU 默认)。
    host_memory_history: list = field(default_factory=list)

    # **VVV 修 (2026-05-28)**: 每 segment 的 GPU tensor 类型分布 (跟
    # memory_occupancy_history 同长度且 1-1 对应)。 每元素 = dict[label, bytes],
    # label 用 obj_id prefix 分组 (act_* (fwd-persist) / param_* (ZeRO-3 AG) /
    # grad_act_* / grad_* (param-grad) / 其它), dashboard tooltip 显示 top 3
    # 让用户 hover 任何时刻都能看到累积哪类 tensor 占大头。 lifecycle 关时空 list。
    memory_occupancy_breakdown: list = field(default_factory=list)

    # **Phase 7 C(b) (2026-05)**: 真实多 stage 仿真 (enable_pp_multistage, ≥2 die) 的
    # **每 die 显存时序**。 dict[stage_idx] → list of (t, gpu_bytes, host_bytes) 点采样
    # (在每个 op activate/deactivate 时刻各 die 各记一笔); 每个 PP stage (die) 一条独立
    # 曲线。 dashboard PP 视图按 die 选择, step-plot 该 die 的 HBM/host DDR 占用随时间
    # 变化。 非多 stage 路径留空 dict (单 die 走 memory_occupancy_history)。
    per_die_memory_history: dict = field(default_factory=dict)

    @property
    def iter_time(self) -> float:
        """Back-compat: returns p50."""
        return self.iter_time_p50


__all__ = ["TimelineEntry", "SimulationResult"]
