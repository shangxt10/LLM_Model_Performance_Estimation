"""DAG v2 共享资源池 + utilization 历史记录（Phase F）。

设计依据：plan §2b + doc/roadmap/dag_v2_outer_loop.md。

**资源分类**：
- **独占** (cube / vector / flash_attn / host_dispatch / copy)：per (rank, kind)
  一条 stream，由 simulator_dag 的 stream_avail 时间戳管理
- **共享** (HBM / PCIe / NIC / tier_link)：per-rank 或 per-node 容量池，多个
  active node 按 demand-proportional fair share 分配

**Phase F MVP 范围**：
- HBM contention（最关键 —— vector + cube 同跑物理 BW 减半）
- 其它 (PCIe / NIC / tier_link) 后续 batch 加（plan §10 §13b 列了路径）

**fair share 算法**：
- max-min fair：peak / N_active_users（简单，对 demand 不敏感）
- demand-proportional：peak × demand[node] / Σ demand（更精确，匹配 NIC/HBM 仲裁）

Phase F MVP 用 max-min（更稳）；Phase F 末校准时可切 demand-proportional。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Literal


SharedResource = Literal["hbm", "pcie", "nic", "tier_link"]
ResourceLevel = Literal["per_rank", "per_node", "per_tier"]


class FairShareMode(Enum):
    """fair share 算法选择。"""
    MAX_MIN = "max_min"                # peak / N_active
    DEMAND_PROPORTIONAL = "demand_prop" # peak × demand / Σ demand


@dataclass
class ResourcePool:
    """单个共享资源池（HBM / PCIe / NIC / tier_link 之一）。

    Args:
        name: 资源名 (e.g. "hbm", "pcie", "nic", "tier_link:inter_superpod_8192")
        capacity: 资源容量（bytes/s 单位）；per_rank 资源是单 rank 容量。
            **用途**: drain / fair_share 计算 (内部物理 effective 上限)
        level: 资源归属粒度 (per_rank / per_node / per_tier)
        display_capacity: **D24 (2026-05)** 给 record_utilization 用的分母,
            默认 = capacity (drain 同口径)。 tier_link pool 可设为 nominal_bandwidth
            (而 capacity = effective_bw) 让 dashboard tier lane 跟 tooltip 用同
            marketing peak, 用户看到 spec 上的数。
            若 None → fallback 到 capacity。
    """
    name: str
    capacity: float
    level: ResourceLevel
    display_capacity: float | None = None

    def fair_share(
        self,
        active_demands: dict[str, float],
        mode: FairShareMode = FairShareMode.MAX_MIN,
        cap_by_demand: bool = False,
    ) -> dict[str, float]:
        """给定当前 active node demand → 分配 bandwidth。

        Args:
            active_demands: node_id → demand (单位 = capacity 同; rate (bytes/s)
                if cap_by_demand else bytes-volume), 0 demand 的 node 不参与
            mode: max_min 或 demand_prop
            cap_by_demand: **P 修 (2026-05)** 真 max-min 算法 cap by demand。
                False (default): 旧行为 `cap / len(users)` 平分 (不论 demand)。
                True: 真 max-min — demand <= fair_per 的 satisfy 拿 own demand,
                    剩余 cap 重分给 unsatisfied user 迭代。 demand 必须是 rate
                    (跟 capacity 同单位 bytes/s) 否则数学不对。
                用途: HBM/PCIe 用 True (修 "2 个 200 GB/s comm + 4 TB/s HBM
                不该 stretch" bug); tier_link 用 False (保旧 calibration)。
        Returns:
            node_id → allocated_bandwidth (bytes/s)
        """
        users = {nid: d for nid, d in active_demands.items() if d > 0}
        if not users:
            return {}

        if mode == FairShareMode.MAX_MIN:
            if not cap_by_demand:
                per_user = self.capacity / len(users)
                return {nid: per_user for nid in users}
            # 真 max-min cap by demand (P 修 2026-05)
            # 例: 2 user demand 各 200 GB/s + cap 4 TB/s → fair=2 TB/s, both
            #   satisfy (200 << 2000), 各拿 200, 不 stretch ✓
            # 例: 2 user demand 各 cap → fair=cap/2, none satisfy, 各拿 cap/2
            #   stretch 2× ✓ (跟旧 cap/N 等价 in heavy-demand case)
            allocated: dict[str, float] = {}
            remaining_users = dict(users)
            remaining_cap = float(self.capacity)
            while remaining_users and remaining_cap > 0:
                n = len(remaining_users)
                fair_per = remaining_cap / n
                satisfied_ids = [
                    nid for nid, d in remaining_users.items() if d <= fair_per
                ]
                if not satisfied_ids:
                    # 没人 satisfy → 全部拿 fair_per (= 剩余 cap 平分)
                    for nid in remaining_users:
                        allocated[nid] = fair_per
                    break
                for nid in satisfied_ids:
                    d = remaining_users[nid]
                    allocated[nid] = d
                    remaining_cap -= d
                    del remaining_users[nid]
            return allocated

        # demand_proportional
        total_demand = sum(users.values())
        if total_demand <= 0:
            per_user = self.capacity / len(users)
            return {nid: per_user for nid in users}
        return {
            nid: self.capacity * d / total_demand
            for nid, d in users.items()
        }


@dataclass
class ResourceManager:
    """所有 active node 跨多个共享资源池的 fair share 管理器。

    使用：
    ```python
    rm = ResourceManager.from_cluster(cluster)
    rm.activate("node_42", {"hbm": 1.5e9})   # node 启动，demand 1.5 GB on HBM
    share = rm.compute_shares()               # 当前 slice 所有 active node 各资源分配
    rm.advance("node_42", "hbm", consumed)    # node 消耗 work
    rm.deactivate("node_42")                  # node done
    ```

    每个 active node 维护 remaining_work[resource_name] dict。每次 slice 重算
    share，按时间步进 consume。
    """
    pools: dict[str, ResourcePool] = field(default_factory=dict)
    # active node 当前 remaining work：node_id → {resource_name → bytes_remaining}
    active: dict[str, dict[str, float]] = field(default_factory=dict)
    # **A6 hot fix (2026-05)**: 存初始 demand 让 is_done 用相对阈值
    # (跟 _time_to_drain 的 `rem <= init * 1e-9` 保持一致, 避免数值 residue
    # 让 drain 完但 is_done 永 False → dt=0 死锁)。activate 时 snapshot, deactivate
    # 时清理。
    initial_demand: dict[str, dict[str, float]] = field(default_factory=dict)
    # utilization history（给前端用）：list of (t_start, t_end, {resource → utilization 0-1})
    history: list[tuple[float, float, dict[str, float]]] = field(default_factory=list)
    mode: FairShareMode = FairShareMode.MAX_MIN
    # **B 三修(2026-05)**: util-only pool names (cube/vector/fa 算力逻辑池) — 它们
    # 的 demand 仅供 `record_utilization` 画利用率, **不参与** `is_done` /
    # `_time_to_drain`(由 simulator_dag stream_avail + t_excl_done 独占管)。
    # 默认空 set 保留旧 API 行为不变。
    util_only_pools: frozenset[str] = field(default_factory=frozenset)
    # **B 三修(2026-05) 微调**: 旁路 util demand (不参与 drain / fair share / is_done,
    # 仅在 record_utilization 时累加进对应 pool 的 utilization)。用途: 让 HBM/PCIe
    # 等物理共享池在 dashboard timeline 反映 **所有 op** 的占用率, 而不仅 memory-bound
    # op (后者通过 `active` 走 drain 路径)。compute-bound op (cube/FA) 走旁路加入
    # bytes/dur 作为 HBM util 贡献, 不影响 fair-share 数值。
    # node_id → {pool_name → demand}, 单位与 pool.capacity 同(bytes/s for HBM/PCIe)
    util_extra: dict[str, dict[str, float]] = field(default_factory=dict)
    # **P 修 (2026-05)**: per-resource bytes_remaining (drain tracking, 单位 = bytes)。
    # 跟 `active` (单位 = rate bytes/s for HBM/PCIe; bytes-volume for tier_link)
    # 分开存。 区分用途:
    #   - `active`: 给 `compute_shares` 算 fair share (HBM/PCIe rate 走 cap_by_demand)
    #   - `bytes_remaining`: 给 `_time_to_drain` + `is_done` 算 drain 进度
    # 旧 mock test 不注入 bytes_remaining → active 即 drain remaining (bytes-volume),
    # 走旧 cap/N fair share, 行为不变。 simulator path 注入 bytes_remaining 让
    # HBM/PCIe 走 rate demand + cap_by_demand 修 "low-rate comm 不该 stretch" bug。
    bytes_remaining: dict[str, dict[str, float]] = field(default_factory=dict)

    @classmethod
    def from_cluster(cls, cluster, mode: FairShareMode = FairShareMode.MAX_MIN) -> ResourceManager:
        """构造 cluster 全部共享资源池。

        Phase F+ Stage 3 范围(B 三修):
        - **物理共享资源** (HBM / PCIe / 全 tier_link): 真正决定 drain 时间, 参与
          `_time_to_drain` 计算
        - **算力逻辑池** (cube / vector / fa): 不参与 drain (simulator_dag
          `_time_to_drain` skip), 仅用于 `record_utilization` 给 dashboard
          画 Cube/Vector/FA 算力利用率 Heatmap 行
        - **全 tier_link** (不止 outermost): 遍历 `cluster.tiers()` 除 intra_package
        """
        pools: dict[str, ResourcePool] = {}
        spec = cluster.nodes[0].gpu_specs
        # ── 物理共享: HBM / PCIe ──
        pools["hbm"] = ResourcePool(
            name="hbm", capacity=spec.memory_bandwidth, level="per_rank",
        )
        pools["pcie"] = ResourcePool(
            name="pcie", capacity=spec.pcie_bandwidth, level="per_rank",
        )
        # ── 算力逻辑池: cube / vector / fa (per-rank, capacity = FLOPS/s) ──
        # 仅供 record_utilization 给 dashboard 显示算力利用率, 不参与 drain
        # (_time_to_drain skip 这 3 个 key, 否则会被算力 demand cap drain 时间)。
        # capacity 与 op_model 的 peak FLOPS 同口径:
        #   cube  = fp16_tflops (per die)
        #   vector = bf16_vector_tflops_effective (per die, 默认 2× fp32_tflops)
        #   fa    = fp16_tflops × 0.5 (FA warpgroup 半速近似;无显式 GPUSpec 字段)
        cube_peak = spec.fp16_tflops * 1e12
        vector_peak = spec.bf16_vector_tflops_effective * 1e12
        fa_peak = cube_peak * 0.5
        pools["cube"]   = ResourcePool(
            name="cube",   capacity=cube_peak,   level="per_rank",
        )
        pools["vector"] = ResourcePool(
            name="vector", capacity=vector_peak, level="per_rank",
        )
        pools["fa"]     = ResourcePool(
            name="fa",     capacity=fa_peak,     level="per_rank",
        )
        # ── 全 tier_link: 遍历所有 tier 除 intra_package(SoC 内已建模)──
        # B 三修(Stage 3): 原只取 outermost(`tiers[-1]`),现接通全 tier。
        # capacity 用 effective_bandwidth(含 bw_utilization),与 comm_model
        # `_bw_term` 的 `link.beta` 同口径 —— 单 user 无 contention 时 drain
        # 时间与 comm_model.estimate 对齐, 避免 nominal/effective 双重折扣。
        # 注: inner tier(intra_node/switch_64/superpod_*) 在 Stage 3 hier comm
        # 多 key tier_bytes 落地前会全程 0% util(因为 compute_graph_v2 hier comm
        # 仅填 outermost), dashboard `_build_lane_order` 会 filter 跳过空 lane。
        # **D17 (2026-05)**: capacity 改 per-link `effective_bandwidth` (而非
        # aggregate `× domain_size / 2`)。 理由: 跟 op_utilization tooltip 的
        # `bus 利用率 = algo_bw / tier.effective_bandwidth` 同口径。 之前
        # aggregate cap 让单 op util = bytes/dur / aggregate_cap ≈ 0.04% 跟
        # tooltip 77% 相差 1000×, 用户在 timeline lane 看不到任何带宽使用。
        # Tradeoff: 多 op 在不同 domain 真并行 (不实际抢链路) 时 util 会被加
        # 起来 > 100% capped to 1.0 (略悲观), 但单 op 数值跟 tooltip 一致。
        for tier in cluster.tiers():
            if tier.name == "intra_package":   # SoC 内,die 间已直连
                continue
            pools[f"tier_link:{tier.name}"] = ResourcePool(
                name=f"tier_link:{tier.name}",
                capacity=tier.effective_bandwidth,
                level="per_tier",
                # **D24 (2026-05)**: display_capacity = tier.bandwidth (nominal)
                # 让 record_utilization 用 marketing peak 当分母, 跟 dashboard
                # tooltip 同口径 (用户看 spec 上的数, 不是 effective 内部值)。
                display_capacity=tier.bandwidth,
            )
        return cls(
            pools=pools,
            mode=mode,
            util_only_pools=frozenset({"cube", "vector", "fa"}),
        )

    def activate(
        self,
        node_id: str,
        demand: dict[str, float],
        bytes_remaining: dict[str, float] | None = None,
    ) -> None:
        """node 进 active set，记录每个共享资源的 remaining work。

        Args:
            node_id: 唯一 ID
            demand: fair_share 算法用的 demand dict。 单位由 caller 决定:
                - 旧 mock test / tier_link / cube/vector/fa: bytes-volume
                  (= nominal_dur × cap), drain 跟 fair share 共用此 dict
                - simulator path HBM/PCIe (P 修 2026-05): rate (bytes/s),
                  fair share 走 cap_by_demand=True; drain 用单独 bytes_remaining
            bytes_remaining: **P 修 (2026-05)** 可选 per-resource bytes_remaining
                dict (单位 bytes), 给 HBM/PCIe drain 用。 注入此 dict 让该 resource
                走 rate demand + cap_by_demand 路径 (consume 减 bytes_remaining,
                is_done 检查 bytes_remaining)。
                None (default): 走旧行为 (active 即 drain remaining, cap/N fair share)

        **A6 hot fix**: 同时 snapshot 初始 demand 让 `is_done` 用相对阈值
        (跟 simulator_dag._time_to_drain 的 `rem <= init * 1e-9` 一致)。
        """
        self.active[node_id] = dict(demand)
        self.initial_demand[node_id] = dict(demand)
        if bytes_remaining:
            self.bytes_remaining[node_id] = dict(bytes_remaining)

    def deactivate(self, node_id: str) -> None:
        self.active.pop(node_id, None)
        self.util_extra.pop(node_id, None)
        self.initial_demand.pop(node_id, None)
        self.bytes_remaining.pop(node_id, None)

    def set_util_extra(self, node_id: str, extra: dict[str, float]) -> None:
        """旁路 util demand: 不参与 drain / fair share, 仅 record_utilization 时
        累加进对应 pool 的 utilization 统计。

        典型用法: compute-bound op 通过此入口给 HBM/PCIe pool 加 `bytes/dur` 真实
        带宽贡献, 让 dashboard 利用率行能反映"compute op 的 HBM 访问"(否则只有
        memory-bound op 走 drain 路径, HBM lane 永远 0%)。
        """
        if extra:
            self.util_extra[node_id] = dict(extra)

    def compute_shares(self) -> dict[str, dict[str, float]]:
        """给当前 slice 算所有 active node 在各共享资源上的分配。

        **P 修 (2026-05)**: per (node, resource) 检测 demand 单位:
        - 注入了 `bytes_remaining[nid][res]` → demand 单位是 rate (bytes/s),
          fair_share 走 `cap_by_demand=True` 真 max-min (low-rate user 不 stretch)
        - 否则 → demand 单位是 bytes-volume, 旧 cap/N fair share (mock test
          + tier_link/cube/vector/fa 保持兼容)
        - 混合 (部分 user 用 rate, 部分用 bytes-volume) → fallback 旧 cap/N
          避免单位不一致算错 (实际 simulator path 一致, mixed 只在跨测试 case)

        Returns:
            node_id → {resource_name → allocated_bw (bytes/s)}
        """
        shares: dict[str, dict[str, float]] = {nid: {} for nid in self.active}
        for r_name, pool in self.pools.items():
            # 收集这个资源上的 active demands
            demands_r = {
                nid: w.get(r_name, 0.0)
                for nid, w in self.active.items()
                if w.get(r_name, 0.0) > 0
            }
            if not demands_r:
                continue
            # P 修: 该资源所有 active user 是否都用 rate demand (= 注入 bytes_remaining)
            rate_demand_nids = {
                nid for nid in demands_r
                if r_name in self.bytes_remaining.get(nid, {})
            }
            use_cap_by_demand = (
                len(rate_demand_nids) == len(demands_r)
                and len(rate_demand_nids) > 0
            )
            allocated = pool.fair_share(
                demands_r, mode=self.mode, cap_by_demand=use_cap_by_demand,
            )
            for nid, bw in allocated.items():
                shares[nid][r_name] = bw
        return shares

    def consume(self, node_id: str, resource: str, bytes_consumed: float) -> None:
        """node 在 resource 上消耗 bytes_consumed work；剩余 ≤ 0 视为完成。

        **B 三修**: util-only pool(cube/vector/fa)的 demand 在 active 期间**恒定**,
        不被 drain — 反映"算力 throughput 持续"的物理而非"消耗 bytes"的物理。

        **P 修 (2026-05)**: 如果该 (node, resource) 注入了 `bytes_remaining`,
        减 bytes_remaining (active 是 rate 不变); 否则减 active (旧行为)。
        """
        if node_id not in self.active:
            return
        if resource in self.util_only_pools:
            return  # util-only: 不消费, demand 恒定
        # P 修: rate demand path → 减 bytes_remaining
        br = self.bytes_remaining.get(node_id)
        if br is not None and resource in br:
            br[resource] = max(0.0, br[resource] - bytes_consumed)
            return
        # 旧行为: 减 active (bytes-volume)
        remaining = self.active[node_id]
        if resource in remaining:
            remaining[resource] = max(0.0, remaining[resource] - bytes_consumed)

    def is_done(self, node_id: str) -> bool:
        """node 在所有共享资源上 remaining ≈ 0 → 完成。

        独占资源的 work 不在这里管，由 simulator_dag 的 stream_avail + duration 管。
        **B 三修**: util-only pool 的 demand(cube/vector/fa) skip — 它们永远 0
        会让 is_done 永远 False 卡死主循环。

        **A6 hot fix (2026-05)**: 阈值用 `init_demand * 1e-9` (相对) 而非 `1e-9`
        (绝对), 跟 simulator_dag `_time_to_drain` 保持一致。否则 demand=2.3e10
        的 tier_link 在 consume 后剩 0.5 bytes 时:
          - _time_to_drain: 0.5 <= 2.3e10 * 1e-9 = 23 → 认为 drain 完, t=0
          - is_done (绝对 1e-9): 0.5 > 1e-9 → 认为没 drain 完
          → dt=0 但 node 不被收割 → 主循环死锁 (用户实测 cand 3 卡 60s+)。
        """
        if node_id not in self.active:
            return True
        init = self.initial_demand.get(node_id, {})
        br = self.bytes_remaining.get(node_id, {})
        for res, w in self.active[node_id].items():
            if res in self.util_only_pools:
                continue
            # **P 修 (2026-05)**: 该 resource 有 bytes_remaining tracking →
            # 用 bytes_remaining 判 (active 是 rate 不会被 consume 减)
            if res in br:
                # bytes_remaining 单位 bytes; 用绝对小阈值即可
                if br[res] > 1e-3:    # 1mB 容差防浮点 residue
                    return False
                continue
            # 旧行为: active 即 drain remaining (bytes-volume)
            init_d = init.get(res, 0.0)
            threshold = max(init_d * 1e-9, 1e-9)
            if w > threshold:
                return False
        return True

    def record_utilization(self, t_start: float, t_end: float) -> None:
        """记录 [t_start, t_end] slice 的资源利用率历史（给前端时序曲线）。

        **D14 修(2026-05)**: pool 的 demand 单位有两种 — `util_only_pools`
        (cube/vector/fa) 用 throughput rate (`flops/dur`), 其它 drain-volume pool
        (hbm/pcie/tier_link) 用 `nominal_dur × cap` (bytes-volume, 给 drain 用)。
        record_utilization 必须按 pool 单位选求和源:
          - **rate-demand pools** (cube/vector/fa): sum `active` demand 算 util
            (与 binary 1.0 vs partial 区分: cube demand = peak×0.5 → util 0.5)
          - **drain-volume pools** (hbm/pcie/tier_link): demand 单位是 bytes,
            不能直接 `/cap` 算 util (会得到 `dur ≈ 0` 而不是真实带宽利用率)。
            改为只 sum `util_extra` (rate-units, simulator_dag 注入 bytes/dur)
            → util = real_bw / cap (与 op_utilization MBU 同口径)

        **B 三修(2026-05) 原始注释保留**: 改为 demand-proportional, 取代旧 binary。
        """
        if t_end <= t_start:
            return
        util: dict[str, float] = {}
        # **A3 性能优化(2026-05)**: 预收集实际占用的 pool key 集合, 跳过空 pool。
        used_pools: set[str] = set()
        for w in self.active.values():
            for k, v in w.items():
                if v > 0:
                    used_pools.add(k)
        for w in self.util_extra.values():
            for k, v in w.items():
                if v > 0:
                    used_pools.add(k)
        for r_name, pool in self.pools.items():
            if r_name not in used_pools or pool.capacity <= 0:
                util[r_name] = 0.0
                continue
            # **D14**: 按 pool 类型选 demand 源 (rate-units only)
            is_rate_pool = r_name in self.util_only_pools
            total_demand = 0.0
            if is_rate_pool:
                # rate-demand pool (cube/vector/fa): active demand 已经是 rate
                total_demand += sum(
                    w.get(r_name, 0.0) for w in self.active.values()
                    if w.get(r_name, 0.0) > 0
                )
                # rate-demand pool 一般不用 util_extra, 但兼容性保留旁路
                total_demand += sum(
                    w.get(r_name, 0.0) for w in self.util_extra.values()
                    if w.get(r_name, 0.0) > 0
                )
            else:
                # drain-volume pool (hbm/pcie/tier_link): active demand 是 bytes-volume,
                # 不能直接当 rate 求和。 只用 util_extra (rate-units)。
                # **测试兼容**: 若 util_only_pools 没初始化 (老 API), 退回旧行为
                # (active demand 当 rate 求和) — 让纯 synthetic ResourceManager 测试
                # `rm.activate("a", {"hbm": 80.0})` 仍按 80/100 算 util。
                if not self.util_only_pools:
                    total_demand += sum(
                        w.get(r_name, 0.0) for w in self.active.values()
                        if w.get(r_name, 0.0) > 0
                    )
                total_demand += sum(
                    w.get(r_name, 0.0) for w in self.util_extra.values()
                    if w.get(r_name, 0.0) > 0
                )
            # **D24 (2026-05)**: 用 display_capacity (default = capacity) 分母,
            # 让 tier_link lane 跟 tooltip 同 marketing peak 口径 (nominal_bandwidth),
            # 不是 effective (drain 用) — 见 ResourcePool.display_capacity doc。
            display_cap = pool.display_capacity or pool.capacity
            util[r_name] = min(1.0, total_demand / display_cap)
        self.history.append((t_start, t_end, util))


# ────────────────────────────────────────────────────────────────────────
# **EEE-1 修 (2026-05-27)**: MemoryPool — per-tensor lifecycle 管理
# ────────────────────────────────────────────────────────────────────────


from llmperf.core.memory_object import (   # noqa: E402
    MemoryObject,
    MemoryAllocError,
    TensorOwner,
)


class MemoryPool:
    """GPU HBM + Host RAM 内存池, 跟踪 MemoryObject 集合 + 容量限制 (EEE-1)。

    设计动机: 现 simulator 用 aggregate bytes 累加 (`occupied_bytes_delta += per_layer`)
    建模显存, 这里改成 **per-tensor lifecycle** — 每个 tensor (param / activation /
    grad / optim state / comm buffer) 独立 alloc / ref-count / free / swap,
    跟 PyTorch profiler 粒度一致。

    capacity:
    - hbm_capacity: cluster.nodes[0].gpu_specs.memory_capacity (per die HBM, bytes)
    - host_capacity: cluster.host_memory_per_gpu_bytes (集群级 per-GPU host;
      2026-05-29 从 GPUSpec 移到 ClusterConfig)

    OOM 处理: alloc / swap 超容量时 raise MemoryAllocError, simulator 捕获后
    推迟当前 op (push 到 mem_blocked queue), 等其它 op deactivate 释放再 retry。

    使用示例:
        pool = MemoryPool(hbm_capacity=96e9, host_capacity=192e9)
        obj = MemoryObject(obj_id="L0/act_qkv_fwd", tensor_type=TensorType.ACTIVATION,
                           size_bytes=1.5e9, layer_idx=0)
        pool.alloc(obj, t=0.0)              # +1.5 GB GPU
        pool.add_ref("L0/act_qkv_fwd")      # ref=1 (本 op consumes)
        pool.release_ref("L0/act_qkv_fwd", t=1.0)  # ref=0 → ACTIVATION → free
        # GPU 释放 1.5 GB
    """

    def __init__(self, hbm_capacity: float, host_capacity: float):
        self.objects: dict[str, MemoryObject] = {}
        self.hbm_capacity = float(hbm_capacity)
        self.host_capacity = float(host_capacity)
        # 累 used 字节 (per owner) 让 used_bytes() O(1), 避 sum() over all objects
        self._used_gpu = 0.0
        self._used_host = 0.0

    def used_bytes(self, owner: TensorOwner) -> float:
        """当前 owner 上活的 tensor 总字节 (O(1))。"""
        return self._used_gpu if owner == TensorOwner.GPU else self._used_host

    def capacity_of(self, owner: TensorOwner) -> float:
        return self.hbm_capacity if owner == TensorOwner.GPU else self.host_capacity

    def alloc(self, obj: MemoryObject, t: float) -> None:
        """分配 tensor。 容量超 raise MemoryAllocError (caller retry)。"""
        if obj.obj_id in self.objects:
            # 已存在 (e.g. 重复 alloc PARAM_SHARD), 跳过 — 不算新 alloc
            return
        cap = self.capacity_of(obj.owner)
        used = self.used_bytes(obj.owner)
        if used + obj.size_bytes > cap:
            raise MemoryAllocError(
                owner=obj.owner, request_bytes=obj.size_bytes,
                used_bytes=used, capacity=cap, obj_id=obj.obj_id,
            )
        obj.created_at_t = t
        obj.freed_at_t = None
        self.objects[obj.obj_id] = obj
        if obj.owner == TensorOwner.GPU:
            self._used_gpu += obj.size_bytes
        else:
            self._used_host += obj.size_bytes

    def add_ref(self, obj_id: str) -> None:
        """op 开始 consume 时调 — ref+1 (锁住, 防 free)。"""
        if obj_id in self.objects:
            self.objects[obj_id].ref_count += 1

    def release_ref(self, obj_id: str, t: float) -> None:
        """op 完成时调 — ref-1; **不立即 free** (EEE-3 Phase 2 修)。

        **设计选择 (EEE-3 Phase 2)**: ACTIVATION 视作 autograd-graph-persistent
        — 跟 PyTorch 真实物理一致, fwd 阶段产生的 activation 在 backward 完成
        前**不能 free** (bwd 阶段要消费它算 grad)。 此前 ref=0 立即 free 的
        设计在 simulator critical-path schedule 下会让 next-layer fwd 先于 d2h
        offload activate, 导致 activation 过早 free → d2h swap silent fail。

        实施: release_ref 仅 ref-1 (统计用), **不触发 free**。 物理 free 由
        iter 末 main loop 的 `force_cleanup_transient()` 触发 — 类似 PyTorch
        autograd graph 在 backward 末尾 release all activations。 PARAM_SHARD /
        OPTIM_STATE 等持久类型本来就跨 iter 活, 不受影响。
        """
        obj = self.objects.get(obj_id)
        if obj is None:
            return
        obj.ref_count -= 1
        # 不 free — 留到 iter 末 force_cleanup_transient (或显式 force_free)

    def force_cleanup_transient(self, t: float) -> None:
        """iter 末调用, free 所有 transient (非持久) tensor。 模拟 PyTorch
        autograd graph 在 bwd 完成时 release all activations。"""
        to_free = [
            oid for oid, obj in self.objects.items()
            if not obj.is_persistent
        ]
        for oid in to_free:
            obj = self.objects.get(oid)
            if obj is not None:
                self._do_free(obj, t)

    def _do_free(self, obj: MemoryObject, t: float) -> None:
        obj.freed_at_t = t
        if obj.owner == TensorOwner.GPU:
            self._used_gpu -= obj.size_bytes
        else:
            self._used_host -= obj.size_bytes
        del self.objects[obj.obj_id]

    def swap(self, obj_id: str, new_owner: TensorOwner, t: float) -> None:
        """d2h / h2d swap: 改 owner, 不改 size。 新 owner 容量检查, 超 raise OOM。"""
        obj = self.objects.get(obj_id)
        if obj is None or obj.owner == new_owner:
            return
        new_cap = self.capacity_of(new_owner)
        new_used = self.used_bytes(new_owner)
        if new_used + obj.size_bytes > new_cap:
            raise MemoryAllocError(
                owner=new_owner, request_bytes=obj.size_bytes,
                used_bytes=new_used, capacity=new_cap, obj_id=obj_id,
            )
        # 旧 owner 释 + 新 owner 加
        if obj.owner == TensorOwner.GPU:
            self._used_gpu -= obj.size_bytes
        else:
            self._used_host -= obj.size_bytes
        obj.owner = new_owner
        if new_owner == TensorOwner.GPU:
            self._used_gpu += obj.size_bytes
        else:
            self._used_host += obj.size_bytes

    def force_free(self, obj_id: str, t: float) -> None:
        """强制 free (无视 ref_count + persistent), 给 iter 边界 cleanup 用。"""
        obj = self.objects.get(obj_id)
        if obj is not None:
            self._do_free(obj, t)

    def __len__(self) -> int:
        return len(self.objects)


__all__ = [
    "SharedResource",
    "ResourceLevel",
    "FairShareMode",
    "ResourcePool",
    "ResourceManager",
    "MemoryPool",
]
