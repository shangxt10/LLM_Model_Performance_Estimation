"""Dashboard v2 timeline utilization lane helper 单测 (B 三修)。

锁定 `_build_lane_order` + `_lane_label_full` 行为, 防止以后改 GPU profiler
timeline 多 lane 集成时无意破坏 stream lane 数量 / util lane 顺序 / 跳过空
lane 等关键不变量。
"""

from __future__ import annotations

from llmperf.dashboards.timeline import (
    _STREAM_LANES,
    _UTIL_LANE_ORDER_PREFIX,
    _build_lane_order,
    _lane_label_full,
)


class TestBuildLaneOrder:
    """`_build_lane_order(util_history)` 决定渲染哪些 lane(stream + util)。"""

    def test_empty_history_returns_stream_lanes_only(self) -> None:
        # contention off → util_history=[] → 只渲染 6 个 stream lane
        assert _build_lane_order(None) == list(_STREAM_LANES)
        assert _build_lane_order([]) == list(_STREAM_LANES)

    def test_nonzero_util_appends_util_lane(self) -> None:
        # util_history 含 hbm util=0.5 → 追加 util_hbm lane
        history = [(0.0, 1.0, {"hbm": 0.5, "pcie": 0.0, "cube": 0.0})]
        lanes = _build_lane_order(history)
        assert lanes[: len(_STREAM_LANES)] == list(_STREAM_LANES)
        assert "util_hbm" in lanes
        assert "util_pcie" not in lanes   # pcie 全 0 跳过
        assert "util_cube" not in lanes   # cube 全 0 跳过

    def test_all_util_resources_appended_in_fixed_order(self) -> None:
        # 7 个 util_* (hbm_capacity/host_mem/hbm/pcie/cube/vector/fa) 都有非零 util
        # → 按 _UTIL_LANE_ORDER_PREFIX 顺序追加 (DDD 修 2026-05-27 加 host_mem)
        history = [
            (0.0, 1.0, {
                "hbm_capacity": 0.4, "host_mem": 0.3, "hbm": 0.5,
                "pcie": 0.3, "cube": 0.6, "vector": 0.2, "fa": 0.8,
            }),
        ]
        lanes = _build_lane_order(history)
        util_lanes = [ln for ln in lanes if ln.startswith("util_")]
        assert util_lanes == list(_UTIL_LANE_ORDER_PREFIX)

    def test_tier_link_lanes_appended_sorted(self) -> None:
        history = [(0.0, 1.0, {
            "tier_link:inter_superpod_8192": 0.4,
            "tier_link:switch_64": 0.2,
            "tier_link:superpod_1024": 0.3,
        })]
        lanes = _build_lane_order(history)
        tier_lanes = [ln for ln in lanes if ln.startswith("tier_link:")]
        # 应按字母序追加
        assert tier_lanes == sorted(tier_lanes)
        assert "tier_link:inter_superpod_8192" in tier_lanes
        assert "tier_link:switch_64" in tier_lanes

    def test_zero_util_lanes_skipped(self) -> None:
        # tier_link:intra_node 在 Stage A+B 下永远 0%(hier comm 只填 outermost)
        # → _build_lane_order 应跳过该 lane 避免空 lane 占空间
        history = [(0.0, 1.0, {
            "tier_link:inter_node": 0.5,
            "tier_link:intra_node": 0.0,  # 全程 0%, 应跳过
        })]
        lanes = _build_lane_order(history)
        assert "tier_link:inter_node" in lanes
        assert "tier_link:intra_node" not in lanes

    def test_max_across_slices_used(self) -> None:
        # 多个 slice, 用 max util 决定是否显示 lane
        history = [
            (0.0, 0.5, {"hbm": 0.0}),       # 第一个 slice hbm=0
            (0.5, 1.0, {"hbm": 0.8}),       # 第二个 slice hbm=0.8 → lane 应出现
        ]
        lanes = _build_lane_order(history)
        assert "util_hbm" in lanes

    def test_threshold_filters_near_zero(self) -> None:
        # max util < 1% 阈值 → 跳过(避免数值噪声 lane)
        history = [(0.0, 1.0, {"hbm": 0.005})]  # 0.5%, 低于 1%
        lanes = _build_lane_order(history)
        assert "util_hbm" not in lanes

    def test_cluster_tiers_force_shown_d15(self) -> None:
        """**D15 (2026-05)**: 传 cluster → tier_link 一行 per cluster.tiers()
        (除 intra_package), 不论 util magnitude。 用户要 "每个硬件拓扑都有对应
        timeline 行可见", 即使 Stage 3 hier multi-key 没落地导致 util 全 < 1%。
        """
        from llmperf.configs.cluster_configs import CLUSTER_REGISTRY

        cluster = CLUSTER_REGISTRY["Ascend_950DT_8192"]
        # 故意空 util_history (或全 0%) — 老路径会过滤掉所有 tier_link
        history = [(0.0, 1.0, {})]
        lanes = _build_lane_order(history, cluster=cluster)
        # cluster.tiers() = [switch_64, superpod_1024, inter_superpod_8192]
        # (intra_package 排除)
        tier_lanes = [ln for ln in lanes if ln.startswith("tier_link:")]
        expected_tiers = [
            f"tier_link:{t.name}" for t in cluster.tiers()
            if t.name != "intra_package"
        ]
        assert tier_lanes == expected_tiers, (
            f"D15: 每个 cluster tier (除 intra_package) 应有一行, "
            f"expected {expected_tiers}, got {tier_lanes}"
        )

    def test_cluster_tiers_inside_out_order_d15(self) -> None:
        """D15 tier 行顺序应跟 cluster.tiers() 物理 inside-out 顺序一致
        (本地 → 跨域), 让用户直观看带宽利用率层次。"""
        from llmperf.configs.cluster_configs import CLUSTER_REGISTRY

        cluster = CLUSTER_REGISTRY["NV_H800_IB_8192"]
        # H800 tiers = [intra_node, inter_node] → 期望 lane:
        # tier_link:intra_node, tier_link:inter_node (intra_node 在 inter_node 之前)
        lanes = _build_lane_order([], cluster=cluster)
        tier_lanes = [ln for ln in lanes if ln.startswith("tier_link:")]
        assert tier_lanes == ["tier_link:intra_node", "tier_link:inter_node"]

    def test_no_cluster_fallback_to_old_behavior_d15(self) -> None:
        """cluster=None 时 (老 API 兼容) 退回旧逻辑 — 只显示 max_util > 1% 的
        tier_link, 保护现有 test 不破。"""
        history = [(0.0, 1.0, {
            "tier_link:inter_node": 0.5,
            "tier_link:intra_node": 0.0,  # 0% 应跳过 (老行为)
        })]
        lanes = _build_lane_order(history, cluster=None)
        assert "tier_link:inter_node" in lanes
        assert "tier_link:intra_node" not in lanes

    def test_capacity_lanes_show_at_zero_uuu(self) -> None:
        """**UUU 修 (2026-05-28)**: capacity lane (hbm_capacity / host_mem) 即使 ratio=0
        也应显示, 让用户看到容量参考线 (跟 HBM 容量 lane 展示方式一致)。

        Bug 复现: dashboard lifecycle on + 无 offload → _host_occ 空 → 老逻辑
        max_util[host_mem]=0 → THRESHOLD=0.01 过滤掉 lane。 用户截图反馈 "host
        DDR 容量 lane 不见了"。

        修法: capacity lane 不过 THRESHOLD, 只要 entries 出现就显示 (用
        present_keys 集合跟踪)。
        """
        # Case A: host_mem 0% (无 offload) + hbm_capacity 50% → 两个 capacity 都应显示
        history_a = [(0.0, 1.0, {
            "hbm_capacity": [0.5, 50.0, 96.0, 0.5],
            "host_mem":     [0.0, 0.0, 192.0, 0.0],
        })]
        lanes_a = _build_lane_order(history_a)
        assert "util_hbm_capacity" in lanes_a, "hbm_capacity at 50% should show"
        assert "util_host_mem" in lanes_a, (
            "UUU: host_mem at 0% should still show as reference lane"
        )

        # Case B: 只有 hbm_capacity (lifecycle on 但 dashboard 还没写 host baseline) →
        # host_mem 没 entries 不应出现 (避免无数据 lane 报错)
        history_b = [(0.0, 1.0, {"hbm_capacity": [0.5, 50.0, 96.0, 0.5]})]
        lanes_b = _build_lane_order(history_b)
        assert "util_hbm_capacity" in lanes_b
        assert "util_host_mem" not in lanes_b, (
            "host_mem 没 entries 时不应该出现 (避免 plotly 无数据)"
        )

        # Case C: 普通 util lane (cube 等) 0% 仍走 THRESHOLD 过滤逻辑, 不应被
        # capacity lane 修动影响
        history_c = [(0.0, 1.0, {
            "host_mem": [0.0, 0.0, 192.0, 0.0],
            "cube": 0.0,    # 0% 普通 util lane 应过滤
            "hbm": 0.5,     # 50% 普通 util lane 应显示
        })]
        lanes_c = _build_lane_order(history_c)
        assert "util_host_mem" in lanes_c
        assert "util_cube" not in lanes_c, "cube 0% 普通 util lane 仍应过滤"
        assert "util_hbm" in lanes_c


class TestAssignCommSublanes:
    """**D19 (2026-05)**: `_assign_comm_sublanes` sweep-line 给并发 comm 分 sub-lane,
    让 timeline 多 op 并发不堆叠成一个视觉块。"""

    def _mock_event(self, name, start, end, stream="comm"):
        """简单 mock TimelineEntry-like obj for 测试 (不依赖 simulator)。"""
        class E:
            pass
        e = E()
        e.name = name
        e.start = start
        e.end = end
        e.stream = stream
        return e

    def test_single_event_one_sublane(self) -> None:
        from llmperf.dashboards.timeline import _assign_comm_sublanes
        events = [self._mock_event("a", 0.0, 1.0)]
        result, max_s = _assign_comm_sublanes(events)
        assert result == {id(events[0]): 0}
        assert max_s == 1

    def test_sequential_events_all_sublane_0(self) -> None:
        """串行 comm (无重叠) → 都用 sub_idx=0, sub-lane 数 = 1。"""
        from llmperf.dashboards.timeline import _assign_comm_sublanes
        events = [
            self._mock_event("a", 0.0, 1.0),
            self._mock_event("b", 1.0, 2.0),
            self._mock_event("c", 2.0, 3.0),
        ]
        result, max_s = _assign_comm_sublanes(events)
        assert all(v == 0 for v in result.values())
        assert max_s == 1

    def test_two_concurrent_events_two_sublanes(self) -> None:
        """两个完全 overlap → 分 sub_idx 0 + 1, max=2。"""
        from llmperf.dashboards.timeline import _assign_comm_sublanes
        events = [
            self._mock_event("a", 0.0, 2.0),
            self._mock_event("b", 0.5, 1.5),
        ]
        result, max_s = _assign_comm_sublanes(events)
        # 按 start 排, a 先入 sub_idx=0, b 入 sub_idx=1 (a 还在 active)
        assert result[id(events[0])] == 0
        assert result[id(events[1])] == 1
        assert max_s == 2

    def test_sublane_reuse_after_release(self) -> None:
        """sub_idx 在 active set 退出后应重用 — 不会无限增长。"""
        from llmperf.dashboards.timeline import _assign_comm_sublanes
        events = [
            self._mock_event("a", 0.0, 1.0),
            self._mock_event("b", 1.0, 2.0),   # a 退出后, b 重用 sub_idx=0
        ]
        result, max_s = _assign_comm_sublanes(events)
        assert result[id(events[0])] == 0
        assert result[id(events[1])] == 0  # 重用 sub_idx=0
        assert max_s == 1

    def test_non_comm_stream_skipped(self) -> None:
        """非 streams_to_split 的 events (compute 等) 不分 sub-lane (不在 result)。"""
        from llmperf.dashboards.timeline import _assign_comm_sublanes
        events = [
            self._mock_event("gemm", 0.0, 1.0, stream="tensorcore"),
            self._mock_event("ar", 0.0, 1.0, stream="comm"),
        ]
        result, max_s = _assign_comm_sublanes(events)
        assert id(events[0]) not in result  # tensorcore 不参与
        assert result[id(events[1])] == 0
        assert max_s == 1

    def test_copy_stream_also_split(self) -> None:
        """`streams_to_split=('comm','copy')` 也给 copy stream 分 sub-lane。"""
        from llmperf.dashboards.timeline import _assign_comm_sublanes
        events = [
            self._mock_event("h2d", 0.0, 2.0, stream="copy"),
            self._mock_event("d2h", 0.5, 1.5, stream="copy"),
        ]
        result, max_s = _assign_comm_sublanes(
            events, streams_to_split=("comm", "copy"),
        )
        assert max_s == 2
        assert result[id(events[0])] == 0
        assert result[id(events[1])] == 1


class TestLaneLabelFull:
    """`_lane_label_full(lane_name)` 返回 y 轴 ticktext 显示文本。"""

    def test_stream_lane_labels(self) -> None:
        assert _lane_label_full("tensorcore") == "Cube / TensorCore"
        assert _lane_label_full("flash_attn") == "FlashAttention"
        assert _lane_label_full("vector") == "Vector / CUDA Core"
        assert _lane_label_full("comm") == "Comm"
        assert _lane_label_full("copy") == "H2D / D2H (offload)"

    def test_util_lane_labels(self) -> None:
        assert _lane_label_full("util_hbm") == "HBM 带宽"
        assert _lane_label_full("util_pcie") == "H2D/D2H 带宽"
        assert _lane_label_full("util_cube") == "Cube 算力"
        assert _lane_label_full("util_vector") == "Vector 算力"
        assert _lane_label_full("util_fa") == "FA 算力"

    def test_tier_link_labels_dynamic(self) -> None:
        # tier_link:<name> → "{name} 互联"
        assert _lane_label_full("tier_link:switch_64") == "switch_64 互联"
        assert _lane_label_full("tier_link:superpod_1024") == "superpod_1024 互联"
        assert _lane_label_full(
            "tier_link:inter_superpod_8192"
        ) == "inter_superpod_8192 互联"
        assert _lane_label_full("tier_link:intra_node") == "intra_node 互联"
        assert _lane_label_full("tier_link:inter_node") == "inter_node 互联"

    def test_unknown_lane_returns_raw_name(self) -> None:
        # 未知 lane name → 返回原名(向后兼容,不抛异常)
        assert _lane_label_full("unknown_lane") == "unknown_lane"
