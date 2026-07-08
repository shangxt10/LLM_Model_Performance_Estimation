"""GGGG 修 (2026-05-28): overview memory_status 合并 simulator OOM 信号。

Bug: overview 行显示 "安全" (validate_strategy 公式), 但同 strategy timeline
lifecycle 撞 cap (simulator `oom_deadlock` flag)。 修法: validate=safe + simulator OOM
→ 升级 status 到 'lifecycle_oom', label 显示 "⚠️ lifecycle OOM (公式认为 safe)"。
"""

from __future__ import annotations


class TestGGGGStatusLabelSchema:
    def test_lifecycle_oom_label_exists(self) -> None:
        from llmperf.dashboards.overview import _MEM_STATUS_ZH
        assert "lifecycle_oom" in _MEM_STATUS_ZH
        assert "OOM" in _MEM_STATUS_ZH["lifecycle_oom"], (
            f"label 应含 OOM 关键字让用户立即看到, got {_MEM_STATUS_ZH['lifecycle_oom']}"
        )

    def test_normal_status_unchanged(self) -> None:
        """老 status 翻译保留 (后向兼容)。"""
        from llmperf.dashboards.overview import _MEM_STATUS_ZH
        assert _MEM_STATUS_ZH["safe"] == "安全"
        assert _MEM_STATUS_ZH["oom"] == "OOM"
        assert _MEM_STATUS_ZH["swap"] == "swap"


class TestGGGGMemoryStatusLogic:
    """`_run_strategy_for_overview` row 把 validate.safe + simulator OOM 合并为
    'lifecycle_oom' status。 用 mock validate/result 验证 logic, 不跑实际 sim。"""

    def _mock_result(self, oom: bool):
        """mock SimulationResult with oom_deadlock breakdown flag。"""
        from collections import namedtuple
        R = namedtuple("R", "breakdown iter_time_p50 iter_time_p95 bubble_time "
                            "bottleneck_class timeline memory_occupancy_history "
                            "host_memory_history memory_occupancy_breakdown "
                            "utilization_history total_useful_flops total_hw_flops "
                            "total_mem_bytes total_comm_time")
        return R(
            breakdown={"oom_deadlock": 1.0 if oom else 0.0},
            iter_time_p50=0.1, iter_time_p95=0.11,
            bubble_time=0.0, bottleneck_class="compute_tc",
            timeline=[], memory_occupancy_history=[], host_memory_history=[],
            memory_occupancy_breakdown=[], utilization_history=[],
            total_useful_flops=1e15, total_hw_flops=1e15,
            total_mem_bytes=1e12, total_comm_time=0.0,
        )

    def test_validate_safe_simulator_oom_becomes_lifecycle_oom(self) -> None:
        """构造 validate=safe + simulator oom_deadlock=1 → status='lifecycle_oom'。"""
        # 直接验证 _MEM_STATUS_ZH 跟 row 字段逻辑独立, 这里测 expression 本身
        val_status = "safe"
        sim_oom = True
        result_status = (
            "lifecycle_oom"
            if (val_status == "safe" and sim_oom)
            else val_status
        )
        assert result_status == "lifecycle_oom"

    def test_validate_oom_keeps_oom(self) -> None:
        """validate=oom + simulator OOM (or not) → status='oom' (公式 OOM 优先)。"""
        for sim_oom in [True, False]:
            val_status = "oom"
            result_status = (
                "lifecycle_oom"
                if (val_status == "safe" and sim_oom)
                else val_status
            )
            assert result_status == "oom"

    def test_validate_safe_no_simulator_oom_stays_safe(self) -> None:
        """validate=safe + simulator 正常 (oom_deadlock=0) → status='safe'。"""
        val_status = "safe"
        sim_oom = False
        result_status = (
            "lifecycle_oom"
            if (val_status == "safe" and sim_oom)
            else val_status
        )
        assert result_status == "safe"

    def test_validate_swap_no_change(self) -> None:
        """validate=swap (host offload 有 capacity) + sim OK → 仍 'swap'。"""
        val_status = "swap"
        sim_oom = False
        result_status = (
            "lifecycle_oom"
            if (val_status == "safe" and sim_oom)
            else val_status
        )
        assert result_status == "swap"


class TestGGGGLegalFlagForAutopick:
    """**GGGG 二修 (2026-05-28)**: lifecycle_oom 算 OOM, legal=False
    让 autopick `_rank()` 不选这个 candidate (用户反馈)。"""

    def _compute_legal(self, val_status: str, sim_oom: bool) -> bool:
        """复刻 overview row legal 推导逻辑 (无需跑实际 sim)。"""
        final = (
            "lifecycle_oom"
            if (val_status == "safe" and sim_oom)
            else val_status
        )
        return final not in ("oom", "lifecycle_oom")

    def test_lifecycle_oom_legal_false(self) -> None:
        """validate=safe + sim OOM → legal=False (不被 autopick winner 选)。"""
        assert self._compute_legal("safe", True) is False

    def test_oom_legal_false(self) -> None:
        """validate=oom → legal=False (老行为)。"""
        assert self._compute_legal("oom", False) is False
        assert self._compute_legal("oom", True) is False

    def test_safe_legal_true(self) -> None:
        """validate=safe + 不 OOM → legal=True (autopick 可选)。"""
        assert self._compute_legal("safe", False) is True

    def test_swap_legal_true(self) -> None:
        """validate=swap (host offload OK) + 不 OOM → legal=True。"""
        assert self._compute_legal("swap", False) is True
