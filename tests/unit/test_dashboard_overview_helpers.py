"""Dashboard v2 overview helper unit tests.

锁定关键 gating helper 的行为, 防止以后 dashboard `_simulate_model_on_clusters`
被改回 unconditional append (历史 bug: user YAML `pp: [1]` 但 H800 行仍出 pp=8)。
"""

from __future__ import annotations

from llmperf.dashboards.overview import _should_run_auto_base


class TestShouldRunAutoBase:
    """auto_base candidate gating: pp 限制下不能跑 auto.pp。"""

    def test_no_picks_runs_auto_base(self) -> None:
        # 用户没填 pp picks (YAML 留 [auto_pick] 或 dim 不在 YAML) → 走 auto base
        # 这是最快路径, 一定要保留
        assert _should_run_auto_base(auto_pp=8, pp_picks=()) is True
        assert _should_run_auto_base(auto_pp=1, pp_picks=()) is True

    def test_pp_pick_1_skips_auto_base_when_auto_pp_8(self) -> None:
        # 核心回归: 用户 YAML `pp: [1]` 限制只跑 pp=1, H800 等大集群 auto.pp=8
        # → auto base 不应进 candidates, 否则 _rank() 可能选 MFU 更高的 pp=8
        assert _should_run_auto_base(auto_pp=8, pp_picks=(1,)) is False

    def test_pp_pick_1_runs_auto_base_when_auto_pp_1(self) -> None:
        # 用户限制 pp=[1], auto 本来也是 1 → auto base 合法, 跑 (避免无候选)
        assert _should_run_auto_base(auto_pp=1, pp_picks=(1,)) is True

    def test_pp_pick_contains_auto_pp_runs_auto_base(self) -> None:
        # 用户 picks 列表里包含 auto_pp → auto base 合法
        assert _should_run_auto_base(auto_pp=8, pp_picks=(1, 8)) is True
        assert _should_run_auto_base(auto_pp=4, pp_picks=(1, 4, 8)) is True

    def test_pp_picks_none_of_auto_pp_skips(self) -> None:
        # 用户 picks 列表完全不含 auto_pp → auto base 不跑
        assert _should_run_auto_base(auto_pp=8, pp_picks=(1, 2)) is False
        assert _should_run_auto_base(auto_pp=4, pp_picks=(1,)) is False

    def test_mb_pick_skips_auto_base_when_auto_mb_not_allowed(self) -> None:
        assert _should_run_auto_base(
            auto_pp=4,
            pp_picks=(4,),
            auto_mb=1,
            mb_picks=(2,),
        ) is False

    def test_mb_pick_allows_auto_base_when_auto_pick_token_used(self) -> None:
        assert _should_run_auto_base(
            auto_pp=4,
            pp_picks=(4,),
            auto_mb=1,
            mb_picks=("auto_pick",),
        ) is True

    def test_nmb_pick_skips_auto_base_when_auto_nmb_not_allowed(self) -> None:
        assert _should_run_auto_base(
            auto_pp=4,
            pp_picks=(4,),
            auto_nmb=16,
            nmb_picks=(32,),
        ) is False

    def test_nmb_pick_allows_auto_base_when_auto_nmb_allowed(self) -> None:
        assert _should_run_auto_base(
            auto_pp=4,
            pp_picks=(4,),
            auto_nmb=16,
            nmb_picks=(16, 32),
        ) is True
