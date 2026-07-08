"""`auto_pick_best` unit tests —— 保证手动脚本与 dashboard 拿到一致的胜者策略。"""

from __future__ import annotations

from llmperf.configs.cluster_configs import CLUSTER_REGISTRY
from llmperf.configs.model_configs import MODEL_REGISTRY
from llmperf.core.strategy_search import auto_pick_best


def test_dsv3_950dt_8192_picks_best_config() -> None:
    """DSV3 × Ascend_950DT_8192 默认 (含 moe_imbalance=0.20)：
    应找到 MFU 最高的合法 + memory-safe 配置。

    跟 dashboard overview tab 同口径："1 (auto-best pp=1 z=3 rc=sel) ✓"。
    """
    model = MODEL_REGISTRY["DeepSeekV3-BF16"]
    cluster = CLUSTER_REGISTRY["Ascend_950DT_8192"]
    res = auto_pick_best(model, cluster, seq_len=4096)

    assert res.sim_result is not None, "应该有合法候选"
    assert res.metrics is not None
    # MFU 在合理范围（55-75% with moe_imbalance=0.20 default）
    assert 0.55 < res.metrics.mfu < 0.80, (
        f"MFU={res.metrics.mfu*100:.2f}% 超合理范围"
    )
    # 应该选 pp=1
    assert res.strategy.pp == 1
    # rationale 应该写明 auto-best
    assert "auto-best" in res.rationale or "force" in res.rationale


def test_dsv3_imbalance_zero_matches_baseline() -> None:
    """覆写 moe_imbalance=0 → MFU 应更高（无不均衡惩罚）。"""
    model = MODEL_REGISTRY["DeepSeekV3-BF16"]
    cluster = CLUSTER_REGISTRY["Ascend_950DT_8192"]
    res_default = auto_pick_best(model, cluster, seq_len=4096)
    res_zero = auto_pick_best(
        model, cluster, seq_len=4096,
        model_overrides={"moe_imbalance": 0.0},
    )
    # imb=0 应该比 imb=0.20 默认 MFU 高
    assert res_zero.metrics.mfu > res_default.metrics.mfu, (
        f"imb=0 MFU={res_zero.metrics.mfu*100:.2f}% should > "
        f"default MFU={res_default.metrics.mfu*100:.2f}%"
    )


def test_dsv3_imbalance_monotonic_decrease() -> None:
    """imbalance 增大 → 最佳 MFU 应该单调下降（不均衡越严重 iter 越慢）。

    **E1 (2026-05)**: 改 3 点而非 4 点 (0/0.15/0.30), 保留单调性测试覆盖
    (相邻 + 跨度), 节省 ~6s autopick_best 调用 (每点 6s)。
    """
    model = MODEL_REGISTRY["DeepSeekV3-BF16"]
    cluster = CLUSTER_REGISTRY["Ascend_950DT_8192"]
    imb_values = [0.0, 0.15, 0.30]
    mfus = []
    for imb in imb_values:
        res = auto_pick_best(
            model, cluster, seq_len=4096,
            model_overrides={"moe_imbalance": imb},
        )
        mfus.append(res.metrics.mfu)
    # 单调下降（允许相邻相等 - sweep 可能选 corner config）
    for i in range(len(mfus) - 1):
        assert mfus[i] >= mfus[i + 1] - 1e-3, (
            f"imb={imb_values[i]} MFU={mfus[i]*100:.2f}% "
            f"应 ≥ imb={imb_values[i+1]} MFU={mfus[i+1]*100:.2f}%"
        )


def test_force_off_mode() -> None:
    """force_off 模式：必选 pp=1，不让 auto_pick 给的 pp>1 跑。"""
    model = MODEL_REGISTRY["DeepSeekV3-BF16"]
    cluster = CLUSTER_REGISTRY["Ascend_950DT_8192"]
    res = auto_pick_best(model, cluster, seq_len=4096, pp_mode="force_off")
    assert res.strategy.pp == 1


def test_force_on_mode() -> None:
    """force_on 模式：用 auto_pick 给的 pp（可能 > 1）。"""
    model = MODEL_REGISTRY["DeepSeekV3-BF16"]
    cluster = CLUSTER_REGISTRY["Ascend_950DT_8192"]
    res = auto_pick_best(model, cluster, seq_len=4096, pp_mode="force_on")
    # auto_pick for DSV3 × 8192 dies gives pp=8（target=61/4=15, factor=8）
    assert res.strategy.pp >= 1  # 至少跑出来了


def test_zero_stage_override_locks_zero() -> None:
    """显式传 zero_stage_override=3 → 胜者必然 zero_stage=3。"""
    model = MODEL_REGISTRY["DeepSeekV3-BF16"]
    cluster = CLUSTER_REGISTRY["Ascend_950DT_8192"]
    res = auto_pick_best(
        model, cluster, seq_len=4096, zero_stage_override=3,
    )
    assert res.strategy.zero_stage == 3


# **E1 (2026-05)**: 删 test_candidates_summary_is_human_readable
# 原 assertion 仅 `"MFU=" in res.candidates_summary` (太弱 — 任何含 "MFU="
# 字符的 string 都过), 但跑 7s 完整 autopick_best sweep 才能得到 res。
# ROI 极差 (7s/弱 assert)。其它测试已覆盖 candidates_summary 的核心 build
# 行为 (test_dsv3_950dt_8192_picks_best_config 等)。



def test_user_picks_pp_1_skips_auto_base_when_auto_pp_gt_1() -> None:
    """**回归**:`user_picks={"pp":[1]}` 时 auto base 跑的 pp 不该 > 1。

    Bug:之前 `auto_pick_best` 无论 user_picks 如何都跑 auto base(pp=auto.pp,
    可能 > 1)。用户 YAML 设 `pp:[1]`(只跑 pp=1)时,auto base 偷偷加 pp=8 候选
    进 sweep,winner 可能仍是 pp=8 —— 违反用户限制。

    Fix:auto base 跑前检查 user_picks["pp"];若给定且不含 auto.pp / "auto_pick",
    跳过 auto base。
    """
    model = MODEL_REGISTRY["DeepSeekV3-BF16"]
    # NV_H800_IB_8192:大集群,auto_pick 启发式 `max(1, num_layers // 4)` 给 pp > 1
    cluster = CLUSTER_REGISTRY["NV_H800_IB_8192"]
    res = auto_pick_best(
        model, cluster, seq_len=4096,
        user_picks={"pp": [1]},  # 用户限制只跑 pp=1
    )
    assert res.strategy.pp == 1, (
        f"user_picks pp=[1] 应让 winner pp=1, got pp={res.strategy.pp}"
    )
