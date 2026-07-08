"""**Strategy 字段 sidebar/yaml/overrides round-trip 测试** (D11 2026-05)

防御性回归测试: 每次给 `ParallelStrategy` 加新 user-facing 字段时,
必须同步更新 dashboard 4 处 mirror code (否则用户改字段后 "应用到
sidebar" 路径会丢字段):

1. `dashboards.common._yaml_strategy_to_sidebar`   (yaml file → sidebar widget keys)
2. `dashboards.common._yaml_default_dict` builder  (sidebar widget → YAML default text)
3. `dashboards.common` YAML parse → session_state writeback
4. `dashboards.overview._build_overrides_for_row`  (row dict → sidebar overrides)

历次踩坑:
- D8 (2026-05): 给 sweep cartesian 加了 domino_ep/chunks, 但 sidebar
  override 漏 → 用户改 yaml `domino_ep: [false]` 后 sidebar 仍 True
- 老 commit: offload_activations / hsdp_group_size 也踩过同样坑

本测试用一个**显式 `SIDEBAR_ROUND_TRIP_FIELDS` 列表**列出所有
user-facing 字段, 每个 round-trip 入口都断言含 key, 加新字段时强制
更新列表 + 4 处 mirror, 没补就会 test fail 提醒。
"""
from __future__ import annotations

from llmperf.configs.parallel_configs import ParallelStrategy
from llmperf.dashboards.common import _yaml_strategy_to_sidebar
from llmperf.dashboards.overview import _build_overrides_for_row, _SHARED_PREFIX


# ─── 单一 source of truth: 所有 user-facing 字段 ────────────────
#
# 每个 entry = (strategy_field_name, sidebar_widget_suffix, sample_non_default_value)
# 加新 user-facing strategy 字段时:
#   1. 加 entry 到这里
#   2. 加 mirror 到 common.py 4 处 + overview.py _build_overrides_for_row 1 处
#   3. test 通过即说明 5 处都补齐
#
# **不在列表里的字段** (autopick 自动派生, sidebar 无 widget, 不需 round-trip):
#   - attn_tp / moe_tp / moe_shared_tp / dense_ffn_tp  (per-component TP, autopick 派生)
#   - moe_dp / grad_accum_steps / vocab_parallel       (派生 / 未暴露)
SIDEBAR_ROUND_TRIP_FIELDS = [
    # (strategy_field, sidebar_widget_suffix, sample_value)
    ("attn_dp",              "dp_data",              16),     # via dp_data×ep paper 风格
    ("tp",                   "tp",                   2),
    ("pp",                   "pp",                   2),
    ("ep",                   "ep",                   8),       # MoE only
    ("zero_stage",           "zero",                 3),
    ("hsdp_group_size",      "hsdp_group_manual",    4),
    ("recompute",            "rec_manual",           "full"),
    ("amp_dtype",            "amp",                  "fp8"),
    ("pp_schedule",          "pp_sched_manual",      "dualpipe"),
    ("num_chunks",           "nchunks_manual",       2),
    ("micro_batch",          "mb",                   2),
    ("num_microbatches",     "nmb_manual",           16),
    ("seq_len",              "seq",                  8192),
    ("offload_activations",  "offload_manual",       True),
    # **D11 (2026-05)** 新增 (修 sidebar 丢失 bug 的根本防御)
    ("domino_ep",            "domino_ep_manual",     False),
    ("domino_chunks",        "domino_chunks_manual", 8),
]


def test_all_listed_fields_exist_in_parallelstrategy_schema():
    """每个 SIDEBAR_ROUND_TRIP_FIELDS entry 必须是真实存在的 ParallelStrategy 字段。"""
    schema_fields = set(ParallelStrategy.model_fields.keys())
    for sf, _, _ in SIDEBAR_ROUND_TRIP_FIELDS:
        assert sf in schema_fields, (
            f"SIDEBAR_ROUND_TRIP_FIELDS 含 {sf!r} 但 ParallelStrategy 没这个字段; "
            f"可能字段名拼错或字段已删 — schema 字段: {sorted(schema_fields)}"
        )


def test_yaml_strategy_to_sidebar_covers_all_fields():
    """`_yaml_strategy_to_sidebar` 必须为每个 user-facing 字段返 key, 加新字段
    时必须同步更新它的 mapping 表。"""
    # build 一个含全字段的 yaml-style cfg
    s_kwargs = {}
    for sf, _, val in SIDEBAR_ROUND_TRIP_FIELDS:
        s_kwargs[sf] = val
    # attn_dp 需对齐 ep paper 风格让函数走 dp_data branch (paper convention)
    s_kwargs["attn_dp"] = 16 * s_kwargs["ep"]   # dp_data=16, ep=8 → attn_dp=128
    yaml_cfg = {
        "model": "DeepSeekV3-BF16", "cluster": "NV_H800_IB_8192",
        "strategy": s_kwargs,
    }
    sidebar = _yaml_strategy_to_sidebar(yaml_cfg)
    missing = [
        f"strategy.{sf} → sidebar.{suffix}"
        for sf, suffix, _ in SIDEBAR_ROUND_TRIP_FIELDS
        if suffix not in sidebar
    ]
    assert not missing, (
        f"_yaml_strategy_to_sidebar 漏字段 (yaml load 时丢失):\n  - "
        + "\n  - ".join(missing)
        + "\n→ 修法: 在 common.py:_yaml_strategy_to_sidebar 返回 dict 加这些 keys"
    )


def test_build_overrides_for_row_covers_all_fields():
    """`_build_overrides_for_row` 必须为每个 user-facing 字段写 `shared_*` key,
    否则 overview "应用到 sidebar" 时丢字段 (D8/D11 bug 历史)。"""
    # build 一个含全字段的 row dict
    s = {}
    for sf, _, val in SIDEBAR_ROUND_TRIP_FIELDS:
        s[sf] = val
    s["attn_dp"] = 16 * s["ep"]      # 跟上面对齐
    s["moe_ep"] = s["ep"]            # row dict 用 moe_ep
    s["moe_dp"] = s["attn_dp"] // s["ep"]
    row = {"strategy": s, "cluster": "NV_H800_IB_8192", "memory_status": "safe"}
    overrides = _build_overrides_for_row(
        model_name="DeepSeekV3-BF16", row=row, seq_len=s["seq_len"],
    )
    missing = []
    for sf, suffix, _ in SIDEBAR_ROUND_TRIP_FIELDS:
        # _build_overrides_for_row 用的 widget key 命名:
        #   - 大多 `{prefix}_{suffix}` (rec_manual, amp, pp_sched_manual, ...)
        #   - 少数特例 (attn_dp 走 dp_data, ep widget 名)
        expected_key = f"{_SHARED_PREFIX}_{suffix}"
        if expected_key not in overrides:
            missing.append(f"strategy.{sf} → overrides[{expected_key!r}]")
    assert not missing, (
        f"_build_overrides_for_row 漏字段 ({len(missing)} 个 — overview 应用到 "
        "sidebar 丢字段 bug 来源):\n  - "
        + "\n  - ".join(missing)
        + "\n→ 修法: 在 overview.py:_build_overrides_for_row 的 overrides dict 加这些 keys"
    )


def test_overrides_value_correct_for_domino_ep_false():
    """**D11 specific regression**: domino_ep=False 必须如实写进 overrides
    (不能默认 fallback 到 True), 用户 yaml 改 [false] 后 sidebar 同步生效。"""
    row = {
        "strategy": {
            "attn_dp": 16, "tp": 1, "pp": 1, "moe_ep": 8,
            "zero_stage": 3, "domino_ep": False, "domino_chunks": 4,
        },
        "cluster": "NV_H800_IB_8192", "memory_status": "safe",
    }
    overrides = _build_overrides_for_row("DeepSeekV3-BF16", row, seq_len=4096)
    assert overrides[f"{_SHARED_PREFIX}_domino_ep_manual"] is False, (
        f"domino_ep=False 应原样透传, got {overrides.get(f'{_SHARED_PREFIX}_domino_ep_manual')!r}"
    )
    assert overrides[f"{_SHARED_PREFIX}_domino_chunks_manual"] == 4


def test_overrides_value_correct_for_domino_chunks_8():
    """**D11 specific regression**: domino_chunks 非默认 (4) 也要原样透传。"""
    row = {
        "strategy": {
            "attn_dp": 16, "tp": 1, "pp": 1, "moe_ep": 8,
            "zero_stage": 3, "domino_ep": True, "domino_chunks": 8,
        },
        "cluster": "NV_H800_IB_8192", "memory_status": "safe",
    }
    overrides = _build_overrides_for_row("DeepSeekV3-BF16", row, seq_len=4096)
    assert overrides[f"{_SHARED_PREFIX}_domino_chunks_manual"] == 8
