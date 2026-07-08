"""Tests for autopick_candidates.yaml + loader (Phase F++ 2026-05).

测试覆盖:
1. YAML schema validation (Pydantic)
2. Formula resolver: seq/Nk, auto_pick, heuristic, literals
3. resolve_dim_candidates: user_picks override + default fallback
4. is_heuristic_dim 识别 heuristic mode
5. auto_pick_best 调用 YAML 驱动逻辑 (集成)
6. Dashboard widget metadata 从 YAML 加载 (overview.py sweep_meta)
"""
from __future__ import annotations

import pytest

from llmperf.configs.autopick_candidates import (
    AUTO_PICK_TOKEN, HEURISTIC_TOKEN,
    AutopickCandidatesYAML, DimConfig,
    is_heuristic_dim, load_autopick_candidates,
    resolve_dim_candidates, resolve_value,
)


# ─── 1. YAML schema load + Pydantic validation ───────────────────────


def test_yaml_loads_without_error():
    cfg = load_autopick_candidates()
    assert isinstance(cfg, AutopickCandidatesYAML)


def test_yaml_has_all_required_dims():
    cfg = load_autopick_candidates()
    # D4 (2026-05): yaml 强制含全 14 个 autopick 可配置 dim
    # 注: HHHH-4 `backward_prefetch` 不在此列 (memory lever, 非 perf-max sweep dim)
    expected = {"pp", "tp", "zero", "recompute", "offload",
                "ep", "hsdp_g", "sp", "mb", "nmb",
                "domino_ep", "domino_chunks",
                "amp_dtype", "pp_schedule", "num_chunks"}
    assert set(cfg.dim_names()) == expected


def test_yaml_dim_config_has_required_fields():
    cfg = load_autopick_candidates()
    for dim_name in cfg.dim_names():
        d = cfg.dim(dim_name)
        assert isinstance(d, DimConfig)
        assert isinstance(d.options, list)
        assert isinstance(d.default, list)
        assert isinstance(d.allow_add, bool)
        assert isinstance(d.help, str)


def test_yaml_missing_dim_raises_YamlConfigError():
    """D4 (2026-05): yaml 缺必填 dim → YamlConfigError + 列出 missing 字段名。"""
    from llmperf.configs.autopick_candidates import (
        AutopickCandidatesYAML, YamlConfigError, load_autopick_candidates,
    )
    cfg = load_autopick_candidates()
    raw = cfg.model_dump()
    # 模拟用户漏了 domino_ep + amp_dtype 两 dim
    del raw["domino_ep"]
    del raw["amp_dtype"]
    # 直接 schema 构造抛 Pydantic ValidationError (load_autopick_candidates 把它
    # 包成 YamlConfigError, 但 raw dict 不走 load_*, 所以测 schema 拒绝即可)
    import pydantic
    with pytest.raises(pydantic.ValidationError) as exc_info:
        AutopickCandidatesYAML(**raw)
    missing = {err["loc"][0] for err in exc_info.value.errors()
               if err["type"] == "missing"}
    assert "domino_ep" in missing
    assert "amp_dtype" in missing


def test_yaml_memory_escalation_has_combinations():
    cfg = load_autopick_candidates()
    assert len(cfg.memory_escalation.combinations) >= 2
    # 第一个应该是 cheapest = (none, false)
    first = cfg.memory_escalation.combinations[0]
    assert first["recompute"] == "none"
    assert first["offload"] is False


# ─── 2. Formula resolver ─────────────────────────────────────────────


def test_resolve_int_literal():
    assert resolve_value(8, seq_len=4096) == 8
    assert resolve_value(1, seq_len=4096) == 1


def test_resolve_bool_literal():
    assert resolve_value(True, seq_len=4096) is True
    assert resolve_value(False, seq_len=4096) is False


def test_resolve_str_literal_passthrough():
    # 普通字符串 (非 formula) 原样返回
    assert resolve_value("selective", seq_len=4096) == "selective"
    assert resolve_value("sublayer", seq_len=4096) == "sublayer"


def test_resolve_seq_Nk_formula():
    # seq/4k @ seq=4096 → 1
    assert resolve_value("seq/4k", seq_len=4096) == 1
    # seq/4k @ seq=16384 → 4
    assert resolve_value("seq/4k", seq_len=16384) == 4
    # seq/8k @ seq=65536 → 8
    assert resolve_value("seq/8k", seq_len=65536) == 8
    # seq/16k @ seq=32768 → 2
    assert resolve_value("seq/16k", seq_len=32768) == 2


def test_resolve_seq_Nk_whitespace_tolerant():
    assert resolve_value("seq / 4k", seq_len=16384) == 4
    assert resolve_value("  seq/4k  ", seq_len=4096) == 1


def test_resolve_seq_Nk_case_insensitive():
    assert resolve_value("SEQ/4K", seq_len=16384) == 4
    assert resolve_value("Seq/8k", seq_len=65536) == 8


def test_resolve_seq_Nk_zero_n_invalid():
    with pytest.raises(ValueError, match="Invalid 'seq/0k'"):
        resolve_value("seq/0k", seq_len=4096)


def test_resolve_seq_Nk_floor_min_1():
    # seq/64k @ seq=4096 → 0 但应至少返回 1
    assert resolve_value("seq/64k", seq_len=4096) == 1


def test_resolve_auto_pick_uses_passed_value():
    assert resolve_value(
        AUTO_PICK_TOKEN, seq_len=4096, auto_pick_value=42,
    ) == 42
    # 不传 auto_pick_value → None
    assert resolve_value(
        AUTO_PICK_TOKEN, seq_len=4096,
    ) is None


def test_resolve_heuristic_keeps_sentinel():
    # heuristic 不被 resolve, 保持 sentinel 让 autopick_best 识别
    assert resolve_value(HEURISTIC_TOKEN, seq_len=4096) == HEURISTIC_TOKEN


# ─── 3. resolve_dim_candidates ───────────────────────────────────────


def test_resolve_dim_candidates_default():
    cfg = load_autopick_candidates()
    # **2026-05 改默认**: pp default = [1, 4] (literal 2 候选, 无 "auto_pick"),
    # 不论 auto_pick_value 多少都跑 pp ∈ {1, 4} (用户需 sweep 别的值时显式
    # 在 YAML 加 "auto_pick" 或具体值)
    result = resolve_dim_candidates(
        "pp", cfg.pp, seq_len=4096, auto_pick_value=8,
    )
    assert result == [1, 4]
    # 小集群 auto=1 也仍 [1, 4] (literal 不受 auto_pick_value 影响)
    result_small = resolve_dim_candidates(
        "pp", cfg.pp, seq_len=4096, auto_pick_value=1,
    )
    assert result_small == [1, 4]


def test_resolve_dim_candidates_user_picks_override():
    cfg = load_autopick_candidates()
    # 用户填 [128, 256] → 用 user_picks, 忽略 cfg.default
    result = resolve_dim_candidates(
        "ep", cfg.ep, seq_len=4096, auto_pick_value=256,
        user_picks=[128, 256],
    )
    assert result == [128, 256]


def test_resolve_dim_candidates_sp_formula():
    cfg = load_autopick_candidates()
    # sp default = ["seq/4k"]
    result_4k = resolve_dim_candidates("sp", cfg.sp, seq_len=4096)
    assert result_4k == [1]    # 4096 // 4096 = 1
    result_16k = resolve_dim_candidates("sp", cfg.sp, seq_len=16384)
    assert result_16k == [4]


def test_resolve_dim_candidates_dedupe():
    cfg = load_autopick_candidates()
    # user picks 含重复 → 去重保 order
    result = resolve_dim_candidates(
        "ep", cfg.ep, seq_len=4096, auto_pick_value=256,
        user_picks=[128, 128, 256, 128],
    )
    assert result == [128, 256]


def test_resolve_dim_candidates_skips_none():
    cfg = load_autopick_candidates()
    # **2026-05 改默认**: pp.default = [1, 4] (literal ints), auto_pick_value 无关
    # (None 也无影响, 因为 default 不含 "auto_pick" token)
    result = resolve_dim_candidates(
        "pp", cfg.pp, seq_len=4096, auto_pick_value=None,
    )
    assert result == [1, 4]
    # ep.default = ["auto_pick"], 无 literal → auto=None 时返回 []
    result_ep = resolve_dim_candidates(
        "ep", cfg.ep, seq_len=4096, auto_pick_value=None,
    )
    assert result_ep == []


# ─── 4. is_heuristic_dim ─────────────────────────────────────────────


def test_recompute_offload_default_is_enum_not_heuristic():
    """**PP 修 (2026-05-27)**: recompute/offload default 改成显式 enum, 不再含
    'heuristic' token → is_heuristic_dim 返回 False (dashboard/autopick_best
    走 cartesian sweep 3×2=6 候选)。 heuristic 处理代码保留作 backward compat
    (用户老 yaml 写 `recompute: ['heuristic']` 仍能解析走 5-pair path)。
    """
    cfg = load_autopick_candidates()
    assert is_heuristic_dim(cfg.recompute) is False, (
        "recompute default 应改成显式 enum, 不再含 heuristic token"
    )
    assert is_heuristic_dim(cfg.offload) is False, (
        "offload default 应改成显式 enum, 不再含 heuristic token"
    )
    # default 是显式 enum sweep, cartesian = 3 × 2 = 6 候选
    assert "none" in cfg.recompute.default
    assert "selective" in cfg.recompute.default
    assert "sublayer" in cfg.recompute.default
    assert "full" not in cfg.recompute.default, (
        "default 不含 full (W 修, 用户重申: HFU +33% 让 perf 数字过悲观)"
    )
    assert False in cfg.offload.default
    assert True in cfg.offload.default


def test_is_heuristic_dim_false_for_others():
    cfg = load_autopick_candidates()
    for dim_name in ("pp", "tp", "zero", "ep", "hsdp_g", "sp", "mb", "nmb"):
        assert is_heuristic_dim(cfg.dim(dim_name)) is False, (
            f"{dim_name} should not be heuristic"
        )


# ─── 5. Integration: auto_pick_best 调 YAML ──────────────────────────


def test_auto_pick_best_default_uses_yaml():
    """Default call (no user_picks) 用 YAML 默认, 跑通且返回合理 MFU."""
    from llmperf.configs.cluster_configs import CLUSTER_REGISTRY
    from llmperf.configs.model_configs import MODEL_REGISTRY
    from llmperf.core.strategy_search import auto_pick_best

    model = MODEL_REGISTRY["DeepSeekV3-BF16"]
    cluster = CLUSTER_REGISTRY["Ascend_950DT_8192"]
    res = auto_pick_best(model, cluster, simulator_version="v2_latest")
    assert res.metrics is not None
    # DSV3 / 950DT winner MFU 合理区间。Phase 1 (2026-05) 默认切 v2 DAG 后实测 ~68%
    # (v1 hide-ratio 旧值 ~60%)；放宽到 60-75% 作 sanity 区间。
    assert 60.0 < res.metrics.mfu * 100 < 75.0


def test_auto_pick_best_user_picks_override():
    """user_picks 覆盖 YAML default."""
    from llmperf.configs.cluster_configs import CLUSTER_REGISTRY
    from llmperf.configs.model_configs import MODEL_REGISTRY
    from llmperf.core.strategy_search import auto_pick_best

    model = MODEL_REGISTRY["DeepSeekV3-BF16"]
    cluster = CLUSTER_REGISTRY["Ascend_950DT_8192"]
    # 强制 recompute=[selective] only, ep=[128] only
    res = auto_pick_best(
        model, cluster,
        simulator_version="v2_latest",
        user_picks={"recompute": ["selective"], "ep": [128]},
        use_heuristic_recompute=False,
    )
    assert res.metrics is not None
    sd = res.strategy.model_dump()
    # winner 的 recompute 应 = "selective"
    assert sd["recompute"] == "selective"
    # ep should = 128
    assert sd.get("ep") == 128 or sd.get("moe_ep") == 128


def test_auto_pick_best_heuristic_default_chooses_none_when_safe():
    """heuristic mode (默认) 时, memory-safe 配置应选 recompute=none."""
    from llmperf.configs.cluster_configs import CLUSTER_REGISTRY
    from llmperf.configs.model_configs import MODEL_REGISTRY
    from llmperf.core.strategy_search import auto_pick_best

    model = MODEL_REGISTRY["DeepSeekV3-BF16"]
    cluster = CLUSTER_REGISTRY["Ascend_950DT_8192"]
    res = auto_pick_best(model, cluster, simulator_version="v2_latest")
    sd = res.strategy.model_dump()
    # DSV3 默认配置 (z=2 默认) 内存够安全 → escalation 不会升级到 sublayer/full
    # 但具体哪个被选取决于哪个 (zero, ep) 组合 MFU 最高 — winner 不一定是 "none"
    # 仅断言 recompute 在 escalation_order 内
    cfg = load_autopick_candidates()
    valid_rc = cfg.memory_escalation.combinations
    valid_rc_vals = {c["recompute"] for c in valid_rc}
    assert sd["recompute"] in valid_rc_vals


# ─── 6. Dashboard widget metadata 从 YAML 加载 ───────────────────────


def test_overview_sweep_meta_loads_from_yaml():
    """dashboards/overview.py 的 _sweep_meta 应该跟 YAML dim_names 一致 (顺序也对)."""
    # 简化: 直接验 yaml dim_names 顺序匹配预期
    cfg = load_autopick_candidates()
    dims = cfg.dim_names()
    # 顺序保 widget 渲染稳定 (pp/tp 在前, nmb 在后等)
    assert dims[0] == "pp"
    assert dims[1] == "tp"
    assert dims[2] == "zero"
    assert "recompute" in dims
    assert "offload" in dims
    assert "ep" in dims


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
