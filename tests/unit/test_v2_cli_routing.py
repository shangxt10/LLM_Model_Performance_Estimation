"""cli/run.run_simulation + strategy_search.auto_pick_best 的
simulator_version 路由 / 默认 / v2 path 端到端可跑性 / HBM contention flag。

**Phase 1 (2026-05-29)**: v1 hide-ratio 模型已移除，v2 成为唯一活跃仿真路径。

确保：
1. cfg["simulator_version"] 缺失 → 走 **v2_latest** (CLI/script/test 默认)。
   dashboard 经 `dashboards/_runtime.py` wrapper 也走同一默认 (不再单独注入 version)。
2. cfg["simulator_version"]="v1" → 抛 ValueError（已移除，给清晰迁移提示）
3. cfg["simulator_version"]="v2" → alias 自动 resolve 到 "v2_latest"
4. cfg["simulator_version"]="v2_latest" → canonical 名直接路由
5. cfg["simulator_version"]="unknown_xx" → 抛 ValueError
6. cfg["simulator_version"]="v2" + v2_enable_hbm_contention → v2 path 走 Phase F
   contention 调度，extras 含 v2_hbm_stretch
7. auto_pick_best simulator_version 参数透传到所有候选 (默认 v2_latest)
"""
from __future__ import annotations

import pytest

from llmperf.cli.run import run_simulation


def _dsv3_winner_cfg() -> dict:
    return {
        "model": "DeepSeekV3-BF16",
        "cluster": "Ascend_950DT_8192",
        "strategy": {
            "attn_dp": 8192, "tp": 1, "pp": 1, "ep": 256, "sp": 1,
            "zero_stage": 3, "recompute": "selective", "amp_dtype": "bf16",
            "pp_schedule": "1f1b", "num_microbatches": 1, "seq_len": 4096,
            "micro_batch": 1,
            "attn_tp": 1, "moe_tp": 1, "moe_ep": 256, "moe_shared_tp": 1,
            "dense_ffn_tp": 1, "hsdp_group_size": 64,
        },
    }


def test_default_path_runs_v2():
    """缺 simulator_version → 走 v2_latest（v2 成为唯一活跃默认）。"""
    cfg = _dsv3_winner_cfg()
    val, result, metrics = run_simulation(cfg)
    assert val.legal
    # v2 path 经过 convert_v1_graph_to_dag → comm node extras 含 v2_resolved_scope
    comm_nodes = [e for e in result.timeline if e.node_type == "comm"]
    assert any("v2_resolved_scope" in e.extras for e in comm_nodes), (
        "默认应走 v2 → comm node 应带 v2_resolved_scope"
    )


def test_explicit_v1_raises():
    """显式 simulator_version='v1' → ValueError（hide-ratio 模型已移除）。"""
    cfg = _dsv3_winner_cfg()
    cfg["simulator_version"] = "v1"
    with pytest.raises(ValueError, match="已移除"):
        run_simulation(cfg)


def test_dashboard_runtime_routes_v2():
    """dashboard wrapper (_runtime.run_simulation) 走 cli.run 默认 = v2_latest。

    Phase 1 后 wrapper 不再单独注入 simulator_version（cli.run 自身默认即
    DEFAULT_VERSION=v2_latest）。这里校验 wrapper 存在 + 默认就是 v2。
    """
    from llmperf.core.simulator_versions import DEFAULT_VERSION, V2_LATEST
    from llmperf.dashboards import _runtime as rt
    assert callable(rt.run_simulation)
    assert DEFAULT_VERSION == V2_LATEST


def test_v2_alias_resolves_to_v2_latest():
    """simulator_version='v2' → alias 自动 resolve 成 'v2_latest' (向后兼容)。"""
    cfg_alias = _dsv3_winner_cfg()
    cfg_alias["simulator_version"] = "v2"
    cfg_canonical = _dsv3_winner_cfg()
    cfg_canonical["simulator_version"] = "v2_latest"
    _, r_alias, _ = run_simulation(cfg_alias)
    _, r_canonical, _ = run_simulation(cfg_canonical)
    # alias 跟 canonical 应该完全一致
    assert r_alias.iter_time == pytest.approx(r_canonical.iter_time)


def test_unknown_simulator_version_raises():
    """未知版本名 → raise ValueError (从 resolve_version 抛)。"""
    cfg = _dsv3_winner_cfg()
    cfg["simulator_version"] = "v999_imaginary"
    with pytest.raises(ValueError, match="未知 simulator_version"):
        run_simulation(cfg)


def test_simulator_versions_registry():
    """注册表暴露的 API 正确（Phase 1: v2 唯一活跃路径，'v1' 不可解析）。"""
    from llmperf.core.simulator_versions import (
        DEFAULT_VERSION, V2_LATEST, is_v2, resolve_version,
    )
    # Phase 1: CLI/script/test/dashboard 默认全 V2_LATEST
    assert DEFAULT_VERSION == V2_LATEST
    assert V2_LATEST == "v2_latest"
    # alias resolve
    assert resolve_version("v2") == V2_LATEST
    assert resolve_version("v2_latest") == V2_LATEST
    assert resolve_version(None) == DEFAULT_VERSION   # = V2_LATEST
    # "v1" 已移除 → resolve 抛 ValueError（区别于"未知版本"，给清晰迁移提示）
    with pytest.raises(ValueError, match="已移除"):
        resolve_version("v1")
    # is_v2 仍可用
    assert is_v2("v2")
    assert is_v2("v2_latest")


def test_v2_path_runs_and_marks_extras():
    """simulator_version='v2' 跑通；timeline extras 含 v2_resolved_scope (Phase D)。"""
    cfg = _dsv3_winner_cfg()
    cfg["simulator_version"] = "v2"
    val, result, metrics = run_simulation(cfg)
    assert val.legal
    # v2 path 经过 convert_v1_graph_to_dag → comm node extras 含 v2_resolved_scope
    comm_nodes = [e for e in result.timeline if e.node_type == "comm"]
    assert any("v2_resolved_scope" in e.extras for e in comm_nodes), (
        "v2 path comm node 应该走过 placement 反推填 v2_resolved_scope"
    )
    # metrics 可消费（schema 兼容）
    assert metrics.iter_time > 0
    assert 0 < metrics.mfu < 2.0   # MFU 合理范围（允许 > 100% if FP8 训练）


def test_v2_with_hbm_contention_flag():
    """simulator_version='v2' + v2_enable_hbm_contention → extras 含 v2_hbm_stretch。"""
    cfg = _dsv3_winner_cfg()
    cfg["simulator_version"] = "v2"
    cfg["v2_enable_hbm_contention"] = True
    val, result, _ = run_simulation(cfg)
    assert val.legal
    # Phase F path → 大部分 compute node 应该带 v2_hbm_stretch
    compute_nodes = [e for e in result.timeline if e.node_type == "compute"]
    n_with_stretch = sum(
        1 for e in compute_nodes if "v2_hbm_stretch" in e.extras
    )
    assert n_with_stretch >= 1, (
        f"v2+HBM contention 应该让 compute node 带 v2_hbm_stretch；"
        f"实际 {n_with_stretch}/{len(compute_nodes)} 个有"
    )


def test_auto_pick_best_simulator_version_param_exists():
    """auto_pick_best 有 simulator_version 参数，默认 v2_latest (v1 已移除)。"""
    import inspect
    from llmperf.core.simulator_versions import V2_LATEST
    from llmperf.core.strategy_search import auto_pick_best
    sig = inspect.signature(auto_pick_best)
    assert "simulator_version" in sig.parameters
    assert "v2_enable_hbm_contention" in sig.parameters
    # Phase 1: 默认 v2_latest（v1 已移除，传 "v1" 会让 resolve_version 报错）
    assert sig.parameters["simulator_version"].default == V2_LATEST


def test_auto_pick_best_v2_runs():
    """auto_pick_best(simulator_version='v2') 跑通（少量候选）。"""
    from llmperf.configs.cluster_configs import CLUSTER_REGISTRY
    from llmperf.configs.model_configs import MODEL_REGISTRY
    from llmperf.core.strategy_search import auto_pick_best
    res = auto_pick_best(
        MODEL_REGISTRY["DeepSeekV3-BF16"],
        CLUSTER_REGISTRY["Ascend_950DT_8192"],
        pp_mode="force_on",   # 减少候选数加速
        simulator_version="v2",
    )
    assert res.strategy is not None
    assert res.metrics is not None
    assert res.metrics.iter_time > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
