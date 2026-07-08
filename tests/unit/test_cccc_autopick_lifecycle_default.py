"""CCCC 修 (2026-05-28): autopick path 默认开 v2 lifecycle (via yaml runtime config)。

锁定:
1. autopick_candidates.yaml 含 `runtime.enable_memory_lifecycle_in_autopick: true`
2. AutopickCandidatesYAML schema 含 RuntimeConfig 字段, default=True
3. `_runtime.py` `run_simulation` 在 cfg 没 v2_enable_memory_lifecycle 时, 用 yaml runtime
   config 当 default (而不是硬编码 False)

优先级: cfg > session_state > yaml runtime > False。
"""

from __future__ import annotations


class TestAutopickLifecycleDefault:
    def test_yaml_runtime_field_default_true(self) -> None:
        """yaml runtime.enable_memory_lifecycle_in_autopick 默认 True。"""
        from llmperf.configs.autopick_candidates import load_autopick_candidates
        cfg = load_autopick_candidates()
        assert cfg.runtime.enable_memory_lifecycle_in_autopick is True, (
            "BBBB 修后 lifecycle 路径不再 OOM 偏严, autopick yaml 默认应 True"
        )

    def test_runtime_config_schema_has_field(self) -> None:
        """RuntimeConfig pydantic model 含 enable_memory_lifecycle_in_autopick 字段。"""
        from llmperf.configs.autopick_candidates import RuntimeConfig
        rc = RuntimeConfig()
        assert hasattr(rc, "enable_memory_lifecycle_in_autopick")
        # schema 字段 default = False (yaml override 为 True)
        assert RuntimeConfig().enable_memory_lifecycle_in_autopick is False, (
            "schema default 应 False (后向兼容老 yaml 不含 runtime section), "
            "实际 yaml 已设 True"
        )

    def test_runtime_explicit_false_overrides(self) -> None:
        """显式 False 覆盖 schema default。"""
        from llmperf.configs.autopick_candidates import RuntimeConfig
        rc = RuntimeConfig(enable_memory_lifecycle_in_autopick=False)
        assert rc.enable_memory_lifecycle_in_autopick is False

    def test_runtime_explicit_true(self) -> None:
        from llmperf.configs.autopick_candidates import RuntimeConfig
        rc = RuntimeConfig(enable_memory_lifecycle_in_autopick=True)
        assert rc.enable_memory_lifecycle_in_autopick is True


class TestRuntimeInjection:
    """`_runtime.py:run_simulation` 注入 v2_enable_memory_lifecycle 优先级。"""

    def test_cfg_explicit_value_wins(self, monkeypatch) -> None:
        """cfg 显式 key 优先 — 即使 yaml runtime 为 True, cfg=False 仍走 False。"""
        from llmperf.dashboards import _runtime as rt

        captured = {}

        def fake_cli(cfg):
            captured.update(cfg)
            return ("val", "result", "metrics")

        monkeypatch.setattr(rt, "_cli_run_simulation", fake_cli)
        cfg_in = {
            "model": "m", "cluster": "c", "strategy": {},
            "v2_enable_memory_lifecycle": False,   # 显式 False
        }
        rt.run_simulation(cfg_in)
        assert captured.get("v2_enable_memory_lifecycle") is False, (
            "cfg 显式 False 应胜过 yaml runtime True"
        )

    def test_yaml_runtime_default_used_when_no_cfg_key(self, monkeypatch) -> None:
        """cfg 没 key 且 session_state 无值时, yaml runtime 默认胜出。"""
        from llmperf.dashboards import _runtime as rt

        captured = {}

        def fake_cli(cfg):
            captured.update(cfg)
            return ("val", "result", "metrics")

        monkeypatch.setattr(rt, "_cli_run_simulation", fake_cli)
        cfg_in = {"model": "m", "cluster": "c", "strategy": {}}   # no v2_enable_memory_lifecycle
        rt.run_simulation(cfg_in)
        # yaml 默认 True (CCCC 加 runtime.enable_memory_lifecycle_in_autopick: true)
        assert captured.get("v2_enable_memory_lifecycle") is True, (
            f"CCCC: yaml runtime default True 应胜出 (BBBB 后 lifecycle 路径已 fit),"
            f" got cfg.v2_enable_memory_lifecycle={captured.get('v2_enable_memory_lifecycle')}"
        )
