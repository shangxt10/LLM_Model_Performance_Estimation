"""Dashboard smoke test：每个 streamlit dashboard 都能 render 不抛异常。

用 streamlit AppTest 批量跑每个 dashboard 文件 + 统一 app.py，验证：
- 没 Python 异常 (at.exception)
- 没 import error
- 主要 widget 能渲染（subheader 存在）

不严格要求 at.error 为空 — 某些 dashboard (overview) 在跑无效配置时会
合法地 st.error()，只要不抛异常即可。

历次"显存分解 tab 打不开"事件都是 dashboard render 时抛异常导致整个页面
挂掉。这个 smoke test 在每次提交前能拦下来。
"""

from __future__ import annotations

import pytest
from streamlit.testing.v1 import AppTest

# 单独 dashboard 文件 (每个都能独立 streamlit run)。fast smoke 跑 < 2s/dashboard。
SINGLE_DASHBOARDS = [
    "memory",
    "simulator",
    "timeline",
    "pp",
    "op",
    "comm",
    "comm_breakdown",
    "model_info",
    # 'sweep'/'overview'/'cluster_info'/'strategy' 启动跑 autopick_best
    # 全 sweep, 每个 5-20s, 在 SLOW_DASHBOARDS 单独 mark slow 跑 (E1 2026-05):
    #   - cluster_info: 启动跑 6 reference model × autopick_best ≈ 18s
    #   - strategy: 启动跑 tp×pp sweep ≈ 9s
    # Smoke test 应该秒级, 慢的 dashboard 启动行为不该塞主 test loop
]

SLOW_DASHBOARDS = ["sweep", "overview", "cluster_info", "strategy"]


@pytest.mark.parametrize("dashboard", SINGLE_DASHBOARDS)
def test_dashboard_renders_without_exception(dashboard: str) -> None:
    """每个 dashboard 单独 run，不应抛 Python 异常.

    timeout=90s: cluster_info 跑 6 个参考模型 × autopick_best,
    NMB sweep 后 autopick 时长翻倍 (~6s/model), 6 模型 ~40s 接近原 30s 超时上限,
    bump 到 90s 保 backwoard safety margin。
    """
    at = AppTest.from_file(
        f"llmperf/dashboards/{dashboard}.py",
        default_timeout=90,
    ).run()
    assert not at.exception, (
        f"{dashboard}.py 抛异常：{at.exception}"
    )
    # 至少有一个 subheader (大多数 dashboard 都有)
    assert len(at.subheader) >= 1 or len(at.title) >= 1, (
        f"{dashboard}.py 没渲染任何 subheader/title"
    )


@pytest.mark.slow
@pytest.mark.parametrize("dashboard", SLOW_DASHBOARDS)
def test_slow_dashboard_renders_without_exception(dashboard: str) -> None:
    """sweep / overview 跑得慢但要确保不抛异常 (运行 `pytest -m slow` 触发)."""
    at = AppTest.from_file(
        f"llmperf/dashboards/{dashboard}.py",
        default_timeout=180,
    ).run()
    assert not at.exception, (
        f"{dashboard}.py 抛异常：{at.exception}"
    )


@pytest.mark.slow
def test_unified_app_renders_all_tabs() -> None:
    """统一 app.py（9 个 tab）能完整 render，不抛异常.

    历次"显存分解 tab 打不开"事件就是 app.py 渲染时某 tab 抛异常导致整页
    挂掉。这条测试保证不再 regress。

    标 slow 因为 9 个 tab 都要 render，Python 3.10 / 慢机器 上常 > 180s。
    用 `pytest -m slow` 显式触发。
    """
    at = AppTest.from_file(
        "llmperf/dashboards/app.py",
        default_timeout=600,        # 10 min 兜底
    ).run()
    assert not at.exception, f"app.py 抛异常：{at.exception}"
    # 至少 memory/simulator/timeline 三个核心 tab 都 render 了
    subheaders = " ".join(str(s.value) for s in at.subheader)
    assert "memory_model" in subheaders or "显存" in subheaders, (
        f"memory tab 没 render；subheaders = {subheaders[:200]}"
    )
    assert "simulator" in subheaders.lower() or "仿真" in subheaders, (
        f"simulator tab 没 render；subheaders = {subheaders[:200]}"
    )


def test_memory_dashboard_with_each_recompute_mode() -> None:
    """memory dashboard 在每种 recompute mode 下都能 render 不抛异常.

    上次 commit 加 'sublayer' mode 后，确认所有 mode 都不会触发 dashboard
    crash（即便 OOM 也只是 swap/oom 状态显示，不抛异常）。
    """
    for mode in ["none", "selective", "sublayer", "full", "fine_grained"]:
        at = AppTest.from_file(
            "llmperf/dashboards/memory.py",
            default_timeout=30,
        )
        at.session_state["mem_rec"] = mode
        at.run()
        assert not at.exception, (
            f"memory dashboard 在 recompute={mode} 下抛异常：{at.exception}"
        )


def test_simulator_dashboard_manual_override_each_recompute() -> None:
    """simulator manual override 模式下每种 recompute mode 都能 render."""
    for mode in ["none", "selective", "sublayer", "full"]:
        at = AppTest.from_file(
            "llmperf/dashboards/simulator.py",
            default_timeout=30,
        )
        at.session_state["sim_auto"] = False
        at.session_state["sim_rec"] = mode
        at.run()
        assert not at.exception, (
            f"simulator dashboard 在 manual override + recompute={mode} 下抛异常"
        )
