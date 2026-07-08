"""Dashboard 运行时 wrapper — 注入 dashboard 专属的 session 默认。

设计：dashboards 与 CLI 共用 `llmperf.cli.run.run_simulation`，唯一区别是
**dashboard 默认开启 HBM contention + per-tensor memory lifecycle**（CLI 为了
跑得快默认关）。各 dashboard 模块 `from llmperf.dashboards._runtime import
run_simulation` 而非直接 import `cli.run`，就是为了套这层默认注入。

**simulator_version 不在这里注入**：`cli.run.run_simulation` 自身默认即
`DEFAULT_VERSION`（= `v2_latest`，唯一活跃仿真路径），wrapper 无需重复设置。
（历史上这里会注入 `v2_latest` 并支持 sidebar 选历史 revision / 强制 v1 对账；
v1 已移除、且暂无历史 revision，故删除该冗余逻辑。）

**为什么不直接 monkey-patch `llmperf.cli.run.run_simulation`**：
`from X import Y` 在模块导入时就 bind 了 Y，事后 patch `X.Y` 不影响已 import 的
模块；包一层 wrapper 最干净。

**dashboard 专属默认**（从 streamlit session_state 读，sidebar 可覆盖）：
- `v2_enable_hbm_contention` (bool, default **True**): Phase F+ 共享资源 contention
  时间步进 (HBM + PCIe + tier_link fair share)。开启后 timeline tab 末尾显示
  「资源利用率时序」section。无并发时 stretch=1，数字与 off 路径一致。
- `v2_enable_memory_lifecycle` (bool, default = autopick yaml `runtime` 配置):
  per-tensor MemoryObject lifecycle。
"""

from __future__ import annotations

from typing import Any

from llmperf.cli.run import run_simulation as _cli_run_simulation

# dashboard 默认开 HBM contention（CLI 默认关，为了快）。无并发时 stretch=1，
# 数字与 off 路径一致（实测 DSV3-Paper × H800: 两路径 iter 都是 4484ms）。
_DEFAULT_HBM_CONTENTION = True


def run_simulation(cfg: dict[str, Any]):
    """Dashboard wrapper：在 cfg 上补 dashboard 专属默认 (contention / lifecycle)，
    再调 `cli.run.run_simulation`（simulator_version 由它自己默认成 `v2_latest`）。

    cfg 覆盖优先级 (高→低)：caller 显式 cfg key > streamlit session_state >
    module / yaml default。
    """
    # 不修改 caller 的 dict，复制一份再操作
    cfg = dict(cfg)

    # HBM contention：dashboard 默认 True；sidebar toggle 写 session_state 后读取
    if "v2_enable_hbm_contention" not in cfg:
        try:
            import streamlit as st
            cfg["v2_enable_hbm_contention"] = bool(
                st.session_state.get(
                    "v2_enable_hbm_contention", _DEFAULT_HBM_CONTENTION,
                )
            )
        except Exception:  # noqa: BLE001
            cfg["v2_enable_hbm_contention"] = _DEFAULT_HBM_CONTENTION

    # **EEE-5 + EEE-6b + MMM 修 (2026-05-28)** + **CCCC 修 (2026-05-28)**:
    # per-tensor MemoryObject lifecycle toggle.
    # **优先级 (高→低)**: cfg dict key > session_state > autopick yaml `runtime`
    # config > False。CCCC: BBBB 修后 lifecycle 路径在 ZeRO-2/3 不再 grad 累爆 →
    # autopick yaml `runtime.enable_memory_lifecycle_in_autopick: true` 默认开
    # (跟 PyTorch FSDP profiler 物理粒度一致), 用户 sidebar toggle 仍可 opt-out。
    if "v2_enable_memory_lifecycle" not in cfg:
        # yaml runtime default (CCCC: autopick 路径默认 on)
        try:
            from llmperf.configs.autopick_candidates import load_autopick_candidates
            _yaml_default = bool(
                load_autopick_candidates().runtime.enable_memory_lifecycle_in_autopick
            )
        except Exception:  # noqa: BLE001
            _yaml_default = False
        try:
            import streamlit as st
            cfg["v2_enable_memory_lifecycle"] = bool(
                st.session_state.get("v2_enable_memory_lifecycle", _yaml_default)
            )
        except Exception:  # noqa: BLE001
            cfg["v2_enable_memory_lifecycle"] = _yaml_default

    # 调 cli.run.run_simulation；它内部按 cfg["simulator_version"] (缺省 = v2_latest)
    # 路由到 simulator_dag。
    return _cli_run_simulation(cfg)


__all__ = ["run_simulation"]
