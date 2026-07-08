"""Simulator version registry — 集中管理 v2_latest / v2_r1_* / v2_r2_* 等命名。

**设计意图**：v2 simulator 仍在迭代，每次大改如果直接覆盖会丢历史对账能力。
通过版本名 + revision 标签让旧 snapshot 可以并存。

## 命名约定

| 版本名 | 含义 |
|---|---|
| `v2_latest` | **当前最准的 v2** (默认且唯一活跃路径), 跟随 main 分支 simulator_dag.py 演进 |
| `v2` | 向后兼容 alias → `v2_latest` (旧 YAML/CLI/tests 不破) |
| `v2_r1_xxxx` | 历史 revision (xxxx = 描述, 如 `v2_r1_pre_hbm_contention`) |
| `v2_r2_xxxx` | 同上, 第二次大改前的快照 |

## 使用

```python
from llmperf.core.simulator_versions import (
    resolve_version, is_v2, KNOWN_VERSIONS, DEFAULT_VERSION,
)

# 用户输入的版本名（可能是 alias）→ 解析成 canonical 名
canonical = resolve_version("v2")  # → "v2_latest"
canonical = resolve_version("v2_latest")  # → "v2_latest"

# 判断走 v2 simulator (含历史 revision)
if is_v2(canonical):
    ...
```

## 新增历史 snapshot 的步骤

1. 在 `llmperf/core/` 复制 `simulator_dag.py` 为 `simulator_dag_r1_xxxx.py` (冻结当前代码)
2. 在本文件 `_V2_REVISIONS` 加 `"v2_r1_xxxx"` → import 路径
3. `cli/run.py` 的路由按 `resolve_version` 后的 canonical 走对应模块
4. 跑 calibration sweep 拿 baseline 数字, 写到 `doc/calibration/calibration_2026Q2.md`

**当前状态**: 只有 `v2_latest`, 无历史 revision (Phase F+ 之后才会出现首个 freeze 点)。
"""

from __future__ import annotations


# v2 最准最新的版本
V2_LATEST = "v2_latest"
# **v2 成为唯一可达路径**：CLI / scripts / golden tests / dashboard 默认全 v2_latest。
# v1 (hide-ratio) 已物理移除；resolve_version 仍显式拒绝 "v1" 并给清晰迁移提示。
DEFAULT_VERSION = V2_LATEST

# alias map：用户写 "v2" → 自动转 "v2_latest"
_ALIASES: dict[str, str] = {
    "v2": V2_LATEST,
}

# 已注册的 v2 历史 revision (key = canonical 名, value = 描述)
# 新增 snapshot 时在这里登记 + 在 cli/run.py 的路由分支加 import
_V2_REVISIONS: dict[str, str] = {
    V2_LATEST: "Phase F MVP HBM contention + Phase F+ P0/P1 修正 (current main)",
    # 例：
    # "v2_r1_pre_hbm_contention": "Phase D 末快照，无 HBM contention，无 outer-loop 修正",
    # "v2_r2_pre_dualpipe_fix":   "Phase F+ P1 前 DualPipe outer 公式 (representative_stage=0)",
}

# 所有已知（可解析）版本 = v2 所有 revision。v1 已移除（resolve_version 显式拒绝）。
KNOWN_VERSIONS: list[str] = list(_V2_REVISIONS.keys())


def resolve_version(name: str | None) -> str:
    """把用户输入版本名 (含 alias) 解析成 canonical 名。

    Args:
        name: 用户写的版本名 ("v2" / "v2_latest" / None)
    Returns:
        canonical name (在 KNOWN_VERSIONS 里)
    Raises:
        ValueError: 输入了未知版本名，或已移除的 "v1"。
    """
    if name is None:
        return DEFAULT_VERSION
    # alias resolve
    resolved = _ALIASES.get(name, name)
    # v1 已移除 → 专门报错（区别于"未知版本"，给清晰迁移提示）
    if name == "v1" or resolved == "v1":
        raise ValueError(
            "simulator_version 'v1' 已移除（hide-ratio 模型废弃）。"
            "请用 'v2_latest'（或 alias 'v2'）。"
        )
    if resolved not in KNOWN_VERSIONS:
        raise ValueError(
            f"未知 simulator_version: {name!r} (resolved={resolved!r}). "
            f"已知版本: {KNOWN_VERSIONS}, alias: {list(_ALIASES.keys())}"
        )
    return resolved


def is_v2(name: str) -> bool:
    """是否走 v2 simulator (含所有历史 revision)。"""
    resolved = resolve_version(name)
    return resolved in _V2_REVISIONS


def list_visible_choices() -> list[str]:
    """给 CLI / sidebar 用的版本名列表 (含 alias 让用户能输 "v2")。v1 已移除。"""
    return list(_V2_REVISIONS.keys()) + list(_ALIASES.keys())


__all__ = [
    "V2_LATEST",
    "DEFAULT_VERSION",
    "KNOWN_VERSIONS",
    "resolve_version",
    "is_v2",
    "list_visible_choices",
]
