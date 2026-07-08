"""autopick 候选维度 YAML 加载 + formula resolver (Phase F++ 重构, 2026-05)。

**Source of truth**: `llmperf/configs/autopick_candidates.yaml`

**用途**:
- `llmperf.core.strategy_search.auto_pick_best` 读 YAML 决定候选枚举
- `llmperf.dashboards.overview` 读 YAML 渲染 widget

**Formula support (简单版)**:
- `"auto_pick"` → 运行时 resolve 成 `auto_pick(model, cluster)` 返回的对应维度值
- `"heuristic"` → 仅 recompute/offload, 保留 sentinel; autopick_best 见到走
  `memory_escalation.combinations` 顺序找首个 memory-safe 组合
- `"seq/Nk"` → `seq_len // (N * 1024)` (e.g. "seq/4k" 当 seq_len=16384 → 4)
- literal (int/bool/str) → 直接用

不支持 Python eval (用户决定保持简单)。
"""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field


# ─── Pydantic schema ─────────────────────────────────────────────────


class HeuristicConfig(BaseModel):
    """OOM-driven escalation 描述 (仅 recompute / offload 用)."""
    escalation_order: list[Any]
    description: str = ""


class DimConfig(BaseModel):
    """单维度候选配置."""
    options: list[Any] = Field(default_factory=list)
    default: list[Any] = Field(default_factory=list)
    allow_add: bool = False
    help: str = ""
    heuristic: HeuristicConfig | None = None


class MemoryEscalation(BaseModel):
    """recompute × offload 组合 escalation 顺序."""
    combinations: list[dict[str, Any]]


class RuntimeConfig(BaseModel):
    """**CCCC 修 (2026-05-28)**: 全局 v2 simulator 运行选项, 给 autopick / dashboard
    当默认值用。 用户在 sidebar toggle / cfg yaml 显式设 key 时覆盖。

    优先级 (高到低): cfg dict key > session_state > runtime yaml > False。
    """
    # 是否在 autopick path 默认开 per-tensor MemoryObject lifecycle (BBBB 后
    # ZeRO-2/3 grad shard 正确, lifecycle 不再 OOM 偏严)。
    enable_memory_lifecycle_in_autopick: bool = False


class AutopickCandidatesYAML(BaseModel):
    """完整 YAML schema.

    **D4 (2026-05): yaml 强制含全 autopick 可配置 dim**, 否则 Pydantic
    raise ValidationError → load_autopick_candidates() 转 YamlConfigError。
    防止 yaml 默认 [auto_pick] 跟 autopick 实际填法分裂。
    """
    pp: DimConfig
    tp: DimConfig
    zero: DimConfig
    recompute: DimConfig
    offload: DimConfig
    ep: DimConfig
    hsdp_g: DimConfig
    sp: DimConfig
    mb: DimConfig
    nmb: DimConfig
    # D4: domino_ep + amp_dtype + pp_schedule + num_chunks (autopick 实际填的)
    domino_ep: DimConfig
    domino_chunks: DimConfig
    amp_dtype: DimConfig
    pp_schedule: DimConfig
    num_chunks: DimConfig
    # 注: HHHH-4 `backward_prefetch` 不在 autopick sweep (memory lever, 非 perf-max
    # 维度); ParallelStrategy 字段直接设, 不经 autopick cartesian。
    memory_escalation: MemoryEscalation
    # CCCC (2026-05-28): runtime simulator flags (optional, 后向兼容默认 RuntimeConfig())
    runtime: RuntimeConfig = Field(default_factory=RuntimeConfig)

    def dim(self, name: str) -> DimConfig:
        """Get DimConfig by name (typed access)."""
        return getattr(self, name)

    def dim_names(self) -> list[str]:
        """All dim names in YAML order (matches widget render order)."""
        return ["pp", "tp", "zero", "recompute", "offload",
                "ep", "hsdp_g", "sp", "mb", "nmb",
                # D4 (2026-05) 5 个新 dim
                "domino_ep", "domino_chunks",
                "amp_dtype", "pp_schedule", "num_chunks"]


# ─── Loader ──────────────────────────────────────────────────────────


_YAML_PATH = Path(__file__).parent / "autopick_candidates.yaml"


class YamlConfigError(ValueError):
    """autopick_candidates.yaml 配置不完整 / schema 不匹配。

    D4 (2026-05): yaml 必须含所有 autopick 可配置 dim, 否则 raise 这个错。
    dashboard 启动时 catch 转 st.error + st.stop, 用户明确知道缺哪些字段。
    """


@lru_cache(maxsize=1)
def load_autopick_candidates() -> AutopickCandidatesYAML:
    """加载 + 缓存 YAML config. 模块 import 时不立即加载（lazy on first call）.

    **D4**: yaml 缺任何必填 dim → raise YamlConfigError (Pydantic
    ValidationError 友好包装), 给清晰的"缺哪些字段"提示。
    """
    if not _YAML_PATH.exists():
        raise FileNotFoundError(
            f"autopick_candidates.yaml 未找到: {_YAML_PATH}"
        )
    with open(_YAML_PATH, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    try:
        return AutopickCandidatesYAML(**raw)
    except Exception as e:
        # Pydantic ValidationError 信息很详细但 dashboard 用户难看, 提取 missing
        # 字段给友好错。其它错 (yaml syntax 等) 也包装一下。
        missing_fields: list[str] = []
        try:
            from pydantic import ValidationError
            if isinstance(e, ValidationError):
                for err in e.errors():
                    if err.get("type") == "missing":
                        loc = err.get("loc") or ()
                        if loc:
                            missing_fields.append(str(loc[0]))
        except Exception:  # noqa: BLE001
            pass
        if missing_fields:
            raise YamlConfigError(
                f"autopick_candidates.yaml 缺以下必填 dim: "
                f"{missing_fields}。\n"
                f"yaml 必须含全部 autopick 可配置维度, 否则 yaml/autopick "
                f"行为分裂 (yaml 默认 [auto_pick] 但 autopick 实际填别的)。\n"
                f"path: {_YAML_PATH}"
            ) from e
        raise YamlConfigError(
            f"autopick_candidates.yaml schema 错误:\n{e}\n"
            f"path: {_YAML_PATH}"
        ) from e


# ─── Formula resolver ────────────────────────────────────────────────


# "seq/4k" / "seq/8k" / "seq/16k" / "seq/64k" 等
_SEQ_FRAC_RE = re.compile(r"^\s*seq\s*/\s*(\d+)\s*k\s*$", re.IGNORECASE)

# Sentinel 字符串保留, 不当 formula 处理
HEURISTIC_TOKEN = "heuristic"
AUTO_PICK_TOKEN = "auto_pick"


def resolve_value(
    raw: Any, *,
    seq_len: int,
    auto_pick_value: Any = None,
) -> Any:
    """Resolve special tokens 到具体值。

    Args:
        raw: 来自 YAML 的原始值 (int / bool / str / formula string)
        seq_len: 当前 simulation 的 seq_len (用于 "seq/Nk" formula)
        auto_pick_value: 调用方预算好的 `auto_pick()` 单值 (用于 "auto_pick" token)

    Returns:
        Resolved value. "heuristic" sentinel **保持原样** (autopick_best 见到走
        escalation path)。
    """
    if not isinstance(raw, str):
        # int / bool / 其它字面量 直接返回
        return raw

    s = raw.strip()

    # Sentinel: heuristic 保留
    if s == HEURISTIC_TOKEN:
        return HEURISTIC_TOKEN

    # auto_pick → 用 caller 传的值
    if s == AUTO_PICK_TOKEN:
        return auto_pick_value   # 可能 None, 表示该维度 auto_pick 无值

    # seq/Nk → seq_len // (N * 1024)
    m = _SEQ_FRAC_RE.match(s)
    if m:
        n = int(m.group(1))
        if n <= 0:
            raise ValueError(f"Invalid 'seq/{n}k' (N must be > 0): {s}")
        return max(1, seq_len // (n * 1024))

    # 其它字符串 (e.g. "selective", "sublayer") 直接返回
    return s


def resolve_dim_candidates(
    dim: str,
    cfg: DimConfig,
    *,
    seq_len: int,
    auto_pick_value: Any = None,
    user_picks: list | None = None,
) -> list:
    """Resolve 该维度的实际候选值列表。

    优先级:
    1. user_picks 非空 → 用 user_picks (resolve formulas 后)
    2. 否则 → 用 cfg.default (resolve formulas 后)

    Returns: list of resolved values. None 值会被过滤; "heuristic" 保留 (调用方
    根据该 sentinel 决定是否走 escalation path)。
    """
    source = user_picks if user_picks else cfg.default
    resolved: list = []
    seen: set = set()  # dedupe (preserve order)
    for raw in source:
        v = resolve_value(raw, seq_len=seq_len, auto_pick_value=auto_pick_value)
        if v is None:
            continue
        # tuple/list 不 hashable, 转 str dedupe key
        key = v if isinstance(v, (int, str, bool, float)) else str(v)
        if key in seen:
            continue
        seen.add(key)
        resolved.append(v)
    return resolved


def is_heuristic_dim(cfg: DimConfig) -> bool:
    """该维度的默认是否走 heuristic mode (= cfg.default 含 'heuristic')."""
    return any(
        isinstance(v, str) and v.strip() == HEURISTIC_TOKEN
        for v in cfg.default
    )


__all__ = [
    "HeuristicConfig",
    "DimConfig",
    "MemoryEscalation",
    "RuntimeConfig",
    "AutopickCandidatesYAML",
    "load_autopick_candidates",
    "resolve_value",
    "resolve_dim_candidates",
    "is_heuristic_dim",
    "HEURISTIC_TOKEN",
    "AUTO_PICK_TOKEN",
]
