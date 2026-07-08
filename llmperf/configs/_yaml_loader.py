"""**E (2026-05) 重构**: Model / Cluster / GPUSpec 从 hardcoded Python 改为 YAML
文件加载, 让其他人 (跨团队 / 跨进程) 可以直接加 yaml 文件扩展模型/集群, 不需要
合入代码。

目录布局:
```
llmperf/configs/yaml/
  gpu_specs/   *.yaml   # 共享 GPUSpec (by name, e.g. H800_SXM5, Ascend_950DT)
  models/      *.yaml   # ModelConfig 一个文件 一个 model
  clusters/    *.yaml   # ClusterConfig 一个文件 一个 cluster (引用 gpu_specs ref)
```

设计原则:
- **简单**: 每个 yaml 就是对应 Pydantic model 的 model_dump() 序列化, 直接
  `cls(**yaml.safe_load(text))` 还原。 字段名 / 嵌套结构 1:1 不做转换。
- **GPUSpec 共享**: cluster yaml 用 `gpu_specs_ref: H800_SXM5` 引用
  gpu_specs/H800_SXM5.yaml, 不重复定义。 也可 inline 用 `gpu_specs: {...}`。
- **Lazy load**: REGISTRY 第一次访问时扫目录加载, 之后 cache。
- **用户自定义**: 用户可加 yaml 到任一目录, 命名 `<name>.yaml`, 启动时
  自动注册。 用户也可设环境变量 `LLMPERF_EXTRA_CONFIG_DIR` 指向额外目录
  (公司内部 device spec 不入仓), loader 合并两源。
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any, TYPE_CHECKING

import yaml

if TYPE_CHECKING:
    from llmperf.configs.cluster_configs import ClusterConfig, GPUSpec, NodeSpec
    from llmperf.configs.model_configs import ModelConfig


# 默认 yaml 根目录 (本仓内置 yaml)
_BUILTIN_ROOT = Path(__file__).parent / "yaml"

# 用户额外目录 (env var, 不在仓内, 让公司内部自定义 spec 不污染 PR)
_EXTRA_ENV_VAR = "LLMPERF_EXTRA_CONFIG_DIR"


def _yaml_dirs(subdir: str) -> list[Path]:
    """Return list of dirs to scan for `<subdir>/*.yaml` (builtin + secret + user-extra).

    **LL 修 (2026-05)**: 加 `<subdir>/secret/` 子目录扫, 配合 `.gitignore` 让
    保密硬件 yaml 文件放 `secret/` 内不入 git。 secret 目录不存在时 loader 自动
    skip (clone 用户没 secret 目录, 不破), 持有方在本地放 yaml 后立即生效。
    """
    base = _BUILTIN_ROOT / subdir
    dirs = [base, base / "secret"]
    extra = os.environ.get(_EXTRA_ENV_VAR)
    if extra:
        extra_path = Path(extra) / subdir
        dirs.extend([extra_path, extra_path / "secret"])
    # 过滤不存在目录 (避免 _scan_yaml_files 内 is_dir check 错过 secret)
    return [d for d in dirs if d.is_dir()]


def _scan_yaml_files(subdir: str) -> list[Path]:
    """List all .yaml files under any registered subdir."""
    out: list[Path] = []
    for d in _yaml_dirs(subdir):
        if d.is_dir():
            out.extend(sorted(d.glob("*.yaml")))
    return out


# ──────────────── GPUSpec loader ────────────────

@lru_cache(maxsize=None)
def load_gpu_spec(name: str) -> GPUSpec:
    """Load GPUSpec from `gpu_specs/<name>.yaml`."""
    from llmperf.configs.cluster_configs import GPUSpec

    for d in _yaml_dirs("gpu_specs"):
        path = d / f"{name}.yaml"
        if path.is_file():
            with path.open(encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            # 移除 yaml 里的 'name' 元数据 (GPUSpec schema 无 name 字段)
            data.pop("name", None)
            return GPUSpec(**data)
    raise FileNotFoundError(
        f"GPUSpec '{name}' not found in any yaml dir: "
        f"{[str(d) for d in _yaml_dirs('gpu_specs')]}"
    )


def all_gpu_spec_names() -> list[str]:
    """List all available GPUSpec names (one per yaml file)."""
    return sorted({p.stem for p in _scan_yaml_files("gpu_specs")})


# ──────────────── Cluster loader ────────────────

def _resolve_cluster_yaml(data: dict) -> dict:
    """处理 cluster yaml 里的 `gpu_specs_ref` (引用 gpu_specs/<name>.yaml)。

    转成 inline `gpu_specs` dict 让 NodeSpec(**node) 直接构造。
    若 yaml 已 inline `gpu_specs`, 直接用。
    """
    nodes = data.get("nodes", [])
    for node in nodes:
        if "gpu_specs_ref" in node and "gpu_specs" not in node:
            ref = node.pop("gpu_specs_ref")
            spec = load_gpu_spec(ref)
            node["gpu_specs"] = spec.model_dump()
    return data


@lru_cache(maxsize=None)
def load_cluster_config(name: str) -> ClusterConfig:
    """Load ClusterConfig from `clusters/<name>.yaml`."""
    from llmperf.configs.cluster_configs import ClusterConfig

    for d in _yaml_dirs("clusters"):
        path = d / f"{name}.yaml"
        if path.is_file():
            with path.open(encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            data = _resolve_cluster_yaml(data)
            return ClusterConfig(**data)
    raise FileNotFoundError(
        f"Cluster '{name}' not found in any yaml dir: "
        f"{[str(d) for d in _yaml_dirs('clusters')]}"
    )


def all_cluster_names() -> list[str]:
    """List all available cluster names (one per yaml file)."""
    return sorted({p.stem for p in _scan_yaml_files("clusters")})


# ──────────────── Model loader ────────────────

@lru_cache(maxsize=None)
def load_model_config(name: str) -> ModelConfig:
    """Load ModelConfig from `models/<name>.yaml`."""
    from llmperf.configs.model_configs import ModelConfig

    for d in _yaml_dirs("models"):
        path = d / f"{name}.yaml"
        if path.is_file():
            with path.open(encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            return ModelConfig(**data)
    raise FileNotFoundError(
        f"Model '{name}' not found in any yaml dir: "
        f"{[str(d) for d in _yaml_dirs('models')]}"
    )


def all_model_names() -> list[str]:
    """List all available model names (one per yaml file)."""
    return sorted({p.stem for p in _scan_yaml_files("models")})


# ──────────────── Lazy registry dict ────────────────

class _LazyRegistry:
    """Dict-like view that lazily loads from yaml on first access.

    Mimics the old `MODEL_REGISTRY` / `CLUSTER_REGISTRY` dict API:
      - REGISTRY["name"]
      - "name" in REGISTRY
      - list(REGISTRY.keys()) / .values() / .items()
      - len(REGISTRY)
    """

    def __init__(self, list_fn, load_fn, kind: str) -> None:
        self._list_fn = list_fn
        self._load_fn = load_fn
        self._kind = kind   # for error messages
        # **测试兼容**: 允许 in-memory override / patch (`REGISTRY[key] = obj`),
        # 用 dict 存覆盖, 查 key 时先看覆盖再 fallback yaml load
        self._overrides: dict[str, Any] = {}

    def __getitem__(self, key: str) -> Any:
        if key in self._overrides:
            return self._overrides[key]
        try:
            return self._load_fn(key)
        except FileNotFoundError:
            raise KeyError(
                f"{self._kind} '{key}' not in registry. "
                f"Available: {self._list_fn()[:5]}{'...' if len(self._list_fn()) > 5 else ''}"
            ) from None

    def __setitem__(self, key: str, value: Any) -> None:
        """允许测试 / runtime monkey-patch 覆盖 yaml 值 (e.g. monkey-patch
        `MODEL_REGISTRY['DeepSeekV3-BF16'] = patched_for_test`)."""
        self._overrides[key] = value

    def __delitem__(self, key: str) -> None:
        """删 in-memory override (yaml 文件不动)。"""
        self._overrides.pop(key, None)

    def __contains__(self, key: object) -> bool:
        if not isinstance(key, str):
            return False
        return key in self._overrides or key in self._list_fn()

    def __iter__(self):
        # 合并 overrides + yaml names, dedup
        seen = set()
        for k in self._overrides:
            seen.add(k)
            yield k
        for k in self._list_fn():
            if k not in seen:
                yield k

    def __len__(self) -> int:
        return len(set(self._overrides) | set(self._list_fn()))

    def keys(self):
        return list(self)

    def values(self):
        return [self[k] for k in self.keys()]

    def items(self):
        return [(k, self[k]) for k in self.keys()]

    def get(self, key: str, default: Any = None) -> Any:
        try:
            return self.__getitem__(key)
        except KeyError:
            return default
