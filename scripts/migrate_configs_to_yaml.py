"""**E1 (2026-05)**: 一次性把 hardcoded Python registry 导出成 yaml。

跑一次, 把 model_configs.py / cluster_configs.py 里现有的 entries 序列化到
llmperf/configs/yaml/{gpu_specs,models,clusters}/<name>.yaml, 之后就可以
删 Python hardcoded entries, 改为 lazy yaml load。

用法: `python scripts/migrate_configs_to_yaml.py`
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

# 强制用 repo 内的 llmperf, 不是 pip-installed (避免老版本 shadow)
_REPO = Path(__file__).parent.parent
sys.path.insert(0, str(_REPO))

import yaml

from llmperf.configs import cluster_configs as cc
from llmperf.configs import model_configs as mc
from llmperf.configs.cluster_configs import (
    CLUSTER_REGISTRY,
    ClusterConfig,
    GPUSpec,
)
from llmperf.configs.model_configs import MODEL_REGISTRY, ModelConfig

YAML_ROOT = Path(__file__).parent.parent / "llmperf" / "configs" / "yaml"


def _dump(data: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False, allow_unicode=True, default_flow_style=False)
    print(f"  wrote {path.relative_to(Path.cwd()) if path.is_relative_to(Path.cwd()) else path}")


def dump_gpu_specs() -> dict[int, str]:
    """Dump all *_SPECS variables in cluster_configs to yaml/gpu_specs/<name>.yaml.

    Return dict id(spec) → name for cluster nodes 替换。
    """
    print("\n=== GPU specs ===")
    id_to_name: dict[int, str] = {}
    for var_name in dir(cc):
        if not var_name.endswith("_SPECS"):
            continue
        obj = getattr(cc, var_name)
        if not isinstance(obj, GPUSpec):
            continue
        # var_name 通常 H800_SXM5_SPECS → name = H800_SXM5
        name = var_name[: -len("_SPECS")]
        # 但有些 spec 命名不一致 (ASCEND_A3_DIE_SPECS → Ascend_A3_die,
        # ASCEND_950DT_SPECS → Ascend_950DT)
        # 简化: 用 var_name 去掉 _SPECS, lowercase 首字符特殊处理 — 跟现有
        # cluster_configs op_model._UTIL_TABLE keys 对齐 (e.g. Ascend_950DT)
        # 用一个 mapping 表覆盖特例
        manual_map = {
            "H100_SXM5": "H100_SXM5",
            "H800_SXM5": "H800_SXM5",
            "H200_SXM5": "H200_SXM5",
            "B200_SXM5": "B200_SXM5",
            "B300_SXM": "B300_SXM",
            "A100_SXM4_80G": "A100_SXM4_80G",
            "ASCEND_A3_DIE": "Ascend_A3_die",
            "ASCEND_950DT": "Ascend_950DT",
            "ASCEND_950DT_144G": "Ascend_950DT_144G",
            "ASCEND_950PR_432T": "Ascend_950PR_432T",
            "ASCEND_950PR_378T": "Ascend_950PR_378T",
            "HWJ690": "HWJ690",
            "ASCEND_960_9T0_270G": "Ascend_960_9T0_270G",
            "ASCEND_960_2T4_192G": "Ascend_960_2T4_192G",
        }
        canonical = manual_map.get(name, name)
        id_to_name[id(obj)] = canonical
        data = obj.model_dump(exclude_none=False)
        # 加个 name 元数据方便人读 (loader 会 .pop 掉)
        data = {"name": canonical, **data}
        _dump(data, YAML_ROOT / "gpu_specs" / f"{canonical}.yaml")
    return id_to_name


def dump_models() -> None:
    print("\n=== Models ===")
    for name, model in MODEL_REGISTRY.items():
        data = model.model_dump(exclude_none=False)
        # ModelConfig.name 已存在
        _dump(data, YAML_ROOT / "models" / f"{name}.yaml")


def dump_clusters(gpu_spec_id_to_name: dict[int, str]) -> None:
    print("\n=== Clusters ===")
    for name, cluster in CLUSTER_REGISTRY.items():
        data = cluster.model_dump(exclude_none=False)
        # 把 nodes[i].gpu_specs (inline dict) 替换成 gpu_specs_ref 引用,
        # 避免每 cluster yaml 重复 GPU spec 长 dict
        for node in data.get("nodes", []):
            orig_spec_id = id(cluster.nodes[data["nodes"].index(node)].gpu_specs)
            if orig_spec_id in gpu_spec_id_to_name:
                node.pop("gpu_specs", None)
                node["gpu_specs_ref"] = gpu_spec_id_to_name[orig_spec_id]
            # else: keep inline (rare)
        _dump(data, YAML_ROOT / "clusters" / f"{name}.yaml")


def main() -> None:
    print(f"YAML_ROOT = {YAML_ROOT}")
    gpu_id_map = dump_gpu_specs()
    dump_models()
    dump_clusters(gpu_id_map)
    print("\n[OK] Done. Inspect yaml files, then delete hardcoded entries.")


if __name__ == "__main__":
    main()
