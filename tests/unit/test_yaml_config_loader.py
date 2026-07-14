"""**E (2026-05)**: yaml loader regression — model / cluster / gpu_spec yaml
schema 跟 MODEL_REGISTRY / CLUSTER_REGISTRY 反序列化测试。

防止以后改 ModelConfig / ClusterConfig 字段时 yaml 跟 schema drift。 也确保
LazyRegistry 兼容 dict API (现 dashboard / tests 大量用 REGISTRY[name] /
REGISTRY.keys() 等)。
"""
from __future__ import annotations

import pytest

from llmperf.configs._yaml_loader import (
    _LazyRegistry,
    all_cluster_names,
    all_gpu_spec_names,
    all_model_names,
    load_cluster_config,
    load_gpu_spec,
    load_model_config,
)
from llmperf.configs.cluster_configs import CLUSTER_REGISTRY, ClusterConfig
from llmperf.configs.model_configs import MODEL_REGISTRY, ModelConfig


class TestYamlLoader:
    """直接 load 单个 yaml 文件, 验证 schema 反序列化。"""

    def test_load_gpu_spec_h800(self) -> None:
        spec = load_gpu_spec("H800_SXM5")
        assert spec.fp16_tflops == 989
        assert spec.fp8_tflops == 1979
        assert spec.memory_bandwidth == 3.35e12

    def test_load_gpu_spec_ascend_970dt(self) -> None:
        spec = load_gpu_spec("Ascend_970DT")
        assert spec.fp4_tflops == 15000.0
        assert spec.fp8_tflops == 7500.0
        assert spec.fp16_tflops == 3750.0
        assert spec.fp32_tflops == 57.5
        assert spec.bf16_vector_tflops == 115.0
        assert spec.bf16_vector_tflops == spec.fp32_tflops * 2
        assert spec.memory_bandwidth == 14.4e12
        assert spec.memory_capacity == 288e9
        assert spec.launch_overhead == 6.0e-06
        assert spec.pcie_bandwidth == 64e9
        assert spec.dies_per_package == 1
        assert spec.intra_package_link is None

    def test_load_model_dsv3_paper(self) -> None:
        m = load_model_config("DeepSeekV3-Paper")
        assert m.name == "DeepSeekV3-Paper"
        assert m.attn_type == "mla"
        assert m.num_layers == 61
        assert m.paper_amp_dtype == "fp8"

    def test_load_cluster_h800_8192(self) -> None:
        c = load_cluster_config("NV_H800_IB_8192")
        assert c.name == "NV_H800_IB_8192"
        assert c.total_dies == 8192
        assert c.nodes[0].gpu_specs.fp16_tflops == 989

    def test_load_cluster_ascend_970dt_8192(self) -> None:
        c = load_cluster_config("Ascend_970DT_8192")
        assert c.name == "Ascend_970DT_8192"
        assert c.total_dies == 8192
        assert c.nodes[0].gpu_type == "Ascend_970DT"
        assert c.nodes[0].gpu_specs.fp16_tflops == 3750.0
        assert c.nodes[0].gpu_specs.memory_bandwidth == 14.4e12
        assert c.topology_tiers is not None
        assert [tier.domain_size for tier in c.topology_tiers] == [64, 1024, 8192]

    def test_gpu_spec_ref_resolution(self) -> None:
        """cluster yaml 的 gpu_specs_ref 应该 resolve 到 gpu_specs/<name>.yaml。"""
        c = load_cluster_config("Ascend_950DT_8192")
        # gpu_specs_ref: Ascend_950DT → load_gpu_spec("Ascend_950DT") 应一致
        ref = load_gpu_spec("Ascend_950DT")
        assert c.nodes[0].gpu_specs.fp16_tflops == ref.fp16_tflops
        assert c.nodes[0].gpu_specs.memory_bandwidth == ref.memory_bandwidth


class TestRegistryLazy:
    """MODEL_REGISTRY / CLUSTER_REGISTRY 仍兼容 dict API。"""

    def test_model_registry_is_lazy(self) -> None:
        assert isinstance(MODEL_REGISTRY, _LazyRegistry)

    def test_cluster_registry_is_lazy(self) -> None:
        assert isinstance(CLUSTER_REGISTRY, _LazyRegistry)

    def test_dict_api_compatible(self) -> None:
        """dashboard 用 `for k in REGISTRY` / `REGISTRY[name]` / `name in REGISTRY`,
        必须全部 work。"""
        names = list(MODEL_REGISTRY)
        assert len(names) >= 8   # 8 hardcoded entries migrated
        assert "DeepSeekV3-Paper" in MODEL_REGISTRY
        assert "GLM-5.1" in MODEL_REGISTRY
        m = MODEL_REGISTRY["DeepSeekV3-BF16"]
        assert isinstance(m, ModelConfig)
        # .keys() / .values() / .items()
        assert "DeepSeekV3-Paper" in MODEL_REGISTRY.keys()
        for k, v in MODEL_REGISTRY.items():
            assert isinstance(k, str)
            assert isinstance(v, ModelConfig)

    def test_cluster_registry_api(self) -> None:
        names = list(CLUSTER_REGISTRY)
        assert len(names) >= 8
        c = CLUSTER_REGISTRY["NV_H800_IB_8192"]
        assert isinstance(c, ClusterConfig)
        assert c.total_dies == 8192

    def test_setitem_monkeypatch(self) -> None:
        """tests 经常 monkey-patch REGISTRY[key] = patched_for_test, 不该破。"""
        original = MODEL_REGISTRY["DeepSeekV3-BF16"]
        # 构造一个改了 moe_imbalance 的副本
        patched = original.model_copy(update={"moe_imbalance": 0.5})
        MODEL_REGISTRY["DeepSeekV3-BF16"] = patched
        assert MODEL_REGISTRY["DeepSeekV3-BF16"].moe_imbalance == 0.5
        # 恢复
        del MODEL_REGISTRY["DeepSeekV3-BF16"]
        assert MODEL_REGISTRY["DeepSeekV3-BF16"].moe_imbalance == original.moe_imbalance

    def test_unknown_key_raises_keyerror(self) -> None:
        with pytest.raises(KeyError, match="not in registry"):
            _ = MODEL_REGISTRY["DoesNotExist-XYZ"]

    def test_get_with_default(self) -> None:
        assert MODEL_REGISTRY.get("Nonexistent") is None
        assert MODEL_REGISTRY.get("Nonexistent", "fallback") == "fallback"


class TestYamlListings:
    """all_*_names() 返回 yaml 目录全部文件名。"""

    def test_all_gpu_specs_count(self) -> None:
        """**LL 修 (2026-05)**: 公开 gpu_specs ≥ 8 (secret/ 子目录另算)。"""
        names = all_gpu_spec_names()
        assert len(names) >= 8, f"expect ≥ 8 gpu_specs, got {names}"
        assert "H800_SXM5" in names
        assert "Ascend_950DT" in names
        assert "Ascend_970DT" in names

    def test_all_models_count(self) -> None:
        names = all_model_names()
        assert len(names) >= 8, f"expect ≥ 8 models, got {names}"
        assert "GLM-5.1" in names

    def test_all_clusters_count(self) -> None:
        """**LL 修 (2026-05)**: 公开 cluster ≥ 8 (secret/ 子目录另算)。"""
        names = all_cluster_names()
        assert len(names) >= 8, f"expect ≥ 8 clusters, got {names}"
        assert "Ascend_950DT_8192" in names
        assert "Ascend_970DT_8192" in names
        assert "NV_H800_IB_8192" in names
