"""MemoryPool + MemoryObject 基础单元测试 (EEE-1 修, 2026-05-27)。

锁住 MemoryObject lifecycle 的基础 contract:
- alloc / add_ref / release_ref 引用计数对
- 持久类型 (PARAM_SHARD / OPTIM_STATE / GRAD_SHARD) ref=0 不 free
- 短瞬类型 (ACTIVATION / PARAM_FULL / COMM_BUFFER / etc) ref=0 即 free
- swap GPU ↔ HOST 容量检查
- OOM 时 raise MemoryAllocError, 含详细 error info
"""

from __future__ import annotations

import pytest

from llmperf.core.memory_object import (
    MemoryAllocError,
    MemoryObject,
    TensorOwner,
    TensorType,
    act_name,
    grad_name,
    param_name,
)
from llmperf.core.resource_pool import MemoryPool


# ─── 命名 helper ────────────────────────────────────────────────────────


class TestNamingHelpers:
    """`act_name` / `param_name` / `grad_name` 字符串 schema 测试。"""

    def test_act_name_basic(self) -> None:
        assert act_name(42, "rmsnorm") == "L42/act_rmsnorm"

    def test_act_name_with_suffix(self) -> None:
        assert act_name(42, "gemm", "qkv_fwd") == "L42/act_gemm_qkv_fwd"

    def test_act_name_no_layer(self) -> None:
        # embedding 跨 layer (= None layer_idx)
        assert act_name(None, "embed") == "act_embed"

    def test_param_name(self) -> None:
        assert param_name(42, "attn_qkv") == "L42/param_attn_qkv"
        assert param_name(None, "embed") == "param_embed"

    def test_grad_name_shard_vs_full(self) -> None:
        assert grad_name(42, "attn_qkv") == "L42/grad_attn_qkv"
        assert grad_name(42, "attn_qkv", full=True) == "L42/grad_attn_qkv_full"


# ─── MemoryObject lifecycle ─────────────────────────────────────────────


class TestMemoryObjectLifecycle:
    """MemoryObject is_persistent / is_alive properties + 创建 default。"""

    def test_persistent_types(self) -> None:
        # PARAM_SHARD / OPTIM_STATE / GRAD_SHARD 跨 iter 活
        for ttype in (TensorType.PARAM_SHARD, TensorType.OPTIM_STATE,
                      TensorType.GRAD_SHARD):
            obj = MemoryObject(obj_id="x", tensor_type=ttype, size_bytes=1e6)
            assert obj.is_persistent

    def test_transient_types(self) -> None:
        # ACTIVATION / PARAM_FULL / GRAD_FULL / COMM_BUFFER / RECOMPUTE_TMP 短瞬
        for ttype in (TensorType.ACTIVATION, TensorType.PARAM_FULL,
                      TensorType.GRAD_FULL, TensorType.COMM_BUFFER,
                      TensorType.RECOMPUTE_TMP):
            obj = MemoryObject(obj_id="x", tensor_type=ttype, size_bytes=1e6)
            assert not obj.is_persistent

    def test_is_alive_default(self) -> None:
        obj = MemoryObject(obj_id="x", tensor_type=TensorType.ACTIVATION,
                           size_bytes=1e6)
        assert obj.is_alive
        obj.freed_at_t = 1.0
        assert not obj.is_alive


# ─── MemoryPool alloc/ref/release ───────────────────────────────────────


class TestMemoryPoolBasic:
    """MemoryPool 基础 alloc + ref + release 流程。"""

    def test_empty_pool(self) -> None:
        pool = MemoryPool(hbm_capacity=10e9, host_capacity=20e9)
        assert pool.used_bytes(TensorOwner.GPU) == 0
        assert pool.used_bytes(TensorOwner.HOST) == 0
        assert len(pool) == 0

    def test_alloc_activation_no_ref_persists(self) -> None:
        # 没 add_ref 也不 free (ref_count=0 跟 release_ref 触发 free 不同)
        pool = MemoryPool(hbm_capacity=10e9, host_capacity=20e9)
        obj = MemoryObject(obj_id="L0/act_qkv", tensor_type=TensorType.ACTIVATION,
                           size_bytes=1e9)
        pool.alloc(obj, t=0.0)
        assert pool.used_bytes(TensorOwner.GPU) == 1e9
        assert "L0/act_qkv" in pool.objects

    def test_alloc_add_ref_release_no_free(self) -> None:
        # **EEE-3 Phase 2 修**: release_ref 不立即 free (PyTorch autograd graph
        # 行为: activation 在 bwd 完成前不能 free, 由 force_cleanup_transient
        # 在 iter 末统一 free)。 此前 ref=0 立即 free 让 d2h swap 失败 (next
        # consumer 在 d2h 之前释放, swap silent fail)。
        pool = MemoryPool(hbm_capacity=10e9, host_capacity=20e9)
        obj = MemoryObject(obj_id="L0/act_qkv", tensor_type=TensorType.ACTIVATION,
                           size_bytes=1e9)
        pool.alloc(obj, t=0.0)
        pool.add_ref("L0/act_qkv")  # ref=1
        assert pool.objects["L0/act_qkv"].ref_count == 1
        pool.release_ref("L0/act_qkv", t=1.0)  # ref=0, 但不 free
        assert "L0/act_qkv" in pool.objects   # 仍活
        assert pool.objects["L0/act_qkv"].ref_count == 0
        assert pool.used_bytes(TensorOwner.GPU) == 1e9
        # force_cleanup_transient 才真 free
        pool.force_cleanup_transient(t=2.0)
        assert "L0/act_qkv" not in pool.objects
        assert pool.used_bytes(TensorOwner.GPU) == 0

    def test_persistent_not_freed_at_ref_zero(self) -> None:
        # PARAM_SHARD ref=0 也不 free (跨 iter 活)
        pool = MemoryPool(hbm_capacity=10e9, host_capacity=20e9)
        obj = MemoryObject(obj_id="L0/param_qkv", tensor_type=TensorType.PARAM_SHARD,
                           size_bytes=2e9)
        pool.alloc(obj, t=0.0)
        pool.add_ref("L0/param_qkv")
        pool.release_ref("L0/param_qkv", t=1.0)
        assert "L0/param_qkv" in pool.objects  # 仍活
        assert pool.objects["L0/param_qkv"].ref_count == 0
        assert pool.used_bytes(TensorOwner.GPU) == 2e9

    def test_multi_ref_tracking(self) -> None:
        # 多个 op consume 同 activation — ref counter 正确递减
        # EEE-3 Phase 2: 不再 ref=0 free, 留 iter 末 cleanup
        pool = MemoryPool(hbm_capacity=10e9, host_capacity=20e9)
        obj = MemoryObject(obj_id="L0/act_qkv", tensor_type=TensorType.ACTIVATION,
                           size_bytes=1e9)
        pool.alloc(obj, t=0.0)
        pool.add_ref("L0/act_qkv")  # op A consumes
        pool.add_ref("L0/act_qkv")  # op B consumes (e.g. FA 跟 residual 共用 qkv_v)
        pool.release_ref("L0/act_qkv", t=1.0)  # ref=1, 仍活
        assert pool.objects["L0/act_qkv"].ref_count == 1
        pool.release_ref("L0/act_qkv", t=2.0)  # ref=0, 但 EEE-3 不 free
        assert "L0/act_qkv" in pool.objects
        assert pool.objects["L0/act_qkv"].ref_count == 0
        # cleanup transient 真 free
        pool.force_cleanup_transient(t=3.0)
        assert "L0/act_qkv" not in pool.objects

    def test_alloc_duplicate_id_skipped(self) -> None:
        # 重复 alloc 同 obj_id (e.g. 重复 alloc PARAM_SHARD) 不重复计 bytes
        pool = MemoryPool(hbm_capacity=10e9, host_capacity=20e9)
        obj = MemoryObject(obj_id="L0/param", tensor_type=TensorType.PARAM_SHARD,
                           size_bytes=1e9)
        pool.alloc(obj, t=0.0)
        # 第二次 alloc 同 id (= 应该被 skip)
        pool.alloc(obj, t=1.0)
        assert pool.used_bytes(TensorOwner.GPU) == 1e9
        assert len(pool) == 1


# ─── OOM (MemoryAllocError) ─────────────────────────────────────────────


class TestMemoryPoolOOM:
    """alloc / swap 容量超时 raise MemoryAllocError, error info 完整。"""

    def test_alloc_oom_raises(self) -> None:
        pool = MemoryPool(hbm_capacity=2e9, host_capacity=10e9)
        obj1 = MemoryObject(obj_id="a", tensor_type=TensorType.ACTIVATION,
                            size_bytes=1.5e9)
        obj2 = MemoryObject(obj_id="b", tensor_type=TensorType.ACTIVATION,
                            size_bytes=1.0e9)
        pool.alloc(obj1, t=0.0)
        with pytest.raises(MemoryAllocError) as exc_info:
            pool.alloc(obj2, t=0.1)  # 1.5 + 1.0 = 2.5 > 2.0 cap
        err = exc_info.value
        assert err.owner == TensorOwner.GPU
        assert err.request_bytes == 1.0e9
        assert err.used_bytes == 1.5e9
        assert err.capacity == 2.0e9
        assert err.obj_id == "b"
        assert "GPU OOM" in str(err)
        assert "'b'" in str(err)

    def test_host_oom_raises(self) -> None:
        pool = MemoryPool(hbm_capacity=10e9, host_capacity=1e9)
        obj = MemoryObject(obj_id="x", tensor_type=TensorType.ACTIVATION,
                           size_bytes=1.5e9, owner=TensorOwner.HOST)
        with pytest.raises(MemoryAllocError) as exc_info:
            pool.alloc(obj, t=0.0)
        assert exc_info.value.owner == TensorOwner.HOST
        assert "HOST OOM" in str(exc_info.value)

    def test_swap_host_oom_raises(self) -> None:
        # GPU 上 obj 试 swap 到 HOST, host 容量不够 → raise
        pool = MemoryPool(hbm_capacity=10e9, host_capacity=1e9)
        obj = MemoryObject(obj_id="x", tensor_type=TensorType.ACTIVATION,
                           size_bytes=1.5e9)
        pool.alloc(obj, t=0.0)
        with pytest.raises(MemoryAllocError):
            pool.swap("x", TensorOwner.HOST, t=1.0)
        # 失败 swap 不改 owner
        assert pool.objects["x"].owner == TensorOwner.GPU


# ─── swap GPU ↔ HOST ──────────────────────────────────────────────────


class TestMemoryPoolSwap:
    """d2h / h2d swap 改 owner, 不改 size, 容量在新 owner 上检查。"""

    def test_swap_gpu_to_host(self) -> None:
        pool = MemoryPool(hbm_capacity=10e9, host_capacity=20e9)
        obj = MemoryObject(obj_id="x", tensor_type=TensorType.ACTIVATION,
                           size_bytes=1e9)
        pool.alloc(obj, t=0.0)
        assert pool.used_bytes(TensorOwner.GPU) == 1e9
        assert pool.used_bytes(TensorOwner.HOST) == 0
        pool.swap("x", TensorOwner.HOST, t=1.0)  # d2h
        assert pool.used_bytes(TensorOwner.GPU) == 0
        assert pool.used_bytes(TensorOwner.HOST) == 1e9
        assert pool.objects["x"].owner == TensorOwner.HOST

    def test_swap_host_to_gpu(self) -> None:
        pool = MemoryPool(hbm_capacity=10e9, host_capacity=20e9)
        obj = MemoryObject(obj_id="x", tensor_type=TensorType.ACTIVATION,
                           size_bytes=1e9, owner=TensorOwner.HOST)
        pool.alloc(obj, t=0.0)
        pool.swap("x", TensorOwner.GPU, t=1.0)  # h2d
        assert pool.used_bytes(TensorOwner.GPU) == 1e9
        assert pool.used_bytes(TensorOwner.HOST) == 0

    def test_swap_same_owner_noop(self) -> None:
        # swap 到自己 owner → no-op (不改容量)
        pool = MemoryPool(hbm_capacity=10e9, host_capacity=20e9)
        obj = MemoryObject(obj_id="x", tensor_type=TensorType.ACTIVATION,
                           size_bytes=1e9)
        pool.alloc(obj, t=0.0)
        pool.swap("x", TensorOwner.GPU, t=1.0)  # same as current
        assert pool.used_bytes(TensorOwner.GPU) == 1e9

    def test_swap_missing_obj_noop(self) -> None:
        pool = MemoryPool(hbm_capacity=10e9, host_capacity=20e9)
        pool.swap("missing", TensorOwner.HOST, t=0.0)  # 不 raise
        assert len(pool) == 0


# ─── force_free (iter 边界 cleanup) ─────────────────────────────────────


class TestMemoryPoolForceFree:
    """force_free 无视 ref_count + persistent — iter 末 cleanup 用。"""

    def test_force_free_persistent(self) -> None:
        pool = MemoryPool(hbm_capacity=10e9, host_capacity=20e9)
        obj = MemoryObject(obj_id="x", tensor_type=TensorType.PARAM_SHARD,
                           size_bytes=2e9)
        pool.alloc(obj, t=0.0)
        pool.add_ref("x")  # ref=1
        pool.force_free("x", t=1.0)
        assert "x" not in pool.objects
        assert pool.used_bytes(TensorOwner.GPU) == 0

    def test_force_free_missing_noop(self) -> None:
        pool = MemoryPool(hbm_capacity=10e9, host_capacity=20e9)
        pool.force_free("missing", t=0.0)  # 不 raise


# ─── ClusterConfig.host_memory_per_gpu_bytes 字段 ────────────────────────
# **(2026-05-29) 字段从 GPUSpec 移到 ClusterConfig**: host 配比是集群级属性
# (整机 NUMA), 不是 die 算力规格。 默认 192 GB; B300 cluster yaml 显式覆盖 384。


class TestClusterHostMemory:
    """host_memory_per_gpu_bytes 现在是 ClusterConfig 字段 (default 192 GB)。"""

    def test_default_192_gb(self) -> None:
        from llmperf.configs.cluster_configs import H100_8GPU
        # H100_8GPU fixture 不显式设 → 用 ClusterConfig 默认 192 GB
        assert H100_8GPU.host_memory_per_gpu_bytes == 192 * 1024**3

    def test_gpuspec_no_longer_has_field(self) -> None:
        from llmperf.configs.cluster_configs import GPUSpec
        spec = GPUSpec(
            fp16_tflops=900.0, fp32_tflops=60.0,
            memory_bandwidth=3.35e12, memory_capacity=80e9,
        )
        assert not hasattr(spec, "host_memory_per_gpu_bytes")

    def test_ascend_clusters_192_gb(self) -> None:
        """昇腾集群 host 配比统一 192 GB (用户要求, 2026-05-29)。"""
        from llmperf.configs.cluster_configs import CLUSTER_REGISTRY
        ascend = [
            n for n in CLUSTER_REGISTRY
            if n.startswith(("Atlas_", "HWJ", "Ascend_"))
        ]
        assert ascend, "should have Ascend clusters in registry"
        for name in ascend:
            cluster = CLUSTER_REGISTRY[name]
            assert cluster.host_memory_per_gpu_bytes == 192 * 1024**3, (
                f"{name} host mem should be 192 GB, got "
                f"{cluster.host_memory_per_gpu_bytes / 1024**3:.0f} GB"
            )

    def test_b300_cluster_384_gb(self) -> None:
        """B300 (Grace CPU 高 host 配比) cluster yaml 显式覆盖 384 GB。"""
        from llmperf.configs.cluster_configs import CLUSTER_REGISTRY
        if "NV_B300_IB_8192" not in CLUSTER_REGISTRY:
            import pytest
            pytest.skip("NV_B300_IB_8192 not in registry")
        cluster = CLUSTER_REGISTRY["NV_B300_IB_8192"]
        assert cluster.host_memory_per_gpu_bytes == 384 * 1024**3
