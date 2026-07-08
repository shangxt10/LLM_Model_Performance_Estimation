"""AAAA 修 (2026-05-28): comm 类 op (a2a/AR/AG/RS) output 是 in-place sync,
simulator alloc 时 size=0 (alias), 不重复 count GPU/host bytes。

Bug: 之前 EEE-2b/d 给 comm node 加 outputs obj_id (e.g. `act_moe_a2a_dispatched_chunkN`)
让 simulator alloc 当独立 obj 算 used_bytes, 跟 compute node 产的 `act_moe_dispatched`
double-counted。 用户 strategy (DSV3 domino_chunks=4) 多算 8 a2a chunk obj × 1 GB
fallback × 58 MoE layer ≈ 464 GB 全是虚的, 让 GPU+Host peak 370 GB (vs single-iter
物理 ~115 GB), strategy 物理本来可 fit 但 simulator OOM。

修后: comm output size=0, GPU peak 95.93→77.63 GB, Host peak 274.88→94.16 GB,
strategy 不再 OOM, 跟物理一致。
"""

from __future__ import annotations


class TestCommNoDoubleCount:
    """comm op output 不该重复 count GPU/host bytes (in-place sync 物理)。"""

    def test_alltoall_output_size_zero(self) -> None:
        """alltoall comm node output alloc 后 obj.size_bytes == 0 (alias 标记)。"""
        from llmperf.core.memory_object import (
            MemoryObject, TensorOwner, TensorType,
        )
        from llmperf.core.resource_pool import MemoryPool
        from llmperf.core.simulator_dag import _on_op_activate

        # Mock comm node (alltoall)
        class _FakeNode:
            node_id = "test/L0/a2a"
            op_class = "alltoall"
            node_type = "comm"
            inputs = ("L0/act_in",)
            outputs = ("L0/act_a2a_out",)
            extras = {"mem_write_bytes": 1e9}
            phase = "fwd"

        pool = MemoryPool(hbm_capacity=100e9, host_capacity=200e9)
        # pre-alloc input
        pool.alloc(MemoryObject(
            obj_id="L0/act_in", tensor_type=TensorType.ACTIVATION,
            size_bytes=1e9, owner=TensorOwner.GPU,
        ), t=0.0)
        used_before = pool.used_bytes(TensorOwner.GPU)
        _on_op_activate(_FakeNode(), pool, t_start=1.0)
        used_after = pool.used_bytes(TensorOwner.GPU)
        # alltoall output 不该增 used_bytes (alias)
        assert used_after == used_before, (
            f"AAAA: alltoall output 不该占新 GPU bytes, "
            f"used_before={used_before/1e9:.2f}GB after={used_after/1e9:.2f}GB"
        )
        # output obj 应在 mem_pool, size=0 + alias_in_place=True
        assert "L0/act_a2a_out" in pool.objects
        out_obj = pool.objects["L0/act_a2a_out"]
        assert out_obj.size_bytes == 0
        assert out_obj.extras.get("alias_in_place") is True

    def test_compute_op_output_normal_alloc(self) -> None:
        """compute op output 仍走正常 alloc (size > 0), 不被 AAAA 影响。"""
        from llmperf.core.memory_object import (
            MemoryObject, TensorOwner, TensorType,
        )
        from llmperf.core.resource_pool import MemoryPool
        from llmperf.core.simulator_dag import _on_op_activate

        class _FakeComputeNode:
            node_id = "test/L0/gemm"
            op_class = "gemm"
            node_type = "compute"
            inputs = ("L0/act_in",)
            outputs = ("L0/act_gemm_out",)
            extras = {"mem_write_bytes": 5e8}
            phase = "fwd"
            mem_bytes = 1e9

        pool = MemoryPool(hbm_capacity=100e9, host_capacity=200e9)
        pool.alloc(MemoryObject(
            obj_id="L0/act_in", tensor_type=TensorType.ACTIVATION,
            size_bytes=1e9, owner=TensorOwner.GPU,
        ), t=0.0)
        used_before = pool.used_bytes(TensorOwner.GPU)
        _on_op_activate(_FakeComputeNode(), pool, t_start=1.0,
                        per_layer_activation_bytes=1e9)
        used_after = pool.used_bytes(TensorOwner.GPU)
        # compute op output 应增加 GPU bytes
        assert used_after > used_before, (
            f"compute op output 应占 GPU bytes, used_before={used_before} after={used_after}"
        )

    def test_dsv3_pp1_z2_offload_domino_fits(self) -> None:
        """端到端: 用户 strategy (DSV3 pp=1 z=2 sublayer offload domino_chunks=4)
        修后应 fit (GPU peak < 96 GB, Host peak < 275 GB, no OOM)。"""
        from llmperf.configs.cluster_configs import CLUSTER_REGISTRY
        from llmperf.configs.model_configs import MODEL_REGISTRY
        from llmperf.core.compute_graph_v2 import build_v2_graph
        from llmperf.core.simulator_dag import V2RunOptions, run_dag_with_contention
        from llmperf.core.strategy_validator import ParallelStrategy
        from llmperf.models.op_model import OpModel

        model = MODEL_REGISTRY["DeepSeekV3-Paper"]
        cluster = CLUSTER_REGISTRY["Ascend_950DT_8192"]
        strategy = ParallelStrategy(
            attn_dp=8192, tp=1, pp=1, sp=1, ep=256, attn_tp=1,
            moe_tp=1, moe_ep=256, moe_shared_tp=1, dense_ffn_tp=1, moe_dp=32,
            pp_schedule="dualpipe", num_chunks=1,
            zero_stage=2, recompute="sublayer", amp_dtype="fp8",
            offload_activations=True, domino_ep=True, domino_chunks=4,
            micro_batch=1, num_microbatches=1, seq_len=4096,
        )
        op = OpModel(cluster.nodes[0].gpu_specs, gpu_type=cluster.nodes[0].gpu_type)
        dag = build_v2_graph(model, cluster, strategy, op, stage_idx=0, mb_idx=0,
                             enable_memory_lifecycle=True)
        opts = V2RunOptions(
            enable_hbm_contention=True, enable_memory_lifecycle=True,
            per_layer_activation_bytes=1e9, max_concurrent_layers=88,
        )
        res = run_dag_with_contention(dag, cluster, opts=opts)
        oom = (res.breakdown or {}).get("oom_deadlock")
        assert oom is None or oom == 0.0, (
            f"AAAA: 修后 user strategy 不应 OOM, got oom_deadlock={oom}"
        )
        mh = list(res.memory_occupancy_history)
        host_h = list(res.host_memory_history)
        if mh:
            peak_gpu = max(d for _, _, d in mh) / 1e9
            assert peak_gpu < 96, (
                f"AAAA: GPU peak 应 < 96 GB (cap), got {peak_gpu:.2f} GB"
            )
        if host_h:
            peak_host = max(d for _, _, d in host_h) / 1e9
            assert peak_host < 275, (
                f"AAAA: Host peak 应 < 275 GB (cap), got {peak_host:.2f} GB"
            )
