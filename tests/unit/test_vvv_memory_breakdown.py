"""VVV 修 (2026-05-28): HBM 容量 lane tooltip 加 tensor 类型分布。

锁定两个不变量:
1. `_collect_gpu_bytes_by_prefix` 把 mem_pool GPU obj 按 obj_id prefix 分组 (跟 TTT
   OOM dump 一致); HOST 端 obj 不计 (只看 GPU 累)
2. `run_dag_with_contention` 返回的 `memory_occupancy_breakdown` 跟
   `memory_occupancy_history` 同长度且 1-1 平行 (dashboard tooltip render 依赖)
"""

from __future__ import annotations


from llmperf.core.memory_object import MemoryObject, TensorOwner, TensorType
from llmperf.core.resource_pool import MemoryPool
from llmperf.core.simulator_dag import _collect_gpu_bytes_by_prefix


class TestCollectGpuBytesByPrefix:
    """`_collect_gpu_bytes_by_prefix(mem_pool)` 按 obj_id 前缀分类聚合 GPU bytes。"""

    def test_empty_pool_returns_all_zero_labels(self) -> None:
        """**VVV 二修 (2026-05-28) + HHHH-followup (2026-05-29)**: 空 pool 仍
        return 7 类 label (= 0G), 让 dashboard tooltip 始终展示完整对比
        (用户反馈: 即使数值 0 也要显示, 不能因 "数据缺失" 而隐藏)。 7 类 = HHHH
        全套: act/grad_act/param_full/param_shard/grad/optim_state/_nccl_buf__。"""
        pool = MemoryPool(hbm_capacity=10e9, host_capacity=20e9)
        bd = _collect_gpu_bytes_by_prefix(pool)
        assert set(bd.keys()) == {
            "act_* (fwd-persist)", "grad_act_*",
            "param_full_* (ZeRO-3 AG)", "param_* (shard)",
            "grad_* (param-grad)",
            "optim_state_* (Adam/Muon)", "_nccl_buf__* (transient)",
        }
        assert all(v == 0.0 for v in bd.values()), f"空 pool 7 类应全 0: {bd}"

    def test_none_pool_returns_empty(self) -> None:
        # lifecycle 关 / 老路径 mem_pool=None 时
        assert _collect_gpu_bytes_by_prefix(None) == {}

    def test_act_param_grad_classification(self) -> None:
        """act_*, param_full_*, grad_*, grad_act_* 各归对应 label。
        **HHHH-followup (2026-05-29)**: 改用 tensor_type 准确分类, PARAM_FULL 跟
        PARAM_SHARD 分开 (vs 老版本一律 'param_*')。"""
        pool = MemoryPool(hbm_capacity=100e9, host_capacity=200e9)
        for obj_id, ttype, size in [
            ("L0/act_qkv", TensorType.ACTIVATION, 1e9),
            ("L1/act_fa_out", TensorType.ACTIVATION, 2e9),
            ("L0/param_full_attn", TensorType.PARAM_FULL, 3e9),
            ("L0/grad_attn", TensorType.GRAD_SHARD, 4e9),
            ("L0/grad_act_qkv", TensorType.ACTIVATION, 0.5e9),
        ]:
            pool.alloc(MemoryObject(obj_id=obj_id, tensor_type=ttype, size_bytes=size), t=0.0)
        bd = _collect_gpu_bytes_by_prefix(pool)
        assert bd["act_* (fwd-persist)"] == 3e9     # 2 个 act_*
        assert bd["param_full_* (ZeRO-3 AG)"] == 3e9   # HHHH-3: PARAM_FULL 独立
        assert bd["grad_* (param-grad)"] == 4e9
        assert bd["grad_act_*"] == 0.5e9

    def test_host_obj_not_counted(self) -> None:
        """HOST owner 的 obj 不在 GPU 分布里 (host 内存 lane 单独跟踪)。"""
        pool = MemoryPool(hbm_capacity=100e9, host_capacity=200e9)
        pool.alloc(MemoryObject(
            obj_id="L0/act_qkv", tensor_type=TensorType.ACTIVATION,
            size_bytes=1e9, owner=TensorOwner.GPU,
        ), t=0.0)
        pool.alloc(MemoryObject(
            obj_id="L0/act_offloaded", tensor_type=TensorType.ACTIVATION,
            size_bytes=10e9, owner=TensorOwner.HOST,
        ), t=0.0)
        bd = _collect_gpu_bytes_by_prefix(pool)
        # 只算 GPU 端 1 GB, host 10 GB 不计
        assert bd["act_* (fwd-persist)"] == 1e9
        assert "other" not in bd  # host obj 不进 "other"

    def test_comm_buffer_classified_to_nccl_bucket(self) -> None:
        """**HHHH-followup (2026-05-29)**: COMM_BUFFER (含 NCCL `_nccl_buf__` 命名)
        归 `_nccl_buf__* (transient)` 分类, 不再 fallback 'other'。"""
        pool = MemoryPool(hbm_capacity=10e9, host_capacity=20e9)
        pool.alloc(MemoryObject(
            obj_id="_nccl_buf__mb0/L0/zero3_ag_fwd",
            tensor_type=TensorType.COMM_BUFFER,
            size_bytes=0.5e9,
        ), t=0.0)
        bd = _collect_gpu_bytes_by_prefix(pool)
        assert bd["_nccl_buf__* (transient)"] == 0.5e9
        assert bd.get("other", 0) == 0


class TestMemoryOccupancyBreakdownParallel:
    """`run_dag_with_contention` 返回的 memory_occupancy_breakdown 跟
    memory_occupancy_history 平行 (dashboard tooltip render 依赖)。"""

    def test_lifecycle_on_breakdown_parallel(self) -> None:
        """Lifecycle 路径: breakdown list 跟 history list 同长度。"""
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
            zero_stage=3, recompute="sublayer", amp_dtype="bf16",
            offload_activations=False,
            domino_ep=False, domino_chunks=1,
            micro_batch=1, num_microbatches=4, seq_len=4096,
        )
        op = OpModel(cluster.nodes[0].gpu_specs, gpu_type=cluster.nodes[0].gpu_type)
        dag = build_v2_graph(
            model, cluster, strategy, op, stage_idx=0, mb_idx=0,
            enable_memory_lifecycle=True,
        )
        opts = V2RunOptions(
            enable_hbm_contention=True, enable_memory_lifecycle=True,
            per_layer_activation_bytes=1e9, max_concurrent_layers=88,
        )
        res = run_dag_with_contention(dag, cluster, opts=opts)
        mh = list(res.memory_occupancy_history)
        bd = list(res.memory_occupancy_breakdown)
        assert len(mh) == len(bd), f"平行 list 长度不一致: mh={len(mh)} vs bd={len(bd)}"
        assert len(mh) > 0, "lifecycle on 应至少有 1 个 segment"
        # 找 peak 的 breakdown, 应该有 act_* (fwd-persist) 占大头 (pp=1 + sublayer)
        peak_idx = max(range(len(mh)), key=lambda i: mh[i][2])
        peak_bd = bd[peak_idx]
        assert peak_bd, "peak segment breakdown 不应为空"
        # OOM 时 act_* 是 fwd-persist 主因, 是用户 hover tooltip 要看到的关键信息
        assert "act_* (fwd-persist)" in peak_bd, (
            f"OOM 场景 act_* 应是大头, got keys: {list(peak_bd.keys())}"
        )
