"""BBBB 修 (2026-05-28): ZeRO-2/3 GRAD_SHARD 按 dp_shard_factor 缩。

Bug: simulator 简化 ZeRO-2 RS 为 iter-末单个 dp_grad_AR 节点, bwd 期间 grad_param_*
全 layer 累 GPU 不切 (single die 持 1246 个 grad obj × full layer size ≈ 69 GB);
PyTorch FSDP 真实 z=2 是 per-bucket RS 立即切, single die 只持 1/dp shard ≈ 80 MB。

修法: V2RunOptions 加 dp_shard_factor; `_instantiate_output` GRAD_SHARD 分支
size /= factor。 caller (cli/run.py) 按 zero_stage >= 2 ? attn_dp : 1.0 计算。
"""

from __future__ import annotations

from llmperf.core.memory_object import MemoryObject, TensorOwner, TensorType
from llmperf.core.simulator_dag import _instantiate_output


class _FakeNode:
    def __init__(self, mem_bytes=1e9, extras=None, outputs=("L0/grad_param_x",), phase="bwd",
                 node_id="test/node"):
        self.mem_bytes = mem_bytes
        self.extras = extras or {}
        self.outputs = outputs
        self.inputs = ()
        self.phase = phase
        self.node_id = node_id


class TestGradShardSizing:
    """`_instantiate_output` GRAD_SHARD size 受 dp_shard_factor 缩。"""

    def test_grad_shard_default_factor_1(self) -> None:
        """dp_shard_factor=1 → grad_param_* size 跟 mem_bytes 一致 (老行为)。"""
        node = _FakeNode(mem_bytes=1e9)
        obj = _instantiate_output("L0/grad_param_x", node, 0.0, dp_shard_factor=1.0)
        assert obj.tensor_type == TensorType.GRAD_SHARD
        assert obj.size_bytes == 1e9, "factor=1 应等 mem_bytes"

    def test_grad_shard_factor_8192(self) -> None:
        """dp_shard_factor=8192 → grad_param_* size /= 8192 (z>=2 + attn_dp=8192)。"""
        node = _FakeNode(mem_bytes=1e9)
        obj = _instantiate_output("L0/grad_param_x", node, 0.0, dp_shard_factor=8192.0)
        expected = 1e9 / 8192
        assert abs(obj.size_bytes - expected) < 1, (
            f"factor=8192 应 size = 1GB/8192 = {expected:.2f}, got {obj.size_bytes}"
        )

    def test_activation_not_affected_by_shard_factor(self) -> None:
        """ACTIVATION 类不受 dp_shard_factor 影响 (只影响 GRAD_SHARD)。"""
        node = _FakeNode(mem_bytes=1e9, extras={"mem_write_bytes": 5e8},
                          outputs=("L0/act_qkv",), phase="fwd")
        obj_no_shard = _instantiate_output("L0/act_qkv", node, 0.0, dp_shard_factor=1.0)
        obj_shard = _instantiate_output("L0/act_qkv", node, 0.0, dp_shard_factor=8192.0)
        assert obj_no_shard.size_bytes == obj_shard.size_bytes, (
            f"ACTIVATION size 应不受 dp_shard_factor 影响"
        )

    def test_param_full_not_affected(self) -> None:
        """PARAM_FULL (ZeRO-3 AG) 不缩 (是 full layer weight, AG 后真持有)。"""
        node = _FakeNode(mem_bytes=2e9, extras={"gpu_weight_bytes": 2e9},
                          outputs=("L0/param_full_x",))
        obj_no_shard = _instantiate_output("L0/param_full_x", node, 0.0, dp_shard_factor=1.0)
        obj_shard = _instantiate_output("L0/param_full_x", node, 0.0, dp_shard_factor=8192.0)
        assert obj_no_shard.size_bytes == obj_shard.size_bytes == 2e9, (
            f"PARAM_FULL 应不受 dp_shard_factor 影响"
        )


class TestEndToEndBwdGradNotAccumulating:
    """端到端: bwd 阶段 grad_param_* 不再累至 GPU OOM。"""

    def test_dsv3_z2_grad_shards_dont_accumulate(self) -> None:
        """DSV3 + z=2 + attn_dp=8192 bwd 末 grad_* < 1 GB (跟修前 69 GB 对比)。"""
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
            dp_shard_factor=8192.0,
        )
        res = run_dag_with_contention(dag, cluster, opts=opts)
        bd = list(res.memory_occupancy_breakdown)
        # bwd 末 (last segment) grad_param_* 应 < 1 GB (修前 69 GB)
        last_bd = bd[-1]
        grad_param_gb = last_bd.get("grad_* (param-grad)", 0.0) / 1e9
        assert grad_param_gb < 1.0, (
            f"BBBB: bwd 末 grad_param_* 应 < 1 GB (修前 69 GB), got {grad_param_gb:.2f} GB"
        )
        # peak GPU 应 fit (修前 OOM at 95.93 GB)
        oom = (res.breakdown or {}).get("oom_deadlock")
        assert oom is None, f"BBBB: 修后不应 OOM (修前 oom_deadlock=1), got {oom}"
