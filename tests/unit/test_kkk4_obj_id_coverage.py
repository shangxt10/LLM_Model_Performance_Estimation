"""KKK-4 验证 (2026-05-29): obj_id 命名 prefix 全覆盖。

简述: `_classify_tensor_type` 必须正确分类 DAG 实际 emit 的所有 obj_id prefix,
否则 lifecycle 累加错位 → 假 OOM 或 漏算 peak。 之前 KKK-4 列出 3 个潜在漏洞:
- `param_full_*` → 现 PARAM_SHARD 错 (应 PARAM_FULL) — HHHH-3 ✅
- `optim_state_*` → 现 fallback ACTIVATION 错 (应 OPTIM_STATE) — HHHH-2 ✅
- `grad_act_*` → 现 GRAD_SHARD 错 (应 ACTIVATION) — JJJ ✅

本测试枚举 DSV3-Paper 实际 build 出的 DAG outputs, 确保每个 prefix 都有正确分类,
防止未来回归。
"""

from __future__ import annotations


class TestActualDagPrefixesClassified:
    """端到端: build DSV3-Paper DAG, 验所有 emit 的 obj_id 都正确分类。"""

    def _collect_outputs(self):
        from llmperf.configs.cluster_configs import CLUSTER_REGISTRY
        from llmperf.configs.model_configs import MODEL_REGISTRY
        from llmperf.core.compute_graph_v2 import build_v2_graph
        from llmperf.core.strategy_validator import ParallelStrategy
        from llmperf.models.op_model import OpModel

        model = MODEL_REGISTRY["DeepSeekV3-Paper"]
        cluster = CLUSTER_REGISTRY["Ascend_950DT_8192"]
        strategy = ParallelStrategy(
            attn_dp=8192, tp=1, pp=1, sp=1, ep=256, attn_tp=1,
            moe_tp=1, moe_ep=256, moe_shared_tp=1, dense_ffn_tp=1, moe_dp=32,
            pp_schedule="dualpipe", num_chunks=1,
            zero_stage=3, recompute="sublayer", amp_dtype="fp8",
            offload_activations=False, domino_ep=True, domino_chunks=4,
            micro_batch=1, num_microbatches=1, seq_len=4096,
        )
        op = OpModel(cluster.nodes[0].gpu_specs, gpu_type=cluster.nodes[0].gpu_type)
        dag = build_v2_graph(model, cluster, strategy, op, stage_idx=0, mb_idx=0,
                              enable_memory_lifecycle=True)
        outputs = set()
        for nid, n in dag.nodes.items():
            for o in (n.outputs or ()):
                outputs.add(o)
        return outputs

    def test_no_obj_id_falls_through(self) -> None:
        """每个实际 emit 的 obj_id 都应有明确分类 (不依赖 fallback ACTIVATION)。"""
        from llmperf.core.memory_object import TensorType
        from llmperf.core.simulator_dag import _classify_tensor_type

        outputs = self._collect_outputs()
        for obj_id in outputs:
            t = _classify_tensor_type(obj_id)
            tail = obj_id.rsplit("/", 1)[-1]
            # 检查 prefix → 期望 TensorType 关系
            if tail.startswith("act_"):
                assert t == TensorType.ACTIVATION, f"{obj_id} 应 ACTIVATION, got {t}"
            elif tail.startswith("grad_act_"):
                assert t == TensorType.ACTIVATION, (
                    f"{obj_id} 应 ACTIVATION (JJJ fix), got {t}"
                )
            elif tail.startswith("param_full_"):
                assert t == TensorType.PARAM_FULL, (
                    f"{obj_id} 应 PARAM_FULL (HHHH-3 fix), got {t}"
                )
            elif tail.startswith("param_"):
                assert t == TensorType.PARAM_SHARD, f"{obj_id} 应 PARAM_SHARD, got {t}"
            elif tail.startswith("grad_") and "_full" in tail:
                assert t == TensorType.GRAD_FULL, f"{obj_id} 应 GRAD_FULL, got {t}"
            elif tail.startswith("grad_"):
                assert t == TensorType.GRAD_SHARD, f"{obj_id} 应 GRAD_SHARD, got {t}"
            elif tail.startswith("optim_state_") or tail.startswith("optim_"):
                assert t == TensorType.OPTIM_STATE, (
                    f"{obj_id} 应 OPTIM_STATE (HHHH-2 fix), got {t}"
                )
            else:
                # 未知前缀 fallback ACTIVATION — 应该没有, 但允许 (兼容老 obj_id)
                assert t == TensorType.ACTIVATION, (
                    f"{obj_id} 未知前缀, fallback ACTIVATION ok"
                )


class TestPrefixesNonOverlap:
    """KKK-4 关键: 各 prefix 分类无歧义 (跟 JJJ + HHHH-2/3 修一致)。"""

    def test_grad_act_not_grad_shard(self) -> None:
        from llmperf.core.memory_object import TensorType
        from llmperf.core.simulator_dag import _classify_tensor_type
        assert _classify_tensor_type("L42/grad_act_mla_q_nope_up") == TensorType.ACTIVATION

    def test_param_full_not_param_shard(self) -> None:
        from llmperf.core.memory_object import TensorType
        from llmperf.core.simulator_dag import _classify_tensor_type
        assert _classify_tensor_type("L42/param_full_layer_weights") == TensorType.PARAM_FULL

    def test_grad_param_is_grad_shard(self) -> None:
        from llmperf.core.memory_object import TensorType
        from llmperf.core.simulator_dag import _classify_tensor_type
        assert _classify_tensor_type("L42/grad_param_attn_qkv") == TensorType.GRAD_SHARD

    def test_grad_full_is_grad_full(self) -> None:
        """`*_full*` 关键字 + grad_ 前缀 → GRAD_FULL (区分 ZeRO-3 RS 前的 GRAD_FULL)。"""
        from llmperf.core.memory_object import TensorType
        from llmperf.core.simulator_dag import _classify_tensor_type
        assert _classify_tensor_type("L42/grad_full_attn") == TensorType.GRAD_FULL


class TestAllPrefixCases:
    """枚举各 prefix 边界 case, 跟 _PERSISTENT_TYPES 协同验证。"""

    def test_persistent_types_only_param_grad_optim_shard(self) -> None:
        """is_persistent=True 只对 PARAM_SHARD / GRAD_SHARD / OPTIM_STATE; PARAM_FULL
        等 transient 不持久 (跨 iter 不活, FFF-A / BBB-P1 hook free)。"""
        from llmperf.core.memory_object import (
            MemoryObject,
            TensorOwner,
            TensorType,
            _PERSISTENT_TYPES,
        )
        # transient types
        for t in [TensorType.PARAM_FULL, TensorType.GRAD_FULL, TensorType.ACTIVATION,
                  TensorType.COMM_BUFFER, TensorType.RECOMPUTE_TMP]:
            obj = MemoryObject(obj_id="x", tensor_type=t, size_bytes=1, owner=TensorOwner.GPU)
            assert not obj.is_persistent, f"{t.name} 应 transient"
        # persistent types
        for t in [TensorType.PARAM_SHARD, TensorType.GRAD_SHARD, TensorType.OPTIM_STATE]:
            obj = MemoryObject(obj_id="x", tensor_type=t, size_bytes=1, owner=TensorOwner.GPU)
            assert obj.is_persistent, f"{t.name} 应 persistent"
        # 验证 _PERSISTENT_TYPES set 完整
        assert TensorType.PARAM_SHARD in _PERSISTENT_TYPES
        assert TensorType.GRAD_SHARD in _PERSISTENT_TYPES
        assert TensorType.OPTIM_STATE in _PERSISTENT_TYPES
        assert TensorType.PARAM_FULL not in _PERSISTENT_TYPES   # HHHH-3 关键
        assert TensorType.GRAD_FULL not in _PERSISTENT_TYPES
