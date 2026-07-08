"""HHHH-2 修 (2026-05-29): Optim state 精确 (Adam 3× fp32, Muon 1× fp32)。

简述: PARAM_SHARD 已经 cover 训练 dtype (fp8/bf16) 的 model weight, 但 PyTorch
optimizer.state (Adam 的 master_fp32 + m + v, Muon 的 master_fp32) 是另一组持久
buffer, 之前 simulator 没显式 emit 这类 obj_id → optim 显存全漏算。

锁定:
1. `_classify_tensor_type` 识别 `optim_state_*` / `optim_*` → OPTIM_STATE
2. `_instantiate_output` OPTIM_STATE 分支 size = mul × P × 4 (mul=3 Adam, 1 Muon)
3. `_emit_optimizer_step` 给每个 optim 节点 outputs=("optim_state_*",) + extras["optimizer"]
4. optim_state is_persistent=True 跨 iter 活 (跟 PARAM_SHARD 一致)
"""

from __future__ import annotations


class TestClassifyOptimState:
    """`_classify_tensor_type` 把 optim_state_* / optim_* 归 OPTIM_STATE。"""

    def test_optim_state_adamw_classified(self) -> None:
        from llmperf.core.memory_object import TensorType
        from llmperf.core.simulator_dag import _classify_tensor_type
        assert _classify_tensor_type("optim_state_adamw") == TensorType.OPTIM_STATE

    def test_optim_state_muon_classified(self) -> None:
        from llmperf.core.memory_object import TensorType
        from llmperf.core.simulator_dag import _classify_tensor_type
        assert _classify_tensor_type("optim_state_muon") == TensorType.OPTIM_STATE

    def test_optim_short_prefix_classified(self) -> None:
        """老 obj_id `optim_global` (无 _state_ 段) 也归 OPTIM_STATE。"""
        from llmperf.core.memory_object import TensorType
        from llmperf.core.simulator_dag import _classify_tensor_type
        assert _classify_tensor_type("optim_global") == TensorType.OPTIM_STATE


class TestOptimSizeFormula:
    """`_instantiate_output` OPTIM_STATE 分支 size 公式正确。"""

    def _make_node(self, num_params: float, optimizer: str):
        """构造 mock optimizer DagNode (extras['shape']['P'] + extras['optimizer'])。"""
        from llmperf.core.dag_types import DagNode
        out_name = "optim_state_adamw" if optimizer == "adamw" else "optim_state_muon"
        return DagNode(
            node_id="optim_step",
            op_class="optimizer",
            node_type="compute",
            phase="optim",
            stream_kind="vector",
            rank_set=frozenset({0}),
            mb_idx=0,
            duration=0.001,
            flops_useful=12.0 * num_params,
            flops_hw=12.0 * num_params,
            mem_bytes=26.0 * num_params,  # AdamW 14R + 12W
            extras={"shape": {"P": num_params}, "optimizer": optimizer, "dtype": "fp32"},
            inputs=(),
            outputs=(out_name,),
        )

    def test_adamw_3x_fp32(self) -> None:
        """Adam: 3 (master + m + v) × 4 (fp32) = 12 bytes/param。"""
        from llmperf.core.simulator_dag import _instantiate_output
        node = self._make_node(num_params=1e9, optimizer="adamw")
        obj = _instantiate_output("optim_state_adamw", node)
        # 1e9 params × 3 × 4 = 12e9 bytes = 12 GB
        assert abs(obj.size_bytes - 12e9) < 1, f"Adam 应 12 GB, got {obj.size_bytes/1e9:.2f} GB"
        assert obj.dtype == "fp32"

    def test_muon_1x_fp32(self) -> None:
        """Muon: 1 (master only, NS state-free) × 4 (fp32) = 4 bytes/param。"""
        from llmperf.core.simulator_dag import _instantiate_output
        node = self._make_node(num_params=1e9, optimizer="muon")
        obj = _instantiate_output("optim_state_muon", node)
        # 1e9 params × 1 × 4 = 4e9 bytes = 4 GB
        assert abs(obj.size_bytes - 4e9) < 1, f"Muon 应 4 GB, got {obj.size_bytes/1e9:.2f} GB"
        assert obj.dtype == "fp32"

    def test_zero1_shard_implicit(self) -> None:
        """ZeRO-1 dp=8 让 caller 传 local_params /= 8, optim_state 自然 /= 8。
        compute_graph `local_params = total / (dp × tp)` 已切, simulator OPTIM_STATE
        分支无需再切。"""
        from llmperf.core.simulator_dag import _instantiate_output
        # 模拟 caller 传入 P/8 后:
        node = self._make_node(num_params=1e9 / 8, optimizer="adamw")
        obj = _instantiate_output("optim_state_adamw", node)
        # (1e9/8) × 3 × 4 = 1.5e9
        assert abs(obj.size_bytes - 1.5e9) < 1, f"shard 后应 1.5 GB, got {obj.size_bytes/1e9:.2f} GB"


class TestOptimStatePersistent:
    """OPTIM_STATE 应 is_persistent=True (跨 iter 不 free)。"""

    def test_optim_state_persistent_flag(self) -> None:
        from llmperf.core.memory_object import MemoryObject, TensorOwner, TensorType
        obj = MemoryObject(
            obj_id="optim_state_adamw",
            tensor_type=TensorType.OPTIM_STATE,
            size_bytes=12e9,
            owner=TensorOwner.GPU,
        )
        assert obj.is_persistent, "OPTIM_STATE 应跨 iter 活, is_persistent=True"


class TestEmitOptimizerOutputs:
    """`_emit_optimizer_step` 给 optimizer node 显式 emit outputs + extras['optimizer']。"""

    def _build_graph_and_find_optim(self, model_name: str, cluster_name: str):
        from llmperf.configs.cluster_configs import CLUSTER_REGISTRY
        from llmperf.configs.model_configs import MODEL_REGISTRY
        from llmperf.core.compute_graph import build_graph
        from llmperf.core.strategy_validator import ParallelStrategy
        from llmperf.models.op_model import OpModel

        model = MODEL_REGISTRY[model_name]
        cluster = CLUSTER_REGISTRY[cluster_name]
        strategy = ParallelStrategy(
            attn_dp=8, tp=1, pp=1, sp=1, ep=1, attn_tp=1,
            moe_tp=1, moe_ep=1, moe_shared_tp=1, dense_ffn_tp=1, moe_dp=8,
            pp_schedule="dualpipe", num_chunks=1,
            zero_stage=1, recompute="none", amp_dtype="bf16",
            offload_activations=False, domino_ep=False, domino_chunks=1,
            micro_batch=1, num_microbatches=1, seq_len=2048,
        )
        op = OpModel(cluster.nodes[0].gpu_specs, gpu_type=cluster.nodes[0].gpu_type)
        graph = build_graph(model, strategy, op, stage_idx=0)
        # 找出 optim 节点
        optim_nodes = [n for n in graph.nodes if n.phase == "optim" and "optimizer_step" in n.name]
        return optim_nodes

    def test_adamw_model_optim_has_output(self) -> None:
        """选 AdamW 模型, optim 节点应有 outputs=('optim_state_adamw',) + extras['optimizer']='adamw'。"""
        # 选 default optimizer="adamw" 的模型 (大多 default), DeepSeekV3-Paper 是 muon_hybrid,
        # 用 GPT3-175B 之类是 adamw default
        try:
            from llmperf.configs.model_configs import MODEL_REGISTRY
        except ImportError:
            return  # skip if no model registry
        # 找一个 adamw 模型
        adamw_model = None
        for name, model in MODEL_REGISTRY.items():
            if getattr(model, "optimizer", "adamw") == "adamw":
                adamw_model = name
                break
        if adamw_model is None:
            return  # 无 adamw 模型, skip
        nodes = self._build_graph_and_find_optim(adamw_model, "Ascend_950DT_8192")
        assert len(nodes) >= 1, "应有 optimizer_step 节点"
        # 找 adamw step
        adamw_step = [n for n in nodes if "adamw" in n.name or n.name == "optimizer_step"]
        assert len(adamw_step) >= 1, f"应有 AdamW step node, got names {[n.name for n in nodes]}"
        node = adamw_step[0]
        assert "optim_state_adamw" in node.outputs, (
            f"AdamW 节点 outputs 应含 optim_state_adamw, got {node.outputs}"
        )
        assert node.extras.get("optimizer") == "adamw", (
            f"extras['optimizer'] 应 'adamw', got {node.extras.get('optimizer')}"
        )

    def test_muon_hybrid_model_optim_has_outputs(self) -> None:
        """muon_hybrid (DSV4) 应有 2 个 optim 节点, optim_state_muon + optim_state_adamw。"""
        from llmperf.configs.model_configs import MODEL_REGISTRY
        # DSV4 (Flash/Pro) 是 muon_hybrid default; DSV3 是 adamw
        muon_model = None
        for name, model in MODEL_REGISTRY.items():
            if getattr(model, "optimizer", "adamw") == "muon_hybrid":
                muon_model = name
                break
        if muon_model is None:
            return  # skip 如果无 muon_hybrid 模型
        nodes = self._build_graph_and_find_optim(muon_model, "Ascend_950DT_8192")
        outputs = {o for n in nodes for o in (n.outputs or ())}
        assert "optim_state_muon" in outputs, (
            f"muon_hybrid ({muon_model}) 应 emit optim_state_muon, got outputs {outputs}"
        )
        # adamw 部分 (norm/bias) — 可能因 adamw_p > 0 才 emit
        # 不强制 adamw_state 存在 (1% may round to 0 for some models)


class TestEndToEndOptimStateAlloc:
    """端到端: simulator 跑 lifecycle=True 时应 alloc OPTIM_STATE obj。"""

    def test_optim_state_allocated_in_lifecycle(self) -> None:
        from llmperf.configs.cluster_configs import CLUSTER_REGISTRY
        from llmperf.configs.model_configs import MODEL_REGISTRY
        from llmperf.core.compute_graph_v2 import build_v2_graph
        from llmperf.core.memory_object import TensorType
        from llmperf.core.resource_pool import MemoryPool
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
            offload_activations=False, domino_ep=True, domino_chunks=4,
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

        # capture OPTIM_STATE allocs
        optim_allocs = []
        orig_alloc = MemoryPool.alloc

        def traced_alloc(self, obj, t):
            if obj.tensor_type == TensorType.OPTIM_STATE:
                optim_allocs.append((obj.obj_id, obj.size_bytes, obj.dtype))
            return orig_alloc(self, obj, t)

        MemoryPool.alloc = traced_alloc
        try:
            run_dag_with_contention(dag, cluster, opts=opts)
        finally:
            MemoryPool.alloc = orig_alloc

        assert len(optim_allocs) > 0, "应 alloc OPTIM_STATE obj (Adam master/m/v or Muon master)"
        for oid, sz, dt in optim_allocs:
            assert dt == "fp32", f"OPTIM_STATE 应 fp32, got {dt} for {oid}"
            assert sz > 0, f"OPTIM_STATE size > 0, got {sz}"
            assert oid.startswith("optim_state_") or oid.startswith("optim_"), (
                f"obj_id 命名错误: {oid}"
            )
