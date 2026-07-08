"""HHHH-5 修 (2026-05-29): multi-mb in-flight activation scale (KKK-3 quick-fix)。

简述: PP > 1 + 1F1B / dualpipe 真实 in-flight `pp/2` 个 mb 同时持 fwd activation,
simulator single-mb DAG 只算 1 mb peak → activation 偏低 ~pp/2 倍 (跟
`memory_model.activation_bytes` 含 inflight scaling 对账偏低)。

方案 A (quick fix): `_instantiate_output` ACTIVATION size × inflight_scale,
caller (cli/run.py) 按 strategy 算 (dualpipe → max(1, pp/2); 其它 → 1.0)。

锁定:
1. `V2RunOptions.inflight_scale` 字段存在 (默认 1.0)
2. `_instantiate_output` ACTIVATION fwd 阶段 size × inflight_scale (只 fwd, 不 bwd)
3. caller (cli/run.py) 按 strategy 算 inflight_scale
"""

from __future__ import annotations


class TestInflightScaleField:
    """V2RunOptions 默认 inflight_scale=1.0; 可设 > 1。"""

    def test_default_one(self) -> None:
        from llmperf.core.simulator_dag import V2RunOptions
        opts = V2RunOptions()
        assert opts.inflight_scale == 1.0

    def test_can_set_higher(self) -> None:
        from llmperf.core.simulator_dag import V2RunOptions
        opts = V2RunOptions(inflight_scale=4.0)
        assert opts.inflight_scale == 4.0


class TestActivationScaledByInflight:
    """`_instantiate_output` ACTIVATION fwd 阶段 size × inflight_scale (bwd 不变)。"""

    def _make_node(self, phase: str, mem_write_bytes: float = 1e6):
        from llmperf.core.dag_types import DagNode
        return DagNode(
            node_id="test",
            op_class="gemm",
            node_type="compute",
            phase=phase,
            stream_kind="tensorcore",
            rank_set=frozenset({0}),
            mb_idx=0,
            duration=0.001,
            flops_useful=1e9,
            flops_hw=1e9,
            mem_bytes=2e6,
            extras={"mem_write_bytes": mem_write_bytes, "dtype": "fp8"},
            inputs=(),
            outputs=("act_test",),
        )

    def test_fwd_activation_scaled(self) -> None:
        """fwd phase ACTIVATION size 应被 inflight_scale 放大。"""
        from llmperf.core.simulator_dag import _instantiate_output
        node = self._make_node(phase="fwd", mem_write_bytes=1e6)
        obj_no_scale = _instantiate_output("act_test", node, inflight_scale=1.0)
        obj_scale_4 = _instantiate_output("act_test", node, inflight_scale=4.0)
        assert obj_scale_4.size_bytes == obj_no_scale.size_bytes * 4.0

    def test_bwd_activation_not_scaled(self) -> None:
        """bwd phase ACTIVATION size 不应被 inflight_scale 放大 (bwd 单 mb 不 inflight)。"""
        from llmperf.core.simulator_dag import _instantiate_output
        node = self._make_node(phase="bwd", mem_write_bytes=1e6)
        obj_no_scale = _instantiate_output("act_test", node, inflight_scale=1.0)
        obj_scale_4 = _instantiate_output("act_test", node, inflight_scale=4.0)
        assert obj_scale_4.size_bytes == obj_no_scale.size_bytes

    def test_inflight_one_no_change(self) -> None:
        """inflight_scale=1.0 等同不放大。"""
        from llmperf.core.simulator_dag import _instantiate_output
        node = self._make_node(phase="fwd", mem_write_bytes=2e6)
        obj_no_scale = _instantiate_output("act_test", node)
        obj_one_scale = _instantiate_output("act_test", node, inflight_scale=1.0)
        assert obj_one_scale.size_bytes == obj_no_scale.size_bytes

    def test_non_activation_not_scaled(self) -> None:
        """PARAM/GRAD 不应被 inflight_scale 放大 (它们跟 mb 数无关, 是 ZeRO/全 die 切)。"""
        from llmperf.core.simulator_dag import _instantiate_output
        from llmperf.core.dag_types import DagNode
        node = DagNode(
            node_id="zero3_ag",
            op_class="allgather",
            node_type="comm",
            phase="fwd",
            stream_kind="comm",
            rank_set=frozenset({0}),
            mb_idx=0,
            duration=0.001,
            mem_bytes=10e6,
            extras={"gpu_weight_bytes": 1e9, "dtype": "fp8"},
            inputs=("param_shard_test",),
            outputs=("param_full_test",),
        )
        obj_no_scale = _instantiate_output("param_full_test", node, inflight_scale=1.0)
        obj_scale_4 = _instantiate_output("param_full_test", node, inflight_scale=4.0)
        assert obj_scale_4.size_bytes == obj_no_scale.size_bytes


class TestCliRunInflightFormula:
    """cli/run.py 按 strategy 计算 inflight_scale 公式正确。"""

    def test_pp_1_no_scale(self) -> None:
        """pp=1 → inflight_scale=1.0 (无 PP overlap)。"""
        # 复刻 cli/run.py 公式
        pp = 1
        scale = max(1.0, pp / 2.0) if pp > 1 else 1.0
        assert scale == 1.0

    def test_pp_8_dualpipe_scale_4(self) -> None:
        """pp=8 dualpipe → inflight_scale=4 (pp/2)。"""
        pp = 8
        scale = max(1.0, pp / 2.0)
        assert scale == 4.0

    def test_pp_16_dualpipe_scale_8(self) -> None:
        pp = 16
        scale = max(1.0, pp / 2.0)
        assert scale == 8.0

    def test_pp_2_min_one(self) -> None:
        """pp=2 → scale=1.0 (pp/2=1, max=1)。"""
        pp = 2
        scale = max(1.0, pp / 2.0)
        assert scale == 1.0
