"""EEE-2 修 (2026-05-28): compute_graph.py + parallel_mapper.py 节点 inputs/outputs
声明的单元测试。

锁住:
- naming helpers (`act_name` / `param_name` / `grad_name` / `grad_of`) 命名约定
- GQA dense fwd 节点 IO 跨层链接 (embed → L0 → L1 → ...)
- MLA + MoE 节点 IO (含 router / dispatch / experts / combine / shared)
- ZeRO-3 AG/RS in-place sync (in/out 同 obj_id)
- offload d2h / h2d swap IO (同 layer activation obj_id)
- bwd mirror IO (用 `_bwd_io_from_fwd` 自动反推)
- recompute mirror fwd IO
- bucket 拆分继承 IO
"""

from __future__ import annotations

import pytest

from llmperf.configs.cluster_configs import CLUSTER_REGISTRY
from llmperf.configs.model_configs import MODEL_REGISTRY, ModelConfig
from llmperf.configs.parallel_configs import ParallelStrategy
from llmperf.core.compute_graph import (
    _bwd_io_from_fwd,
    _build_gqa_dense_graph,
    _build_mla_moe_graph,
)
from llmperf.core.compute_graph_v2 import build_v2_graph
from llmperf.core.memory_object import (
    act_name,
    grad_name,
    grad_of,
    is_param_obj,
    param_name,
)
from llmperf.core.strategy_search import auto_pick
from llmperf.models.op_model import OpModel


# ─── naming helpers ─────────────────────────────────────────────────────


class TestNamingHelpers:
    """`act_name` / `param_name` / `grad_name` / `grad_of` 字符串 schema 测试。"""

    def test_act_name(self) -> None:
        assert act_name(42, "rmsnorm1") == "L42/act_rmsnorm1"
        assert act_name(42, "gemm", "qkv_fwd") == "L42/act_gemm_qkv_fwd"
        assert act_name(None, "embed") == "act_embed"

    def test_param_name(self) -> None:
        assert param_name(42, "attn_qkv") == "L42/param_attn_qkv"
        assert param_name(None, "lm_head") == "param_lm_head"

    def test_grad_name(self) -> None:
        assert grad_name(42, "attn_qkv") == "L42/grad_attn_qkv"
        assert grad_name(42, "attn_qkv", full=True) == "L42/grad_attn_qkv_full"

    def test_grad_of_act(self) -> None:
        # fwd activation → bwd grad
        assert grad_of("L42/act_qkv") == "L42/grad_act_qkv"
        assert grad_of("act_embed") == "grad_act_embed"

    def test_grad_of_param(self) -> None:
        # fwd param → bwd weight grad
        assert grad_of("L42/param_attn_qkv") == "L42/grad_param_attn_qkv"
        assert grad_of("param_lm_head") == "grad_param_lm_head"

    def test_is_param_obj(self) -> None:
        assert is_param_obj("L42/param_attn_qkv") is True
        assert is_param_obj("param_lm_head") is True
        assert is_param_obj("L42/act_rmsnorm") is False
        assert is_param_obj("L42/grad_attn_qkv") is False


# ─── _bwd_io_from_fwd helper ────────────────────────────────────────────


class TestBwdIoFromFwd:
    """`_bwd_io_from_fwd` 从 fwd op IO 自动推 bwd op IO。"""

    def test_single_bwd_rmsnorm(self) -> None:
        # fwd: in=(act_x,) out=(act_y,) → bwd: in=(grad_act_y, act_x), out=(grad_act_x,)
        bwd_in, bwd_out = _bwd_io_from_fwd(("L0/act_residual",),
                                           ("L0/act_rmsnorm",))
        assert bwd_in == ("L0/grad_act_rmsnorm", "L0/act_residual")
        assert bwd_out == ("L0/grad_act_residual",)

    def test_gemm_bwd_input(self) -> None:
        # fwd: in=(act_x, param) out=(act_y,)
        # bwd_input (∂L/∂x = ∂L/∂y · W^T): in=(grad_y, param), out=(grad_x,)
        bwd_in, bwd_out = _bwd_io_from_fwd(
            ("L0/act_rmsnorm1", "L0/param_attn_qkv"),
            ("L0/act_qkv",),
            bwd_part="input",
        )
        assert bwd_in == ("L0/grad_act_qkv", "L0/param_attn_qkv")
        assert bwd_out == ("L0/grad_act_rmsnorm1",)

    def test_gemm_bwd_weight(self) -> None:
        # fwd: in=(act_x, param) out=(act_y,)
        # bwd_weight (∂L/∂W = x · ∂L/∂y): in=(grad_y, act_x), out=(grad_param,)
        bwd_in, bwd_out = _bwd_io_from_fwd(
            ("L0/act_rmsnorm1", "L0/param_attn_qkv"),
            ("L0/act_qkv",),
            bwd_part="weight",
        )
        assert bwd_in == ("L0/grad_act_qkv", "L0/act_rmsnorm1")
        assert bwd_out == ("L0/grad_param_attn_qkv",)

    def test_multi_input_residual(self) -> None:
        # fwd residual: in=(act_skip, act_attn_out), out=(act_residual,)
        # bwd: in=(grad_residual, act_skip, act_attn_out), out=(grad_skip, grad_attn_out)
        bwd_in, bwd_out = _bwd_io_from_fwd(
            ("act_embed", "L0/act_out_proj"),
            ("L0/act_residual_attn",),
        )
        assert bwd_in == ("L0/grad_act_residual_attn", "act_embed", "L0/act_out_proj")
        assert bwd_out == ("grad_act_embed", "L0/grad_act_out_proj")

    def test_empty_io(self) -> None:
        bwd_in, bwd_out = _bwd_io_from_fwd((), ())
        assert bwd_in == ()
        assert bwd_out == ()


# ─── GQA dense fwd IO chain ─────────────────────────────────────────────


@pytest.fixture
def gqa_graph():
    cluster = CLUSTER_REGISTRY["NV_H800_IB_2048"]
    model = ModelConfig(
        name="test_gqa", num_layers=2, hidden_size=4096,
        num_attention_heads=32, num_kv_heads=8, ffn_hidden_size=11008,
        vocab_size=128256, attn_type="mha", max_seq_len=8192,
    )
    strategy = ParallelStrategy(
        attn_dp=8, tp=1, pp=1, sp=1, ep=1, attn_tp=1,
        dense_ffn_tp=1, moe_tp=1, moe_ep=1, moe_shared_tp=1, moe_dp=8,
        micro_batch=1, num_microbatches=1, seq_len=2048,
    )
    op = OpModel(cluster.nodes[0].gpu_specs, gpu_type="H800_SXM5")
    return _build_gqa_dense_graph(model, strategy, op, stage_idx=0)


class TestGqaDenseFwdIo:
    """GQA dense fwd 节点 IO 链 (EEE-2a)。"""

    def test_embedding_io(self, gqa_graph) -> None:
        emb = next(n for n in gqa_graph.nodes if n.name == "embedding")
        assert emb.inputs == ()
        assert emb.outputs == ("act_embed",)

    def test_L0_first_op_consumes_embed(self, gqa_graph) -> None:
        # L0 第一个 fwd op (rmsnorm1) input = act_embed
        l0_rmsnorm = next(n for n in gqa_graph.nodes if n.name == "L0/rmsnorm1_fwd")
        assert "act_embed" in l0_rmsnorm.inputs
        assert l0_rmsnorm.outputs == ("L0/act_rmsnorm1",)

    def test_qkv_consumes_param_shard(self, gqa_graph) -> None:
        l0_qkv = next(n for n in gqa_graph.nodes if n.name == "L0/qkv_fwd")
        assert "L0/act_rmsnorm1" in l0_qkv.inputs
        assert "L0/param_attn_qkv" in l0_qkv.inputs
        assert l0_qkv.outputs == ("L0/act_qkv",)

    def test_residual_2_inputs(self, gqa_graph) -> None:
        # residual_attn = skip (act_embed for L0) + attn_out
        l0_res = next(n for n in gqa_graph.nodes if n.name == "L0/residual_attn_fwd")
        assert len(l0_res.inputs) == 2
        assert "act_embed" in l0_res.inputs
        assert "L0/act_out_proj" in l0_res.inputs

    def test_cross_layer_chain(self, gqa_graph) -> None:
        # L0/residual_ffn output → L1/rmsnorm1 input
        l0_resid = next(n for n in gqa_graph.nodes if n.name == "L0/residual_ffn_fwd")
        l1_norm = next(n for n in gqa_graph.nodes if n.name == "L1/rmsnorm1_fwd")
        assert l0_resid.outputs == ("L0/act_residual_ffn",)
        assert l1_norm.inputs == ("L0/act_residual_ffn",)


# ─── MLA + MoE fwd IO ────────────────────────────────────────────────


@pytest.fixture
def mla_moe_graph():
    """DSV3-Paper auto-pick strategy 跑 stage 0 拿 MLA + MoE DAG。"""
    cluster = CLUSTER_REGISTRY["NV_H800_IB_2048"]
    model = MODEL_REGISTRY["DeepSeekV3-Paper"]
    auto = auto_pick(model, cluster, seq_len=4096, micro_batch=1)
    op = OpModel(cluster.nodes[0].gpu_specs, gpu_type="H800_SXM5")
    return _build_mla_moe_graph(model, auto.strategy, op, stage_idx=0)


class TestMlaMoeFwdIo:
    """MLA + MoE fwd 节点 IO (EEE-2b)。"""

    def test_mla_c_q_chain(self, mla_moe_graph) -> None:
        # mla_c_q in = (rmsnorm1, param), out = (act_mla_c_q)
        c_q = next(n for n in mla_moe_graph.nodes if n.name == "L0/mla_c_q_fwd")
        assert "L0/act_rmsnorm1" in c_q.inputs
        assert "L0/param_attn_mla_c_q" in c_q.inputs
        assert c_q.outputs == ("L0/act_mla_c_q",)

    def test_mla_fa_core_three_inputs(self, mla_moe_graph) -> None:
        # fa_core consumes q_nope_up + rope + kv_up
        fa = next(n for n in mla_moe_graph.nodes if n.name == "L0/mla_fa_core_fwd")
        assert set(fa.inputs) == {
            "L0/act_mla_q_nope_up", "L0/act_rope", "L0/act_mla_kv_up",
        }
        assert fa.outputs == ("L0/act_mla_fa_core",)

    def test_moe_router_io(self, mla_moe_graph) -> None:
        router = next(
            (n for n in mla_moe_graph.nodes if n.name.endswith("/moe_router_fwd")),
            None,
        )
        if router is not None:
            assert any("act_rmsnorm2" in i for i in router.inputs)
            assert any("moe_router_topk" in o for o in router.outputs)


# ─── End-to-end v2 DAG IO 透传 (含 comm + offload) ────────────────────────


class TestV2DagIoPropagation:
    """v2 build_v2_graph 透传 v1 IO 到 DagNode 字段, 含 ZeRO-3 / offload / bucket。"""

    @pytest.fixture
    def v2_dag_offload(self):
        from llmperf.configs.cluster_configs import CLUSTER_REGISTRY
        cluster = CLUSTER_REGISTRY["Ascend_950DT_8192"]
        model = MODEL_REGISTRY["DeepSeekV3-Paper"]
        auto = auto_pick(model, cluster, seq_len=4096, micro_batch=1)
        strategy = auto.strategy.model_copy(update={
            "zero_stage": 3, "offload_activations": True,
        })
        op = OpModel(cluster.nodes[0].gpu_specs, gpu_type=cluster.nodes[0].gpu_type)
        return build_v2_graph(model, cluster, strategy, op, stage_idx=4, mb_idx=0)

    def test_zero3_ag_in_place_io(self, v2_dag_offload) -> None:
        """**HHHH-3 修 (2026-05-29)**: ZeRO-3 AG 不再 in-place — input 是
        PARAM_SHARD (`param_layer_weights`), output 是 PARAM_FULL
        (`param_full_layer_weights`), 模拟 PyTorch FSDP 升级 shard → full。"""
        ags = [n for nid, n in v2_dag_offload.nodes.items()
               if n.op_class == "allgather" and (n.extras or {}).get("zero3")]
        assert ags, "应该有 ZeRO-3 AG nodes"
        for ag in ags[:3]:
            assert len(ag.inputs) == 1
            assert len(ag.outputs) == 1
            in_obj = ag.inputs[0]
            out_obj = ag.outputs[0]
            assert "param" in in_obj, f"AG input 应该是 param: {in_obj}"
            assert "param_full" in out_obj, (
                f"HHHH-3: AG output 应是 PARAM_FULL (param_full_*): {out_obj}"
            )
            assert in_obj != out_obj, (
                f"HHHH-3: AG in/out 不再同 obj_id (shard → full upgrade): {in_obj} == {out_obj}"
            )

    def test_zero3_rs_in_place_io(self, v2_dag_offload) -> None:
        rss = [n for nid, n in v2_dag_offload.nodes.items()
               if n.op_class == "reducescatter" and (n.extras or {}).get("zero3")]
        if not rss:
            pytest.skip("no ZeRO-3 RS in this stage")
        for rs in rss[:3]:
            assert rs.inputs == rs.outputs
            assert len(rs.inputs) == 1
            assert "grad" in rs.inputs[0]

    def test_offload_d2h_h2d_same_obj(self, v2_dag_offload) -> None:
        d2hs = [n for nid, n in v2_dag_offload.nodes.items() if n.op_class == "d2h"]
        h2ds = [n for nid, n in v2_dag_offload.nodes.items() if n.op_class == "h2d"]
        assert d2hs, "offload 开启应该有 d2h 节点"
        assert h2ds, "offload 开启应该有 h2d 节点"
        # 同 layer 的 d2h 跟 h2d swap 同 obj_id (= layer activation)
        # **YYY 修 (2026-05-28)**: d2h/h2d 现在搬整层 activation, 不只 layer
        # boundary (act_residual_ffn)。 d.inputs 含 layer 内所有 fwd compute
        # outputs (rmsnorm/qkv/fa/swiglu/expert 等), 每层 >= 5 个 obj。
        for d in d2hs[:3]:
            assert d.inputs == d.outputs  # swap 同 obj
            assert len(d.inputs) >= 1, "d2h.inputs 至少 1 个 obj"
            # act_residual_ffn 应仍在 inputs 里 (layer 末 boundary obj)
            assert any("act_residual_ffn" in obj for obj in d.inputs), (
                f"d2h.inputs 应含 act_residual_ffn (layer boundary): {d.inputs[:3]}"
            )
            # YYY: 全部 inputs 应为 act_* (不是 param/grad)
            for obj in d.inputs:
                tail = obj.rsplit("/", 1)[-1]
                assert tail.startswith("act_"), (
                    f"d2h.inputs 应只含 act_ prefix obj_id: {obj}"
                )
        for h in h2ds[:3]:
            assert h.inputs == h.outputs
            assert any("act_residual_ffn" in obj for obj in h.inputs)

    def test_bwd_mirror_io_present(self, v2_dag_offload) -> None:
        # bwd ops (含 _bwd / _bwd_input / _bwd_weight) 应该都有 IO (EEE-2c)
        bwd_compute = [
            n for nid, n in v2_dag_offload.nodes.items()
            if n.phase == "bwd" and n.node_type == "compute"
        ]
        # 至少 70%+ bwd 节点有 outputs (有些 bwd_weight 输出 grad_param 持久)
        with_io = sum(1 for n in bwd_compute if n.inputs or n.outputs)
        assert with_io >= int(len(bwd_compute) * 0.7), (
            f"bwd nodes with IO: {with_io}/{len(bwd_compute)}"
        )

    def test_recompute_mirror_fwd_io(self, v2_dag_offload) -> None:
        # recompute 节点 IO 应该 mirror 对应 fwd op
        rec_nodes = [
            n for nid, n in v2_dag_offload.nodes.items() if n.phase == "recompute"
        ]
        if not rec_nodes:
            pytest.skip("no recompute nodes in this strategy")
        for r in rec_nodes[:3]:
            # recompute 节点 should have non-empty outputs (= mirror fwd act)
            assert r.outputs, f"recompute node {r.node_id} should have outputs"
