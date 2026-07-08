"""KKKK 修 (2026-05-29): csa_hca (DeepSeek-V4) graph builder 加 activation
inputs/outputs 声明的回归测试。

根因 (用户截图): DeepSeekV4-Pro-BF16 × Ascend_950DT_8192 pp=1 z=3 offload=True
timeline 上 "H2D / D2H (offload)" lane 有算子 (d2h/h2d 在跑), 但 "Host 内存"
lane 全 0 — host DDR 显存使用没正确展示。

根因 trace: `_build_csa_hca_graph` (DSV4 专属 builder, 在 EEE-2 之后才加) 的本地
`add()` helper 不传 `inputs=`/`outputs=` → 所有 CSA/HCA fwd compute 节点 IO 空 →
lifecycle 不追 activation → `_inject_offload_copy_nodes` 收不到 act_* obj_id →
d2h.inputs 空 → swap GPU→HOST 0 次 → host_memory_history 全 0。

(对比: `_build_gqa_dense_graph` EEE-2a + `_build_mla_moe_graph` EEE-2b 都已有
inputs/outputs, 唯独 csa_hca 漏了。)

锁住:
- csa_hca fwd compute 节点有非空 `act_*` outputs (= lifecycle 能追)
- offload=True 时 d2h 节点有非空 inputs (= 真有 obj 可 swap)
- bwd mirror 经 `_bwd_io_from_fwd` 反推出 grad_act_ outputs (= bwd free 生效)
- 端到端: offload + lifecycle 跑出非 0 host_memory_history (用户截图根因)
"""

from __future__ import annotations

import pytest

from llmperf.configs.cluster_configs import CLUSTER_REGISTRY
from llmperf.configs.model_configs import MODEL_REGISTRY
from llmperf.configs.parallel_configs import ParallelStrategy
from llmperf.core.compute_graph_v2 import build_v2_graph
from llmperf.models.op_model import OpModel

# DSV4 (csa_hca) 公开模型 — secret/ 里的不依赖
_CSA_HCA_MODEL = "DeepSeekV4-Pro-BF16"
_CLUSTER = "Ascend_950DT_8192"


def _csa_hca_available() -> bool:
    try:
        return MODEL_REGISTRY[_CSA_HCA_MODEL].attn_type == "csa_hca"
    except Exception:  # noqa: BLE001
        return False


pytestmark = pytest.mark.skipif(
    not _csa_hca_available(),
    reason=f"{_CSA_HCA_MODEL} not in registry or not csa_hca",
)


def _strategy(offload: bool) -> ParallelStrategy:
    return ParallelStrategy(
        attn_dp=8192, tp=1, pp=1, ep=128, sp=1,
        zero_stage=3, recompute="sublayer", amp_dtype="bf16",
        pp_schedule="dualpipe", num_chunks=1, micro_batch=1,
        num_microbatches=1, seq_len=4096, offload_activations=offload,
        hsdp_group_size=64, domino_ep=True,
    )


def _build(offload: bool):
    model = MODEL_REGISTRY[_CSA_HCA_MODEL]
    cluster = CLUSTER_REGISTRY[_CLUSTER]
    op = OpModel(cluster.nodes[0].gpu_specs, gpu_type=cluster.nodes[0].gpu_type)
    return build_v2_graph(
        model, cluster, _strategy(offload), op,
        enable_memory_lifecycle=True,
    )


def test_csa_hca_fwd_nodes_have_activation_outputs() -> None:
    """每个 csa_hca fwd compute 节点 (layer_idx 有值) 应产至少 1 个 act_* output。

    修前: 全 0 outputs → lifecycle 完全不追 V4 activation。
    """
    dag = _build(offload=False)
    fwd_compute = [
        n for n in dag.nodes.values()
        if getattr(n, "layer_idx", None) is not None
        and n.node_type == "compute" and n.phase == "fwd"
    ]
    assert fwd_compute, "should have layer-scoped fwd compute nodes"
    n_with_act = sum(
        1 for n in fwd_compute
        if any((o.rsplit("/", 1)[-1]).startswith("act_") for o in (n.outputs or ()))
    )
    # 绝大多数 fwd compute op 都该产 activation (容许少数特例)
    assert n_with_act >= 0.9 * len(fwd_compute), (
        f"only {n_with_act}/{len(fwd_compute)} csa_hca fwd nodes have act_* outputs"
    )


def test_csa_hca_offload_d2h_nodes_have_inputs() -> None:
    """offload=True 时 d2h 节点 inputs 应非空 (= 真有 layer activation 可 swap)。

    修前: d2h.inputs 全空 → swap 0 次 → host 永远 0 (用户截图根因)。
    """
    dag = _build(offload=True)
    d2h_nodes = [n for n in dag.nodes.values() if n.op_class == "d2h"]
    assert d2h_nodes, "offload=True should inject d2h nodes"
    n_with_inputs = sum(1 for n in d2h_nodes if (n.inputs or ()))
    assert n_with_inputs == len(d2h_nodes), (
        f"only {n_with_inputs}/{len(d2h_nodes)} d2h nodes have inputs to swap"
    )
    # d2h 收的应是 act_* obj_id
    sample = next(n for n in d2h_nodes if n.inputs)
    assert all(
        (o.rsplit("/", 1)[-1]).startswith("act_") for o in sample.inputs
    ), f"d2h inputs should be act_* obj_ids, got {sample.inputs[:3]}"


def test_csa_hca_bwd_nodes_derive_grad_act() -> None:
    """bwd mirror 经 `_bwd_io_from_fwd` 应反推出 grad_act_ outputs。

    (fwd IO 空时 bwd IO 也空 → bwd free hook 无 obj 可 free → activation 累 GPU。)
    """
    dag = _build(offload=False)
    bwd_compute = [
        n for n in dag.nodes.values()
        if getattr(n, "layer_idx", None) is not None
        and n.node_type == "compute" and n.phase == "bwd"
    ]
    assert bwd_compute, "should have layer-scoped bwd compute nodes"
    grad_act_outs = [
        o for n in bwd_compute for o in (n.outputs or ())
        if "grad_act_" in o
    ]
    assert grad_act_outs, "bwd nodes should produce grad_act_* outputs (autograd)"


@pytest.mark.slow
def test_csa_hca_offload_host_memory_nonzero() -> None:
    """端到端: DSV4 × Atlas offload + lifecycle 应跑出非 0 host_memory_history。

    这是用户截图根因的最终验证 — host DDR lane 不再全 0。
    """
    from llmperf.dashboards._runtime import run_simulation

    cfg = {
        "model": _CSA_HCA_MODEL,
        "cluster": _CLUSTER,
        "strategy": _strategy(offload=True).model_dump(),
        "v2_enable_memory_lifecycle": True,
        "v2_enable_hbm_contention": True,
    }
    _val, result, _metrics = run_simulation(cfg)
    host_hist = getattr(result, "host_memory_history", None) or []
    assert host_hist, "host_memory_history should be populated under offload"
    peak_host = max(d for _, _, d in host_hist)
    assert peak_host > 0.0, (
        "host DDR should accumulate offloaded activations (was 0 — user bug)"
    )
