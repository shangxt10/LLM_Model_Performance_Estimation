"""Per-iteration compute graph builder (M1 scope).

Generates the per-microbatch event list with:
  - dense GQA / MHA layers (M0)
  - MLA layers (M1, design §3.3)
  - MoE FFN layers (M1, design §3.4)
  - per-stage layer ranges for PP (M1)
  - recompute extra-FLOPs in backward (M1, none / selective / full / fine_grained)
  - MTP heads (forward-only, simple proxy)

Each event carries `stream` ∈ {tensorcore, vector, comm} for the multi-stream
simulator (M1, doc/modeling/simulator.md §1).
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field, replace as dc_replace
from typing import Literal

from llmperf.configs.model_configs import ModelConfig
from llmperf.configs.parallel_configs import ParallelStrategy
from llmperf.core.memory_object import (   # EEE-2: 命名 helper
    act_name,
    grad_name,
    grad_of,
    is_param_obj,
    param_name,
)
from llmperf.models.op_model import (
    DTYPE_BYTES,
    OpModel,
    backward_factor,
    fag_util,
    recompute_extra_factor,   # DD 后 deprecated, 但 import 保兼容
)


# ─── DD (2026-05) recompute 真实化 helpers ────────────────────────────────
# 用户截图发现 timeline 上一个 `recompute_extra_gemm` op dur=6.4s + FLOPs=0,
# 实际是 (stream, op_class) 聚合 synthetic 节点 (整 iter 全部 fwd 该 op_class
# 累计成本 × factor)。 用户要求"真实模拟每一个 recompute 算子在正确时间执行"。
#
# DD: 取代 `_emit_recompute_extra` 的聚合做法, 改 `_emit_recompute_real`:
#   - 按 recompute_mode selector filter fwd op_class
#   - 每个选中 fwd op 复制一份 phase="recompute" 节点 (per-layer, per-op)
#   - explicit_deps 让本层 recompute 完成才能跑本层 bwd (PyTorch ckpt 物理)

# 从 v1 ComputeNode name 提取 layer_idx (现 fwd 节点 extras 不存 layer_idx,
# 只 name 含 `L{idx}/op_fwd` prefix)
_LAYER_RE = re.compile(r"^L(\d+)/")


def _layer_idx_from_name(name: str) -> int | None:
    """从 `L{idx}/op_fwd` 这种 name 提取 layer_idx。 没匹配返回 None
    (e.g. `lm_head_fwd`, `embed_fwd` 这种无 layer prefix 的 op)。"""
    m = _LAYER_RE.match(name)
    return int(m.group(1)) if m else None


def _scale_estimate(est, factor: float):
    """Scale an OpEstimate for analytical knobs such as KV Mirror."""
    if factor >= 0.999999:
        return est
    factor = max(0.0, float(factor))
    shape = dict(est.shape or {})
    shape["scale_factor"] = factor
    return dc_replace(
        est,
        flops=est.flops * factor,
        mem_bytes=est.mem_bytes * factor,
        duration=est.duration * factor,
        mem_read_bytes=est.mem_read_bytes * factor,
        mem_write_bytes=est.mem_write_bytes * factor,
        shape=shape,
    )


# 每 recompute_mode 复算哪些 op_class
# 物理含义:
#   - none:        无重计算 (用 activation 全存)
#   - selective:   **跟 none 等价** (= frozenset()), 因为本 simulator 假设 FA
#                  全在用, FlashAttention 内置 selective recompute (重算 attn
#                  scores) 已经被 op_model 的 `fag_util` modeled 进了 FA bwd
#                  duration, 不应再 emit 显式 recompute 节点。 跟旧 `recompute_extra_factor`
#                  约定一致 (op_model.py:1345 `selective: 0.0`). 详见
#                  doc/overview/assumptions.md §recompute。
#                  ⚠️ non-FA / SDPA 路径下 selective 应该是 attention recompute,
#                  但本仿真器一律按 FA 建模, 暂不区分。
#   - sublayer:    DSV3 §3.5 paper 实际是 `RMSNorm + MLA up-proj + MoE gate`,
#                  但后两个 (up_proj/gate) 在 v1 graph 都是 `gemm` op_class 跟其它
#                  gemm 不可区分。 现简化 = `{rmsnorm, swiglu}` 仅复算 vector op。
#                  注意: vector op 不进 HFU 分子 (HFU = matmul-only 口径) →
#                  `test_hfu_gt_mfu_with_sublayer_recompute` gap = 0 (符合现实现)。
#                  精确 paper §3.5 实现留 Phase F++ 加 `op_subclass` 字段。
#   - full:        所有 fwd compute op 复算 (整 fwd 重做)
#   - fine_grained: paper §3.5 fine-grained, 现等同 sublayer (后续可拆 op_subclass)
_RECOMPUTE_SELECTORS: dict[str, frozenset[str]] = {
    "none":         frozenset(),
    "selective":    frozenset(),    # FA 假设下 = none, 见 docstring
    "sublayer":     frozenset({"rmsnorm", "swiglu"}),
    "fine_grained": frozenset({"rmsnorm", "swiglu"}),
    # **auto (Phase 5b, 2026-05) 最优选择性重计算**: 按 (省 activation / 加 recompute
    # flops) 比值的 sweet spot —— 重算所有 **便宜重算且高 activation** 的 vector/逐元素
    # op (norm/swiglu/rope/residual), 它们 recompute flops≈0 但省下整层 activation;
    # **不**重算 gemm/FA (matmul flops 大且 FA 不物化 s² → 重算性价比差)。 结果介于
    # sublayer ({rmsnorm,swiglu}) 与 full (全 op) 之间: 比 sublayer 多省 rope+residual
    # 的 activation (近零额外算力), 又避开 full 的 gemm/FA 重算 ~33% compute 浪费。
    "auto":         frozenset({"rmsnorm", "swiglu", "rope", "residual_add"}),
    "full":         frozenset({
        "gemm", "lm_head", "flash_attn", "mla_attn",
        "rmsnorm", "swiglu", "rope", "residual_add",
    }),
}


# FA / MLA bwd 用 fag_util 替代 fwd 的 util 算 duration。
# 假设 FA fwd compute-bound（DSV3 实测 FA MBU < 10%），则 fwd duration ≈
# fwd_flops / (peak × fa_fwd_util)。bwd duration 公式：
#   bwd_duration = bwd_flops / (peak × fag_util)
#                = fwd_flops × bf / (peak × fag_util)
#                = (fwd_flops / peak / fa_fwd_util) × bf × (fa_fwd_util / fag_util)
#                = fwd_duration × bf × (fa_fwd_util / fag_util)
# 所以在常规 bwd_duration = fwd_duration × bf 上再乘 `fa/fag` 比值即可。
_FA_OP_CLASSES = ("flash_attn", "mla_attn")


def _apply_imbalance_scaling(est, imb_slowdown: float):
    """对 routed expert op 的 OpEstimate 做不均衡修正。

    物理图景：moe_imbalance 表示最热专家比 avg 多 X% tokens。在 EP 同步场景下：
      - **slowest rank**（最热专家所在）决定 wall-clock → duration ∝ max_tokens
      - **HBM IO**（slowest rank 加载多 X% 激活）→ mem_bytes ∝ max_tokens
      - **cluster useful flops**（total work conserved）= avg × N_ranks
                                                       = max × N / imb_slowdown
        所以 per-event flops 应报 avg per rank（= max / imb_slowdown）

    OpEstimate 构建时把 M 维设成 max-loaded tokens，所以 flops/duration/mem_bytes
    都是 max-loaded 量。本函数把 flops 缩回 avg，duration/mem 保留 max。

    realized MFU 表现：configured_util / imb_slowdown — 反映"slowest rank 让
    其他 ranks 空等"导致的有效利用率下降。
    """
    if imb_slowdown <= 1.0:
        return est
    updates = {"flops": est.flops / imb_slowdown}
    return dc_replace(est, **updates)


def _bwd_duration_for_fa(node: ComputeNode, bf: float, gpu_type: str) -> float:
    """给 FA/MLA bwd event 算 duration（用 fag_util 替代 fwd 的 util）。

    其他算子退化为 `node.duration × bf`。
    """
    if node.op_class not in _FA_OP_CLASSES:
        return node.duration * bf
    dtype = node.extras.get("dtype", "bf16")
    fa_fwd = node.extras.get("util", None)
    if not fa_fwd or fa_fwd <= 0:
        # 兜底：fwd extras 里没存 util，退化用 backward_factor
        return node.duration * bf
    fag = fag_util(gpu_type, dtype)
    if fag <= 0:
        return node.duration * bf
    return node.duration * bf * (fa_fwd / fag)

NodeType = Literal["compute", "comm"]
Stream = Literal["tensorcore", "flash_attn", "vector", "comm", "other"]
Phase = Literal["fwd", "bwd", "optim", "embed", "lm_head", "recompute"]


@dataclass
class ComputeNode:
    name: str
    node_type: NodeType
    stream: Stream
    phase: Phase
    duration: float
    flops_useful: float  # for MFU numerator
    flops_hw: float      # for HFU numerator (includes recompute)
    mem_bytes: float
    op_class: str
    extras: dict = field(default_factory=dict)
    # **2026-05 新增**: opt-in 显式 deps (按 v1 ComputeNode.name 列表), 默认空。
    # v2 adapter (compute_graph_v2.convert_v1_graph_to_dag) 看到非空时 **优先
    # honor**, 跳过 pattern-match dep 推导 (用户显式控制)。 留空 → fallback
    # 到原 last_compute_id / _A2A_DISPATCH_CONSUMER 等 pattern match。
    # 主要场景: domino_ep 把 a2a/expert/combine 拆 N chunks, chunk[i] expert
    # 必须 dep on chunk[i] dispatch (而非 last 一个), pattern match 无法区分
    # chunk, 必须显式 deps。
    explicit_deps: tuple[str, ...] = field(default_factory=tuple)
    # **EEE-1/2 修 (2026-05-27)**: MemoryObject lifecycle 抽象 — 节点声明消费
    # (inputs) + 产生 (outputs) 的 MemoryObject obj_id 列表。 命名遵循
    # llmperf.core.memory_object 的 act_name/param_name/grad_name helper。
    # 默认 () 空 tuple, v1 simulator 跟 aggregate bytes 路径完全忽略 (向后兼容);
    # v2 simulator_dag enable_memory_lifecycle=True 时走 MemoryPool 路径,
    # op activate 时 alloc outputs + add_ref inputs, deactivate 时 release_ref。
    # Phase 2 逐步给每个 _emit_* 填这俩字段; Phase 3 simulator 切换。
    inputs: tuple[str, ...] = field(default_factory=tuple)
    outputs: tuple[str, ...] = field(default_factory=tuple)


@dataclass
class ComputeGraph:
    """Per-microbatch graph + microbatch count + PP stage info."""

    nodes: list[ComputeNode]
    n_microbatches: int
    pp_size: int = 1
    layers_per_stage: int = 0  # informational only

    @property
    def total_useful_flops(self) -> float:
        return sum(n.flops_useful for n in self.nodes) * self.n_microbatches

    @property
    def total_hw_flops(self) -> float:
        return sum(n.flops_hw for n in self.nodes) * self.n_microbatches


# **EEE-2c 修 (2026-05-28)**: 自动从 fwd node IO 推 bwd node IO


def _bwd_io_from_fwd(fwd_inputs: tuple[str, ...],
                     fwd_outputs: tuple[str, ...],
                     bwd_part: str | None = None) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """从 fwd op 的 inputs/outputs 推 bwd op 的 inputs/outputs (autograd graph 反向)。

    物理对应 PyTorch autograd:
    - bwd op 消费: 上层 grad (= grad of each fwd_output) + fwd 用过的 activation
      (re-read for grad math, 但 param 不 re-read for input grad — 对应 gemm 拆 W)
    - bwd op 产生: 本层 grad input (= grad of each non-param fwd_input)

    `bwd_part` 区分 gemm 拆 bwd_input / bwd_weight:
    - `"input"`: inputs=(grad_fwd_out, param), outputs=(grad_act_in,)
                # 用 param 算 ∂L/∂x = ∂L/∂y · W^T
    - `"weight"`: inputs=(grad_fwd_out, act_in), outputs=(grad_param,)
                  # 用 act_in 算 ∂L/∂W = x · ∂L/∂y
    - `None` (单 bwd, e.g. rmsnorm/fa/swiglu): inputs=(grad_fwd_out, *fwd_in),
                outputs=(grad_of(act_in for non-param in fwd_in),)

    Examples:
    - rmsnorm: fwd in=(act_x,) out=(act_y,) → bwd in=(grad_act_y, act_x), out=(grad_act_x,)
    - gemm bwd_input: fwd in=(act_x, param) out=(act_y,)
        → bwd_input in=(grad_act_y, param), out=(grad_act_x,)
    - gemm bwd_weight: fwd in=(act_x, param) out=(act_y,)
        → bwd_weight in=(grad_act_y, act_x), out=(grad_param,)
    """
    if not fwd_inputs and not fwd_outputs:
        return (), ()
    grad_outs = tuple(grad_of(o) for o in fwd_outputs)
    if bwd_part == "input":
        # 用 param 算 input grad
        params = tuple(i for i in fwd_inputs if is_param_obj(i))
        non_params = tuple(i for i in fwd_inputs if not is_param_obj(i))
        return grad_outs + params, tuple(grad_of(i) for i in non_params)
    if bwd_part == "weight":
        # 用 activation 算 weight grad
        params = tuple(i for i in fwd_inputs if is_param_obj(i))
        non_params = tuple(i for i in fwd_inputs if not is_param_obj(i))
        return grad_outs + non_params, tuple(grad_of(p) for p in params)
    # 单 bwd: 消费 grad + all fwd inputs (含 param 给 chain rule),
    # 产 grad for all non-param inputs (param 不产 grad, 走 weight bwd)
    non_params = tuple(i for i in fwd_inputs if not is_param_obj(i))
    return grad_outs + tuple(fwd_inputs), tuple(grad_of(i) for i in non_params)


def _stream_for(op_class: str, node_type: NodeType) -> Stream:
    """Map op_class to one of 4 streams (M4)，按 op_model unit_type 分类：

    - **tensorcore** (AIC + 部分 MIX_AIC):
        gemm / lm_head (AIC)、muon_optimizer / moe_router (MIX_AIC) ——
        都跑 Tensor Core / Cube 主导，但**不**跟 FA 在同时段（FA 有专用 warpgroup
        在 Hopper+ 上能跟 tensorcore 并发，所以分独立 stream）。
        Muon Newton-Schulz iter 主体是 X@X.T matmul；moe_router flops 99.98% 是
        Router Linear (gemm)，所以归这里跟其他 gemm 同档调度。
    - **flash_attn** (special MIX_AIC for overlap modeling):
        flash_attn / mla_attn —— FA-3 / Ascend FlashAttention 把 QK^T (cube) +
        softmax (vector) + AV (cube) fused 一个 warpgroup-specialized kernel，
        能跟其他 tensorcore op 并发 → 独立 stream 让模拟器知道可以 overlap。
    - **vector** (AIV + MIX_AIV):
        rmsnorm / swiglu / rope / loss / embedding / optimizer (AdamW) /
        moe_dispatch / moe_combine / add / mul —— 跑 CUDA core / Vector unit。
    - **comm** : all collectives + p2p (跟 compute 并发，靠 NIC/UnifiedBus)。

    单元类型 (AIC/MIX_AIC/AIV/MIX_AIV) 的精确分类见 `op_model._OP_UNIT_TYPE`。
    """
    if node_type == "comm":
        return "comm"
    if op_class in ("flash_attn", "mla_attn"):
        return "flash_attn"
    # All other cube-class ops (AIC + non-FA MIX_AIC) go to tensorcore stream
    if op_class in ("gemm", "lm_head", "muon_optimizer", "moe_router"):
        return "tensorcore"
    return "vector"


def build_graph(
    model: ModelConfig,
    strategy: ParallelStrategy,
    op: OpModel,
    *,
    stage_idx: int = 0,
) -> ComputeGraph:
    """Generic graph builder: routes to per-attention-type sub-builder."""
    if model.attn_type == "csa_hca":
        return _build_csa_hca_graph(model, strategy, op, stage_idx=stage_idx)
    if model.attn_type in ("mla", "mla_dsa"):
        return _build_mla_moe_graph(model, strategy, op, stage_idx=stage_idx)
    return _build_gqa_dense_graph(model, strategy, op, stage_idx=stage_idx)


# Backwards-compat for M0 callers
def build_dense_graph(
    model: ModelConfig,
    strategy: ParallelStrategy,
    op: OpModel,
) -> ComputeGraph:
    return build_graph(model, strategy, op)


# ─────────────────────── helpers ───────────────────────


def _layer_range_for_stage(num_layers: int, pp: int, stage_idx: int) -> tuple[int, int]:
    """Distribute transformer layers across pp stages with end-stage relief.

    Stage 0 holds the embedding and stage pp-1 holds lm_head + MTP heads,
    which add wall-clock work that gates DualPipe / 1F1B (slowest stage
    sets t_per_mb). To balance, give the first and last stages one fewer
    transformer layer when possible — the saved time absorbs embed/lm_head.
    Falls back to even split when num_layers is too small to spare layers.
    """
    if pp <= 1:
        return 0, num_layers
    # Decide whether to apply end-stage relief
    relief = pp >= 4 and num_layers >= pp + 2
    if relief:
        # We want edge_size = middle_size - 1; solve middle_size from total.
        middle_size = (num_layers + 2) // pp
        edge_size = max(1, middle_size - 1)
        sizes = [edge_size] + [middle_size] * (pp - 2) + [edge_size]
        residual = num_layers - sum(sizes)
        # Distribute extra layers across middle stages; remove from middle if negative
        i = 1
        while residual > 0 and i < pp - 1:
            sizes[i] += 1
            residual -= 1
            i = i + 1 if i + 1 < pp - 1 else 1
        while residual < 0 and any(sizes[1:-1]):
            sizes[pp // 2] = max(1, sizes[pp // 2] - 1)
            residual += 1
    else:
        base = num_layers // pp
        extra = num_layers - base * pp
        sizes = [base + (1 if i < extra else 0) for i in range(pp)]
    start = sum(sizes[:stage_idx])
    end = start + sizes[stage_idx]
    return start, end


def _mark_recompute_eligible_fwd_nodes(
    nodes: list[ComputeNode],
    recompute_mode: str,
) -> None:
    """**KKK-1 修 (2026-05-28) + LLL-2C 修 (2026-05-28)**: 给 fwd op 加
    `extras['recompute_eligible']=True` 标记, simulator EEE-3 lifecycle 路径
    `_on_op_deactivate` fwd phase 检测此 flag 让 ACTIVATION ref=0 立即 free
    (跟 PyTorch gradient checkpointing 一致)。

    Mode 语义 (跟真实 PyTorch `torch.utils.checkpoint.checkpoint()` 对应):
    - **full**: 整层 ckpt segment, 段内 **所有** fwd 节点 (compute + comm 含
      MoE a2a / router) 标 eligible, 跑完即弃, bwd 通过 `_emit_recompute_real`
      emit 的 recompute pass node 重算。 **LLL-2C 修**: 之前漏 MoE-specific op
      (moe_a2a_dispatched/reverse, moe_router_topk, moe_combined 等), 让 53 layer
      跑完后 605 个 fwd ACTIVATION 累 GPU 撞 cap, full mode 应该 cover 全节点
    - **sublayer / fine_grained**: paper Megatron selective recompute 简化,
      只标 `_RECOMPUTE_SELECTORS["sublayer"]` 内的 rmsnorm/swiglu
    - **selective**: FA-only recompute (selector 空, 不标任何)
    - **none**: 不标, fwd ACTIVATION 留到 iter 末 force_cleanup_transient
    """
    if recompute_mode == "none":
        return
    if recompute_mode == "full":
        # LLL-2C: full mode 整层 ckpt, 不限 node_type 跟 op_class (compute + comm
        # 都属 ckpt segment)。 真实 PyTorch checkpoint(layer_fn) 包整 layer fwd,
        # 中间所有 op (含 a2a / router / expert / norm) activation 都弃。
        for n in nodes:
            if n.phase == "fwd":
                if n.extras is None:
                    n.extras = {}
                n.extras["recompute_eligible"] = True
        return
    # sublayer / fine_grained / selective: 按 selector (仅 compute op)
    selector = _RECOMPUTE_SELECTORS.get(recompute_mode, frozenset())
    if not selector:
        return
    for n in nodes:
        if (n.phase == "fwd" and n.node_type == "compute"
                and n.op_class in selector):
            if n.extras is None:
                n.extras = {}
            n.extras["recompute_eligible"] = True


def _emit_recompute_real(
    nodes: list[ComputeNode],
    recompute_mode: str,
) -> None:
    """**DD (2026-05)**: 真实 mirror fwd 算子, emit phase='recompute' 节点。

    取代旧 `_emit_recompute_extra` 的 (stream, op_class) 聚合做法 (用户截图发现
    一个 `recompute_extra_gemm` dur=6.4s 大块, 不像真实算子)。

    新机制:
    - 按 `_RECOMPUTE_SELECTORS[recompute_mode]` filter fwd compute op_class
    - 每个选中的 fwd op 复制一份 phase='recompute' 节点 (per-layer, per-op),
      duration/mem 直接 mirror fwd src (= fwd 算一次的成本, roofline 等价)
    - `flops_useful=0` (不计 MFU, 因 recompute 对 model 精度无贡献)
    - `flops_hw = src.flops_useful` (计 HFU, 跟旧聚合同语义)
    - `explicit_deps`: 同 layer 内 recompute 链 + 每 layer 第一个 bwd 节点
      append 上层 last recompute (= PyTorch ckpt 物理: 本层 recompute 完才能跑本层 bwd)

    物理对应: PyTorch gradient checkpointing 在每 layer bwd 前先 recompute 该 layer
    的 fwd activation, 然后跑 bwd。 explicit_deps 让 simulator 调度跟此一致, 不再
    是旧机制的"一个 6.4s 大块自由调度"。
    """
    selector = _RECOMPUTE_SELECTORS.get(recompute_mode, frozenset())
    if not selector:
        return

    # 按 layer_idx (从 name parse) 分组收集 fwd compute 节点 +
    # 记录 stage 内 last fwd compute name (作为 "fwd 完成" 哨兵, 给最高 layer 的
    # recompute 当 gate, 避免 recompute 跟 fwd 并行抢 vector stream)
    fwd_by_layer: dict[int, list[ComputeNode]] = defaultdict(list)
    last_fwd_name: str | None = None
    for n in nodes:
        if n.phase != "fwd" or n.node_type != "compute":
            continue
        last_fwd_name = n.name   # 持续 overwrite, 留最后一个 fwd compute
        layer_idx = _layer_idx_from_name(n.name)
        if layer_idx is None:
            continue  # e.g. lm_head_fwd / embed_fwd 没 layer prefix, 不复算
        if n.op_class not in selector:
            continue
        fwd_by_layer[layer_idx].append(n)
    if not fwd_by_layer:
        return

    # 第一步: 每 layer emit mirror recompute 节点链 (同 layer 按 fwd 顺序)
    # 同时记录每 layer 第一个 recompute 节点在 nodes list 的 index, 后续要给它
    # append inter-layer dep (gate 它 fire 时机)
    recompute_last_by_layer: dict[int, str] = {}
    recompute_first_idx_by_layer: dict[int, int] = {}
    for layer_idx in sorted(fwd_by_layer):
        last_name = None
        for src in fwd_by_layer[layer_idx]:
            new_name = f"L{layer_idx}/recompute_{src.op_class}"
            new_extras = dict(src.extras or {})
            new_extras["recompute_mode"] = recompute_mode
            new_extras["recompute_layer_idx"] = layer_idx
            explicit = (last_name,) if last_name else ()
            if last_name is None:
                # 第一个 recompute 节点 (即将 append), index = 当前 len(nodes)
                recompute_first_idx_by_layer[layer_idx] = len(nodes)
            nodes.append(
                ComputeNode(
                    name=new_name,
                    node_type="compute",
                    stream=src.stream,
                    phase="recompute",
                    duration=src.duration,           # mirror fwd dur
                    flops_useful=0.0,                 # 不计 MFU
                    flops_hw=src.flops_useful,        # 计 HFU
                    mem_bytes=src.mem_bytes,
                    op_class=src.op_class,
                    extras=new_extras,
                    explicit_deps=explicit,
                    # **EEE-2c 修 (2026-05-28)**: recompute mirror fwd IO
                    # (短瞬 activation, ref=0 + iter 末 cleanup free)
                    inputs=src.inputs,
                    outputs=src.outputs,
                )
            )
            last_name = new_name
        if last_name:
            recompute_last_by_layer[layer_idx] = last_name

    # 第二步: 收集 bwd 节点的 first + last 位置 (per layer)
    # - first_bwd_by_layer: layer K 的 first bwd op idx (给它 append recompute_K 依赖)
    # - last_bwd_by_layer:  layer K 的 last bwd op name (做 layer K-1 的 recompute gate)
    first_bwd_by_layer: dict[int, int] = {}
    last_bwd_by_layer: dict[int, str] = {}
    for idx, n in enumerate(nodes):
        if n.phase != "bwd" or n.node_type != "compute":
            continue
        layer_idx = _layer_idx_from_name(n.name)
        if layer_idx is None:
            continue
        if layer_idx not in first_bwd_by_layer:
            first_bwd_by_layer[layer_idx] = idx
        last_bwd_by_layer[layer_idx] = n.name   # 持续 overwrite

    # 第三步: 每 layer 第一个 bwd append explicit_deps += last_recompute
    # 物理: 本层 recompute 完才能跑本层 bwd
    for layer_idx, last_re in recompute_last_by_layer.items():
        bwd_idx = first_bwd_by_layer.get(layer_idx)
        if bwd_idx is None:
            continue
        n = nodes[bwd_idx]
        n.explicit_deps = tuple(list(n.explicit_deps or ()) + [last_re])

    # 第四步 (**bugfix 2026-05-27**): 加 inter-layer recompute gate, 避免所有
    # layer 的 recompute 在 t=0 全部 ready 一起抢 vector stream, 让 CP heuristic
    # 走偏 (e.g. low-layer recompute 先跑挤掉 high-layer recompute → high-layer
    # bwd 卡住等 recompute → 整条 bwd 链停摆, 用户截图 30% 尾部空洞 root cause)。
    #
    # PyTorch checkpoint 真实物理: layer K 的 recompute 在 layer K+1 的 bwd 完成
    # 后才 fire (因为 bwd 逆序 K+1 → K → K-1, 每跑一 layer bwd 前才重算该 layer
    # activation)。 对应 dep:
    #   - recompute_K[first].explicit_deps += last_bwd_of_layer_{K+1}    (K < K_max)
    #   - recompute_K_max[first].explicit_deps += last_fwd_name           (K = K_max,
    #     等 fwd 完整跑完再开始, 避免跟 fwd 抢 vector stream)
    for layer_idx, first_re_idx in recompute_first_idx_by_layer.items():
        next_layer = layer_idx + 1
        if next_layer in last_bwd_by_layer:
            gate = last_bwd_by_layer[next_layer]
        elif last_fwd_name is not None:
            # 最高 layer (stage 内 layer 末) → 等 fwd 跑完
            gate = last_fwd_name
        else:
            continue
        n = nodes[first_re_idx]
        n.explicit_deps = tuple(list(n.explicit_deps or ()) + [gate])


def _emit_inter_layer_bwd_deps(nodes: list[ComputeNode]) -> None:
    """**RR-A 修 (2026-05-27)** + **UU 修 (2026-05-27)**: 加 inter-layer bwd 串行
    dep, 强制 88 layer 按 reverse 顺序串行 bwd (PyTorch single-device autograd
    真实物理)。

    **问题** (RR-A 初版只解决一半): 88 layer 的 bwd 节点全部 ready at t=0,
    simulator heap 按 (earliest_start, -CP) 排序 → MoE expert bwd (CP 长) 抢先
    跑, MLA weight grad (sink, CP 短) 排队到 iter 末尾 → cube stream 上 88 个
    layer 的 MoE 全跑完才跑 88 个 layer 的 MLA weight grad, fa stream 上 88
    个 fa_bwd 早早跑完 → 用户截图 timeline FA 跟 Cube 不交错。

    **RR-A 初版** 用 `last_bwd_by_layer[K] = single name` (持续 overwrite, 拿到
    list 中最后出现的 bwd op = rmsnorm1_bwd_K), 只让 layer K-1 的 first bwd
    等 rmsnorm1_bwd_K。 但 c_q_bwd_weight_K 等 weight grads (sink) 不被这个
    dep 约束 → 仍被 CP-priority 推到 iter 末尾, 用户实测 L85.c_q_bwd_weight
    在 336s (iter 末) 而 L85.fa_bwd 在 7s, 差 329s。

    **物理**: PyTorch single-device autograd 在 default stream 上严格 FIFO,
    每个 gemm 立即跑 bwd_input + bwd_weight, weight grads 不会被推到末尾。
    layer K 的全部 bwd ops (含 weight grads) 都必须在 layer K-1 开始之前完成。

    **UU 修法 (方案 B)**: `last_bwd_by_layer` 改成 `bwd_ops_by_layer[K] = list of
    所有 bwd ops names`, layer K-1 的 first bwd 显式 dep on **layer K 的全部
    bwd ops 列表** (含 weight grads), 强制 weight grads 也必须在 next layer 前
    完成。

    **影响**:
    - iter_time 几乎不变 (weight grads 不在 critical path, 加 dep 只是约束它们
      必须在某时刻前完成, 不延长总时间)
    - timeline 视觉上 cube stream 88 个 layer 内 input + weight 紧挨, 跟 PyTorch
      物理一致, 不再后半全是 weight grads 堆积
    - 每个 layer K-1 的 first bwd op deps list 变长 (~15-20 个 names per layer),
      88 layer × 17 dep ≈ 1500 个新 dep, 跟整图比例小
    """
    from collections import defaultdict
    first_bwd_by_layer: dict[int, int] = {}
    bwd_ops_by_layer: dict[int, list[str]] = defaultdict(list)
    # WWW (2026-05-28): 也收集 lm_head_bwd / ce_loss_bwd / mtp_*_bwd 这些 head 类
    # bwd 节点 (不带 L{i} layer prefix), 作为 last layer first bwd 的 dep 兜底。
    head_bwd_names: list[str] = []
    for idx, n in enumerate(nodes):
        if n.phase != "bwd" or n.node_type != "compute":
            continue
        layer_idx = _layer_idx_from_name(n.name)
        if layer_idx is None:
            # 没 layer prefix 的 bwd op = lm_head_bwd_input/weight / ce_loss_bwd /
            # mtp_lm_head_bwd_* / mtp_rmsnorm_h_bwd 等 head 类 bwd 链上的节点
            head_bwd_names.append(n.name)
            continue
        if layer_idx not in first_bwd_by_layer:
            first_bwd_by_layer[layer_idx] = idx
        bwd_ops_by_layer[layer_idx].append(n.name)   # UU 修: 累积所有 bwd of K

    # layer K 的 first bwd 必须 dep on layer K+1 的**全部** bwd ops
    # (含 weight grads, 让它们不被 CP-priority 推到 iter 末尾)
    for layer_idx, first_idx in first_bwd_by_layer.items():
        next_layer = layer_idx + 1
        if next_layer not in bwd_ops_by_layer:
            # **WWW 修 (2026-05-28)**: K 是最高 layer (e.g. L60) — 真因发现:
            # last layer first bwd (= residual_ffn_bwd) 之前缺 dep 让它 ready
            # at t=0, simulator 在 fwd 还没跑 lm_head 就让 last layer bwd 链
            # fire (用户截图: L59 moe_expert_down_bwd_weight 在 t=31 ms 启动,
            # fwd 还没跑到 lm_head)。 物理: last layer first bwd 必须等
            # lm_head_bwd_input 产 grad_act_residual_ffn 才能跑。
            # 兜底: 让最高 layer 的 first bwd 显式 dep on **全部** head 类
            # bwd 节点 (lm_head_bwd / ce_loss_bwd / mtp_*_bwd), 强制 fwd →
            # lm_head_fwd → ce_loss_fwd → ce_loss_bwd → lm_head_bwd_input
            # 链跑完才能进入 last layer bwd。
            if head_bwd_names:
                n = nodes[first_idx]
                n.explicit_deps = tuple(
                    list(n.explicit_deps or ()) + head_bwd_names
                )
            continue
        n = nodes[first_idx]
        n.explicit_deps = tuple(
            list(n.explicit_deps or ()) + bwd_ops_by_layer[next_layer]
        )


def _tp_allreduce_node(
    name: str,
    n_ranks: int,
    bytes_total: float,
    phase: Phase,
    scope: str = "intra_node",
    *,
    inputs: tuple[str, ...] = (),
    outputs: tuple[str, ...] = (),
) -> ComputeNode:
    return ComputeNode(
        name=name,
        node_type="comm",
        stream="comm",
        phase=phase,
        duration=0.0,
        flops_useful=0.0,
        flops_hw=0.0,
        mem_bytes=bytes_total,
        op_class="allreduce",
        # dim="tp": 这个 helper 专门用于 TP-AR（intra-layer activation /
        # grad-W sync），dashboard 按维度分组用得着
        extras={"n_ranks": n_ranks, "scope": scope, "dim": "tp"},
        inputs=inputs,
        outputs=outputs,
    )


def _alltoall_node(
    name: str,
    n_ranks: int,
    bytes_total: float,
    phase: Phase,
    scope: str | None = None,
    balancing_strategy: str | None = None,
    load_balance_factor: float | None = None,
    explicit_deps: tuple[str, ...] = (),
    extra_extras: dict | None = None,
    *,
    inputs: tuple[str, ...] = (),
    outputs: tuple[str, ...] = (),
) -> ComputeNode:
    """Build an alltoall node.

    **EP placement policy: FASTEST_THAT_FITS**（doc/modeling/comm_placement.md §1）。
    EP A2A 单次量大（act × top_k × dtype × 2 方向 × L_moe），即使 DualPipe
    hide 0.80，暴露的 0.20 也是 critical path 大头——必须走能容纳 n_ranks 的
    最快 tier。注意 EP 组 size 可能大于 fastest tier domain（DSV3 ep=64 fit
    switch_64; ep=256 需要 superpod_1024），所以**不能强制 FASTEST**。

    `scope=None` (默认) → 下游 `_annotate_scope` + `comm_model._pick_tier(n_ranks)`
    自动选最小能容纳 n_ranks 的 tier。**注意**：legacy 旧值 `"intra_node"` 被
    `_annotate_scope` 无脑覆盖成 None，从未真正生效，2026-05 改默认 None 反映
    真实行为，避免读 helper 默认值产生"EP 走 intra_node"的错觉。

    `load_balance_factor`（可选）：覆盖 `_LBF_BY_STRATEGY[balancing_strategy]`，
    用于 MoE a2a 按 experts_per_rank 动态计算 skew。详见 _moe_a2a_lbf。
    """
    extras: dict = {
        "n_ranks": n_ranks,
        "scope": scope,
        "balancing_strategy": balancing_strategy,
        "dim": "ep",
    }
    if load_balance_factor is not None:
        extras["load_balance_factor"] = load_balance_factor
    if extra_extras:
        extras.update(extra_extras)
    return ComputeNode(
        name=name,
        node_type="comm",
        stream="comm",
        phase=phase,
        duration=0.0,
        flops_useful=0.0,
        flops_hw=0.0,
        mem_bytes=bytes_total,
        op_class="alltoall",
        # dim="ep": EP dispatch/combine 是 MoE 路由 all2all
        extras=extras,
        explicit_deps=explicit_deps,
        inputs=inputs,
        outputs=outputs,
    )


def _moe_a2a_lbf(
    balancing_strategy: str | None,
    moe_imbalance: float,  # noqa: ARG001 — 保留 API 形参，物理上已经在 bytes 里吸收
    experts_per_rank: float,
) -> float:
    """MoE alltoall **load balance factor**（动态 skew）。

    **重要：避免跟 bytes 双重计费**。`compute_graph` 里已经把 `eff_cap = max(cap,
    1+moe_imbalance)` 乘到 a2a_bytes 里——这等价于"最热 rank 的 link 上多传
    eff_cap× bytes"。skew 那侧再额外乘 (1+moe_imbalance) 就 double-counted，
    单 a2a 时间会膨胀到 ~1.7×（test_imbalance_grows_a2a_duration 捕获）。

    所以 lbf 只用 **strategy 基线 + experts_per_rank 平滑**：
    1. 基线 balancing_strategy：aux_loss=0.85 / noaux_tc=0.95 / expert_choice=1.00
       （source: doc/modeling/comm_model.md §5.2，跟 comm_model._LBF_BY_STRATEGY 一致）
    2. **experts_per_rank 平滑**：当一 rank 持多个专家时，CLT 让 rank 间总工作
       量方差按 1/√(experts_per_rank) 缩减——正是 EP=64 (4 experts/rank) 比
       EP=256 (1 expert/rank) 更"耐受"热点的物理原因。formula:
         eff_imb = base_imb / √(experts_per_rank)
       例（noaux_tc 默认）：
         - experts_per_rank=1  (EP=256): eff_imb = 0.05/1.0 = 0.050 → lbf=0.952
         - experts_per_rank=4  (EP=64):  eff_imb = 0.05/2.0 = 0.025 → lbf=0.976
         - experts_per_rank=16 (EP=16):  eff_imb = 0.05/4.0 = 0.012 → lbf=0.988

    返回 ∈ (0.5, 1.0]，会被 comm_model.estimate 拿去算 skew = 1/lbf。

    注意：高 moe_imbalance（如 0.30）已经通过 bytes scaling 让 a2a 慢 ~30%；
    这里 lbf 只贡献 CLT 平滑对小幅基线不均衡的修正（量级 1-5%）。
    """
    import math

    base_lbf = {
        "aux_loss": 0.85,
        "noaux_tc": 0.95,
        "expert_choice": 1.00,
        None: 0.85,
    }.get(balancing_strategy, 0.85)
    base_imb = 1.0 - base_lbf
    ep_smoothing = math.sqrt(max(1.0, experts_per_rank))
    eff_imb = base_imb / ep_smoothing
    lbf = 1.0 / (1.0 + eff_imb)
    return max(0.5, min(1.0, lbf))


def _emit_optimizer_step(
    nodes: list[ComputeNode],
    op: OpModel,
    model: ModelConfig,
    local_params: float,
) -> None:
    """Emit optimizer step events based on `model.optimizer`.

    - "adamw"        → 1 event：op.optimizer_step (vector, AdamW m/v IO)
    - "muon"         → 1 event：op.muon_step      (tensorcore, NS iter matmul)
    - "muon_hybrid"  → 2 events：~99% params Muon + ~1% AdamW
      (transformer 里 ≥2D 矩阵参数走 Muon，norm weights / biases 走 AdamW；
      DSV3/V4 paper §3.5 明示这种切分。1% 是一阶估计，避免引入精确切分逻辑
      —— 实际占比因 model 而异，但 norm+bias 量级永远 << ≥2D matmul weights)

    **额外**：optimizer 之前 emit 一个 `grad_clip` vector op，覆盖：
      - 全 param 的 l2-norm reduction (read grad: P × 2 bytes)
      - clip scale 应用到所有 grad (read+write grad: P × 4 bytes)
    这是真实训练里几乎所有 framework 都做的事 (PyTorch grad_norm_clipping_,
    JAX optax.clip_by_global_norm)，量级 ~vector op pass 一次全 param。
    """
    # ── grad clipping pass (vector op, 早于 optimizer)──
    # 一次 reduce + 一次 scale = 大约等于 add 操作 over local_params 元素。
    # 形状 (1, 1, local_params) 让 op.add 算成 vector 时间。bwd_factor=1 (不
    # 反向)；phase="optim" 让它落在 iter 末尾跟 optimizer 一起。
    if local_params > 0:
        _emit(
            nodes,
            "grad_clip",
            op.add(1, 1, int(local_params), "fp32"),  # FP32 master grad
            phase="optim",
        )

    # **HHHH-2 修 (2026-05-29)**: optimizer 节点显式 emit `optim_state_*` outputs,
    # 让 simulator lifecycle alloc OPTIM_STATE obj 反映 Adam master+m+v / Muon
    # master 的 fp32 持久 buffer (PARAM_SHARD 之外, 跟 PyTorch optimizer.state 一致)。
    # extras["optimizer"] 让 _instantiate_output OPTIM_STATE 分支 mul=3 (Adam) / 1 (Muon)。
    optim = getattr(model, "optimizer", "adamw")
    if optim == "muon":
        _emit(nodes, "optimizer_step_muon", op.muon_step(local_params),
              phase="optim",
              outputs=("optim_state_muon",),
              extra_extras={"optimizer": "muon"})
    elif optim == "muon_hybrid":
        muon_frac = 0.99
        muon_p = local_params * muon_frac
        adamw_p = local_params - muon_p
        _emit(nodes, "optimizer_step_muon", op.muon_step(muon_p),
              phase="optim",
              outputs=("optim_state_muon",),
              extra_extras={"optimizer": "muon"})
        if adamw_p > 0:
            _emit(nodes, "optimizer_step_adamw", op.optimizer_step(adamw_p),
                  phase="optim",
                  outputs=("optim_state_adamw",),
                  extra_extras={"optimizer": "adamw"})
    else:  # "adamw" or unknown → AdamW default
        _emit(nodes, "optimizer_step", op.optimizer_step(local_params),
              phase="optim",
              outputs=("optim_state_adamw",),
              extra_extras={"optimizer": "adamw"})


def _emit(
    nodes: list[ComputeNode], name: str, est, phase: Phase,
    *, replication: int = 1,
    explicit_deps: tuple[str, ...] = (),
    extra_extras: dict | None = None,
    inputs: tuple[str, ...] = (),
    outputs: tuple[str, ...] = (),
) -> None:
    """Emit a compute event.

    `replication` 标记 tile 内有多少 ranks 重复做这个事件（同样数据 + 同样
    weight）。例：attn_tp=1 in tp=8 tile → attention 的 replication=8。
    cluster_useful_flops 用这个值除以避免 over-count。
    默认 replication=1（同质场景或 vector 类不复制的事件）。

    `explicit_deps` (D2/D3 2026-05): opt-in 显式 v1 deps (按 v1 node name),
    v2 adapter `convert_v1_graph_to_dag` 优先 honor。 主用 domino_ep chunk 化:
    chunk[i] expert 必须 dep on chunk[i] dispatch (pattern match 无法区分 chunk)。

    `extra_extras`: 额外 extras 字段 (e.g. domino_chunk index)。

    **EEE-2 修 (2026-05-27)**: `inputs` / `outputs` 声明 MemoryObject 生命周期。
    用 `llmperf.core.memory_object.act_name/param_name/grad_name` 命名 helper 生成
    obj_id。 v2 simulator (enable_memory_lifecycle=True) 用这俩字段调 MemoryPool:
    op activate → alloc outputs + add_ref inputs, deactivate → release_ref inputs。
    默认 () 向后兼容; Phase 2a/b/c 逐步填。
    """
    extras = {
        "dtype": est.dtype, "util": est.util,
        "replication": int(replication),
    }
    # 算子 shape (M/N/K for gemm, B/H/S/d_h for FA, ...) — 给 dashboard hover 用
    if getattr(est, "shape", None):
        extras["shape"] = est.shape
    # R/W 分量 — 给 MBU "critical path" 计算用（max(R,W)/BW）
    if getattr(est, "mem_read_bytes", 0.0):
        extras["mem_read_bytes"] = est.mem_read_bytes
    if getattr(est, "mem_write_bytes", 0.0):
        extras["mem_write_bytes"] = est.mem_write_bytes
    if extra_extras:
        extras.update(extra_extras)
    nodes.append(
        ComputeNode(
            name=name,
            node_type="compute",
            stream=_stream_for(est.op_class, "compute"),
            phase=phase,
            duration=est.duration,
            flops_useful=est.flops,
            flops_hw=est.flops,
            mem_bytes=est.mem_bytes,
            op_class=est.op_class,
            extras=extras,
            explicit_deps=explicit_deps,
            inputs=inputs,
            outputs=outputs,
        )
    )


# ─────────────────── GQA / dense (M0 retained) ───────────────────


def _build_gqa_dense_graph(
    model: ModelConfig,
    strategy: ParallelStrategy,
    op: OpModel,
    *,
    stage_idx: int = 0,
) -> ComputeGraph:
    if model.is_moe:
        # Dense-attention models with MoE FFN handled via the MLA/MoE builder.
        return _build_mla_moe_graph(model, strategy, op, stage_idx=stage_idx)

    dtype = strategy.amp_dtype
    B = strategy.micro_batch
    S = strategy.seq_len
    d = model.hidden_size
    h = model.num_attention_heads
    kv = model.num_kv_heads or h
    head_dim = d // h
    ffn = model.ffn_hidden_size
    # ── 显式 per-component TP（dense 模型没有 MoE，只用 attn_tp + dense_ffn_tp）──
    tp = strategy.tp
    attn_tp = strategy.attn_tp
    dense_ffn_tp = strategy.dense_ffn_tp
    attn_repl = strategy.attn_replication_factor
    dense_ffn_repl = strategy.dense_ffn_replication_factor
    pp = strategy.pp

    nodes: list[ComputeNode] = []
    layer_start, layer_end = _layer_range_for_stage(model.num_layers, pp, stage_idx)

    # **EEE-2a (2026-05-27)**: layer K 的输入 activation obj_id 推导。
    # layer 0 在 stage 0 → 来自 embedding; 其它层 → 来自前一层 residual_ffn output。
    # PP 跨 stage 第一层 (stage>0, layer=layer_start) 严格说应是 pp_recv 拿到的
    # activation, 但 v1 graph 没 emit pp_recv 节点 (在 parallel_mapper 注入), 这里
    # 简化用 `pp_recv_act` 占位 (parallel_mapper 的 pp_recv_fwd 节点应 produce 同名)。
    def _layer_input_id(layer_idx: int) -> str:
        if layer_idx == 0 and stage_idx == 0:
            return act_name(None, "embed")
        if layer_idx == layer_start and stage_idx > 0:
            return act_name(None, "pp_recv_fwd")
        return act_name(layer_idx - 1, "residual_ffn")

    # ─── Embedding only on stage 0 ───
    if stage_idx == 0:
        _emit(nodes, "embedding", op.embedding(B, S, d, dtype), phase="embed",
              replication=tp,
              inputs=(),
              outputs=(act_name(None, "embed"),))

    # ─── Per-layer fwd ───
    for layer_idx in range(layer_start, layer_end):
        kv_dim = d * kv // h
        m_qkv = B * S
        n_qkv = (d + 2 * kv_dim) // attn_tp
        k_qkv = d

        L = layer_idx
        layer_in = _layer_input_id(L)
        # MemoryObject obj_id (用 act_name/param_name helper 一致生成)
        id_rmsnorm1   = act_name(L, "rmsnorm1")
        id_qkv        = act_name(L, "qkv")
        id_rope       = act_name(L, "rope")
        id_fa         = act_name(L, "fa")
        id_out_proj   = act_name(L, "out_proj")
        id_resid_attn = act_name(L, "residual_attn")
        id_rmsnorm2   = act_name(L, "rmsnorm2")
        id_ffn_gate   = act_name(L, "ffn_gate")
        id_ffn_up     = act_name(L, "ffn_up")
        id_swiglu     = act_name(L, "swiglu")
        id_ffn_down   = act_name(L, "ffn_down")
        id_resid_ffn  = act_name(L, "residual_ffn")
        p_qkv         = param_name(L, "attn_qkv")
        p_out         = param_name(L, "attn_out")
        p_gate        = param_name(L, "ffn_gate")
        p_up          = param_name(L, "ffn_up")
        p_down        = param_name(L, "ffn_down")

        def add(name: str, est, phase: Phase = "fwd", *,
                replication: int = 1,
                inputs: tuple[str, ...] = (),
                outputs: tuple[str, ...] = ()) -> None:
            _emit(nodes, name, est, phase, replication=replication,
                  inputs=inputs, outputs=outputs)

        add(f"L{L}/rmsnorm1_fwd", op.rmsnorm(B, S, d, dtype),
            replication=tp,
            inputs=(layer_in,), outputs=(id_rmsnorm1,))
        add(f"L{L}/qkv_fwd", op.gemm(m_qkv, n_qkv, k_qkv, dtype),
            replication=attn_repl,
            inputs=(id_rmsnorm1, p_qkv), outputs=(id_qkv,))
        # RoPE 旋转：Q + K head 都 rope；yarn_scale=1.0（标准 RoPE）
        add(f"L{L}/rope_fwd",
            op.rope(
                batch=B,
                seq_len=S,
                n_heads=(h + kv) // attn_tp,  # Q + K 总头数
                rope_dim=head_dim,
                yarn_scale=1.0,
                dtype=dtype,
            ),
            replication=attn_repl,
            inputs=(id_qkv,), outputs=(id_rope,))
        add(
            f"L{L}/flash_attn_fwd",
            op.flash_attn(B, h // attn_tp, S, head_dim, causal=True, dtype=dtype),
            replication=attn_repl,
            inputs=(id_rope,), outputs=(id_fa,),
        )
        add(f"L{L}/out_proj_fwd",
            op.gemm(B * S, d, d // attn_tp, dtype),
            replication=attn_repl,
            inputs=(id_fa, p_out), outputs=(id_out_proj,))
        if attn_tp > 1:
            ar_bytes = B * S * d * DTYPE_BYTES[dtype]
            # TP-AR: in-place reduce, output 跟 input 同 obj_id (out_proj activation
            # 经 AR 完成 reduce, 仍 hold 同一个 tensor)
            nodes.append(
                _tp_allreduce_node(
                    f"L{L}/attn_tp_allreduce",
                    n_ranks=attn_tp,
                    bytes_total=ar_bytes,
                    phase="fwd",
                    inputs=(id_out_proj,),
                    outputs=(id_out_proj,),
                )
            )
        # post-attn residual add（vector op，全 tp ranks 复制）
        # 2 inputs (skip + attn out), 1 output (residual)
        add(f"L{L}/residual_attn_fwd",
            op.add(B, S, d, dtype),
            replication=tp,
            inputs=(layer_in, id_out_proj), outputs=(id_resid_attn,))

        add(f"L{L}/rmsnorm2_fwd", op.rmsnorm(B, S, d, dtype),
            replication=tp,
            inputs=(id_resid_attn,), outputs=(id_rmsnorm2,))
        add(f"L{L}/ffn_gate_fwd",
            op.gemm(B * S, ffn // dense_ffn_tp, d, dtype),
            replication=dense_ffn_repl,
            inputs=(id_rmsnorm2, p_gate), outputs=(id_ffn_gate,))
        add(f"L{L}/ffn_up_fwd",
            op.gemm(B * S, ffn // dense_ffn_tp, d, dtype),
            replication=dense_ffn_repl,
            inputs=(id_rmsnorm2, p_up), outputs=(id_ffn_up,))
        add(f"L{L}/swiglu_fwd",
            op.swiglu(B, S, ffn // dense_ffn_tp, dtype),
            replication=dense_ffn_repl,
            inputs=(id_ffn_gate, id_ffn_up), outputs=(id_swiglu,))
        add(f"L{L}/ffn_down_fwd",
            op.gemm(B * S, d, ffn // dense_ffn_tp, dtype),
            replication=dense_ffn_repl,
            inputs=(id_swiglu, p_down), outputs=(id_ffn_down,))
        if dense_ffn_tp > 1:
            ar_bytes = B * S * d * DTYPE_BYTES[dtype]
            nodes.append(
                _tp_allreduce_node(
                    f"L{L}/ffn_tp_allreduce",
                    n_ranks=dense_ffn_tp,
                    bytes_total=ar_bytes,
                    phase="fwd",
                    inputs=(id_ffn_down,),
                    outputs=(id_ffn_down,),
                )
            )
        # post-ffn residual add (skip + ffn out → layer output, 给下层用)
        add(f"L{L}/residual_ffn_fwd",
            op.add(B, S, d, dtype),
            replication=tp,
            inputs=(id_resid_attn, id_ffn_down), outputs=(id_resid_ffn,))

    # ─── LM head fwd (only on last stage) ───
    # LM head is sharded along V (vocab) by TP — each rank holds V/tp slice
    # of the output projection. After matmul, partial losses are reduced
    # with a tiny AllReduce; for compute time we just shrink the matmul.
    if stage_idx == pp - 1:
        # 最后一层的 residual output 作 lm_head input
        last_layer_out = act_name(layer_end - 1, "residual_ffn") if layer_end > layer_start else _layer_input_id(layer_start)
        _emit(
            nodes,
            "lm_head_fwd",
            op.lm_head(B, S, d, model.vocab_size // tp, dtype),
            phase="lm_head",
            replication=1,
            inputs=(last_layer_out, param_name(None, "lm_head")),
            outputs=(act_name(None, "lm_head"),),
        )
        # CE loss + log-softmax over vocab slice
        # fwd 包含 bwd 副产物（softmax − onehot），所以 backward_factor("loss")=1
        _emit(
            nodes,
            "ce_loss_fwd",
            op.ce_loss(B, S, model.vocab_size // tp, dtype),
            phase="lm_head",
            replication=1,
            inputs=(act_name(None, "lm_head"),),
            outputs=(act_name(None, "ce_loss"),),
        )

    # ─── Backward: mirror fwd × backward_factor ───
    # 关键：
    # 1. 包含 comm 节点 — fwd 里的 TP-AR / EP a2a 在 bwd 都有镜像，
    #    volume 跟 fwd 一样所以 factor=1.0
    # 2. **gemm / lm_head 类矩阵乘的 bwd 拆为 B (input grad) + W (weight grad)**
    #    各 1.0 × fwd_flops（求和 = 原 backward_factor 2.0）。这样 ZB-PP
    #    可以把 W 推到 bubble 里（B 必须紧跟 fwd，W 只依赖本层 fwd 输入，
    #    两者数据依赖独立）。
    # 3. 其他 compute (FA / rmsnorm / swiglu) 没有"权重梯度"分量，bwd 不拆。
    fwd_all = list(nodes)
    for node in reversed(fwd_all):
        # **EEE-2c 修 (2026-05-28)**: 从 fwd node IO 自动推 bwd node IO
        if node.node_type == "comm":
            # comm: a2a / AR bwd 跟 fwd 等量 (in-place sync 同 obj_id, IO 不动)
            bwd_in, bwd_out = node.inputs, node.outputs
            nodes.append(
                ComputeNode(
                    name=node.name.replace("_fwd", "_bwd"),
                    node_type=node.node_type,
                    stream=node.stream,
                    phase="bwd",
                    duration=node.duration,
                    flops_useful=node.flops_useful,
                    flops_hw=node.flops_hw,
                    mem_bytes=node.mem_bytes,
                    op_class=node.op_class,
                    extras=dict(node.extras),
                    inputs=bwd_in,
                    outputs=bwd_out,
                )
            )
        elif node.op_class in ("gemm", "lm_head"):
            # ZB-PP: bwd 拆为 B (input grad) + W (weight grad)，各 1.0×
            for suffix, factor in (("_bwd_input", 1.0), ("_bwd_weight", 1.0)):
                bwd_extras = dict(node.extras)
                bwd_part = suffix.replace("_bwd_", "")
                bwd_extras["bwd_part"] = bwd_part
                bwd_in, bwd_out = _bwd_io_from_fwd(node.inputs, node.outputs, bwd_part=bwd_part)
                nodes.append(
                    ComputeNode(
                        name=node.name.replace("_fwd", suffix),
                        node_type="compute",
                        stream=node.stream,
                        phase="bwd",
                        duration=node.duration * factor,
                        flops_useful=node.flops_useful * factor,
                        flops_hw=node.flops_hw * factor,
                        mem_bytes=node.mem_bytes * factor,
                        op_class=node.op_class,
                        extras=bwd_extras,
                        inputs=bwd_in,
                        outputs=bwd_out,
                    )
                )
        else:
            # 其他 compute: 单 bwd 事件用 backward_factor
            bf = backward_factor(node.op_class)  # type: ignore[arg-type]
            # FA/MLA bwd 用 fag_util 重算 duration；其他算子退化为 node.duration * bf
            bwd_dur = _bwd_duration_for_fa(node, bf, op.gpu_type)
            bwd_extras = dict(node.extras)
            if node.op_class in _FA_OP_CLASSES:
                # 把 bwd 的 util 标到 extras，方便 dashboard 显示真实 FAG util
                bwd_extras["util"] = fag_util(op.gpu_type, node.extras.get("dtype", "bf16"))
            bwd_in, bwd_out = _bwd_io_from_fwd(node.inputs, node.outputs)
            nodes.append(
                ComputeNode(
                    name=node.name.replace("_fwd", "_bwd"),
                    node_type="compute",
                    stream=node.stream,
                    phase="bwd",
                    duration=bwd_dur,
                    flops_useful=node.flops_useful * bf,
                    flops_hw=node.flops_hw * bf,
                    mem_bytes=node.mem_bytes * bf,
                    op_class=node.op_class,
                    extras=bwd_extras,
                    inputs=bwd_in,
                    outputs=bwd_out,
                )
            )

    # Recompute (DD 2026-05): 真实 mirror fwd 算子 per-layer (取代旧聚合)
    _emit_recompute_real(nodes, recompute_mode=strategy.recompute)
    # KKK-1 (2026-05-28): 标 sublayer-eligible fwd op 让 lifecycle simulator fwd
    # phase 立即 free (跟 PyTorch gradient checkpoint 一致)
    _mark_recompute_eligible_fwd_nodes(nodes, recompute_mode=strategy.recompute)
    _emit_inter_layer_bwd_deps(nodes)   # RR-A: 强制 88 layer 反向串行

    # TP grad-W AllReduce on row-parallel weights (out_proj, ffn_down)
    if tp > 1:
        for layer_idx in range(layer_start, layer_end):
            for which in ("out_proj", "ffn_down"):
                if which == "out_proj":
                    w_bytes = (d * (d // tp)) * DTYPE_BYTES[dtype]
                else:
                    w_bytes = (d * (ffn // tp)) * DTYPE_BYTES[dtype]
                nodes.append(
                    _tp_allreduce_node(
                        f"L{layer_idx}/{which}_grad_W_allreduce",
                        n_ranks=tp,
                        bytes_total=w_bytes,
                        phase="bwd",
                    )
                )

    # Optimizer (per local shard)
    from llmperf.models.memory_model import _count_optimizer_params

    total_params = _count_optimizer_params(model)
    if strategy.zero_stage == 0:
        local_params = total_params / strategy.tp
    else:
        local_params = total_params / (strategy.attn_dp * strategy.tp)
    _emit_optimizer_step(nodes, op, model, local_params)

    return ComputeGraph(
        nodes=nodes,
        n_microbatches=strategy.num_microbatches,
        pp_size=pp,
        layers_per_stage=layer_end - layer_start,
    )


# ───────────────────── MLA + MoE (M1) ─────────────────────


def _build_mla_moe_graph(
    model: ModelConfig,
    strategy: ParallelStrategy,
    op: OpModel,
    *,
    stage_idx: int = 0,
) -> ComputeGraph:
    """Builder for DeepSeek-style models (MLA attention + dense / MoE FFN per layer)."""
    dtype = strategy.amp_dtype
    B = strategy.micro_batch
    S = strategy.seq_len
    d = model.hidden_size
    h = model.num_attention_heads
    # ── 显式 per-component TP/EP（commit 1 加的字段，validator 已保证整除全局 tp）──
    tp = strategy.tp                      # global TP（用于 lm_head/embed vocab 维）
    attn_tp = strategy.attn_tp
    moe_tp = strategy.moe_tp
    moe_ep = strategy.moe_ep
    moe_shared_tp = strategy.moe_shared_tp
    dense_ffn_tp = strategy.dense_ffn_tp
    # Replication factors: tile 内同一 component 在多少 ranks 上复制
    attn_repl = strategy.attn_replication_factor
    moe_shared_repl = strategy.moe_shared_replication_factor
    dense_ffn_repl = strategy.dense_ffn_replication_factor
    pp = strategy.pp
    # Backward-compat alias (legacy code paths still use ep)
    ep = moe_ep

    nodes: list[ComputeNode] = []
    layer_start, layer_end = _layer_range_for_stage(model.num_layers, pp, stage_idx)

    # **EEE-2b (2026-05-27)**: layer K 输入 activation obj_id 推导 (跟 EEE-2a 一致)。
    def _layer_input_id(layer_idx: int) -> str:
        if layer_idx == 0 and stage_idx == 0:
            return act_name(None, "embed")
        if layer_idx == layer_start and stage_idx > 0:
            return act_name(None, "pp_recv_fwd")
        return act_name(layer_idx - 1, "residual_ffn")

    if stage_idx == 0:
        _emit(nodes, "embedding", op.embedding(B, S, d, dtype), phase="embed",
              replication=tp,  # embed 复制在所有 tp ranks（vocab 切但 input 全量）
              inputs=(),
              outputs=(act_name(None, "embed"),))

    def add(name: str, est, phase: Phase = "fwd", *,
            replication: int = 1,
            explicit_deps: tuple[str, ...] = (),
            extra_extras: dict | None = None,
            inputs: tuple[str, ...] = (),
            outputs: tuple[str, ...] = ()) -> None:
        _emit(nodes, name, est, phase, replication=replication,
              explicit_deps=explicit_deps, extra_extras=extra_extras,
              inputs=inputs, outputs=outputs)

    for layer_idx in range(layer_start, layer_end):
        L = layer_idx
        layer_in = _layer_input_id(L)
        # Pre-attention RMSNorm — vector op, replicated across all tp ranks
        add(f"L{L}/rmsnorm1_fwd", op.rmsnorm(B, S, d, dtype),
            replication=tp,
            inputs=(layer_in,),
            outputs=(act_name(L, "rmsnorm1"),))

        # ─── MLA / GQA / MHA — 用 attn_tp 切，replication = attn_repl ───
        if model.attn_type in ("mla", "mla_dsa"):
            mla = op.mla_block(
                batch=B,
                seq_len=S,
                hidden=d,
                num_heads=h // attn_tp,
                q_lora_rank=model.q_lora_rank,  # type: ignore[arg-type]
                kv_lora_rank=model.kv_lora_rank,  # type: ignore[arg-type]
                qk_nope_head_dim=model.qk_nope_head_dim,  # type: ignore[arg-type]
                qk_rope_head_dim=model.qk_rope_head_dim,  # type: ignore[arg-type]
                v_head_dim=model.v_head_dim,  # type: ignore[arg-type]
                dtype=dtype,
            )
            # MLA 内部 emit 顺序：c_q → q_norm → q_nope_up → q_rope_up → c_kv →
            # kv_norm → kv_up → [rope] → fa_core → out_proj
            # 在 fa_core 前插入 RoPE rotation。DSV3 用 YARN，yarn_scale=1.3。
            #
            # **QQ 修 (2026-05-27)**: 给 MLA 9 个 fwd ops 显式 explicit_deps,
            # 映射 PyTorch / DSV3 paper §2.1 真实 data flow:
            #   - Q lora: rmsnorm1 → c_q (cube) → q_norm (vec) → {q_nope_up, q_rope_up} (cube 并行)
            #   - KV lora: rmsnorm1 → c_kv (cube) → kv_norm (vec) → kv_up (cube)
            #   - RoPE: q_rope_up + c_kv (k_rope from c_kv tail) → rope (vec)
            #   - FA: q_nope_up + rope + kv_up → fa_core (fa stream)
            #   - Out: fa_core → out_proj (cube)
            # 旧版无 explicit_deps, bwd mirror 拿不到 fwd_consumers, 让 bwd 跨流
            # (fa_bwd ↔ cube_bwd) 无 dep 完全并行 — 88 fa_bwd 在 fa stream 紧排
            # 早早跑完, cube_bwd 后跑成大块 (用户截图 220-340k 段 cube-only 死区
            # symptom)。 加 fwd explicit_deps 后 bwd mirror 自动反推正确 dep 链,
            # fa_bwd 跟 cube_bwd 强制层内交错。
            _L = f"L{layer_idx}"
            _input = f"{_L}/rmsnorm1_fwd"
            _mla_deps: dict[str, tuple[str, ...]] = {
                "c_q":       (_input,),
                "q_norm":    (f"{_L}/mla_c_q_fwd",),
                "q_nope_up": (f"{_L}/mla_q_norm_fwd",),
                "q_rope_up": (f"{_L}/mla_q_norm_fwd",),
                "c_kv":      (_input,),
                "kv_norm":   (f"{_L}/mla_c_kv_fwd",),
                "kv_up":     (f"{_L}/mla_kv_norm_fwd",),
                # fa_core 同时拿 q_nope, rope(q_rope+k_rope), kv (k_nope+v)
                "fa_core":   (
                    f"{_L}/mla_q_nope_up_fwd",
                    f"{_L}/rope_fwd",
                    f"{_L}/mla_kv_up_fwd",
                ),
                "out_proj":  (f"{_L}/mla_fa_core_fwd",),
            }
            # rope_fwd 单独 emit (insert 在 fa_core 之前), 上游 = q_rope_up + c_kv
            # (k_rope 是 c_kv 的 tail qk_rope_head_dim 维, 跟 q_rope 共享 RoPE 模块)
            _rope_deps = (f"{_L}/mla_q_rope_up_fwd", f"{_L}/mla_c_kv_fwd")
            # **EEE-2b (2026-05-27)**: MLA sub-op MemoryObject inputs/outputs
            # 跟 explicit_deps 同步 (上游 op output = 本 op input)。 param shard
            # 用 `param_attn_<sub>` 命名。
            _mla_input_act = act_name(L, "rmsnorm1")
            _mla_io: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
                "c_q":       ((_mla_input_act, param_name(L, "attn_mla_c_q")),
                              (act_name(L, "mla_c_q"),)),
                "q_norm":    ((act_name(L, "mla_c_q"),),
                              (act_name(L, "mla_q_norm"),)),
                "q_nope_up": ((act_name(L, "mla_q_norm"),
                               param_name(L, "attn_mla_q_nope_up")),
                              (act_name(L, "mla_q_nope_up"),)),
                "q_rope_up": ((act_name(L, "mla_q_norm"),
                               param_name(L, "attn_mla_q_rope_up")),
                              (act_name(L, "mla_q_rope_up"),)),
                "c_kv":      ((_mla_input_act, param_name(L, "attn_mla_c_kv")),
                              (act_name(L, "mla_c_kv"),)),
                "kv_norm":   ((act_name(L, "mla_c_kv"),),
                              (act_name(L, "mla_kv_norm"),)),
                "kv_up":     ((act_name(L, "mla_kv_norm"),
                               param_name(L, "attn_mla_kv_up")),
                              (act_name(L, "mla_kv_up"),)),
                "fa_core":   ((act_name(L, "mla_q_nope_up"),
                               act_name(L, "rope"),
                               act_name(L, "mla_kv_up")),
                              (act_name(L, "mla_fa_core"),)),
                "out_proj":  ((act_name(L, "mla_fa_core"),
                               param_name(L, "attn_out")),
                              (act_name(L, "out_proj"),)),
            }
            for sub_name, sub_est in mla.items():
                if sub_name == "fa_core":
                    add(f"{_L}/rope_fwd",
                        op.rope(
                            batch=B,
                            seq_len=S,
                            n_heads=h // attn_tp,
                            rope_dim=model.qk_rope_head_dim,  # type: ignore[arg-type]
                            yarn_scale=1.3,   # DSV3 YARN 长 context 配置
                            dtype=dtype,
                        ),
                        replication=attn_repl,
                        explicit_deps=_rope_deps,
                        inputs=(act_name(L, "mla_q_rope_up"),
                                act_name(L, "mla_c_kv")),
                        outputs=(act_name(L, "rope"),))
                _ins, _outs = _mla_io[sub_name]
                add(f"{_L}/mla_{sub_name}_fwd", sub_est,
                    replication=attn_repl,
                    explicit_deps=_mla_deps[sub_name],
                    inputs=_ins, outputs=_outs)
        else:
            # GQA branch (kept here so MoE-with-GQA models work, e.g. Qwen3)
            kv = model.num_kv_heads or h
            head_dim = d // h
            kv_dim = d * kv // h
            add(f"L{L}/qkv_fwd",
                op.gemm(B * S, (d + 2 * kv_dim) // attn_tp, d, dtype),
                replication=attn_repl,
                inputs=(act_name(L, "rmsnorm1"), param_name(L, "attn_qkv")),
                outputs=(act_name(L, "qkv"),))
            # GQA RoPE 旋转：Q + K 全 head_dim 都 rope；yarn_scale=1.0（标准 RoPE）
            add(f"L{L}/rope_fwd",
                op.rope(
                    batch=B,
                    seq_len=S,
                    n_heads=(h + kv) // attn_tp,  # Q + K 总头数
                    rope_dim=head_dim,
                    yarn_scale=1.0,
                    dtype=dtype,
                ),
                replication=attn_repl,
                inputs=(act_name(L, "qkv"),),
                outputs=(act_name(L, "rope"),))
            add(
                f"L{L}/flash_attn_fwd",
                op.flash_attn(B, h // attn_tp, S, head_dim, causal=True, dtype=dtype),
                replication=attn_repl,
                inputs=(act_name(L, "rope"),),
                outputs=(act_name(L, "fa"),),
            )
            add(f"L{L}/out_proj_fwd",
                op.gemm(B * S, d, d // attn_tp, dtype),
                replication=attn_repl,
                inputs=(act_name(L, "fa"), param_name(L, "attn_out")),
                outputs=(act_name(L, "out_proj"),))

        # attn TP-AR：仅当 attn_tp > 1 才需要（DSV3 attn_tp=1 → 跳过）
        if attn_tp > 1:
            ar_bytes = B * S * d * DTYPE_BYTES[dtype]
            nodes.append(
                _tp_allreduce_node(
                    f"L{L}/attn_tp_allreduce",
                    n_ranks=attn_tp,
                    bytes_total=ar_bytes,
                    phase="fwd",
                    inputs=(act_name(L, "out_proj"),),
                    outputs=(act_name(L, "out_proj"),),
                )
            )
        # post-attn residual add（vector op，全 tp ranks 复制）
        # 2 inputs (skip = layer input, attn out), 1 output
        add(f"L{L}/residual_attn_fwd",
            op.add(B, S, d, dtype),
            replication=tp,
            inputs=(layer_in, act_name(L, "out_proj")),
            outputs=(act_name(L, "residual_attn"),))

        # Pre-FFN RMSNorm
        add(f"L{L}/rmsnorm2_fwd", op.rmsnorm(B, S, d, dtype),
            replication=tp,
            inputs=(act_name(L, "residual_attn"),),
            outputs=(act_name(L, "rmsnorm2"),))

        # ─── FFN: dense or MoE per layer ───
        if model.is_moe and model.is_layer_moe(layer_idx):
            assert model.moe_intermediate_size is not None
            assert model.num_routed_experts is not None
            assert model.top_k is not None
            me = model.moe_intermediate_size
            n_routed = model.num_routed_experts
            n_shared = model.num_shared_experts or 0
            top_k = model.top_k
            cap = model.capacity_factor
            # **有效不均衡因子**：取 routing cap（>cap 的 token 被丢）和
            # observed imbalance（hottest expert 比 avg 多多少）的 max。
            # 默认 cap=1.0 / imbalance=0 → eff=1.0（完全均衡，向后兼容）。
            # 例：DSV3 cap=1.0 + moe_imbalance=0.15 → eff=1.15
            #     hottest expert 拿 1.15× avg tokens → routed gemm & a2a 慢 15%
            eff_cap = max(cap, 1.0 + getattr(model, "moe_imbalance", 0.0))

            # Router — replicated 跨所有 tp ranks。
            # DSV3 用 sigmoid + 学习 bias (aux-loss-free 策略，paper §2.1.2)，
            # 跟经典 softmax+topk 公式 FLOPs 略有不同（sigmoid 3BSE vs softmax 5BSE）。
            add(
                f"L{L}/moe_router_fwd",
                op.moe_router(
                    B, S, d, n_routed,
                    gate_type="sigmoid",  # DSV3-family MLA path 用 sigmoid
                    dtype=dtype,
                ),
                replication=tp,
                inputs=(act_name(L, "rmsnorm2"), param_name(L, "moe_router")),
                outputs=(act_name(L, "moe_router_topk"),),
            )
            # routed_scaling_factor scale：DSV3 把 top_k weights 乘 scaling factor
            # 后再加权累加 expert output。一个 elementwise mul 在 B·S·top_k 元素上。
            if getattr(model, "routed_scaling_factor", None):
                add(
                    f"L{L}/routed_weight_scale_fwd",
                    op.mul(B, S, top_k, dtype),
                    replication=tp,
                    inputs=(act_name(L, "moe_router_topk"),),
                    outputs=(act_name(L, "moe_router_topk_scaled"),),
                )
            # gather/scatter — vector op, replicated
            # dispatch 读 (rmsnorm2 hidden + router topk indices), 产 dispatched activation
            add(
                f"L{L}/moe_dispatch_fwd",
                op.moe_dispatch(B, S, d, top_k, dtype),
                replication=tp,
                inputs=(act_name(L, "rmsnorm2"), act_name(L, "moe_router_topk")),
                outputs=(act_name(L, "moe_dispatched"),),
            )
            # All-to-All for EP — 动态 lbf 反映 experts_per_rank 平滑（EP 越大
            # 每 rank 持的 expert 越少，热点 expert 更容易让单 rank 拖后腿）
            experts_per_rank = max(1.0, float(n_routed) / float(moe_ep))
            dyn_lbf = _moe_a2a_lbf(
                balancing_strategy=model.balancing_strategy,
                moe_imbalance=getattr(model, "moe_imbalance", 0.0),
                experts_per_rank=experts_per_rank,
            )
            # ── D3 (2026-05): domino_ep token chunk 化 ──
            # strategy.domino_ep=True 时把 dispatch a2a / expert matmul / combine
            # a2a 拆成 N = domino_chunks 个 chunk node, chunk 内显式 deps
            # (dispatch[i] → expert[i] → combine[i]), chunk 间靠 simulator
            # stream-mutex (comm vs cube/vector 不同 stream) 自然涌现 PP-like
            # pipeline overlap。业界对应: ByteDance Comet / EPS-MoE / Megatron
            # 1F1B-A2A-Overlap。
            #
            # 命名: 单 chunk (chunks=1, domino off 或纯 fallback) 时不加 suffix
            # 保 backward-compat; 多 chunk 时 suffix `/chunk{i}` 保 unique。
            do_domino = (
                getattr(strategy, "domino_ep", False)
                and moe_ep > 1
                and getattr(strategy, "domino_chunks", 1) > 1
            )
            N_chunks = strategy.domino_chunks if do_domino else 1
            if moe_ep > 1:
                a2a_bytes_total = (
                    B * S * top_k * d * DTYPE_BYTES[dtype] * eff_cap
                )
                bytes_per_chunk = a2a_bytes_total / N_chunks
                # 记 dispatch chunk 名 list, 供 expert chunk 显式 deps
                dispatch_names: list[str] = []
                for i in range(N_chunks):
                    csuf = f"/chunk{i}" if N_chunks > 1 else ""
                    dname = f"L{L}/moe_a2a_fwd{csuf}"
                    # **chunk 间显式 chain dep**: chunk[i+1].dispatch 必须等
                    # chunk[i].dispatch 完成 (NIC 物理上只有 1 个, 不能并发跑
                    # 多个 a2a)。 不靠 simulator 的 stream-mutex (它在 deactivate
                    # 时 advance, 多个同时 ready 的 chunk 会 race 看到
                    # stream_avail=0 同时启动 → fair-share 拉 N× 总长不变)。
                    # 跟 prefetch chain commit (9683dfa) 同 pattern。
                    chunk_chain_deps: tuple[str, ...] = ()
                    if i > 0:
                        chunk_chain_deps = (dispatch_names[i - 1],)
                    dispatch_names.append(dname)
                    # **EEE-2b**: a2a dispatch input = moe_dispatched (token vectors),
                    # output = moe_a2a_dispatched_chunk{i} (跨 rank 后收到的 tokens)
                    _a2a_in = act_name(L, "moe_dispatched")
                    _a2a_out = act_name(L, f"moe_a2a_dispatched_chunk{i}") if N_chunks > 1 \
                               else act_name(L, "moe_a2a_dispatched")
                    nodes.append(
                        _alltoall_node(
                            dname,
                            n_ranks=moe_ep,
                            bytes_total=bytes_per_chunk,
                            phase="fwd",
                            balancing_strategy=model.balancing_strategy,
                            load_balance_factor=dyn_lbf,
                            explicit_deps=chunk_chain_deps,
                            extra_extras=(
                                {"domino_chunk": i, "domino_total": N_chunks}
                                if N_chunks > 1 else None
                            ),
                            inputs=(_a2a_in,),
                            outputs=(_a2a_out,),
                        )
                    )
            else:
                dispatch_names = []
            # Shared expert — TP 切 (用 moe_shared_tp)，跨 ep ranks 复制
            # 跟 routed expert 并行 (input = rmsnorm2, 不 wait dispatch)
            if n_shared > 0:
                shared_dim = n_shared * me
                add(
                    f"L{L}/moe_shared_gate_fwd",
                    op.gemm(B * S, shared_dim // moe_shared_tp, d, dtype),
                    replication=moe_shared_repl,
                    inputs=(act_name(L, "rmsnorm2"),
                            param_name(L, "moe_shared_gate")),
                    outputs=(act_name(L, "moe_shared_gate"),),
                )
                add(
                    f"L{L}/moe_shared_up_fwd",
                    op.gemm(B * S, shared_dim // moe_shared_tp, d, dtype),
                    replication=moe_shared_repl,
                    inputs=(act_name(L, "rmsnorm2"),
                            param_name(L, "moe_shared_up")),
                    outputs=(act_name(L, "moe_shared_up"),),
                )
                add(
                    f"L{L}/moe_shared_swiglu_fwd",
                    op.swiglu(B, S, shared_dim // moe_shared_tp, dtype),
                    replication=moe_shared_repl,
                    inputs=(act_name(L, "moe_shared_gate"),
                            act_name(L, "moe_shared_up")),
                    outputs=(act_name(L, "moe_shared_swiglu"),),
                )
                add(
                    f"L{L}/moe_shared_down_fwd",
                    op.gemm(B * S, d, shared_dim // moe_shared_tp, dtype),
                    replication=moe_shared_repl,
                    inputs=(act_name(L, "moe_shared_swiglu"),
                            param_name(L, "moe_shared_down")),
                    outputs=(act_name(L, "moe_shared_out"),),
                )
            # Routed experts — moe_tp × moe_ep 切；distinct 跨 ranks，replication=1
            # 每 rank 持 `n_routed/moe_ep` 个 expert。每 rank 处理的 tokens
            # 数（matmul M 维）= **B·S·top_k·cap**，独立于 moe_ep。
            #
            # 物理推导：一个 EP group 有 moe_ep 个 attn ranks，每个 rank 有
            # B·S 个 token，每个 token 走 top_k 个 expert。group 内 token-expert
            # 配对数 = moe_ep·B·S·top_k。经 a2a dispatch 后，配对均匀分到
            # n_routed 个 expert：
            #     per-expert 收到 tokens = (moe_ep·B·S·top_k) / n_routed
            #     per-rank tokens = per-expert × (n_routed/moe_ep)
            #                     = B·S·top_k       ← moe_ep 消掉
            #
            # 历史 bug：旧公式 `B·S·top_k·cap/moe_ep` 错误地把 moe_ep 留在
            # 分母里，等价于"每 rank 只处理自己 1/moe_ep 的 tokens 走本地
            # expert"——这跟旁边 emit 的 a2a (移动 B·S·top_k·d bytes/rank)
            # 自相矛盾。新公式跟 a2a 数据量一致。
            # 用 eff_cap 而非 cap：cap 是 routing 强制上限，moe_imbalance 是
            # 实测不均衡，eff_cap = max(两者) 反映"最热 rank 的真实工作量"。
            tokens_per_rank = max(1, int(B * S * top_k * eff_cap))
            # 不均衡 slowdown 系数：用于把 flops 缩回 avg（总工作量守恒），
            # 同时保留 duration/mem 在 max-loaded 值上。详见 _apply_imbalance_scaling。
            imb_slowdown = eff_cap / cap if cap > 0 else 1.0
            # ── D3: expert chunk 化 + 显式 chunk 内 dep + combine chunk 化 ──
            # 每 chunk tokens_per_rank // N_chunks (floor div, 最后 chunk 可能少
            # 几个 token, < 1‰ 误差忽略)
            tokens_per_chunk = max(1, tokens_per_rank // N_chunks)
            prev_combine_name: str | None = None
            combine_chunk_outs: list[str] = []   # EEE-2b: 让 moe_combine 收 inputs
            for i in range(N_chunks):
                csuf = f"/chunk{i}" if N_chunks > 1 else ""
                extra = ({"domino_chunk": i, "domino_total": N_chunks}
                         if N_chunks > 1 else None)
                # gate dep on dispatch[i] (chunk 内显式 dep)
                gate_deps = (
                    (dispatch_names[i],) if dispatch_names and i < len(dispatch_names)
                    else ()
                )
                # **EEE-2b**: chunk IO 命名 — 跨 chunk 不共享 act (每 chunk 自己的)
                _chunk_in = (act_name(L, f"moe_a2a_dispatched_chunk{i}")
                             if N_chunks > 1 and dispatch_names
                             else act_name(L, "moe_a2a_dispatched")
                             if dispatch_names
                             else act_name(L, "moe_dispatched"))   # moe_ep<=1
                _gate_out = act_name(L, f"routed_expert_gate_chunk{i}") if N_chunks > 1 \
                            else act_name(L, "routed_expert_gate")
                _up_out = act_name(L, f"routed_expert_up_chunk{i}") if N_chunks > 1 \
                          else act_name(L, "routed_expert_up")
                _swiglu_out = act_name(L, f"routed_expert_swiglu_chunk{i}") if N_chunks > 1 \
                              else act_name(L, "routed_expert_swiglu")
                _down_out = act_name(L, f"routed_expert_down_chunk{i}") if N_chunks > 1 \
                            else act_name(L, "routed_expert_down")
                add(
                    f"L{L}/moe_routed_expert_gate_fwd{csuf}",
                    _apply_imbalance_scaling(
                        op.gemm(tokens_per_chunk, me // moe_tp, d, dtype), imb_slowdown,
                    ),
                    replication=1,
                    explicit_deps=gate_deps,
                    extra_extras=extra,
                    inputs=(_chunk_in, param_name(L, "moe_routed_gate")),
                    outputs=(_gate_out,),
                )
                add(
                    f"L{L}/moe_routed_expert_up_fwd{csuf}",
                    _apply_imbalance_scaling(
                        op.gemm(tokens_per_chunk, me // moe_tp, d, dtype), imb_slowdown,
                    ),
                    replication=1,
                    explicit_deps=(f"L{L}/moe_routed_expert_gate_fwd{csuf}",),
                    extra_extras=extra,
                    inputs=(_chunk_in, param_name(L, "moe_routed_up")),
                    outputs=(_up_out,),
                )
                add(
                    f"L{L}/moe_routed_expert_swiglu_fwd{csuf}",
                    _apply_imbalance_scaling(
                        op.swiglu(1, tokens_per_chunk, me // moe_tp, dtype), imb_slowdown,
                    ),
                    replication=1,
                    explicit_deps=(f"L{L}/moe_routed_expert_up_fwd{csuf}",),
                    extra_extras=extra,
                    inputs=(_gate_out, _up_out),
                    outputs=(_swiglu_out,),
                )
                add(
                    f"L{L}/moe_routed_expert_down_fwd{csuf}",
                    _apply_imbalance_scaling(
                        op.gemm(tokens_per_chunk, d, me // moe_tp, dtype), imb_slowdown,
                    ),
                    replication=1,
                    explicit_deps=(f"L{L}/moe_routed_expert_swiglu_fwd{csuf}",),
                    extra_extras=extra,
                    inputs=(_swiglu_out, param_name(L, "moe_routed_down")),
                    outputs=(_down_out,),
                )
                # Reverse a2a chunk[i]: dep on (a) down[i] (chunk 内数据 dep)
                # + (b) prev chunk combine (NIC mutex, 跟 dispatch chain 同理)
                if moe_ep > 1:
                    cname = f"L{L}/moe_a2a_reverse_fwd{csuf}"
                    combine_deps = (f"L{L}/moe_routed_expert_down_fwd{csuf}",)
                    if prev_combine_name is not None:
                        combine_deps = combine_deps + (prev_combine_name,)
                    _rev_a2a_out = act_name(L, f"moe_a2a_reverse_chunk{i}") if N_chunks > 1 \
                                   else act_name(L, "moe_a2a_reverse")
                    nodes.append(
                        _alltoall_node(
                            cname,
                            n_ranks=moe_ep,
                            bytes_total=bytes_per_chunk,
                            phase="fwd",
                            balancing_strategy=model.balancing_strategy,
                            load_balance_factor=dyn_lbf,
                            explicit_deps=combine_deps,
                            extra_extras=extra,
                            inputs=(_down_out,),
                            outputs=(_rev_a2a_out,),
                        )
                    )
                    prev_combine_name = cname
                    combine_chunk_outs.append(_rev_a2a_out)
                else:
                    combine_chunk_outs.append(_down_out)   # 无 a2a, 直接用 expert out
            # MoE token combine：top_k expert 输出加权 scatter-add 回原 token 位置
            # `out[t] = Σ_i (w_i × expert_out[t,i])`。F=2BS·top_k·d, R=BS·top_k·d·b,
            # W=BS·d·b。跟 moe_dispatch (gather) 对称，是 fwd 必须的一步。
            _combine_inputs = tuple(combine_chunk_outs) + (act_name(L, "moe_router_topk"),)
            add(
                f"L{L}/moe_combine_fwd",
                op.moe_combine(B, S, d, top_k, dtype),
                replication=tp,
                inputs=_combine_inputs,
                outputs=(act_name(L, "moe_combined"),),
            )
        else:
            # Dense FFN — 用 dense_ffn_tp 切，replication = dense_ffn_repl
            ffn = model.ffn_hidden_size
            add(f"L{L}/ffn_gate_fwd",
                op.gemm(B * S, ffn // dense_ffn_tp, d, dtype),
                replication=dense_ffn_repl,
                inputs=(act_name(L, "rmsnorm2"), param_name(L, "ffn_gate")),
                outputs=(act_name(L, "ffn_gate"),))
            add(f"L{L}/ffn_up_fwd",
                op.gemm(B * S, ffn // dense_ffn_tp, d, dtype),
                replication=dense_ffn_repl,
                inputs=(act_name(L, "rmsnorm2"), param_name(L, "ffn_up")),
                outputs=(act_name(L, "ffn_up"),))
            add(f"L{L}/ffn_swiglu_fwd",
                op.swiglu(B, S, ffn // dense_ffn_tp, dtype),
                replication=dense_ffn_repl,
                inputs=(act_name(L, "ffn_gate"), act_name(L, "ffn_up")),
                outputs=(act_name(L, "ffn_swiglu"),))
            add(f"L{L}/ffn_down_fwd",
                op.gemm(B * S, d, ffn // dense_ffn_tp, dtype),
                replication=dense_ffn_repl,
                inputs=(act_name(L, "ffn_swiglu"), param_name(L, "ffn_down")),
                outputs=(act_name(L, "ffn_down"),))
            # Dense FFN TP-AR：仅当 dense_ffn_tp > 1
            if dense_ffn_tp > 1:
                ar_bytes = B * S * d * DTYPE_BYTES[dtype]
                nodes.append(
                    _tp_allreduce_node(
                        f"L{L}/ffn_tp_allreduce",
                        n_ranks=dense_ffn_tp,
                        bytes_total=ar_bytes,
                        phase="fwd",
                        inputs=(act_name(L, "ffn_down"),),
                        outputs=(act_name(L, "ffn_down"),),
                    )
                )

        # post-ffn residual add (MoE / dense FFN 都走这一行)
        # MoE 用 moe_combined + shared_out (如有), dense 用 ffn_down
        if model.is_moe and model.is_layer_moe(layer_idx):
            ffn_out_id = act_name(L, "moe_combined")
            # shared expert exists → add (additive 合并到 ffn 流, 简化叠在 residual 输入)
            # 物理上 shared + routed 加和后再 residual, 这里把 shared 也带入 residual 输入
            if (model.num_shared_experts or 0) > 0:
                resid_inputs = (act_name(L, "residual_attn"), ffn_out_id,
                                act_name(L, "moe_shared_out"))
            else:
                resid_inputs = (act_name(L, "residual_attn"), ffn_out_id)
        else:
            resid_inputs = (act_name(L, "residual_attn"), act_name(L, "ffn_down"))
        add(f"L{L}/residual_ffn_fwd",
            op.add(B, S, d, dtype),
            replication=tp,
            inputs=resid_inputs,
            outputs=(act_name(L, "residual_ffn"),))

    # LM head + MTP heads (only last stage). Sharded along V by global TP.
    # vocab parallel：每 tp rank 处理 V/tp vocab tokens 的 logits，distinct 工作，
    # 所以 replication=1（不复制）。
    if stage_idx == pp - 1:
        # 最后一层 residual_ffn output 作 lm_head input
        _last_resid = (act_name(layer_end - 1, "residual_ffn")
                       if layer_end > layer_start
                       else _layer_input_id(layer_start))
        _emit(
            nodes,
            "lm_head_fwd",
            op.lm_head(B, S, d, model.vocab_size // tp, dtype),
            phase="lm_head",
            replication=1,
            inputs=(_last_resid, param_name(None, "lm_head")),
            outputs=(act_name(None, "lm_head"),),
        )
        # CE loss + log-softmax (fwd 含 bwd 副产物)
        _emit(
            nodes,
            "ce_loss_fwd",
            op.ce_loss(B, S, model.vocab_size // tp, dtype),
            phase="lm_head",
            replication=1,
            inputs=(act_name(None, "lm_head"),),
            outputs=(act_name(None, "ce_loss"),),
        )
        for k in range(model.mtp_modules):
            # ── MTP transformer block (DSV3 paper §2.2 figure 3) ──
            # 每个 MTP module 结构：embedding_shifted → RMSNorm(h) + RMSNorm(e) →
            # concat [h,e] (2d) → linear 2d→d (M_k 矩阵) → **完整 transformer block
            # (MLA + MoE FFN)** → output projection → CE loss。
            # 旧版只 emit lm_head + ce_loss + 单个 rmsnorm + coarse block gemm，
            # 漏算了 transformer block 内部的 vector ops（rmsnorm × 4 / rope / 2× add /
            # swiglu / moe_router / moe_dispatch / moe_combine）。
            # 这次补全，让 vector wall-clock 比例真实反映 MTP 块的影响。

            # ── Step 1-2: pre-block: 2 个 RMSNorm + 1 个 concat projection ──
            _emit(nodes, f"mtp{k}_rmsnorm_h_fwd",         # RMSNorm on previous hidden
                  op.rmsnorm(B, S, d, dtype),
                  phase="lm_head", replication=1)
            _emit(nodes, f"mtp{k}_rmsnorm_embed_fwd",     # RMSNorm on shifted embed
                  op.rmsnorm(B, S, d, dtype),
                  phase="lm_head", replication=1)
            _emit(nodes, f"mtp{k}_concat_proj_fwd",       # linear 2d→d (M_k matrix)
                  op.gemm(B * S, d, 2 * d, dtype),
                  phase="lm_head", replication=1)

            # ── Step 3: MTP-internal transformer block (MLA + MoE FFN) ──
            # 完整 emit 而非用 coarse proxy gemm —— 让 vector / FA stream 也算
            # 上 MTP 块的耗时（之前 coarse gemm 把所有 FLOPs 都丢进 cube）。
            #
            # 3a) Pre-attn RMSNorm
            _emit(nodes, f"mtp{k}_pre_attn_rmsnorm_fwd",
                  op.rmsnorm(B, S, d, dtype),
                  phase="lm_head", replication=1)
            # 3b) MLA attention（用 model 已有 MLA 配置参数）
            if model.attn_type in ("mla", "mla_dsa"):
                _mla = op.mla_block(
                    batch=B, seq_len=S, hidden=d,
                    num_heads=h,
                    q_lora_rank=model.q_lora_rank,  # type: ignore[arg-type]
                    kv_lora_rank=model.kv_lora_rank,  # type: ignore[arg-type]
                    qk_nope_head_dim=model.qk_nope_head_dim,  # type: ignore[arg-type]
                    qk_rope_head_dim=model.qk_rope_head_dim,  # type: ignore[arg-type]
                    v_head_dim=model.v_head_dim,  # type: ignore[arg-type]
                    dtype=dtype,
                )
                for sub_name, sub_est in _mla.items():
                    if sub_name == "fa_core":
                        _emit(nodes, f"mtp{k}_rope_fwd",
                              op.rope(
                                  batch=B, seq_len=S, n_heads=h,
                                  rope_dim=model.qk_rope_head_dim,  # type: ignore[arg-type]
                                  yarn_scale=1.3,
                                  dtype=dtype,
                              ),
                              phase="lm_head", replication=1)
                    _emit(nodes, f"mtp{k}_mla_{sub_name}_fwd",
                          sub_est, phase="lm_head", replication=1)
            # 3c) Post-attn residual add
            _emit(nodes, f"mtp{k}_residual_attn_fwd",
                  op.add(B, S, d, dtype),
                  phase="lm_head", replication=1)
            # 3d) Pre-FFN RMSNorm
            _emit(nodes, f"mtp{k}_pre_ffn_rmsnorm_fwd",
                  op.rmsnorm(B, S, d, dtype),
                  phase="lm_head", replication=1)
            # 3e) MoE FFN（router + shared expert + routed expert + combine）
            # 跟正常 MoE layer 同结构，但简化：用 single-rank 估算（MTP block
            # 一般不切 EP，只在 last stage 单 rank 跑）。
            if model.is_moe and model.num_routed_experts and model.top_k:
                _moe_int = (model.moe_intermediate_size
                            or model.ffn_hidden_size or d)
                _top_k = model.top_k
                _n_routed = model.num_routed_experts
                _emit(nodes, f"mtp{k}_moe_router_fwd",
                      op.moe_router(B, S, d, _n_routed,
                                    gate_type="sigmoid", dtype=dtype),
                      phase="lm_head", replication=1)
                _emit(nodes, f"mtp{k}_moe_dispatch_fwd",
                      op.moe_dispatch(B, S, d, _top_k, dtype),
                      phase="lm_head", replication=1)
                # Routed expert（粗粒度：等效 1 个 expert 处理 top_k×B·S tokens）
                _tok = B * S * _top_k
                _emit(nodes, f"mtp{k}_moe_routed_expert_gate_fwd",
                      op.gemm(_tok, _moe_int, d, dtype),
                      phase="lm_head", replication=1)
                _emit(nodes, f"mtp{k}_moe_routed_expert_up_fwd",
                      op.gemm(_tok, _moe_int, d, dtype),
                      phase="lm_head", replication=1)
                _emit(nodes, f"mtp{k}_moe_routed_expert_swiglu_fwd",
                      op.swiglu(1, _tok, _moe_int, dtype),
                      phase="lm_head", replication=1)
                _emit(nodes, f"mtp{k}_moe_routed_expert_down_fwd",
                      op.gemm(_tok, d, _moe_int, dtype),
                      phase="lm_head", replication=1)
                _emit(nodes, f"mtp{k}_moe_combine_fwd",
                      op.moe_combine(B, S, d, _top_k, dtype),
                      phase="lm_head", replication=1)
            else:
                # Dense FFN fallback
                _ffn = model.ffn_hidden_size
                _emit(nodes, f"mtp{k}_ffn_gate_fwd",
                      op.gemm(B * S, _ffn, d, dtype),
                      phase="lm_head", replication=1)
                _emit(nodes, f"mtp{k}_ffn_up_fwd",
                      op.gemm(B * S, _ffn, d, dtype),
                      phase="lm_head", replication=1)
                _emit(nodes, f"mtp{k}_ffn_swiglu_fwd",
                      op.swiglu(B, S, _ffn, dtype),
                      phase="lm_head", replication=1)
                _emit(nodes, f"mtp{k}_ffn_down_fwd",
                      op.gemm(B * S, d, _ffn, dtype),
                      phase="lm_head", replication=1)
            # 3f) Post-FFN residual add
            _emit(nodes, f"mtp{k}_residual_ffn_fwd",
                  op.add(B, S, d, dtype),
                  phase="lm_head", replication=1)

            # ── Step 4: output head + CE loss ──
            _emit(
                nodes,
                f"mtp{k}_lm_head_fwd",
                op.lm_head(B, S, d, model.vocab_size // tp, dtype),
                phase="lm_head",
                replication=1,
            )
            _emit(
                nodes,
                f"mtp{k}_ce_loss_fwd",
                op.ce_loss(B, S, model.vocab_size // tp, dtype),
                phase="lm_head",
                replication=1,
            )

    # Backward mirror — 包含 comm + 拆分 gemm/lm_head bwd 为 B (input grad) +
    # W (weight grad)，使 ZB-PP 可以把 W 推到 bubble 里。其他 compute / comm
    # bwd 跟 fwd 等量。详见 build_graph 注释。
    #
    # **D3 (2026-05): explicit_deps 反向 mirror**
    # fwd 的 explicit_deps 是 [Y → X] (X dep on Y, data flow Y → X)
    # bwd 反向: X_bwd → Y_bwd (data flow X_bwd → Y_bwd, 即 Y_bwd dep X_bwd)。
    # 物理: gemm Y 接收 dL/dy 来计算 input/weight grad, dL/dy = X 节点的
    # output grad = X_bwd_input 算的。所以 Y_bwd dep on X_bwd_input (gemm)
    # 或 X_bwd (非 gemm)。
    # 用 Pass-1 build fwd_consumers (反向边), Pass-2 mirror 时查它给 bwd 加
    # explicit_deps。仅对有 explicit_deps 的 fwd node 才反向 mirror, 其它走
    # 原 pattern match (last_compute_id per-rank serial)。
    fwd_all = list(nodes)
    fwd_consumers: dict[str, list[tuple[str, str]]] = {}
    # key=fwd Y name; val=list of (consumer fwd name X, consumer op_class)
    for n in fwd_all:
        for dep_name in getattr(n, "explicit_deps", ()):
            fwd_consumers.setdefault(dep_name, []).append((n.name, n.op_class))

    def _bwd_grad_input_name(fwd_consumer_name: str, fwd_consumer_op_class: str) -> str:
        """fwd consumer 节点 X 在 bwd 阶段算 input grad 给上游 Y_bwd 的 node name."""
        if fwd_consumer_op_class in ("gemm", "lm_head"):
            return fwd_consumer_name.replace("_fwd", "_bwd_input")
        return fwd_consumer_name.replace("_fwd", "_bwd")

    for node in reversed(fwd_all):
        # 反向 explicit_deps: bwd Y dep on bwd X for each X that fwd dep on Y
        bwd_explicit_deps: tuple[str, ...] = ()
        if node.name in fwd_consumers:
            bwd_explicit_deps = tuple(
                _bwd_grad_input_name(cname, copc)
                for cname, copc in fwd_consumers[node.name]
            )
        if node.node_type == "comm":
            # **EEE-2c**: comm bwd IO 跟 fwd 同 (in-place sync 同 obj_id)
            nodes.append(
                ComputeNode(
                    name=node.name.replace("_fwd", "_bwd"),
                    node_type=node.node_type,
                    stream=node.stream,
                    phase="bwd",
                    duration=node.duration,
                    flops_useful=node.flops_useful,
                    flops_hw=node.flops_hw,
                    mem_bytes=node.mem_bytes,
                    op_class=node.op_class,
                    extras=dict(node.extras),
                    explicit_deps=bwd_explicit_deps,
                    inputs=node.inputs,
                    outputs=node.outputs,
                )
            )
        elif node.op_class in ("gemm", "lm_head"):
            for suffix, factor in (("_bwd_input", 1.0), ("_bwd_weight", 1.0)):
                bwd_extras = dict(node.extras)
                bwd_part = suffix.replace("_bwd_", "")
                bwd_extras["bwd_part"] = bwd_part
                bwd_in, bwd_out = _bwd_io_from_fwd(node.inputs, node.outputs, bwd_part=bwd_part)
                # gemm 拆成 input + weight 两个 bwd node, 都 dep on 同一上游 grad
                # (input 用于继续 backward chain, weight 仅 grad accumulate, 可
                # ZB-PP 推到 bubble。两者输入是一样的 dL/dy)
                nodes.append(
                    ComputeNode(
                        name=node.name.replace("_fwd", suffix),
                        node_type="compute",
                        stream=node.stream,
                        phase="bwd",
                        duration=node.duration * factor,
                        flops_useful=node.flops_useful * factor,
                        flops_hw=node.flops_hw * factor,
                        mem_bytes=node.mem_bytes * factor,
                        op_class=node.op_class,
                        extras=bwd_extras,
                        explicit_deps=bwd_explicit_deps,
                        inputs=bwd_in,
                        outputs=bwd_out,
                    )
                )
        else:
            bf = backward_factor(node.op_class)  # type: ignore[arg-type]
            bwd_dur = _bwd_duration_for_fa(node, bf, op.gpu_type)
            bwd_extras = dict(node.extras)
            if node.op_class in _FA_OP_CLASSES:
                bwd_extras["util"] = fag_util(op.gpu_type, node.extras.get("dtype", "bf16"))
            bwd_in, bwd_out = _bwd_io_from_fwd(node.inputs, node.outputs)
            nodes.append(
                ComputeNode(
                    name=node.name.replace("_fwd", "_bwd"),
                    node_type="compute",
                    stream=node.stream,
                    phase="bwd",
                    duration=bwd_dur,
                    flops_useful=node.flops_useful * bf,
                    flops_hw=node.flops_hw * bf,
                    mem_bytes=node.mem_bytes * bf,
                    op_class=node.op_class,
                    extras=bwd_extras,
                    explicit_deps=bwd_explicit_deps,
                    inputs=bwd_in,
                    outputs=bwd_out,
                )
            )

    # Recompute (DD 2026-05): 真实 mirror fwd 算子 per-layer (取代旧聚合)
    _emit_recompute_real(nodes, recompute_mode=strategy.recompute)
    # KKK-1 (2026-05-28): 标 sublayer-eligible fwd op 让 lifecycle simulator fwd
    # phase 立即 free (跟 PyTorch gradient checkpoint 一致)
    _mark_recompute_eligible_fwd_nodes(nodes, recompute_mode=strategy.recompute)
    _emit_inter_layer_bwd_deps(nodes)   # RR-A: 强制 88 layer 反向串行

    # Optimizer
    from llmperf.models.memory_model import _count_optimizer_params, _count_params_expert

    total = _count_optimizer_params(model)
    if strategy.zero_stage == 0:
        local_params = total / strategy.tp
    else:
        local_params = total / (strategy.attn_dp * strategy.tp)
    if model.is_moe and ep > 1:
        # Expert portion further split by EP
        non_expert = total - _count_params_expert(model)
        expert = _count_params_expert(model)
        if strategy.zero_stage == 0:
            local_params = non_expert / strategy.tp + expert / (strategy.tp * ep)
        else:
            local_params = (
                non_expert / (strategy.attn_dp * strategy.tp)
                + expert / (strategy.attn_dp * strategy.tp * ep)
            )
    _emit_optimizer_step(nodes, op, model, local_params)

    return ComputeGraph(
        nodes=nodes,
        n_microbatches=strategy.num_microbatches,
        pp_size=pp,
        layers_per_stage=layer_end - layer_start,
    )


# ─────────────────── DeepSeek-V4: CSA + HCA hybrid + mHC ─────────────────


def _build_csa_hca_graph(
    model: ModelConfig,
    strategy: ParallelStrategy,
    op: OpModel,
    *,
    stage_idx: int = 0,
) -> ComputeGraph:
    """V4 (DeepSeek-V4-Flash / V4-Pro) graph builder — **DSV4 paper §2.3 严格落地版**。

    Per layer 按 `model.compress_ratios[layer_idx]` 决定走 CSA 还是 HCA：

    ## CSA (Compressed Sparse Attention, m=4)
    Step 1. KV 压缩（4 gemms：W_aKV, W_bKV, W_aZ, W_bZ ∈ R^{d×c}）→ C^Comp ∈ R^{n/m × c}
    Step 2. Lightning Indexer（FP4）
        - K^IComp 同样 4-gemm 压缩到 R^{n/m × c_I}
        - c^Q 跟主路 Q 共享（W^DQ ∈ R^{d×d_c}）
        - q^I = c^Q · W^IUQ ∈ R^{n × c_I·n_h^I}
        - w^I = H · W^w ∈ R^{n × n_h^I}（头权重）
        - I_{t,s} = Σ_h w^I_{t,h} · ReLU(q^I_{t,h} · K^IComp_s) → top-k 选 k 个 entries
        - **flops**: B·S·(S/m)·n_h^I·c_I (causal halved)
    Step 3. Sparse MQA on top-k：q = c^Q · W^UQ ∈ R^{n × c·n_h}
        - **flops**: 4·B·S·n_h·k·c (top-k 已 pre-filtered, 不再 causal halve)
    Step 4. Grouped output projection（沿用现有 2-gemm pattern）

    ## HCA (Heavily Compressed Attention, m'=128)
    Step 1. KV 压缩（2 gemms：W_KV, W_Z ∈ R^{d×c}）→ C^Comp ∈ R^{n/m' × c}
    Step 2. Dense MQA on compressed KV
        - **flops**: 4·B·S·n_h·(S/m')·c × 0.5 (causal) = 2·B·H·S²·c/m'
    Step 3. Grouped output projection（同上）

    ## 共有
    - Q low-rank proj：c^Q = H · W^DQ ∈ R^{n × d_c}
    - Sliding window 分支：每 query 额外 attend 最近 n_win=128 个未压缩 token
      合并到 core attention 的 KV（K/V 单 MQA 头投影 + FA with kv_seq=n_win）
    - mHC Sinkhorn 替代残差（vector op）

    跟 DSV4 paper §2.3 一致：
    - CSA sparse FA 是 **linear in S** (B·S·n_h·k·c), 不是 idx_topk² 的 dense FA
    - HCA dense MQA 是 **B·H·S²·c/m'**, 不是 dense FA 的 B·H·S²·c
    """
    dtype = strategy.amp_dtype
    B = strategy.micro_batch
    S = strategy.seq_len
    d = model.hidden_size
    H = model.num_attention_heads
    tp = strategy.tp
    attn_tp = strategy.attn_tp
    moe_tp = strategy.moe_tp
    moe_ep = strategy.moe_ep
    moe_shared_tp = strategy.moe_shared_tp
    attn_repl = strategy.attn_replication_factor
    moe_shared_repl = strategy.moe_shared_replication_factor
    pp = strategy.pp
    ep = moe_ep

    assert model.csa_hca is not None
    assert model.compress_ratios is not None
    csa_m = model.csa_hca.csa_compress_m
    hca_m = model.csa_hca.hca_compress_m
    idx_h = model.csa_hca.index_n_heads
    idx_d = model.csa_hca.index_head_dim
    idx_topk = model.csa_hca.index_topk
    head_dim = model.head_dim  # V4: 512 from property
    q_lora_rank = model.q_lora_rank or 1536
    o_lora_rank = model.o_lora_rank or q_lora_rank
    kv_mirror_factor = 1.0 - float(getattr(model, "kv_mirror_reuse_ratio", 0.0))
    kv_mirror_factor = min(1.0, max(0.0, kv_mirror_factor))

    nodes: list[ComputeNode] = []
    layer_start, layer_end = _layer_range_for_stage(model.num_layers, pp, stage_idx)

    if stage_idx == 0:
        _emit(nodes, "embedding", op.embedding(B, S, d, dtype), phase="embed",
              replication=tp,
              inputs=(), outputs=(act_name(None, "embed"),))

    # **(2026-05-29) host-DDR / offload 修**: csa_hca (DSV4) graph builder 之前
    # `add()` 不传 inputs/outputs → 所有 fwd compute 节点 IO 空 → lifecycle
    # 不追 activation; `_inject_offload_copy_nodes` 收不到 act_* obj_id →
    # d2h.inputs 空 → swap 0 → host DDR lane 全 0 (用户截图: H2D/D2H 有算子但
    # Host 内存不涨)。 这里给 `add()` 自动 chain activation IO (跟 EEE-2b
    # `_build_mla_moe_graph` 同 convention), 让 V4 模型也走 per-tensor lifecycle:
    # 每个 fwd op 产唯一 `L{L}/act_<suffix>`, 消费上一个 op 的 activation (+ gemm
    # 的 param shard), bwd mirror 经 `_bwd_io_from_fwd` 自动反推 grad_act_ →
    # FFF-A/RRR/KKK-1 free hook + offload d2h/h2d 全部生效。 IO 声明不影响调度
    # (scheduler 用 deps 不用 inputs/outputs), iter_time 不变。
    _prev_act: list[str] = [act_name(None, "embed") if stage_idx == 0 else ""]

    def add(name: str, est, phase: Phase = "fwd", replication: int = 1,
            *, inputs: tuple[str, ...] | None = None,
            outputs: tuple[str, ...] | None = None) -> None:
        if phase == "fwd" and (inputs is None or outputs is None):
            _tail = name.rsplit("/", 1)[-1]
            _suffix = _tail[:-4] if _tail.endswith("_fwd") else _tail
            _lidx = _layer_idx_from_name(name)
            _ins: list[str] = []
            if _prev_act[0]:
                _ins.append(_prev_act[0])
            if est.op_class in ("gemm", "lm_head"):
                _ins.append(param_name(_lidx, _suffix))
            if inputs is None:
                inputs = tuple(_ins)
            if outputs is None:
                outputs = (act_name(_lidx, _suffix),)
                _prev_act[0] = outputs[0]
        _emit(nodes, name, est, phase, replication=replication,
              inputs=inputs or (), outputs=outputs or ())

    BS = B * S

    for layer_idx in range(layer_start, layer_end):
        # Pre-attention RMSNorm
        add(f"L{layer_idx}/rmsnorm1_fwd", op.rmsnorm(B, S, d, dtype),
            replication=tp)

        ratio = model.compress_ratios[layer_idx]
        # ratio==0 (MTP block placeholder): treat as HCA fallback (rare)
        kv_compress_m = max(1, ratio) if ratio > 0 else hca_m
        n_win = model.csa_hca.sliding_window
        c = head_dim                         # 512 for V4-Pro, single MQA head dim
        c_I = idx_d                          # 128 indexer key head dim
        n_h_I = idx_h                        # 64 indexer query heads
        n_h = H // attn_tp                   # 128 main query heads (per attn_tp shard)
        d_c = q_lora_rank                    # 1536 query compression dim

        # ─── Q down-projection c^Q (shared CSA + HCA, also shared with indexer Q) ───
        # c^Q_t = h_t · W^DQ ∈ R^{d_c}
        add(f"L{layer_idx}/csa_hca_c_q_fwd",
            op.gemm(BS, d_c, d, dtype),
            replication=attn_repl)

        # ─── KV compression ───
        # CSA: 4 gemms (W_aKV, W_bKV, W_aZ, W_bZ ∈ R^{d×c}) + softmax/Hadamard combine
        # HCA: 2 gemms (W_KV, W_Z ∈ R^{d×c})  +  combine
        # 输出维度 = c (head_dim), NOT d/m（之前 bug：把 temporal compression rate 当 hidden dim）
        if ratio == csa_m:
            kv_gemm_labels = ["W_aKV", "W_bKV", "W_aZ", "W_bZ"]
        else:
            kv_gemm_labels = ["W_KV", "W_Z"]
        for kv_lbl in kv_gemm_labels:
            add(f"L{layer_idx}/csa_hca_kv_{kv_lbl}_fwd",
                _scale_estimate(op.gemm(BS, c, d, dtype), kv_mirror_factor),
                replication=attn_repl)
        # softmax + Hadamard combine：vector op，flops 小（B·S·c·2 量级）
        n_compressed_tokens = max(1, S // kv_compress_m)
        add(f"L{layer_idx}/csa_hca_kv_compress_combine_fwd",
            _scale_estimate(
                op.swiglu(B, n_compressed_tokens, c, dtype), kv_mirror_factor,
            ),
            replication=attn_repl)

        if ratio == csa_m:
            # ─── CSA path: Lightning Indexer + Sparse MQA on top-k entries ───
            # Step 1. Indexer K compression (4 gemms, output c_I, single MQA-style key)
            for kI_lbl in ("W_aKI", "W_bKI", "W_aZI", "W_bZI"):
                add(f"L{layer_idx}/csa_indexer_kv_{kI_lbl}_fwd",
                    _scale_estimate(
                        op.gemm(BS, c_I, d, dtype), kv_mirror_factor,
                    ),
                    replication=attn_repl)
            add(f"L{layer_idx}/csa_indexer_kv_combine_fwd",
                _scale_estimate(
                    op.swiglu(B, n_compressed_tokens, c_I, dtype),
                    kv_mirror_factor,
                ),
                replication=attn_repl)
            # Step 2. Indexer Q up：q^I = c^Q · W^IUQ ∈ R^{n × c_I·n_h^I}
            # 输入是 d_c（共享 c^Q），不是 d（之前 bug：input=d 多算 d/d_c≈4.7×）
            add(f"L{layer_idx}/csa_indexer_q_up_fwd",
                op.gemm(BS, c_I * n_h_I, d_c, dtype),
                replication=attn_repl)
            # Step 3. Head weights w_t = h_t · W^w (paper Eq 15)
            add(f"L{layer_idx}/csa_indexer_head_weights_fwd",
                op.gemm(BS, n_h_I, d, dtype),
                replication=attn_repl)
            # Step 4. Indexer scoring (paper Eq 16): I_{t,s} = Σ_h w^I_{t,h}·ReLU(q^I_{t,h}·K^IComp_s)
            # Pairs = B · S · (S/m) × n_h^I heads × c_I dim dot products (causal halved)
            # 用 flash_attn_asymmetric score_only=True：只算 Q·K^T phase，不含 V
            # kv_seq = S / m = compressed block count
            add(f"L{layer_idx}/csa_indexer_score_fwd",
                _scale_estimate(
                    op.flash_attn_asymmetric(
                        B, n_h_I, S, n_compressed_tokens, c_I,
                        causal=True, score_only=True, is_mqa=True, dtype=dtype,
                    ),
                    kv_mirror_factor,
                ),
                replication=attn_repl)
            # Step 5. Q up-projection for main attention: q = c^Q · W^UQ ∈ R^{n × c·n_h}
            # 输入 d_c（不是 d）
            add(f"L{layer_idx}/csa_hca_q_up_fwd",
                op.gemm(BS, c * n_h, d_c, dtype),
                replication=attn_repl)
            # Step 6. Sparse MQA on top-k compressed entries + n_win sliding window
            # kv_seq = idx_topk + n_win, NOT idx_topk² (linear in S × kv_seq)
            # No causal halving on FA（top-k 已 indexer pre-filtered，window 也已选 recent）
            sparse_kv_seq = idx_topk + n_win
            add(f"L{layer_idx}/csa_sparse_fa_fwd",
                op.flash_attn_asymmetric(
                    B, n_h, S, sparse_kv_seq, c,
                    causal=False, score_only=False, is_mqa=True, dtype=dtype,
                ),
                replication=attn_repl)
        else:
            # ─── HCA path: Dense MQA on heavily-compressed KV ───
            # Step 1. Q up-projection: q = c^Q · W^UQ
            add(f"L{layer_idx}/csa_hca_q_up_fwd",
                op.gemm(BS, c * n_h, d_c, dtype),
                replication=attn_repl)
            # Step 2. Dense MQA on (n/m' compressed entries + n_win sliding window)
            # kv_seq = S/m' + n_win，causal halved（compressed block 仍 causal masked）
            hca_kv_seq = n_compressed_tokens + n_win
            add(f"L{layer_idx}/hca_dense_mqa_fwd",
                op.flash_attn_asymmetric(
                    B, n_h, S, hca_kv_seq, c,
                    causal=True, score_only=False, is_mqa=True, dtype=dtype,
                ),
                replication=attn_repl)

        # ─── Sliding window K/V projection (CSA & HCA shared; computed in parallel) ───
        # 单 MQA 头 K/V (output 2c)，全 S tokens 都 proj（实际只用 recent n_win，但 proj 算全量）
        # 这里 K/V 合并到一个 gemm 输出 2c
        add(f"L{layer_idx}/sliding_window_kv_proj_fwd",
            _scale_estimate(op.gemm(BS, 2 * c, d, dtype), kv_mirror_factor),
            replication=attn_repl)

        # ─── Output projection (grouped, 2-gemm 简化形式) ───
        # Paper: split n_h heads into g groups, each (c·n_h/g → d_g), then concat → d
        # 这里用 2-gemm 简化（g=1 等价）：c·n_h → o_lora → d
        add(f"L{layer_idx}/csa_hca_o_down_fwd",
            op.gemm(BS, o_lora_rank, c * n_h, dtype),
            replication=attn_repl)
        add(f"L{layer_idx}/csa_hca_o_up_fwd",
            op.gemm(BS, d, o_lora_rank, dtype),
            replication=attn_repl)

        # attn TP-AR：仅当 attn_tp > 1（V4 默认 attn_tp=1）
        if attn_tp > 1:
            ar_bytes = B * S * d * DTYPE_BYTES[dtype]
            nodes.append(
                _tp_allreduce_node(
                    f"L{layer_idx}/attn_tp_allreduce",
                    n_ranks=attn_tp, bytes_total=ar_bytes, phase="fwd",
                )
            )

        # ─── mHC Sinkhorn residual (V4 §3.4) ───
        # 替代标准 residual：每层加 1 个 vector-unit op，跑 hc_sinkhorn_iters
        # 次 Newton-Schulz 迭代。每次 ≈ 3 个 vector op。占总 compute < 0.5%。
        iters = model.hc_sinkhorn_iters or 20
        # 用 swiglu estimator 当 placeholder（同 vector unit, FLOPs 量级一致）
        add(f"L{layer_idx}/mhc_sinkhorn_fwd",
            op.swiglu(B, S, max(1, d * 3 * iters // max(d, 1)), dtype),
            replication=tp)

        # Pre-FFN RMSNorm
        add(f"L{layer_idx}/rmsnorm2_fwd", op.rmsnorm(B, S, d, dtype),
            replication=tp)

        # ─── MoE FFN (V4 全 MoE，没 dense layer 分支) ───
        assert model.moe_intermediate_size is not None
        assert model.num_routed_experts is not None
        assert model.top_k is not None
        me = model.moe_intermediate_size
        n_routed = model.num_routed_experts
        n_shared = model.num_shared_experts or 0
        top_k = model.top_k
        cap = model.capacity_factor
        # eff_cap = max(routing cap, 1.0 + 实测 imbalance) — 详见 _build_mla_moe_graph
        eff_cap = max(cap, 1.0 + getattr(model, "moe_imbalance", 0.0))

        # V4 跟 V3 一样用 sigmoid 路由
        add(f"L{layer_idx}/moe_router_fwd",
            op.moe_router(B, S, d, n_routed, gate_type="sigmoid", dtype=dtype),
            replication=tp)
        if getattr(model, "routed_scaling_factor", None):
            add(f"L{layer_idx}/routed_weight_scale_fwd",
                op.mul(B, S, top_k, dtype),
                replication=tp)
        add(f"L{layer_idx}/moe_dispatch_fwd",
            op.moe_dispatch(B, S, d, top_k, dtype),
            replication=tp)
        # 动态 lbf 按 experts_per_rank 平滑（详见 _moe_a2a_lbf）
        experts_per_rank = max(1.0, float(n_routed) / float(moe_ep))
        dyn_lbf = _moe_a2a_lbf(
            balancing_strategy=model.balancing_strategy,
            moe_imbalance=getattr(model, "moe_imbalance", 0.0),
            experts_per_rank=experts_per_rank,
        )
        if moe_ep > 1:
            a2a_bytes = B * S * top_k * d * DTYPE_BYTES[dtype] * eff_cap
            nodes.append(
                _alltoall_node(
                    f"L{layer_idx}/moe_a2a_fwd",
                    n_ranks=moe_ep, bytes_total=a2a_bytes, phase="fwd",
                    # scope=None → comm_model._pick_tier(n_ranks) 选最快 fits
                    # 的 tier（doc/modeling/comm_placement.md §1 EP placement policy）
                    balancing_strategy=model.balancing_strategy,
                    load_balance_factor=dyn_lbf,
                )
            )
        if n_shared > 0:
            shared_dim = n_shared * me
            add(f"L{layer_idx}/moe_shared_gate_fwd",
                op.gemm(BS, shared_dim // moe_shared_tp, d, dtype),
                replication=moe_shared_repl)
            add(f"L{layer_idx}/moe_shared_up_fwd",
                op.gemm(BS, shared_dim // moe_shared_tp, d, dtype),
                replication=moe_shared_repl)
            add(f"L{layer_idx}/moe_shared_swiglu_fwd",
                op.swiglu(B, S, shared_dim // moe_shared_tp, dtype),
                replication=moe_shared_repl)
            add(f"L{layer_idx}/moe_shared_down_fwd",
                op.gemm(BS, d, shared_dim // moe_shared_tp, dtype),
                replication=moe_shared_repl)
        # 同 MLA path 修复：tokens_per_rank = B·S·top_k·eff_cap（不再除 moe_ep）
        # 参见 _build_mla_moe_graph 里的详细推导注释
        tokens_per_rank = max(1, int(B * S * top_k * eff_cap))
        imb_slowdown = eff_cap / cap if cap > 0 else 1.0
        add(f"L{layer_idx}/moe_routed_expert_gate_fwd",
            _apply_imbalance_scaling(op.gemm(tokens_per_rank, me // moe_tp, d, dtype), imb_slowdown),
            replication=1)
        add(f"L{layer_idx}/moe_routed_expert_up_fwd",
            _apply_imbalance_scaling(op.gemm(tokens_per_rank, me // moe_tp, d, dtype), imb_slowdown),
            replication=1)
        add(f"L{layer_idx}/moe_routed_expert_swiglu_fwd",
            _apply_imbalance_scaling(op.swiglu(1, tokens_per_rank, me // moe_tp, dtype), imb_slowdown),
            replication=1)
        add(f"L{layer_idx}/moe_routed_expert_down_fwd",
            _apply_imbalance_scaling(op.gemm(tokens_per_rank, d, me // moe_tp, dtype), imb_slowdown),
            replication=1)
        if moe_ep > 1:
            a2a_bytes = B * S * top_k * d * DTYPE_BYTES[dtype] * eff_cap
            nodes.append(
                _alltoall_node(
                    f"L{layer_idx}/moe_a2a_reverse_fwd",
                    n_ranks=moe_ep, bytes_total=a2a_bytes, phase="fwd",
                    # scope=None → comm_model._pick_tier(n_ranks) 选最快 fits
                    # 的 tier（doc/modeling/comm_placement.md §1 EP placement policy）
                    balancing_strategy=model.balancing_strategy,
                    load_balance_factor=dyn_lbf,
                )
            )
        # MoE token combine 同 V3 path
        add(f"L{layer_idx}/moe_combine_fwd",
            op.moe_combine(B, S, d, top_k, dtype),
            replication=tp)

        # post-ffn residual add（V4 post-attn 已由 mhc_sinkhorn 替代，只补 post-ffn）
        add(f"L{layer_idx}/residual_ffn_fwd",
            op.add(B, S, d, dtype),
            replication=tp)

    # LM head + MTP heads (only last stage)
    if stage_idx == pp - 1:
        _emit(nodes, "lm_head_fwd",
              op.lm_head(B, S, d, model.vocab_size // tp, dtype),
              phase="lm_head", replication=1)
        _emit(nodes, "ce_loss_fwd",
              op.ce_loss(B, S, model.vocab_size // tp, dtype),
              phase="lm_head", replication=1)
        for k in range(model.mtp_modules):
            # ── MTP transformer block (DSV4 csa_hca path, paper §2.2 figure 3) ──
            # 同 MLA path 的 MTP block 处理；见 _build_mla_moe_graph 同名段的
            # 详细注释。pre-block ops + coarse block-equivalent gemm 补回缺失的
            # transformer block FLOPs（~1 layer 量级）。
            _emit(nodes, f"mtp{k}_rmsnorm_embed_fwd",
                  op.rmsnorm(B, S, d, dtype),
                  phase="lm_head", replication=1)
            _emit(nodes, f"mtp{k}_concat_proj_fwd",
                  op.gemm(B * S, d, 2 * d, dtype),
                  phase="lm_head", replication=1)
            _moe_int = (model.moe_intermediate_size
                        or model.ffn_hidden_size or d)
            _top_k = model.top_k or 1
            _N_proxy = 4 * d + 3 * _top_k * _moe_int
            _emit(nodes, f"mtp{k}_block_compute_fwd",
                  op.gemm(B * S, _N_proxy, d, dtype),
                  phase="lm_head", replication=1)
            _emit(nodes, f"mtp{k}_lm_head_fwd",
                  op.lm_head(B, S, d, model.vocab_size // tp, dtype),
                  phase="lm_head", replication=1)
            _emit(nodes, f"mtp{k}_ce_loss_fwd",
                  op.ce_loss(B, S, model.vocab_size // tp, dtype),
                  phase="lm_head", replication=1)

    # Backward mirror (复用 MLA path 同一套逻辑)
    # **EEE-2c 修 (2026-05-28)**: 用 _bwd_io_from_fwd 自动推 bwd IO
    fwd_all = list(nodes)
    for node in reversed(fwd_all):
        if node.node_type == "comm":
            nodes.append(ComputeNode(
                name=node.name.replace("_fwd", "_bwd"),
                node_type=node.node_type, stream=node.stream, phase="bwd",
                duration=node.duration, flops_useful=node.flops_useful,
                flops_hw=node.flops_hw, mem_bytes=node.mem_bytes,
                op_class=node.op_class, extras=dict(node.extras),
                inputs=node.inputs, outputs=node.outputs,
            ))
        elif node.op_class in ("gemm", "lm_head"):
            for suffix, factor in (("_bwd_input", 1.0), ("_bwd_weight", 1.0)):
                bwd_extras = dict(node.extras)
                bwd_part = suffix.replace("_bwd_", "")
                bwd_extras["bwd_part"] = bwd_part
                bwd_in, bwd_out = _bwd_io_from_fwd(node.inputs, node.outputs, bwd_part=bwd_part)
                nodes.append(ComputeNode(
                    name=node.name.replace("_fwd", suffix),
                    node_type="compute", stream=node.stream, phase="bwd",
                    duration=node.duration * factor,
                    flops_useful=node.flops_useful * factor,
                    flops_hw=node.flops_hw * factor,
                    mem_bytes=node.mem_bytes * factor,
                    op_class=node.op_class, extras=bwd_extras,
                    inputs=bwd_in, outputs=bwd_out,
                ))
        else:
            bf = backward_factor(node.op_class)  # type: ignore[arg-type]
            bwd_dur = _bwd_duration_for_fa(node, bf, op.gpu_type)
            bwd_extras = dict(node.extras)
            if node.op_class in _FA_OP_CLASSES:
                bwd_extras["util"] = fag_util(op.gpu_type, node.extras.get("dtype", "bf16"))
            bwd_in, bwd_out = _bwd_io_from_fwd(node.inputs, node.outputs)
            nodes.append(ComputeNode(
                name=node.name.replace("_fwd", "_bwd"),
                node_type="compute", stream=node.stream, phase="bwd",
                duration=bwd_dur,
                flops_useful=node.flops_useful * bf,
                flops_hw=node.flops_hw * bf,
                mem_bytes=node.mem_bytes * bf,
                op_class=node.op_class, extras=bwd_extras,
                inputs=bwd_in, outputs=bwd_out,
            ))

    # Recompute (DD 2026-05): 真实 mirror fwd 算子 per-layer (取代旧聚合)
    _emit_recompute_real(nodes, recompute_mode=strategy.recompute)
    # KKK-1 (2026-05-28): 标 sublayer-eligible fwd op 让 lifecycle simulator fwd
    # phase 立即 free (跟 PyTorch gradient checkpoint 一致)
    _mark_recompute_eligible_fwd_nodes(nodes, recompute_mode=strategy.recompute)
    _emit_inter_layer_bwd_deps(nodes)   # RR-A: 强制 88 layer 反向串行

    # Optimizer — V4 默认 optimizer="muon_hybrid"：≥2D 矩阵走 Muon (cube, NS iter,
    # state=0)，≤1D (norm/bias) 走 AdamW (vector, m+v IO)。_emit_optimizer_step
    # 按 model.optimizer 字段路由。memory_model 也已正确算 Muon 的 0-byte state。
    from llmperf.models.memory_model import _count_optimizer_params, _count_params_expert
    total = _count_optimizer_params(model)
    if strategy.zero_stage == 0:
        local_params = total / strategy.tp
    else:
        local_params = total / (strategy.attn_dp * strategy.tp)
    if model.is_moe and ep > 1:
        non_expert = total - _count_params_expert(model)
        expert = _count_params_expert(model)
        if strategy.zero_stage == 0:
            local_params = non_expert / strategy.tp + expert / (strategy.tp * ep)
        else:
            local_params = (
                non_expert / (strategy.attn_dp * strategy.tp)
                + expert / (strategy.attn_dp * strategy.tp * ep)
            )
    _emit_optimizer_step(nodes, op, model, local_params)

    return ComputeGraph(
        nodes=nodes,
        n_microbatches=strategy.num_microbatches,
        pp_size=pp,
        layers_per_stage=layer_end - layer_start,
    )
