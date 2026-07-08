"""模型分解 Dashboard —— 按模型模块（embedding / dense / MoE / lm_head / optim）切片，
展示每个模块的算子组成 + 对全局 MFU 的贡献（含反向）。

设计思路（design 见 `plans/pp-valiant-mango.md`）：
- 模块分桶：用 event name 里的 `L(\\d+)/` regex 抠 layer_idx，再用 `model.is_layer_moe(i)`
  判 dense vs moe；其余按 prefix 归到 embedding / lm_head / optim。
- 重复 layer 只展示**代表 layer** 的算子，旁边标 ×N。
- 每模块 MFU 贡献 = Σ matmul_useful_flops / (peak_aggregate × iter_time)
  跟 [mfu.py](../metrics/mfu.py) 全局口径完全一致，所有模块累加 = 全局 MFU。
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field

import plotly.graph_objects as go
import streamlit as st

from llmperf.dashboards._runtime import run_simulation
from llmperf.configs.cluster_configs import CLUSTER_REGISTRY
from llmperf.configs.model_configs import MODEL_REGISTRY
from llmperf.dashboards._model_diagrams import render_call_graph_dot
from llmperf.dashboards.common import (
    cluster_default_index,
    fmt_time,
    get_shared_config,
    get_shared_model_overrides,
    model_default_index,
)

# matmul op_class（MFU 分子），与 mfu.py:_MATMUL_OPS 保持一致
# cube-class ops 集合（MFU 分子），用 op_model.is_cube_class 做 single source
# of truth（含 muon_optimizer + moe_router）。改了 op_model 的分类这里自动跟上。
from llmperf.models.op_model import is_cube_class

def _is_matmul_op(op_class: str) -> bool:
    return is_cube_class(op_class)

# Event name 格式：
#   v1 (旧, hide-ratio):  "mb{N}/L{layer}/{body}_{phase}"、"mb{N}/embedding"、
#                         "mb{N}/stage{S}/L{layer}/..."、"stage{S}/optimizer_step"
#   v2 (DAG, 当前唯一路径): convert_v1_graph_to_dag 在 body 前再插
#                         "s{stage}/n{node_id}/"，即
#                         "mb{N}/s{S}/n{NNNNN}/L{layer}/{body}_{phase}"、
#                         "mb{N}/s{S}/n{NNNNN}/lm_head_fwd"、
#                         "mb{N}/s{S}/n{NNNNN}/optimizer_step" 等。
# 用 search 抠 layer_idx，可放任何位置（不受前缀影响）。
_LAYER_RE = re.compile(r"\bL(\d+)/")
# 用于 strip 前缀，便于 prefix 判断（embedding / lm_head / optimizer）。
# 需同时吃掉 v1 的 mb{N}/、stage{S}/ 与 v2 的 s{S}/、n{id}/ 段（任意顺序、可重复）。
# 注：alternation 里 stage 必须排在 s 前面（s\d+ 不会误吃 "stage" 因为 s 后非数字，
# 但顺序清晰更稳）。op body（lm_head/optimizer/embedding/mla.../ffn.../moe...）均不以
# (mb|stage|s|n)+数字 开头，故不会被误 strip。
_PREFIX_RE = re.compile(r"^(?:(?:mb|stage|s|n)\d+/)+")


# ─── 数据类 ──────────────────────────────────────────────


@dataclass
class OpRow:
    """单个 event 的展示行（已做 rank/replication 归一化）。"""

    name: str
    op_class: str
    phase: str            # fwd / bwd / bwd_input / bwd_weight / lm_head / embed / optim / recompute
    stream: str
    dtype: str            # bf16 / fp8 / fp32 — 用于 per-op MFU 算 peak
    duration: float       # seconds, per-event wall-clock
    flops_useful: float   # cluster-aggregate (× rank_mult / replication)
    flops_useful_raw: float  # 单个 event 的 raw flops_useful（per-rank，未归一）
    flops_hw: float
    # 计入 MFU 分子的 flops（cluster-aggregate）：仅 matmul 且 非 recompute
    mfu_contrib_flops: float
    # Memory bytes per event（per-rank，未归一）— per-op MBU 用
    mem_read_bytes: float
    mem_write_bytes: float
    mem_bytes: float        # fallback when R/W 分量不可用
    # 算子 shape 字典（如 gemm: {M, N, K}；flash_attn: {B, H, S, d_h, causal}；
    # 其他类似）。用于 UI 展示。None 表示该 event 未提供 shape（罕见）。
    shape: dict | None
    is_matmul: bool
    is_comm: bool

    def per_op_mfu(self, peak_per_die_by_dtype: dict[str, float]) -> float | None:
        """单个 event 的 realized MFU = flops_useful / (dur × peak_per_die_dtype)。

        - comm event / 非 matmul 算子 / dur=0 → None（UI 不显示数值）
        - 跟 op_utilization.py 的 per-op MFU 口径一致
        """
        if self.is_comm or not self.is_matmul:
            return None
        if self.duration <= 0:
            return None
        peak = peak_per_die_by_dtype.get(self.dtype, peak_per_die_by_dtype.get("bf16", 0.0))
        if peak <= 0:
            return None
        return self.flops_useful_raw / (self.duration * peak)

    def per_op_mbu(self, hbm_bw: float) -> float | None:
        """单个 event 的 realized MBU = max(R, W) / (dur × HBM 带宽)。

        - comm event：返回 None（mem_bytes 是 network bytes，不能跟 HBM 比）
        - dur=0 / hbm_bw=0：None
        - 跟 op_utilization.py 的 per-op MBU 口径一致：用 max(R,W) 不是 R+W，
          反映 HBM 双工读写中较慢的 critical path
        """
        if self.is_comm or self.duration <= 0 or hbm_bw <= 0:
            return None
        if self.mem_read_bytes > 0 or self.mem_write_bytes > 0:
            mem_critical = max(self.mem_read_bytes, self.mem_write_bytes)
        else:
            # 老 event 兜底：用 mem_bytes/2
            mem_critical = self.mem_bytes / 2.0
        if mem_critical <= 0:
            return None
        return mem_critical / (self.duration * hbm_bw)


@dataclass
class SubModuleAgg:
    """层内一个子模块（MLA / FFN / MoE-FFN / Residual / Comm）的聚合。"""

    label: str
    rows: list[OpRow] = field(default_factory=list)

    @property
    def matmul_useful(self) -> float:
        return sum(r.flops_useful for r in self.rows if r.is_matmul)

    @property
    def total_dur(self) -> float:
        return sum(r.duration for r in self.rows)


@dataclass
class ModuleAgg:
    """顶层模块（Embedding / Dense Layer / MoE Layer / LM head+MTP / Optim）的聚合。

    对于"重复层"类（Dense Layer / MoE Layer），`submodules` 仅来自**代表 layer**（per-instance,
    用于展示算子组成），而 `total_matmul_useful_all` 是**所有该类 layer 加总**的实际数值
    （为了支持 DSV4-Flash 这种异质 layer 的情况）。

    `instances` 标记该模块在模型里出现多少次（dense=3, moe=58, 其他=1）。
    """

    label: str
    emoji: str
    instances: int
    representative_layer_idx: int | None  # dense/moe 用；其他 None
    submodules: dict[str, SubModuleAgg] = field(default_factory=dict)
    # 所有同类 layer 加总的真实 matmul useful（按 rank_mult/replication 归一）
    # 对于 instances=1 模块，这个 == rep 层的 matmul useful。
    total_matmul_useful_all: float = 0.0
    # 拆分 fwd / bwd（含 bwd_input / bwd_weight），用于"整体分布"里展示
    # 前向 vs 反向各贡献多少 MFU
    fwd_matmul_useful_all: float = 0.0
    bwd_matmul_useful_all: float = 0.0

    @property
    def per_instance_matmul_useful(self) -> float:
        """代表 layer 的 matmul useful。同质模型 == total/instances；
        异质模型只是 representative，仅用于"每实例算子组成"展示。"""
        return sum(s.matmul_useful for s in self.submodules.values())

    @property
    def total_matmul_useful(self) -> float:
        """模块对全局 MFU 的总贡献（所有 instance 之和）。"""
        return self.total_matmul_useful_all


# ─── 事件归类 ────────────────────────────────────────────


def _strip_prefix(event_name: str) -> str:
    """把 simulator 加的 mb{N}/ 和 stage{S}/ 前缀拆掉，便于 prefix 判断。"""
    return _PREFIX_RE.sub("", event_name)


def _classify_module(event_name: str, model) -> tuple[str, int | None]:
    """把 event name 归到一个顶层模块名 + 可选 layer_idx。

    返回 (module_key, layer_idx | None)。module_key ∈
    {"embedding", "dense_layer", "moe_layer", "lm_head_mtp", "optimizer"}。
    None 表示该 event 不属于任何已知模块（罕见，会归到 "other"）。
    """
    m = _LAYER_RE.search(event_name)
    if m:
        layer_idx = int(m.group(1))
        if model.is_layer_moe(layer_idx):
            return "moe_layer", layer_idx
        return "dense_layer", layer_idx

    n = _strip_prefix(event_name)
    # 非 layer event
    if n.startswith("embedding"):
        return "embedding", None
    if n.startswith("optimizer"):
        return "optimizer", None
    if (
        n.startswith("lm_head")
        or n.startswith("ce_loss")
        or n.startswith("mtp")
    ):
        return "lm_head_mtp", None
    return "other", None


def _classify_submodule(event_name: str, op_class: str, node_type: str) -> str:
    """把一个属于"某 layer"的 event 归到该 layer 内的子模块。

    返回值用于 Dense Layer / MoE Layer 模块的二级分组。
    """
    if node_type == "comm":
        return "Comm (TP/EP collective)"

    # 抠掉 mb/stage 前缀和 L{N}/ 前缀，得到层内 op body：
    # "mb0/L3/moe_routed_expert_gate_fwd" → "moe_routed_expert_gate_fwd"
    stripped = _strip_prefix(event_name)
    body = _LAYER_RE.sub("", stripped)

    # MLA block：c_q / q_norm / q_nope_up / q_rope_up / c_kv / kv_norm / kv_up /
    #            fa_core / out_proj —— 名字都含 "mla_" 前缀；rope 紧挨着 fa_core
    if body.startswith("mla_") or body.startswith("rope") or op_class in ("mla_attn", "flash_attn"):
        return "MLA block"

    # Residual + RMSNorm：rmsnorm1/2 + residual_attn/ffn
    if body.startswith("rmsnorm") or body.startswith("residual"):
        return "Residual + RMSNorm"

    # MoE FFN：router / dispatch / a2a / shared_* / routed_* / combine / routed_weight_scale
    if body.startswith("moe_") or body.startswith("routed_weight"):
        return "MoE FFN"

    # Dense FFN：ffn_gate / ffn_up / ffn_swiglu / ffn_down
    if body.startswith("ffn_") or body.startswith("swiglu"):
        return "Dense FFN"

    return "Other"


# ─── 聚合 ────────────────────────────────────────────────


def _make_op_row(e, rank_mult: int) -> OpRow:
    rep = max(1, int(e.extras.get("replication", 1)))
    factor = rank_mult / rep
    is_matmul = _is_matmul_op(e.op_class) and (e.phase != "recompute")
    cluster_useful = e.flops_useful * factor
    return OpRow(
        name=e.name,
        op_class=e.op_class,
        phase=e.phase,
        stream=e.stream,
        dtype=e.extras.get("dtype", "bf16"),
        duration=max(0.0, e.end - e.start),
        flops_useful=cluster_useful,
        flops_useful_raw=e.flops_useful,
        flops_hw=e.flops_hw * factor,
        mfu_contrib_flops=cluster_useful if is_matmul else 0.0,
        mem_read_bytes=float(e.extras.get("mem_read_bytes", 0.0) or 0.0),
        mem_write_bytes=float(e.extras.get("mem_write_bytes", 0.0) or 0.0),
        mem_bytes=float(e.mem_bytes or 0.0),
        shape=e.extras.get("shape"),
        is_matmul=is_matmul,
        is_comm=(e.node_type == "comm"),
    )


def _aggregate(timeline, model, strategy) -> dict[str, ModuleAgg]:
    """把 timeline 切到 5 个顶层模块上，layer 类只保留代表 layer。"""
    rank_mult = strategy.attn_dp * strategy.tp * max(strategy.sp, 1)

    # 第一遍：收集每个 layer_idx 的 events（先全部装进 per-layer 桶），
    # 再决定哪个 layer 作 dense / moe 代表
    per_layer: dict[int, list] = defaultdict(list)
    other_bucket: dict[str, list] = defaultdict(list)

    for e in timeline:
        if e.node_type not in ("compute", "comm"):
            continue
        mod_key, layer_idx = _classify_module(e.name, model)
        if mod_key in ("dense_layer", "moe_layer") and layer_idx is not None:
            per_layer[layer_idx].append(e)
        else:
            other_bucket[mod_key].append(e)

    # 选代表 layer：第一个 dense layer / 第一个 moe layer
    dense_layers = sorted(
        i for i in per_layer if not model.is_layer_moe(i)
    )
    moe_layers = sorted(
        i for i in per_layer if model.is_layer_moe(i)
    )
    dense_rep = dense_layers[0] if dense_layers else None
    moe_rep = moe_layers[0] if moe_layers else None

    # 实际**实例数** = 模型 config 里的 dense / moe 层数（不是 timeline 里出现的层数；
    # 后者受 pp 影响，可能只有部分 stage 的层）
    n_dense_total = sum(1 for i in range(model.num_layers) if not model.is_layer_moe(i))
    n_moe_total = sum(1 for i in range(model.num_layers) if model.is_layer_moe(i))

    # fwd / bwd phase 分类（与 mfu.py 全局 MFU 口径一致）
    _FWD_PHASES = {"fwd", "embed", "lm_head"}
    _BWD_PHASES = {"bwd", "bwd_input", "bwd_weight"}

    def _sum_matmul_useful(events, phase_filter: set | None = None) -> float:
        """所有 matmul events 的 (flops_useful × rank_mult / replication) 之和。

        排除 recompute（与 mfu.py 全局 MFU 口径一致）。
        若 phase_filter 给定，只累加 phase 在该集合的 event。
        """
        s = 0.0
        for e in events:
            if e.node_type != "compute":
                continue
            if not _is_matmul_op(e.op_class):
                continue
            if e.phase == "recompute":
                continue
            if phase_filter is not None and e.phase not in phase_filter:
                continue
            rep = max(1, int(e.extras.get("replication", 1)))
            s += e.flops_useful * rank_mult / rep
        return s

    def _fill_fwd_bwd(agg: ModuleAgg, events: list) -> None:
        """给 agg 填 fwd / bwd 的 matmul useful，以及总数。"""
        agg.total_matmul_useful_all = _sum_matmul_useful(events)
        agg.fwd_matmul_useful_all = _sum_matmul_useful(events, phase_filter=_FWD_PHASES)
        agg.bwd_matmul_useful_all = _sum_matmul_useful(events, phase_filter=_BWD_PHASES)

    out: dict[str, ModuleAgg] = {}

    # Embedding
    if other_bucket["embedding"]:
        agg = ModuleAgg(
            label="Embedding", emoji="🧮", instances=1,
            representative_layer_idx=None,
        )
        agg.submodules["Embedding"] = SubModuleAgg(label="Embedding")
        for e in other_bucket["embedding"]:
            agg.submodules["Embedding"].rows.append(_make_op_row(e, rank_mult))
        _fill_fwd_bwd(agg, other_bucket["embedding"])
        out["embedding"] = agg

    # Dense Layer × N — 代表 layer 仅用于展示算子组成；total 由**所有 dense layer 加总**
    if dense_rep is not None:
        agg = ModuleAgg(
            label="Dense Layer", emoji="📚", instances=n_dense_total,
            representative_layer_idx=dense_rep,
        )
        for e in per_layer[dense_rep]:
            sub_label = _classify_submodule(e.name, e.op_class, e.node_type)
            if sub_label not in agg.submodules:
                agg.submodules[sub_label] = SubModuleAgg(label=sub_label)
            agg.submodules[sub_label].rows.append(_make_op_row(e, rank_mult))
        # 所有 dense layer 的 events 累加
        all_dense_events = [e for i in dense_layers for e in per_layer[i]]
        _fill_fwd_bwd(agg, all_dense_events)
        out["dense_layer"] = agg

    # MoE Layer × N — 同上
    if moe_rep is not None:
        agg = ModuleAgg(
            label="MoE Layer", emoji="🔀", instances=n_moe_total,
            representative_layer_idx=moe_rep,
        )
        for e in per_layer[moe_rep]:
            sub_label = _classify_submodule(e.name, e.op_class, e.node_type)
            if sub_label not in agg.submodules:
                agg.submodules[sub_label] = SubModuleAgg(label=sub_label)
            agg.submodules[sub_label].rows.append(_make_op_row(e, rank_mult))
        all_moe_events = [e for i in moe_layers for e in per_layer[i]]
        _fill_fwd_bwd(agg, all_moe_events)
        out["moe_layer"] = agg

    # LM head + MTP
    if other_bucket["lm_head_mtp"]:
        agg = ModuleAgg(
            label="LM Head + MTP", emoji="🎯", instances=1,
            representative_layer_idx=None,
        )
        agg.submodules["LM head + MTP"] = SubModuleAgg(label="LM head + MTP")
        for e in other_bucket["lm_head_mtp"]:
            agg.submodules["LM head + MTP"].rows.append(_make_op_row(e, rank_mult))
        _fill_fwd_bwd(agg, other_bucket["lm_head_mtp"])
        out["lm_head_mtp"] = agg

    # Optimizer
    if other_bucket["optimizer"]:
        agg = ModuleAgg(
            label="Optimizer Step", emoji="⚙️", instances=1,
            representative_layer_idx=None,
        )
        agg.submodules["Optimizer"] = SubModuleAgg(label="Optimizer")
        for e in other_bucket["optimizer"]:
            agg.submodules["Optimizer"].rows.append(_make_op_row(e, rank_mult))
        _fill_fwd_bwd(agg, other_bucket["optimizer"])
        out["optimizer"] = agg

    return out


# ─── 渲染 ────────────────────────────────────────────────


def _phase_label(phase: str) -> str:
    """phase 显示成人能读的标签。"""
    return {
        "fwd": "前向 fwd",
        "bwd": "反向 bwd",
        "bwd_input": "反向 bwd(B/input)",
        "bwd_weight": "反向 bwd(W/weight)",
        "embed": "embed",
        "lm_head": "lm_head",
        "optim": "optim",
        "recompute": "重算 recompute",
    }.get(phase, phase)


def _fusion_info(op_class: str) -> tuple[bool, str]:
    """判断算子是否是融合算子，返回 (is_fused, 描述)。

    所谓"融合算子"是指**一个 kernel 内同时做多个数学子步骤**，避免中间张量落 HBM。
    分类标准（与典型训练/推理框架的 fused kernel 实现一致）：

    - **gemm / lm_head / add / mul / embedding** = 单一基础算子，**不是融合**
    - **flash_attn / mla_attn** = FA 把 QK^T + softmax + PV 三步合一（scores 不落 HBM），**融合**
    - **rmsnorm / swiglu / rope / loss / moe_router / moe_combine / optimizer** = 多步骤典型融合 kernel
    - **comm 类**（allreduce / alltoall）= 集合通信，不适用融合概念
    """
    info_map = {
        # ── Matmul：单一基础算子（不融合）──
        "gemm":           (False, "单一 GEMM kernel（M×N×K 矩阵乘）"),
        "lm_head":        (False, "单一 GEMM kernel（投影到 vocab 维）"),
        "add":            (False, "单一 elementwise add"),
        "mul":            (False, "单一 elementwise mul"),
        "embedding":      (False, "单一 gather/lookup"),
        "moe_dispatch":   (False, "单一 gather（按 expert 路由分发）"),
        # ── FA 类：QK^T + softmax + PV 融合 ──
        "flash_attn":     (True, "FlashAttention：QK^T + softmax + PV 三步合一，attention scores 不落 HBM"),
        "mla_attn":       (True, "MLA 版 FA：QK^T + softmax + PV 融合，head 维度 = qk_dim + v_dim"),
        # ── Vector 融合 kernel ──
        "rmsnorm":        (True, "融合：x² → mean(Σ/d) → rsqrt → x·scale，4 步合 1 kernel"),
        "swiglu":         (True, "融合：silu(g) · u，2 input → 1 output"),
        "rope":           (True, "融合：cos/sin 查表 + 复数旋转 (mul+add)"),
        "loss":           (True, "融合：log-softmax + NLL（cross-entropy）"),
        "moe_router":     (True, "融合：linear → sigmoid+bias → topk 选择"),
        "moe_combine":    (True, "融合：scatter-add + 权重 mul（top_k expert 输出合并）"),
        "moe_alltoall_compute": (True, "融合：dispatch 后的 gather/scatter compute"),
        "optimizer":      (True, "AdamW 融合：m/v 状态更新 + bias correction + weight update"),
        "muon_optimizer": (True, "Muon 融合：Newton-Schulz 迭代 + 权重更新"),
        # ── 通信类：不适用 ──
        "allreduce":      (False, "集合通信（非融合概念）"),
        "alltoall":       (False, "集合通信（非融合概念）"),
        "allgather":      (False, "集合通信（非融合概念）"),
        "reducescatter":  (False, "集合通信（非融合概念）"),
    }
    return info_map.get(op_class, (False, "未分类"))


def _fmt_shape(op_class: str, shape: dict | None) -> str:
    """把 shape 字典格式化成可读字符串。

    按 op_class 分类：
    - gemm / lm_head:    `M×N×K`
    - flash_attn:        `B×H×S×d_h` (+ causal 标记)
    - mla_attn:          `B×H×S×(qk+v)` (+ causal 标记)
    - rmsnorm/add/mul/embedding/moe_combine: `B×S×d` (或 d 维度变体)
    - swiglu:            `B×S×ffn`
    - rope:              `B×S×H×rope_dim` (+ yarn 标记)
    - moe_router:        `B×S×d→E` (+ gate 类型)
    - 其他 / 缺失:        `—` 或 key=val 退化形式
    """
    if not shape:
        return "—"
    s = shape

    def g(*keys):
        """取第一个存在的 key 的值。"""
        for k in keys:
            if k in s:
                return s[k]
        return None

    try:
        if op_class in ("gemm", "lm_head"):
            M, N, K = g("M"), g("N"), g("K")
            base = f"{M}×{N}×{K}"
            if op_class == "lm_head" and g("V"):
                # lm_head 额外有 V 维（vocab）
                base = f"{M}×V={g('V')}×{K}" if g("V") else base
            return base

        if op_class == "flash_attn":
            B, H, S, d_h = g("B"), g("H"), g("S"), g("d_h")
            causal = "✓" if g("causal") else "✗"
            return f"{B}×{H}×{S}×{d_h}  causal={causal}"

        if op_class == "mla_attn":
            B, H, S = g("B"), g("H"), g("S")
            qk, v = g("qk_dim"), g("v_dim")
            causal = "✓" if g("causal") else "✗"
            return f"{B}×{H}×{S}×(qk={qk}+v={v})  causal={causal}"

        if op_class == "swiglu":
            B, S, ffn = g("B"), g("S"), g("ffn", "d_inter", "d")
            return f"{B}×{S}×{ffn}"

        if op_class == "rope":
            B, S, H = g("B"), g("S"), g("H")
            rd = g("rope_dim")
            yarn = g("yarn", "yarn_scale")
            yarn_str = f"  yarn={yarn}" if yarn and yarn != 1.0 else ""
            return f"{B}×{S}×{H}×{rd}{yarn_str}"

        if op_class == "moe_router":
            B, S, d, E = g("B"), g("S"), g("d"), g("E")
            gate = g("gate")
            gate_str = f"  gate={gate}" if gate else ""
            return f"{B}×{S}×{d}→{E}{gate_str}"

        if op_class == "moe_combine":
            B, S, d, top_k = g("B"), g("S"), g("d"), g("top_k")
            tk_str = f"  top_k={top_k}" if top_k else ""
            return f"{B}×{S}×{d}{tk_str}"

        # rmsnorm / add / mul / embedding / loss / moe_alltoall_compute / 其他 — 通常是 B×S×d
        B, S, d = g("B"), g("S"), g("d")
        if B is not None and S is not None and d is not None:
            extra = []
            if g("V") is not None:
                extra.append(f"V={g('V')}")
            extra_str = "  " + ", ".join(extra) if extra else ""
            return f"{B}×{S}×{d}{extra_str}"

        # 兜底：所有 key=val 用逗号连接
        items = [f"{k}={v}" for k, v in s.items()
                 if k not in ("dtype",)]
        return ", ".join(items) if items else "—"
    except (TypeError, KeyError):
        return "—"


def _fmt_flops(f: float) -> str:
    """Format flops with appropriate unit."""
    if f >= 1e18:
        return f"{f/1e18:.3f} E"
    if f >= 1e15:
        return f"{f/1e15:.3f} P"
    if f >= 1e12:
        return f"{f/1e12:.3f} T"
    if f >= 1e9:
        return f"{f/1e9:.3f} G"
    if f >= 1e6:
        return f"{f/1e6:.3f} M"
    return f"{f:.0f}"


def _render_fwd_bwd_mfu_table(
    modules: dict[str, ModuleAgg], peak_x_iter: float, key_prefix: str,
) -> None:
    """渲染每个模块的 fwd / bwd MFU 贡献拆分表 + 一张 stacked bar 对比图。"""
    rows = []
    sum_fwd = sum_bwd = sum_total = 0.0
    for key, mod in modules.items():
        fwd_pct = mod.fwd_matmul_useful_all / peak_x_iter * 100
        bwd_pct = mod.bwd_matmul_useful_all / peak_x_iter * 100
        total_pct = mod.total_matmul_useful_all / peak_x_iter * 100
        sum_fwd += fwd_pct
        sum_bwd += bwd_pct
        sum_total += total_pct
        # bwd/fwd 比 — 直接反映 backward_factor 加权效果（gemm 2.0、FA 2.5/FAG 不同）
        ratio = bwd_pct / fwd_pct if fwd_pct > 0 else None
        rows.append({
            "模块": f"{mod.emoji} {mod.label}" + (f" × {mod.instances}" if mod.instances > 1 else ""),
            "fwd MFU 贡献 (%)": fwd_pct if fwd_pct > 0 else None,
            "bwd MFU 贡献 (%)": bwd_pct if bwd_pct > 0 else None,
            "合计 (%)": total_pct,
            "bwd/fwd 比": ratio,
        })
    # 加合计行
    rows.append({
        "模块": "**Σ 合计**",
        "fwd MFU 贡献 (%)": sum_fwd,
        "bwd MFU 贡献 (%)": sum_bwd,
        "合计 (%)": sum_total,
        "bwd/fwd 比": sum_bwd / sum_fwd if sum_fwd > 0 else None,
    })

    st.dataframe(
        rows, hide_index=True, width="stretch",
        column_config={
            "模块": st.column_config.TextColumn(
                "模块",
                help="模块名 + 实例数。点列头可排序。",
            ),
            "fwd MFU 贡献 (%)": st.column_config.NumberColumn(
                "fwd MFU 贡献 (%)",
                format="%.3f",
                help="前向 matmul 算子（phase ∈ {fwd, embed, lm_head}）对全局 MFU 的贡献，"
                     "单位 % of cluster peak × iter_time。",
            ),
            "bwd MFU 贡献 (%)": st.column_config.NumberColumn(
                "bwd MFU 贡献 (%)",
                format="%.3f",
                help="反向 matmul 算子（phase ∈ {bwd, bwd_input, bwd_weight}）对全局 MFU "
                     "的贡献。**bwd > fwd 是预期的**：gemm bwd = 2× fwd flops，FA bwd "
                     "= 2.5× fwd flops（推导见 backward_factor 表）。但 FAG kernel "
                     "util 比 fwd 低（Ascend 950/960 上 0.6 vs 0.85），所以 bwd 比例"
                     "未必精确为 2×。",
            ),
            "合计 (%)": st.column_config.NumberColumn(
                "合计 (%)",
                format="%.3f",
                help="该模块 fwd + bwd 总贡献（含反向）。所有模块合计应 = 全局 MFU。",
            ),
            "bwd/fwd 比": st.column_config.NumberColumn(
                "bwd/fwd 比",
                format="%.3f",
                help="反向 / 前向贡献比值。\n\n"
                     "**纯 gemm 模块**（如 Dense FFN）：理论上 2.0 = backward_factor(gemm)\n"
                     "**含 FA 模块**（如 MLA / MoE Layer）：略高于 2，因 FA bwd factor=2.5\n"
                     "**Ascend 950/960 上**：FA bwd 因 FAG util=0.6（比 fwd 0.85 低）拉低"
                     "比例 → 实测会比理论值略低\n"
                     "**Embedding / Optimizer**：通常为 0 或 NaN（不在 MFU 分子里）",
            ),
        },
        key=f"{key_prefix}_fwd_bwd_table",
    )

    # Stacked bar chart：fwd 蓝、bwd 红
    labels = []
    fwd_vals = []
    bwd_vals = []
    for key, mod in modules.items():
        label = f"{mod.emoji} {mod.label}"
        if mod.instances > 1:
            label += f" × {mod.instances}"
        labels.append(label)
        fwd_vals.append(mod.fwd_matmul_useful_all / peak_x_iter * 100)
        bwd_vals.append(mod.bwd_matmul_useful_all / peak_x_iter * 100)

    fig = go.Figure()
    fig.add_trace(go.Bar(
        y=labels, x=fwd_vals, name="前向 fwd",
        orientation="h", marker_color="#3b82f6",
        text=[f"{v:.2f}%" if v > 0.05 else "" for v in fwd_vals],
        textposition="inside",
    ))
    fig.add_trace(go.Bar(
        y=labels, x=bwd_vals, name="反向 bwd",
        orientation="h", marker_color="#ef4444",
        text=[f"{v:.2f}%" if v > 0.05 else "" for v in bwd_vals],
        textposition="inside",
    ))
    fig.update_layout(
        barmode="stack",
        xaxis_title="MFU 贡献 (%)",
        height=max(220, 50 * len(labels) + 80),
        margin=dict(l=10, r=10, t=10, b=30),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1.0),
    )
    st.plotly_chart(fig, width="stretch")


def _render_overview_bar(modules: dict[str, ModuleAgg], peak_x_iter: float) -> None:
    """顶部一张横条图：每个模块对全局 MFU 的贡献（含反向）。"""
    labels = []
    contribs = []
    hover = []
    for key, mod in modules.items():
        contrib_pct = mod.total_matmul_useful / peak_x_iter * 100
        label = f"{mod.emoji} {mod.label}"
        if mod.instances > 1:
            label += f" × {mod.instances}"
        labels.append(label)
        contribs.append(contrib_pct)
        per_inst_pct = mod.per_instance_matmul_useful / peak_x_iter * 100
        hover.append(
            f"{mod.label}<br>"
            f"实例数：{mod.instances}<br>"
            f"单实例 MFU 贡献：{per_inst_pct:.3f}%<br>"
            f"总贡献：{contrib_pct:.3f}%"
        )

    fig = go.Figure(go.Bar(
        x=contribs, y=labels, orientation="h",
        text=[f"{c:.2f}%" for c in contribs],
        textposition="outside",
        hovertext=hover, hoverinfo="text",
        marker_color="#3b82f6",
    ))
    fig.update_layout(
        xaxis_title="模块 MFU 贡献 (%)",
        height=max(220, 50 * len(labels) + 80),
        margin=dict(l=10, r=10, t=20, b=30),
        showlegend=False,
    )
    fig.update_xaxes(range=[0, max(contribs) * 1.15 if contribs else 1])
    st.plotly_chart(fig, width="stretch")


def _render_zoomable_graph(dot_string: str, height: int = 720, key: str = "g") -> None:
    """用 viz.js（浏览器端 graphviz）+ svg-pan-zoom 渲染 DOT，支持鼠标滚轮缩放和拖拽平移。

    比 `st.graphviz_chart` 强在：
    - 鼠标滚轮 zoom in/out
    - 拖拽平移
    - 右上角控制按钮（zoom +/-、reset、fit）
    - 大图（如 MoE Layer 含 45+ 节点）不被压成不可读

    内嵌 viz.js + svg-pan-zoom（从 unpkg CDN 加载），通过 `st.components.v1.html`
    渲染。DOT 字符串用 JSON encode 安全注入到 JS。
    """
    import json
    import streamlit.components.v1 as components

    dot_js = json.dumps(dot_string)  # 安全转义为 JS 字符串字面量

    html = f"""
    <div style="position:relative; width:100%; height:{height}px;
                border:1px solid #e5e7eb; border-radius:8px; background:#ffffff;
                overflow:hidden;">
      <div id="ctrl_{key}" style="position:absolute; top:8px; right:8px; z-index:10;
                  display:flex; gap:4px; background:#fff; padding:4px 6px;
                  border:1px solid #e5e7eb; border-radius:6px;
                  box-shadow:0 1px 3px rgba(0,0,0,0.08); font-size:13px;">
        <button id="zin_{key}" title="放大" style="cursor:pointer; padding:2px 8px; border:1px solid #ced4da; background:#f8f9fa; border-radius:4px;">+</button>
        <button id="zout_{key}" title="缩小" style="cursor:pointer; padding:2px 8px; border:1px solid #ced4da; background:#f8f9fa; border-radius:4px;">−</button>
        <button id="zreset_{key}" title="重置" style="cursor:pointer; padding:2px 8px; border:1px solid #ced4da; background:#f8f9fa; border-radius:4px;">⟲</button>
        <button id="zfit_{key}" title="自适应" style="cursor:pointer; padding:2px 8px; border:1px solid #ced4da; background:#f8f9fa; border-radius:4px;">⤢ fit</button>
        <span style="color:#6c757d; font-size:11px; align-self:center; margin-left:4px;">滚轮缩放·拖拽平移</span>
      </div>
      <div id="graph_{key}" style="width:100%; height:100%;">
        <div style="display:flex; align-items:center; justify-content:center; height:100%; color:#6c757d;">渲染中…</div>
      </div>
    </div>

    <script src="https://unpkg.com/@viz-js/viz@3.5.0/lib/viz-standalone.js"></script>
    <script src="https://unpkg.com/svg-pan-zoom@3.6.1/dist/svg-pan-zoom.min.js"></script>
    <script>
      (function() {{
        const dotSrc = {dot_js};
        const containerId = "graph_{key}";
        const panZoomRefName = "_pz_{key}";

        function renderGraph() {{
          if (typeof Viz === "undefined" || typeof svgPanZoom === "undefined") {{
            // 还没加载完 —— retry
            setTimeout(renderGraph, 100);
            return;
          }}
          Viz.instance().then(viz => {{
            try {{
              const svgEl = viz.renderSVGElement(dotSrc);
              const container = document.getElementById(containerId);
              if (!container) return;
              container.innerHTML = "";
              svgEl.style.width = "100%";
              svgEl.style.height = "100%";
              svgEl.setAttribute("preserveAspectRatio", "xMidYMid meet");
              container.appendChild(svgEl);
              const pz = svgPanZoom(svgEl, {{
                zoomEnabled: true, panEnabled: true, controlIconsEnabled: false,
                fit: true, center: true,
                minZoom: 0.2, maxZoom: 20, zoomScaleSensitivity: 0.25,
                mouseWheelZoomEnabled: true,
              }});
              window[panZoomRefName] = pz;
              document.getElementById("zin_{key}").onclick = () => pz.zoomBy(1.3);
              document.getElementById("zout_{key}").onclick = () => pz.zoomBy(1/1.3);
              document.getElementById("zreset_{key}").onclick = () => {{ pz.resetZoom(); pz.center(); }};
              document.getElementById("zfit_{key}").onclick = () => {{ pz.fit(); pz.center(); }};
            }} catch (err) {{
              document.getElementById(containerId).innerHTML =
                '<pre style="color:#dc3545; padding:16px;">渲染失败: ' + err.message + '</pre>';
            }}
          }});
        }}
        renderGraph();
      }})();
    </script>
    """
    components.html(html, height=height + 16, scrolling=False)


def _render_call_graphs(module_key: str, key_prefix: str) -> None:
    """渲染该模块的 fwd / bwd 算子调用图（Graphviz + 缩放）。

    放在 module expander 顶端，默认折叠。fwd / bwd 各一个图，可分别 zoom/pan。
    """
    fwd_dot = render_call_graph_dot(module_key, "fwd")
    bwd_dot = render_call_graph_dot(module_key, "bwd")

    if not fwd_dot and not bwd_dot:
        return

    with st.expander("📊 算子调用顺序图（含激活 / 权重 / 算子，支持缩放）", expanded=False):
        # 图例
        st.markdown(
            """
            <div style="display:flex;gap:18px;flex-wrap:wrap;font-size:13px;margin-bottom:8px;">
              <span><span style="display:inline-block;width:14px;height:14px;background:#cfe2ff;border:1px solid #0d6efd;border-radius:50%;vertical-align:middle;"></span>&nbsp;激活 (activation)</span>
              <span><span style="display:inline-block;width:14px;height:14px;background:#f8f9fa;border:1px dashed #6c757d;vertical-align:middle;"></span>&nbsp;权重 (weight)</span>
              <span><span style="display:inline-block;width:14px;height:14px;background:#d1e7dd;border:1px solid #0f5132;border-radius:3px;vertical-align:middle;"></span>&nbsp;算子 matmul</span>
              <span><span style="display:inline-block;width:14px;height:14px;background:#fff3cd;border:1px solid #664d03;border-radius:3px;vertical-align:middle;"></span>&nbsp;算子 vector</span>
              <span><span style="display:inline-block;width:14px;height:14px;background:#f8d7da;border:1px solid #842029;transform:skewX(-15deg);vertical-align:middle;"></span>&nbsp;算子 comm</span>
              <span><span style="display:inline-block;width:14px;height:14px;background:#fff5f5;border:1px solid #dc3545;border-radius:50%;vertical-align:middle;"></span>&nbsp;梯度 (bwd 用)</span>
              <span style="color:#6c757d;">虚线框 = 逻辑子模块分组</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        tabs = st.tabs(["前向 fwd", "反向 bwd"])
        # 大图默认 720px 高度，足以展开 MoE 层（~45 节点）；小图（embedding / optim）减小
        small_modules = {"embedding", "optimizer"}
        height = 360 if module_key in small_modules else 720

        with tabs[0]:
            if fwd_dot:
                _render_zoomable_graph(fwd_dot, height=height, key=f"{key_prefix}_{module_key}_fwd")
            else:
                st.info("该模块未提供 fwd 调用图。")
        with tabs[1]:
            if bwd_dot:
                st.caption(
                    "**bwd 简化口径**：图中梯度流（红色箭头）反向通过每个算子；"
                    "矩阵乘类（gemm/lm_head/mla_attn）实际拆为 `_bwd_input` + "
                    "`_bwd_weight` 两个 event（同色 ∂L/∂W 输出节点表示 weight grad）。"
                    "权重虚线箭头保留 fwd 方向 —— bwd 计算 `∂L/∂x = ∂L/∂y · W^T` 仍需读 W。"
                )
                _render_zoomable_graph(bwd_dot, height=height, key=f"{key_prefix}_{module_key}_bwd")
            else:
                st.info("该模块没有反向（如 optimizer step）。")


def _render_module(
    mod: ModuleAgg, peak_x_iter: float, iter_time: float,
    peak_per_die_by_dtype: dict[str, float], hbm_bw: float,
    key_prefix: str, key_suffix: str,
) -> None:
    """渲染一个顶层模块的 expander：概览统计 + 子模块表格。"""
    rep_useful = mod.per_instance_matmul_useful           # rep layer 的 matmul useful
    total_useful = mod.total_matmul_useful                # 全部 instance 之和（真实）
    contrib_pct = total_useful / peak_x_iter * 100        # 模块总贡献（真实）
    rep_pct = rep_useful / peak_x_iter * 100              # rep layer 贡献
    # 平均每实例贡献：异质模型 ≠ rep_pct
    avg_pct = contrib_pct / max(mod.instances, 1)
    homogeneous = (
        mod.instances == 1
        or abs(rep_pct - avg_pct) < 0.001  # 完全同质则 rep == avg
    )

    header = f"{mod.emoji} {mod.label}"
    if mod.instances > 1:
        header += f" × {mod.instances}（展示代表 L{mod.representative_layer_idx}）"
    header += f"  ·  MFU 贡献 {contrib_pct:.2f}%"

    with st.expander(header, expanded=False):
        # 顶部统计行
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.metric("实例数", f"{mod.instances}")
        with c2:
            label = "单实例 matmul FLOPs (fwd+bwd)" if mod.instances > 1 else "matmul FLOPs (fwd+bwd)"
            st.metric(label, _fmt_flops(rep_useful) + "FLOPs")
        with c3:
            st.metric("总 matmul FLOPs", _fmt_flops(total_useful) + "FLOPs")
        with c4:
            if mod.instances > 1:
                if homogeneous:
                    delta_text = f"单实例 {rep_pct:.3f}%"
                else:
                    delta_text = f"代表层 {rep_pct:.3f}% / 平均 {avg_pct:.3f}%"
                st.metric(
                    "MFU 贡献", f"{contrib_pct:.2f}%",
                    delta=delta_text, delta_color="off",
                )
            else:
                st.metric("MFU 贡献", f"{contrib_pct:.3f}%")

        # 异质 layer 提醒
        if mod.instances > 1 and not homogeneous:
            st.caption(
                f"⚠ 各 layer 不完全同构：代表 L{mod.representative_layer_idx} 贡献 "
                f"{rep_pct:.3f}%，所有 layer 平均 {avg_pct:.3f}%（差 "
                f"{(rep_pct-avg_pct):+.3f}pp）。**总 MFU 贡献用真实加总**，下面"
                f"算子明细仅展示代表层结构。"
            )

        # ── 算子调用顺序图（fwd + bwd）—— 在 per-op 表格之前折叠展示 ──
        _render_call_graphs(key_suffix, key_prefix)

        # 子模块顺序：希望按物理顺序 — Residual + RMSNorm → MLA → MoE FFN/Dense FFN → Comm → Other
        sub_order_pref = [
            "Embedding",
            "Residual + RMSNorm",
            "MLA block",
            "MoE FFN",
            "Dense FFN",
            "Comm (TP/EP collective)",
            "LM head + MTP",
            "Optimizer",
            "Other",
        ]
        sub_order = [s for s in sub_order_pref if s in mod.submodules]
        # 补上没列入偏好的（罕见）
        sub_order += [s for s in mod.submodules if s not in sub_order]

        for sub_label in sub_order:
            sub = mod.submodules[sub_label]
            if not sub.rows:
                continue
            sub_useful = sub.matmul_useful
            sub_contrib = sub_useful / peak_x_iter * 100 * mod.instances
            sub_dur_ms = sub.total_dur * 1000

            st.markdown(
                f"**◾ {sub_label}** "
                f" ·  matmul {_fmt_flops(sub_useful)}FLOPs / 实例 "
                f" ·  贡献 {sub_contrib:.3f}% "
                f" ·  wall-clock {sub_dur_ms:.1f} ms"
            )

            # 按 (event name 主干, phase) 排序展示，让用户一眼能配对 fwd/bwd
            rows = sorted(
                sub.rows,
                key=lambda r: (
                    r.name.split("_fwd")[0].split("_bwd")[0],
                    {"fwd": 0, "bwd": 1, "bwd_input": 1, "bwd_weight": 2,
                     "embed": 0, "lm_head": 0, "optim": 0, "recompute": 3}.get(r.phase, 9),
                ),
            )
            data = []
            for r in rows:
                name_clean = r.name.split("/")[-1] if "/" in r.name else r.name
                # 去掉 _fwd/_bwd*/_lm_head 后缀让用户看到"算子主体"
                for sfx in ("_fwd", "_bwd_input", "_bwd_weight", "_bwd"):
                    if name_clean.endswith(sfx):
                        name_clean = name_clean[: -len(sfx)]
                        break
                # per-op MFU：matmul 算 realized %，非 matmul 标 "—"，comm 标 "comm"
                op_mfu = r.per_op_mfu(peak_per_die_by_dtype)
                if op_mfu is not None:
                    mfu_cell = f"{op_mfu*100:.1f}%"
                elif r.is_comm:
                    mfu_cell = "comm"
                else:
                    mfu_cell = "—"  # 非 matmul 算子（vector）不计入 MFU
                # per-op MBU：compute event 算 max(R,W)/(dur×BW)；comm 标 "comm"
                op_mbu = r.per_op_mbu(hbm_bw)
                if op_mbu is not None:
                    mbu_cell = f"{op_mbu*100:.1f}%"
                elif r.is_comm:
                    mbu_cell = "comm"
                else:
                    mbu_cell = "—"
                # FLOPs 全部转 TFLOPs（数值），方便 dataframe 直接排序
                flops_useful_tflops = r.flops_useful / 1e12
                contrib_tflops = r.mfu_contrib_flops / 1e12 if r.mfu_contrib_flops > 0 else None
                # 对全模型 MFU 的贡献占比（已乘 instance 数）：
                # 该算子 × 所有 instance 的 useful_flops / 集群单 iter 算力 × 100
                contrib_model_mfu_pct = (
                    r.mfu_contrib_flops * mod.instances / peak_x_iter * 100
                    if r.mfu_contrib_flops > 0 else None
                )
                is_fused, _fuse_desc = _fusion_info(r.op_class)
                fused_cell = "—" if r.is_comm else ("✓" if is_fused else "-")
                data.append({
                    "算子": name_clean,
                    "phase": _phase_label(r.phase),
                    "op_class": r.op_class,
                    "融合算子": fused_cell,
                    "stream": r.stream,
                    "shape": _fmt_shape(r.op_class, r.shape),
                    "FLOPs (useful) [TFLOPs]": flops_useful_tflops,
                    "贡献MFU的FLOPs [TFLOPs]": contrib_tflops,
                    "对模型 MFU 贡献 (%)": contrib_model_mfu_pct,
                    "duration (ms)": r.duration * 1000,
                    "MFU": mfu_cell,
                    "MBU": mbu_cell,
                })
            # 默认按「对模型 MFU 贡献 (%)」降序：让用户一眼看到对全局 MFU 贡献最大的算子。
            # （等价于按「贡献MFU的FLOPs」降序，因为同一子模块内 instances/peak_x_iter 都是常数。）
            # None（非 matmul / 不贡献 MFU 的 vector / comm 算子）排到末尾。
            data.sort(
                key=lambda d: (
                    d["对模型 MFU 贡献 (%)"] if d["对模型 MFU 贡献 (%)"] is not None else float("-inf")
                ),
                reverse=True,
            )
            st.dataframe(
                data, hide_index=True, width="stretch",
                column_config={
                    "算子": st.column_config.TextColumn(
                        "算子",
                        help="算子名（去掉 _fwd / _bwd_input / _bwd_weight 后缀，"
                             "看到的是算子主体）。同一算子的 fwd / bwd 相邻显示。",
                    ),
                    "phase": st.column_config.TextColumn(
                        "phase",
                        help="算子生命周期阶段：\n"
                             "• 前向 fwd — forward pass\n"
                             "• 反向 bwd — backward pass（rmsnorm/swiglu 等单 event）\n"
                             "• 反向 bwd(B/input) — gemm/lm_head 拆分的输入梯度部分\n"
                             "• 反向 bwd(W/weight) — gemm/lm_head 拆分的权重梯度部分\n"
                             "• embed / lm_head / optim — 特殊阶段\n"
                             "• 重算 recompute — 反向时为省显存重新跑的前向",
                    ),
                    "op_class": st.column_config.TextColumn(
                        "op_class",
                        help="算子物理类型：gemm / lm_head / flash_attn / mla_attn（matmul，"
                             "进 MFU）；rmsnorm / swiglu / rope / add / mul / loss / "
                             "moe_router / moe_dispatch / moe_combine / embedding / optimizer"
                             "（vector，不进 MFU）；allreduce / alltoall（comm）。",
                    ),
                    "融合算子": st.column_config.TextColumn(
                        "融合算子",
                        help="是否是 fused kernel（一个 kernel 内同时做多个数学子步骤，"
                             "中间张量不落 HBM）：\n\n"
                             "**✓ 融合**\n"
                             "• flash_attn / mla_attn — QK^T + softmax + PV 三步合一\n"
                             "• rmsnorm — x² + mean + rsqrt + scale 四步合一\n"
                             "• swiglu — silu(g)·u\n"
                             "• rope — cos/sin 查表 + 复数旋转\n"
                             "• loss — log-softmax + NLL\n"
                             "• moe_router — linear + sigmoid+bias + topk\n"
                             "• moe_combine — scatter-add + 权重 mul\n"
                             "• optimizer / muon — m/v 更新 + bias correction + weight update\n\n"
                             "**✗ 基础**（单一数学算子，不融合）\n"
                             "• gemm / lm_head — 纯 M×N×K 矩阵乘\n"
                             "• add / mul — 单一 elementwise\n"
                             "• embedding / moe_dispatch — 单一 gather\n\n"
                             "**—** comm 算子（集合通信，不适用融合概念）\n\n"
                             "**典型潜在融合**：gemm + 紧跟的 vector op 做 epilogue fusion（如 "
                             "gemm+rope、gemm+add 残差、gemm+swiglu），可省下中间张量的 HBM "
                             "读写 + kernel launch overhead。训练阶段一般保留分开以便存储 "
                             "反向激活；推理阶段（vLLM / TRT-LLM / TE）会激进融合。",
                    ),
                    "stream": st.column_config.TextColumn(
                        "stream",
                        help="跑在哪条硬件流上：\n"
                             "• tensorcore — Tensor Core（Cube），gemm 类\n"
                             "• flash_attn — FA 单元（FlashAttention / MLA core）\n"
                             "• vector — CUDA core / Vector unit（rmsnorm/swiglu/add/...）\n"
                             "• comm — 集合通信（allreduce/alltoall/...）",
                    ),
                    "shape": st.column_config.TextColumn(
                        "shape",
                        help="算子的输入/输出 tensor 形状（来自 op_model 的 OpEstimate.shape）：\n"
                             "• gemm / lm_head: M×N×K（矩阵乘的三个维度，决定 FLOPs=2·M·N·K）\n"
                             "• flash_attn: B×H×S×d_h（causal 标识因果 mask）\n"
                             "• mla_attn:  B×H×S×(qk_dim+v_dim)（MLA 的 Q/K/V head 维度，causal）\n"
                             "• swiglu:    B×S×ffn\n"
                             "• rope:      B×S×H×rope_dim（yarn 标识 YARN 长 context 缩放）\n"
                             "• moe_router: B×S×d→E（隐藏维 d 映射到 E 个专家，gate 类型）\n"
                             "• moe_combine: B×S×d（top_k 标识每 token 选几个 expert）\n"
                             "• rmsnorm / add / mul / embedding: B×S×d\n"
                             "• comm 算子无 shape\n"
                             "**注**：fwd / bwd 同名算子 shape 相同（bwd 沿用 fwd shape，"
                             "只是 flops/duration 按 backward_factor 放大）。",
                    ),
                    "FLOPs (useful) [TFLOPs]": st.column_config.NumberColumn(
                        "FLOPs (useful) [TFLOPs]",
                        format="%.3f",
                        help="算子的有效 FLOPs，单位统一 **TFLOPs (10¹² FLOPs)**。\n\n"
                             "全集群单 iter 累加（已乘 rank_mult / replication），包含"
                             "所有算子类型（matmul + vector）。**点列头可直接按数值排序**。\n\n"
                             "PFLOPs 量级算子（如 mla_out_proj、moe_routed_*）显示为 4 位整数 "
                             "（如 `7881.300` 表示 7.881 PFLOPs）。",
                    ),
                    "贡献MFU的FLOPs [TFLOPs]": st.column_config.NumberColumn(
                        "贡献MFU的FLOPs [TFLOPs]",
                        format="%.3f",
                        help="实际计入**全局 MFU 分子**的 FLOPs，单位 TFLOPs。\n\n"
                             "仅当 op_class ∈ {gemm, lm_head, flash_attn, mla_attn} 且 "
                             "phase ≠ recompute 时等于 FLOPs(useful)，否则空白。vector 算子"
                             "跑在 CUDA core 不计入 Tensor Core peak 的 MFU；recompute 是"
                             "为省显存的重做，不算训练有效算力。",
                    ),
                    "对模型 MFU 贡献 (%)": st.column_config.NumberColumn(
                        "对模型 MFU 贡献 (%)",
                        format="%.4f",
                        help="该算子（**已乘所有 instance 数**）对整模型 MFU 的贡献占比。\n\n"
                             "公式 = `贡献MFU的FLOPs × instances / (peak_per_die × num_dies × iter_time) × 100`。\n\n"
                             "• 单实例模块（embedding / lm_head / optimizer）：instances = 1。\n"
                             "• 多实例模块（MoE/Dense layer × 61）：相当于把代表层的 per-instance "
                             "贡献再 × 61，反映该算子在整个模型 forward+backward 中累计贡献的 MFU。\n\n"
                             "**所有行加总 ≈ 全局 MFU**（模块顶部的 `MFU 贡献 X.XX%`）。"
                             "vector / comm / recompute 算子留空（不进 MFU 分子）。",
                    ),
                    "duration (ms)": st.column_config.NumberColumn(
                        "duration (ms)",
                        format="%.3f",
                        help="单 event 的纯 compute 时长（roofline = max(算力时间, 内存"
                             "时间)），单位毫秒。**点列头可直接按数值排序**。\n\n"
                             "**不含** kernel launch overhead / bubble / straggler 等 "
                             "system effects（那些算到 iter_time 上的其他列）。",
                    ),
                    "MFU": st.column_config.TextColumn(
                        "MFU",
                        help="单算子 realized MFU = flops_useful / (duration × peak_per_die)。"
                             "matmul 算子显示百分比；vector 算子显示 —（跑在 CUDA core，"
                             "跟 Tensor Core peak 不可比）；comm 显示 comm。\n\n"
                             "数值跟 op_model 配的 _UTIL_TABLE 目标值接近（如 Atlas 950DT "
                             "cube=95%、FA=85%）。memory-bound 算子（小 GEMM）会低于配置值。",
                    ),
                    "MBU": st.column_config.TextColumn(
                        "MBU",
                        help="单算子 realized MBU = max(R, W) bytes / (duration × HBM 带宽)。"
                             "用 max(R, W) 而不是 R+W —— HBM 读写双工，critical path 是"
                             "较慢方向；用 R+W 会让对称 R=W 算子（rmsnorm 等）MBU >100% 虚高。\n\n"
                             "memory-bound 算子（rmsnorm / swiglu / add / embedding / "
                             "moe_router）一般 70-95%；compute-bound 大 GEMM 通常 <30%。"
                             "comm 显示 comm（其 mem_bytes 是 network bytes，不能跟 HBM 比）。",
                    ),
                },
                key=f"{key_prefix}_{key_suffix}_{sub_label}_table",
            )


# ─── 入口 render() ──────────────────────────────────────


def render(key_prefix: str = "modeldec") -> None:
    st.subheader("🧬 模型分解 (Model Decomposition)")
    st.caption(
        "按**模型模块**（Embedding / Dense Layer / MoE Layer / LM head+MTP / Optimizer）"
        "切片，展示每个模块内部算子（含 fwd + bwd）以及对**全局 MFU** 的贡献。重复层（如 DSV3 的 58 个 MoE layer）"
        "只展示一份代表 layer，旁边标 ×N。**MFU 含反向**，所有模块贡献之和 = 全局 MFU。"
    )

    # 优先用 sidebar shared config；fallback 自己 widgets
    shared = get_shared_config()
    if shared is not None:
        model_name, cluster_name, strategy, _rationale = shared
        st.caption("**使用左侧 sidebar 全局配置**（改配置请在 sidebar）")
    else:
        c1, c2 = st.columns(2)
        with c1:
            models = list(MODEL_REGISTRY.keys())
            model_name = st.selectbox(
                "模型", models,
                index=model_default_index(models),
                key=f"{key_prefix}_model",
            )
        with c2:
            clusters = list(CLUSTER_REGISTRY.keys())
            cluster_name = st.selectbox(
                "集群", clusters,
                index=cluster_default_index(clusters),
                key=f"{key_prefix}_cluster",
            )
        from llmperf.core.strategy_search import auto_pick
        auto = auto_pick(
            MODEL_REGISTRY[model_name], CLUSTER_REGISTRY[cluster_name],
        )
        strategy = auto.strategy
        st.caption(f"strategy: auto_pick → {auto.rationale}")

    # 跑 simulation（sidebar 的 moe_imbalance 等 model 覆写一并传入）
    cfg = {
        "model": model_name, "cluster": cluster_name,
        "strategy": strategy.model_dump(),
        "model_overrides": get_shared_model_overrides(),
    }
    try:
        val, result, metrics = run_simulation(cfg)
    except SystemExit as e:
        st.error(f"策略不合法：{e}")
        return

    model = MODEL_REGISTRY[model_name]
    cluster = CLUSTER_REGISTRY[cluster_name]

    # 计算 peak × iter_time（MFU 分母）
    spec = cluster.nodes[0].gpu_specs
    # per-dtype peak（per-op MFU 用）—— 各 op 跑在 amp_dtype 但优化器/loss 可能用 fp32
    peak_per_die_by_dtype: dict[str, float] = {
        "bf16": spec.fp16_tflops * 1e12,
        "fp16": spec.fp16_tflops * 1e12,
        "fp32": spec.fp32_tflops * 1e12,
    }
    if spec.fp8_tflops is not None:
        peak_per_die_by_dtype["fp8"] = spec.fp8_tflops * 1e12
    # 全局 MFU 用 strategy.amp_dtype 的 peak（与 mfu.py 一致）
    peak_per_die = peak_per_die_by_dtype.get(strategy.amp_dtype, peak_per_die_by_dtype["bf16"])
    peak_aggregate = peak_per_die * cluster.total_dies
    iter_time = result.iter_time_p50
    peak_x_iter = peak_aggregate * iter_time
    # HBM 带宽（per-op MBU 用，bytes/s per die）
    hbm_bw = float(spec.memory_bandwidth)

    # 顶部 banner
    st.markdown(
        f"🧬 **{model_name}** × **{cluster_name}** "
        f" ·  iter P50 = **{iter_time*1000:.1f} ms** "
        f" ·  全局 MFU(BF16) = **{metrics.mfu_bf16*100:.2f}%** "
        f" ·  6N MFU = **{metrics.mfu_6N_bf16*100:.2f}%**"
    )
    st.caption(
        f"策略：pp={strategy.pp} ep={strategy.moe_ep} attn_dp={strategy.attn_dp} "
        f"tp={strategy.tp} z={strategy.zero_stage} rc={strategy.recompute} "
        f"·  m={strategy.num_microbatches} mbs={strategy.micro_batch} S={strategy.seq_len}"
    )

    # 聚合
    modules = _aggregate(result.timeline, model, strategy)
    if not modules:
        st.warning("timeline 为空 / 无法分桶。请检查 strategy。")
        return

    # ── 顶部分布图 ──
    st.markdown("### 整体分布")
    _render_overview_bar(modules, peak_x_iter)

    # ── fwd / bwd MFU 贡献拆分 ──
    st.markdown("#### 前向 vs 反向 MFU 贡献拆分")
    st.caption(
        "**bwd 贡献通常 ≈ 2× fwd** —— 这是因为 `backward_factor` 把 gemm bwd flops 设为 "
        "2× fwd（拆为 dX + dW 两个 gemm，各 1×），FA/MLA bwd 设为 2.5× fwd（多算一遍 "
        "Q@K^T 因 scores 没存）。bwd 也受 **FAG util** 影响（Ascend 950/960 上 FAG=0.6 "
        "vs FA fwd=0.85）。"
    )
    _render_fwd_bwd_mfu_table(modules, peak_x_iter, key_prefix)

    # ── 各模块展开 ──
    st.markdown("### 各模块算子")
    # 渲染顺序：embedding → dense → moe → lm_head_mtp → optimizer
    render_order = ["embedding", "dense_layer", "moe_layer", "lm_head_mtp", "optimizer"]
    for key in render_order:
        if key in modules:
            _render_module(
                modules[key], peak_x_iter, iter_time,
                peak_per_die_by_dtype, hbm_bw,
                key_prefix=key_prefix, key_suffix=key,
            )

    # ── Sanity check ──
    st.markdown("### Sanity check")
    sum_contrib = sum(
        mod.total_matmul_useful / peak_x_iter for mod in modules.values()
    )
    global_mfu = metrics.mfu  # native dtype peak; matches our peak computation above
    diff_pp = (sum_contrib - global_mfu) * 100
    if abs(diff_pp) < 1.0:
        st.success(
            f"✓ Σ 各模块 MFU 贡献 = **{sum_contrib*100:.3f}%** "
            f" vs 全局 MFU = **{global_mfu*100:.3f}%** "
            f"(差 {diff_pp:+.4f}pp，<1pp 合理)"
        )
    else:
        st.warning(
            f"⚠ Σ 各模块 MFU 贡献 = {sum_contrib*100:.3f}% "
            f" vs 全局 MFU = {global_mfu*100:.3f}% "
            f"(差 {diff_pp:+.4f}pp >1pp，可能有未分类 events)"
        )

    # caption
    with st.expander("📐 MFU 贡献公式", expanded=False):
        st.markdown(
            """
            **每模块 MFU 贡献（含反向）公式**：

            ```
            module_MFU_contrib = Σ(e.flops_useful × rank_mult / replication)
                                 ──────────────────────────────────────────
                                       peak_aggregate × iter_time
            ```

            其中 `e ∈ module_events`，且 `e.op_class ∈ {gemm, lm_head, flash_attn, mla_attn}`，
            phase ∈ {fwd, bwd, bwd_input, bwd_weight, lm_head, embed}（**含反向，不含 recompute**）。

            - `rank_mult = attn_dp × tp × max(cp, 1)`
            - `replication`：tile 内同一 op 在多少 ranks 上复制（attn_tp=1 in tp=8 → replication=8）
            - `peak_aggregate = peak_per_die × total_dies`（dtype 决定 peak）
            - **bwd 自然计入**：bwd events 的 `flops_useful` 已被 `backward_factor` 放大
              （gemm 2.0×、flash_attn 2.5×）。

            **vector 算子（rmsnorm / swiglu / rope / add / mul / loss / moe_router / moe_dispatch /
            moe_combine / embedding / optimizer）**列出来供查看，但不计入 MFU（peak 是 Tensor Core 峰值，
            CUDA core 算力计入会 apples-to-oranges）。详见 [mfu.py](../metrics/mfu.py) 注释。
            """
        )
