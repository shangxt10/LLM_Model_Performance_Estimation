"""Shared dashboard helpers: theme, colors, formatters, registry shortcuts."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from llmperf.configs.parallel_configs import ParallelStrategy

# session_state keys for the shared (sidebar) configuration. Tabs that opt in
# to the shared picker should read via get_shared_config() rather than these
# raw keys; the names are listed here only as a private API contract between
# render_shared_config_sidebar() and get_shared_config().
_SHARED_MODEL_KEY = "__shared_model_name__"
_SHARED_CLUSTER_KEY = "__shared_cluster_name__"
_SHARED_STRATEGY_KEY = "__shared_strategy_dict__"
_SHARED_RATIONALE_KEY = "__shared_rationale__"
# 模型属性覆写（sidebar 交互覆盖 ModelConfig 默认值），传给 run_simulation
# 作为 cfg["model_overrides"]。当前 sidebar 只暴露 moe_imbalance；后续要加新字段
# 直接往这个 dict 里塞。
_SHARED_MODEL_OVERRIDES_KEY = "__shared_model_overrides__"

# Color palette aligned with doc/dashboards/visualization.md tracks
COLORS = {
    "tensorcore": "#2962FF",   # blue
    "vector": "#00C853",       # green
    "comm": "#D50000",         # red
    "memcpy": "#FF6F00",       # orange
    "host": "#9E9E9E",         # gray
    "high": "#2E7D32",
    "medium": "#F9A825",
    "low": "#C62828",
}

# Comm 分解 dashboard 专用 palette —— 三个独立维度三套色
COMM_OP_COLORS = {
    "allreduce":     "#D50000",   # 沿用现有 comm 红
    "allgather":     "#B71C1C",   # 深红
    "reducescatter": "#F44336",   # 浅红
    "alltoall":      "#FF6F00",   # 橙（明显区别于 AR 类）
    "p2p":           "#9E9E9E",   # 灰（PP send/recv 量小）
    "broadcast":     "#6A1B9A",   # 紫
}

COMM_DIM_COLORS = {
    "tp":   "#1565C0",   # 蓝（intra-layer activation AR）
    "dp":   "#EF6C00",   # 橙（grad 同步）
    "ep":   "#6A1B9A",   # 紫（MoE EP all2all）
    "pp":   "#00838F",   # 青（流水线 P2P）
    "sp":   "#558B2F",   # 绿（context parallel）
    "hsdp": "#827717",   # 黄绿（hybrid sharded DP）
    "unknown": "#9E9E9E",
}

COMM_TIER_COLORS = {
    "intra_package":  "#2E7D32",   # 最快，绿
    "intra_node":     "#1565C0",   # 中，蓝
    "switch_64":      "#1976D2",   # Atlas 950 switch tier
    "inter_node":     "#C62828",   # 慢，红
    "superpod_384":   "#6A1B9A",   # Ascend A3 superpod
    "superpod_1024":  "#6A1B9A",   # Atlas 950 superpod
    "fullmesh_8":     "#0277BD",   # 全互联 8 卡 tier
    "unknown":        "#9E9E9E",
}


def comm_op_color(op: str) -> str:
    return COMM_OP_COLORS.get(op, "#757575")


def comm_dim_color(dim: str) -> str:
    return COMM_DIM_COLORS.get(dim, "#757575")


def comm_tier_color(scope: str) -> str:
    return COMM_TIER_COLORS.get(scope, "#757575")


# Note: fmt_time defined further down at the existing helpers section


# ─── Per-Layer Timeline 视图：bound 分类 + op 短名映射 ──────────────────────
# 用于 timeline.py 的"🔍 Per-Layer 详细分解" sub-section，展示单 layer 内
# fa / matmul / comm / vector op 的时间分布，按 bound 类型上色。

# 3 类 bound 的颜色（plan §2 决策）：实色 fill，hidden comm 同色斜纹叠加
BOUND_COLOR = {
    "compute": "#d62728",  # 红 — gemm / FA / MLA / lm_head
    "memory":  "#1f77b4",  # 蓝 — rmsnorm / swiglu / optimizer / moe_router / embed
    "comm":    "#2ca02c",  # 绿 — allreduce / allgather / reducescatter / alltoall / p2p
}

COMPUTE_OPS = {"gemm", "flash_attn", "mla_attn", "lm_head"}
MEMORY_OPS = {
    "rmsnorm", "swiglu", "embedding", "optimizer",
    "moe_router", "moe_alltoall_compute",
}


def classify_bound(event) -> str:
    """返回 event 的 bound 类型：'compute' / 'memory' / 'comm'。

    判断规则（plan §2，静态 op_class 映射，不做 t_flops vs t_mem 实时反算）：
    - node_type == 'comm' → comm
    - op_class ∈ COMPUTE_OPS → compute
    - 其它 → memory
    """
    if event.node_type == "comm":
        return "comm"
    if event.op_class in COMPUTE_OPS:
        return "compute"
    return "memory"


def comm_subrow(event) -> str:
    """决定 comm event 落到哪个 sub-row（plan §1, 9 行 stream layout）。

    返回值是 sub-row 名字：'H2D-D2H' / 'EP-A2A' / 'TP-AR' / 'PP-P2P' /
    'ZeRO-AG' / 'ZeRO-RS' / 'DP-sync' / 'comm-other'。

    ZeRO 路由总览（不分 ZeRO-1/2/3，按操作类型分行）：
      - ZeRO-3 per-layer AG (params prefetch)        → ZeRO-AG
      - ZeRO-3 per-layer RS (grads shard)            → ZeRO-RS
      - ZeRO-2 iter-end RS (dp_grad_reducescatter)   → ZeRO-RS  ← 新
      - ZeRO-2 iter-end AG (dp_param_allgather)      → ZeRO-AG  ← 新
      - ZeRO-1 iter-end AR (dp_grad_allreduce)       → DP-sync
      - HSDP cross-group AR (hsdp_xgroup)            → DP-sync
    """
    name = event.name
    extras = event.extras or {}
    op_class = event.op_class

    # offload swap (op_class=h2d/d2h, stream=copy) — 单独一行，不走 NCCL
    if op_class in ("h2d", "d2h") or extras.get("offload_swap"):
        return "H2D-D2H"
    # ZeRO-2: 显式拆开的 RS / AG（即使 op_class 标了 "allreduce" 走 hier
    # 算法，逻辑上仍是 RS+AG 双步——按 extras 标志走对应子行）
    if extras.get("zero2_grad"):
        return "ZeRO-RS"
    if extras.get("zero2_param"):
        return "ZeRO-AG"
    # ZeRO-1 单次 AR + HSDP cross-group AR → DP-sync
    if "dp_grad_allreduce" in name or extras.get("hsdp_xgroup"):
        return "DP-sync"
    # ZeRO-3 每层 prefetch/shard
    if extras.get("zero3"):
        if op_class == "allgather":
            return "ZeRO-AG"
        if op_class == "reducescatter":
            return "ZeRO-RS"
    if op_class == "alltoall":
        return "EP-A2A"
    if op_class == "p2p":
        return "PP-P2P"
    if op_class == "allreduce":
        return "TP-AR"
    return "comm-other"


# Per-layer Gantt sub-row 顺序（plan §1）
# "H2D-D2H" 紧跟 vector 后面：是 PCIe 系统流量，逻辑上跟 NCCL comm 同级，
# 但是用户视线常关心 swap exposed 部分跟 compute 谁更慢，放近 compute 行
# 容易直接对比。
PER_LAYER_ROWS = [
    "tensorcore",
    "flash_attn",
    "vector",
    "H2D-D2H",
    "EP-A2A",
    "TP-AR",
    "PP-P2P",
    "ZeRO-AG",
    "ZeRO-RS",
    "DP-sync",
]
PER_LAYER_ROW_LABEL = {
    "tensorcore": "Cube / TensorCore",
    "flash_attn": "FlashAttn / MLA",
    "vector": "Vector",
    "H2D-D2H": "H2D / D2H (offload)",
    "EP-A2A": "comm: EP-A2A",
    "TP-AR": "comm: TP-AR",
    "PP-P2P": "comm: PP-P2P",
    # 三行 ZeRO/DP 同步：跨 ZeRO-1/2/3 + HSDP 统一命名 ──
    #   ZeRO-AG  = ZeRO-2 iter-end AG + ZeRO-3 per-layer AG
    #   ZeRO-RS  = ZeRO-2 iter-end RS + ZeRO-3 per-layer RS
    #   DP-sync  = ZeRO-1 iter-end AR + HSDP cross-group AR
    "ZeRO-AG": "comm: ZeRO AG (params)",
    "ZeRO-RS": "comm: ZeRO RS (grads)",
    "DP-sync": "comm: DP grad AR (Z1/HSDP)",
}


# Op 短名映射（plan §4）：长 event 名 → 7 字符内短名，矩形够宽时显示
OP_SHORT_NAME = {
    # MLA forward
    "mla_c_q_fwd":           "c_q",
    "mla_c_kv_fwd":          "cKV",
    "mla_q_nope_up_fwd":     "qN↑",
    "mla_q_rope_up_fwd":     "qR↑",
    "mla_kv_up_fwd":         "kvU↑",
    "mla_fa_core_fwd":       "FA",
    "mla_out_proj_fwd":      "oP",
    # MLA backward
    "mla_c_q_bwd_input":     "c_q-bI",
    "mla_c_q_bwd_weight":    "c_q-bW",
    "mla_c_kv_bwd_input":    "cKV-bI",
    "mla_c_kv_bwd_weight":   "cKV-bW",
    "mla_q_nope_up_bwd_input":  "qN-bI",
    "mla_q_nope_up_bwd_weight": "qN-bW",
    "mla_q_rope_up_bwd_input":  "qR-bI",
    "mla_q_rope_up_bwd_weight": "qR-bW",
    "mla_kv_up_bwd_input":   "kvU-bI",
    "mla_kv_up_bwd_weight":  "kvU-bW",
    "mla_fa_core_bwd":       "FA-bwd",
    "mla_out_proj_bwd_input":  "oP-bI",
    "mla_out_proj_bwd_weight": "oP-bW",
    # FFN forward (dense / shared expert / per-expert)
    "ffn_gate_fwd":          "gate",
    "ffn_up_fwd":            "up",
    "ffn_down_fwd":          "down",
    "ffn_swiglu_fwd":        "swi",
    "expert_gate_fwd":       "egate",
    "expert_up_fwd":         "eup",
    "expert_down_fwd":       "edown",
    "expert_swiglu_fwd":     "eswi",
    "moe_router_fwd":        "router",
    "moe_dispatch_fwd":      "disp",
    # FFN backward
    "ffn_gate_bwd_input":    "gate-bI",
    "ffn_gate_bwd_weight":   "gate-bW",
    "ffn_up_bwd_input":      "up-bI",
    "ffn_up_bwd_weight":     "up-bW",
    "ffn_down_bwd_input":    "down-bI",
    "ffn_down_bwd_weight":   "down-bW",
    "ffn_swiglu_bwd":        "swi-bwd",
    "moe_router_bwd":        "rtr-bwd",
    "moe_dispatch_bwd":      "disp-bwd",
    # Norm / activation / misc
    "rmsnorm1_fwd":          "rms1",
    "rmsnorm2_fwd":          "rms2",
    "rmsnorm1_bwd":          "rms1-bwd",
    "rmsnorm2_bwd":          "rms2-bwd",
    # comm event
    "ep_a2a_dispatch_fwd":   "a2a↓",
    "ep_a2a_combine_fwd":    "a2a↑",
    "ep_a2a_dispatch_bwd":   "a2a↓b",
    "ep_a2a_combine_bwd":    "a2a↑b",
    # Activation offload (CPU pinned swap via PCIe)
    "offload_h2d_fwd":       "H2D",
    "offload_d2h_bwd":       "D2H",
}


def op_short_name(event_name: str) -> str:
    """返回 event 的 op 短名（plan §4）。

    event_name 形如 'mb0/stage0/L3/mla_fa_core_fwd'，取最后一段查 OP_SHORT_NAME；
    没匹配则返回最后一段（截断到 10 字符内）。
    """
    if "/" in event_name:
        tail = event_name.split("/")[-1]
    else:
        tail = event_name
    if tail in OP_SHORT_NAME:
        return OP_SHORT_NAME[tail]
    # 容错：不在 map 里就截断显示
    return tail[:10]

# Default model / cluster shown when each dashboard tab opens.
# **III 修 (2026-05-28)**: 默认 model 必须是 public (fake-kimi-10T 在 secret/,
# clone 用户没 secret yaml 加载会失败)。
# **JJJJ 修 (2026-05-29)**: 默认 model 改 DeepSeekV3-BF16 (用户要求)。 BF16 口径
# 跟 overview "单卡有效算力 (TFLOPS)" 列 (= MFU(BF16) × BF16 peak) 一致, 不像
# DeepSeekV3-Paper (fp8) 那样 MFU 列 / 有效算力列 dtype 口径要额外解释。 仍 public。
DEFAULT_MODEL = "DeepSeekV3-BF16"
DEFAULT_CLUSTER = "NV_H800_IB_2048"


def _default_index(keys: list[str], wanted: str) -> int:
    """Return index of `wanted` in `keys`, or 0 if not found."""
    try:
        return keys.index(wanted)
    except ValueError:
        return 0


def model_default_index(model_keys: list[str]) -> int:
    return _default_index(model_keys, DEFAULT_MODEL)


def cluster_default_index(cluster_keys: list[str]) -> int:
    return _default_index(cluster_keys, DEFAULT_CLUSTER)


def render_gbs_metric(strategy, *, label: str = "Global Batch Size (GBS)") -> None:
    """渲染 st.metric "Global Batch Size"，hover 提示显示完整公式 +
    实际数值代入。

    GBS = MBS × num_microbatches × DP × GAS
    (其中 DP 用 dp_data = dp / moe_ep，paper 风格 distinct 数据副本)

    用法：在每个 dashboard tab 的关键指标位置 render_gbs_metric(strategy)。
    """
    import streamlit as st

    mbs = strategy.micro_batch
    n_mb = strategy.num_microbatches
    dp_data = strategy.moe_dp
    gas = strategy.grad_accum_steps
    gbs = strategy.global_batch_size
    tooltip = (
        f"GBS = MBS × num_microbatches × DP × GAS\n"
        f"    = {mbs} × {n_mb} × {dp_data} × {gas}\n"
        f"    = {gbs:,} sequences / iter\n\n"
        f"DP = dp_data = dp({strategy.attn_dp}) / moe_ep({strategy.moe_ep}) "
        f"(paper convention; 当 MoE 时 ep 在 dp 内部)\n"
        f"GAS = grad_accum_steps（梯度累加外循环步数，默认 1）"
    )
    st.metric(label, f"{gbs:,}", help=tooltip)


def render_component_table(strategy) -> None:
    """渲染 4-component 并行 table：Attention / Dense FFN / MoE expert / MoE shared.

    每行显示：TP、EP（如适用）、SP、Replication。Always visible — 用户随时
    一眼看清每个 component 的并行配置。

    用法：在每个 dashboard tab 显示完 strategy 后紧跟一行调用本函数。
    """
    import pandas as pd
    import streamlit as st

    # 所有 cell 统一成 string；pyarrow 推断列类型时混 int + str 会
    # 抛 ArrowTypeError。同时方便显示 "—" 等占位符。
    # DP 列：attention 跨整个 DP tile（attn_dp = dp），MoE expert 跨 EP 之外
    # 的复制份数（moe_dp = dp / ep）。Dense FFN 跟 attention 一样（无 EP）。
    # 用 getattr 兜底：streamlit hot-reload 偶尔抓不到 pydantic 新字段。
    attn_dp = getattr(strategy, "attn_dp", strategy.attn_dp)
    moe_dp = getattr(
        strategy, "moe_dp",
        strategy.attn_dp // max(getattr(strategy, "moe_ep", 1), 1),
    )
    rows = [
        {
            "Component": "Attention",
            "TP": str(strategy.attn_tp),
            "EP": "—",
            "DP": str(attn_dp),
            "SP": str(strategy.sp) if strategy.sp > 1 else "—",
            "Replication": f"{strategy.attn_replication_factor}×",
        },
        {
            "Component": "Dense FFN",
            "TP": str(strategy.dense_ffn_tp),
            "EP": "—",
            "DP": str(attn_dp),                 # dense FFN 没 EP，跟 attention 同 DP
            "SP": "—",
            "Replication": f"{strategy.dense_ffn_replication_factor}×",
        },
        {
            "Component": "MoE Routed Expert",
            "TP": str(strategy.moe_tp),
            "EP": str(strategy.moe_ep),
            "DP": str(moe_dp),                  # expert 在 EP 之外的复制份数
            "SP": "—",
            "Replication": "1×",
        },
        {
            "Component": "MoE Shared Expert",
            "TP": str(strategy.moe_shared_tp),
            "EP": "—",
            "DP": str(moe_dp),                  # shared expert 跟 routed 同 DP 一组
            "SP": "—",
            "Replication": f"{strategy.moe_shared_replication_factor}×",
        },
    ]
    st.dataframe(
        pd.DataFrame(rows),
        hide_index=True,
        width="stretch",
    )


def dsv3_paper_preset_overrides() -> dict:
    """DSV3 paper §3.3 preset 的显式 component 字段（dp/tp/pp/ep 单独 set）.

    用法：dashboard 加 "DSV3 paper preset" 按钮，点击后用这个 dict 填上
    component fields。global tp/dp/pp/ep 由用户在主 widget 设置。
    """
    return {
        "attn_tp": 1,
        "moe_tp": 1,
        "moe_shared_tp": 1,
        "dense_ffn_tp": 1,
    }


def sensible_tp_candidates(model, max_tp: int = 128) -> list[int]:
    """Return production-realistic TP values: power-of-2 ≤ max_tp that
    cleanly divides both num_attention_heads and num_kv_heads.

    Real-world TP libraries (NCCL/HCCL) only support TP shapes that map
    cleanly to attention heads. tp values like 56, 63 (factors of 8064
    but not of 128) are mathematically possible but wasteful (some heads
    get dropped) and not supported by production frameworks.
    """
    h = model.num_attention_heads
    kv = model.num_kv_heads or h
    tps: list[int] = []
    tp = 1
    while tp <= max_tp and tp <= h:
        if h % tp == 0 and kv % tp == 0:
            tps.append(tp)
        tp *= 2
    return tps


def sensible_pp_candidates(model, max_pp_target: int) -> list[int]:
    """Return PP values up to max_pp_target.

    PP unlike TP can have any value (just needs each stage to have ≥1 layer
    after rebalance). Production DSV3 paper uses pp=14 or 16 on 60 layers.
    We allow any pp ≤ min(num_layers, max_pp_target) — caller still must
    check pp divides total_dies for a valid (tp, pp, dp) tuple.
    """
    L = model.num_layers
    return list(range(1, min(L, max_pp_target) + 1))


def fmt_flops(x: float) -> str:
    if x >= 1e15:
        return f"{x/1e15:.2f} PFLOPs"
    if x >= 1e12:
        return f"{x/1e12:.2f} TFLOPs"
    if x >= 1e9:
        return f"{x/1e9:.2f} GFLOPs"
    return f"{x/1e6:.2f} MFLOPs"


# ─── Shared model × cluster × strategy picker (sidebar) ──────────────────────
# Timeline / 仿真器 / 显存分解 三个 tab 共用同一份配置：在 app.py 顶部调用一次
# render_shared_config_sidebar()，每个 tab 再用 get_shared_config() 读取。
# 这样用户改一次配置就能在三个 tab 看到一致的 timeline / 仿真 / 显存视图。
#
# 单独启动某个 tab 的 streamlit（不走 app.py）时 sidebar 没渲染，
# get_shared_config() 返回 None，tab 回退到自带的 widget — 保后向兼容。

# **PP 只留 DualPipe-V (2026-05-29, 用户要求)**: 其余 schedule 闭式公式仍在
# (手动 YAML 可填), 但 UI/默认只用 dualpipe_v。
_PP_SCHEDS = ["dualpipe_v"]

# 共用的离散选项（全部 selectbox 风格，统一可滚 + 可键盘过滤）
_TP_CHOICES = [1, 2, 4, 8, 16]
# **真实多 stage DAG 仿真 (2026-05) 上限 pp≤8**: pp>1 真跑多 stage/mb DAG, pp=16
# (W=2pp ~30万节点) 不可行 → UI 只列 {1,2,4,8} (与 autopick_candidates.yaml 对齐)。
_PP_CHOICES = [1, 2, 4, 8]
_MB_CHOICES = [1, 2, 4, 8]
_NUM_MB_CHOICES = [1, 2, 4, 8, 16, 24, 30, 32, 48, 64, 96, 128, 192, 256, 384, 512]
_NUM_CHUNKS_CHOICES = [1, 2, 4, 8, 16]

# Seq_len 离散选项 (跨 dashboard 共用)。覆盖 4k–2M 的完整训练范围：
#   - 4k:  DSV3 paper baseline
#   - 32k: 中等长 context（Llama-3 etc.）
#   - 128k: GPT-4 / Claude 长 context
#   - 1M / 2M: V4-Pro 极限长 context（CSA/HCA 压缩可达）
# 用 select_slider 让 long-tail 数值（1M/2M）放在固定 stop 上，避免连续 slider
# 在 4k–2M 跨度下分辨率不够（step=512 时 4096 stops 才到 2M）。
_SEQ_LEN_CHOICES = [
    4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576, 2097152
]


def _fmt_seq_len(s: int) -> str:
    """4096 → '4k'，1048576 → '1M'，2097152 → '2M'。给 select_slider 用。"""
    if s >= 1024 * 1024:
        return f"{s // (1024 * 1024)}M"
    if s >= 1024:
        return f"{s // 1024}k"
    return str(s)


def seq_len_select_slider(label: str, key: str, default: int = 4096):
    """统一的 seq_len select_slider。所有 dashboard tab 共用这个 helper，让
    选项保持一致（4k/8k/16k/32k/64k/128k/256k/512k/1M/2M）。"""
    import streamlit as st
    # 若 default 不在 choices 列表，找最近的
    if default not in _SEQ_LEN_CHOICES:
        default = min(_SEQ_LEN_CHOICES, key=lambda x: abs(x - default))
    return st.select_slider(
        label,
        options=_SEQ_LEN_CHOICES,
        value=default,
        format_func=_fmt_seq_len,
        key=key,
    )

# 预设的"model × cluster × strategy" 典型组合。选中后一键把所有 widget 推到
# 对应值（写 session_state + rerun）。key 必须跟 sidebar widget 的 _{suffix}
# 部分一致才能被 streamlit 视为 widget 初值。
#
# **单一真相源（M3-B 重构）**：预设由 `examples/*.yaml` 自动发现，跟 CLI
# `llmperf run -c <yaml>` 完全共用 schema。新加一个 (model × cluster)
# 组合只需要写一个 YAML 文件即可——之前要在 _PRESETS 里 hard-code 一份
# 容易跟 YAML 漂移、漏字段（hsdp_group_size / offload_activations 等）。
# 见 `_load_yaml_presets()` 和下面"YAML schema → sidebar key"映射表。
_PRESET_FREE = "（自由配置）"


def _yaml_strategy_to_sidebar(yaml_cfg: dict) -> dict:
    """把 `examples/*.yaml` 的 {model, cluster, strategy: {...}} 转成 sidebar
    widget 初值 dict（key 跟 `_widget_defaults` 的 `<suffix>` 部分一致）。

    映射表（YAML field → sidebar suffix）：
      model                       → model
      cluster                     → cluster
      strategy.attn_dp            → dp_data (paper mode) / dp_input (legacy)
      strategy.tp                 → tp
      strategy.pp                 → pp
      strategy.ep                 → ep
      strategy.zero_stage         → zero
      strategy.amp_dtype          → amp
      strategy.recompute          → rec_manual
      strategy.pp_schedule        → pp_sched_manual
      strategy.num_chunks         → nchunks_manual
      strategy.micro_batch        → mb
      strategy.num_microbatches   → nmb_manual
      strategy.seq_len            → seq
      strategy.offload_activations→ offload_manual
      strategy.hsdp_group_size    → hsdp_group_manual
      strategy.domino_ep          → domino_ep_manual          (D11 2026-05)
      strategy.domino_chunks      → domino_chunks_manual      (D11 2026-05)

    DP 模式自动推断：若 ep 存在且 attn_dp % ep == 0 → paper 风格 (dp_data=attn_dp/ep)；
    否则 legacy 风格 (dp_input=attn_dp)。
    """
    s = yaml_cfg.get("strategy", {})
    attn_dp = int(s.get("attn_dp", 1))
    ep = s.get("ep")
    if ep and int(ep) > 1 and attn_dp % int(ep) == 0:
        dp_mode = "dp_data × ep（paper 风格）"
        dp_data = attn_dp // int(ep)
    else:
        dp_mode = "dp 含 ep（legacy）"
        dp_data = attn_dp  # 留个值，避免下游 None
    return {
        "model": yaml_cfg["model"],
        "cluster": yaml_cfg["cluster"],
        "seq": int(s.get("seq_len", 4096)),
        "auto": False,
        "dp_mode": dp_mode,
        "dp_data": int(dp_data),
        "dp_input": attn_dp,
        "ep": int(ep) if ep else None,
        "tp": int(s.get("tp", 1)),
        "pp": int(s.get("pp", 1)),
        "mb": int(s.get("micro_batch", 1)),
        "nmb_manual": int(s.get("num_microbatches", 1)),
        "zero": int(s.get("zero_stage", 1)),
        "amp": s.get("amp_dtype", "bf16"),
        "rec_manual": s.get("recompute", "selective"),
        "pp_sched_manual": s.get("pp_schedule", "1f1b"),
        "nchunks_manual": int(s.get("num_chunks", 1)),
        "offload_manual": bool(s.get("offload_activations", False)),
        "hsdp_group_manual": s.get("hsdp_group_size"),
        # **D11 (2026-05)**: 见 docstring "MoE EP 优化字段" 部分
        "domino_ep_manual": bool(s.get("domino_ep", True)),
        "domino_chunks_manual": int(s.get("domino_chunks", 4)),
    }


def _yaml_preset_label(path, yaml_cfg: dict) -> str:
    """从 YAML 内容 + 文件名生成可读的预设名。

    格式：`{model} × {cluster}  (filename)`
    例：`DeepSeekV3 × Ascend_950DT_8192  (deepseekv3_atlas950_8192)`

    用 filename stem 保留来源信息，便于"这预设来自哪个 YAML？"快速定位。
    """
    from pathlib import Path as _P

    stem = _P(str(path)).stem
    model = yaml_cfg.get("model", "?")
    cluster = yaml_cfg.get("cluster", "?")
    return f"{model} × {cluster}  ({stem})"


def _load_yaml_presets() -> dict[str, dict]:
    """自动发现 `examples/*.yaml` 并构建 preset dict。

    搜索路径（优先级从高到低）：
      1. 项目根 `examples/`（包内）
      2. 环境变量 `LLMPERF_PRESETS_DIR` 指定的目录
      3. `~/.llmperf/presets/`（用户级，可选）

    解析失败的 YAML 跳过（不让一个坏文件污染整个 dashboard）。

    Cached（lru_cache）以避免每次 sidebar rerender 都扫盘。dashboard 会话期
    内只扫一次；要刷新加新 YAML 需要重启 streamlit。
    """
    import os
    from pathlib import Path as _P

    import yaml

    candidate_dirs: list[_P] = []
    # 1. 项目根（向上找 examples/）
    here = _P(__file__).resolve()
    for parent in [here.parent.parent.parent, *here.parents]:
        p = parent / "examples"
        if p.is_dir():
            candidate_dirs.append(p)
            break
    # 2. 环境变量
    env_dir = os.environ.get("LLMPERF_PRESETS_DIR")
    if env_dir and _P(env_dir).is_dir():
        candidate_dirs.append(_P(env_dir))
    # 3. 用户目录
    user_dir = _P.home() / ".llmperf" / "presets"
    if user_dir.is_dir():
        candidate_dirs.append(user_dir)

    presets: dict[str, dict] = {}
    for d in candidate_dirs:
        for yp in sorted(d.glob("*.yaml")):
            try:
                cfg = yaml.safe_load(yp.read_text(encoding="utf-8"))
                if not isinstance(cfg, dict) or "model" not in cfg or "cluster" not in cfg:
                    continue
                label = _yaml_preset_label(yp, cfg)
                presets[label] = _yaml_strategy_to_sidebar(cfg)
            except Exception:
                # 跳过坏 YAML（生产 dashboard 不应该崩，记日志即可）
                continue
    return presets


# 模块级 cache：第一次访问触发扫盘，之后直接返回（dashboard rerun 不重扫）
_PRESETS_CACHE: dict[str, dict] | None = None


def _get_presets() -> dict[str, dict]:
    """Lazy-cached YAML 预设。`@st.cache_data` 在 module top 无法用（没有
    streamlit context），所以手工 cache。"""
    global _PRESETS_CACHE
    if _PRESETS_CACHE is None:
        _PRESETS_CACHE = _load_yaml_presets()
    return _PRESETS_CACHE
# Legacy in-code presets — 已经全部迁移到 `examples/*.yaml`，这里仅留作
# 兜底（极端情况 examples 目录被删/打包时仍有几个能用的默认预设）。
# 新增组合**只动 examples/<name>.yaml，不要改这里**。
_LEGACY_PRESETS: dict[str, dict] = {
    # 极简兜底：保留一条 DSV3 paper 默认（其它都从 YAML 拿）
    "DeepSeekV3 论文配置 (H800×2048) [legacy]": {
        "model": "DeepSeekV3-BF16",
        "cluster": "NV_H800_IB_2048",
        "seq": 4096,
        "auto": False,
        "dp_mode": "dp_data × ep（paper 风格）",
        "dp_data": 2,
        "ep": 64,
        "tp": 1,
        "pp": 16,
        "mb": 1,
        "nmb_manual": 32,
        "zero": 1,
        "amp": "bf16",
        "rec_manual": "sublayer",
        "pp_sched_manual": "dualpipe_v",
        "nchunks_manual": 1,
    },
}


def _PRESETS_dict() -> dict[str, dict]:
    """Combined preset dict：优先 YAML（examples/），缺时 fallback 到 legacy。

    保留为 function 而非 module-level 常量，因为 YAML 扫盘需要做 lazy（dashboard
    冷启动 +50ms 不值，而且测试时不希望测 _PRESETS 形状）。
    """
    yaml_presets = _get_presets()
    if yaml_presets:
        # YAML 优先；legacy 仅在 YAML 为空时使用（避免重复 / 用户困惑）
        return yaml_presets
    return _LEGACY_PRESETS


# 向后兼容：旧代码可能 `from common import _PRESETS` 然后用 dict 操作。
# 用 module-level 属性 hook 让 _PRESETS 仍能 dict-style 访问，但每次返回最新值。
class _PresetsProxy:
    """Lazy dict 代理：访问 _PRESETS[key] / list(_PRESETS) 时才触发 YAML 扫盘。

    兼容老代码：
      `_PRESETS[name]`, `_PRESETS.keys()`, `name in _PRESETS`, `len(_PRESETS)`
    """
    def _get(self) -> dict[str, dict]:
        return _PRESETS_dict()

    def __getitem__(self, key):
        return self._get()[key]

    def __iter__(self):
        return iter(self._get())

    def __len__(self):
        return len(self._get())

    def __contains__(self, key):
        return key in self._get()

    def keys(self):
        return self._get().keys()

    def values(self):
        return self._get().values()

    def items(self):
        return self._get().items()


_PRESETS = _PresetsProxy()


def _closest_idx(choices: list, target) -> int:
    """Return index of the choice closest to `target`, or 0 if list empty.
    用 auto_pick 给出的实数值定位 selectbox 默认选项。"""
    if not choices:
        return 0
    try:
        return choices.index(target)
    except ValueError:
        return min(
            range(len(choices)),
            key=lambda i: abs(choices[i] - target),
        )


# ─── Apply-to-sidebar URL helper（新窗口打开仿真器）───────────────────────


def _build_apply_url(overrides: dict, target_tab: str = "tl") -> str:
    """编码 overrides 到 URL query string,用于"在新窗口打开仿真器"链接。

    overrides 是 widget key → value dict（同 __shared_pending_overrides__ 格式）。
    JSON 序列化后 url-encode 放 cfg 参数;target_tab 放 tab 参数。
    新窗口加载 app.py 时会读 query params 并写入 __shared_pending_overrides__
    与 __active_tab__,sidebar 自动 apply。

    **2026-05**: 默认 tab 从 "sim" 改 "tl" (Timeline) —— 用户从 Overview 表格选中
    一个 cluster row 点应用后, 更想直接看 GPU profiler 风格的 timeline 看哪个 op
    占主导, 而不是先看仿真器表格。 仿真器仍可直接在 sidebar 切。
    """
    import json
    import urllib.parse
    payload = json.dumps(overrides, separators=(",", ":"), ensure_ascii=False)
    qs = urllib.parse.urlencode({"tab": target_tab, "cfg": payload})
    return f"?{qs}"


def render_apply_link_button(
    overrides: dict,
    *,
    label: str = "⚡ 打开此 模型x集群",
    target_tab: str = "tl",
) -> None:
    """以 HTML <a target="_blank"> 渲染按钮风格的链接,在新窗口打开当前 app
    URL(带 cfg 与 tab query params),让 sidebar 自动 apply 配置 + 切到
    目标 tab。

    Streamlit 原生 st.link_button 不支持 target="_blank",所以用 HTML link +
    内联 CSS 模拟 primary button 样式(蓝底白字、撑满宽度、hover 加深)。

    **历次修法回顾 (修了 3 次仍只显示 emoji 不显示文字)**:
    - **第一修**: label 9字符 wrap → 缩到 5字符 + `min-height` 兜底 (无效)
    - **SS 修**: 拆 emoji + text 两个 `<span>` + flex `gap` (无效)
    - **ZZ 修 (2026-05-27, 此次)**: 根因 = `st.markdown(..., unsafe_allow_html=True)`
      用 markdown-it 解析 HTML, 中文 `<span>` 内容遇 emoji 后被 markdown 内联
      规则 (e.g. `*emphasis*` / `_italic_`) 错误吞掉。 改用 **`st.html()`**
      (Streamlit 1.32+, 直接渲染 raw HTML, **跳过 markdown 解析**)。 同时
      简化 HTML 结构 — emoji 跟文字写一起不 split, 用 `inline-block` 替 flex
      避免 child shrink 风险。
    """
    import streamlit as st
    url = _build_apply_url(overrides, target_tab=target_tab)
    # ZZ 修: 用 st.html (raw HTML, no markdown parsing) + 单一 <a> 元素
    # (不再拆 emoji/text span, 不再用 flex). emoji + 中文写一起浏览器自然渲染。
    html = (
        f'<a href="{url}" target="_blank" rel="noopener noreferrer" '
        f'style="display:inline-block;width:100%;box-sizing:border-box;'
        f'padding:0.6rem 0.5rem;background:#1565C0;color:#ffffff !important;'
        f'border-radius:8px;text-decoration:none !important;font-weight:600;'
        f'font-size:0.85rem;text-align:center;line-height:1.3;'
        f'min-height:2.6rem;white-space:nowrap;overflow:hidden;'
        f'text-overflow:ellipsis;'
        f'box-shadow:0 2px 6px rgba(21,101,192,0.25);'
        f'transition:background 0.15s ease;" '
        f'onmouseover="this.style.background=\'#0D47A1\'" '
        f'onmouseout="this.style.background=\'#1565C0\'">'
        f'{label}</a>'
    )
    # st.html 1.32+ 跳过 markdown; fallback 到 st.markdown 兼容老版本
    if hasattr(st, "html"):
        st.html(html)
    else:
        st.markdown(html, unsafe_allow_html=True)


def _render_sidebar_component_table(strategy, model=None) -> None:
    """Sidebar 用的精简 component 表（5 列：Component / Stage / TP / EP / DP）。

    跟主区的 render_component_table 同源，但去掉 SP / Replication 列让窄
    sidebar 也能完整显示。直接拼 HTML 表（不用 markdown 表格）避免在紧
    CSS 下跟上面标题挤一起。

    传 `model` 进来可以根据是否 MoE / 是否有 MTP 动态决定显示哪些行。
    不传则只显示 transformer body（Attn / Dense FFN / MoE）。

    attn_dp 等核心字段直接读；moe_dp / per-component *_tp 等较新字段用 getattr
    兜底：streamlit hot-reload 在 pydantic 加字段时偶尔抓不到新 schema，与其崩
    sidebar 不如优雅降级。
    """
    import streamlit as st

    # attn_dp 是 ParallelStrategy 必有字段（有默认值），直接读。
    attn_dp = strategy.attn_dp
    # Backwards-compat fallbacks for old ParallelStrategy without per-component DP
    moe_dp = getattr(
        strategy, "moe_dp",
        strategy.attn_dp // max(getattr(strategy, "moe_ep", 1), 1),
    )
    attn_tp = getattr(strategy, "attn_tp", strategy.tp)
    moe_tp = getattr(strategy, "moe_tp", strategy.tp)
    moe_ep_raw = getattr(strategy, "moe_ep", 1)
    moe_ep = moe_ep_raw if moe_ep_raw and moe_ep_raw > 1 else "—"
    moe_shared_tp = getattr(strategy, "moe_shared_tp", attn_tp)
    dense_ffn_tp = getattr(strategy, "dense_ffn_tp", strategy.tp)
    global_tp = strategy.tp
    pp = strategy.pp

    # is_moe 判定：优先用 model.is_moe，没传 model 时退化用 strategy.moe_ep > 1
    # 兜底（streamlit hot-reload 时可能拿到老 caller，model 为 None）
    is_moe = bool(model and getattr(model, "is_moe", False)) or (
        isinstance(moe_ep_raw, int) and moe_ep_raw > 1
    )
    has_mtp = bool(model and getattr(model, "mtp_modules", 0))
    tie_emb = bool(model and getattr(model, "tie_word_embeddings", False))

    stage_first = "0" if pp > 1 else "all"
    stage_last = f"{pp - 1}" if pp > 1 else "all"
    stage_all = "all"

    # Stage 信息标记 PP 边界放置：embed 只在 stage 0、lm_head + MTP 只在 stage pp-1。
    rows: list[tuple[str, str, str | int, str | int, int]] = [
        ("Attention", stage_all, attn_tp, "—", attn_dp),
    ]
    if is_moe:
        rows.append(("Dense FFN", stage_all, dense_ffn_tp, "—", attn_dp))
        rows.append(("MoE Routed", stage_all, moe_tp, moe_ep, moe_dp))
        rows.append(("MoE Shared", stage_all, moe_shared_tp, "—", moe_dp))
    else:
        rows.append(("FFN", stage_all, dense_ffn_tp, "—", attn_dp))
    # Embed / LM head：vocab-parallel 沿 global_tp 切（不是 attn_tp），DP=attn_dp
    rows.append(("Embed", stage_first, global_tp, "—", attn_dp))
    if not tie_emb:
        rows.append(("LM head", stage_last, global_tp, "—", attn_dp))
    if has_mtp:
        # MTP 在 DSV3 是 MoE 层（带独立 lm_head），只挂在最后 stage
        if is_moe:
            rows.append(("MTP", stage_last, moe_tp, moe_ep, moe_dp))
        else:
            rows.append(("MTP", stage_last, dense_ffn_tp, "—", attn_dp))
    # 直接拼 HTML 表，避开 markdown 表格在窄 sidebar + 紧 CSS 下容易跟标题挤
    # 在一起的问题。table 样式跟其它 selectbox 视觉风格对齐。
    td_style = "padding:3px 6px;border-top:1px solid #e6e9ef"
    rows_html = "".join(
        f"<tr>"
        f"<td style='{td_style}'>{n}</td>"
        f"<td style='{td_style};text-align:center;color:#666'>{stage}</td>"
        f"<td style='{td_style};text-align:right'>{tp}</td>"
        f"<td style='{td_style};text-align:right'>{ep}</td>"
        f"<td style='{td_style};text-align:right'>{dp}</td>"
        f"</tr>"
        for n, stage, tp, ep, dp in rows
    )
    st.markdown(
        "<div style='margin-top:0.6rem;margin-bottom:0.3rem;font-weight:600;"
        "font-size:0.85rem'>Per-component（实时派生）</div>"
        "<table style='width:100%;border-collapse:collapse;font-size:0.76rem'>"
        "<thead><tr style='background:#f0f2f6'>"
        "<th style='padding:3px 6px;text-align:left'>Component</th>"
        "<th style='padding:3px 6px;text-align:center'>Stage</th>"
        "<th style='padding:3px 6px;text-align:right'>TP</th>"
        "<th style='padding:3px 6px;text-align:right'>EP</th>"
        "<th style='padding:3px 6px;text-align:right'>DP</th>"
        "</tr></thead>"
        "<tbody>" + rows_html + "</tbody></table>",
        unsafe_allow_html=True,
    )


def render_shared_config_sidebar(
    key_prefix: str = "shared",
) -> tuple[str, str, "ParallelStrategy", str]:
    """Render the global model × cluster × strategy picker in the sidebar.

    Stores the result in session_state so timeline/simulator/memory tabs can
    read via get_shared_config(). Call this exactly once per page run from
    app.py, BEFORE building tabs.

    Returns (model_name, cluster_name, strategy, rationale).
    """
    import streamlit as st

    from llmperf.configs.cluster_configs import CLUSTER_REGISTRY
    from llmperf.configs.model_configs import MODEL_REGISTRY
    from llmperf.configs.parallel_configs import ParallelStrategy
    from llmperf.core.strategy_search import auto_pick

    # 消费 pending overrides（从 overview tab 的"应用到 sidebar"按钮过来）。
    # 必须在 widget 实例化前完成 —— 否则 streamlit 报"widget key 已实例化"。
    pending = st.session_state.pop("__shared_pending_overrides__", None)
    if pending:
        for _k, _v in pending.items():
            st.session_state[_k] = _v

    with st.sidebar:
        # 压紧 sidebar：减小 widget 之间的垂直 gap、缩小 label 字号 / 行高
        st.markdown(
            """
            <style>
            section[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
                gap: 0.25rem !important;
            }
            /* 干掉 sidebar 顶部的所有 padding：让"全局配置"标题顶到最上面 */
            section[data-testid="stSidebar"] > div,
            section[data-testid="stSidebar"] > div > div,
            section[data-testid="stSidebar"] [data-testid="stSidebarContent"] {
                padding-top: 0 !important;
                margin-top: 0 !important;
            }
            section[data-testid="stSidebar"] .block-container {
                padding-top: 0.5rem !important;
                padding-bottom: 1rem !important;
            }
            /* streamlit 1.30+ 把 logo / header 占位放在 [data-testid="stHeader"] */
            section[data-testid="stSidebar"] header,
            section[data-testid="stSidebar"] [data-testid="stHeader"] {
                display: none !important;
            }
            section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] {
                margin-bottom: 0 !important;
                padding-bottom: 0 !important;
                font-size: 0.78rem !important;
                line-height: 1.1 !important;
            }
            section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p,
            section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] div {
                margin: 0 !important;
            }
            section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
                margin-bottom: 0.15rem !important;
                font-size: 0.82rem !important;
                line-height: 1.2 !important;
            }
            section[data-testid="stSidebar"] [data-testid="stCaption"] {
                margin-top: 0 !important;
                margin-bottom: 0.2rem !important;
            }
            section[data-testid="stSidebar"] [data-baseweb="select"] > div {
                min-height: 32px !important;
            }
            section[data-testid="stSidebar"] table {
                font-size: 0.75rem !important;
                line-height: 1.2 !important;
            }
            section[data-testid="stSidebar"] table th,
            section[data-testid="stSidebar"] table td {
                padding: 2px 6px !important;
            }
            section[data-testid="stSidebar"] hr {
                margin: 0.4rem 0 !important;
            }
            </style>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("### 🌐 模型 x 集群 仿真配置")
        st.caption("Timeline / 仿真器 / 显存分解 共用此配置")

        # 预初始化 session_state 默认值（避开 "widget 用 index= 又被 Session
        # State API 写过" 的 streamlit 警告）。setdefault 保证只首次设置，
        # 用户后续手动改的值不会被覆盖。下面 widget 全部不传 index=，让
        # streamlit 只从 session_state 读初值。
        _model_default = list(MODEL_REGISTRY.keys())[
            model_default_index(list(MODEL_REGISTRY.keys()))
        ]
        _cluster_default = list(CLUSTER_REGISTRY.keys())[
            cluster_default_index(list(CLUSTER_REGISTRY.keys()))
        ]
        _widget_defaults = {
            f"{key_prefix}_model": _model_default,
            f"{key_prefix}_cluster": _cluster_default,
            f"{key_prefix}_seq": 4096,
            f"{key_prefix}_auto": False,
            f"{key_prefix}_dp_mode": "dp_data × ep（paper 风格）",
            f"{key_prefix}_dp_data": 2,
            f"{key_prefix}_dp_input": 8,
            f"{key_prefix}_ep": 64,
            f"{key_prefix}_tp": 1,
            f"{key_prefix}_pp": 16,
            f"{key_prefix}_mb": 1,
            f"{key_prefix}_nmb_manual": 32,
            f"{key_prefix}_zero": 1,                  # paper §3.5 用 ZeRO-1
            f"{key_prefix}_amp": "bf16",
            f"{key_prefix}_rec_manual": "sublayer",
            f"{key_prefix}_pp_sched_manual": "dualpipe_v",
            f"{key_prefix}_nchunks_manual": 1,
            # offload_activations (DeepSpeed / FSDP CPUOffload activations)：
            # 默认 False，跟 ParallelStrategy 默认对齐。Overview "应用到 sidebar"
            # 推 row 时如果策略带了 offload=True，会通过 pending overrides 写到
            # 这个 key，让 sidebar 下一 run widget 拿到，避免重算 OOM。
            f"{key_prefix}_offload_manual": False,
            # HSDP group_size（仅 zero=3 用）。None = 纯 FSDP；正整数 = HYBRID_SHARD
            # (group 内 FSDP + group 间 DDP)。同上由 apply 路径写入。
            f"{key_prefix}_hsdp_group_manual": None,
        }
        for _k, _v in _widget_defaults.items():
            st.session_state.setdefault(_k, _v)

        # ── 预设组合：选中后一键把整套 model × cluster × 策略推到目标值 ──
        # 默认选 DeepSeekV3 paper 配置（第一个预设），首次打开就有完整配置可用
        preset_names = list(_PRESETS.keys()) + [_PRESET_FREE]
        preset = st.selectbox(
            "配置预设", preset_names, index=0,
            key=f"{key_prefix}_preset",
            help="典型 model × cluster × 策略组合一键填好。",
        )
        # 检测预设变化：把所有目标 key 推进 session_state，然后 rerun 让
        # widgets 拿到新初值。用 `_preset_applied` 标记上次已应用过的预设
        # 避免重复触发。
        applied_key = f"{key_prefix}_preset_applied"
        if preset != _PRESET_FREE and st.session_state.get(applied_key) != preset:
            for k, v in _PRESETS[preset].items():
                st.session_state[f"{key_prefix}_{k}"] = v
            st.session_state[applied_key] = preset
            st.rerun()
        # 切回"自由配置"也记一下，让下次再选 preset 能再触发
        if preset == _PRESET_FREE:
            st.session_state.pop(applied_key, None)

        models = list(MODEL_REGISTRY.keys())
        clusters = list(CLUSTER_REGISTRY.keys())
        # 2026-05：模型 + 集群 上下排列（原来横向 2-column 在窄 sidebar 下文字被
        # 截断 "Deep..." / "Atlas_..."，纵向能完整显示）。
        model_name = st.selectbox(
            "模型", models, key=f"{key_prefix}_model",
        )
        cluster_name = st.selectbox(
            "集群", clusters, key=f"{key_prefix}_cluster",
        )
        # 2026-05：seq_len 滑块 + auto_pick checkbox 移到 YAML override（seq_len
        # 是 ParallelStrategy 字段，可在 YAML 直接改；auto_pick 整体路径删，
        # 强制 manual YAML（预设组合已通过 `配置预设` 一键填好）。
        # seq_len 取自 session_state（preset / YAML 写入后保留）；fallback 4096。
        seq_len = int(st.session_state.get(f"{key_prefix}_seq", 4096))

        model = MODEL_REGISTRY[model_name]
        cluster = CLUSTER_REGISTRY[cluster_name]

        # ── 模型切换检测：自动应用 model.paper_amp_dtype ──────────────
        # DeepSeekV3-Paper → fp8；DeepSeekV3-BF16 → bf16；V4-Pro-Paper → fp4 等。
        # 跟 preset apply 同 pattern：只在模型实际变化时 push，避免反复覆盖
        # 用户手动改的 amp_dtype。
        _model_applied_key = f"{key_prefix}_model_applied"
        if st.session_state.get(_model_applied_key) != model_name:
            _pap = getattr(model, "paper_amp_dtype", None)
            if _pap:
                st.session_state[f"{key_prefix}_amp"] = _pap
            st.session_state[_model_applied_key] = model_name
            # 不 rerun —— 当前帧的 amp widget 还没渲染，直接用新 session_state 值

        # 在模型选择行下方加小 caption 提示当前 paper 精度
        _pap = getattr(model, "paper_amp_dtype", None)
        if _pap:
            st.caption(
                f"📜 **{model_name}** 的 paper 精度 = `{_pap}`（amp_dtype 已自动设为此值）"
            )

        if True:
            # ── 手动 YAML 模式（2026-05 删除 auto_pick 分支：预设 + YAML 已能覆盖
            # 所有场景，auto_pick 的 widget 跟 YAML 双 source 经常 inconsistent）。
            # 留 `if True:` 缩进结构便于历史 diff 阅读；后续 cleanup 可去 if 平掉。
            # ── 手动模式：YAML 文本编辑器 ────────────────────────────────
            # 旧版 12+ 下拉框被 YAML 文本框替代。两点动机：
            # 1. 跟 `examples/*.yaml` 100% 同 schema → 用户可以直接复制粘贴
            # 2. 字段 explicit visible → 不会"漏配"（旧下拉漏 cp / num_chunks /
            #    moe_tp / moe_ep / attn_tp / moe_shared_tp 等非主要字段）
            # 解析失败时显示 inline 错误，保持上次成功的 strategy（避免一时
            # 写错让 dashboard 崩）。
            import yaml as _yaml

            _preset_active = preset != _PRESET_FREE
            with st.expander(
                "⚙ 手动并行/重计算/优化覆写（YAML 编辑）",
                expanded=not _preset_active,
            ):
                if _preset_active:
                    st.caption(
                        f"📌 当前 preset：**{preset}**  "
                        "（YAML 自动加载；改下方文本即偏离预设）"
                    )
                else:
                    st.caption(
                        "🆓 自由配置（新组合请尽量写成 `examples/<name>.yaml` 让 "
                        "sidebar 自动发现，避免漏字段 bug）"
                    )

                # ── 用当前 session_state 生成 YAML 初值 ───────────────
                # 兼容 paper / legacy 两种 dp 表示
                _ss = st.session_state
                _dp_mode = _ss.get(f"{key_prefix}_dp_mode", "dp_data × ep（paper 风格）")
                _ep_val = _ss.get(f"{key_prefix}_ep")
                if _dp_mode.startswith("dp_data"):
                    _attn_dp = int(_ss.get(f"{key_prefix}_dp_data", 16)) * int(_ep_val or 1)
                else:
                    _attn_dp = int(_ss.get(f"{key_prefix}_dp_input", 64))

                _yaml_default_dict: dict = {
                    "attn_dp": _attn_dp,
                    "tp": int(_ss.get(f"{key_prefix}_tp", 1)),
                    "pp": int(_ss.get(f"{key_prefix}_pp", 1)),
                    "ep": _ep_val if (_ep_val and getattr(model, "is_moe", False)) else None,
                    "sp": 1,
                    "zero_stage": int(_ss.get(f"{key_prefix}_zero", 1)),
                    "recompute": _ss.get(f"{key_prefix}_rec_manual", "sublayer"),
                    "amp_dtype": _ss.get(f"{key_prefix}_amp", "bf16"),
                    "pp_schedule": _ss.get(f"{key_prefix}_pp_sched_manual", "dualpipe_v"),
                    "num_chunks": int(_ss.get(f"{key_prefix}_nchunks_manual", 1)),
                    "micro_batch": int(_ss.get(f"{key_prefix}_mb", 1)),
                    "num_microbatches": int(_ss.get(f"{key_prefix}_nmb_manual", 32)),
                    "seq_len": int(seq_len),
                    "offload_activations": bool(_ss.get(f"{key_prefix}_offload_manual", False)),
                    "hsdp_group_size": _ss.get(f"{key_prefix}_hsdp_group_manual"),
                    # **D11 (2026-05)**: domino_ep/chunks 必须 round-trip
                    # 进 YAML 默认 + parse → sidebar widget keys, 否则覆盖丢失
                    "domino_ep": bool(_ss.get(f"{key_prefix}_domino_ep_manual", True)),
                    "domino_chunks": int(_ss.get(f"{key_prefix}_domino_chunks_manual", 4)),
                }
                # 2026-05：moe_imbalance 从单独 sidebar 滑块迁到 YAML 里。
                # ParallelStrategy 没这个字段，下面解析时单独剥离到 model_overrides。
                # 仅 MoE 模型注入，让非 MoE 模型 YAML 更干净。
                if getattr(model, "is_moe", False):
                    _yaml_default_dict["moe_imbalance"] = float(
                        _ss.get(
                            f"{key_prefix}_moe_imbalance",
                            getattr(model, "moe_imbalance", 0.20),
                        )
                    )
                # 删 None 值让 YAML 更干净（ParallelStrategy 默认会兜底）
                _yaml_default_clean = {
                    k: v for k, v in _yaml_default_dict.items()
                    if v is not None
                }
                _yaml_default_text = _yaml.safe_dump(
                    _yaml_default_clean, sort_keys=False, allow_unicode=True,
                )

                # **关键**：text_area 的 default 在 preset 切换时需要重置。
                # 用 hash(preset + key_prefix) 作为 widget key 的一部分，让
                # streamlit 在 preset 切换时给一个"新 widget"，重置 default。
                # 老 yaml_edit key 保留作 fallback。
                _yaml_widget_key = f"{key_prefix}_yaml_edit_{preset}"
                _yaml_reset_pending_key = f"{_yaml_widget_key}__reset_pending"
                # 如果当前 widget key 还没存过（preset 刚切，或第一次进入），
                # 用最新的 default 初始化
                if _yaml_widget_key not in _ss or _ss.pop(_yaml_reset_pending_key, False):
                    _ss[_yaml_widget_key] = _yaml_default_text

                _yaml_text = st.text_area(
                    "策略 YAML（schema 跟 examples/*.yaml 一致）",
                    height=360,
                    key=_yaml_widget_key,
                    help=(
                        "可填字段（全部 ParallelStrategy fields）：\n"
                        "  attn_dp / tp / pp / ep / sp\n"
                        "  attn_tp / moe_tp / moe_ep / moe_shared_tp / dense_ffn_tp\n"
                        "  zero_stage / hsdp_group_size\n"
                        "  recompute / amp_dtype\n"
                        "  pp_schedule / num_chunks\n"
                        "  micro_batch / num_microbatches / seq_len\n"
                        "  offload_activations\n"
                        "  domino_ep / domino_chunks   (D11 2026-05 MoE EP)\n"
                        "**模型属性覆写**（不属 ParallelStrategy 但 YAML 接受）：\n"
                        "  moe_imbalance (0.0–1.0；DSV3 默认 0.20)\n"
                        "改完离开焦点即生效（无需 Apply 按钮）。"
                    ),
                )

                _btn_col1, _btn_col2 = st.columns([1, 1])
                with _btn_col1:
                    if st.button("↻ 重置为预设", key=f"{key_prefix}_yaml_reset",
                                 use_container_width=True):
                        _ss[_yaml_reset_pending_key] = True
                        st.rerun()
                with _btn_col2:
                    if st.button("📋 复制示例 YAML", key=f"{key_prefix}_yaml_copy_hint",
                                 use_container_width=True,
                                 help="把当前 YAML 输出到下方 st.code，方便手工复制"):
                        st.code(_yaml_text, language="yaml")

            # ── expander 结束 ──
            # 解析 YAML 文本 → 构造 strategy。失败时落回 _yaml_default_clean。
            # **特殊处理**：YAML 里允许 `moe_imbalance` 字段（不是 ParallelStrategy
            # 字段而是 model attribute override），解析时剥离到 _yaml_model_overrides。
            _yaml_model_overrides: dict = {}
            try:
                _parsed = _yaml.safe_load(_yaml_text) or {}
                if not isinstance(_parsed, dict):
                    raise ValueError("YAML 顶层必须是 dict（k: v 形式）")
                # 剥离 model_overrides 字段（不属 ParallelStrategy schema）
                _MODEL_OVERRIDE_KEYS = {"moe_imbalance"}
                for _k in list(_parsed):
                    if _k in _MODEL_OVERRIDE_KEYS:
                        _yaml_model_overrides[_k] = _parsed.pop(_k)
                # 同步 sidebar session_state（让下次 reload YAML 时 default 用最新值）
                if "moe_imbalance" in _yaml_model_overrides:
                    _ss[f"{key_prefix}_moe_imbalance"] = float(
                        _yaml_model_overrides["moe_imbalance"]
                    )
                # 检查不允许的 key（剥离 override 后剩下的必须是 strategy 字段）
                _allowed = set(ParallelStrategy.model_fields.keys())
                _extra = set(_parsed) - _allowed
                if _extra:
                    raise ValueError(
                        f"未知字段 {sorted(_extra)}；可用字段见 text_area help"
                    )
                strategy = ParallelStrategy(**_parsed)
                # 解析成功后把 dp / tp / pp 等同步回 session_state widget keys，
                # 让 "应用到 sidebar" 的 overview/strategy 路径仍能正常 push override。
                _ss[f"{key_prefix}_tp"] = strategy.tp
                _ss[f"{key_prefix}_pp"] = strategy.pp
                _ss[f"{key_prefix}_ep"] = strategy.ep
                _ss[f"{key_prefix}_zero"] = strategy.zero_stage
                _ss[f"{key_prefix}_amp"] = strategy.amp_dtype
                _ss[f"{key_prefix}_rec_manual"] = strategy.recompute
                _ss[f"{key_prefix}_pp_sched_manual"] = strategy.pp_schedule
                _ss[f"{key_prefix}_nchunks_manual"] = strategy.num_chunks
                _ss[f"{key_prefix}_mb"] = strategy.micro_batch
                _ss[f"{key_prefix}_nmb_manual"] = strategy.num_microbatches
                _ss[f"{key_prefix}_offload_manual"] = strategy.offload_activations
                _ss[f"{key_prefix}_hsdp_group_manual"] = strategy.hsdp_group_size
                # **D11 (2026-05)**: domino_ep/chunks 写回 session_state, 让
                # _build_overrides_for_row / autopick 路径都能拿到最新值
                _ss[f"{key_prefix}_domino_ep_manual"] = strategy.domino_ep
                _ss[f"{key_prefix}_domino_chunks_manual"] = strategy.domino_chunks
                # 2026-05：seq_len 也写回 session_state（YAML 是新 source of truth，
                # 顶部 sidebar 不再单独提供 seq_len 滑块）
                _ss[f"{key_prefix}_seq"] = int(strategy.seq_len)
                if strategy.ep and (strategy.attn_dp % strategy.ep == 0):
                    _ss[f"{key_prefix}_dp_mode"] = "dp_data × ep（paper 风格）"
                    _ss[f"{key_prefix}_dp_data"] = strategy.attn_dp // strategy.ep
                else:
                    _ss[f"{key_prefix}_dp_mode"] = "dp 含 ep（legacy）"
                    _ss[f"{key_prefix}_dp_input"] = strategy.attn_dp
                rationale = (
                    f"manual YAML: attn_dp={strategy.attn_dp}×tp={strategy.tp}×pp={strategy.pp}"
                    + (f", ep={strategy.ep}" if strategy.ep else "")
                    + f", zero={strategy.zero_stage}, recompute={strategy.recompute}, "
                    f"schedule={strategy.pp_schedule}, m={strategy.num_microbatches}"
                    + (", offload=True" if strategy.offload_activations else "")
                    + (f", hsdp={strategy.hsdp_group_size}" if strategy.hsdp_group_size else "")
                )
            except Exception as e:
                with st.sidebar:
                    st.error(
                        f"❌ YAML 解析失败：{e}\n\n回落到上次有效配置。"
                    )
                # 兜底：用 default dict 构造（保证 dashboard 不崩）
                try:
                    strategy = ParallelStrategy(**_yaml_default_clean)
                except Exception:
                    strategy = ParallelStrategy(
                        attn_dp=1024, tp=1, pp=8, ep=64, sp=1,
                        zero_stage=2, recompute="sublayer", amp_dtype="bf16",
                        pp_schedule="dualpipe_v", num_chunks=1,
                        micro_batch=1, num_microbatches=32, seq_len=seq_len,
                    )
                rationale = f"fallback（YAML 错误：{e}）"

        # ─── 实时 component 表（按输入派生 attn_dp / moe_dp / 各组件 TP/EP）──
        # 传 model 进去让表知道是否 MoE / 是否有 MTP / 是否 tie embeddings。
        _render_sidebar_component_table(strategy, model=model)

        # 兜底读取（同上 hot-reload 风险）
        _attn_dp = getattr(strategy, "attn_dp", strategy.attn_dp)
        _moe_dp = getattr(
            strategy, "moe_dp",
            strategy.attn_dp // max(getattr(strategy, "moe_ep", 1), 1),
        )
        st.caption(
            f"**当前**：attn_dp={strategy.attn_dp} "
            f"(attn_dp={_attn_dp}, moe_dp={_moe_dp}) "
            f"× tp={strategy.tp} × pp={strategy.pp}"
            + (f" × ep{strategy.moe_ep}" if strategy.moe_ep > 1 else "")
            + f"  ·  {strategy.pp_schedule} · m={strategy.num_microbatches}"
            f" · recompute={strategy.recompute}"
        )

        # ─── Batch size 摘要（关键派生量）──────────────────────────────
        # 2026-05 新增：把 attn_mbs / moe_mbs / GAS / **GBS** 直接显示出来，
        # 替代原来要去 simulator/timeline tab 才能看到的隐含量。
        # GBS = attn_mbs × num_mb × attn_dp × GAS（attn / moe 两侧一致，详见
        # ParallelStrategy.gbs docstring）。
        _gas = strategy.grad_accum_steps
        _gbs = strategy.gbs
        _tokens_per_iter = _gbs * strategy.seq_len
        _moe_mbs = strategy.moe_mbs if strategy.moe_ep > 1 else None
        st.caption(
            f"**Batch**：attn_mbs={strategy.attn_mbs}"
            + (f" · moe_mbs={_moe_mbs}" if _moe_mbs else "")
            + f" · num_mb={strategy.num_microbatches}"
            + (f" · GAS={_gas}" if _gas > 1 else "")
            + f" · seq_len={strategy.seq_len}"
            + f" → **GBS={_gbs:,}** seqs/iter"
            + f"（**{_tokens_per_iter/1e6:.1f}M tokens/iter**）"
        )

        # ─── 模型属性运行时覆写 ─────────────────────────────────────
        # 2026-05：moe_imbalance 滑块迁到 YAML override（_yaml_model_overrides）。
        # 这里只把 YAML 解析出来的 dict 透传给 session_state，下游 tab 读
        # `get_shared_model_overrides()` 拿到。
        model_overrides: dict = dict(_yaml_model_overrides)

    # 写到 session_state for tab consumers
    st.session_state[_SHARED_MODEL_KEY] = model_name
    st.session_state[_SHARED_CLUSTER_KEY] = cluster_name
    st.session_state[_SHARED_STRATEGY_KEY] = strategy.model_dump()
    st.session_state[_SHARED_RATIONALE_KEY] = rationale
    st.session_state[_SHARED_MODEL_OVERRIDES_KEY] = model_overrides
    return model_name, cluster_name, strategy, rationale


def get_shared_config() -> (
    "tuple[str, str, ParallelStrategy, str] | None"
):
    """Return (model_name, cluster_name, strategy, rationale) from
    session_state, or None if the shared picker hasn't been rendered
    (e.g. standalone single-tab streamlit launch)."""
    import streamlit as st

    from llmperf.configs.parallel_configs import ParallelStrategy

    if _SHARED_MODEL_KEY not in st.session_state:
        return None
    return (
        st.session_state[_SHARED_MODEL_KEY],
        st.session_state[_SHARED_CLUSTER_KEY],
        ParallelStrategy(**st.session_state[_SHARED_STRATEGY_KEY]),
        st.session_state.get(_SHARED_RATIONALE_KEY, ""),
    )


def get_shared_model_overrides() -> dict:
    """Return sidebar 设置的 model 字段覆写 dict（如 {'moe_imbalance': 0.25}）。

    页面在 build cfg 给 run_simulation 时塞进 cfg["model_overrides"] 即可。
    sidebar 没启用时返回空 dict（向后兼容）。
    """
    import streamlit as st
    return dict(st.session_state.get(_SHARED_MODEL_OVERRIDES_KEY, {}))


def fmt_bytes(x: float) -> str:
    if x >= 1024**3:
        return f"{x/1024**3:.2f} GB"
    if x >= 1024**2:
        return f"{x/1024**2:.2f} MB"
    if x >= 1024:
        return f"{x/1024:.2f} KB"
    return f"{int(x)} B"


def fmt_time(s: float) -> str:
    if s >= 1:
        return f"{s:.3f} s"
    if s >= 1e-3:
        return f"{s*1e3:.3f} ms"
    return f"{s*1e6:.2f} µs"


def confidence_chip(level: str) -> str:
    color = COLORS.get(level, "#999")
    return f'<span style="background:{color};color:white;padding:2px 8px;border-radius:6px">{level}</span>'
