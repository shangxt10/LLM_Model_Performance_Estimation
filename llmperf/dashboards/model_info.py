"""Model information dashboard —— 显示当前选中模型的全部 config 字段。

跟 sidebar 全局配置联动：默认读 `get_shared_config()` 的 model_name，
fallback 到本地 selectbox（单独启动支持）。
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from llmperf.configs.model_configs import MODEL_REGISTRY, ModelConfig
from llmperf.dashboards.common import (
    fmt_bytes,
    get_shared_config,
    model_default_index,
)


def _format_value(v) -> str:
    """Stringify any field cell for table display."""
    if v is None:
        return "—"
    if isinstance(v, bool):
        return "✓" if v else "✗"
    if isinstance(v, list):
        if len(v) > 12:
            return f"[{v[0]}, {v[1]}, …, {v[-1]}] (len={len(v)})"
        return str(v)
    if isinstance(v, dict):
        return ", ".join(f"{k}={vv}" for k, vv in v.items())
    return str(v)


def _row(label: str, value, *, unit: str = "") -> dict:
    return {
        "字段": label,
        "值": _format_value(value) + (f" {unit}" if unit and value is not None else ""),
    }


def _param_count_estimate(m: ModelConfig) -> dict[str, float]:
    """Rough parameter count by component (cluster-total, before sharding)."""
    from llmperf.models.memory_model import (
        _attention_params,
        _count_moe_expert_in_range,
        _count_norm_in_range,
        _count_router_in_range,
        _dense_ffn_params,
    )

    L = m.num_layers
    d = m.hidden_size
    V = m.vocab_size

    attn_total = _attention_params(m) * L
    if m.is_moe:
        # MoE 模型：dense 层和 MoE 层分别算 FFN
        dense_ffn_total = sum(
            _dense_ffn_params(m) for i in range(L) if not m.is_layer_moe(i)
        )
        moe_expert_total = _count_moe_expert_in_range(m, 0, L)
        router_total = _count_router_in_range(m, 0, L)
    else:
        dense_ffn_total = _dense_ffn_params(m) * L
        moe_expert_total = 0
        router_total = 0
    norm_total = _count_norm_in_range(m, 0, L)
    embed_total = V * d
    lm_head_total = 0 if m.tie_word_embeddings else V * d

    return {
        "Attention (全 layers)": attn_total,
        "Dense FFN (非 MoE 层)": dense_ffn_total,
        "MoE expert (routed + shared)": moe_expert_total,
        "Router 矩阵": router_total,
        "RMSNorm gain (2/layer)": norm_total,
        "Token Embedding": embed_total,
        "LM head": lm_head_total,
    }


def render(key_prefix: str = "minfo") -> None:
    st.subheader("📘 模型信息")
    st.caption(
        "选中模型的完整 config 字段：维度、attention 类型、MoE / MLA / DSA 参数、"
        "参数量分解。改模型请到左侧 sidebar 全局配置。"
    )

    # 优先用 sidebar；fallback 到本地 selectbox（单独启动）
    shared = get_shared_config()
    if shared is not None:
        model_name = shared[0]
        st.caption(f"**使用 sidebar 全局配置** · model = `{model_name}`")
    else:
        models = list(MODEL_REGISTRY.keys())
        model_name = st.selectbox(
            "模型", models, index=model_default_index(models),
            key=f"{key_prefix}_model",
        )

    m = MODEL_REGISTRY[model_name]

    # ─── Header metrics ───
    n_dense = sum(1 for i in range(m.num_layers) if not m.is_layer_moe(i)) \
        if m.is_moe else m.num_layers
    n_moe = m.num_layers - n_dense if m.is_moe else 0
    cm1, cm2, cm3, cm4 = st.columns(4)
    cm1.metric("name", m.name)
    cm2.metric("attention", m.attn_type.upper())
    cm3.metric(
        "layers (dense / MoE)",
        f"{m.num_layers}",
        f"{n_dense} dense / {n_moe} MoE" if m.is_moe else "all dense",
    )
    cm4.metric("hidden_size", f"{m.hidden_size:,}", f"vocab={m.vocab_size:,}")

    # ─── 基础维度 ───
    st.markdown("**基础维度**")
    base_rows = [
        _row("name", m.name),
        _row("attn_type", m.attn_type),
        _row("hidden_size (d)", m.hidden_size),
        _row("num_layers (L)", m.num_layers),
        _row("num_attention_heads (h)", m.num_attention_heads),
        _row("num_kv_heads", m.num_kv_heads),
        _row("vocab_size (V)", f"{m.vocab_size:,}"),
        _row("max_seq_len", f"{m.max_seq_len:,}"),
        _row("ffn_hidden_size", f"{m.ffn_hidden_size:,}"),
        _row("normalization", m.normalization),
        _row("activation", m.activation),
        _row("tie_word_embeddings", m.tie_word_embeddings),
        _row("head_dim (effective)", m.head_dim),
    ]
    st.dataframe(pd.DataFrame(base_rows), hide_index=True, width="stretch")

    # ─── MLA-specific ───
    if m.attn_type in ("mla", "mla_dsa"):
        st.markdown("**MLA 参数（latent attention）**")
        mla_rows = [
            _row("q_lora_rank", m.q_lora_rank),
            _row("kv_lora_rank", m.kv_lora_rank),
            _row("qk_nope_head_dim", m.qk_nope_head_dim),
            _row("qk_rope_head_dim", m.qk_rope_head_dim),
            _row("v_head_dim", m.v_head_dim),
        ]
        st.dataframe(pd.DataFrame(mla_rows), hide_index=True, width="stretch")

    # ─── DSA-specific ───
    if m.attn_type == "mla_dsa" and m.dsa is not None:
        st.markdown("**DSA 参数（DeepSeek Sparse Attention，V3.2-Exp）**")
        dsa_rows = [
            _row("index_n_heads", m.dsa.index_n_heads),
            _row("index_head_dim", m.dsa.index_head_dim),
            _row("index_topk", m.dsa.index_topk),
        ]
        st.dataframe(pd.DataFrame(dsa_rows), hide_index=True, width="stretch")

    # ─── iRoPE-specific ───
    if m.attn_type == "irope" and m.attn_layer_pattern is not None:
        st.markdown("**iRoPE 参数**")
        irope_rows = [
            _row("attn_layer_pattern (len)", len(m.attn_layer_pattern)),
            _row("chunk_size", m.chunk_size),
        ]
        st.dataframe(pd.DataFrame(irope_rows), hide_index=True, width="stretch")

    # ─── MoE-specific ───
    if m.is_moe:
        st.markdown("**MoE 参数**")
        moe_rows = [
            _row("num_routed_experts", m.num_routed_experts),
            _row("num_shared_experts", m.num_shared_experts),
            _row("top_k", m.top_k),
            _row("moe_intermediate_size", f"{m.moe_intermediate_size:,}"),
            _row("capacity_factor", m.capacity_factor),
            _row("balancing_strategy", m.balancing_strategy),
        ]
        st.dataframe(pd.DataFrame(moe_rows), hide_index=True, width="stretch")
        # Per-layer MoE pattern visualization
        if m.is_moe_per_layer is not None:
            pattern_str = "".join("M" if x else "·" for x in m.is_moe_per_layer)
            st.caption(
                f"per-layer MoE pattern (len={m.num_layers})："
                f"`{pattern_str}`  （M = MoE 层，· = dense 层）"
            )

    # ─── MTP ───
    if m.mtp_modules:
        st.markdown("**MTP（Multi-Token Prediction）**")
        st.caption(
            f"`mtp_modules` = **{m.mtp_modules}**：在最后 PP stage 多挂 "
            f"{m.mtp_modules} 个 transformer block + 独立 lm_head（DSV3 §5）。"
        )

    # ─── FP8 ───
    if m.fp8_native or m.fp8_scaling_mode:
        st.markdown("**FP8 训练**")
        fp8_rows = [
            _row("fp8_native", m.fp8_native),
            _row("fp8_scaling_mode", m.fp8_scaling_mode),
        ]
        st.dataframe(pd.DataFrame(fp8_rows), hide_index=True, width="stretch")

    # ─── 参数量估算 ───
    st.markdown("**参数量估算（cluster total，不算 ZeRO/TP/PP 分片）**")
    params = _param_count_estimate(m)
    total_p = sum(params.values())
    # 加 active params（MoE 模型下 routed top_k 个 + shared + 其它非 MoE）
    if m.is_moe and m.top_k and m.num_routed_experts:
        routed_share = m.top_k / m.num_routed_experts
        # 粗估激活：routed expert × top_k/N + shared + 其它
        active_moe = (
            params["MoE expert (routed + shared)"] * routed_share
            if params["MoE expert (routed + shared)"] else 0
        )
        active_p = (
            params["Attention (全 layers)"]
            + params["Dense FFN (非 MoE 层)"]
            + active_moe
            + params["Router 矩阵"]
            + params["RMSNorm gain (2/layer)"]
            + params["Token Embedding"]
            + params["LM head"]
        )
    else:
        active_p = total_p

    pm1, pm2 = st.columns(2)
    pm1.metric("Total params", f"{total_p/1e9:.2f} B",
               help=f"= {total_p:,.0f}")
    pm2.metric(
        "Active params (per token)",
        f"{active_p/1e9:.2f} B",
        f"top_k={m.top_k}/{m.num_routed_experts}" if m.is_moe else "dense（= total）",
        help="MoE: top_k routed experts + shared + 其它；dense: 等于 total",
    )

    param_rows = [
        {
            "组件": k,
            "参数量": f"{v:,.0f}",
            "≈ B": f"{v/1e9:.3f} B" if v > 0 else "—",
            "占比": f"{v/total_p*100:.1f}%" if total_p > 0 and v > 0 else "—",
        }
        for k, v in params.items()
    ]
    st.dataframe(pd.DataFrame(param_rows), hide_index=True, width="stretch")

    # ─── 置信度 ───
    st.markdown("**字段置信度**")
    if m.confidence:
        conf_rows = [
            _row(k, v) for k, v in m.confidence.items()
        ]
        st.dataframe(pd.DataFrame(conf_rows), hide_index=True, width="stretch")
        st.caption(
            "`*` = 默认置信度，其它键覆盖具体字段。`low` 通常表示尚未公开的"
            "占位值（如 DeepSeekV4 placeholder）。"
        )


if __name__ == "__main__":
    st.set_page_config(page_title="模型信息", layout="wide")
    st.title("模型信息")
    render()
