"""模型信息对比 dashboard —— 所有模型在一个页面里并排比规格 + 参数量。

设计跟 `cluster_info_compare.py` 对齐（同一种"多选 + N 张并排表格"风格）：
- `cluster_info_compare`：N 个 cluster 横向比规格
- `model_compare` (本模块)：N 个 model 横向比 architecture + 参数量

5 个核心表：
  1. 基础维度：hidden / layers / heads / vocab / max_seq / norm / activation
  2. Attention 配置：attn_type / num_kv_heads / MLA-rank / DSA / CSA-HCA 参数
  3. FFN / MoE：dense_ffn / num_routed/shared experts / top_k / expert_dim /
     balancing / capacity_factor / moe_imbalance
  4. 训练特性：mtp_modules / optimizer / expert_qat / indexer_qat /
     paper_amp_dtype / fp8_native
  5. 参数量分解：Attn / Dense FFN / MoE expert / Router / Norm / Embed / LM head
     + total + active (MoE)
"""

from __future__ import annotations

import streamlit as st

from llmperf.configs.model_configs import MODEL_REGISTRY, ModelConfig


def _fmt_int(n: int | float | None) -> str:
    """整数加千分位；None / 0 → '—'。"""
    if n is None:
        return "—"
    if isinstance(n, float) and n != int(n):
        return f"{n:,.2f}"
    return f"{int(n):,}"


def _fmt_params(n: float | int | None) -> str:
    """参数量 → B/M/K 字符串。"""
    if not n:
        return "—"
    if n >= 1e9:
        return f"{n/1e9:.2f} B"
    if n >= 1e6:
        return f"{n/1e6:.1f} M"
    if n >= 1e3:
        return f"{n/1e3:.1f} K"
    return f"{n:.0f}"


def _fmt_bool(v: bool | None) -> str:
    if v is None:
        return "—"
    return "✓" if v else "✗"


def _fmt_or_dash(v) -> str:
    return "—" if v is None else str(v)


def _count_params_by_component(m: ModelConfig) -> dict[str, float]:
    """按组件拆 cluster-total 参数量（未 shard）。"""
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
        dense_ffn_total = sum(
            _dense_ffn_params(m) for i in range(L) if not m.is_layer_moe(i)
        )
        moe_expert_total = _count_moe_expert_in_range(m, 0, L)
        router_total = _count_router_in_range(m, 0, L)
    else:
        dense_ffn_total = _dense_ffn_params(m) * L
        moe_expert_total = 0.0
        router_total = 0.0
    norm_total = _count_norm_in_range(m, 0, L)
    embed_total = V * d
    lm_head_total = 0 if m.tie_word_embeddings else V * d
    return {
        "Attn": attn_total,
        "Dense FFN": dense_ffn_total,
        "MoE expert": moe_expert_total,
        "Router": router_total,
        "Norm": norm_total,
        "Embed": embed_total,
        "LM head": lm_head_total,
    }


def render(key_prefix: str = "mcmp") -> None:
    st.subheader("📊 模型信息对比")
    st.caption(
        "把 registry 里所有模型的架构 + 参数量放进同一张表横向对比，"
        "用来 **快速选型** + **校对模型字段** + **了解不同 architecture (MHA/GQA/MLA/CSA-HCA) 的差异**。\n\n"
        "默认列出全部模型；上方多选框可缩到关心的子集。"
    )

    all_names = list(MODEL_REGISTRY.keys())
    selected = st.multiselect(
        f"模型（默认全选 {len(all_names)} 个）",
        all_names,
        default=all_names,
        key=f"{key_prefix}_subset",
        help="选择要对比的模型子集。空选 = 全选。",
    )
    if not selected:
        selected = all_names

    models = [(n, MODEL_REGISTRY[n]) for n in selected]

    # ─────────────────── 1. 基础维度 ───────────────────
    st.markdown("### 1️⃣ 基础维度")
    st.caption(
        "`hidden_size (d)` 决定所有 GEMM 的 K 维；`num_layers (L)` 决定 PP 切分粒度上限。"
        "`vocab_size (V)` 影响 embedding / lm_head 体积（V·d 通常占 5-15% 总参数）。"
        "`tie_word_embeddings=✓` 时 embed 跟 lm_head 共享权重，节省 V·d 参数。"
    )
    base_rows = []
    for n, m in models:
        base_rows.append({
            "模型": n,
            "attn_type": m.attn_type.upper(),
            "hidden d": _fmt_int(m.hidden_size),
            "layers L": _fmt_int(m.num_layers),
            "heads h": _fmt_int(m.num_attention_heads),
            "kv_heads": _fmt_or_dash(m.num_kv_heads),
            "head_dim": _fmt_int(m.head_dim),
            "vocab V": _fmt_int(m.vocab_size),
            "max_seq": _fmt_int(m.max_seq_len),
            "norm": m.normalization,
            "act": m.activation,
            "tie embed": _fmt_bool(m.tie_word_embeddings),
        })
    st.dataframe(base_rows, width="stretch", hide_index=True)

    # ─────────────────── 2. Attention 配置 ───────────────────
    st.markdown("### 2️⃣ Attention 配置")
    st.caption(
        "**MHA**: q_heads == kv_heads，KV cache 最大。"
        "**GQA**: kv_heads < q_heads，KV cache 缩 q/kv 倍。"
        "**MLA** (DSV3)：low-rank Q/KV projection，q_lora_rank/kv_lora_rank 是压缩维度，"
        "qk_nope/rope/v_head_dim 是 attention core 各分量。"
        "**MLA-DSA** (V3.2-Exp)：MLA + Lightning indexer 做 sparse top-k attn。"
        "**CSA-HCA** (V4)：交替 CSA (m=4 + indexer top-k) 跟 HCA (m'=128 dense MQA on compressed KV)，"
        "兼顾局部+全局的长 context attention。"
    )
    attn_rows = []
    for n, m in models:
        dsa = m.dsa
        csa = m.csa_hca
        attn_rows.append({
            "模型": n,
            "attn_type": m.attn_type.upper(),
            "q_lora": _fmt_or_dash(m.q_lora_rank),
            "kv_lora": _fmt_or_dash(m.kv_lora_rank),
            "qk_nope": _fmt_or_dash(m.qk_nope_head_dim),
            "qk_rope": _fmt_or_dash(m.qk_rope_head_dim),
            "v_dim": _fmt_or_dash(m.v_head_dim),
            "o_lora": _fmt_or_dash(m.o_lora_rank),
            "DSA topk": _fmt_or_dash(dsa.index_topk if dsa else None),
            "DSA idx_heads": _fmt_or_dash(dsa.index_n_heads if dsa else None),
            "CSA m": _fmt_or_dash(csa.csa_compress_m if csa else None),
            "HCA m'": _fmt_or_dash(csa.hca_compress_m if csa else None),
            "CSA topk": _fmt_or_dash(csa.index_topk if csa else None),
            "sliding_win": _fmt_or_dash(m.sliding_window),
        })
    st.dataframe(attn_rows, width="stretch", hide_index=True)

    # ─────────────────── 3. FFN / MoE ───────────────────
    st.markdown("### 3️⃣ FFN / MoE 配置")
    st.caption(
        "**dense FFN** 在每层都用 (非 MoE 模型) 或只在前几层用 (DSV3 前 3 层 dense)。"
        "**MoE** routed experts 按 top_k 路由 + 可选 shared experts (DSV3 1 shared)。"
        "**capacity_factor** 是路由强制上限，**moe_imbalance** 是观测的实际不均衡 "
        "(DSV3 noaux_tc < 0.20)。`eff = max(cap, 1+imb)` 放大 routed expert 算力 + a2a 字节。"
    )
    moe_rows = []
    for n, m in models:
        n_dense = sum(1 for i in range(m.num_layers) if not m.is_layer_moe(i)) \
            if m.is_moe else m.num_layers
        n_moe = m.num_layers - n_dense if m.is_moe else 0
        moe_rows.append({
            "模型": n,
            "is_moe": _fmt_bool(m.is_moe),
            "dense / MoE layers": f"{n_dense} / {n_moe}",
            "ffn_hidden": _fmt_int(m.ffn_hidden_size),
            "n_routed": _fmt_or_dash(m.num_routed_experts),
            "n_shared": _fmt_or_dash(m.num_shared_experts),
            "top_k": _fmt_or_dash(m.top_k),
            "expert_dim": _fmt_or_dash(m.moe_intermediate_size),
            "balancing": _fmt_or_dash(m.balancing_strategy),
            "cap_factor": _fmt_or_dash(m.capacity_factor),
            "moe_imbalance": f"{m.moe_imbalance:.2f}",
            "scale_factor": _fmt_or_dash(m.routed_scaling_factor),
        })
    st.dataframe(moe_rows, width="stretch", hide_index=True)

    # ─────────────────── 4. 训练特性 (MTP / optim / QAT / AMP) ───────────────────
    st.markdown("### 4️⃣ 训练特性")
    st.caption(
        "**MTP** (Multi-Token Prediction, DSV3 §5): mtp_modules 个额外 transformer head 在 lm_head 旁，"
        "训练时多步联合监督；最末 PP stage 持有，影响 stage 显存均衡。"
        "**optimizer**: adamw=8B/param state；muon ≈ 0 state；muon_hybrid (V4) ≈ 99% Muon + norm/bias 走 AdamW。"
        "**QAT dtype**: expert / indexer 在训练阶段 fake-quant 到 FP4/FP8 (DSV4 §3.5)。"
        "**paper_amp_dtype**: 论文报告的 AMP 模式 (mixed-precision)；fp8/fp4 表示主 GEMM 走低精度，attn/norm/lm_head 仍 BF16。"
    )
    train_rows = []
    for n, m in models:
        train_rows.append({
            "模型": n,
            "mtp_modules": _fmt_int(m.mtp_modules) if m.mtp_modules else "—",
            "optimizer": m.optimizer,
            "expert_QAT": _fmt_or_dash(m.expert_qat_dtype),
            "indexer_QAT": _fmt_or_dash(m.indexer_qat_dtype),
            "paper_amp": _fmt_or_dash(m.paper_amp_dtype),
            "fp8_native": _fmt_bool(m.fp8_native),
            "fp8_scaling": _fmt_or_dash(m.fp8_scaling_mode),
            "hc_mult": _fmt_or_dash(m.hc_mult),
            "hc_sinkhorn": _fmt_or_dash(m.hc_sinkhorn_iters),
        })
    st.dataframe(train_rows, width="stretch", hide_index=True)

    # ─────────────────── 5. 参数量分解 (cluster-total, 未 shard) ───────────────────
    st.markdown("### 5️⃣ 参数量分解 (cluster total，未 shard)")
    st.caption(
        "Cluster 总参数量按组件拆分（**所有 dies 加起来**，未除任何并行）。"
        "**MoE expert** 通常是 MoE 模型的大头 (DSV3 656B/671B = 97.8%)，决定 EP 切完后的 per-rank 显存。"
        "**Active params** = forward 一个 token 真正过的参数（routed experts 只过 top_k 个），"
        "用来算 6N MFU 跟 FLOPs/token 上限。"
    )
    from llmperf.models.memory_model import _count_active_params, _count_params
    param_rows = []
    for n, m in models:
        comp = _count_params_by_component(m)
        total = _count_params(m)
        active = _count_active_params(m)
        param_rows.append({
            "模型": n,
            "Attn": _fmt_params(comp["Attn"]),
            "Dense FFN": _fmt_params(comp["Dense FFN"]),
            "MoE expert": _fmt_params(comp["MoE expert"]),
            "Router": _fmt_params(comp["Router"]),
            "Norm": _fmt_params(comp["Norm"]),
            "Embed": _fmt_params(comp["Embed"]),
            "LM head": _fmt_params(comp["LM head"]),
            "**Total**": _fmt_params(total),
            "Active (MoE)": _fmt_params(active) if m.is_moe else "—",
            "Active / Total": (
                f"{active/total*100:.1f}%" if (m.is_moe and total > 0) else "—"
            ),
        })
    st.dataframe(param_rows, width="stretch", hide_index=True)

    # ─────────────────── 6. 字段置信度 ───────────────────
    st.markdown("### 6️⃣ 字段置信度（数据来源透明度）")
    st.caption(
        "每个模型的 `confidence` dict 标各字段录入置信度："
        "**high** = HF config / paper 直引，**medium** = 推算 / 公开 benchmark，"
        "**low** = 占位 / 待补全。`*` = 全字段默认值。"
    )
    conf_rows = []
    for n, m in models:
        conf = m.confidence or {}
        high_fields = [k for k, v in conf.items() if v == "high" and k != "*"]
        med_fields = [k for k, v in conf.items() if v == "medium" and k != "*"]
        low_fields = [k for k, v in conf.items() if v == "low" and k != "*"]
        default = conf.get("*", "medium")
        conf_rows.append({
            "模型": n,
            "默认 (*)": default,
            "high 字段": ", ".join(high_fields) or "—",
            "medium 字段": ", ".join(med_fields) or "—",
            "low 字段": ", ".join(low_fields) or "—",
        })
    st.dataframe(conf_rows, width="stretch", hide_index=True)


if __name__ == "__main__":
    render(key_prefix="mcmp")
