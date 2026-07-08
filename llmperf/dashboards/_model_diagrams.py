"""模型模块算子调用图 DOT 生成器（被 model_decomposition.py 用）。

为每个模块（Embedding / Dense Layer / MoE Layer / LM head+MTP / Optimizer）
生成 fwd / bwd 两个方向的 Graphviz DOT 字符串。算子按"逻辑子模块"组成 cluster
（subgraph cluster_X），让用户一眼能看出 Attention / Router / Routed Experts /
Shared Expert / Combine 等几大块的边界。

节点类型（颜色编码，跟 op_class 一致的语义）：
- **激活** activation — 圆角椭圆 / 浅蓝（数据 tensor 流）
- **权重** weight — 虚线方框 / 浅灰（模型 parameters）
- **算子(matmul)** — 实线方框 / 浅绿（Tensor Core / FA）
- **算子(vector)** — 实线方框 / 浅黄（CUDA core / Vector unit）
- **算子(comm)** — 平行四边形 / 浅橘（集合通信）
- **梯度** gradient（仅 bwd）— 圆角椭圆 / 浅红（∂L/∂X 类）
- **权重梯度** weight_grad（仅 bwd）— 虚线方框 / 浅红
"""

from __future__ import annotations

# ─── DOT 节点样式 ─────────────────────────────────────────

_STYLE = {
    "activation":     'shape=ellipse style=filled fillcolor="#cfe2ff" color="#0d6efd"',
    "weight":         'shape=box style="dashed,filled" fillcolor="#f8f9fa" color="#6c757d" fontcolor="#495057"',
    "matmul":         'shape=box style="rounded,filled" fillcolor="#d1e7dd" color="#0f5132"',
    "vector":         'shape=box style="rounded,filled" fillcolor="#fff3cd" color="#664d03"',
    "comm":           'shape=parallelogram style=filled fillcolor="#f8d7da" color="#842029"',
    "act_grad":       'shape=ellipse style=filled fillcolor="#fff5f5" color="#dc3545"',
    "weight_grad":    'shape=box style="dashed,filled" fillcolor="#fff5f5" color="#dc3545" fontcolor="#842029"',
}

# 边样式
_EDGE_DATA = ''                                # 普通激活流
_EDGE_WEIGHT = 'style=dashed color="#6c757d"'  # 权重接入边
_EDGE_GRAD = 'color="#dc3545"'                 # 梯度流（bwd 用）


def _node(node_id: str, label: str, kind: str) -> str:
    style = _STYLE.get(kind, "")
    label_safe = label.replace('"', '\\"').replace("\n", "\\n")
    return f'  "{node_id}" [label="{label_safe}" {style}];'


def _edge(src: str, dst: str, style: str = "", label: str = "") -> str:
    attrs = [style]
    if label:
        attrs.append(f'label="{label}" fontsize=8 fontcolor="#6c757d"')
    attr_str = " ".join(a for a in attrs if a).strip()
    if attr_str:
        return f'  "{src}" -> "{dst}" [{attr_str}];'
    return f'  "{src}" -> "{dst}";'


def _cluster(cluster_id: str, label: str, color: str, body: list[str]) -> list[str]:
    """把一组 node 行包进 subgraph cluster_X，画出带 label 的虚线框。"""
    return (
        [
            f'  subgraph cluster_{cluster_id} {{',
            f'    label="{label}";',
            f'    labelloc="t";',
            f'    labeljust="l";',
            f'    style="rounded,dashed";',
            f'    color="{color}";',
            f'    fontcolor="{color}";',
            f'    fontsize=12;',
            f'    margin=14;',
            f'    penwidth=1.5;',
        ]
        + ["  " + line for line in body]
        + ["  }"]
    )


def _wrap_dot(name: str, body_lines: list[str]) -> str:
    header = [
        f"digraph {name} {{",
        '  rankdir=TB;',
        '  compound=true;',  # 允许 cluster 之间画边
        '  node [fontname="Inter, -apple-system, sans-serif" fontsize=10];',
        '  edge [fontname="Inter, -apple-system, sans-serif"];',
        '  graph [bgcolor="transparent" pad="0.3"];',
        '  ranksep=0.35;',
        '  nodesep=0.25;',
    ]
    return "\n".join(header + body_lines + ["}"])


# cluster 颜色配色（按子模块语义）
_C_LAYERNORM = "#6c757d"     # 灰：Norm / Residual
_C_ATTN = "#0d6efd"          # 蓝：Attention
_C_DENSE_FFN = "#fd7e14"     # 橙：Dense FFN
_C_MOE_ROUTER = "#6610f2"    # 紫：MoE Router
_C_ROUTED = "#198754"        # 绿：Routed Experts
_C_SHARED = "#6f42c1"        # 紫：Shared Expert
_C_COMBINE = "#20c997"       # 青：Combine
_C_LM_HEAD = "#dc3545"       # 红：LM head
_C_OPT = "#0dcaf0"           # 青蓝：Optimizer


# ─── Embedding ───────────────────────────────────────────


def _embedding_fwd() -> str:
    body = _cluster("embed", "🔤 Embedding Lookup", _C_LAYERNORM, [
        _node("ids", "token_ids\n[B, S]", "activation"),
        _node("W_emb", "W_emb\n[V, d]", "weight"),
        _node("op_emb", "embedding\n(查表)", "vector"),
        _node("h", "x\n[B, S, d]", "activation"),
    ])
    body += [
        _edge("ids", "op_emb"),
        _edge("W_emb", "op_emb", _EDGE_WEIGHT),
        _edge("op_emb", "h"),
    ]
    return _wrap_dot("embedding_fwd", body)


def _embedding_bwd() -> str:
    body = _cluster("embed_bwd", "🔤 Embedding Backward", _C_LAYERNORM, [
        _node("dh", "∂L/∂x\n[B, S, d]", "act_grad"),
        _node("op_emb_b", "embedding_bwd\n(scatter-add)", "vector"),
        _node("dW", "∂L/∂W_emb\n[V, d]", "weight_grad"),
    ])
    body += [
        _edge("dh", "op_emb_b", _EDGE_GRAD),
        _edge("op_emb_b", "dW", _EDGE_GRAD),
    ]
    return _wrap_dot("embedding_bwd", body)


# ─── MLA attention block 子图（dense / moe layer 共用） ──


def _mla_block_nodes() -> list[str]:
    """MLA 块的所有节点定义（不含边）。输入端期望外部已定义 xnorm 节点。"""
    return [
        # Q path
        _node("Wqa", "W_q_a\n[d, q_lora]", "weight"),
        _node("cq",  "c_q (gemm)\nd→q_lora", "matmul"),
        _node("qa",  "q_lora\n[B, S, q_lora]", "activation"),
        _node("qn",  "q_norm (rmsnorm)", "vector"),
        _node("qan", "q_lora_norm", "activation"),

        _node("Wqnope", "W_q_nope\n[q_lora, H·d_nope]", "weight"),
        _node("qnope_up", "q_nope_up (gemm)", "matmul"),
        _node("qnope_out", "Q^N\n[B, S, H·d_nope]", "activation"),

        _node("Wqrope", "W_q_rope\n[q_lora, H·d_rope]", "weight"),
        _node("qrope_up", "q_rope_up (gemm)", "matmul"),
        _node("qrope_out", "Q^R(pre)\n[B, S, H·d_rope]", "activation"),
        _node("rope", "rope\n(旋转)", "vector"),
        _node("qrope_rot", "Q^R\n(旋转后)", "activation"),

        # KV path
        _node("Wkva", "W_kv_a\n[d, kv_lora+d_rope]", "weight"),
        _node("ckv", "c_kv (gemm)", "matmul"),
        _node("kva", "kv_lora+K^R\n压缩", "activation"),
        _node("kvn", "kv_norm (rmsnorm)", "vector"),
        _node("kvan", "kv_lora_norm", "activation"),

        _node("Wkvb", "W_kv_b\n[kv_lora, H·(d_nope+d_v)]", "weight"),
        _node("kvup", "kv_up (gemm)", "matmul"),
        _node("kv", "K^N, V\n[B, S, H, ...]", "activation"),

        # FA core + out proj
        _node("fa", "mla_fa_core (mla_attn)\nFlashAttention", "matmul"),
        _node("ao", "attn_out\n[B, S, H·d_v]", "activation"),
        _node("Wo", "W_o\n[H·d_v, d]", "weight"),
        _node("oproj", "mla_out_proj (gemm)", "matmul"),
        _node("po", "proj_out\n[B, S, d]", "activation"),
    ]


def _mla_block_edges() -> list[str]:
    """MLA 块的所有 edges（顶层，cluster 外）。"""
    return [
        _edge("xnorm", "cq"),
        _edge("Wqa", "cq", _EDGE_WEIGHT),
        _edge("cq", "qa"),
        _edge("qa", "qn"),
        _edge("qn", "qan"),

        _edge("qan", "qnope_up"),
        _edge("Wqnope", "qnope_up", _EDGE_WEIGHT),
        _edge("qnope_up", "qnope_out"),

        _edge("qan", "qrope_up"),
        _edge("Wqrope", "qrope_up", _EDGE_WEIGHT),
        _edge("qrope_up", "qrope_out"),
        _edge("qrope_out", "rope"),
        _edge("rope", "qrope_rot"),

        _edge("xnorm", "ckv"),
        _edge("Wkva", "ckv", _EDGE_WEIGHT),
        _edge("ckv", "kva"),
        _edge("kva", "kvn"),
        _edge("kvn", "kvan"),
        _edge("kvan", "kvup"),
        _edge("Wkvb", "kvup", _EDGE_WEIGHT),
        _edge("kvup", "kv"),

        _edge("qnope_out", "fa"),
        _edge("qrope_rot", "fa"),
        _edge("kv", "fa"),
        _edge("fa", "ao"),
        _edge("ao", "oproj"),
        _edge("Wo", "oproj", _EDGE_WEIGHT),
        _edge("oproj", "po"),
    ]


# ─── Dense Layer ─────────────────────────────────────────


def _dense_layer_fwd() -> str:
    body = []

    # Cluster 1: Pre-Attention Norm
    body += _cluster("pre_attn", "① 前置 LayerNorm (Pre-Attn)", _C_LAYERNORM, [
        _node("x_in", "x (layer input)\n[B, S, d]", "activation"),
        _node("rms1", "rmsnorm1", "vector"),
        _node("xnorm", "x_norm\n[B, S, d]", "activation"),
    ])

    # Cluster 2: MLA Attention Block
    body += _cluster("mla", "② MLA Attention Block", _C_ATTN, _mla_block_nodes())

    # Cluster 3: Residual + Pre-FFN
    body += _cluster("residual1", "③ Residual + Pre-FFN Norm", _C_LAYERNORM, [
        _node("ra", "residual_attn (add)", "vector"),
        _node("h1", "h_attn\n[B, S, d]", "activation"),
        _node("rms2", "rmsnorm2", "vector"),
        _node("h1n", "h_attn_norm", "activation"),
    ])

    # Cluster 4: Dense FFN
    body += _cluster("dense_ffn", "④ Dense FFN", _C_DENSE_FFN, [
        _node("Wg", "W_gate\n[d, ffn]", "weight"),
        _node("fg", "ffn_gate (gemm)", "matmul"),
        _node("g", "gate\n[B, S, ffn]", "activation"),
        _node("Wu", "W_up\n[d, ffn]", "weight"),
        _node("fu", "ffn_up (gemm)", "matmul"),
        _node("u", "up\n[B, S, ffn]", "activation"),
        _node("fsw", "ffn_swiglu\nsilu(g)·u", "vector"),
        _node("sw", "swiglu_out\n[B, S, ffn]", "activation"),
        _node("Wd", "W_down\n[ffn, d]", "weight"),
        _node("fd", "ffn_down (gemm)", "matmul"),
        _node("ffno", "ffn_out\n[B, S, d]", "activation"),
    ])

    # Cluster 5: Residual
    body += _cluster("residual2", "⑤ Residual (post-FFN)", _C_LAYERNORM, [
        _node("rf", "residual_ffn (add)", "vector"),
        _node("h_out", "h_out (layer output)\n[B, S, d]", "activation"),
    ])

    # All edges
    body += [
        _edge("x_in", "rms1"),
        _edge("rms1", "xnorm"),
    ]
    body += _mla_block_edges()
    body += [
        _edge("po", "ra"),
        _edge("x_in", "ra"),  # residual 跳接
        _edge("ra", "h1"),
        _edge("h1", "rms2"),
        _edge("rms2", "h1n"),
        _edge("h1n", "fg"),
        _edge("Wg", "fg", _EDGE_WEIGHT),
        _edge("fg", "g"),
        _edge("h1n", "fu"),
        _edge("Wu", "fu", _EDGE_WEIGHT),
        _edge("fu", "u"),
        _edge("g", "fsw"),
        _edge("u", "fsw"),
        _edge("fsw", "sw"),
        _edge("sw", "fd"),
        _edge("Wd", "fd", _EDGE_WEIGHT),
        _edge("fd", "ffno"),
        _edge("ffno", "rf"),
        _edge("h1", "rf"),
        _edge("rf", "h_out"),
    ]
    return _wrap_dot("dense_layer_fwd", body)


# ─── MoE Layer ───────────────────────────────────────────


def _moe_layer_fwd() -> str:
    body = []

    body += _cluster("pre_attn", "① 前置 LayerNorm (Pre-Attn)", _C_LAYERNORM, [
        _node("x_in", "x (layer input)\n[B, S, d]", "activation"),
        _node("rms1", "rmsnorm1", "vector"),
        _node("xnorm", "x_norm\n[B, S, d]", "activation"),
    ])

    body += _cluster("mla", "② MLA Attention Block", _C_ATTN, _mla_block_nodes())

    body += _cluster("residual1", "③ Residual + Pre-FFN Norm", _C_LAYERNORM, [
        _node("ra", "residual_attn (add)", "vector"),
        _node("h1", "h_attn\n[B, S, d]", "activation"),
        _node("rms2", "rmsnorm2", "vector"),
        _node("h1n", "h_attn_norm", "activation"),
    ])

    body += _cluster("router", "④ MoE Router & Dispatch", _C_MOE_ROUTER, [
        _node("Wr", "W_router\n[d, E_routed]", "weight"),
        _node("rt", "moe_router\nsigmoid+bias+topk", "vector"),
        _node("gw", "gate_weights+idx\n[B, S, top_k]", "activation"),
        _node("disp", "moe_dispatch\n(gather)", "vector"),
        _node("x_disp", "x_dispatched\n[B·S·top_k, d]", "activation"),
        _node("a2a", "moe_a2a\n(alltoall)", "comm"),
        _node("x_exp", "x_on_expert_rank\n[tokens, d]", "activation"),
    ])

    body += _cluster("routed", "⑤ Routed Experts FFN (top_k=8 / rank)", _C_ROUTED, [
        _node("Wrg", "W_routed_gate\n[d, moe_inter]", "weight"),
        _node("rg", "moe_routed_expert_gate (gemm)", "matmul"),
        _node("Wru", "W_routed_up\n[d, moe_inter]", "weight"),
        _node("ru", "moe_routed_expert_up (gemm)", "matmul"),
        _node("rsw", "moe_routed_expert_swiglu", "vector"),
        _node("Wrd", "W_routed_down\n[moe_inter, d]", "weight"),
        _node("rd", "moe_routed_expert_down (gemm)", "matmul"),
        _node("r_out", "routed_out\n[tokens, d]", "activation"),
    ])

    body += _cluster("shared", "⑥ Shared Expert FFN (n_shared=1, 平行)", _C_SHARED, [
        _node("Wsg", "W_shared_gate\n[d, moe_inter]", "weight"),
        _node("sg", "moe_shared_gate (gemm)", "matmul"),
        _node("Wsu", "W_shared_up\n[d, moe_inter]", "weight"),
        _node("su", "moe_shared_up (gemm)", "matmul"),
        _node("ssw", "moe_shared_swiglu", "vector"),
        _node("Wsd", "W_shared_down\n[moe_inter, d]", "weight"),
        _node("sd", "moe_shared_down (gemm)", "matmul"),
        _node("s_out", "shared_out\n[B, S, d]", "activation"),
    ])

    body += _cluster("combine", "⑦ Combine (reverse a2a → scale → sum)", _C_COMBINE, [
        _node("a2ar", "moe_a2a_reverse\n(alltoall)", "comm"),
        _node("r_back", "routed_back\n[B·S·top_k, d]", "activation"),
        _node("rws", "routed_weight_scale\n× gate_weights", "vector"),
        _node("r_scaled", "routed_scaled\n[B·S·top_k, d]", "activation"),
        _node("comb", "moe_combine\nscatter-add top_k → 1", "vector"),
        _node("ffno", "ffn_out\n[B, S, d]", "activation"),
    ])

    body += _cluster("residual2", "⑧ Residual (post-FFN)", _C_LAYERNORM, [
        _node("rf", "residual_ffn (add)", "vector"),
        _node("h_out", "h_out (layer output)\n[B, S, d]", "activation"),
    ])

    # All edges
    body += [
        _edge("x_in", "rms1"),
        _edge("rms1", "xnorm"),
    ]
    body += _mla_block_edges()
    body += [
        _edge("po", "ra"),
        _edge("x_in", "ra"),
        _edge("ra", "h1"),
        _edge("h1", "rms2"),
        _edge("rms2", "h1n"),

        # Router
        _edge("h1n", "rt"),
        _edge("Wr", "rt", _EDGE_WEIGHT),
        _edge("rt", "gw"),
        _edge("h1n", "disp"),
        _edge("gw", "disp"),
        _edge("disp", "x_disp"),
        _edge("x_disp", "a2a"),
        _edge("a2a", "x_exp"),

        # Routed
        _edge("x_exp", "rg"),
        _edge("Wrg", "rg", _EDGE_WEIGHT),
        _edge("x_exp", "ru"),
        _edge("Wru", "ru", _EDGE_WEIGHT),
        _edge("rg", "rsw"),
        _edge("ru", "rsw"),
        _edge("rsw", "rd"),
        _edge("Wrd", "rd", _EDGE_WEIGHT),
        _edge("rd", "r_out"),

        # Shared (parallel branch from h1n)
        _edge("h1n", "sg"),
        _edge("Wsg", "sg", _EDGE_WEIGHT),
        _edge("h1n", "su"),
        _edge("Wsu", "su", _EDGE_WEIGHT),
        _edge("sg", "ssw"),
        _edge("su", "ssw"),
        _edge("ssw", "sd"),
        _edge("Wsd", "sd", _EDGE_WEIGHT),
        _edge("sd", "s_out"),

        # Combine
        _edge("r_out", "a2ar"),
        _edge("a2ar", "r_back"),
        _edge("r_back", "rws"),
        _edge("gw", "rws"),
        _edge("rws", "r_scaled"),
        _edge("r_scaled", "comb"),
        _edge("s_out", "comb"),
        _edge("comb", "ffno"),
        _edge("ffno", "rf"),
        _edge("h1", "rf"),
        _edge("rf", "h_out"),
    ]
    return _wrap_dot("moe_layer_fwd", body)


# ─── LM head + MTP ───────────────────────────────────────


def _lm_head_fwd() -> str:
    body = _cluster("lm_main", "🎯 LM Head (主路径)", _C_LM_HEAD, [
        _node("h_last", "h_last (last hidden)\n[B, S, d]", "activation"),
        _node("Wlm", "W_lm_head\n[d, V/tp]", "weight"),
        _node("lm", "lm_head (gemm)\nd → V/tp", "matmul"),
        _node("logits", "logits\n[B, S, V/tp]", "activation"),
        _node("labels", "labels\n[B, S]", "activation"),
        _node("ce", "ce_loss\nlog-softmax + NLL", "vector"),
        _node("loss", "loss (scalar)", "activation"),
    ])
    body += _cluster("lm_mtp", "🔮 MTP Head (Multi-Token Prediction)", _C_LM_HEAD, [
        _node("Wmtp", "W_mtp0_lm_head\n[d, V/tp]", "weight"),
        _node("mtp", "mtp0_lm_head (gemm)", "matmul"),
        _node("mtp_logits", "mtp_logits", "activation"),
        _node("mtp_labels", "labels_shifted\n[B, S]", "activation"),
        _node("mtp_ce", "mtp0_ce_loss", "vector"),
        _node("mtp_loss", "mtp_loss", "activation"),
    ])
    body += [
        _edge("h_last", "lm"),
        _edge("Wlm", "lm", _EDGE_WEIGHT),
        _edge("lm", "logits"),
        _edge("logits", "ce"),
        _edge("labels", "ce"),
        _edge("ce", "loss"),

        _edge("h_last", "mtp"),
        _edge("Wmtp", "mtp", _EDGE_WEIGHT),
        _edge("mtp", "mtp_logits"),
        _edge("mtp_logits", "mtp_ce"),
        _edge("mtp_labels", "mtp_ce"),
        _edge("mtp_ce", "mtp_loss"),
    ]
    return _wrap_dot("lm_head_fwd", body)


# ─── Optimizer ───────────────────────────────────────────


def _optimizer_fwd() -> str:
    body = _cluster("opt", "⚙️ AdamW Optimizer Step (per param)", _C_OPT, [
        _node("W", "权重 W (fp32 master)", "weight"),
        _node("dW", "梯度 ∂L/∂W", "weight_grad"),
        _node("m", "动量 m (Adam state)", "weight"),
        _node("v", "二阶动量 v", "weight"),
        _node("step", "optimizer_step\nAdamW 更新", "vector"),
        _node("W_new", "更新后的 W", "weight"),
    ])
    body += [
        _edge("W", "step", _EDGE_WEIGHT),
        _edge("dW", "step", _EDGE_GRAD),
        _edge("m", "step", _EDGE_WEIGHT),
        _edge("v", "step", _EDGE_WEIGHT),
        _edge("step", "W_new"),
    ]
    return _wrap_dot("optimizer_fwd", body)


# ─── BWD：通过反转 fwd 自动生成 ───────────────────────────


def _make_bwd_from_fwd(fwd_dot: str, module_label: str) -> str:
    """通过简单规则把 fwd DOT 转成 bwd DOT：
    - 激活节点：label 加 ∂L/∂ 前缀，颜色换 act_grad（红）
    - 权重节点：保留不变（bwd 需要 W 做 dx = dy·W^T）
    - 算子节点：label 加 (bwd) 后缀；gemm/lm_head/mla_attn/flash_attn 类拆出
      额外 ∂W 输出节点，标 weight_grad
    - 边：数据流反转 + 染红；权重接入边保留方向
    - cluster: label 加 "(bwd)"，保留分组结构

    依赖 _node / _edge / _cluster 的输出格式（不做完整 DOT parser）。
    """
    out_lines = [
        "digraph " + module_label + "_bwd {",
        '  rankdir=TB;',
        '  compound=true;',
        '  node [fontname="Inter, -apple-system, sans-serif" fontsize=10];',
        '  edge [fontname="Inter, -apple-system, sans-serif"];',
        '  graph [bgcolor="transparent" pad="0.3"];',
        '  ranksep=0.35;',
        '  nodesep=0.25;',
    ]

    # 找权重接入边：style=dashed + #6c757d 颜色
    weighted_ops: dict[str, str] = {}
    for line in fwd_dot.splitlines():
        if "->" in line and "style=dashed" in line and "#6c757d" in line:
            parts = line.strip().split('"')
            if len(parts) >= 4:
                weighted_ops[parts[3]] = parts[1]

    bwd_weight_grad_extras: list[str] = []
    in_cluster = False
    # cluster header label rewrite: subgraph cluster_X { label="..."; → 加 "(bwd)"
    for line in fwd_dot.splitlines():
        s = line.strip()
        # skip the digraph header (already written) and closing brace
        if s.startswith("digraph "):
            continue
        if s in ("}",):
            # 真正的 graph 末尾在最后才 emit
            continue
        # cluster header line: subgraph cluster_X {
        if s.startswith("subgraph cluster_") and s.endswith("{"):
            out_lines.append(line)
            in_cluster = True
            continue
        # cluster 内部 label="..."; 行：加 "(bwd)"
        if in_cluster and s.startswith('label="') and s.endswith('";'):
            label_text = s[len('label="'):-len('";')]
            out_lines.append(line.replace(s, f'label="{label_text} · 反向"'))
            continue
        # cluster 关闭
        if in_cluster and s == "}":
            out_lines.append(line)
            in_cluster = False
            continue
        # 跳过 DOT meta（rankdir 等）— 这些不会出现在 cluster 内，因此不会误删
        if not s.startswith('"') and "->" not in s:
            # 透传 cluster meta（labelloc / labeljust / style / color / fontsize 等）
            if in_cluster:
                out_lines.append(line)
            continue

        # 节点定义行
        if s.startswith('"') and "->" not in s:
            try:
                id_end = s.index('"', 1)
                node_id = s[1:id_end]
                # 通过 fillcolor 判 kind
                if 'fillcolor="#cfe2ff"' in s:
                    kind = "activation"
                elif 'fillcolor="#f8f9fa"' in s:
                    kind = "weight"
                elif 'fillcolor="#d1e7dd"' in s:
                    kind = "matmul"
                elif 'fillcolor="#fff3cd"' in s:
                    kind = "vector"
                elif 'fillcolor="#f8d7da"' in s:
                    kind = "comm"
                else:
                    kind = "activation"
                # 取 label
                label_start = s.find('label="')
                label = ""
                if label_start >= 0:
                    rest = s[label_start + 7:]
                    end = rest.find('"')
                    label = rest[:end].replace("\\n", "\n")

                if kind == "activation":
                    first_line = label.split("\n")[0]
                    new_label = "∂L/∂(" + first_line + ")"
                    if "\n" in label:
                        new_label += "\n" + label.split("\n", 1)[1]
                    out_lines.append("    " + _node(node_id, new_label, "act_grad").lstrip())
                elif kind == "weight":
                    out_lines.append("    " + _node(node_id, label, "weight").lstrip())
                elif kind in ("matmul", "vector", "comm"):
                    op_label = label
                    if "(gemm)" in op_label:
                        op_label = op_label.replace("(gemm)", "(gemm bwd)\nsplit: bwd_input + bwd_weight")
                    elif "(mla_attn)" in op_label:
                        op_label = op_label.replace("(mla_attn)", "(mla_attn bwd)")
                    elif "(alltoall)" in op_label:
                        op_label = op_label.replace("(alltoall)", "(alltoall bwd)")
                    else:
                        op_label = op_label + "\n(bwd)"
                    out_lines.append("    " + _node(node_id, op_label, kind).lstrip())
                    if node_id in weighted_ops:
                        w_id = weighted_ops[node_id]
                        dW_id = "d_" + w_id
                        dW_label = "∂L/∂(" + w_id + ")\n(weight grad)"
                        # 把 ∂W 节点放在当前 cluster 内（紧跟 op 后面）
                        bwd_weight_grad_extras.append(("    " + _node(dW_id, dW_label, "weight_grad").lstrip(), node_id))
            except (ValueError, IndexError):
                continue
            continue

        # 边
        if "->" in s:
            try:
                parts = s.split('"')
                if len(parts) < 4:
                    continue
                src = parts[1]
                dst = parts[3]
                is_weight = "style=dashed" in s and "#6c757d" in s
                if is_weight:
                    # 权重边保留方向：bwd 仍读 W 算 ∂L/∂x
                    out_lines.append(_edge(src, dst, _EDGE_WEIGHT))
                else:
                    # 数据流反转 + 染红
                    out_lines.append(_edge(dst, src, _EDGE_GRAD))
            except (ValueError, IndexError):
                continue

    # 把所有 ∂W 节点追加到末尾（在 graph closing 前）+ 边 op → dW
    for dW_line, op_id in bwd_weight_grad_extras:
        out_lines.append(dW_line)
        # 取节点 id（在 "..." 之间）
        try:
            dW_id = dW_line.strip().split('"')[1]
            out_lines.append(_edge(op_id, dW_id, _EDGE_GRAD))
        except (IndexError, ValueError):
            pass

    out_lines.append("}")
    return "\n".join(out_lines)


# ─── 顶层 API ────────────────────────────────────────────


def render_call_graph_dot(module_key: str, direction: str) -> str | None:
    """返回某模块某方向的 DOT 字符串，没有定义则返回 None。"""
    if direction == "fwd":
        if module_key == "embedding":
            return _embedding_fwd()
        if module_key == "dense_layer":
            return _dense_layer_fwd()
        if module_key == "moe_layer":
            return _moe_layer_fwd()
        if module_key == "lm_head_mtp":
            return _lm_head_fwd()
        if module_key == "optimizer":
            return _optimizer_fwd()
    elif direction == "bwd":
        if module_key == "embedding":
            return _embedding_bwd()
        if module_key == "dense_layer":
            return _make_bwd_from_fwd(_dense_layer_fwd(), "dense_layer")
        if module_key == "moe_layer":
            return _make_bwd_from_fwd(_moe_layer_fwd(), "moe_layer")
        if module_key == "lm_head_mtp":
            return _make_bwd_from_fwd(_lm_head_fwd(), "lm_head")
        if module_key == "optimizer":
            return None
    return None
