"""Operator-level performance model (M0 scope).

Implements the smooth-roofline model from doc/modeling/op_model.md §1.1:

    t_kernel = (t_flops^p + t_mem^p)^(1/p) / util(op, shape, hw) + t_launch

Includes a per-(op_class × hardware × dtype) util table seeded from
public benchmarks (FlashAttention-3 paper, Megatron perf, vendor whitepapers).

M0 supports the following op classes:
  - gemm             (Linear / QKV / FFN up/down)
  - flash_attn       (FlashAttention-2/3)
  - rmsnorm          (RMSNorm or LayerNorm)
  - swiglu           (SwiGLU activation, fused gate * silu(up))
  - embedding        (sparse lookup)
  - lm_head          (final projection [d → V])
  - optimizer        (AdamW step)
  - muon_optimizer   (Muon optimizer step, Newton-Schulz iterations — cube-bound)
  - add              (elementwise add，e.g. 残差 — pure vector)
  - mul              (elementwise mul，e.g. DSV3 logit scale — pure vector)
  - loss             (CE + log-softmax over vocab — pure vector)
  - rope             (RoPE 旋转 + sin/cos lookup — pure vector，可选 YARN scaling)
  - moe_combine      (MoE token combine: 加权 scatter-add 回原 token — vector)

Future milestones add: mla_attn, dsa, sliding_attn, moe routing, etc.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from llmperf.configs.cluster_configs import GPUSpec

OpClass = Literal[
    "gemm",
    "flash_attn",
    "mla_attn",
    "moe_router",
    "moe_alltoall_compute",
    "moe_combine",
    "rmsnorm",
    "swiglu",
    "embedding",
    "lm_head",
    "optimizer",
    "muon_optimizer",
    "add",
    "mul",
    "loss",
    "rope",
]
Dtype = Literal["fp4", "fp8", "bf16", "fp16", "fp32"]

# Bytes per element by dtype (master/optim states tracked separately).
# fp4 = 0.5 bytes/element (V4 QAT-trained MoE expert + indexer 用)
# 注：DTYPE_BYTES 是 float 因 fp4=0.5；caller 要 ceil 或保 float 算总和。
DTYPE_BYTES: dict[Dtype, float] = {"fp4": 0.5, "fp8": 1, "bf16": 2, "fp16": 2, "fp32": 4}

ROOFLINE_P = 4.0  # smoothness parameter; design §1.1 default


# ─────────────────── Op unit-type taxonomy (Ascend AIC/AIV) ───────────────────
#
# 按 Ascend "AI Core" 物理单元命名扩展成 4 类：
#
#   - **AIC** (AI Cube)    : 纯 cube 矩阵乘 kernel，无 vector 后处理
#   - **MIX_AIC**           : cube + vector 融合 kernel（matmul + epilogue
#                              softmax/sigmoid/scale/activation）
#   - **AIV** (AI Vector)  : 纯 vector 单 op kernel（无融合）
#   - **MIX_AIV**           : 多 vector op 融合 kernel（fused activation /
#                              fused reduction / fused optimizer step）
#
# 物理对应：
#   - AIC / MIX_AIC ⇒ 跑在 Tensor Core (NVIDIA) / Cube (Ascend) 单元
#                      peak_flops 用 `fp16_tflops` / `fp8_tflops` / `fp4_tflops`
#   - AIV / MIX_AIV ⇒ 跑在 CUDA core (NVIDIA) / Vector (Ascend) 单元
#                      peak_flops 用 `bf16_vector_tflops_effective` (BF16 internal)
#                      或 `fp32_tflops` (FP32 internal, see _VECTOR_FP32_INTERNAL)
#
# **归类规则**（user-specified）：
#   - cube 类 = AIC ∪ MIX_AIC          → peak_flops 走 cube 分支
#   - vector 类 = AIV ∪ MIX_AIV        → peak_flops 走 vector 分支
#
# **MIX 的具体含义**：现代 LLM kernel stack 中 "纯单 op kernel" 已经罕见——大部分
# 物理 kernel 都是融合的。所以 MIX 类别才是真实主流：
#
# **MIX_AIC 例子（融合 matmul + vector epilogue）**：
#   - **flash_attn / mla_attn**: QK^T (cube) + softmax (vector) + AV (cube) 融合
#     一个 warpgroup-specialized kernel (Hopper FA-3 / Ascend FlashAttention)。
#   - **moe_router**: Router Linear (cube, flops 99.98%) + sigmoid + topk (vector,
#     0.02%)。虽然 HF 实现把 Linear 单独 emit、sigmoid+topk 另一 kernel，但物理
#     性能上 cube 部分主导，归 MIX_AIC（按 user-specified 规则归 cube）。
#   - **muon_optimizer**: Newton-Schulz iter `X@X.T` (cube) + polynomial mul/add
#     (vector) 融合。
#   - **gemm with epilogue**: `lm_head` 通常带 bias+softmax_scale 融合（cuBLASLt
#     epilogue / Ascend FusedMatMul）；目前我们 emit lm_head 跟 ce_loss 分开，
#     所以 `lm_head` 标 AIC（纯 matmul），`loss` 标 MIX_AIV（softmax+log fused）。
#
# **MIX_AIV 例子（融合 vector）**：
#   - **rmsnorm**: pow2 + mean + rsqrt + scale 全 fused 一个 kernel。
#   - **swiglu**: silu(g) * u fused (HF / TE 实现都是单 kernel)。
#   - **rope**: sin/cos LUT + complex mul + apply 全 fused。
#   - **loss**: softmax + log + sub_onehot fused (HF cross_entropy_loss)。
#   - **embedding**: gather + cast (single kernel)。
#   - **optimizer (AdamW)**: m/v/master_w update 多步骤融合一个 kernel。
#   - **moe_combine**: weighted scatter-add (router_weight × expert_out 累加)
#     fused。
#
# **AIV 例子（纯单 op，无融合）**：
#   - **add / mul**: 单纯 elementwise，无融合（残差加 / scale）。
#   - **moe_alltoall_compute**: gather/scatter 拷贝，无 math。
#
# **AIC 例子（纯 matmul，无 epilogue）**：
#   - **gemm**: 标准 matmul（FFN gate/up/down, MLA c_q/c_kv/up_proj/out_proj）。
#   - **lm_head**: 大 matmul (hidden → vocab)，loss 单独 emit 到 MIX_AIV。
#
# ─────────────────── FP32-internal sub-classification ───────────────────
#
# 在 vector 类（AIV/MIX_AIV）里进一步区分**内部 compute dtype**：业界 BF16/FP8
# mixed precision training 中，几个 vector op 出于数值稳定性 **强制 upcast 到 FP32**：
#
#   - **RMSNorm**: HF `LlamaRMSNorm.forward`: `hidden_states.to(torch.float32)`。
#     PyTorch autocast 默认 fp32 forced set。
#   - **Cross-entropy loss**: softmax + log 在 FP32（autocast forced）。
#   - **Optimizer (AdamW)**: master + m/v moments 始终 FP32（DSV3 paper §3.3）。
#
# 其他 vector op (swiglu/rope/add/mul/embedding/moe_combine/moe_a2a) 真正 BF16 storage
# + BF16 compute。
#
# ─────────────────── storage vs compute dtype 分离 ───────────────────
#
# 关键 (mixed-precision training 核心)：unit_type 决定的是 **peak_flops** (compute throughput)，
# 不影响 **HBM IO bytes** (storage dtype)。IO bytes 由 `_amp_to_op_dtype` 决定，
# 在 BF16/FP8 AMP 下 vector op 都返回 "bf16" → b=2，跟 internal compute precision
# 无关。物理：BF16 activation 从 HBM 读到 register，register 里 cast 到 FP32 算（free），
# 算完 cast 回 BF16 写 HBM。HBM 流量看 storage 不看 register。

UnitType = Literal["AIC", "MIX_AIC", "AIV", "MIX_AIV"]

# Op class → physical unit type
_OP_UNIT_TYPE: dict[str, UnitType] = {
    # ── AIC: pure cube matmul, no vector epilogue
    "gemm": "AIC",
    "lm_head": "AIC",
    # ── MIX_AIC: cube + vector fused (matmul + softmax/sigmoid/etc.)
    "flash_attn": "MIX_AIC",
    "mla_attn": "MIX_AIC",
    "muon_optimizer": "MIX_AIC",
    "moe_router": "MIX_AIC",
    # ── AIV: pure single-op vector (no fusion)
    "add": "AIV",
    "mul": "AIV",
    "moe_alltoall_compute": "AIV",
    # ── MIX_AIV: fused multi-op vector kernel
    "rmsnorm": "MIX_AIV",
    "swiglu": "MIX_AIV",
    "rope": "MIX_AIV",
    "loss": "MIX_AIV",
    "embedding": "MIX_AIV",
    "optimizer": "MIX_AIV",
    "moe_combine": "MIX_AIV",
}

# Vector ops (AIV ∪ MIX_AIV) where **internal compute is FP32** even though
# storage stays BF16 (HF + PyTorch autocast forced upcast)
_VECTOR_FP32_INTERNAL: set[str] = {"rmsnorm", "loss", "optimizer"}


def op_unit_type(op_class: str) -> UnitType:
    """Return the physical unit type for `op_class`. Defaults to AIC (matmul)
    for unknown op_class to be safe (cube peak is higher → more conservative
    duration estimate)."""
    return _OP_UNIT_TYPE.get(op_class, "AIC")


def is_cube_class(op_class: str) -> bool:
    """True if op runs on Tensor Core / Cube (AIC or MIX_AIC).

    跟 user-specified 归类规则一致：MIX_AIC 归入 cube。
    """
    return op_unit_type(op_class) in ("AIC", "MIX_AIC")


def is_vector_class(op_class: str) -> bool:
    """True if op runs on CUDA core / Vector unit (AIV or MIX_AIV).

    跟 user-specified 归类规则一致：MIX_AIV 归入 vector。
    """
    return op_unit_type(op_class) in ("AIV", "MIX_AIV")


# ─────────────────────── AMP (mixed-precision) policy ───────────────────────
#
# 实际 FP8 训练 ≠ "所有 op 都跑 FP8"。DSV3 paper §3.3 明确：
#
#   "We adopt the FP8 framework for accelerating training. However, several
#    operators still require higher precision due to their sensitivity to
#    low-precision computations. We maintain the original precision (e.g.,
#    BF16 or FP32) for the following components: the **embedding module**,
#    the **output head**, **MoE gating modules**, **normalization operators**,
#    and **attention operators**."
#
# 所以 amp_dtype="fp8" 的语义是 **MIXED precision**：
#   - 主 GEMM (FFN gate/up/down, MLA c_q/c_kv/up/out, MoE expert gemms): FP8
#   - 反向 dgrad + wgrad GEMM: 也 FP8（paper 明示 fprop + dgrad + wgrad 全 FP8）
#   - Attention (flash_attn / mla_attn): **BF16**（softmax 数值稳定性）
#   - All RMSNorm: **BF16**
#   - LM head + embedding: **BF16**（output head 高敏感）
#   - MoE router (含 sigmoid + topk): **BF16**
#   - Vector ops (swiglu/rope/add/mul/loss/moe_combine/moe_dispatch): **BF16**
#   - Master weights / optimizer state: FP32（始终）
#
# 实测 end-to-end 加速比 ~1.4-1.6× over BF16（不是理论 2×），跟我们旧版本
# "所有 op 都 fp8" 报 MFU_bf16 ≈ 200% 不一致；新策略让 MFU_bf16 回到合理区间。
#
# DSV4 (arxiv 2603.02731) hybrid FP4：
#   - **Routed expert FFN GEMMs**: FP4 (MXFP4)
#   - 其他 GEMM (MLA / attn output / dense FFN): FP8
#   - Attention compute: FP8 (BF16 accumulator)
#   - 其他同 V3
# end-to-end +12.5% vs FP8 baseline（不是 2× FP4 理论）

# 在低精度模式下 (fp4/fp8)，强制保留 BF16 的 op 集合。
_HIGH_PREC_OPS_UNDER_AMP: set[OpClass] = {
    "flash_attn", "mla_attn",                     # attention 数值稳定性
    "rmsnorm",                                     # normalization
    "swiglu", "rope", "add", "mul",                # vector activation
    "embedding", "lm_head",                        # embed + output head
    "loss",                                        # CE + log-softmax
    "moe_router", "moe_combine",                   # MoE gating + combine
    "moe_alltoall_compute",                        # MoE dispatch (memory-bound vector)
    "optimizer", "muon_optimizer",                 # optimizer state always FP32
}


def _amp_to_op_dtype(
    op_class: str,
    amp_dtype: str,
    op_name_hint: str = "",
) -> str:
    """Translate AMP mode → per-op compute dtype (DSV3 §3.3 / V4 hybrid)。

    Args:
        op_class: op class (e.g. "gemm", "rmsnorm", "flash_attn").
        amp_dtype: 训练 AMP 模式 ("fp4" / "fp8" / "bf16" / "fp16" / "fp32").
        op_name_hint: op name (e.g. "L3/moe_routed_expert_gate_fwd") 用于 FP4 mode
            下区分 routed expert gemm (FP4) vs 其他 gemm (FP8)。

    Returns:
        实际计算精度。在 amp_dtype="fp8" 下大部分 op 返回 "bf16"，只有 main
        gemm 返回 "fp8"；在 amp_dtype="fp4" 下 routed expert gemm 返回 "fp4"，
        其他 gemm 返回 "fp8"，其余按 BF16；在 amp_dtype="bf16/fp16/fp32" 下
        所有 op 返回 amp_dtype（uniform）。

    Notes:
        - 跟旧版"所有 op 同 dtype"行为不向后兼容，但更符合实际 FP8 训练 framework
          (NVIDIA Transformer Engine / DeepSeek block_mxfp8)。
        - 单元测试如果 assert "所有 op 都 fp8" 需要更新。
    """
    if amp_dtype not in ("fp4", "fp8"):
        return amp_dtype  # bf16/fp16/fp32 全 uniform
    if op_class in _HIGH_PREC_OPS_UNDER_AMP:
        return "bf16"
    # 只剩 gemm 一类（其它在 high-prec set 里）
    if op_class == "gemm":
        if amp_dtype == "fp4":
            # V4 hybrid：只有 routed expert FFN gemm 走 FP4
            if "moe_routed" in op_name_hint:
                return "fp4"
            return "fp8"
        return "fp8"  # V3 默认全 gemm FP8
    return amp_dtype  # fallback


# ─────────────────────────── util_peak table ───────────────────────────
# Indexed by (op_class, gpu_type, dtype). Sourced from FA-3 paper, Megatron
# perf reports, NVIDIA whitepapers. confidence varies — see calibration design.
_UTIL_TABLE: dict[tuple[str, str, str], float] = {
    # ─── Hopper / Blackwell (user-revised to 0.70 across cube + FA) ───
    ("gemm", "H100_SXM5", "bf16"): 0.70,
    ("gemm", "H100_SXM5", "fp8"): 0.70,
    ("gemm", "H800_SXM5", "bf16"): 0.70,
    ("gemm", "H800_SXM5", "fp8"): 0.70,
    ("gemm", "H200_SXM5", "bf16"): 0.70,
    ("gemm", "H200_SXM5", "fp8"): 0.70,
    ("gemm", "B200", "bf16"): 0.70,
    ("gemm", "B200", "fp8"): 0.70,
    ("gemm", "B200", "fp4"): 0.70,
    # B300 (Blackwell Ultra) — same Hopper/Blackwell-family util as B200
    ("gemm", "B300", "bf16"): 0.70,
    ("gemm", "B300", "fp8"): 0.70,
    ("gemm", "B300", "fp4"): 0.70,
    ("flash_attn", "H100_SXM5", "bf16"): 0.70,
    ("flash_attn", "H100_SXM5", "fp8"): 0.70,
    ("flash_attn", "H800_SXM5", "bf16"): 0.70,
    ("flash_attn", "H800_SXM5", "fp8"): 0.70,
    ("flash_attn", "H200_SXM5", "bf16"): 0.70,
    ("flash_attn", "H200_SXM5", "fp8"): 0.70,
    ("flash_attn", "B200", "bf16"): 0.70,
    ("flash_attn", "B200", "fp8"): 0.70,
    ("flash_attn", "B300", "bf16"): 0.70,
    ("flash_attn", "B300", "fp8"): 0.70,
    ("flash_attn", "B300", "fp4"): 0.70,
    # MLA on Hopper / Blackwell — same as FA
    ("mla_attn", "H100_SXM5", "*"): 0.70,
    ("mla_attn", "H800_SXM5", "*"): 0.70,
    ("mla_attn", "H200_SXM5", "*"): 0.70,
    ("mla_attn", "B200", "*"): 0.70,
    ("mla_attn", "B300", "*"): 0.70,
    # ─── A100 (FA-2 era) ───
    ("gemm", "A100_SXM4_80G", "bf16"): 0.72,
    ("gemm", "A100_SXM4_80G", "fp16"): 0.72,
    ("flash_attn", "A100_SXM4_80G", "bf16"): 0.45,
    ("flash_attn", "A100_SXM4_80G", "fp16"): 0.45,
    ("mla_attn", "A100_SXM4_80G", "*"): 0.45,
    # ─── Ascend 950DT (user-given: cube 0.95, FA 0.85；fp4 同 ratio) ───
    ("gemm", "Ascend_950DT", "bf16"): 0.95,
    ("gemm", "Ascend_950DT", "fp16"): 0.95,
    ("gemm", "Ascend_950DT", "fp8"): 0.95,
    ("gemm", "Ascend_950DT", "fp4"): 0.95,
    ("flash_attn", "Ascend_950DT", "bf16"): 0.85,
    ("flash_attn", "Ascend_950DT", "fp16"): 0.85,
    ("flash_attn", "Ascend_950DT", "fp8"): 0.85,
    ("flash_attn", "Ascend_950DT", "fp4"): 0.85,
    ("mla_attn", "Ascend_950DT", "*"): 0.85,
    ("lm_head", "Ascend_950DT", "*"): 0.95,
    # ─── Ascend 950PR (与 950DT 同代际：cube 0.95, FA 0.85) ───
    # 同 950DT 一样镜像，因为 950PR 只是同代际的另一款 SKU（capacity 优先 HBM）
    ("gemm", "Ascend_950PR", "bf16"): 0.95,
    ("gemm", "Ascend_950PR", "fp16"): 0.95,
    ("gemm", "Ascend_950PR", "fp8"): 0.95,
    ("gemm", "Ascend_950PR", "fp4"): 0.95,
    ("flash_attn", "Ascend_950PR", "bf16"): 0.85,
    ("flash_attn", "Ascend_950PR", "fp16"): 0.85,
    ("flash_attn", "Ascend_950PR", "fp8"): 0.85,
    ("flash_attn", "Ascend_950PR", "fp4"): 0.85,
    ("mla_attn", "Ascend_950PR", "*"): 0.85,
    ("lm_head", "Ascend_950PR", "*"): 0.95,
    # ─── Ascend 960 (与 A5/950DT 代际一致：cube 0.95, FA 0.85) ───
    # user-confirmed: 算子 MFU 和带宽利用率指标都跟 950DT 同。fp4 因 960
    # 也有原生 fp4 硬件支持 → 同样按 cube 0.95 建模。
    ("gemm", "Ascend_960", "bf16"): 0.95,
    ("gemm", "Ascend_960", "fp16"): 0.95,
    ("gemm", "Ascend_960", "fp8"): 0.95,
    ("gemm", "Ascend_960", "fp4"): 0.95,
    ("flash_attn", "Ascend_960", "bf16"): 0.85,
    ("flash_attn", "Ascend_960", "fp16"): 0.85,
    ("flash_attn", "Ascend_960", "fp8"): 0.85,
    ("flash_attn", "Ascend_960", "fp4"): 0.85,
    ("mla_attn", "Ascend_960", "*"): 0.85,
    ("lm_head", "Ascend_960", "*"): 0.95,
    # Ascend 970DT: use the same realized kernel-util assumptions as the
    # existing Ascend DT line unless calibrated measurements override them.
    ("gemm", "Ascend_970DT", "bf16"): 0.95,
    ("gemm", "Ascend_970DT", "fp16"): 0.95,
    ("gemm", "Ascend_970DT", "fp8"): 0.95,
    ("gemm", "Ascend_970DT", "fp4"): 0.95,
    ("flash_attn", "Ascend_970DT", "bf16"): 0.85,
    ("flash_attn", "Ascend_970DT", "fp16"): 0.85,
    ("flash_attn", "Ascend_970DT", "fp8"): 0.85,
    ("flash_attn", "Ascend_970DT", "fp4"): 0.85,
    ("mla_attn", "Ascend_970DT", "*"): 0.85,
    ("lm_head", "Ascend_970DT", "*"): 0.95,
    # ─── HWJ690 (user-confirmed：算子利用率 copy 950DT 同代际) ───
    # cube 0.95, FA 0.85；FAG bwd 0.6（同 950DT/PR/960，见 fag_util）。
    ("gemm", "HWJ690", "bf16"): 0.95,
    ("gemm", "HWJ690", "fp16"): 0.95,
    ("gemm", "HWJ690", "fp8"): 0.95,
    ("gemm", "HWJ690", "fp4"): 0.95,
    ("flash_attn", "HWJ690", "bf16"): 0.85,
    ("flash_attn", "HWJ690", "fp16"): 0.85,
    ("flash_attn", "HWJ690", "fp8"): 0.85,
    ("flash_attn", "HWJ690", "fp4"): 0.85,
    ("mla_attn", "HWJ690", "*"): 0.85,
    ("lm_head", "HWJ690", "*"): 0.95,
    # ─── Ascend A3 (user-given: cube 0.85, FA 0.50) ───
    ("gemm", "Ascend_A3", "bf16"): 0.85,
    ("gemm", "Ascend_A3", "fp16"): 0.85,
    ("flash_attn", "Ascend_A3", "bf16"): 0.50,
    ("flash_attn", "Ascend_A3", "fp16"): 0.50,
    ("mla_attn", "Ascend_A3", "*"): 0.50,
    ("lm_head", "Ascend_A3", "*"): 0.85,
    # ─── Wildcards for other op classes ───
    ("moe_router", "*", "*"): 0.55,
    ("moe_alltoall_compute", "*", "*"): 0.50,
    ("rmsnorm", "*", "*"): 0.85,
    ("swiglu", "*", "*"): 0.85,
    ("embedding", "*", "*"): 0.40,
    ("lm_head", "*", "*"): 0.70,
    ("optimizer", "*", "*"): 0.75,
    # Muon: 主要是 X@X.T matmul，跑 Tensor Core (cube) → 跟 gemm 同档 0.70
    ("muon_optimizer", "*", "*"): 0.70,
    # 纯 elementwise / reduction：跑 vector core (CUDA core)，bandwidth-bound
    ("add", "*", "*"): 0.50,
    ("mul", "*", "*"): 0.50,
    ("loss", "*", "*"): 0.50,
    # RoPE 旋转：sin/cos lookup + complex mul/add，vector-bound
    ("rope", "*", "*"): 0.50,
    # MoE token combine: weighted scatter-add (Σ_i weight_i × expert_out[t,i])
    ("moe_combine", "*", "*"): 0.50,
}


def _lookup_util(op_class: str, gpu_type: str, dtype: str) -> float:
    for key in (
        (op_class, gpu_type, dtype),
        (op_class, gpu_type, "*"),
        (op_class, "*", dtype),
        (op_class, "*", "*"),
    ):
        if key in _UTIL_TABLE:
            return _UTIL_TABLE[key]
    return 0.5  # conservative default


def fag_util(gpu_type: str, dtype: str) -> float:
    """FAG (FlashAttention Gradient = FA / MLA backward kernel) realized util。

    经验观察：FA/MLA 的 bwd 比 fwd 难做高效——dQ/dK/dV 三套 gemm + softmax 反向
    需要在 token block 间 reduce（dS 累加），SRAM 复用比 fwd 差；加上 dropout
    mask / causal mask 反向也额外耗 SRAM。所以 bwd kernel 实测 util 通常**比
    fwd 低 ~10%**。

    **FP8 额外开销**：FP8 bwd 比 BF16 bwd 通常再落后 5-8%——dS 累加需要 FP32
    master accumulator (block-quant 反量化 + 重量化每个 K block)；softmax 反向
    在 FP8 上数值稳定性差，多数 kernel 实现退回 BF16 算后再 quantize。所以 FP8
    bwd kernel 实测 util 通常 5-8% 低于 BF16 bwd。

    口径：
    - **Ascend 950 (DT/PR) / Ascend 960 / HWJ690**:
        * BF16 / FP16 bwd: **0.60**（实测 60%，跟 paper 一致）
        * FP8 bwd: **0.55**（再扣 ~8%）
        * FP4 bwd: **0.50**（再多扣 ~10%，FP4 反量化更频繁）
    - 其他平台:
        * BF16 / FP16 bwd: `FA fwd util × 0.90`（标准 ~10% 落后）
        * FP8 bwd: `FA fwd util × 0.85`（额外 5%）
        * FP4 bwd: `FA fwd util × 0.80`

    用途：compute_graph.py 的 bwd 镜像逻辑用这个值给 flash_attn / mla_attn 的
    bwd event 重算 duration（不沿用 fwd × backward_factor 的旧公式）。
    """
    fa_fwd = _lookup_util("flash_attn", gpu_type, dtype)
    is_ascend_bwd_slow = (
        gpu_type.startswith("Ascend_950")
        or gpu_type.startswith("Ascend_960")
        or gpu_type.startswith("Ascend_970")
        or gpu_type == "HWJ690"
    )
    if is_ascend_bwd_slow:
        if dtype == "fp4":
            return 0.50
        if dtype == "fp8":
            return 0.55
        return 0.60  # bf16 / fp16
    # 通用：基于 fwd util 折扣，FP8/FP4 额外打折
    if dtype == "fp4":
        return fa_fwd * 0.80
    if dtype == "fp8":
        return fa_fwd * 0.85
    return fa_fwd * 0.90  # bf16 / fp16


# ─────────────────── shape-aware util / latency floor (B1+B2) ──────────────
# Tile/wave quantization 经验档位（B1）：真实 tensor core / FA 在小 M/N/K 或
# 短 seq 下 tile 不饱和、wave quantization 让 util 跌 10-30%。OpEstimate.util
# 保留 _lookup_util 查表原值；shape 修正只用于 duration 计算。
# **初值是物理经验，待实测标定**（plan top 方案 ②）。
_CUBE_SHAPE_UTIL_FACTORS: list[tuple[int, float]] = [
    # (主维度阈值, util 乘数)；按 list 顺序首个 dim < threshold 命中
    (256, 0.75),    # M < 256：深度 tile 不饱和
    (1024, 0.90),   # 256 ≤ M < 1024：部分 wave 量化
    # M ≥ 1024：完全饱和 (factor 1.0)
]
_FA_SHAPE_UTIL_FACTORS: list[tuple[int, float]] = [
    (1024, 0.85),   # seq < 1024：FA inner-loop 短，tile 不饱和
    (4096, 0.95),   # 1024 ≤ seq < 4096：接近饱和
    # seq ≥ 4096：饱和 (factor 1.0)
]


def _shape_util_factor(op_class: str, shape: dict | None) -> float:
    """tile/wave quantization 经验修正系数（B1）。

    cube 类（gemm/lm_head）按 GEMM 主维度（M 或 B·S）；FA 类按 seq_len；
    其它 op 与 shape 无关 → 1.0。
    """
    if shape is None:
        return 1.0
    if op_class in ("gemm", "lm_head"):
        m = shape.get("M") or shape.get("BS")
        if m is None and "B" in shape and "S" in shape:
            m = shape["B"] * shape["S"]
        if m is None:
            return 1.0
        for thr, fac in _CUBE_SHAPE_UTIL_FACTORS:
            if m < thr:
                return fac
        return 1.0
    if op_class in ("flash_attn", "mla_attn"):
        s = shape.get("S") or shape.get("q_seq") or shape.get("kv_seq")
        if s is None:
            return 1.0
        for thr, fac in _FA_SHAPE_UTIL_FACTORS:
            if s < thr:
                return fac
        return 1.0
    return 1.0


# Per op_class GPU-side kernel 最小执行时间（B2）：短 seq FA / 小 GEMM 在真实
# 硬件 latency-bound，roofline `(t_flops^p+t_mem^p)^(1/p)` 会低估。floor 区别于
# host-side `t_launch`（已系统级聚合）。**经验值，~µs 量级，待实测标定**。
_OP_LATENCY_FLOOR_S: dict[str, float] = {
    "gemm": 5e-6,
    "lm_head": 5e-6,
    "flash_attn": 5e-6,
    "mla_attn": 5e-6,
    "muon_optimizer": 5e-6,
    "moe_router": 3e-6,
    "rmsnorm": 2e-6,
    "swiglu": 2e-6,
    "rope": 2e-6,
    "embedding": 2e-6,
    "loss": 3e-6,
    "optimizer": 3e-6,
    "moe_combine": 3e-6,
    "moe_alltoall_compute": 3e-6,
    "add": 2e-6,
    "mul": 2e-6,
}


def _op_latency_floor(op_class: str) -> float:
    """Per op_class GPU-side kernel 最小执行时间（B2）。默认 3µs。"""
    return _OP_LATENCY_FLOOR_S.get(op_class, 3e-6)


# ─────────────────────────── data structures ───────────────────────────


@dataclass
class OpEstimate:
    """Per-op estimate. Time is in seconds.

    mem_bytes 是 read + write 总传输量（跟 MBU 计算口径一致，便于跟实测
    profiler 'bytes_moved' 字段对账）。mem_read_bytes / mem_write_bytes 是
    分量，roofline 内部用 `t_mem = max(R, W) / BW` 算（HBM 控制器 R/W 双工，
    瓶颈是较慢的那个方向）。

    shape: 算子实际跑的形状字典（M/N/K for gemm, B/H/S/d_h for FA, ...），
    给 dashboard hover 用；编程不依赖它。
    """

    op_class: OpClass
    flops: float
    mem_bytes: float                 # = mem_read_bytes + mem_write_bytes
    duration: float
    util: float
    dtype: Dtype
    # 分量字段（新增，下游 metrics/dashboard 可选用）
    mem_read_bytes: float = 0.0
    mem_write_bytes: float = 0.0
    # Shape dict for hover-friendly display (e.g., {"M": 4096, "N": 1536, "K": 7168}).
    # 编程不依赖此字段（None 时 dashboard 显示 "shape=?"），仅 UX 用途。
    shape: dict | None = None


# ─────────────────────────────── model ─────────────────────────────────


class OpModel:
    """Stateless analytical estimator. Caches util lookups for speed."""

    def __init__(self, gpu_spec: GPUSpec, gpu_type: str) -> None:
        self.gpu = gpu_spec
        self.gpu_type = gpu_type

    # ─── peak performance lookups ───
    def peak_flops(self, dtype: Dtype, op_class: str = "gemm") -> float:
        """Per-die peak FLOPS for `op_class` running in `dtype`.

        按 op 的 **unit type** (AIC/MIX_AIC/AIV/MIX_AIV) 路由到不同的物理单元
        throughput（详见模块顶部 `_OP_UNIT_TYPE` 分类）：

          - **AIC / MIX_AIC** (cube path, gemm/lm_head/flash_attn/mla_attn/
            muon_optimizer/moe_router): Tensor Core / Ascend Cube peak。
            按 dtype 选 `fp16_tflops` (BF16) / `fp8_tflops` / `fp4_tflops`。

          - **AIV / MIX_AIV with FP32 internal** (rmsnorm/loss/optimizer):
            Vector unit FP32 throughput（HF + autocast forced upcast）。
            用 `fp32_tflops`，跟外层 dtype 无关。

          - **AIV / MIX_AIV with BF16 internal** (swiglu/rope/embedding/add/mul/
            moe_combine/moe_a2a): Vector unit BF16 packed math。
            用 `bf16_vector_tflops_effective` (≈ 2× fp32_tflops)。

        **注**：storage dtype（决定 IO bytes）跟这里的 compute peak 是 decoupled
        的。peak_flops 只影响 `t_flops = flops / peak`，不影响 `t_mem = bytes / BW`。
        详见模块顶部 "storage vs compute dtype 分离" 注释。

        Args:
            dtype: requested compute dtype ("fp4" / "fp8" / "bf16" / "fp16" / "fp32")
            op_class: op class（决定 unit type → cube path 还是 vector path）。
                默认 "gemm" 兼容旧 caller（peak_flops(dtype) 调法）。
        """
        spec = self.gpu

        # Cube path: AIC ∪ MIX_AIC
        if is_cube_class(op_class):
            if dtype == "fp4" and spec.fp4_tflops is not None:
                return spec.fp4_tflops * 1e12
            if dtype == "fp8" and spec.fp8_tflops is not None:
                return spec.fp8_tflops * 1e12
            if dtype == "fp32":
                # 极少数：muon NS iters dtype="fp32"，但实际仍跑 cube BF16
                # accumulator → 用 fp16_tflops (cube) 比 fp32_tflops (vector) 合理
                return spec.fp16_tflops * 1e12
            # bf16 / fp16 fallback
            return spec.fp16_tflops * 1e12

        # Vector path: AIV ∪ MIX_AIV
        # 进一步看 internal compute dtype
        if op_class in _VECTOR_FP32_INTERNAL:
            # rmsnorm/loss/optimizer 内部 upcast 到 FP32，dtype 无关
            return spec.fp32_tflops * 1e12

        # Other vector ops: BF16 internal
        if dtype == "fp32":
            return spec.fp32_tflops * 1e12
        return spec.bf16_vector_tflops_effective * 1e12

    @property
    def peak_bw(self) -> float:
        return self.gpu.memory_bandwidth

    @property
    def t_launch(self) -> float:
        return self.gpu.launch_overhead

    # ─── core roofline ───
    def _roofline(
        self,
        op_class: OpClass,
        flops: float,
        mem_read: float,
        mem_write: float,
        dtype: Dtype,
        util_override: float | None = None,
        shape: dict | None = None,
    ) -> OpEstimate:
        """Smooth roofline with **R/W split memory term**：
            t_mem = max(t_read, t_write)                    # HBM 双工
            t_kernel = (t_flops^p + t_mem^p)^(1/p) / util + t_launch

        物理依据：HBM 控制器 R/W 双工（read 跟 write 走独立 queue + 共享 BW），
        kernel pipelining 好的话（cp.async on NVIDIA, async DMA on Ascend Vector）
        t_mem = max(t_read, t_write)，不是 sum 也不是 sum/2。两个极端：
          - R = W: max == sum/2，跟旧 `_roofline_pipelined` 等价
          - R << W (e.g. embedding 1B index → d·2B output): max ≈ t_write，远
            > 旧 sum/2，反映 write-bound 真实瓶颈
          - R >> W (e.g. SwiGLU 2 input → 1 output): max ≈ t_read

        老两个 variant (`_roofline` 跟 `_roofline_pipelined`) 合并成这一个：
        - 老 `_roofline` 用 `t_mem = (R+W)/BW`（保守，假设 read-then-write 串行）
        - 老 `_roofline_pipelined` 用 `t_mem = (R+W)/(2·BW)`（假设完美双工，R=W）
        - 新统一用 `t_mem = max(R, W)/BW`（双工 + 不假设对称）

        对称 R=W 时新公式跟老 _pipelined 完全等价；R/W 严重 skewed 时显著不同：
          - SwiGLU(R=2N, W=N):   老 _pip=1.5N/BW, 新 max=2N/BW ⇒ +33%
          - Embedding(R=ε, W=dN): 老 _pip≈0.5dN/BW, 新 max=dN/BW ⇒ +100%
          - FA(R=3N, W=N):       老 _line=4N/BW (sum), 新 max=3N/BW ⇒ -25%
          - GEMM(R=MK+KN, W=MN): 各 op 各算，FA-like：r>>w 偏读
        """
        util = util_override if util_override is not None else _lookup_util(
            op_class, self.gpu_type, dtype
        )
        # B1: shape-aware tile/wave quantization 修正（OpEstimate.util 保留查表
        # 原值不动 —— 修正只用于 duration 计算）
        util_effective = util * _shape_util_factor(op_class, shape)
        # 关键：peak_flops 现在区分 cube / vector(FP32-internal) / vector(BF16)
        # —— RMSNorm/loss/moe_router/optimizer 即便 dtype="bf16" 内部也 upcast 到
        # FP32 (HF LlamaRMSNorm + PyTorch autocast forced)，所以 peak 用 fp32_tflops；
        # SwiGLU/RoPE/add/mul/embedding/moe_combine/moe_a2a 才是真正 BF16 vector
        # throughput。详见 op_model.py 顶部 _CUBE_OPS / _VECTOR_FP32_INTERNAL /
        # _VECTOR_BF16 注释。
        t_flops = flops / self.peak_flops(dtype, op_class)
        t_read = mem_read / self.peak_bw
        t_write = mem_write / self.peak_bw
        t_mem = max(t_read, t_write)
        t_compute = (t_flops**ROOFLINE_P + t_mem**ROOFLINE_P) ** (1 / ROOFLINE_P)
        # Per-op duration 是 **纯 compute** —— 不再加 self.t_launch。
        # Kernel launch overhead 走系统级 aggregate accounting：simulator 末尾
        # 统计 n_compute_events × launch_overhead 加到 iter_time 上，并 emit
        # 到 "other" lane（host-side dispatch 是 serialized 的，无法跟 GPU
        # compute overlap，所以集中算更准）。详见 simulator._fill_other_lane。
        duration = t_compute / max(util_effective, 1e-3)
        # B2: small-op GPU-side kernel latency floor（区别于 host-side t_launch）
        duration = max(duration, _op_latency_floor(op_class))
        return OpEstimate(
            op_class=op_class,
            flops=flops,
            mem_bytes=mem_read + mem_write,
            duration=duration,
            util=util,
            dtype=dtype,
            mem_read_bytes=mem_read,
            mem_write_bytes=mem_write,
            shape=shape,
        )

    # Alias 保留向后兼容：旧代码可能直接 .pipelined() 调用
    _roofline_pipelined = _roofline

    # ─── op-specific estimators ───
    def gemm(
        self, M: int, N: int, K: int, dtype: Dtype = "bf16",
        op_name_hint: str = "",
    ) -> OpEstimate:
        """Y = X @ W with X:(M,K), W:(K,N) → Y:(M,N).

        FLOPs       = 2·M·N·K
        mem_read    = (M·K + K·N) · dtype_bytes      # 输入 X + 权重 W
        mem_write   = M·N · dtype_bytes              # 输出 Y
        Design      : op_model.md §3.1

        `op_name_hint`：在 amp_dtype="fp4" (V4 hybrid) 下用来区分 routed expert
        gemm (FP4) vs 其他 gemm (FP8)。带 "moe_routed" 字样 → FP4，否则 FP8。
        在 amp_dtype="fp8" 下 hint 无效，所有 gemm 都 FP8。
        """
        eff_dtype = _amp_to_op_dtype("gemm", dtype, op_name_hint)
        flops = 2.0 * M * N * K
        b = DTYPE_BYTES[eff_dtype]
        mem_r = (M * K + K * N) * b
        mem_w = M * N * b
        return self._roofline(
            "gemm", flops, mem_r, mem_w, eff_dtype,
            shape={"M": M, "N": N, "K": K},
        )

    def flash_attn(
        self,
        batch: int,
        heads: int,
        seq_len: int,
        head_dim: int,
        causal: bool = True,
        dtype: Dtype = "bf16",
    ) -> OpEstimate:
        """FlashAttention forward.

        FLOPs   = 4·B·H·S²·d_h           (Q@K + softmax·V)
        FLOPs   ×= 0.5 if causal         (lower-triangular only)
        Memory  ≈ 4·B·S·d · dtype_bytes  (Q,K,V,O HBM IO; O(B·H·S²) NOT in HBM)
        Design  : op_model.md §3.2
        """
        eff_dtype = _amp_to_op_dtype("flash_attn", dtype)
        flops = 4.0 * batch * heads * seq_len * seq_len * head_dim
        if causal:
            flops *= 0.5
        d = heads * head_dim
        # Read: Q, K, V each B·S·d bytes → 3·B·S·d
        # Write: O B·S·d bytes
        # 显著 R:W = 3:1，新 max-IO 反映 read-dominated 特征
        b = DTYPE_BYTES[eff_dtype]
        mem_r = 3.0 * batch * seq_len * d * b
        mem_w = 1.0 * batch * seq_len * d * b
        return self._roofline(
            "flash_attn", flops, mem_r, mem_w, eff_dtype,
            shape={"B": batch, "H": heads, "S": seq_len, "d_h": head_dim,
                   "causal": causal},
        )

    def flash_attn_asymmetric(
        self,
        batch: int,
        heads: int,
        q_seq_len: int,
        kv_seq_len: int,
        head_dim: int,
        causal: bool = False,
        score_only: bool = False,
        is_mqa: bool = True,
        dtype: Dtype = "bf16",
    ) -> OpEstimate:
        """FA with asymmetric q_seq × kv_seq；专为 DSV4 CSA/HCA + indexer scoring 用。

        典型 use cases（DSV4 paper §2.3）：

        - **HCA dense MQA**：q_seq=S, kv_seq=S/m', causal=True, score_only=False
          (KV 压缩到 1/m' temporal entries, dense full attention on compressed KV)
        - **CSA sparse FA**：q_seq=S, kv_seq=idx_topk, causal=False (top-k 已 pre-filtered),
          score_only=False (full Q·K + scores·V)
        - **CSA indexer scoring**：q_seq=S, kv_seq=S/m, causal=True, score_only=True
          (只算 Q·K^T 选 top-k，没有 V phase)

        FLOPs:
          QK^T:     2·B·H·q·kv·d_h
          scores·V: 2·B·H·q·kv·d_h    (跳过当 score_only=True)
          Total ×= 0.5    if causal

        Memory (MQA：K/V shared across query heads, single MQA-style):
          Read:  Q (B·H·q·d_h) + K (B·kv·d_h) + V (B·kv·d_h, 跳过当 score_only)
          Write: O (B·H·q·d_h)
        """
        eff_dtype = _amp_to_op_dtype("flash_attn", dtype)
        flops_qk = 2.0 * batch * heads * q_seq_len * kv_seq_len * head_dim
        if score_only:
            flops = flops_qk
        else:
            flops_av = 2.0 * batch * heads * q_seq_len * kv_seq_len * head_dim
            flops = flops_qk + flops_av
        if causal:
            flops *= 0.5
        b = DTYPE_BYTES[eff_dtype]
        kv_heads_eff = 1 if is_mqa else heads
        n_kv_tensors = 1 if score_only else 2   # K only vs K+V
        mem_r = (
            batch * heads * q_seq_len * head_dim                        # Q
            + n_kv_tensors * batch * kv_heads_eff * kv_seq_len * head_dim  # K (and V)
        ) * b
        mem_w = batch * heads * q_seq_len * head_dim * b                # O
        return self._roofline(
            "flash_attn", flops, mem_r, mem_w, eff_dtype,
            shape={"B": batch, "H": heads, "q_seq": q_seq_len,
                   "kv_seq": kv_seq_len, "d_h": head_dim,
                   "causal": causal, "mqa": is_mqa, "score_only": score_only},
        )

    def rmsnorm(
        self, batch: int, seq_len: int, hidden: int, dtype: Dtype = "bf16"
    ) -> OpEstimate:
        """RMSNorm: `y = x * rsqrt(mean(x²) + eps) * weight`.

        FLOPs   ≈ 4·B·S·d                (sum, sqrt, mul, mul)
        Memory  ≈ 3·B·S·d · dtype_bytes   (read input + read weight + write output)
        Design  : op_model.md §3.5

        streaming op → 用 pipelined roofline（read/write DMA 并发）。
        """
        eff_dtype = _amp_to_op_dtype("rmsnorm", dtype)
        n = batch * seq_len * hidden
        flops = 4.0 * n
        b = DTYPE_BYTES[eff_dtype]
        # Read: x (B·S·d) + weight (d)；Write: y (B·S·d). 近似 R = W (weight 量级远小)
        mem_r = (batch * seq_len * hidden + hidden) * b
        mem_w = batch * seq_len * hidden * b
        return self._roofline(
            "rmsnorm", flops, mem_r, mem_w, eff_dtype,
            shape={"B": batch, "S": seq_len, "d": hidden},
        )

    def swiglu(
        self, batch: int, seq_len: int, ffn: int, dtype: Dtype = "bf16"
    ) -> OpEstimate:
        """SwiGLU element-wise part: silu(gate) * up. (Linear ops sized separately.)

        FLOPs   ≈ 4·B·S·ffn              (silu = exp + add + div) + 1 mul
        Memory  ≈ 3·B·S·ffn · dtype_bytes  (read gate + read up + write output)
        Design  : op_model.md §3.4 (dense FFN)

        streaming op → 用 pipelined roofline。
        """
        eff_dtype = _amp_to_op_dtype("swiglu", dtype)
        n = batch * seq_len * ffn
        flops = 5.0 * n
        b = DTYPE_BYTES[eff_dtype]
        # Read: gate (B·S·ffn) + up (B·S·ffn) = 2·B·S·ffn
        # Write: out (B·S·ffn) = B·S·ffn
        # R:W = 2:1 → max=read dominates，新公式比老 _pipelined +33%
        mem_r = 2.0 * n * b
        mem_w = 1.0 * n * b
        return self._roofline(
            "swiglu", flops, mem_r, mem_w, eff_dtype,
            shape={"B": batch, "S": seq_len, "ffn": ffn},
        )

    def rope(
        self,
        batch: int,
        seq_len: int,
        n_heads: int,
        rope_dim: int,
        yarn_scale: float = 1.0,
        dtype: Dtype = "bf16",
    ) -> OpEstimate:
        """RoPE 旋转：把 Q/K 的 rope-dim 切片乘以位置相关的复数 (cos+i·sin)。

        每元素 5 ops（实/虚部各 1 mul + 1 add，加上 sin/cos lookup ~1 op；
        sin/cos LUT cached 当 0 算）。yarn_scale 给 DSV3 YARN 长 context 用
        （额外 mscale 计算，~1.3× 标准 RoPE 成本）。

        FLOPs   = 5 · B · S · H · rope_dim · yarn_scale
        Memory  R = B · S · H · rope_dim · b （读 rope 切片）
                W = B · S · H · rope_dim · b （写回旋转后）
        vector-bound (CUDA core / Vector unit)。

        emit 位置：
        - MLA 路径：q_rope_up + (kv 中 qk_rope 部分) 之后、fa_core 之前
        - GQA 路径：qkv 之后、flash_attn 之前
        """
        eff_dtype = _amp_to_op_dtype("rope", dtype)
        n = batch * seq_len * n_heads * rope_dim
        b = DTYPE_BYTES[eff_dtype]
        return self._roofline(
            "rope",
            flops=5.0 * n * yarn_scale,
            mem_read=n * b,
            mem_write=n * b,
            dtype=eff_dtype,
            shape={"B": batch, "S": seq_len, "H": n_heads,
                   "rope_dim": rope_dim, "yarn": yarn_scale},
        )

    def embedding(
        self, batch: int, seq_len: int, hidden: int, dtype: Dtype = "bf16"
    ) -> OpEstimate:
        """Embedding lookup.

        FLOPs   = 0
        Memory  = (B·S + B·S·d) · dtype_bytes (index read + output write)
        Design  : op_model.md §3.6

        streaming op (memory-bound) → 用 pipelined roofline。
        """
        eff_dtype = _amp_to_op_dtype("embedding", dtype)
        bytes_idx = batch * seq_len * 4  # int32 indices
        bytes_out = batch * seq_len * hidden * DTYPE_BYTES[eff_dtype]
        # Read: indices (4 bytes/token) tiny + sparse lookup ~ output size
        # Write: dense output (B·S·d × dtype) HUGE
        # R << W: max ≈ t_write → 模型反映 write-bound 物理特征
        # 注：实际 embedding gather 还要"读 table" but sparse access pattern，
        # 简化按 indices 算（table 访问主要靠 cache 命中）
        return self._roofline(
            "embedding",
            flops=0.0,
            mem_read=bytes_idx,
            mem_write=bytes_out,
            dtype=eff_dtype,
            shape={"B": batch, "S": seq_len, "d": hidden},
        )

    def lm_head(
        self,
        batch: int,
        seq_len: int,
        hidden: int,
        vocab: int,
        dtype: Dtype = "bf16",
    ) -> OpEstimate:
        """LM head — large GEMM `[d → V]` plus logits.

        Modeled as a GEMM with util = lm_head util (same as gemm).
        Design  : op_model.md §3.6
        """
        eff_dtype = _amp_to_op_dtype("lm_head", dtype)
        b = DTYPE_BYTES[eff_dtype]
        # Read: input (B·S·d) + weight (d·V)；Write: logits (B·S·V)
        # 通常 V (e.g. 128K) >> d，所以 W 主导，新公式 max ≈ t_write
        mem_r = (batch * seq_len * hidden + hidden * vocab) * b
        mem_w = batch * seq_len * vocab * b
        return self._roofline(
            "lm_head",
            flops=2.0 * batch * seq_len * hidden * vocab,
            mem_read=mem_r,
            mem_write=mem_w,
            dtype=eff_dtype,
            shape={"B": batch, "S": seq_len, "d": hidden, "V": vocab},
        )

    # ─── MLA full-block estimator (design §3.3) ───
    def mla_block(
        self,
        batch: int,
        seq_len: int,
        hidden: int,
        num_heads: int,
        q_lora_rank: int,
        kv_lora_rank: int,
        qk_nope_head_dim: int,
        qk_rope_head_dim: int,
        v_head_dim: int,
        causal: bool = True,
        dtype: Dtype = "bf16",
    ) -> dict[str, OpEstimate]:
        """Return per-substep OpEstimate dict for one MLA layer (forward only).

        Components (按物理因果顺序排列；compute_graph 按 dict insertion order emit)：
          c_q       : Linear(d → q_lora_rank)
          q_norm    : RMSNorm(q_lora_rank)                            ← DSV3 §3.3
          q_nope_up : Linear(q_lora_rank → H · qk_nope_head_dim)
          q_rope_up : Linear(q_lora_rank → H · qk_rope_head_dim)
          c_kv      : Linear(d → kv_lora_rank + qk_rope_head_dim)
          kv_norm   : RMSNorm(kv_lora_rank)                           ← DSV3 §3.3
          kv_up     : Linear(kv_lora_rank → H · (qk_nope_head_dim + v_head_dim))
          fa_core   : FlashAttention with head_dim = qk_nope+qk_rope, v_dim = v_head_dim
          out_proj  : Linear(H · v_head_dim → d)

        注：q_norm / kv_norm 是 DSV3 paper 明示的稳定低秩投影的 RMSNorm；
        RoPE 旋转不在这里 emit（它跨多个 dim，由 compute_graph 在 fa_core
        之前单独 emit `op.rope()`）。
        """
        d = hidden
        H = num_heads
        qk_dim = qk_nope_head_dim + qk_rope_head_dim
        BS = batch * seq_len

        return {
            "c_q": self.gemm(BS, q_lora_rank, d, dtype),
            "q_norm": self.rmsnorm(batch, seq_len, q_lora_rank, dtype),
            "q_nope_up": self.gemm(BS, H * qk_nope_head_dim, q_lora_rank, dtype),
            "q_rope_up": self.gemm(BS, H * qk_rope_head_dim, q_lora_rank, dtype),
            "c_kv": self.gemm(BS, kv_lora_rank + qk_rope_head_dim, d, dtype),
            "kv_norm": self.rmsnorm(batch, seq_len, kv_lora_rank, dtype),
            "kv_up": self.gemm(
                BS, H * (qk_nope_head_dim + v_head_dim), kv_lora_rank, dtype
            ),
            "fa_core": self._mla_attn_core(
                batch, H, seq_len, qk_dim, v_head_dim, causal=causal, dtype=dtype
            ),
            "out_proj": self.gemm(BS, d, H * v_head_dim, dtype),
        }

    def _mla_attn_core(
        self,
        batch: int,
        heads: int,
        seq_len: int,
        qk_dim: int,
        v_dim: int,
        causal: bool = True,
        dtype: Dtype = "bf16",
    ) -> OpEstimate:
        """MLA attention core: Q·K (qk_dim) + softmax·V (v_dim)."""
        eff_dtype = _amp_to_op_dtype("mla_attn", dtype)
        flops_qk = 2.0 * batch * heads * seq_len * seq_len * qk_dim
        flops_av = 2.0 * batch * heads * seq_len * seq_len * v_dim
        flops = flops_qk + flops_av
        if causal:
            flops *= 0.5
        b = DTYPE_BYTES[eff_dtype]
        # Read: Q (qk_dim) + K (qk_dim) + V (v_dim) per head
        # Write: O (v_dim) per head
        # R:W = (2·qk_dim + v_dim) : v_dim，DSV3 MLA qk_dim=192 v_dim=128 → 13:4
        mem_r = batch * seq_len * heads * (2 * qk_dim + v_dim) * b
        mem_w = batch * seq_len * heads * v_dim * b
        return self._roofline(
            "mla_attn", flops, mem_r, mem_w, eff_dtype,
            shape={"B": batch, "H": heads, "S": seq_len, "qk_dim": qk_dim,
                   "v_dim": v_dim, "causal": causal},
        )

    # ─── MoE router + expert FFN (design §3.4 MoE) ───
    def moe_router(
        self,
        batch: int,
        seq_len: int,
        hidden: int,
        num_routed_experts: int,
        gate_type: Literal["softmax", "sigmoid"] = "softmax",
        dtype: Dtype = "bf16",
    ) -> OpEstimate:
        """MoE router: Linear(d → E) + (softmax | sigmoid+bias) + topk.

        gate_type:
          - "softmax": 经典 (Switch/GShard/Qwen3-MoE)，FLOPs += 5·B·S·E
            (reduce + exp + div per element)
          - "sigmoid": DSV3 auxiliary-loss-free 策略 (paper §2.1.2)，FLOPs += 3·B·S·E
            (exp + add + div per element，无 reduce)。HF DeepseekV3MoEGate 用此。

        streaming-ish op：Linear 部分 compute-bound 小（E 通常 ≤ 384），剩余
        sigmoid/softmax/topk 是 memory-bound streaming → 用 pipelined。
        """
        eff_dtype = _amp_to_op_dtype("moe_router", dtype)
        BS = batch * seq_len
        gate_flops_per_elem = 3.0 if gate_type == "sigmoid" else 5.0
        flops = (
            2.0 * BS * hidden * num_routed_experts
            + gate_flops_per_elem * BS * num_routed_experts
        )
        b = DTYPE_BYTES[eff_dtype]
        # Read: input (B·S·d) + router_W (d·E)
        # Write: logits (B·S·E)
        # 通常 d >> E (e.g. d=7168, E=256)，所以 R >> W
        mem_r = (BS * hidden + hidden * num_routed_experts) * b
        mem_w = BS * num_routed_experts * b
        return self._roofline(
            "moe_router", flops, mem_r, mem_w, eff_dtype,
            shape={"B": batch, "S": seq_len, "d": hidden,
                   "E": num_routed_experts, "gate": gate_type},
        )

    def moe_dispatch(
        self,
        batch: int,
        seq_len: int,
        hidden: int,
        top_k: int,
        dtype: Dtype = "bf16",
    ) -> OpEstimate:
        """gather + scatter for MoE token routing (**dispatch 方向，fwd 前段**).

        FLOPs ≈ 0 (just memory ops); pure memory-bound streaming → pipelined.
        Memory  = read input + write top_k copies (per token).

        注：MoE 完整流程还有 **combine** 方向（top_k expert 输出加权回原 token），
        见 `moe_combine()`。两者拼起来才是完整 MoE 路由。
        """
        eff_dtype = _amp_to_op_dtype("moe_alltoall_compute", dtype)
        BS = batch * seq_len
        b = DTYPE_BYTES[eff_dtype]
        # Read: input (B·S·d)；Write: top_k copies (B·S·top_k·d)
        # W:R = top_k:1，DSV3 top_k=8 → W 主导 ~8×
        mem_r = BS * hidden * b
        mem_w = BS * top_k * hidden * b
        return self._roofline(
            "moe_alltoall_compute",
            flops=0.0,
            mem_read=mem_r,
            mem_write=mem_w,
            dtype=eff_dtype,
            shape={"B": batch, "S": seq_len, "d": hidden, "top_k": top_k},
        )

    def moe_combine(
        self,
        batch: int,
        seq_len: int,
        hidden: int,
        top_k: int,
        dtype: Dtype = "bf16",
    ) -> OpEstimate:
        """MoE token combine: 加权 scatter-add `out[t] = Σ_i (w_i × expert_out[t,i])`。

        DSV3 等 MoE 模型在 reverse a2a 之后把 top_k 个 expert 的输出按 router
        weight 加权求和回原 token 位置。当前 simulator 之前完全没建这一步。

        FLOPs   = 2 · B · S · top_k · d  (top_k 次 mul + top_k-1 次 add 累加)
        Memory  R = B · S · top_k · d · b （读 expert outputs；router weights tiny 忽略）
                W = B · S · d · b         （写最终输出）
        vector-bound (CUDA core / Vector unit)；典型 IO-skewed (R = top_k × W)。

        DSV3 top_k=8 → R/W = 8:1，跟 moe_dispatch 对称（一个 gather 一个 scatter-add）。
        """
        eff_dtype = _amp_to_op_dtype("moe_combine", dtype)
        BS = batch * seq_len
        b = DTYPE_BYTES[eff_dtype]
        flops = 2.0 * BS * top_k * hidden  # mul + sum_{top_k-1} adds ≈ 2·mul
        mem_r = BS * top_k * hidden * b
        mem_w = BS * hidden * b
        return self._roofline(
            "moe_combine",
            flops=flops,
            mem_read=mem_r,
            mem_write=mem_w,
            dtype=eff_dtype,
            shape={"B": batch, "S": seq_len, "d": hidden, "top_k": top_k},
        )

    def optimizer_step(self, num_params: float, dtype: Dtype = "fp32") -> OpEstimate:
        """AdamW step.

        FLOPs   ≈ 12·P                   (m, v, w updates)
        Memory  ≈ 16·P bytes             (m, v, grad, master_w read+write)
        Design  : op_model.md §5

        streaming op (read m/v/grad/master_w, write m/v/master_w) → pipelined.
        """
        flops = 12.0 * num_params
        # AdamW IO 分量（每 param P：m 4B, v 4B, grad 2B, master_w 4B）：
        #   Read:  m(4) + v(4) + grad(2) + master_w(4) = 14P bytes
        #   Write: m(4) + v(4) + master_w(4)           = 12P bytes
        #   R:W = 14:12 ≈ 1.17，几乎对称，max ≈ sum/2 老近似
        mem_r = 14.0 * num_params
        mem_w = 12.0 * num_params
        return self._roofline(
            "optimizer", flops, mem_r, mem_w, dtype,
            shape={"P": num_params},
        )

    def muon_step(
        self, num_params: float, iters: int = 5, dtype: Dtype = "fp32",
    ) -> OpEstimate:
        """Muon optimizer step (Newton-Schulz orthogonalization).

        核心：`X_{k+1} = a·X_k + b·(X_k·X_kᵀ)·X_k + c·(X_k·X_kᵀ)²·X_k`，主体是
        matmul → 走 **Tensor Core (cube)**，跟 AdamW（纯 vector）不同。
        但 state-free → IO 比 AdamW 小 ~3-5×。

        FLOPs   ≈ 5·iters·P              (每 iter ~5 ops/param，主要 matmul)
        Memory  Read   = 6·P bytes        (grad bf16=2P + master_w fp32=4P)
                Write  = 4·P bytes        (master_w fp32)
        Design  : Keller Jordan Muon paper (default 5 NS iters)
        """
        flops = 5.0 * iters * num_params
        mem_r = 6.0 * num_params
        mem_w = 4.0 * num_params
        return self._roofline(
            "muon_optimizer", flops, mem_r, mem_w, dtype,
            shape={"P": num_params, "iters": iters},
        )

    def add(
        self, batch: int, seq_len: int, hidden: int, dtype: Dtype = "bf16",
    ) -> OpEstimate:
        """Elementwise add: `y = x + r`. 跑 vector core (CUDA core / Vector unit)。

        FLOPs   = B·S·d                  (一次 add per element)
        Memory  R = 2·B·S·d·b            (read x + read r)
                W = B·S·d·b              (write y)
        典型用例：每 transformer layer 2 次残差 add（post-attn / post-FFN）。
        """
        eff_dtype = _amp_to_op_dtype("add", dtype)
        n = batch * seq_len * hidden
        b = DTYPE_BYTES[eff_dtype]
        return self._roofline(
            "add",
            flops=float(n),
            mem_read=2.0 * n * b,
            mem_write=1.0 * n * b,
            dtype=eff_dtype,
            shape={"B": batch, "S": seq_len, "d": hidden},
        )

    def mul(
        self, batch: int, seq_len: int, hidden: int, dtype: Dtype = "bf16",
    ) -> OpEstimate:
        """Elementwise mul: `y = x * w`. 跑 vector core (CUDA core / Vector unit)。

        FLOPs   = B·S·d                  (一次 mul per element)
        Memory  R = 2·B·S·d·b            (read x + read w)
                W = B·S·d·b              (write y)
        典型用例：DSV3 lm_head 后 routed_scaling_factor scale (B·S·V)，或任何
        独立 elementwise mul kernel。注：swiglu/rope 内部的 mul 已折在各自 op 中。
        """
        eff_dtype = _amp_to_op_dtype("mul", dtype)
        n = batch * seq_len * hidden
        b = DTYPE_BYTES[eff_dtype]
        return self._roofline(
            "mul",
            flops=float(n),
            mem_read=2.0 * n * b,
            mem_write=1.0 * n * b,
            dtype=eff_dtype,
            shape={"B": batch, "S": seq_len, "d": hidden},
        )

    def ce_loss(
        self, batch: int, seq_len: int, vocab: int, dtype: Dtype = "bf16",
    ) -> OpEstimate:
        """Cross-entropy loss + log-softmax over vocab.

        logits → softmax → −log(p[target])。fwd 输出 loss + bwd 梯度 (softmax − onehot)
        是 fwd 的副产物，所以这里把 fwd+bwd 都算进 fwd duration。

        FLOPs   ≈ 3·B·S·V                (exp + sum/log + sub/neg)
        Memory  R = B·S·V·b              (read logits)
                W = B·S·V·b              (write gradient ≈ softmax − onehot)
        bandwidth-bound vector op。
        """
        eff_dtype = _amp_to_op_dtype("loss", dtype)
        n = batch * seq_len * vocab
        b = DTYPE_BYTES[eff_dtype]
        return self._roofline(
            "loss",
            flops=3.0 * n,
            mem_read=n * b,
            mem_write=n * b,
            dtype=eff_dtype,
            shape={"B": batch, "S": seq_len, "V": vocab},
        )


def backward_factor(op_class: OpClass) -> float:
    """Backward-pass FLOPs multiplier vs forward.

    Standard: dx + dW each ≈ fwd FLOPs → bwd ≈ 2× fwd.
    FlashAttention bwd recomputes attention → ≈ 2.5× fwd.
    MLA bwd: low-rank projections chain rule → ≈ 2× fwd.
    Memory-bound ops bwd 因 chain rule 多读 1-2 张量 → 通常 1.3-2× fwd。
    Design : op_model.md §4
    """
    if op_class in ("gemm", "lm_head"):
        return 2.0
    if op_class == "flash_attn":
        return 2.5
    if op_class == "mla_attn":
        return 2.5
    if op_class in ("moe_router",):
        return 2.0
    # ── SwiGLU bwd ≈ 1.5× fwd（旧 1.3 偏低）──
    # 推导：fwd `y = silu(g) * u`，read (g, u)=2N, write y=N, flops≈5N。
    # bwd 需要计算两路梯度：
    #   dy/du = silu(g)（重算 silu）
    #   dy/dg = u * silu'(g) = u * sigmoid(g) * (1 + g*(1-sigmoid(g)))
    # → read (g, u, dy)=3N, write (dg, du)=2N，flops ≈ 10N（含 exp + sigmoid +
    # derivative + mul + add）。所以 bwd flops ≈ 2× fwd，memory ≈ 1.7× fwd，
    # 综合 1.5×。跟 Megatron-LM / FlashAttention 实测一致。
    if op_class == "swiglu":
        return 1.5
    # ── RMSNorm bwd ≈ 2× fwd（旧值 1.0 太保守）──
    # 推导：fwd 3 op (mean→rsqrt→y=x*rsqrt*w)；bwd 需要重算 mean+rsqrt 用于
    # chain rule，加上 grad_x = dY*w*rsqrt - X*sum(dY*Y*rsqrt²)/N 和
    # grad_w = sum(dY*Y) 两路梯度。Memory: 读 (x, w, dY) 写 (dX, dW_partial) →
    # ~5 张量 vs fwd 3 张量 ≈ 1.7×。算 flops 也比 fwd 多 chain rule 部分 ~2×。
    # 跟 Megatron / FlashAttention bwd kernel 实测一致。
    if op_class == "rmsnorm":
        return 2.0
    # RoPE bwd: 逆旋转 + 累加 grad_cos/sin 到 LUT，比纯逆旋转多一点 → ~1.5×
    if op_class == "rope":
        return 1.5
    # ── MoE combine / dispatch bwd ≈ 1.5× fwd（旧值 1.0 偏低）──
    # combine fwd  = scatter-add expert_out → token (R=top_k×N, W=N)
    # combine bwd  = gather grad → broadcast to top_k slots (R=N, W=top_k×N)
    # 即 bwd 跟 fwd 是对称 IO，但 bwd 多一个 grad_weight 累加（router gradient
    # 反向通过 combine 权重传），所以 ≈ 1.5× fwd。
    # dispatch (op_class="moe_alltoall_compute") 同理对称 + grad accumulate。
    if op_class in ("moe_combine", "moe_alltoall_compute"):
        return 1.5
    # ── Embedding bwd ≈ 1.5× fwd（旧 1.0 偏低）──
    # fwd: gather (read indices + sparse table lookup, write B·S·d) — write-bound
    # bwd: scatter-add (read dY, atomic-add into V×d table) — atomic 冲突让真实
    # 吞吐 < 普通 write 一半。Ascend / NVIDIA 实测 ~1.5-2× fwd。
    if op_class == "embedding":
        return 1.5
    # add / mul bwd 是恒等 broadcast (grad → 同样大小)；loss / optimizer /
    # muon_optimizer 不在 fwd→bwd 链路上：loss bwd 已含在 fwd duration 里
    # （softmax−onehot 是 fwd 副产物），optimizer 本身就是单步 update。
    return 1.0


def recompute_extra_factor(mode: str) -> float:
    """Extra forward-pass cost paid in backward when activation recomputation is on.

    **DEPRECATED 自 DD (2026-05)**: 之前是给 `compute_graph._emit_recompute_extra`
    用 dur 乘数 (把整 fwd 该 op_class 累计 × factor 压成 1 个聚合 synthetic 节点),
    用户截图发现这导致 timeline 出现 dur=6.4s + FLOPs=0 的"假"算子。 已换成
    `_emit_recompute_real` 真实 mirror fwd 算子 + explicit_deps 接 bwd 链, 不再
    通过 factor 计算 dur, 而是按 `_RECOMPUTE_SELECTORS[mode]` 决定哪些 op_class
    复算。 本函数保留仅为兼容历史测试。

    Returns the multiplier on `total_fwd_flops` that gets added during bwd.
    Design: op_model.md §4.3 + parallel_strategy.md §3.4

    重要前提：simulator 假设全用 FlashAttention（compute_graph emit flash_attn /
    mla_attn op），所以 attention scores 本来就不 materialize：

    - `selective`（Megatron 原意 drop attention scores 再重算）在 FA 下基本退
      化为 no-op — attn scores 不存在 → factor = 0。这跟 memory_model 里
      `selective` recompute_factor = 1.0 是一致的。
      ⚠️  **跟 Megatron 用户直觉的差异**：在 SDPA / non-FA 实现下 Megatron 的
      `selective` 通常能省 ~30% activation 和加 5-10% 算力。本仿真器一律按 FA
      建模，所以 `selective` 跟 `none` **数值上等价**（MFU 完全相同）。如果
      要建模 non-FA 路径或对比 Megatron 实测，需扩展 op_class set / 加 flag。
      详见 doc/overview/assumptions.md §recompute。
    - `sublayer`（DSV3 paper §3.5 re-RMSNorm + re-MLA-up-proj + re-MoE-gate）
      这些 op 相对 QKV/FFN gemm 很轻，paper 实测 ~3-5% 额外 fwd 算力。

    需要保持两侧一致：当 memory_model 的 recompute_factor < 1 时，这里要给
    正的 extra factor，否则 dashboard 会出现"省了激活但 HFU == MFU"的怪
    现象。
    """
    return {
        "none": 0.0,
        "selective": 0.0,     # FA 假设下 == none（attn scores 不存在）。详见 docstring
        "sublayer": 0.05,     # DSV3 paper §3.5：RMSNorm + MLA up-proj + MoE gate ~5%
        "full": 1.00,         # full forward re-run
        "fine_grained": 0.5,
    }.get(mode, 0.0)
