"""MemoryObject lifecycle 抽象 (EEE-1 修, 2026-05-27)。

设计动机: 现 simulator 用 aggregate bytes 累加 (`occupied_bytes_delta += per_layer`)
建模显存, 但 PyTorch 真实物理是 **per-tensor lifecycle** — 每个 tensor 独立
alloc / ref-count / free / swap。 用户要求"真正模拟参数和激活, 包括它们如何被
搬运和释放", 因此引入 MemoryObject 抽象, 让 simulator 跟 PyTorch profiler
粒度一致。

核心概念:
- **MemoryObject**: 一个 tensor (param / activation / grad / optim state / comm buffer)
  的独立 metadata 记录, 含 size + owner (GPU/host) + refs (谁在引用) + 生命周期
  时间戳。
- **TensorType**: 8 类区分对待 (PARAM_SHARD persist 跨 iter, ACTIVATION ref=0 即 free,
  PARAM_FULL ZeRO-3 AG 拉来短瞬, COMM_BUFFER allreduce 临时, RECOMPUTE_TMP 短瞬等)
- **TensorOwner**: GPU (HBM) 或 HOST (CPU pinned memory), d2h/h2d swap op 改 owner

物理对应 PyTorch:
- `cuMemAlloc` ↔ MemoryPool.alloc()
- tensor 被 kernel 引用 ↔ MemoryPool.add_ref()
- tensor 释放 ↔ MemoryPool.release_ref() (ref=0 时真 free)
- `cudaMemcpyAsync` H2D/D2H ↔ MemoryPool.swap()
- OOM ↔ MemoryAllocError raise

跟现 aggregate bytes 路径并存 (V2RunOptions.enable_memory_lifecycle flag), Phase 6
默认开 lifecycle, Phase 7 cleanup 旧路径。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class TensorType(Enum):
    """MemoryObject 类型枚举 — 决定 ref=0 时是否真 free。

    - 持久类型 (跨 iter 活, ref 减到 0 也不 free):
      * PARAM_SHARD: ZeRO 切分后的 persistent param (per rank 1/dp 切片)
      * OPTIM_STATE: Adam m/v + FP32 master copy (per rank 1/dp 切片)
      * GRAD_SHARD: ZeRO 切分后的 persistent grad (RS 后留下的 shard)

    - 短瞬类型 (ref=0 → 立即 free):
      * ACTIVATION: fwd op output, bwd 消费完释放
      * PARAM_FULL: ZeRO-3 AG 拉来的 full layer weight, 同层 compute 完 reshard
      * GRAD_FULL: bwd 累的 full grad, RS 切分后 free
      * COMM_BUFFER: collective (AR/AG/RS/a2a) 临时 buffer
      * RECOMPUTE_TMP: checkpoint 重算的临时 tensor (跟 fwd 同 size, 短瞬)
    """

    PARAM_SHARD = "param_shard"
    PARAM_FULL = "param_full"
    GRAD_FULL = "grad_full"
    GRAD_SHARD = "grad_shard"
    OPTIM_STATE = "optim_state"
    ACTIVATION = "activation"
    COMM_BUFFER = "comm_buffer"
    RECOMPUTE_TMP = "recompute_tmp"


# 持久类型 — ref=0 也不 free (跨 iter 活)
_PERSISTENT_TYPES = frozenset({
    TensorType.PARAM_SHARD,
    TensorType.OPTIM_STATE,
    TensorType.GRAD_SHARD,
})


class TensorOwner(Enum):
    """MemoryObject 当前所在设备。

    - GPU: 在 HBM (default)
    - HOST: 在 CPU pinned memory (offload to host)

    d2h op 改 GPU → HOST; h2d op 改 HOST → GPU; swap 不改 size 只改 owner。
    """

    GPU = "gpu"
    HOST = "host"


@dataclass
class MemoryObject:
    """一个 tensor 的 lifecycle 记录。

    obj_id 唯一 (= layer + op + suffix 字符串约定, 跟 compute_graph 的 inputs/outputs
    引用一致)。 size_bytes 跟 tensor 真实字节一致 (per rank 切分后)。

    生命周期:
    - 创建: `MemoryPool.alloc(obj, t)` → created_at_t = t, owner = GPU/HOST
    - 引用: `MemoryPool.add_ref(obj_id)` → ref_count += 1
    - 释放: `MemoryPool.release_ref(obj_id, t)` → ref_count -= 1; 若 ≤ 0 且非
      持久类型 → freed_at_t = t, 从 pool 删除
    - 搬运: `MemoryPool.swap(obj_id, new_owner, t)` → owner 改, 容量检查新 owner
    """

    obj_id: str
    tensor_type: TensorType
    size_bytes: float
    owner: TensorOwner = TensorOwner.GPU
    component: str = ""           # attention / dense_ffn / moe_expert / norm / embed
    layer_idx: int | None = None
    # **EEEE-1 修 (2026-05-28)**: per-tensor dtype 标记 (fp8 / bf16 / fp16 / fp32 / fp4)。
    # 用 producer op 的 eff_dtype (= compute_graph.py extras['dtype'], 经
    # `op_model._amp_to_op_dtype` 翻译: gemm=fp8, attn/norm/lm_head/router=bf16
    # 等 DSV3 §3.3 mixed-precision 约定) + obj_id prefix 派生:
    # - PARAM_*   → producer op dtype (= 训练 dtype, fp8/bf16)
    # - GRAD_*    → 通常跟 PARAM 同 dtype (训练 grad 跟 param 同精度)
    # - OPTIM_STATE → 强制 fp32 (master weight + m + v, Adam-style)
    # - ACTIVATION → producer op dtype
    # 默认 "bf16" 后向兼容 (老代码 / 没标 dtype 的 obj)。
    dtype: str = "bf16"
    created_at_t: float = 0.0
    freed_at_t: float | None = None
    ref_count: int = 0
    extras: dict = field(default_factory=dict)

    @property
    def is_persistent(self) -> bool:
        """持久类型: ref=0 时不 free (跨 iter 活)。"""
        return self.tensor_type in _PERSISTENT_TYPES

    @property
    def is_alive(self) -> bool:
        """tensor 是否还活在 pool 里 (freed_at_t is None)。"""
        return self.freed_at_t is None


class MemoryAllocError(RuntimeError):
    """MemoryPool.alloc / swap 容量超时 raise 的异常。

    捕获方: simulator_dag main loop, 把当前 op push 到 mem_blocked queue
    等其它 op deactivate 释放内存后 retry (类似 II-4 stream-blocked)。
    死锁防御 (一轮 retry 全失败且无 active op) → raise RuntimeError 标真 OOM。
    """

    def __init__(self, owner: TensorOwner, request_bytes: float,
                 used_bytes: float, capacity: float, obj_id: str = ""):
        self.owner = owner
        self.request_bytes = request_bytes
        self.used_bytes = used_bytes
        self.capacity = capacity
        self.obj_id = obj_id
        msg = (
            f"{owner.value.upper()} OOM"
            + (f" allocating {obj_id!r}" if obj_id else "")
            + f": need {request_bytes/1e9:.2f} GB, "
            + f"used {used_bytes/1e9:.2f}/{capacity/1e9:.0f} GB cap"
        )
        super().__init__(msg)


# ─────────────────────── 命名 helper (避免硬编码字符串错位) ───────────────────


def act_name(layer: int | None, op_class: str, suffix: str = "") -> str:
    """生成 activation tensor 的 obj_id。

    Convention: `L{layer}/act_{op_class}{_suffix}` 或 `act_{op_class}_{suffix}` (无 layer)。

    Examples:
    - `act_name(42, "rmsnorm")` → `"L42/act_rmsnorm"`
    - `act_name(42, "gemm", "qkv_fwd")` → `"L42/act_gemm_qkv_fwd"`
    - `act_name(None, "embed")` → `"act_embed"` (embedding 跨 layer)
    """
    base = f"act_{op_class}"
    if suffix:
        base = f"{base}_{suffix}"
    if layer is None:
        return base
    return f"L{layer}/{base}"


def param_name(layer: int | None, component: str) -> str:
    """生成 parameter shard 的 obj_id。

    Convention: `L{layer}/param_{component}` per ZeRO-3 切分。

    Examples:
    - `param_name(42, "attn_qkv")` → `"L42/param_attn_qkv"`
    - `param_name(None, "embed")` → `"param_embed"` (embedding 跨 layer)
    """
    if layer is None:
        return f"param_{component}"
    return f"L{layer}/param_{component}"


def grad_name(layer: int | None, component: str, full: bool = False) -> str:
    """生成 gradient 的 obj_id。 full=True 表示 RS 前的 full grad。

    Examples:
    - `grad_name(42, "attn_qkv")` → `"L42/grad_attn_qkv"` (shard 后)
    - `grad_name(42, "attn_qkv", full=True)` → `"L42/grad_attn_qkv_full"` (RS 前)
    """
    suffix = "_full" if full else ""
    if layer is None:
        return f"grad_{component}{suffix}"
    return f"L{layer}/grad_{component}{suffix}"


def grad_of(obj_id: str) -> str:
    """**EEE-2c (2026-05-28)**: 从 fwd activation / param obj_id 推 bwd grad obj_id。

    bwd op mirror fwd op 的 IO:
    - fwd 产 `act_X` → bwd 用 `grad_act_X` 当 input (上层 grad)
    - fwd 用 `act_X` → bwd 产 `grad_act_X` 当 output (本层 grad input)
    - fwd 用 `param_Y` → bwd_weight 产 `grad_param_Y` 当 output

    Examples:
    - `grad_of("L42/act_qkv")` → `"L42/grad_act_qkv"`
    - `grad_of("L42/param_attn_qkv")` → `"L42/grad_param_attn_qkv"`
    - `grad_of("act_embed")` → `"grad_act_embed"`
    """
    if "/" in obj_id:
        prefix, tail = obj_id.rsplit("/", 1)
        return f"{prefix}/grad_{tail}"
    return f"grad_{obj_id}"


def is_param_obj(obj_id: str) -> bool:
    """obj_id 是否 PARAM_* (param shard / full)。 用于 bwd output 推导时过滤
    (param 的 grad 走 bwd_weight 专用节点, 不是 bwd 主 output)。"""
    tail = obj_id.rsplit("/", 1)[-1]
    return tail.startswith("param_")


__all__ = [
    "TensorType",
    "TensorOwner",
    "MemoryObject",
    "MemoryAllocError",
    "act_name",
    "param_name",
    "grad_name",
    "grad_of",
    "is_param_obj",
]
