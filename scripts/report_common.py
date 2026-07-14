from __future__ import annotations


VARIANT_LABELS = {
    "X-20T-v1": "\u57fa\u51c6\u6a21\u578b",
    "X-20T-v2": "\u8d85\u7a00\u758f",
    "X-20T-v3": "\u9ad8\u6fc0\u6d3b",
    "X-20T-v4": "Engram",
    "X-20T-v5": "KV Mirror 15%",
    "X-20T-v6": "KV Mirror 25%",
}


def display_model_name(name: str) -> str:
    for key, label in VARIANT_LABELS.items():
        suffix = f"\uff08{label}\uff09"
        if key in name and suffix not in name:
            return f"{name}{suffix}"
    return name


def short_model_name(name: str) -> str:
    display = display_model_name(name)
    display = display.replace("DeepSeekV4-", "")
    display = display.replace("X-20T-", "")
    return display


def kv_cache_estimate_gb(
    model,
    strategy,
    memory,
    seq_len: int,
    dtype_bytes: float,
) -> tuple[float, float, float]:
    """Estimate per-die KV-cache-like state and KV Mirror saving.

    Training does not keep an inference-style persistent KV cache, so this is a
    narrow cache-equivalent estimate. The attention-state upper bound is reported
    separately and is not deducted from peak HBM unless the memory model is
    extended to do so.
    """
    ratio = float(getattr(model, "kv_mirror_reuse_ratio", 0.0) or 0.0)
    batch = int(getattr(strategy, "micro_batch", 1) or 1)
    layers = int(getattr(memory, "layers_per_stage", 1) or 1)
    inflight = int(getattr(memory, "inflight_microbatches", 1) or 1)
    kv_heads = int(getattr(model, "num_kv_heads", 1) or 1)
    head_dim = int(getattr(model, "head_dim", 0) or 0)
    kv_cache_bytes = (
        batch
        * seq_len
        * layers
        * inflight
        * kv_heads
        * head_dim
        * 2
        * dtype_bytes
    )
    kv_cache_gb = kv_cache_bytes / 1e9
    kv_cache_saved_gb = kv_cache_gb * ratio
    attention_state_saved_upper_gb = float(memory.activation_attention_bytes) / 1e9 * ratio
    return kv_cache_gb, kv_cache_saved_gb, attention_state_saved_upper_gb
