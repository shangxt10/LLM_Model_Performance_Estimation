"""Smoke test：model_compare 能加载，参数量分解算得通。"""
from __future__ import annotations

import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

import llmperf.dashboards.model_compare as mc
print("import OK:", hasattr(mc, "render"))

from llmperf.configs.model_configs import MODEL_REGISTRY
print(f"\nMODEL_REGISTRY has {len(MODEL_REGISTRY)} models")
for name, m in MODEL_REGISTRY.items():
    comp = mc._count_params_by_component(m)
    total = sum(comp.values())
    attn = comp["Attn"]
    moe = comp["MoE expert"]
    print(f"  {name:30s} total={total/1e9:>6.2f}B  "
          f"attn={attn/1e9:>5.2f}B  moe={moe/1e9:>6.2f}B  "
          f"attn_type={m.attn_type}")
