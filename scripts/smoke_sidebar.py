"""Smoke test：sidebar 改动后能加载，关键 widget 仍在 + 删除项确实没了。"""
from __future__ import annotations

import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

import inspect
import llmperf.dashboards.common as common

src = inspect.getsource(common.render_shared_config_sidebar)

# 应被删除的 widget 标志
removed_markers = [
    'st.checkbox(\n                "auto_pick"',
    'seq_len_select_slider(',
    'st.slider(\n                "moe_imbalance',
]
for marker in removed_markers:
    assert marker not in src, f"FAIL: {marker!r} still in sidebar source"
    print(f"OK removed: {marker[:50]}...")

# 应保留的
keep_markers = [
    '"模型", models',
    '"集群", clusters',
    '"配置预设"',
    "Batch",         # batch info caption
    "moe_imbalance",  # 仍在 YAML 字段提示里 + override 处理
    "GBS",
    "attn_mbs",
]
for marker in keep_markers:
    assert marker in src, f"FAIL: {marker!r} missing from sidebar"
    print(f"OK kept:    {marker}")

# 模型/集群是不是顺序排列（不在同一个 st.columns）
# 简单检查：'"模型", models' 应该不在 with ch1 子句内
idx_model = src.find('"模型", models')
# 往前搜最近的 'st.columns' / 'with ch'
before_model = src[max(0, idx_model - 200):idx_model]
assert 'with ch1' not in before_model, "FAIL: 模型 selectbox 仍在 st.columns 包装内"
print("OK: 模型 selectbox 不在 columns 包装内（已上下排列）")

print("\nAll smoke checks passed.")
