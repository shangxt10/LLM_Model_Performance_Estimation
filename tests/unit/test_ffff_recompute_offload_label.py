"""FFFF 修 (2026-05-28): recompute/offload 列可读性。

锁定 `_format_rc_offload` 4 类组合 + 兜底行为, 老格式 "rc=sub +off" → 新格式
"🔄 sublayer · 💾 offload"。 OOM 行也显示 attempted strategy (而非 "—")。
"""

from __future__ import annotations

from llmperf.dashboards.overview import _format_rc_offload


class TestRecomputeOffloadLabel:
    def test_none_no_offload(self) -> None:
        s = {"recompute": "none", "offload_activations": False}
        assert _format_rc_offload(s) == "⚪ 无重算 · 无 offload"

    def test_sublayer_with_offload(self) -> None:
        s = {"recompute": "sublayer", "offload_activations": True}
        assert _format_rc_offload(s) == "🔄 sublayer · 💾 offload"

    def test_full_no_offload(self) -> None:
        s = {"recompute": "full", "offload_activations": False}
        assert _format_rc_offload(s) == "🔄 full ckpt · 无 offload"

    def test_selective_with_offload(self) -> None:
        s = {"recompute": "selective", "offload_activations": True}
        assert _format_rc_offload(s) == "🔄 selective · 💾 offload"

    def test_fine_grained(self) -> None:
        s = {"recompute": "fine_grained", "offload_activations": False}
        assert _format_rc_offload(s) == "🔄 fine_grained · 无 offload"

    def test_empty_strategy_defaults_to_none(self) -> None:
        """空 strategy → 默认当作 rc=none + offload=False。"""
        assert _format_rc_offload({}) == "⚪ 无重算 · 无 offload"

    def test_unknown_rc_mode_fallback(self) -> None:
        """未知 rc mode → fallback emoji 🔄 + raw 字符串。"""
        s = {"recompute": "future_mode", "offload_activations": False}
        assert _format_rc_offload(s) == "🔄 future_mode · 无 offload"

    def test_no_dash_fallback(self) -> None:
        """所有正常输入都不应 fallback 到 '—' (只异常时)。"""
        for rc in ["none", "selective", "sublayer", "full", "fine_grained"]:
            for off in [True, False]:
                s = {"recompute": rc, "offload_activations": off}
                result = _format_rc_offload(s)
                assert result != "—", f"rc={rc} off={off} 应有可读 label, got {result}"
