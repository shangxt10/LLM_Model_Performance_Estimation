"""统一 llmperf dashboard (v2 版本 — DAG-based simulator)。

跟 v1 (`llmperf/dashboards/app.py`, port 8500) **完全相同的前端**, 只是底层
simulator 从 hide-ratio model 换成 DAG-based simulator (`simulator_dag.py`)。

启动:  uv run streamlit run llmperf/dashboards/app.py --server.port 8600

每个独立 dashboard 仍然可以单独通过 `streamlit run <file>.py` 启动 ——
它们各自的 `render()` 在这里被复用，传入唯一的 `key_prefix` 以避免
widget state 跨 tab 冲突。

**v2 跟 v1 区别 (前端完全一致, 只是 simulator 切换)**：
- 所有 `from llmperf.cli.run import run_simulation` 被 rewrite 为
  `from llmperf.dashboards._runtime import run_simulation`，wrapper 自动
  注入 `cfg["simulator_version"] = "v2"`
- sidebar 多 1 个 toggle："v2 HBM contention" (开启 Phase F MVP fair share)
- 顶部蓝色 banner 标注实验性 v2
"""

from __future__ import annotations

import importlib
import os
import sys
import time
from functools import lru_cache

# ── DEBUG: timing log to stderr (only when LLMPERF_PROFILE=1) ──
# Quick diagnostic for "dashboard 启动慢" complaint. Each step prints
# `[T+Xs] msg` to terminal, helping pinpoint which step blocks。
# Off by default, no overhead for normal users.
_PROFILE = os.environ.get("LLMPERF_PROFILE", "") == "1"
_T0 = time.time()
def _plog(msg: str) -> None:
    if _PROFILE:
        elapsed = time.time() - _T0
        print(f"[T+{elapsed:>6.2f}s] {msg}", file=sys.stderr, flush=True)

_plog("app.py: start import")

import streamlit as st

_plog("app.py: streamlit imported")


# 14 个 dashboard 模块通过名字 (module_basename) 注册而不是 eager import。
# 改前：app.py 一加载就触发全部 14 个模块的级联 import（plotly + simulator +
# numpy 各种）—— 首屏冷启动 1-3 秒大头都在这里。
# 改后：点哪个 tab 才 import 哪个，每个模块只 import 一次（lru_cache）。
@lru_cache(maxsize=None)
def _load_render(module_basename: str):
    """Lazy-import 一个 v2 dashboard 子模块并返回它的 render 函数。

    v2 dashboards 全部从 v1 复制 + 把 `run_simulation` import 改成 v2 wrapper
    (`llmperf.dashboards._runtime.run_simulation`), 前端完全 1:1。
    """
    mod = importlib.import_module(f"llmperf.dashboards.{module_basename}")
    return mod.render

st.set_page_config(
    page_title="llmperf v2 — DAG-based Simulator",
    layout="wide",
    initial_sidebar_state="expanded",
)

# 干掉主区顶部 streamlit 默认 6rem 的 padding，让标题贴上面
st.markdown(
    """
    <style>
    /* 主区容器顶部 padding（streamlit 默认 ~6rem 给 header 让位）*/
    .main .block-container,
    section[data-testid="stMain"] .block-container,
    [data-testid="stAppViewContainer"] .block-container {
        padding-top: 1rem !important;
    }
    /* streamlit 顶部 header 占位本身 */
    [data-testid="stHeader"] {
        height: 0 !important;
        min-height: 0 !important;
        background: transparent !important;
    }
    [data-testid="stToolbar"] {
        top: 0.2rem !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# **JJ 修 (2026-05)**: 删顶部蓝色 banner + title 下面的 v1 端口 caption 小字
# (用户要求 UX 清爽); banner CSS 也一并删除 (无 caller)。
st.title("llmperf v2 —— DAG-based 大模型训练性能解析仿真器")
# 项目信息 (2026-05-27 加)
st.markdown(
    "项目来自 "
    "[https://github.com/ai-v5/LLM_Model_Performance_Estimation]"
    "(https://github.com/ai-v5/LLM_Model_Performance_Estimation)"
)

# 全局共享配置（sidebar）：写一次 session_state，下面三个 tab 自动读取
_plog("app.py: importing common (registry + auto_pick chain)")
from llmperf.dashboards.common import render_shared_config_sidebar
_plog("app.py: common imported")

# ── D5 (2026-05): autopick yaml 完整性早期校验 ──
# 避免 yaml 缺字段时 dashboard 半残启动 (overview tab 跑 sweep 时才发现挂掉)。
# 在 sidebar render 前 try load_autopick_candidates(), 缺字段就红色错误 + stop。
try:
    from llmperf.configs.autopick_candidates import (
        load_autopick_candidates as _validate_yaml,
        YamlConfigError as _YamlConfigError,
    )
    _validate_yaml()
    _plog("app.py: autopick_candidates.yaml validated")
except _YamlConfigError as _yaml_err:
    st.error(
        "❌ **autopick_candidates.yaml 配置不完整 — dashboard 无法启动**\n\n"
        f"```\n{_yaml_err}\n```\n\n"
        "请按提示补全 yaml 中缺失的 dim, 重启 dashboard。"
    )
    st.stop()


# 处理 URL query params：「在新窗口打开仿真器」链接会带 ?tab=...&cfg=...，
# 由 overview / strategy 的 render_apply_link_button 编码。这里在 sidebar
# 实例化前把 cfg 反序列化为 __shared_pending_overrides__ + tab 写入
# __active_tab__；sidebar 与 tab 导航就会自动 apply。
def _consume_url_query_params() -> None:
    qp = st.query_params
    cfg_raw = qp.get("cfg")
    tab = qp.get("tab")
    if cfg_raw:
        try:
            import json
            st.session_state["__shared_pending_overrides__"] = json.loads(cfg_raw)
        except Exception:  # noqa: BLE001
            # cfg 解析失败（手工编辑 URL 等）静默跳过，sidebar 走默认 widget 状态
            pass
    if tab:
        st.session_state["__active_tab__"] = tab
    if cfg_raw or tab:
        # 清掉 URL 参数，避免刷新页面重复 apply；widget 状态保留在 session_state
        st.query_params.clear()


_consume_url_query_params()
_plog("app.py: URL query params consumed, about to render sidebar")

render_shared_config_sidebar(key_prefix="shared")
_plog("app.py: sidebar rendered")

# **JJ 修 (2026-05)**: 删 sidebar 的 "v2 simulator 选项" section (用户要求).
# session_state 没有 widget 时, `_runtime.run_simulation` wrapper 用 fallback
# default (v2_latest + HBM contention=True), 行为跟之前 widget default 一致。
# 切换 v1 对账走 http://localhost:8500 (v1 dashboard) 不用 v2 sidebar 切。

# 表格式两级导航：
#   每行 = 一个类别（左列 label）+ 该类下的所有 tab（右列按钮）。
#   全部按钮始终可见；点哪个 → 高亮 + 渲染对应 tab 内容。
# 默认激活 "🏆 模型 × 集群总览"（汇总展示放最左让用户先看到全局对比图）。
# 第三元素是子模块名（不是 render 函数）—— 点 tab 时才 _load_render 实际 import。
_CATEGORIES: dict[str, list[tuple[str, str, str]]] = {
    "📊 汇总展示": [
        ("🏆 模型 × 集群总览", "ov", "overview"),
        # 注：之前还有 集群对比拆解 / 策略矩阵 / 策略扫描 / PP 调度对比 四个 tab
        # 按用户反馈不常用已删除（2026-05）。底层模块文件保留供单独 streamlit run
        # 启动或未来重新接入。
    ],
    "🔧 模型 x 集群 仿真运行": [
        ("🧮 仿真器", "sim", "simulator"),
        ("💾 显存分解", "mem", "memory"),
        ("📡 通信分解", "commb", "comm_breakdown"),
        ("🕐 Timeline", "tl", "timeline"),
        ("📊 算子利用率", "opu", "op_utilization"),
        ("🧬 模型分解", "modeldec", "model_decomposition"),
    ],
    "📖 静态展示": [
        # 2026-05 删除：单模型 / 单集群详情 tab（"模型信息" / "集群信息"），
        # 用对比表替代——单点视图都被对比表的 "只选 1 个" 子集覆盖。
        # 底层 .py 文件保留（tests/unit/test_cluster_info_capacity.py 仍引用）。
        ("📊 模型对比", "mcmp", "model_compare"),
        ("📊 集群对比", "cinfocmp", "cluster_info_compare"),
        ("🟦 算子建模", "op", "op"),
        ("🔴 通信建模", "comm", "comm"),
    ],
}

# Flatten for active-tab lookup
_ALL_TABS = {
    kp: (label, mod_name)
    for items in _CATEGORIES.values()
    for label, kp, mod_name in items
}

_ACTIVE_TAB_KEY = "__active_tab__"
_DEFAULT_TAB = "ov"
if (
    _ACTIVE_TAB_KEY not in st.session_state
    or st.session_state[_ACTIVE_TAB_KEY] not in _ALL_TABS
):
    st.session_state[_ACTIVE_TAB_KEY] = _DEFAULT_TAB

# 导航样式：上一行 3 个类别标题（按 tab 数比例宽），下一行所有 tab 按钮按
# 类别分组对齐到上一行标题下。整体像一个表头 + 表格行。
st.markdown(
    """
    <style>
    /* 全局正文字号压回 14px —— streamlit 1.46+ 默认升到 16px，整体偏大。
       只压正文 + markdown 渲染容器；标题 (h1/h2/h3) 不动，让结构层次依然清晰。 */
    html, body, .stApp,
    [data-testid="stMarkdownContainer"],
    [data-testid="stMarkdownContainer"] p,
    [data-testid="stMarkdownContainer"] li,
    [data-testid="stCaptionContainer"],
    [data-testid="stCaptionContainer"] p {
        font-size: 14px !important;
    }
    /* caption 比正文再小一档 */
    [data-testid="stCaptionContainer"],
    [data-testid="stCaptionContainer"] p {
        font-size: 12px !important;
    }
    /* 导航按钮：允许文字换行，宽度撑满 */
    div[data-testid="stHorizontalBlock"] .stButton button {
        padding: 0.45rem 0.6rem !important;
        font-size: 0.85rem !important;
        font-weight: 500 !important;
        white-space: normal !important;
        line-height: 1.25 !important;
        min-height: 2.6rem !important;
        border-radius: 8px !important;
        border-width: 1px !important;
        transition: all 0.15s ease;
    }
    /* 普通态：浅灰描边 + 白底 */
    div[data-testid="stHorizontalBlock"] .stButton button[kind="secondary"] {
        border-color: #d0d4dc !important;
        background-color: #ffffff !important;
        color: #2c2e33 !important;
    }
    div[data-testid="stHorizontalBlock"] .stButton button[kind="secondary"]:hover {
        border-color: #1565C0 !important;
        background-color: #f0f7ff !important;
        color: #1565C0 !important;
    }
    /* 激活态：用一档更柔和的蓝（streamlit primary 偏红，跟"汇总展示"主色冲突）*/
    div[data-testid="stHorizontalBlock"] .stButton button[kind="primary"] {
        background-color: #1565C0 !important;
        border-color: #1565C0 !important;
        color: #ffffff !important;
        box-shadow: 0 2px 6px rgba(21, 101, 192, 0.25) !important;
    }
    div[data-testid="stHorizontalBlock"] .stButton button[kind="primary"]:hover {
        background-color: #0D47A1 !important;
        border-color: #0D47A1 !important;
    }
    /* 类别标题：居中、底部蓝色渐变线模拟"表头" */
    .nav-cat-header {
        font-weight: 700;
        font-size: 1rem;
        text-align: center;
        padding: 0.4rem 0.6rem 0.5rem;
        margin: 0 0.3rem 0.5rem;
        color: #1565C0;
        background: linear-gradient(180deg, transparent 0%, #f8fafe 100%);
        border-bottom: 2px solid #1565C0;
        border-radius: 6px 6px 0 0;
        letter-spacing: 0.02em;
        white-space: nowrap;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# 上下两行布局：
#   外层 3 列等宽 → 每类一列。**每类内部按 _MAX_TABS_PER_ROW 自动换行**：
#   旧版用 `st.columns(len(items))` 把所有 tab 塞一行，tab 多时（如 "配置可调建模"
#   有 6 个）每个按钮被压得很窄，文字被换行成"模 型 信 息"竖排。
#   新版按 _MAX_TABS_PER_ROW=3 切成多行，每行的列宽固定 → 按钮舒展。
#   不足 _MAX_TABS_PER_ROW 的最后一行用 empty placeholder 占位保宽度一致。
_MAX_TABS_PER_ROW = 3

_cat_items = list(_CATEGORIES.items())
# 外层 3 类等宽（不再按 tab 数加权，因为各类内部已经多行）
_outer_cols = st.columns(len(_cat_items), gap="medium")

_EXPORT_MODE_KEY = "__export_mode__"
_SIM_CATEGORY = "🔧 模型 x 集群 仿真运行"

for outer_col, (cat_name, items) in zip(_outer_cols, _cat_items):
    with outer_col:
        # **KK 修 (2026-05)**: "🔧 模型 x 集群 仿真运行" header 右侧加 "📥 导出"
        # 按钮 — 点了进 export mode (一次性 render 该类 6 个 tab 全部内容),
        # 用户用浏览器 Ctrl+S 存 .mhtml / Ctrl+P 存 PDF 导出"研究报告"。
        if cat_name == _SIM_CATEGORY:
            _hdr_cols = st.columns([3, 1])
            with _hdr_cols[0]:
                st.markdown(
                    f"<div class='nav-cat-header'>{cat_name}</div>",
                    unsafe_allow_html=True,
                )
            with _hdr_cols[1]:
                _is_export = st.session_state.get(_EXPORT_MODE_KEY, False)
                _label_btn = "🔙 退出导出" if _is_export else "📥 导出"
                if st.button(
                    _label_btn,
                    key="export_mode_toggle",
                    use_container_width=True,
                    help=(
                        "导出模式: 一次性渲染 6 个 tab (仿真器/显存分解/通信分解/"
                        "Timeline/算子利用率/模型分解) 到同一页面, 用浏览器 "
                        "Ctrl+S 保存为 .mhtml 网页 或 Ctrl+P 打印为 PDF。"
                    ),
                ):
                    st.session_state[_EXPORT_MODE_KEY] = not _is_export
                    st.rerun()
        else:
            st.markdown(
                f"<div class='nav-cat-header'>{cat_name}</div>",
                unsafe_allow_html=True,
            )
        # 把 items 按 _MAX_TABS_PER_ROW 切成多行
        for row_start in range(0, len(items), _MAX_TABS_PER_ROW):
            row_items = items[row_start:row_start + _MAX_TABS_PER_ROW]
            # 始终开 _MAX_TABS_PER_ROW 个 column（即使最后一行不满），保证
            # 跨行按钮宽度一致 + 视觉左对齐
            inner_cols = st.columns(_MAX_TABS_PER_ROW)
            for col_idx, inner_col in enumerate(inner_cols):
                with inner_col:
                    if col_idx >= len(row_items):
                        # 占位空 column（保持宽度，不画按钮）
                        st.markdown(
                            "<div style='height: 2.6rem'></div>",
                            unsafe_allow_html=True,
                        )
                        continue
                    label, kp, _mod_name = row_items[col_idx]
                    is_active = (st.session_state[_ACTIVE_TAB_KEY] == kp)
                    if st.button(
                        label,
                        key=f"navbtn_{kp}",
                        type="primary" if is_active else "secondary",
                        use_container_width=True,
                    ):
                        st.session_state[_ACTIVE_TAB_KEY] = kp
                        st.rerun()

st.divider()

# **KK 修 (2026-05)**: export mode → 一次性 render "🔧 模型 x 集群 仿真运行"
# 下 6 个 tab 内容到同一页面, 用户用浏览器 Ctrl+S / Ctrl+P 导出 .mhtml / PDF。
if st.session_state.get(_EXPORT_MODE_KEY, False):
    st.success(
        "📥 **导出模式**: 已渲染 6 个仿真 tab 到同页面 (含上方导航栏)。 "
        "用浏览器 **Ctrl+S** 保存为 `.mhtml` 网页 或 **Ctrl+P** 打印为 PDF。 "
        "完成后点击上方 \"🔙 退出导出\" 回到正常单 tab 视图。"
    )
    _export_items = _CATEGORIES.get(_SIM_CATEGORY, [])
    for _label, _kp, _mod_name in _export_items:
        st.divider()
        st.markdown(f"## {_label}")
        try:
            with st.spinner(f"📦 import + 🧮 render {_mod_name}…"):
                _render_fn = _load_render(_mod_name)
                _render_fn(key_prefix=f"export_{_kp}")
        except Exception as e:   # noqa: BLE001
            st.error(f"❌ {_label} 渲染失败: {e}")
else:
    # 渲染当前激活 tab 的内容 —— 只在这里才真正 import 子模块（lazy load）
    _active_kp = st.session_state[_ACTIVE_TAB_KEY]
    _label, _mod_name = _ALL_TABS[_active_kp]

    # ── 进度提示 ────────────────────────────────────────────────────────────
    # 之前用户在冷启动 / 切 tab 后会看到大片白屏：
    #   1. tab 模块 lazy-import（首次 plotly/pandas 级联 ~500ms）
    #   2. tab 的 render() 跑仿真（overview ≈ 20 集群 × 100ms = 2-3s）
    # 中间无任何视觉反馈。下面用 placeholder + spinner 三段：
    #   step 1: 蓝色 info banner（刚切到 tab 立即可见）
    #   step 2: import 模块 spinner（首次 ~500ms；命中 lru_cache 后 ~0ms）
    #   step 3: render 内容 spinner（实际跑仿真期间持续转）
    # 全部完成后 banner 清空，tab 内容自然填充。
    _loading_banner = st.empty()
    _loading_banner.info(
        f"⏳ **{_label}**:加载中…  "
        f"首次切换会加载 plotly / 仿真器(~0.5-3s),后续切换瞬时。"
    )
    _plog(f"app.py: nav done, about to lazy-import tab module '{_mod_name}'")
    with st.spinner(f"📦 import {_mod_name} 模块…"):
        _render_fn = _load_render(_mod_name)
    _plog(f"app.py: tab module '{_mod_name}' imported")

    _loading_banner.empty()  # 清掉 banner,把屏幕让给 tab 内容

    # render 内部可能很慢(overview/sweep/strategy 跑多个仿真),用 spinner 持续
    # 显示,避免用户以为卡住。spinner 在 render 退出时自动消失。
    with st.spinner(f"🧮 渲染 **{_label}**…"):
        _render_fn(key_prefix=_active_kp)
    _plog(f"app.py: tab '{_mod_name}' render() returned (first paint done)")
