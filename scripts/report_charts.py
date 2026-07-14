from __future__ import annotations

import csv
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from report_common import short_model_name


W = 2600
H = 1700
PAD = 80
BG = (255, 255, 255)
FG = (28, 33, 40)
MUTED = (100, 112, 128)
GRID = (225, 230, 236)
BLUE = (39, 110, 241)
TEAL = (16, 150, 136)
ORANGE = (238, 137, 45)
RED = (215, 82, 82)
PURPLE = (126, 87, 194)


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    candidates = [
        "C:/Windows/Fonts/msyhbd.ttc" if bold else "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/simhei.ttf",
        "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


FONT_TITLE = _font(34, True)
FONT_SUBTITLE = _font(22)
FONT_LABEL = _font(18)
FONT_SMALL = _font(15)
FONT_BOLD = _font(18, True)


def _font_for(size: int, scale: float = 1.0, bold: bool = False):
    return _font(max(10, int(size * scale)), bold)


def _read_rows(csv_path: Path) -> list[dict]:
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _num(row: dict, key: str) -> float:
    return float(row[key])


def _short_name(name: str) -> str:
    return short_model_name(name)


def _text(draw: ImageDraw.ImageDraw, xy, text: str, font, fill=FG, anchor=None):
    draw.text(xy, text, font=font, fill=fill, anchor=anchor)


def _nice_max(value: float) -> float:
    if value <= 0:
        return 1.0
    exp = math.floor(math.log10(value))
    base = 10**exp
    for m in (1, 2, 5, 10):
        if value <= m * base:
            return m * base
    return 10 * base


def _bar_chart_panel(
    img: Image.Image,
    rows: list[dict],
    key: str,
    title: str,
    unit: str,
    box: tuple[int, int, int, int],
    color=BLUE,
    lower_is_better: bool = False,
) -> None:
    """Draw a metrics-grid panel at its final size to avoid blurry downscaling."""
    d = ImageDraw.Draw(img)
    x0, y0, x1, y1 = box
    w = x1 - x0
    h = y1 - y0
    scale = min(w / 1100, h / 720)

    title_font = _font_for(28, scale, True)
    subtitle_font = _font_for(17, scale)
    label_font = _font_for(16, scale)
    small_font = _font_for(13, scale)
    bold_font = _font_for(15, scale, True)

    pad_x = max(28, int(40 * scale))
    pad_y = max(28, int(34 * scale))
    label_w = max(260, int(w * 0.32))
    left = x0 + pad_x + label_w
    right = x1 - pad_x
    top = y0 + pad_y + int(82 * scale)
    bottom = y1 - pad_y - int(36 * scale)
    chart_w = max(1, right - left)

    _text(d, (x0 + pad_x, y0 + pad_y), title, title_font)
    note = "数值越低越好" if lower_is_better else "数值越高越好"
    _text(d, (x0 + pad_x, y0 + pad_y + int(38 * scale)), note, subtitle_font, MUTED)

    values = [_num(r, key) for r in rows]
    max_v = _nice_max(max(values) * 1.08)
    for i in range(6):
        x = left + chart_w * i / 5
        d.line([(x, top), (x, bottom)], fill=GRID, width=max(1, int(scale)))
        _text(d, (x, bottom + int(12 * scale)), f"{max_v * i / 5:.0f}", small_font, MUTED, "ma")

    gap = max(12, int(18 * scale))
    bar_h = max(20, int((bottom - top - gap * (len(rows) - 1)) / max(len(rows), 1)))
    bar_h = min(bar_h, max(36, int(46 * scale)))
    for idx, row in enumerate(rows):
        y = top + idx * (bar_h + gap)
        value = _num(row, key)
        bar_w = chart_w * value / max_v
        _text(d, (x0 + pad_x, y + bar_h / 2), _short_name(row["model"]), label_font, FG, "lm")
        d.rounded_rectangle((left, y, left + bar_w, y + bar_h), radius=max(5, int(8 * scale)), fill=color)
        label_x = min(left + bar_w + int(10 * scale), right - int(86 * scale))
        _text(d, (label_x, y + bar_h / 2), f"{value:.1f}{unit}", bold_font, FG, "lm")

    d.line([(left, bottom), (right, bottom)], fill=GRID, width=max(1, int(2 * scale)))


def _bar_chart(
    rows: list[dict],
    key: str,
    title: str,
    unit: str,
    out_path: Path,
    color=BLUE,
    lower_is_better: bool = False,
) -> None:
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    _text(d, (PAD, 44), title, FONT_TITLE)
    note = "数值越低越好" if lower_is_better else "数值越高越好"
    _text(d, (PAD, 86), note, FONT_SUBTITLE, MUTED)

    left = 360
    right = W - PAD
    top = 140
    bottom = H - 80
    chart_w = right - left
    values = [_num(r, key) for r in rows]
    max_v = _nice_max(max(values) * 1.08)

    for i in range(6):
        x = left + chart_w * i / 5
        d.line([(x, top), (x, bottom)], fill=GRID, width=1)
        _text(d, (x, bottom + 12), f"{max_v * i / 5:.0f}", FONT_SMALL, MUTED, "ma")

    gap = 28
    bar_h = max(34, int((bottom - top - gap * (len(rows) - 1)) / len(rows)))
    for idx, row in enumerate(rows):
        y = top + idx * (bar_h + gap)
        value = _num(row, key)
        bar_w = chart_w * value / max_v
        _text(d, (PAD, y + bar_h / 2), _short_name(row["model"]), FONT_LABEL, FG, "lm")
        d.rounded_rectangle((left, y, left + bar_w, y + bar_h), radius=8, fill=color)
        _text(
            d,
            (left + bar_w + 12, y + bar_h / 2),
            f"{value:.1f}{unit}",
            FONT_BOLD,
            FG,
            "lm",
        )

    d.line([(left, bottom), (right, bottom)], fill=GRID, width=2)
    img.save(out_path)


def _metrics_grid(rows: list[dict], out_path: Path) -> None:
    specs = [
        ("iter_time_ms", "单 iter 时间", " ms", ORANGE, True),
        ("mfu_bf16_pct", "MFU BF16", "%", BLUE, False),
        ("native_mfu_pct", "native MFU", "%", TEAL, False),
        ("mbu_pct", "MBU", "%", PURPLE, False),
    ]
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    _text(d, (PAD, 50), "核心指标对比", FONT_TITLE)
    _text(d, (PAD, 94), "iter_time、MFU、native MFU、MBU", FONT_SUBTITLE, MUTED)

    panel_gap = 44
    panel_w = (W - PAD * 2 - panel_gap) // 2
    panel_h = (H - 170 - panel_gap - PAD) // 2
    positions = [
        (PAD, 150),
        (PAD + panel_w + panel_gap, 150),
        (PAD, 150 + panel_h + panel_gap),
        (PAD + panel_w + panel_gap, 150 + panel_h + panel_gap),
    ]
    for (key, title, unit, color, lower), (x, y) in zip(specs, positions):
        _bar_chart_panel(
            img,
            rows,
            key,
            title,
            unit,
            (x, y, x + panel_w, y + panel_h),
            color=color,
            lower_is_better=lower,
        )
    img.save(out_path)


def _busy_share(rows: list[dict], out_path: Path) -> None:
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    _text(d, (PAD, 44), "计算/通信忙碌占比", FONT_TITLE)
    _text(d, (PAD, 86), "占比来自 timeline busy time，按 PP 归一", FONT_SUBTITLE, MUTED)

    left = 360
    right = W - PAD
    top = 150
    bar_h = 50
    gap = 58
    chart_w = right - left
    for idx, row in enumerate(rows):
        y = top + idx * (bar_h + gap)
        comp = _num(row, "compute_busy_share_pct")
        comm = _num(row, "comm_busy_share_pct")
        comp_w = chart_w * comp / 100
        _text(d, (PAD, y + bar_h / 2), _short_name(row["model"]), FONT_LABEL, FG, "lm")
        d.rounded_rectangle((left, y, right, y + bar_h), radius=8, fill=(238, 241, 245))
        d.rounded_rectangle((left, y, left + comp_w, y + bar_h), radius=8, fill=BLUE)
        d.rounded_rectangle((left + comp_w, y, right, y + bar_h), radius=8, fill=ORANGE)
        _text(d, (left + 12, y + bar_h / 2), f"计算 {comp:.1f}%", FONT_BOLD, (255, 255, 255), "lm")
        _text(d, (right - 12, y + bar_h / 2), f"通信 {comm:.1f}%", FONT_BOLD, (255, 255, 255), "rm")

    legend_y = H - 70
    d.rectangle((PAD, legend_y, PAD + 28, legend_y + 18), fill=BLUE)
    _text(d, (PAD + 38, legend_y + 9), "计算", FONT_LABEL, FG, "lm")
    d.rectangle((PAD + 120, legend_y, PAD + 148, legend_y + 18), fill=ORANGE)
    _text(d, (PAD + 158, legend_y + 9), "通信", FONT_LABEL, FG, "lm")
    img.save(out_path)


def _latency_breakdown(rows: list[dict], out_path: Path) -> None:
    keys = [
        ("exposed_compute_ms", "计算", BLUE),
        ("exposed_comm_ms", "通信", ORANGE),
        ("hbm_contention_busy_ms", "HBM争用", PURPLE),
        ("straggler_ms", "拖尾", RED),
    ]
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    _text(d, (PAD, 44), "时间分量对比", FONT_TITLE)
    _text(d, (PAD, 86), "单位 ms；计算/通信为 timeline busy，不要求相加等于 iter_time", FONT_SUBTITLE, MUTED)

    left = 360
    right = W - PAD
    top = 150
    bottom = H - 140
    chart_w = right - left
    max_v = _nice_max(max(_num(r, k) for r in rows for k, _, _ in keys) * 1.08)
    for i in range(6):
        x = left + chart_w * i / 5
        d.line([(x, top), (x, bottom)], fill=GRID, width=1)
        _text(d, (x, bottom + 12), f"{max_v * i / 5:.0f}", FONT_SMALL, MUTED, "ma")

    group_gap = 34
    bar_gap = 7
    bar_h = 16
    group_h = len(keys) * bar_h + (len(keys) - 1) * bar_gap
    needed = len(rows) * group_h + (len(rows) - 1) * group_gap
    available = bottom - top
    stride = (available - group_h) / max(len(rows) - 1, 1)
    if needed > available:
        stride = group_h + max(10, (available - len(rows) * group_h) / max(len(rows) - 1, 1))
    for idx, row in enumerate(rows):
        y0 = top + idx * stride
        _text(d, (PAD, y0 + group_h / 2), _short_name(row["model"]), FONT_LABEL, FG, "lm")
        for j, (key, label, color) in enumerate(keys):
            y = y0 + j * (bar_h + bar_gap)
            value = _num(row, key)
            bar_w = chart_w * value / max_v
            d.rounded_rectangle((left, y, left + bar_w, y + bar_h), radius=5, fill=color)
            if bar_w > 46:
                _text(d, (left + bar_w + 10, y + bar_h / 2), f"{value:.0f}", FONT_SMALL, FG, "lm")

    legend_x = PAD
    legend_y = H - 70
    for label, color in [(label, color) for _, label, color in keys]:
        d.rectangle((legend_x, legend_y, legend_x + 26, legend_y + 16), fill=color)
        _text(d, (legend_x + 36, legend_y + 8), label, FONT_LABEL, FG, "lm")
        legend_x += 170
    img.save(out_path)


def _memory(rows: list[dict], out_path: Path) -> None:
    _bar_chart(
        rows,
        "memory_peak_gb",
        "单 die 显存峰值",
        " GB",
        out_path,
        TEAL,
        lower_is_better=True,
    )


def add_charts_to_report(csv_path: Path, md_path: Path, title: str, prefix: str) -> list[Path]:
    rows = _read_rows(csv_path)
    chart_paths = [
        md_path.parent / f"{prefix}_metrics.png",
        md_path.parent / f"{prefix}_busy_share.png",
        md_path.parent / f"{prefix}_latency_breakdown.png",
        md_path.parent / f"{prefix}_memory.png",
    ]
    _metrics_grid(rows, chart_paths[0])
    _busy_share(rows, chart_paths[1])
    _latency_breakdown(rows, chart_paths[2])
    _memory(rows, chart_paths[3])

    section = [
        "<!-- charts:start -->",
        f"## {title}",
        "",
        f"![核心指标对比]({chart_paths[0].name})",
        "",
        f"![计算/通信忙碌占比]({chart_paths[1].name})",
        "",
        f"![时间分量对比]({chart_paths[2].name})",
        "",
        f"![显存峰值对比]({chart_paths[3].name})",
        "",
        "<!-- charts:end -->",
        "",
    ]

    text = md_path.read_text(encoding="utf-8")
    start = text.find("<!-- charts:start -->")
    end = text.find("<!-- charts:end -->")
    if start != -1 and end != -1:
        end += len("<!-- charts:end -->")
        text = text[:start] + "\n".join(section).rstrip() + text[end:]
    else:
        marker = "\nCSV: `"
        insert = "\n".join(section)
        if marker in text:
            text = text.replace(marker, "\n" + insert + marker.lstrip(), 1)
        else:
            text = text.rstrip() + "\n\n" + insert
    md_path.write_text(text, encoding="utf-8")
    return chart_paths
