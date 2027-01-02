"""Chạy thử các tool thị giác trên một số biểu đồ của mỗi loại để tìm tool lỗi (không nạp MLLM).

Trong ChartAgent, tham số của tool (tên chú giải, nhãn trục, hướng cột...) lấy từ metadata và từ suy luận của MLLM.
Ở đây chúng được lấy từ cache metadata của notebook 06 (nếu có), nếu không thì suy từ OCR và màu trên ảnh.

Định tuyến được coi là luôn đúng: loại biểu đồ lấy theo nhãn của dataset, và mỗi loại CHỈ chạy các tool dành cho nó
(`TOOLS_BY_FAMILY`, theo ví dụ ICL trong `icl_examples.py` và chiến lược trong `chart_types.py`).

Mỗi lời gọi nhận một trạng thái:
- "ok": chạy xong và không vi phạm luật kiểm tra nào (vẫn nên nhìn ảnh kiểm chứng: kết quả sai mà hợp lý thì luật
  không bắt được);
- "suspect": chạy xong nhưng kết quả đáng ngờ (rỗng, màu xám, mốc trục không tuyến tính, giá trị ngoài trục...);
- "error": ném ngoại lệ;
- "skipped": không gọi được vì thiếu đầu vào (bước trước lỗi hoặc không suy được).

Usage:
    from src.experiments.tool_check import run_tool_check, select_images
    picked = select_images(samples, n_per_type=3)
    results = run_tool_check(picked)                 # cần configure_from_config(cfg, lang) trước
"""

from __future__ import annotations

import json
import random
import re
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image

from src.prompts.chart_types import canonicalize_chart_type, chart_family
from src.tools import (analyze_radial_geometry, annotate_legend, arithmetic, axis_localizer, capture_tool_calls,
                       clean_chart_image, compute_bar_height, compute_boxplot_entity, compute_segment_area,
                       configure_tool_cache, estimate_radial_value, get_bar, get_boxplot, get_edgepoints,
                       get_heatmap_cells, get_marker_rgb, get_radial, get_ring_sectors, interpolate_pixel_to_value, segment_and_mark,
                       use_chart_layout)
from src.tools.image_utils import estimate_background_color, is_grayish, to_rgb_array
from src.tools.models_loader import get_vision_registry
from src.tools.text_utils import normalize_label, parse_tick_value
from src.tools.tracing import summarize_value

STATUSES = ("ok", "suspect", "error", "skipped")

_LEGEND = (annotate_legend, get_marker_rgb)
_POINTS = (get_edgepoints, axis_localizer, interpolate_pixel_to_value)
_RADIAL_TOOLS = _LEGEND + (get_radial, analyze_radial_geometry, estimate_radial_value)
# compute_bar_height / compute_boxplot_entity gọi axis_localizer bên trong, nên bước trục được kiểm riêng cho dễ tìm lỗi
_BOX_TOOLS = (get_boxplot, axis_localizer, compute_boxplot_entity)

# Tool của từng họ biểu đồ. Họ không có trong bảng (funnel, other) không có tool chuyên biệt lẫn ví dụ ICL.
TOOLS_BY_FAMILY: dict[str, tuple[Callable[..., Any], ...]] = {
    "bar": _LEGEND + (clean_chart_image, get_bar, axis_localizer, compute_bar_height),
    "histogram": _LEGEND + (clean_chart_image, get_bar, axis_localizer, compute_bar_height),
    "stacked_bar": _LEGEND + (get_bar, axis_localizer, compute_bar_height),
    "line": _LEGEND + _POINTS,
    "area": _LEGEND + _POINTS + (arithmetic,),
    "scatter": _LEGEND + _POINTS,
    "bubble": _LEGEND + _POINTS + (compute_segment_area, segment_and_mark),
    "pie": _LEGEND + (clean_chart_image, get_ring_sectors, compute_segment_area, arithmetic),
    "treemap": (clean_chart_image, segment_and_mark, compute_segment_area, arithmetic),
    "box": _BOX_TOOLS,
    "candlestick": _BOX_TOOLS,
    "radial": _RADIAL_TOOLS,
    "radar": _RADIAL_TOOLS,
    "combination": _LEGEND + _POINTS + (get_bar, compute_bar_height),
    "heatmap": (get_heatmap_cells, segment_and_mark),
}
_RADIAL = {"radial", "radar"}


def tools_for(family: str, key: str = "") -> tuple[Callable[..., Any], ...]:
    """Các tool được kiểm cho một loại biểu đồ (họ không có tool chuyên biệt: chỉ phân đoạn theo mask).

    Args:
        family: Họ biểu đồ.
        key: Khóa loại chuẩn; "ring" thêm segment_and_mark (chiến lược cho biểu đồ nhiều vòng).

    Returns:
        Bộ các hàm tool.
    """
    tools = TOOLS_BY_FAMILY.get(family, (segment_and_mark,))
    return tools + (segment_and_mark,) if key == "ring" else tools


@dataclass
class CheckCall:
    """Một lần gọi (hoặc bỏ qua) tool.

    Attributes:
        tool: Tên tool.
        step: Mô tả ngắn lần gọi (màu nào, nhãn nào).
        status: "ok" | "suspect" | "error" | "skipped".
        note: Lý do đáng ngờ / lỗi / bỏ qua.
        args: Tham số đã tóm tắt.
        result: Kết quả đã tóm tắt.
        trace: Traceback khi lỗi.
        duration_sec: Thời gian chạy.
        images: Ảnh kiểm chứng (chú thích, ảnh đã thu nhỏ).
    """

    tool: str
    step: str = ""
    status: str = "ok"
    note: str = ""
    args: dict[str, str] = field(default_factory=dict)
    result: str = ""
    trace: str = ""
    duration_sec: float = 0.0
    images: list[tuple[str, Image.Image]] = field(default_factory=list)


@dataclass
class ImageCheck:
    """Kết quả kiểm tra một ảnh.

    Attributes:
        name: Tên file ảnh.
        chart_type: Loại biểu đồ theo dataset.
        family: Họ biểu đồ (quyết định chuỗi tool).
        annotated: Biểu đồ có in số hay không.
        image: Ảnh gốc đã thu nhỏ (để hiển thị).
        inputs: Đầu vào đã dùng cho tool (kèm nguồn: metadata hay tự suy).
        calls: Các lời gọi tool.
        notes: Kiểm tra cấp ảnh (vd tổng phần trăm biểu đồ tròn).
        error: Lỗi ngoài tool (vd không mở được ảnh).
    """

    name: str
    chart_type: str
    family: str
    annotated: bool | None = None
    image: Image.Image | None = None
    inputs: dict[str, Any] = field(default_factory=dict)
    calls: list[CheckCall] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    error: str = ""

    def count(self, status: str) -> int:
        """Số lời gọi có trạng thái `status`."""
        return sum(c.status == status for c in self.calls)


def _shrink(image: Image.Image, max_side: int) -> Image.Image:
    """Bản sao RGB thu nhỏ để giữ RAM và kích thước báo cáo."""
    out = image.convert("RGB")
    out.thumbnail((max_side, max_side))
    return out


def _result_images(value: Any) -> list[Image.Image]:
    """Mọi ảnh PIL nằm trong giá trị trả về của tool."""
    if isinstance(value, Image.Image):
        return [value]
    if isinstance(value, (tuple, list)):
        return [v for v in value if isinstance(v, Image.Image)]
    return []


class _Checker:
    """Gọi tool cho một ảnh và ghi lại trạng thái từng lời gọi."""

    def __init__(self, result: ImageCheck, image_side: int):
        """Args: result = nơi ghi; image_side = cạnh dài tối đa của ảnh lưu lại."""
        self.result = result
        self.image_side = image_side

    def call(self, fn: Callable[..., Any], step: str, *args: Any,
             check: Callable[[Any], str | None] | None = None, **kwargs: Any) -> Any:
        """Gọi một tool, không để lỗi làm dừng việc kiểm tra.

        Args:
            fn: Tool.
            step: Mô tả lần gọi.
            *args: Tham số vị trí của tool.
            check: Hàm nhận kết quả, trả chuỗi lý do nếu đáng ngờ.
            **kwargs: Tham số từ khóa của tool.

        Returns:
            Kết quả của tool hoặc None nếu lỗi.
        """
        record = CheckCall(tool=fn.__name__, step=step)
        out: Any = None
        t0 = time.perf_counter()
        with capture_tool_calls() as log:
            try:
                out = fn(*args, **kwargs)
                record.result = summarize_value(out, 500)
            except Exception as exc:  # noqa: BLE001 - mục đích của notebook là thu mọi lỗi
                record.status = "error"
                record.note = f"{type(exc).__name__}: {exc}"[:600]
                record.trace = traceback.format_exc()[-4000:]
        record.duration_sec = round(time.perf_counter() - t0, 3)
        visuals: list[tuple[str, Image.Image]] = []
        if log.calls:
            record.args = log.calls[0].args
            visuals = list(log.calls[0].visuals)
        if not visuals:
            visuals = [(f"{fn.__name__}: ảnh trả về", im) for im in _result_images(out)]
        record.images = [(cap, _shrink(im, self.image_side)) for cap, im in visuals]
        if record.status == "ok" and check is not None:
            try:
                reason = check(out)
            except Exception as exc:  # noqa: BLE001 - kết quả sai kiểu cũng là dấu hiệu lỗi
                reason = f"không kiểm tra được kết quả ({type(exc).__name__}: {exc})"
            if reason:
                record.status, record.note = "suspect", reason
        self.result.calls.append(record)
        return out

    def skip(self, fn: Callable[..., Any], step: str, reason: str) -> None:
        """Ghi một tool không gọi được."""
        self.result.calls.append(CheckCall(tool=fn.__name__, step=step, status="skipped", note=reason))


# ----------------------------------------------------------------------------------------------
# Suy đầu vào cho tool
# ----------------------------------------------------------------------------------------------
def _legend_names(legend: Any) -> list[str]:
    """Chú giải (list / dict / chuỗi trong metadata) thành danh sách tên."""
    if not legend:
        return []
    if isinstance(legend, str):
        return [legend]
    if isinstance(legend, dict):
        names: list[str] = []
        for key, value in legend.items():
            names += [str(v) for v in value] if isinstance(value, (list, tuple)) else [str(key)]
        return names
    return [str(x) for x in legend if str(x).strip()]


def _numbers(tickers: Any) -> list[float]:
    """Các mốc đọc được thành số."""
    values = [parse_tick_value(str(t)) for t in (tickers or [])]
    return [v for v in values if v is not None]


def _ocr_lines(image: Image.Image) -> list[Any]:
    """OCR mức dòng của ảnh (rỗng nếu OCR lỗi; lỗi OCR được báo ở phần kiểm tra môi trường)."""
    try:
        return get_vision_registry().run_ocr(image, level="line")
    except Exception:  # noqa: BLE001
        return []


def guess_orientation(image: Image.Image) -> str:
    """Đoán hướng cột: "horizontal" nếu mốc số nằm ở hàng đáy chứ không ở cột trái."""
    w, h = image.size
    left = bottom = 0
    for det in _ocr_lines(image):
        if parse_tick_value(det.text) is None:
            continue
        cx, cy = (det.bbox[0] + det.bbox[2]) / 2, (det.bbox[1] + det.bbox[3]) / 2
        if cx < 0.2 * w and cy < 0.85 * h:
            left += 1
        elif cy > 0.75 * h:
            bottom += 1
    return "horizontal" if left < 2 and bottom >= 3 else "vertical"


def guess_labels(image: Image.Image, where: str, exclude: list[str]) -> list[str]:
    """Đoán nhãn hạng mục từ OCR.

    Args:
        image: Ảnh biểu đồ.
        where: "bottom" (hàng nhãn dưới trục x), "left" (cột nhãn của thanh ngang) hoặc "around" (radar/rose).
        exclude: Chuỗi cần bỏ (tên chú giải, tiêu đề).

    Returns:
        Danh sách nhãn theo thứ tự trên ảnh.
    """
    w, h = image.size
    skip = {normalize_label(x) for x in exclude if x}
    dets = [d for d in _ocr_lines(image) if normalize_label(d.text) not in skip and d.text.strip()]
    centers = [((d.bbox[0] + d.bbox[2]) / 2, (d.bbox[1] + d.bbox[3]) / 2, d.text.strip()) for d in dets]
    if where == "left":
        return [t for x, y, t in sorted(centers, key=lambda c: c[1]) if x < 0.3 * w and 0.1 * h < y < 0.92 * h]
    if where == "around":
        return [t for x, y, t in centers if 0.12 * h < y < 0.92 * h and parse_tick_value(t) is None and len(t) > 1]
    rows: list[list[tuple[float, float, str]]] = []
    for item in sorted((c for c in centers if c[1] > 0.6 * h), key=lambda c: c[1]):
        if rows and abs(item[1] - rows[-1][-1][1]) <= 0.025 * h:
            rows[-1].append(item)
        else:
            rows.append([item])
    if not rows:
        return []
    best = max(rows, key=len)
    return [t for _, _, t in sorted(best)]


def pick_labels(labels: list[str], n: int) -> list[str]:
    """Chọn `n` nhãn rải đều (tránh hai nhãn ở mép)."""
    if len(labels) <= n:
        return list(labels)
    return [labels[(i + 1) * len(labels) // (n + 1)] for i in range(n)]


def image_colors(image: Image.Image, k: int = 3) -> list[tuple[int, int, int]]:
    """Các màu không xám chiếm nhiều diện tích nhất (dùng khi không lấy được màu từ chú giải)."""
    arr = to_rgb_array(image)
    px = arr.reshape(-1, 3).astype(np.int32)
    bg = np.array(estimate_background_color(arr), dtype=np.int32)
    keep = (np.linalg.norm(px - bg, axis=1) > 40) & ((px.max(axis=1) - px.min(axis=1)) > 30)
    px = px[keep]
    if len(px) == 0:
        return []
    keys = (px // 32) @ np.array([64, 8, 1])
    values, counts = np.unique(keys, return_counts=True)
    colors: list[tuple[int, int, int]] = []
    for i in np.argsort(counts)[::-1]:
        if counts[i] < 0.003 * arr.shape[0] * arr.shape[1] or len(colors) >= k:
            break
        rgb = tuple(int(c) for c in np.median(px[keys == values[i]], axis=0))
        if all(np.linalg.norm(np.subtract(rgb, c)) > 40 for c in colors):
            colors.append(rgb)
    return colors


# ----------------------------------------------------------------------------------------------
# Luật phát hiện kết quả đáng ngờ
# ----------------------------------------------------------------------------------------------
def _check_axis(out: tuple[list[float], list[int]], axis: str, tickers: Any) -> str | None:
    """Mốc trục: đủ số lượng, đúng chiều, tuyến tính, khớp mốc trong metadata."""
    values, pixels = out
    if len(values) < 3:
        return f"chỉ tìm được {len(values)} mốc (dễ sai nếu một mốc OCR nhầm)"
    steps = np.diff(pixels)                     # values đã sắp tăng dần
    wrong = steps >= 0 if axis != "x" else steps <= 0
    if wrong.any():
        return f"tọa độ pixel không đơn điệu theo giá trị: {list(zip(values, pixels))}"
    fit = np.polyval(np.polyfit(pixels, values, 1), pixels)
    span = (max(values) - min(values)) or 1.0
    worst = float(np.max(np.abs(fit - values)))
    if worst > 0.02 * span:
        return f"mốc không tuyến tính, lệch tối đa {worst:.3g} trên dải {span:.3g} (OCR đọc nhầm mốc?)"
    expected = _numbers(tickers)
    if expected:
        unknown = [v for v in values if min(abs(v - e) for e in expected) > 1e-6]
        if unknown:
            return f"mốc {unknown} không có trong metadata {expected}"
    return None


def _check_in_range(value: float, axis: tuple[list[float], list[int]] | None) -> str | None:
    """Giá trị phải nằm trong (hoặc sát) dải trục."""
    if not np.isfinite(value):
        return f"giá trị không hữu hạn: {value}"
    if not axis:
        return None
    lo, hi = min(axis[0]), max(axis[0])
    margin = 0.1 * ((hi - lo) or 1.0)
    if not min(lo, 0) - margin <= value <= hi + margin:
        return f"giá trị {value:.4g} nằm ngoài dải trục [{lo}, {hi}]"
    return None


def _check_bar(box: Any, image: Image.Image) -> str | None:
    """Hộp cột phải có và có kích thước hợp lý."""
    if box is None:
        return "không tìm thấy cột (trả về None)"
    _, _, w, h = box
    if w < 3 or h < 3:
        return f"hộp quá nhỏ {tuple(box)}"
    if w * h > 0.5 * image.width * image.height:
        return f"hộp chiếm hơn nửa ảnh {tuple(box)} (lấy nhầm nền?)"
    return None


def _check_heatmap(out: tuple[Image.Image, dict]) -> str | None:
    """Đánh dấu đáng ngờ khi tên hàng/cột phải đặt tạm hoặc không có giá trị thật.

    Args:
        out: Kết quả get_heatmap_cells.

    Returns:
        Lý do, hoặc None.
    """
    table = out[1]
    if table["rows"][0] == "row0" or table["cols"][0] == "col0":
        return "số nhãn không khớp số ô: tên hàng/cột đặt tạm"
    if table["source"] != "color_bar":
        return f"chỉ có thứ tự màu (source={table['source']})"
    return None


def _check_rings(out: tuple[Image.Image, list]) -> str | None:
    """Đánh dấu đáng ngờ khi còn múi không đặt được tên.

    Args:
        out: Kết quả get_ring_sectors.

    Returns:
        Lý do, hoặc None.
    """
    unnamed = sum(name.startswith("rgb(") for ring in out[1] for name in ring["values"])
    return f"{unnamed} múi không khớp tên chú giải" if unnamed else None


def _check_boxplot_values(values: dict[str, float]) -> str | None:
    """min <= q1 <= median <= q3 <= max."""
    order = [values[k] for k in ("min", "q1", "median", "q3", "max") if k in values]
    tolerance = 0.01 * (max(order) - min(order) or 1.0) if order else 0.0
    if any(b < a - tolerance for a, b in zip(order, order[1:])):
        return f"thứ tự min <= q1 <= median <= q3 <= max bị vi phạm: {values}"
    return None


# ----------------------------------------------------------------------------------------------
# Chuỗi tool của một ảnh
# ----------------------------------------------------------------------------------------------
def check_image(image: Image.Image, chart_type: str, metadata: dict[str, Any] | None = None, name: str = "",
                annotated: bool | None = None, max_series: int = 3, n_labels: int = 2,
                image_side: int = 800) -> ImageCheck:
    """Chạy các tool dành cho loại biểu đồ trên một ảnh.

    Args:
        image: Ảnh biểu đồ.
        chart_type: Loại biểu đồ theo dataset.
        metadata: Metadata đã trích (tùy chọn): legend, title, *_tickers, chart_type_canonical.
        name: Tên ảnh để báo cáo.
        annotated: Biểu đồ có in số.
        max_series: Số chuỗi/màu tối đa được đo.
        n_labels: Số nhãn trục được thử.
        image_side: Cạnh dài tối đa của ảnh lưu vào kết quả.

    Returns:
        ImageCheck.
    """
    image = image.convert("RGB")
    meta = metadata or {}
    key = canonicalize_chart_type(chart_type)          # theo nhãn dataset: định tuyến luôn đúng
    family = chart_family(key)
    tools = tools_for(family, key)
    result = ImageCheck(name=name, chart_type=chart_type, family=family, annotated=annotated,
                        image=_shrink(image, image_side))
    run = _Checker(result, image_side)
    source = "metadata" if meta else "tự suy"

    # --- chú giải, màu ---
    names = _legend_names(meta.get("legend"))
    expected = len(names)

    def legend_check(out: Any) -> str | None:
        mapping = out[2]
        if not mapping:
            return "không tìm thấy mục chú giải nào" + (f" (metadata có: {names})" if names else "")
        if expected and len(mapping) < expected:
            found = {v[0] for v in mapping.values()}
            return f"thiếu mục chú giải: {[n for n in names if n not in found]}"
        return None

    legend_image, mapping = image, {}
    if annotate_legend in tools:
        legend_out = run.call(annotate_legend, "định vị chú giải", image, names or None, check=legend_check)
        if legend_out:
            legend_image, mapping = legend_out[0], legend_out[2]
    series: list[tuple[str, tuple[int, int, int]]] = []
    limit = 10 if family == "pie" else max_series

    def marker_check(rgb: Any) -> str | None:
        same = [n for n, c in series if np.linalg.norm(np.subtract(rgb, c)) <= 12]
        if same:
            return f"trùng màu với mục {same[0]!r}"
        if is_grayish(rgb):
            return f"màu xám/đen {tuple(rgb)}: có thể lấy nhầm chữ (trừ biểu đồ đơn sắc)"
        return None

    if get_marker_rgb not in tools:
        pass
    elif mapping:
        for idx in list(mapping)[:limit]:
            rgb = run.call(get_marker_rgb, f"mục #{idx} {mapping[idx][0]!r}", legend_image, mapping,
                           label_of_interest=idx, check=marker_check)
            if rgb is not None:
                series.append((mapping[idx][0], tuple(rgb)))
    else:  # get_marker_rgb chỉ đọc trong chú giải đã tìm được: mapping rỗng thì không gọi
        run.skip(get_marker_rgb, "lấy màu chuỗi", "không có chú giải (biểu đồ một chuỗi hoặc không định vị được)")
    color_source = "chú giải"
    if not series:
        series = [(f"màu trội {i + 1}", c) for i, c in enumerate(image_colors(image, max_series))]
        color_source = "màu trội trên ảnh"

    # --- làm sạch, phân đoạn ---
    title = str(meta.get("title") or "") or None
    erase = names or [v[0] for v in (mapping or {}).values()] or None

    def clean_check(out: Image.Image) -> str | None:
        if out.size != image.size:
            return "đổi kích thước ảnh (tọa độ bị lệch)"
        if (title or erase) and np.array_equal(np.array(out), np.array(image)):
            return "không che được gì dù có tiêu đề/chú giải"
        return None

    cleaned, masks = image, []
    if clean_chart_image in tools:
        out = run.call(clean_chart_image, "che tiêu đề + chú giải", image, title=title, legend=erase,
                       check=clean_check)
        cleaned = out if out is not None else image
    if segment_and_mark in tools:
        seg = run.call(segment_and_mark, "phân đoạn", cleaned,
                       check=lambda o: "không có mask nào" if not o[1] else None)
        masks = seg[1] if seg else []

    # --- trục, nhãn ---
    orientation = "vertical"
    if family in {"bar", "stacked_bar", "histogram", "box"}:
        # dataset không ghi hướng cột: theo metadata nếu nó nói ngang, còn lại suy từ vị trí các mốc số
        horizontal = key == "bar_horizontal" or meta.get("chart_type_canonical") == "bar_horizontal"
        orientation = "horizontal" if horizontal else guess_orientation(image)
    exclude = names + [v[0] for v in (mapping or {}).values()] + ([title] if title else [])
    ticker_key = "y_axis_tickers" if orientation == "horizontal" else "x_axis_tickers"
    labels = [str(t) for t in (meta.get(ticker_key) or [])]
    label_source = "metadata"
    if not labels:
        where = "around" if family in _RADIAL else ("left" if orientation == "horizontal" else "bottom")
        # chú giải tự dò có thể bắt nhầm nhãn trục: loại hết thì thử lại, chỉ bỏ tên chú giải của metadata và tiêu đề
        labels = guess_labels(image, where, exclude) or guess_labels(image, where, names + [title or ""])
        label_source = "OCR"
    chosen = pick_labels(labels, n_labels)
    result.inputs = {
        "tool được kiểm": [t.__name__ for t in tools],
        "nguồn metadata": source, "họ biểu đồ": family, "hướng": orientation,
        "chú giải (metadata)": names, "tiêu đề": title or "",
        f"màu ({color_source})": [f"{n}: {c}" for n, c in series],
        f"nhãn thử ({label_source})": chosen,
    }

    axes: dict[str, tuple[list[float], list[int]]] = {}
    if axis_localizer in tools:
        wanted = {"scatter": ["x", "y"], "bubble": ["x", "y"], "combination": ["y", "right_y"]}.get(
            family, ["x" if orientation == "horizontal" else "y"])
        for axis in wanted:
            tickers = meta.get({"x": "x_axis_tickers", "y": "y_axis_tickers", "right_y": "right_y_axis_tickers"}[axis])
            out = run.call(axis_localizer, f"trục {axis}", image, axis, axis_tickers=tickers or None,
                           check=lambda o, a=axis, t=tickers: _check_axis(o, a, t))
            if out is None:
                if interpolate_pixel_to_value in tools:
                    run.skip(interpolate_pixel_to_value, f"trục {axis}", "axis_localizer lỗi")
                continue
            axes[axis] = out
            if interpolate_pixel_to_value not in tools:
                continue
            values, pixels = out
            mid = (pixels[0] + pixels[-1]) / 2.0
            run.call(interpolate_pixel_to_value, f"trục {axis}, giữa hai mốc ngoài cùng", mid, values, pixels,
                     check=lambda v, o=out: _check_in_range(v, o))

    _measure(run, result, image, cleaned, family, orientation, series, chosen, masks, axes, meta)
    return result


def _measure(run: _Checker, result: ImageCheck, image: Image.Image, cleaned: Image.Image, family: str,
             orientation: str, series: list, labels: list[str], masks: list, axes: dict, meta: dict) -> None:
    """Phần đo giá trị theo họ biểu đồ (xem `check_image`)."""
    y_tickers = meta.get("y_axis_tickers") or None
    x_tickers = meta.get("x_axis_tickers") or None
    horizontal = orientation == "horizontal"
    main_axis = axes.get("x" if horizontal else "y")

    def bars(orient: str, colors: list, tickers: dict, axis: Any) -> None:
        for name, rgb in colors or [("không lọc màu", None)]:
            for label in labels or [None]:
                step = f"{name} @ {label!r}"
                box = run.call(get_bar, step, cleaned, rgb_of_interest=rgb, ticker_label=label,
                               bar_orientation=orient, check=lambda b: _check_bar(b, image))
                if box is None:
                    run.skip(compute_bar_height, step, "không có hộp cột")
                    continue
                run.call(compute_bar_height, step, cleaned, box, bar_orientation=orient,
                         check=lambda v: _check_in_range(v, axis), **tickers)

    def points(rgb: Any, name: str, label: str, dot: bool, axis_name: str) -> None:
        step = f"{name} @ {label!r}"

        def points_check(out: Any) -> str | None:
            if not out:
                return "không có điểm nào"
            if not dot and len(out) == 2 and abs(out[0][1] - out[1][1]) < 2:
                return "biên trên trùng biên dưới"
            return None

        out = run.call(get_edgepoints, step, cleaned, rgb_of_interest=rgb, ticker_label=label, lineplot_get_dot=dot,
                       check=points_check)
        axis = axes.get(axis_name)
        if not out or axis is None:
            run.skip(interpolate_pixel_to_value, step, "không có điểm hoặc không có trục")
            return
        values = [run.call(interpolate_pixel_to_value, f"{step}, điểm {i + 1}", p[1], *axis,
                           check=lambda v: _check_in_range(v, axis)) for i, p in enumerate(out[:2])]
        if len(values) == 2 and None not in values and arithmetic in tools_for(family):
            run.call(arithmetic, f"{step}, trên - dưới", values[0], values[1], "subtract")

    if family in {"bar", "stacked_bar", "histogram"}:
        orient = "horizontal" if horizontal else "vertical"
        tickers = {"x_axis_tickers": x_tickers} if horizontal else {"y_axis_tickers": y_tickers}
        bars(orient, series, tickers, main_axis)
    elif family in {"line", "area"}:
        if not series:
            run.skip(get_edgepoints, "đo chuỗi", "không xác định được màu chuỗi")
        elif not labels:
            run.skip(get_edgepoints, "đo chuỗi", "không xác định được nhãn trục x")
        for name, rgb in series:
            for label in labels:
                points(rgb, name, label, family == "line", "y")
    elif family == "combination":
        # Không biết chuỗi nào là cột, chuỗi nào là đường: thử cả hai, một trong hai có thể không hợp
        result.notes.append("Biểu đồ kết hợp: mỗi màu được thử cả get_bar và get_edgepoints (trục phải); một trong "
                            "hai có thể báo lỗi vì chuỗi không thuộc dạng đó.")
        bars("vertical", series, {"y_axis_tickers": y_tickers}, axes.get("y"))
        for name, rgb in series:
            for label in labels[:1]:
                points(rgb, name, label, True, "right_y" if "right_y" in axes else "y")
    elif family in {"scatter", "bubble"}:
        for name, rgb in series or [("mọi màu", None)]:
            out = run.call(get_edgepoints, f"tâm các điểm {name}", cleaned, rgb_of_interest=rgb,
                           check=lambda o: "không có điểm nào" if not o else None)
            if out and "x" in axes and "y" in axes:
                for axis_name, pixel in (("x", out[0][0]), ("y", out[0][1])):
                    run.call(interpolate_pixel_to_value, f"{name}: {axis_name} của điểm đầu", pixel, *axes[axis_name],
                             check=lambda v, a=axes[axis_name]: _check_in_range(v, a))
            if family == "bubble":
                run.call(compute_segment_area, f"diện tích bong bóng {name}", cleaned, filter_rgb=rgb,
                         check=lambda o: "diện tích 0" if o[1] <= 0 else None)
    elif family in {"box", "candlestick"}:
        orient = "horizontal" if horizontal else "vertical"
        tickers = {"x_axis_tickers": x_tickers} if horizontal else {"y_axis_tickers": y_tickers}
        for label in labels or [None]:
            step = f"nhãn {label!r}"
            boxes = run.call(get_boxplot, step, cleaned, ticker_label=label, boxplot_orientation=orient,
                             check=lambda o: "không tìm thấy hộp" if not o else
                             (f"{len(o)} phần tử cho một nhãn" if label is not None and len(o) > 2 else None))
            if not boxes:
                run.skip(compute_boxplot_entity, step, "không có hộp")
                continue
            values: dict[str, float] = {}
            for entity in ("min", "q1", "median", "q3", "max"):
                value = run.call(compute_boxplot_entity, f"{step}: {entity}", cleaned,
                                 [max(boxes, key=lambda b: b[2] * b[3])],  # mỗi lần một hộp
                                 boxplot_orientation=orient, entity_of_interest=entity,
                                 check=lambda v: _check_in_range(v, main_axis), **tickers)
                if value is not None:
                    values[entity] = round(float(value), 4)
            reason = _check_boxplot_values(values)
            if reason:
                result.notes.append(f"{step}: {reason}")
    elif family == "pie":
        with use_chart_layout(meta, image):  # tool đo theo góc đọc ảnh gốc (cần chữ chú giải)
            out = run.call(get_ring_sectors, "mọi vành", image, legend=meta.get("legend"), check=_check_rings)
        if out:
            result.notes.append(repr(out[1]))
        whole = run.call(compute_segment_area, "toàn biểu đồ", cleaned,
                         check=lambda o: "diện tích 0" if o[1] <= 0 else None)
        shares: list[float] = []
        for name, rgb in series:
            part = run.call(compute_segment_area, f"màu {name}", cleaned, filter_rgb=rgb,
                            check=lambda o: "diện tích 0 (màu không có trong vùng đồ thị)" if o[1] <= 0 else None)
            if part is None or whole is None or not whole[1]:
                run.skip(arithmetic, f"tỉ lệ {name}", "không đo được diện tích")
                continue
            share = run.call(arithmetic, f"tỉ lệ {name}", part[1], whole[1], "percentage",
                             check=lambda v: f"tỉ lệ {v:.1f}% bất thường" if not 0.3 <= v <= 99 else None)
            if share is not None:
                shares.append(share)
        if masks:                       # chỉ có ở biểu đồ vành khuyên: đo một mask (chọn múi của một vòng)
            run.call(compute_segment_area, "mask #1", cleaned, masks=masks, filter_segment=[1],
                     check=lambda o: "diện tích 0" if o[1] <= 0 else None)
        if len(shares) >= 2 and len(shares) == len(series):
            total = sum(shares)
            verdict = "hợp lý" if 90 <= total <= 110 else "ĐÁNG NGỜ (thiếu mục, trùng màu hoặc đo sai)"
            result.notes.append(f"Tổng tỉ lệ các màu chú giải: {total:.1f}% -> {verdict} (bỏ qua nếu nhiều vòng).")
    elif family in _RADIAL:
        reference = max(_numbers(meta.get("radial_axis_tickers")) or [100.0])
        result.inputs["giá trị vòng ngoài"] = reference
        for name, rgb in series or [("không có màu", None)]:
            for label in labels or [None]:
                step = f"{name} @ {label!r}"
                if rgb is None:
                    run.skip(get_radial, step, "không xác định được màu chuỗi")
                    continue
                segment = run.call(get_radial, step, cleaned, rgb_of_interest=rgb, ticker_label=label)
                geometry = None
                if segment is not None:
                    geometry = run.call(analyze_radial_geometry, step, cleaned, segment,
                                        ticker_label=label if family == "radar" else None,
                                        check=lambda o: f"r_max {o[4]:.0f} lớn hơn r_outer {o[3]:.0f}"
                                        if o[4] > 1.1 * o[3] else None)
                if geometry is None:
                    run.skip(estimate_radial_value, step, "không có hình học cực")
                    continue
                run.call(estimate_radial_value, step, cleaned, *geometry[1:], reference_circle_value=reference,
                         check=lambda v: f"giá trị {v:.4g} ngoài [0, {reference:g}]"
                         if not 0 <= v <= 1.1 * reference else None)
    elif family == "heatmap":
        with use_chart_layout(meta, cleaned):
            out = run.call(get_heatmap_cells, "cả lưới", cleaned, check=_check_heatmap)
        if out:
            result.notes.append(repr(out[1]))
    else:  # treemap: đo theo mask; funnel, other: chỉ có bước phân đoạn
        if family != "treemap":
            result.notes.append(f"Họ {family!r} không có tool chuyên biệt (và không có ví dụ ICL): chỉ kiểm "
                                "segment_and_mark (màu ô/tầng nằm ở trường 'rgb' và 'bbox' của mask).")
            return
        if not masks:
            run.skip(compute_segment_area, "đo theo mask", "segment_and_mark không cho mask")
            return
        part = run.call(compute_segment_area, "mask #1", cleaned, masks=masks, filter_segment=[1],
                        check=lambda o: "diện tích 0" if o[1] <= 0 else None)
        whole = run.call(compute_segment_area, "mọi mask", cleaned, masks=masks,
                         filter_segment=list(range(1, len(masks) + 1)),
                         check=lambda o: "diện tích 0" if o[1] <= 0 else None)
        if part and whole and whole[1]:
            run.call(arithmetic, "tỉ lệ mask #1", part[1], whole[1], "percentage")


# ----------------------------------------------------------------------------------------------
# Môi trường, chọn ảnh, chạy
# ----------------------------------------------------------------------------------------------
def check_environment(image: Image.Image) -> list[dict[str, str]]:
    """Gọi thẳng từng engine OCR và SAM để lộ lỗi mà tool vẫn nuốt (OCR tự chuyển engine, SAM tự lùi về màu).

    Args:
        image: Một ảnh biểu đồ.

    Returns:
        Danh sách {"component", "status", "detail"}.
    """
    reg = get_vision_registry()
    rows: list[dict[str, str]] = []
    for engine in ("tesseract", "easyocr"):
        try:
            words = reg.run_ocr(image, engine=engine, level="word")
            sample = ", ".join(d.text for d in words[:12])
            rows.append({"component": f"OCR {engine}", "status": "ok" if words else "suspect",
                         "detail": f"{len(words)} từ: {sample}"})
        except Exception as exc:  # noqa: BLE001
            rows.append({"component": f"OCR {engine}", "status": "error", "detail": f"{type(exc).__name__}: {exc}"[:500]})
    try:
        if not reg.sam_available():
            rows.append({"component": "SAM", "status": "suspect",
                         "detail": "SAM không dùng được (backend khác 'sam', thiếu trọng số hoặc thiếu thư viện): "
                                   "các tool phân đoạn đang chạy theo màu."})
        else:
            n = len(reg.generate_sam_masks(image))
            rows.append({"component": "SAM", "status": "ok" if n else "suspect",
                         "detail": f"{n} mask trên {reg.effective_device()}"})
    except Exception as exc:  # noqa: BLE001
        rows.append({"component": "SAM", "status": "error", "detail": f"{type(exc).__name__}: {exc}"[:500]})
    return rows


def select_images(samples: list[Any], n_per_type: int = 3, types: list[str] | None = None,
                  only: list[str] | None = None, seed: int = 42) -> list[Any]:
    """Chọn một số ảnh khác nhau của mỗi loại biểu đồ.

    Args:
        samples: Mẫu trong manifest (`ChartQASample`), một ảnh có thể có nhiều mẫu.
        n_per_type: Số ảnh mỗi loại.
        types: Chỉ lấy các loại này (tên `source`); None = mọi loại.
        only: Chỉ lấy ảnh có tên chứa một trong các chuỗi này (bỏ qua n_per_type).
        seed: Seed xáo trộn.

    Returns:
        Danh sách mẫu, mỗi ảnh một mẫu, xếp theo loại.
    """
    unique: dict[str, Any] = {}
    for s in samples:
        unique.setdefault(s.image_path, s)
    pool = sorted(unique.values(), key=lambda s: s.image_path)
    if only:
        return [s for s in pool if any(t in Path(s.image_path).name for t in only)]
    rng = random.Random(seed)
    by_type: dict[str, list[Any]] = {}
    for s in pool:
        if types is None or s.source in types:
            by_type.setdefault(s.source, []).append(s)
    picked: list[Any] = []
    for name in sorted(by_type):
        group = by_type[name]
        rng.shuffle(group)
        picked += group[:n_per_type]
    return picked


def load_metadata_cache(paths: list[str | Path], samples: list[Any]) -> dict[str, dict[str, Any]]:
    """Đọc file cache metadata của notebook 06 và ghép theo `sample_id` về đường dẫn ảnh.

    Args:
        paths: Các file JSONL (mục sau ghi đè mục trước).
        samples: Mọi mẫu của manifest (để biết sample_id thuộc ảnh nào).

    Returns:
        Dict đường dẫn ảnh -> metadata.
    """
    image_of = {s.sample_id: s.image_path for s in samples}
    found: dict[str, dict[str, Any]] = {}
    for path in paths:
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            image_path = image_of.get(row.get("sample_id"))
            if image_path and isinstance(row.get("metadata"), dict):
                found[image_path] = row["metadata"]
    return found


def run_tool_check(samples: list[Any], metadata: dict[str, dict[str, Any]] | None = None, max_series: int = 3,
                   n_labels: int = 2, image_side: int = 800,
                   progress: Callable[[str], None] | None = print) -> list[ImageCheck]:
    """Kiểm tra tool trên từng ảnh đã chọn (cache tool bị tắt để mọi lời gọi chạy thật).

    Args:
        samples: Mỗi ảnh một mẫu (xem `select_images`).
        metadata: Dict đường dẫn ảnh -> metadata (xem `load_metadata_cache`).
        max_series: Số chuỗi tối đa mỗi ảnh.
        n_labels: Số nhãn trục thử mỗi ảnh.
        image_side: Cạnh dài tối đa của ảnh lưu vào báo cáo.
        progress: Hàm in tiến độ (None = im lặng).

    Returns:
        Danh sách ImageCheck.
    """
    from src.experiments.runner import open_image

    configure_tool_cache(False)
    results: list[ImageCheck] = []
    for i, s in enumerate(samples, 1):
        name = Path(s.image_path).name
        t0 = time.perf_counter()
        meta = (metadata or {}).get(s.image_path)
        try:
            res = check_image(open_image(s.image_path), s.source or s.chart_type, meta, name=name,
                              annotated=s.is_annotated, max_series=max_series, n_labels=n_labels,
                              image_side=image_side)
        except Exception as exc:  # noqa: BLE001 - lỗi ngoài tool không được làm dừng cả lượt
            res = ImageCheck(name=name, chart_type=s.source or "", family=chart_family(s.source),
                             error=f"{type(exc).__name__}: {exc}\n{traceback.format_exc()[-3000:]}")
        results.append(res)
        clear = getattr(get_vision_registry(), "clear_cache", None)
        if clear:                                            # giải phóng mask SAM của ảnh vừa xong
            clear()
        if progress:
            counts = " ".join(f"{k}={res.count(k)}" for k in STATUSES)
            progress(f"[{i}/{len(samples)}] {res.chart_type:<14} {name[-50:]:<50} {counts} "
                     f"({time.perf_counter() - t0:.1f}s)" + (" !! " + res.error.splitlines()[0] if res.error else ""))
    return results


def result_rows(results: list[ImageCheck]) -> list[dict[str, Any]]:
    """Một dòng cho mỗi lời gọi tool (để dựng DataFrame / CSV).

    Args:
        results: Kết quả `run_tool_check`.

    Returns:
        Danh sách dict.
    """
    return [{"chart_type": r.chart_type, "image": r.name, "tool": c.tool, "step": c.step, "status": c.status,
             "note": re.sub(r"\s+", " ", c.note), "result": re.sub(r"\s+", " ", c.result),
             "duration_sec": c.duration_sec} for r in results for c in r.calls]
