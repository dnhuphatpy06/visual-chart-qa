"""Chart-specific Tools theo từng họ biểu đồ: 9 tool của ChartAgent (Appendix F, Bảng 5 và N.1.2) và
get_heatmap_cells, get_ring_sectors (đồ án thêm, paper không có hai tool này).

| Họ biểu đồ              | Công cụ                                                         |
|-------------------------|-----------------------------------------------------------------|
| Pie, Ring, Treemap      | compute_segment_area                                            |
| Bar, Histogram, Combo   | get_bar, compute_bar_height                                     |
| Box, Candlestick        | get_boxplot, compute_boxplot_entity                             |
| Line, Area, Scatter     | get_edgepoints                                                  |
| Radial bar, Rose, Radar | get_radial, analyze_radial_geometry, estimate_radial_value      |
| Heatmap                 | get_heatmap_cells (xử lý ảnh ở src/tools/heatmap.py)            |
| Pie, Ring (đo theo góc) | get_ring_sectors (xử lý ảnh ở src/tools/rings.py)               |

Mỗi công cụ "nhận thức" (get_bar, compute_bar_height, get_boxplot, compute_boxplot_entity,
get_edgepoints, get_radial) tự phát một ảnh trực quan qua `emit_visual` (khoanh đối tượng tìm được,
vẽ mốc trục, ghi giá trị) để agent TỰ KIỂM CHỨNG như Hình 9 của paper, dù giá trị trả về chỉ là số.

Khác paper / mở rộng (paper không công bố mã):
- `get_bar` khi có `rgb_of_interest` tìm cột theo thành phần liên thông màu (ổn định hơn SAM cho cột
  màu phẳng); khi không có màu mới dùng SAM (hoặc phân đoạn màu nếu thiếu trọng số SAM).
- `compute_bar_height` giữ dấu cho cột âm và xử lý trục không bắt đầu từ 0.
- Nhãn trục không đọc được bằng OCR nhưng là số (ví dụ năm 2015 không in trên trục) được định vị
  bằng nội suy ngược từ `axis_localizer`.
- Nhãn trục x nghiêng 45° / dọc 90°: OCR thêm trên dải trục đã xoay thẳng (`_rotated_words`).
- Bố cục ngầm (src/tools/layout.py): mốc trục từ metadata cho biết biểu đồ cột ngang (model hay quên khai
  `bar_orientation`); khi OCR không đọc được nhãn, get_bar dựng lưới cột đều và suy vị trí theo thứ tự nhãn.
- `get_bar` báo lỗi (không trả None, không trả cột ở xa nhãn) để agent đổi tham số thay vì tính trên cột sai.
- `get_radial` trả về `RadialSegment` (in ra như hộp (x, y, w, h), có kèm contour) để dùng trực tiếp
  cho `analyze_radial_geometry`; `analyze_radial_geometry` nhận thêm `ticker_label` (bán kính theo
  hướng một trục của radar) và `center`/`r_outer` để agent tự hiệu chỉnh khi nhìn ảnh kiểm chứng.
- `get_boxplot` không bắt buộc `masks`: tự tìm hộp theo màu hoặc theo đường viền chữ nhật; trả một hộp cho mỗi
  boxplot, nhận cả marker thoi/tam giác khi lọc theo màu, bỏ marker trong chú giải.
- `compute_boxplot_entity` thêm đại lượng "mean" (marker trong hộp) và in các điểm ngoại lai (paper không có).

Usage:
    from PIL import Image
    from src.tools import get_bar, compute_bar_height
    img = Image.open("bar_chart.png").convert("RGB")
    bar = get_bar(img, rgb_of_interest=(31, 119, 180), ticker_label="2020")
    print(compute_bar_height(img, bar, bar_orientation="vertical"))
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw

from src.tools.boxplot import (are_separate, drop_edge_runs, find_flat_box, find_mean_marker,
                                find_outliers, group_segments, marker_boxes, run_center, union_box)
from src.tools.image_utils import (
    HIGHLIGHT_NOTE,
    add_caption_banner,
    color_distance,
    color_mask,
    connected_components,
    dominant_color,
    draw_label,
    ensure_pil,
    estimate_background_color,
    foreground_mask,
    get_font,
    highlight_mask,
    is_grayish,
    rectangularity,
    to_rgb_array,
    union_xyxy,
)
from src.tools.heatmap import (COLOR_REFS, MAX_SCALE_DISTANCE, HeatmapTable, Labelled, bar_outer_edge, bar_strip,
                               cell_colors, color_name, color_order, find_color_bar, find_grid, fit_scale,
                               match_to_bar, normalize_color_name, tick_marks)
from src.tools.layout import layout_box, layout_tickers
from src.tools.line_trace import LinePoints, LineTrace, line_ink, trace_line
from src.tools.models_loader import get_vision_registry
from src.tools.rings import (RingTable, angle_of, assign_by_color, assign_by_position, find_bands,
                             pale_marker_color, read_sectors)
from src.tools.text_utils import (compact_label, digits_compatible, fuzzy_score, looks_like_year, normalize_label,
                                  parse_tick_value, strip_accents)
from src.tools.tracing import chart_tool, emit_visual
from src.tools.universal_tools import (
    _axis_once,
    _legend_entries_in_layout,
    _legend_terms,
    _numeric_detections,
    _strip_marker_junk,
    axis_localizer,
    filter_masks,
    find_text_boxes,
    interpolate_pixel_to_value,
    number_lang_hint,
    value_to_pixel,
)

Box = tuple[int, int, int, int]  # (x, y, w, h)


# =============================================================================
# Hàm phụ trợ
# =============================================================================
_MONTH_NAMES = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")
# "May-24", "March 2024" | "T4.24", "Th4/2024" | "04/2025", "2-23" (dạng số thuần không nhận dấu chấm: "1.25" là số)
_MONTH_RE = re.compile(
    r"(?<![\w.,])(?:(?P<en>" + "|".join(_MONTH_NAMES) + r")(?:uary|ruary|ch|il|e|y|ust|tember|t|ober|ember)?"
    r"\s*[-/'’.]?\s*|th?\s*(?P<vi>\d{1,2})\s*[./\-]\s*|(?P<num>\d{1,2})\s*[/\-]\s*)"
    r"(?P<year>\d{4}|\d{2})(?![.,]?\d)",
    re.IGNORECASE,
)
# Góc xoay (PIL: âm = theo chiều kim đồng hồ) đưa nhãn nghiêng 45° và dọc 90° (đọc từ dưới lên) về nằm ngang
_ROTATIONS = (-45, -90)
# Điểm neo trên chữ đã xoay thẳng: nhãn nghiêng có đầu cuối sát trục hơn nên neo lệch về cuối
_ANCHOR = 0.65


@dataclass
class _Word:
    """Một vùng chữ đọc được trên dải trục đã xoay, quy về tọa độ ảnh gốc (nội bộ)."""

    text: str
    x: float
    y: float
    bbox: tuple[int, int, int, int]


def _month_index(match: re.Match[str]) -> int | None:
    """Số thứ tự tháng tính liên tục qua các năm của một khớp `_MONTH_RE`; None nếu tháng không hợp lệ.

    Args:
        match: Khớp của `_MONTH_RE`.

    Returns:
        year * 12 + (month - 1), năm 2 chữ số hiểu là 20xx.
    """
    name = match.group("en")
    month = _MONTH_NAMES.index(name.lower()) + 1 if name else int(match.group("vi") or match.group("num"))
    year = int(match.group("year"))
    if not 1 <= month <= 12:
        return None
    return (year + 2000 if year < 100 else year) * 12 + month - 1


def _label_matches(label: str, text: str) -> bool:
    """Chữ OCR `text` có thể là nhãn `label` không: đủ dài và chứa đúng dãy chữ số.

    So khớp mờ chấm cả khớp một phần, nên "Ngành" đạt điểm cao với "Ngành Hóa chất"; chặn bằng độ dài.

    Args:
        label: Nhãn cần tìm.
        text: Chữ OCR.

    Returns:
        True nếu không mâu thuẫn.
    """
    digits = "".join(re.findall(r"\d+", label))
    return (len(compact_label(text)) >= 0.6 * len(compact_label(label))
            and digits in "".join(re.findall(r"\d+", text)))


def _unrotate(point: tuple[float, float], angle: float, rotated: tuple[int, int],
              original: tuple[int, int]) -> tuple[float, float]:
    """Quy một điểm trên ảnh đã `rotate(angle, expand=True)` về tọa độ ảnh trước khi xoay.

    Args:
        point: Điểm (x, y) trên ảnh đã xoay.
        angle: Góc đã dùng (độ, quy ước PIL).
        rotated: Kích thước ảnh đã xoay.
        original: Kích thước ảnh trước khi xoay.

    Returns:
        Điểm (x, y) trên ảnh gốc.
    """
    theta = math.radians(angle)
    dx, dy = point[0] - rotated[0] / 2.0, point[1] - rotated[1] / 2.0
    return (original[0] / 2.0 + dx * math.cos(theta) - dy * math.sin(theta),
            original[1] / 2.0 + dx * math.sin(theta) + dy * math.cos(theta))


def _rotated_words(image: Image.Image, region: tuple[int, int, int, int]) -> list[_Word]:
    """OCR dải nhãn trục sau khi xoay cho chữ nghiêng/dọc nằm ngang (cả engine chính và dự phòng).

    Args:
        image: Ảnh biểu đồ.
        region: Dải sát trục x (x1, y1, x2, y2).

    Returns:
        Danh sách vùng chữ ở tọa độ ảnh gốc, (x, y) là điểm neo phía sát trục.
    """
    reg = get_vision_registry()
    crop = image.crop(region).convert("RGB")
    scale = 2
    big = crop.resize((crop.width * scale, crop.height * scale), Image.LANCZOS)
    out: list[_Word] = []
    for angle in _ROTATIONS:
        rot = big.rotate(angle, expand=True, resample=Image.BICUBIC, fillcolor=(255, 255, 255))
        dets = list(reg.run_ocr(rot, level="line"))
        if getattr(reg, "ocr_fallback", None):
            try:
                dets += reg.run_ocr(rot, engine=reg.ocr_fallback, level="line")
            except Exception:  # noqa: BLE001 - engine dự phòng không dùng được thì còn engine chính
                pass

        def back(x: float, y: float) -> tuple[float, float]:
            ox, oy = _unrotate((x, y), angle, rot.size, big.size)
            return region[0] + ox / scale, region[1] + oy / scale

        for d in dets:
            x1, y1, x2, y2 = d.bbox
            ax, ay = back(x1 + _ANCHOR * (x2 - x1), (y1 + y2) / 2.0)
            xs, ys = zip(*(back(x, y) for x, y in ((x1, y1), (x2, y1), (x2, y2), (x1, y2))))
            out.append(_Word(d.text, ax, ay, (int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys)))))
    return out


def _interpolate_month_tick(image: Image.Image, label: str, axis: str, region: tuple[int, int, int, int]) -> float | None:
    """Vị trí của một mốc tháng không đọc được (trục chỉ ghi cách tháng, OCR sót), suy từ các nhãn tháng khác.

    Khớp đường thẳng "số thứ tự tháng -> pixel" (bền với vài nhãn OCR đọc sai); chỉ ngoại suy tối đa một
    khoảng cách nhãn. Trục x không đọc được ngang thì dùng chữ đọc trên dải đã xoay.

    Args:
        image: Ảnh biểu đồ.
        label: Nhãn cần tìm (mm/yy, May-24, T4.24...).
        axis: "x" hoặc "y".
        region: Dải sát trục (x1, y1, x2, y2) để lấy nhãn.

    Returns:
        Tọa độ dọc theo trục, hoặc None nếu nhãn không phải tháng hay không đủ căn cứ.
    """
    wanted = _MONTH_RE.fullmatch(label.strip())
    target = _month_index(wanted) if wanted else None
    if target is None:
        return None
    ticks: dict[int, float] = {}
    for det in get_vision_registry().run_ocr(image, level="word"):
        x1, y1, x2, y2 = det.bbox
        cx, cy = det.center
        if not (region[0] <= cx <= region[2] and region[1] <= cy <= region[3]):
            continue
        for m in _MONTH_RE.finditer(det.text):  # một hộp OCR có thể gộp nhiều nhãn
            index = _month_index(m)
            if index is not None:
                frac = (m.start() + m.end()) / 2.0 / len(det.text)
                ticks[index] = x1 + (x2 - x1) * frac if axis == "x" else cy
    if len(ticks) < 2 and axis == "x":
        ticks = {}  # không trộn hai cách đọc: điểm neo của chữ xoay lệch khác tâm chữ ngang
        for word in _rotated_words(image, region):
            found = list(_MONTH_RE.finditer(word.text))
            index = _month_index(found[0]) if len(found) == 1 else None
            if index is not None:
                ticks[index] = word.x
    if len(ticks) < 2:
        return None
    idx = np.array(sorted(ticks), dtype=float)
    pos = np.array([ticks[int(i)] for i in idx], dtype=float)
    slope = float(np.median([(pos[j] - pos[i]) / (idx[j] - idx[i]) for i in range(len(idx)) for j in range(i + 1, len(idx))]))
    if abs(slope) < 1:
        return None
    inliers = np.abs(pos - (slope * idx + np.median(pos - slope * idx))) <= 0.4 * abs(slope)
    if inliers.sum() < max(2, 0.7 * len(idx)):
        return None
    slope, offset = np.polyfit(idx[inliers], pos[inliers], 1)
    step = float(np.median(np.diff(idx[inliers])))
    if not idx[inliers][0] - step <= target <= idx[inliers][-1] + step:
        return None
    position = float(slope * target + offset)
    return position if 0 <= position < (image.width if axis == "x" else image.height) else None


def _first_of_repeated(found: list[tuple[float, str, float, Any]]) -> tuple[float, Any, int]:
    """Trong các khớp (điểm, chữ, vị trí, hộp) chọn điểm cao nhất; nhãn lặp (J-20 của tháng 1, 6, 7) lấy cái đầu trục.

    Args:
        found: Các khớp, không rỗng.

    Returns:
        (vị trí, hộp, số lần nhãn đó xuất hiện ở các chỗ khác nhau).
    """
    top = max(found, key=lambda f: f[0])
    same = sorted((f for f in found if f[0] >= top[0] - 0.5 and compact_label(f[1]) == compact_label(top[1])),
                  key=lambda f: f[2])
    places = 1 + sum(b[2] - a[2] > 12 for a, b in zip(same, same[1:]))
    return same[0][2], same[0][3], places


# chữ OCR hay đọc nhầm thành chữ số trong nhãn trục ("T0" -> "TO", "Th5" -> "Ths")
_CONFUSABLE = str.maketrans("osil", "0511")


def _confusable(text: str) -> str:
    """Dạng so khớp không phân biệt O/0, S/5, I/l/1."""
    return compact_label(text).translate(_CONFUSABLE)


def _region_words(image: Image.Image, region: tuple[int, int, int, int]) -> list[tuple[str, float, float, tuple]]:
    """Chữ OCR theo từ trong dải trục, quy về tọa độ ảnh: (chữ, x tâm, y tâm, hộp)."""
    out = []
    for det in get_vision_registry().run_ocr(image.crop(region), level="word"):
        x1, y1, x2, y2 = det.bbox
        box = (x1 + region[0], y1 + region[1], x2 + region[0], y2 + region[1])
        out.append((det.text, (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0, box))
    return out


def _confused_ticker(image: Image.Image, label: str, axis: str,
                     region: tuple[int, int, int, int]) -> tuple[float, tuple[int, int, int, int]] | None:
    """Nhãn có chữ số mà OCR đọc số thành chữ.

    Args:
        image: Ảnh biểu đồ.
        label: Nhãn cần tìm.
        axis: "x" hoặc "y".
        region: Dải sát trục.

    Returns:
        (vị trí, hộp) của khớp đầu trục, hoặc None.
    """
    if not re.search(r"\d", label):
        return None
    wanted = _confusable(label)
    found = [((cx, box) if axis == "x" else (cy, box)) for text, cx, cy, box in _region_words(image, region)
             if _confusable(text) == wanted]
    return min(found) if found else None


def _ordinal_tick(image: Image.Image, label: str, axis: str, region: tuple[int, int, int, int]) -> float | None:
    """Vị trí của nhãn không đọc được, suy theo thứ tự trong mốc trục của metadata.

    Cần ít nhất 3 nhãn khác đọc được, mỗi nhãn đúng một chỗ, và vị trí tuyến tính theo thứ tự.

    Args:
        image: Ảnh biểu đồ.
        label: Nhãn cần tìm.
        axis: "x" hoặc "y".
        region: Dải sát trục.

    Returns:
        Tọa độ dọc trục, hoặc None khi không đủ căn cứ.
    """
    keys = [_confusable(t) for t in layout_tickers(axis, image)]
    wanted = _confusable(label)
    if keys.count(wanted) != 1:
        return None
    seen: dict[int, list[float]] = {}
    for text, cx, cy, _box in _region_words(image, region):
        key = _confusable(text)
        if key and keys.count(key) == 1:
            seen.setdefault(keys.index(key), []).append(cx if axis == "x" else cy)
    points = {i: p[0] for i, p in seen.items() if len(p) == 1}
    if len(points) < 3:
        return None
    idx = np.array(sorted(points), dtype=float)
    pos = np.array([points[int(i)] for i in idx], dtype=float)
    slope, offset = np.polyfit(idx, pos, 1)
    if abs(slope) < 1 or np.abs(slope * idx + offset - pos).max() > 0.25 * abs(slope):
        return None
    position = float(slope * keys.index(wanted) + offset)
    return position if 0 <= position < (image.width if axis == "x" else image.height) else None


# Phần "trong" của nhãn hai tầng (quý / tháng) và năm; tiền tố đã bỏ dấu, chữ thường
_QUARTER = r"(?:q(?:uy|ui)?)\s*\.?\s*(?P<q>[1-4])"
_MONTH = r"(?:thang|th|t)?\s*\.?\s*(?P<m>1[0-2]|0?[1-9])"
_YEAR_TOKEN = re.compile(r"(?<![\w.,/\-])(?:19|20)\d\d(?![\w.,/\-%])")
_PERIOD_TOKEN = re.compile(rf"(?<![\w.,/\-])(?:{_QUARTER}|{_MONTH})(?![\w.,/\-%])")


def _split_period_label(label: str) -> tuple[tuple[bool, int], int] | None:
    """Tách nhãn ghép "Quý 3/2024", "Q3 2024", "3/2018", "2024 Q3" thành ((là quý?, số), năm); khác thì None."""
    text = strip_accents(normalize_label(label))
    sep = r"(?:\s*[/\-]\s*|\s+(?:nam\s+)?)"
    for pattern in (rf"(?:{_QUARTER}|{_MONTH}){sep}(?P<year>(?:19|20)\d\d)",
                    rf"(?P<year>(?:19|20)\d\d){sep}(?:{_QUARTER}|{_MONTH})"):
        m = re.fullmatch(pattern, text)
        if m:
            return (bool(m.group("q")), int(m.group("q") or m.group("m"))), int(m.group("year"))
    return None


def _period_rows(image: Image.Image, region: tuple[int, int, int, int]) -> tuple[list, list] | None:
    """Đọc trục hai tầng: hàng năm ở dưới và hàng quý/tháng ngay trên nó.

    Args:
        image: Ảnh biểu đồ.
        region: Dải sát trục x.

    Returns:
        (năm [(năm, x)], hạng mục [((là quý?, số), x, y, hộp)] theo thứ tự trái -> phải), hoặc None nếu không phải trục
        hai tầng (không có hàng năm tăng dần, hay không có hàng quý/tháng ở trên).
    """
    skip = [box for box in (layout_box("legend", image), layout_box("title", image)) if box]
    years, periods = [], []
    for det in get_vision_registry().run_ocr(image.crop(region), level="line"):
        x1, y1, x2, y2 = det.bbox
        x1, y1, x2, y2 = x1 + region[0], y1 + region[1], x2 + region[0], y2 + region[1]
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        if any(a <= cx <= c and b <= cy <= d for a, b, c, d in skip):
            continue
        text = strip_accents(det.text.lower())
        step = (x2 - x1) / max(1, len(text))
        for m in _YEAR_TOKEN.finditer(text):  # một hộp OCR có thể gộp nhiều nhãn: chia theo vị trí ký tự
            box = (int(x1 + step * m.start()), y1, int(x1 + step * m.end()), y2)
            years.append((int(m.group(0)), (box[0] + box[2]) / 2.0, cy, box))
        for m in _PERIOD_TOKEN.finditer(text):
            box = (int(x1 + step * m.start()), y1, int(x1 + step * m.end()), y2)
            key = (bool(m.group("q")), int(m.group("q") or m.group("m")))
            periods.append((key, (box[0] + box[2]) / 2.0, cy, box))

    def rows(items: list) -> list[list]:
        out: list[list] = []
        for item in sorted(items, key=lambda it: it[2]):
            if out and abs(item[2] - out[-1][-1][2]) <= 0.6 * (item[3][3] - item[3][1]):
                out[-1].append(item)
            else:
                out.append([item])
        return [sorted(row, key=lambda it: it[1]) for row in out]

    year_rows = [r for r in rows(years) if all(b[0] > a[0] for a, b in zip(r, r[1:]))]
    if not year_rows:
        return None
    year_row = year_rows[-1]  # hàng dưới cùng
    top = min(it[3][1] for it in year_row)
    above = [r for r in rows([p for p in periods if p[2] < top]) if len(r) >= 2]
    if not above:
        return None
    return [(it[0], it[1]) for it in year_row], above[-1]


def _periods_by_year(rows: tuple[list, list]) -> list[tuple[int, list]]:
    """Gán hàng quý/tháng cho năm: số giảm hoặc lặp lại là sang năm mới, mỗi nhóm nhận năm có tâm gần nhất.

    Không gán từng nhãn theo năm gần nhất: nhóm đầu/cuối thiếu kỳ làm nhãn năm lệch khỏi giữa nhóm.
    """
    years, periods = rows
    groups: list[list] = [[periods[0]]]
    for item in periods[1:]:
        if item[0][1] <= groups[-1][-1][0][1]:
            groups.append([])
        groups[-1].append(item)
    return [(min(years, key=lambda y: abs(y[1] - (g[0][1] + g[-1][1]) / 2.0))[0], g) for g in groups]


def _year_group_tick(image: Image.Image, label: str,
                     region: tuple[int, int, int, int]) -> tuple[float, tuple[int, int, int, int], int] | None:
    """Vị trí của nhãn ghép quý/tháng + năm trên trục hai tầng.

    Returns:
        (x, hộp chữ, năm), hoặc None nếu nhãn không phải dạng ghép hay không đọc được đúng ô đó.
    """
    wanted = _split_period_label(label)
    if wanted is None:
        return None
    rows = _period_rows(image, region)
    if rows is None:
        return None
    (quarter, number), year = wanted
    for group_year, group in _periods_by_year(rows):
        if group_year != year:
            continue
        for (is_quarter, value), cx, _cy, box in group:
            if value == number and (is_quarter == quarter or not is_quarter or not quarter):
                return cx, box, year
    return None


def _note_repeated_years(image: Image.Image, label: str, region: tuple[int, int, int, int]) -> None:
    """Nhãn trần lặp ở nhiều năm: in ra cách ghi kèm năm để model chọn (ghi chú trên ảnh model hay bỏ qua)."""
    rows = _period_rows(image, region)
    if rows is None:
        return
    years = [y for y, _x in rows[0]]
    print(f"get tick '{label}': nhãn này lặp ở nhiều năm, đang dùng lần đầu tiên. Muốn năm khác thì truyền kèm năm, "
          f"vd ticker_label='{label}/{years[-1]}' (năm trên trục: {years}).")


def _locate_ticker(
    image: Image.Image,
    ticker_label: str,
    axis: str,
    axis_threshold: float = 0.15,
) -> tuple[float, tuple[int, int, int, int] | None, str]:
    """Định vị một nhãn trục (ví dụ "2020", "Q3", "Region C") trên ảnh.

    Thứ tự thử: (1) OCR + so khớp mờ trong dải sát trục; (1b) trục x: nhãn ghép quý/tháng + năm trên trục hai tầng
    ("Quý 3/2024", "3/2018"); (2) OCR toàn ảnh với ngưỡng chặt hơn;
    (3) trục x: OCR dải trục đã xoay (nhãn nghiêng/dọc); (4) nhãn có chữ số mà OCR nhầm O/0, S/5, I/1;
    (5) nếu nhãn là tháng: nội suy vị trí từ các nhãn tháng khác; (6) suy theo thứ tự nhãn trong metadata từ
    ≥ 3 nhãn khác đọc được; (7) nếu nhãn là số: `axis_localizer` rồi nội suy ngược giá trị -> pixel.
    Khớp mờ phải đủ dài và chứa đúng dãy chữ số ("02/23" không được nhận "01/23", "Ngành" không phải
    "Ngành Hóa chất").

    Args:
        image: Ảnh biểu đồ.
        ticker_label: Nhãn cần tìm.
        axis: "x" (nhãn dưới trục ngang) hoặc "y" (nhãn bên trái trục dọc).
        axis_threshold: Tỉ lệ dải quét tối thiểu sát trục.

    Returns:
        Bộ (tọa độ tâm nhãn dọc theo trục, hộp chữ xyxy hoặc None, phương pháp đã dùng).

    Raises:
        ValueError: Nếu không định vị được nhãn.
    """
    w, h = image.size
    t = max(axis_threshold, 0.3)
    region = (0, int(h * (1 - t)), w, h) if axis == "x" else (0, 0, int(w * max(t, 0.35)), h)
    label = str(ticker_label)

    def repeated(how: str, places: int) -> str:
        return how if places == 1 else f"{how} (label appears {places} times, first one used)"

    for area, min_score in ((region, 80), (None, 88)):
        if area is None and axis == "x":  # trước khi tìm cả ảnh: tiêu đề có thể nhắc đúng "Quý 3/2024"
            grouped = _year_group_tick(image, label, region)
            if grouped is not None:
                return grouped[0], grouped[1], f"ocr (year group {grouped[2]})"
        found = [(m.score, m.text, m.center[0] if axis == "x" else m.center[1], m.bbox)
                 for m in find_text_boxes(image, label, region=area, min_score=min_score)
                 if _label_matches(label, m.text)]
        if found:
            position, bbox, places = _first_of_repeated(found)
            if places > 1 and axis == "x":
                _note_repeated_years(image, label, region)
            return position, bbox, repeated("ocr", places)

    if axis == "x":
        found = [(score, word.text, word.x, word.bbox) for word in _rotated_words(image, region)
                 if (score := fuzzy_score(label, word.text)) >= 80 and _label_matches(label, word.text)
                 and len(compact_label(word.text)) <= 1.6 * len(compact_label(label)) + 1]  # chữ gộp nhiều nhãn
        if found:
            position, bbox, places = _first_of_repeated(found)
            return position, bbox, repeated("rotated_ocr", places)

    confused = _confused_ticker(image, label, axis, region)
    if confused is not None:
        return confused[0], confused[1], "ocr_confusable_digits"

    position = _interpolate_month_tick(image, label, axis, region)
    if position is not None:
        return position, None, "month_interpolation"

    position = _ordinal_tick(image, label, axis, region)
    if position is not None:
        return position, None, "ordinal_interpolation"

    value = parse_tick_value(label, number_lang_hint())
    if value is not None:
        try:
            vals, pix = axis_localizer(image, axis=axis, axis_threshold=max(axis_threshold, 0.2))
            return value_to_pixel(value, vals, pix), None, "axis_interpolation"
        except ValueError:
            pass
    seen = [d.text for d in get_vision_registry().run_ocr(image.crop(region), level="line")][:25]
    raise ValueError(
        f"Không tìm thấy nhãn trục '{ticker_label}' trên trục {axis}. OCR trong dải trục đọc được: {seen}. "
        "Hãy thử đúng chữ như trên ảnh, hoặc định vị bằng cách khác."
    )


@dataclass
class _Candidate:
    """Ứng viên phần tử hình chữ nhật (cột, hộp boxplot) tìm được trên ảnh (nội bộ)."""

    bbox: Box
    area: int
    rgb: tuple[int, int, int]

    @property
    def cx(self) -> float:
        """Tâm theo trục x.

        Returns:
            Hoành độ tâm.
        """
        return self.bbox[0] + self.bbox[2] / 2.0

    @property
    def cy(self) -> float:
        """Tâm theo trục y.

        Returns:
            Tung độ tâm.
        """
        return self.bbox[1] + self.bbox[3] / 2.0


def _rect_candidates_from_mask(mask: np.ndarray, arr: np.ndarray, min_area: int, min_rect: float = 0.6) -> list[_Candidate]:
    """Lấy các thành phần liên thông gần chữ nhật từ một mặt nạ.

    Args:
        mask: Mặt nạ bool.
        arr: Ảnh RGB dạng mảng (để lấy màu).
        min_area: Diện tích tối thiểu.
        min_rect: Tỉ lệ chữ nhật tối thiểu.

    Returns:
        Danh sách ứng viên.
    """
    h, w = mask.shape
    bg = estimate_background_color(arr)
    out: list[_Candidate] = []
    for comp in connected_components(mask, min_area=min_area):
        x, y, cw, ch = comp.bbox
        if cw < 2 or ch < 2 or comp.area > 0.5 * h * w:
            continue
        if rectangularity(comp.area, comp.bbox) < min_rect:
            continue
        rgb = dominant_color(arr[comp.mask], exclude=[bg]) or (0, 0, 0)
        out.append(_Candidate(bbox=comp.bbox, area=comp.area, rgb=rgb))
    return out


def _bar_min_area(arr: np.ndarray) -> int:
    """Diện tích tối thiểu của một ứng viên cột.

    Args:
        arr: Ảnh RGB dạng mảng.

    Returns:
        Số pixel.
    """
    return max(12, int(0.00003 * arr.shape[0] * arr.shape[1]))


def _color_bar_candidates(arr: np.ndarray, min_area: int) -> list[_Candidate]:
    """Mọi khối chữ nhật theo 24 màu phổ biến nhất (bỏ chữ/trục đen và đường lưới xám mảnh).

    Args:
        arr: Ảnh RGB dạng mảng.
        min_area: Diện tích tối thiểu.

    Returns:
        Danh sách ứng viên.
    """
    fg = foreground_mask(arr, tolerance=40)
    cands: list[_Candidate] = []
    quant = (arr // 16).astype(np.int32)
    keys = quant[..., 0] * 256 + quant[..., 1] * 16 + quant[..., 2]
    vals, counts = np.unique(keys[fg], return_counts=True)
    for k in vals[np.argsort(-counts)][:24]:
        cands.extend(_rect_candidates_from_mask((keys == k) & fg, arr, min_area, 0.75))
    return [
        c for c in cands
        if not (is_grayish(c.rgb) and (max(c.rgb) < 90 or min(c.bbox[2], c.bbox[3]) <= 4))
    ]


def _iou(a: Box, b: Box) -> float:
    """IoU của hai hộp (x, y, w, h).

    Args:
        a: Hộp thứ nhất.
        b: Hộp thứ hai.

    Returns:
        Giá trị 0..1.
    """
    w = max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    h = max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    union = a[2] * a[3] + b[2] * b[3] - w * h
    return w * h / union if union else 0.0


def _bars_under_lines(mask: np.ndarray, gap_kernel: np.ndarray, arr: np.ndarray, found: list[_Candidate],
                      min_area: int, vertical: bool) -> list[_Candidate]:
    """Cột bị đường CÙNG MÀU vẽ đè: dính với đường thành khối không còn chữ nhật nên bị loại.

    Mở hình thái bằng kernel lớn hơn bề dày nét để gỡ đường, rồi chỉ lấy thêm cột mà lượt thường chưa phủ. Phải gỡ
    đường TRƯỚC khi đóng khe: đóng khe trước sẽ lấp chỗ hở giữa đường chéo và đỉnh cột, làm cột cao thêm.

    Args:
        mask: Mặt nạ màu (uint8) chưa đóng khe.
        gap_kernel: Kernel đóng khe dọc theo chiều cột.
        arr: Ảnh RGB dạng mảng.
        found: Ứng viên của lượt thường.
        min_area: Diện tích tối thiểu.
        vertical: True với cột đứng.

    Returns:
        Các ứng viên bổ sung.
    """
    size = max(7, int(round(0.01 * arr.shape[1]))) | 1
    opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((size, size), np.uint8))
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, gap_kernel).astype(bool)
    extra = _uncovered(_rect_candidates_from_mask(closed, arr, min_area), found)
    side = 2 if vertical else 3
    if len(found) >= 2:  # chấm dữ liệu và chỗ đường gấp khúc còn sót lại thường khác bề dày cột
        typical = float(np.median([c.bbox[side] for c in found]))
        extra = [c for c in extra if 0.6 * typical <= c.bbox[side] <= 1.6 * typical]
    return extra


def _bar_candidates(
    image: Image.Image,
    rgb_of_interest: tuple[int, int, int] | None,
    segmentation_model: str,
    vertical: bool = True,
    color_tolerance: float = 32.0,
) -> tuple[list[_Candidate], str]:
    """Tìm các ứng viên cột trên ảnh.

    Args:
        image: Ảnh biểu đồ.
        rgb_of_interest: Màu cột cần tìm (None = mọi cột).
        segmentation_model: "SAM" hoặc "color".
        vertical: True với cột đứng (hướng nối lại cột bị đường vẽ đè cắt đôi).
        color_tolerance: Ngưỡng khoảng cách màu.

    Returns:
        Cặp (danh sách ứng viên, mô tả phương pháp).
    """
    arr = to_rgb_array(image)
    h, w = arr.shape[:2]
    min_area = _bar_min_area(arr)
    if rgb_of_interest is not None:
        mask = color_mask(arr, rgb_of_interest, color_tolerance)
        mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        # Đường/điểm vẽ đè lên cột (biểu đồ kết hợp) cắt cột thành hai mảnh: đóng khe dọc theo chiều cột
        gap = max(3, int(round(0.02 * (h if vertical else w)))) | 1  # kernel lẻ: không làm lệch mép cột
        kernel = np.ones((gap, 1) if vertical else (1, gap), np.uint8)
        closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel).astype(bool)
        cands = _rect_candidates_from_mask(closed, arr, min_area)
        cands += _bars_under_lines(mask, kernel, arr, cands, min_area, vertical)
        return cands, f"color components of RGB {tuple(rgb_of_interest)}"

    reg = get_vision_registry()
    if segmentation_model.upper() == "SAM" and reg.sam_available():
        raw = reg.generate_sam_masks(image, min_area=min_area)
        masks = filter_masks(raw, arr, min_area, 0.9, 0.98, 0.9, False)
        bg = estimate_background_color(arr)
        cands = []
        for m in masks:
            bbox = tuple(int(v) for v in m["bbox"])
            if rectangularity(m["area"], bbox) < 0.7:
                continue
            cands.append(_Candidate(bbox=bbox, area=m["area"], rgb=dominant_color(arr[m["segmentation"]], exclude=[bg]) or (0, 0, 0)))
        # SAM hay sót cột mảnh (rồi tool chọn nhầm hộp chữ): bù bằng các khối màu phẳng SAM chưa có
        cands += [c for c in _color_bar_candidates(arr, min_area) if all(_iou(c.bbox, o.bbox) < 0.5 for o in cands)]
        return cands, "SAM + color segmentation"

    return _color_bar_candidates(arr, min_area), "color segmentation (no SAM)"


def _drop_legend_like(cands: list[_Candidate], vertical: bool) -> list[_Candidate]:
    """Bỏ ứng viên giống marker chú giải: bề rộng khác hẳn bề rộng cột phổ biến và diện tích nhỏ.

    Args:
        cands: Danh sách ứng viên cột.
        vertical: True với cột đứng (so sánh bề rộng), False với cột ngang (so sánh bề cao).

    Returns:
        Danh sách ứng viên đã lọc (giữ nguyên nếu lọc làm rỗng).
    """
    if len(cands) < 3:
        return cands
    thick = [c.bbox[2] if vertical else c.bbox[3] for c in cands]
    big = [t for t, c in zip(thick, cands) if c.area >= np.median([x.area for x in cands])]
    mode = float(np.median(big)) if big else float(np.median(thick))
    max_area = max(c.area for c in cands)
    kept = [
        c for c, t in zip(cands, thick)
        if not (abs(t - mode) > 0.4 * mode and c.area < 0.2 * max_area)
    ]
    return kept or cands


def _draw_boxes(image: Image.Image, boxes: list[Box], chosen: Box | None, label_box: Any = None, line: Any = None) -> Image.Image:
    """Vẽ ứng viên (xanh), phần tử được chọn (đỏ đậm), nhãn trục (xanh lá) để kiểm chứng.

    Args:
        image: Ảnh nền.
        boxes: Hộp (x, y, w, h) các ứng viên.
        chosen: Hộp được chọn.
        label_box: Hộp chữ nhãn trục (xyxy) nếu có.
        line: Đường tham chiếu ((x1, y1), (x2, y2)) nếu có.

    Returns:
        Ảnh mới đã vẽ.
    """
    vis = image.copy().convert("RGB")
    draw = ImageDraw.Draw(vis)
    for (x, y, w, h) in boxes:
        draw.rectangle([x, y, x + w, y + h], outline=(0, 120, 255), width=1)
    if label_box is not None:
        draw.rectangle(list(label_box), outline=(0, 170, 0), width=3)
    if line is not None:
        draw.line(list(line), fill=(0, 170, 0), width=1)
    if chosen is not None:
        x, y, w, h = chosen
        draw.rectangle([x - 2, y - 2, x + w + 2, y + h + 2], outline=(255, 0, 0), width=4)
    return vis


# =============================================================================
# 1. compute_segment_area (Pie, Ring, Treemap)
# =============================================================================
@chart_tool("chart_specific")
def compute_segment_area(
    image: Image.Image,
    filter_rgb: tuple[int, int, int] | None = None,
    measure: str = "pixels",
    masks: list[dict[str, Any]] | None = None,
    filter_segment: list[int] | None = None,
    color_tolerance: int = 25,
) -> tuple[Image.Image, int]:
    """Tính diện tích một phần biểu đồ: đếm pixel theo màu, đếm pixel trong mask SAM, hoặc đếm chấm.

    Args:
        image: Ảnh biểu đồ (nên đã clean_chart_image để bỏ chú giải/tiêu đề).
        filter_rgb: Màu cần đo; None = toàn bộ phần không phải nền.
        measure: "pixels" (đếm pixel) hoặc "discrete-dots" (đếm số phần tử rời rạc, ví dụ waffle/dot).
        masks: Danh sách mask từ segment_and_mark (tùy chọn).
        filter_segment: Số nhãn mask cần cộng diện tích (đánh số từ 1 như ảnh labeled).
        color_tolerance: Ngưỡng khoảng cách màu khi lọc theo `filter_rgb`.

    Returns:
        Cặp (ảnh trực quan vùng được đếm, diện tích: số pixel hoặc số chấm).

    Raises:
        ValueError: Nếu `measure` không hỗ trợ.
    """
    image = ensure_pil(image)
    arr = to_rgb_array(image)
    bg = estimate_background_color(arr)
    if measure not in ("pixels", "discrete-dots"):
        raise ValueError(f"Chế độ đo không hỗ trợ: '{measure}' (chọn 'pixels' hoặc 'discrete-dots').")

    if masks is not None and filter_segment:
        sel = np.zeros(arr.shape[:2], dtype=bool)
        by_label = {int(m.get("label", i + 1)): m for i, m in enumerate(masks)}
        for idx in filter_segment:
            if int(idx) in by_label:
                sel |= by_label[int(idx)]["segmentation"]
        what = f"segments {list(filter_segment)}"
    elif filter_rgb is not None:
        sel = color_mask(arr, filter_rgb, color_tolerance)
        what = f"RGB {tuple(filter_rgb)}"
    else:
        sel = foreground_mask(arr, bg, tolerance=30)
        what = "all non-background"

    if measure == "discrete-dots":
        comps = connected_components(sel, min_area=3)
        value = len(comps)
        vis = highlight_mask(image, sel)
        draw = ImageDraw.Draw(vis)
        for c in comps:
            x, y, w, h = c.bbox
            draw.rectangle([x, y, x + w, y + h], outline=(0, 0, 0), width=1)
        label = f"{value} dots"
    else:
        value = int(sel.sum())
        vis = highlight_mask(image, sel)
        label = f"{value} pixels"
    return add_caption_banner(vis, f"compute_segment_area [{what}]: {label}\n{HIGHLIGHT_NOTE}", 14), value


# =============================================================================
# 2-3. get_bar, compute_bar_height (Bar, Histogram, Combination)
# =============================================================================
def _value_axis_is_x(image: Image.Image) -> bool:
    """Theo mốc trục của metadata, giá trị nằm trên trục x (biểu đồ cột ngang) hay không.

    Chỉ kết luận khi chắc: mốc x đều là số, có 0/số âm/phần trăm, không phải dãy năm, còn trục y không phải số.

    Args:
        image: Ảnh biểu đồ.

    Returns:
        True nếu là cột ngang.
    """
    x_tickers, y_tickers = layout_tickers("x", image), layout_tickers("y", image)
    lang_hint = number_lang_hint()
    values = [parse_tick_value(t, lang_hint) for t in x_tickers]
    if len(values) < 3 or any(v is None for v in values) or all(looks_like_year(v) for v in values):
        return False
    if min(values) > 0 and not any("%" in t for t in x_tickers):
        return False
    numeric_y = sum(parse_tick_value(t, lang_hint) is not None for t in y_tickers)
    return not y_tickers or 2 * numeric_y < len(y_tickers)


def _grid_position(cands: list[_Candidate], count: int, index: int, vertical: bool) -> float | None:
    """Vị trí hạng mục thứ `index` trên lưới cột cách đều, khi lưới có đúng `count` vị trí.

    Cột tìm được thường có mảng thừa (không nằm trên lưới, hẹp/rộng khác thường) và cột sót (giá trị gần 0),
    nên không đếm thẳng mà khớp lưới rồi đếm số vị trí từ cột đầu tới cột cuối.

    Args:
        cands: Ứng viên cột (mọi màu).
        count: Số mốc trục hạng mục.
        index: Thứ tự mốc cần tìm (từ 0).
        vertical: True với cột đứng.

    Returns:
        Tọa độ tâm dọc theo trục, hoặc None nếu không đủ căn cứ.
    """
    if len(cands) < 2:
        return None
    axis = 0 if vertical else 1
    typical = float(np.median([c.bbox[axis + 2] for c in cands if c.area >= np.median([x.area for x in cands])]))
    spans = sorted((c.bbox[axis], c.bbox[axis] + c.bbox[axis + 2]) for c in cands
                   if 0.6 * typical <= c.bbox[axis + 2] <= 1.6 * typical)
    groups: list[list[float]] = []  # đoạn cột chồng và các cột sát nhau của một hạng mục gộp làm một
    for start, end in spans:
        if groups and start <= groups[-1][1] + max(2.0, 0.25 * typical):
            groups[-1][1] = max(groups[-1][1], end)
        else:
            groups.append([start, end])
    centers = np.array([(a + b) / 2.0 for a, b in groups])
    if len(centers) < 2:
        return None
    pitch = float(np.median(np.diff(centers)))

    def on_grid(anchor: float) -> np.ndarray:
        offset = centers - anchor
        return np.abs(offset - np.round(offset / pitch) * pitch) <= 0.15 * pitch

    anchor = max(centers, key=lambda a: int(on_grid(a).sum()))
    inliers = centers[on_grid(anchor)]
    k = np.round((inliers - anchor) / pitch)
    k -= k.min()
    if len(np.unique(k)) < max(2, math.ceil(0.7 * count)) or int(k.max()) + 1 != count:
        return None
    slope, offset = np.polyfit(k, inliers, 1)
    return float(slope * index + offset)


def _position_from_tick_order(image: Image.Image, label: str) -> float | None:
    """Tâm cột của nhãn `label` suy từ thứ tự mốc trục x trong metadata (khi OCR không đọc được nhãn).

    Chỉ áp cho cột đứng: thứ tự mốc của trục x là trái -> phải, còn trục y của cột ngang không chắc chiều.

    Args:
        image: Ảnh biểu đồ.
        label: Nhãn cần tìm, phải trùng một mốc của metadata.

    Returns:
        Hoành độ tâm, hoặc None nếu không đủ căn cứ.
    """
    keys = [compact_label(t) for t in layout_tickers("x", image)]
    key = compact_label(label)
    if len(keys) < 3 or not key or key not in keys:
        return None
    arr = to_rgb_array(image)
    cands = _color_bar_candidates(arr, _bar_min_area(arr))
    legend = layout_box("legend", image)
    if legend is not None:
        cands = [c for c in cands if not (legend[0] <= c.cx <= legend[2] and legend[1] <= c.cy <= legend[3])]
    return _grid_position(_drop_legend_like(cands, True), len(keys), keys.index(key), True)


def _outside_label_row(cands: list[_Candidate], label_box: Any, size: tuple[int, int], vertical: bool) -> list[_Candidate]:
    """Bỏ ứng viên nằm trọn trong hàng/cột chữ của trục (nét chữ nhãn hay bị nhận là cột).

    Args:
        cands: Ứng viên cột.
        label_box: Hộp chữ của nhãn (xyxy).
        size: Kích thước ảnh.
        vertical: True với cột đứng.

    Returns:
        Ứng viên còn lại; nguyên danh sách nếu hộp nhãn không nằm ở dải trục.
    """
    W, H = size
    x1, y1, x2, y2 = label_box
    if vertical:
        return cands if (y1 + y2) / 2 < 0.7 * H else [c for c in cands if c.bbox[1] < y1 - 2]
    return cands if (x1 + x2) / 2 > 0.35 * W else [c for c in cands if c.bbox[0] + c.bbox[2] > x2 + 2]


def _color_text(rgb: Any) -> str:
    """Màu dạng "(r, g, b)" để đưa vào thông báo lỗi.

    Args:
        rgb: Bộ màu.

    Returns:
        Chuỗi.
    """
    return str(tuple(int(v) for v in rgb[:3]))


def _signed_lengths(cands: list[_Candidate], vertical: bool) -> list[float]:
    """Chiều dài cột có dấu so với đường chân cột (cột âm mang dấu trừ), để biết cột giá trị lớn nhất / nhỏ nhất.

    Đường chân là mép được nhiều cột dùng chung nhất. Cột không chạm đường chân (đoạn chồng) tính theo đầu xa.

    Args:
        cands: Ứng viên cột.
        vertical: True với cột đứng.

    Returns:
        Chiều dài (pixel) theo thứ tự `cands`.
    """
    # (đầu ở phía giá trị nhỏ, đầu ở phía giá trị lớn) theo trục giá trị hướng dương
    spans = [(-(c.bbox[1] + c.bbox[3]), -c.bbox[1]) if vertical else (c.bbox[0], c.bbox[0] + c.bbox[2]) for c in cands]
    ends = [v for span in spans for v in span]
    base = max(ends, key=lambda b: sum(abs(v - b) <= 3 for v in ends))
    return [low - base if abs(high - base) <= 3 < abs(low - base) else high - base for low, high in spans]


def _print_all_bars(cands: list[_Candidate], vertical: bool, with_color: bool) -> None:
    """In mọi cột tìm được để model đếm / tìm cực trị (giá trị trả về chỉ là một cột).

    Số lượng, cột giá trị lớn nhất và nhỏ nhất đứng đầu để còn lại khi stdout bị cắt.

    Args:
        cands: Ứng viên cột.
        vertical: True với cột đứng.
        with_color: True thì ghi kèm màu từng cột (khi không lọc màu).
    """
    ordered = sorted(cands, key=lambda c: c.cx if vertical else c.cy)
    lengths = _signed_lengths(ordered, vertical)
    largest = ordered[int(np.argmax(lengths))].bbox
    smallest = ordered[int(np.argmin(lengths))].bbox
    boxes = ", ".join(f"{c.bbox} {_color_text(c.rgb)}" if with_color else str(c.bbox) for c in ordered)
    side = "left to right" if vertical else "top to bottom"
    print(f"get_bar: {len(ordered)} bars found, largest value {largest}, smallest value {smallest} "
          f"(negative bars are below the baseline). All bars {side} "
          f"(x, y, w, h): [{boxes}]")


@chart_tool("chart_specific")
def get_bar(
    image: Image.Image,
    rgb_of_interest: tuple[int, int, int] | None = None,
    ticker_label: str | None = None,
    segmentation_model: str = "SAM",
    bar_orientation: str = "vertical",
) -> Box | None:
    """Tìm hộp bao (x, y, w, h) của cột khớp màu và/hoặc nhãn trục.

    Phân đoạn các vùng cột, lọc theo màu nếu có, định vị nhãn trục nếu có, rồi chọn cột chứa nhãn
    (cột đứng: theo x; cột ngang: theo y), không có thì cột gần nhãn nhất.

    Args:
        image: Ảnh biểu đồ (nên đã clean_chart_image).
        rgb_of_interest: Màu cột cần tìm (từ get_marker_rgb).
        ticker_label: Nhãn trục của cột (ví dụ "2020", "March", "Region C").
        segmentation_model: "SAM" (mặc định) hoặc "color".
        bar_orientation: "vertical", "horizontal" hoặc "vertical-right" (cột đọc theo trục y phải).
            "vertical" được đổi thành "horizontal" khi mốc trục của metadata cho thấy giá trị nằm trên trục x.

    Returns:
        Hộp (x, y, w, h) của cột tìm được. Không có `ticker_label` thì trả cột lớn nhất và IN RA mọi cột.

    Raises:
        ValueError: Nếu không có cột nào đúng màu, không định vị được nhãn, hoặc cột gần nhất ở xa nhãn.
    """
    image = ensure_pil(image)
    note = ""
    if bar_orientation == "vertical" and _value_axis_is_x(image):
        bar_orientation = "horizontal"
        note = "\nNOTE: values are on the x-axis, treated as horizontal bars."
    vertical = bar_orientation in ("vertical", "vertical-right")
    cands, method = _bar_candidates(image, rgb_of_interest, segmentation_model, vertical)
    cands = _drop_legend_like(_without_legend(cands, image), vertical)  # ô màu chú giải, chữ tiêu đề không phải cột

    def all_colors() -> list[_Candidate]:
        arr = to_rgb_array(image)
        return _color_bar_candidates(arr, _bar_min_area(arr))

    def fail(message: str, boxes: list[_Candidate]) -> None:
        emit_visual(add_caption_banner(_draw_boxes(image, [c.bbox for c in boxes], None),
                                       f"get_bar ({method}): NO bar selected", 13), "get_bar")
        raise ValueError(message)

    if not cands:
        seen: list[str] = []
        for c in sorted(all_colors(), key=lambda c: -c.area):
            if _color_text(c.rgb) not in seen:
                seen.append(_color_text(c.rgb))
        wanted = f" màu {_color_text(rgb_of_interest)}" if rgb_of_interest is not None else ""
        fail(f"get_bar: không tìm thấy cột nào{wanted}. Màu cột tìm được trên ảnh: {seen[:8]}.", [])

    label_box = None
    line = None
    if ticker_label is not None:
        label = str(ticker_label)
        try:
            center, label_box, how = _locate_ticker(image, label, "x" if vertical else "y")
        except ValueError:
            center = _position_from_tick_order(image, label) if vertical else None
            if center is None:
                raise
            how = "metadata tick order (label NOT read by OCR, check the picture)"
        if label_box is not None and how.startswith("ocr"):
            cands = _outside_label_row(cands, label_box, image.size, vertical)
        axis = 0 if vertical else 1
        dim = image.width if vertical else image.height

        def dist(c: _Candidate) -> float:
            return abs((c.cx if vertical else c.cy) - center)

        if not cands:
            fail(f"get_bar: không có cột nào tại nhãn '{label}'.", [])
        thick = float(np.median([c.bbox[axis + 2] for c in cands]))
        covering = [c for c in cands if dist(c) <= 0.5 * c.bbox[axis + 2] <= thick]
        chosen = max(covering, key=lambda c: c.area) if covering else min(cands, key=lambda c: (round(dist(c), 0), -c.area))
        allowed = max(thick, 0.05 * dim)
        if dist(chosen) > allowed:
            here = [c for c in all_colors() if dist(c) <= 0.5 * c.bbox[axis + 2]]
            if rgb_of_interest is not None and here:
                other = _color_text(max(here, key=lambda c: c.area).rgb)
                hint = f"Cột đứng đúng tại nhãn có màu {other}; truyền màu đó hoặc bỏ rgb_of_interest."
            else:
                hint = "Giá trị tại nhãn này có thể bằng 0 (hoặc cột quá nhỏ), hoặc sai bar_orientation."
            wanted = f" màu {_color_text(rgb_of_interest)}" if rgb_of_interest is not None else ""
            fail(f"get_bar: không có cột{wanted} tại nhãn '{label}' (cột gần nhất cách {dist(chosen):.0f}px). {hint}",
                 cands)
        w, h = image.size
        line = ((center, 0), (center, h)) if vertical else ((0, center), (w, center))
        note = f" | label '{label}' via {how} at {center:.0f}px" + note
    else:
        chosen = max(cands, key=lambda c: c.area)
        if len(cands) > 1:
            note += f"\nNOTE: {len(cands)} candidates, returned the largest; pass ticker_label to disambiguate."
            _print_all_bars(cands, vertical, rgb_of_interest is None)

    vis = _draw_boxes(image, [c.bbox for c in cands], chosen.bbox, label_box, line)
    emit_visual(
        add_caption_banner(vis, f"get_bar ({method}): selected (x,y,w,h)={chosen.bbox}{note}", 13),
        "get_bar",
    )
    return tuple(int(v) for v in chosen.bbox)


def _tickers_of_right_axis(image: Image.Image, tickers: list | None, threshold: float) -> bool:
    """Mốc trục model truyền vào có phải của trục PHẢI hay không (model quên đặt "vertical-right").

    Chỉ kết luận khi chắc: mốc không khớp mốc trục trái của metadata, OCR trục trái không khớp, OCR trục phải khớp.

    Args:
        image: Ảnh biểu đồ.
        tickers: `y_axis_tickers` được truyền vào.
        threshold: Tỉ lệ vùng quét.

    Returns:
        True nếu nên đo theo trục phải.
    """
    lang_hint = number_lang_hint()
    wanted = {v for v in (parse_tick_value(str(t), lang_hint) for t in tickers or []) if v is not None}
    left = {v for v in (parse_tick_value(t, lang_hint) for t in layout_tickers("y", image)) if v is not None}
    if len(wanted) < 2 or len(wanted & left) >= 2:
        return False
    thr = max(threshold, 0.15)
    for axis, is_right in (("y", False), ("right_y", True)):
        try:
            values, _pix, _region, _raw, matched = _axis_once(image, axis, thr, [str(t) for t in tickers], "auto")
        except Exception:  # noqa: BLE001 - OCR lỗi thì giữ hướng model khai
            return False
        if matched and len(values) >= 2:
            return is_right
    return False


@chart_tool("chart_specific")
def compute_bar_height(
    image: Image.Image,
    bar_of_interest: Box,
    bar_orientation: str = "vertical",
    axis_threshold: float = 0.15,
    x_axis_tickers: list[str] | None = None,
    y_axis_tickers: list[str] | None = None,
    x_axis_title: str | None = None,
    y_axis_title: str | None = None,
) -> float:
    """Quy đổi hộp pixel của một cột sang giá trị (chiều cao cột đứng / chiều dài cột ngang).

    Định vị trục bằng OCR (`axis_localizer`), nội suy hai đầu cột rồi suy ra giá trị:
    - Cột xuất phát từ mốc 0 (hoặc từ mép trục khi trục không chứa 0): giá trị = đầu xa của cột.
    - Cột âm (đầu trên chạm mốc 0): trả về giá trị âm.
    - Đoạn cột chồng (không chạm mốc 0): giá trị = hiệu hai đầu.

    Args:
        image: Ảnh biểu đồ.
        bar_of_interest: Hộp (x, y, w, h) từ get_bar (hoặc một mask có khóa "bbox").
        bar_orientation: "vertical" (trục y trái), "vertical-right" (trục y phải), "horizontal" (trục x).
            "vertical" được đổi thành "horizontal" khi mốc trục của metadata cho thấy giá trị nằm trên trục x.
        axis_threshold: Tỉ lệ ảnh quét tìm mốc trục.
        x_axis_tickers: Mốc trục x đọc sẵn (dùng cho cột ngang).
        y_axis_tickers: Mốc trục y đọc sẵn (dùng cho cột đứng).
        x_axis_title: Tiêu đề trục x (chỉ để ghi chú).
        y_axis_title: Tiêu đề trục y (chỉ để ghi chú).

    Returns:
        Giá trị của cột theo đơn vị trục.

    Raises:
        ValueError: Nếu `bar_of_interest` rỗng hoặc hướng cột không hợp lệ.
    """
    image = ensure_pil(image)
    if isinstance(bar_of_interest, dict):  # agent hay đưa thẳng một mask của segment_and_mark
        bar_of_interest = bar_of_interest.get("bbox")
    if bar_of_interest is None:
        raise ValueError("bar_of_interest là None: get_bar không tìm thấy cột. Hãy kiểm tra màu/nhãn trục.")
    x, y, w, h = (int(v) for v in bar_of_interest)
    if bar_orientation == "vertical" and _value_axis_is_x(image):
        bar_orientation = "horizontal"
    side_note = ""
    if bar_orientation == "vertical" and _tickers_of_right_axis(image, y_axis_tickers, axis_threshold):
        bar_orientation = "vertical-right"
        side_note = "\nNOTE: y_axis_tickers match the RIGHT axis, measured on the right axis."
        print("compute_bar_height: y_axis_tickers khớp trục PHẢI nên đo theo trục phải (bar_orientation='vertical-right').")
    if bar_orientation in ("vertical", "vertical-right"):
        axis = "y" if bar_orientation == "vertical" else "right_y"
        vals, pix = axis_localizer(image, axis=axis, axis_threshold=max(axis_threshold, 0.15), axis_tickers=y_axis_tickers)
        far, near = interpolate_pixel_to_value(y, vals, pix), interpolate_pixel_to_value(y + h, vals, pix)
        title = y_axis_title
    elif bar_orientation == "horizontal":
        vals, pix = axis_localizer(image, axis="x", axis_threshold=max(axis_threshold, 0.15), axis_tickers=x_axis_tickers)
        far, near = interpolate_pixel_to_value(x + w, vals, pix), interpolate_pixel_to_value(x, vals, pix)
        title = x_axis_title
    else:
        raise ValueError(f"Hướng cột không hợp lệ: '{bar_orientation}' (vertical | vertical-right | horizontal).")

    rng = max(vals) - min(vals) or 1.0
    tol = 0.02 * rng
    axis_has_zero = min(vals) - tol <= 0 <= max(vals) + tol
    if abs(far) <= tol and near < -tol:
        value, rule = near, "negative bar (end at 0)"
    elif abs(near) <= tol:
        value, rule = far, "bar from 0"
    elif not axis_has_zero and abs(near - min(vals)) <= 0.05 * rng:
        value, rule = far, "bar from axis start (axis without 0)"
    else:
        value, rule = far - near, "segment (far - near)"

    vis = image.copy()
    draw = ImageDraw.Draw(vis)
    draw.rectangle([x, y, x + w, y + h], outline=(255, 0, 0), width=3)
    if bar_orientation == "horizontal":
        draw.line([(x, y - 8), (x, y + h + 8)], fill=(0, 160, 0), width=2)
        draw.line([(x + w, y - 8), (x + w, y + h + 8)], fill=(255, 0, 255), width=2)
    else:
        draw.line([(x - 8, y), (x + w + 8, y)], fill=(255, 0, 255), width=2)
        draw.line([(x - 8, y + h), (x + w + 8, y + h)], fill=(0, 160, 0), width=2)
    for p in pix:
        if bar_orientation == "horizontal":
            draw.line([(p, image.height - 6), (p, image.height)], fill=(0, 90, 255), width=2)
        else:
            draw.line([(0, p), (6, p)], fill=(0, 90, 255), width=2)
    caption = (
        f"compute_bar_height: far end={far:.4g}, near end={near:.4g} -> value={value:.4g} [{rule}]"
        + (f" ({title})" if title else "")
        + f"\naxis values={vals}"
        + side_note
    )
    emit_visual(add_caption_banner(vis, caption, 13), "compute_bar_height")
    return float(value)


# =============================================================================
# 4-5. get_boxplot, compute_boxplot_entity (Box plot, Candlestick)
# =============================================================================
def _rect_contours(arr: np.ndarray, min_area: int) -> list[_Candidate]:
    """Tìm hình chữ nhật theo đường viền (cho boxplot không tô màu).

    Args:
        arr: Ảnh RGB dạng mảng.
        min_area: Diện tích tối thiểu.

    Returns:
        Danh sách ứng viên (hộp viền ngoài).
    """
    h, w = arr.shape[:2]
    bg = estimate_background_color(arr)
    edges = (color_distance(arr, bg) > 60).astype(np.uint8)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    out: list[_Candidate] = []
    for c in contours:
        x, y, cw, ch = cv2.boundingRect(c)
        if cw * ch < min_area or cw * ch > 0.4 * h * w or cw < 4 or ch < 4:
            continue
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.03 * peri, True)
        if len(approx) != 4 or abs(cv2.contourArea(c)) < 0.8 * cw * ch:
            continue
        if any(abs(x - o.bbox[0]) <= 4 and abs(y - o.bbox[1]) <= 4 and abs(cw - o.bbox[2]) <= 8 for o in out):
            continue
        rgb = dominant_color(arr[y + ch // 4: y + 3 * ch // 4, x + cw // 4: x + 3 * cw // 4], exclude=[bg]) or bg
        out.append(_Candidate(bbox=(x, y, cw, ch), area=cw * ch, rgb=rgb))
    return out


def _uncovered(extra: list[_Candidate], found: list[_Candidate]) -> list[_Candidate]:
    """Ứng viên trong `extra` ở vùng chưa ứng viên nào trong `found` phủ tới nửa diện tích.

    Args:
        extra: Ứng viên tìm thêm.
        found: Ứng viên đã có.

    Returns:
        Phần của `extra` không trùng.
    """
    def covered(c: _Candidate, o: _Candidate) -> bool:
        x, y, w, h = c.bbox
        ox, oy, ow, oh = o.bbox
        inter = max(0, min(x + w, ox + ow) - max(x, ox)) * max(0, min(y + h, oy + oh) - max(y, oy))
        return inter >= 0.5 * w * h

    return [c for c in extra if not any(covered(c, o) for o in found)]


def _without_legend(cands: list[_Candidate], image: Image.Image) -> list[_Candidate]:
    """Bỏ ứng viên nằm trong vùng chú giải hoặc tiêu đề của metadata (marker chú giải không phải dữ liệu).

    Args:
        cands: Ứng viên.
        image: Ảnh đang xử lý.

    Returns:
        Ứng viên còn lại.
    """
    skip = [box for box in (layout_box("legend", image), layout_box("title", image)) if box]
    return [c for c in cands if not any(x1 <= c.cx <= x2 and y1 <= c.cy <= y2 for x1, y1, x2, y2 in skip)]


def _column_of(groups: list[Box], center: float, vertical: bool, every_element: bool, reach: float) -> list[Box]:
    """Các phần tử của hạng mục tại tọa độ nhãn `center`.

    Trong các phần tử nằm đè lên `center` lấy phần tử lớn nhất (hộp, không phải chấm ngoại lai cùng cột);
    không có thì lấy phần tử gần nhất trong tầm `reach`.

    Args:
        groups: Một hộp cho mỗi boxplot hoặc marker.
        center: Tọa độ nhãn dọc trục hạng mục.
        vertical: True với biểu đồ đứng.
        every_element: True (có lọc màu) thì lấy mọi phần tử cùng cột, để đọc được biểu đồ marker.
        reach: Khoảng cách tối đa (pixel) từ nhãn tới một phần tử nhỏ của cột đó.

    Returns:
        Hộp theo thứ tự tọa độ trục giá trị (trên xuống hoặc trái sang); rỗng nếu không có gì tại nhãn.
    """
    def along(b: Box) -> float:
        return b[0] + b[2] / 2.0 if vertical else b[1] + b[3] / 2.0

    def side(b: Box) -> int:
        return b[2] if vertical else b[3]

    def area(b: Box) -> int:
        return b[2] * b[3]

    covering = [b for b in groups if abs(along(b) - center) <= max(side(b) / 2.0, 3)]
    if covering:
        best = max(covering, key=area)
    else:
        best = min(groups, key=lambda b: abs(along(b) - center))
        if abs(along(best) - center) > max(side(best), reach):
            return []
    if not every_element:
        return [best]
    column = [b for b in groups if abs(along(b) - along(best)) <= 0.5 * side(best)]
    solid = [b for b in column if min(b[2], b[3]) >= 3] or column
    main = max(solid, key=area)
    if all(area(main) >= 4 * area(b) for b in solid if b != main):
        return [main]  # một hộp thật kèm vài chấm nhỏ (ngoại lai) cùng màu
    return sorted(solid, key=lambda b: b[1] if vertical else b[0])


@chart_tool("chart_specific")
def get_boxplot(
    image: Image.Image,
    masks: list[dict[str, Any]] | None = None,
    rgb_of_interest: tuple[int, int, int] | None = None,
    ticker_label: str | None = None,
    box_labels_of_interest: list[int] | None = None,
    boxplot_orientation: str = "vertical",
    axis_threshold: float = 0.15,
) -> list[Box]:
    """Tìm hộp của boxplot (hoặc thân nến, marker) theo màu, nhãn trục hoặc chỉ số mask.

    Args:
        image: Ảnh biểu đồ.
        masks: Mask từ segment_and_mark (tùy chọn; không có thì tự tìm theo màu/đường viền).
        rgb_of_interest: Màu hộp cần tìm.
        ticker_label: Nhãn trục của hộp (ví dụ "Tuesday", "2018").
        box_labels_of_interest: Số nhãn mask (theo ảnh labeled của segment_and_mark).
        boxplot_orientation: "vertical" hoặc "horizontal" ("vertical-right" cũng là đứng).
        axis_threshold: Tỉ lệ ảnh quét tìm nhãn trục.

    Returns:
        Danh sách (x, y, w, h), MỘT hộp cho mỗi boxplot (hai nửa tách bởi vạch trung vị đã gộp).
        Có `ticker_label` và `rgb_of_interest` thì trả mọi phần tử màu đó trong cột (biểu đồ marker), xếp từ
        trên xuống. Không lọc theo nhãn thì trả mọi hộp tìm được.
    """
    image = ensure_pil(image)
    arr = to_rgb_array(image)
    h, w = arr.shape[:2]
    vertical = str(boxplot_orientation).lower().startswith("vertical")
    min_area = max(20, int(0.00005 * h * w))
    bg = estimate_background_color(arr)

    if masks and box_labels_of_interest:
        by_label = {int(m.get("label", i + 1)): m for i, m in enumerate(masks)}
        cands = [
            _Candidate(tuple(int(v) for v in by_label[i]["bbox"]), int(by_label[i]["area"]),
                       tuple(by_label[i].get("rgb", (0, 0, 0))))
            for i in box_labels_of_interest if int(i) in by_label
        ]
        method = f"mask labels {list(box_labels_of_interest)}"
    else:
        if masks:
            cands = [
                _Candidate(tuple(int(v) for v in m["bbox"]), int(m["area"]),
                           tuple(m.get("rgb") or dominant_color(arr[m["segmentation"]], exclude=[bg]) or (0, 0, 0)))
                for m in masks if rectangularity(int(m["area"]), tuple(m["bbox"])) >= 0.6
            ]
            method = "segment_and_mark masks"
        elif rgb_of_interest is not None:
            mask = color_mask(arr, rgb_of_interest, 32)
            cands = _rect_candidates_from_mask(mask, arr, min_area)
            cands += [_Candidate(box, area, tuple(int(v) for v in rgb_of_interest))
                      for box, area in marker_boxes(mask, min_area, int(0.04 * max(h, w)))]
            method = f"color components of RGB {tuple(rgb_of_interest)}"
        else:
            fg = foreground_mask(arr, bg, 40)
            px = arr.astype(np.int16)
            sat = px.max(axis=-1) - px.min(axis=-1)
            colored = fg & (sat > 25)
            # râu cùng màu viền dính vào hộp làm khối hết "chữ nhật": tìm thêm trên mặt nạ đã bỏ nét mảnh
            solid_mask = cv2.morphologyEx(colored.astype(np.uint8), cv2.MORPH_OPEN, np.ones((7, 7), np.uint8)).astype(bool)
            cands = _rect_candidates_from_mask(colored, arr, min_area, 0.7) + _rect_contours(arr, min_area)
            cands += _uncovered(_rect_candidates_from_mask(solid_mask, arr, min_area, 0.7), cands)
            method = "colored components + rectangle contours"
            # đường lưới + râu có thể khép thành một "hộp" rỗng rất rộng: bỏ viền rỗng rộng hơn hẳn hộp tô màu
            def filled(c: _Candidate) -> bool:
                x, y, cw, ch = c.bbox
                return float((color_distance(arr[y:y + ch, x:x + cw], bg) > 30).mean()) >= 0.5

            def thickness(c: _Candidate) -> int:
                return c.bbox[2] if vertical else c.bbox[3]

            solid = sorted(thickness(c) for c in cands if filled(c))
            if solid:
                widest = solid[-1]
                if sum(t >= 0.5 * widest for t in solid) >= 3:  # đủ hộp tô màu để biết bề rộng chuẩn
                    cands = [c for c in cands if thickness(c) <= 1.5 * widest or filled(c)]
        if rgb_of_interest is not None and masks:
            cands = [c for c in cands if np.linalg.norm(np.array(c.rgb) - np.array(rgb_of_interest)) <= 45]

    if not box_labels_of_interest:
        cands = _without_legend(cands, image)
    label_box, how = None, ""
    center = None
    if ticker_label is not None and cands:
        center, label_box, how = _locate_ticker(image, str(ticker_label), "x" if vertical else "y", axis_threshold)
        # chữ nhãn và mọi thứ phía ngoài trục không phải hộp (chỉ khi nhãn thật sự nằm ở phía trục)
        if label_box is not None and (label_box[1] > 0.5 * h if vertical else label_box[2] < 0.5 * w):
            cands = [c for c in cands if (c.cy < label_box[1] - 2 if vertical else c.cx > label_box[2] + 2)]

    segments = [tuple(int(v) for v in c.bbox) for c in cands]
    boxes = [union_box([segments[i] for i in group]) for group in group_segments(segments, arr, vertical)]
    flat = ""
    if center is not None and boxes:
        sizes = sorted(b[2] if vertical else b[3] for b in boxes)
        typical = sizes[int(0.75 * (len(sizes) - 1))]  # bề rộng hộp, không tính chấm nhỏ
        column = _column_of(boxes, center, vertical, rgb_of_interest is not None,
                            0.05 * (w if vertical else h))
        if not column or max(b[2] if vertical else b[3] for b in column) < 0.5 * typical:
            skip = [(b[0], b[1], b[2] - b[0], b[3] - b[1]) for b in
                    (layout_box("legend", image), layout_box("title", image)) if b]
            line = find_flat_box(arr, center, typical, vertical, skip) if rgb_of_interest is None else None
            if line is not None:
                column, flat = [line], " | hộp dẹt (Q1 = Q3): chỉ thấy một vạch"
        if not column:
            nearest = min(abs((b[0] + b[2] / 2.0 if vertical else b[1] + b[3] / 2.0) - center) for b in boxes)
            raise ValueError(
                f"get_boxplot: không thấy hộp hay marker nào tại nhãn '{ticker_label}' (phần tử gần nhất cách "
                f"{nearest:.0f} px, thuộc hạng mục khác). Thử bỏ rgb_of_interest hoặc dùng segment_and_mark."
            )
        boxes = column
    elif boxes and rgb_of_interest is None and not box_labels_of_interest:
        # không lọc gì: chấm ngoại lai hẹp hơn hẳn hộp thì không tính là hộp (để đếm đúng số hộp)
        largest = max(boxes, key=lambda b: b[2] * b[3])
        typical = largest[2] if vertical else largest[3]
        boxes = [b for b in boxes if (b[2] if vertical else b[3]) >= 0.5 * typical]

    vis = _draw_boxes(image, segments, None, label_box)
    draw = ImageDraw.Draw(vis)
    for (x, y, bw, bh) in boxes:
        draw.rectangle([x - 2, y - 2, x + bw + 2, y + bh + 2], outline=(255, 0, 0), width=3)
    shown = boxes if len(boxes) <= 12 else f"{boxes[:12]} ..."
    note = (f" | label position from {how}" if how.startswith("ordinal") else "") + flat
    emit_visual(add_caption_banner(vis, f"get_boxplot ({method}): {len(boxes)} box(es) {shown}{note}", 13),
                "get_boxplot")
    return boxes


def _scan_whisker(fg: np.ndarray, start: int, step: int, line_idx: list[int], vertical: bool, gap_tol: int = 4) -> int:
    """Quét dọc theo trục giữa của hộp ra ngoài để tìm đầu mút râu (whisker).

    Args:
        fg: Mặt nạ pixel thuộc màu râu.
        start: Vị trí bắt đầu (mép hộp).
        step: -1 (lên/trái) hoặc +1 (xuống/phải).
        line_idx: Các chỉ số cột (hộp đứng) hoặc hàng (hộp ngang) của đường giữa.
        vertical: True với hộp đứng.
        gap_tol: Số pixel trống liên tiếp tối đa cho phép (râu nét đứt).

    Returns:
        Vị trí đầu mút râu (bằng `start` nếu không có râu).
    """
    limit = fg.shape[0] if vertical else fg.shape[1]
    last, gap, pos = start, 0, start + step
    while 0 <= pos < limit:
        hit = fg[pos, line_idx].any() if vertical else fg[line_idx, pos].any()
        if hit:
            last, gap = pos, 0
        else:
            gap += 1
            if gap > gap_tol:
                break
        pos += step
    return last


@chart_tool("chart_specific")
def compute_boxplot_entity(
    image: Image.Image,
    boxplot_of_interest: list[Box],
    boxplot_orientation: str = "vertical",
    entity_of_interest: str = "median",
    axis_threshold: float = 0.15,
    x_axis_tickers: list[str] | None = None,
    y_axis_tickers: list[str] | None = None,
) -> float:
    """Tính một đại lượng thống kê của boxplot bằng cách quy đổi tọa độ pixel sang giá trị trục.

    Q1/Q3 là hai mép hộp, trung vị là đường chia giữa hai đoạn (hoặc tâm vạch tương phản trong hộp),
    min/max là đầu mút râu tìm bằng cách quét dọc đường giữa; điểm nằm ngoài râu được in ra và ghi trên ảnh.
    "mean" là marker (×, tam giác, chấm) trong hộp. Với nến (candlestick): q3/q1 = đỉnh/đáy thân nến,
    max/min = đỉnh/đáy bấc (high/low). Hộp là một marker (chấm, thoi) thì "median" cho tâm marker.

    Args:
        image: Ảnh biểu đồ.
        boxplot_of_interest: MỘT hộp (x, y, w, h) từ get_boxplot, đặt trong danh sách (hai nửa cũng được).
        boxplot_orientation: "vertical" hoặc "horizontal".
        entity_of_interest: "median" | "q2" | "q1" | "q3" | "min" | "max" | "range" | "iqr" | "mean".
        axis_threshold: Tỉ lệ ảnh quét tìm mốc trục.
        x_axis_tickers: Mốc trục x đọc sẵn (boxplot ngang).
        y_axis_tickers: Mốc trục y đọc sẵn (boxplot đứng).

    Returns:
        Giá trị đại lượng theo đơn vị trục.

    Raises:
        ValueError: Nếu danh sách hộp rỗng, gồm nhiều phần tử rời nhau, đại lượng không hỗ trợ, hoặc hỏi
            "mean" mà trong hộp không có marker.
    """
    image = ensure_pil(image)
    if not boxplot_of_interest:
        raise ValueError("boxplot_of_interest rỗng: get_boxplot không tìm thấy hộp.")
    entity = entity_of_interest.lower().strip()
    if entity not in ("median", "q2", "q1", "q3", "min", "max", "range", "iqr", "mean"):
        raise ValueError(f"entity_of_interest không hỗ trợ: '{entity_of_interest}'.")
    vertical = str(boxplot_orientation).lower().startswith("vertical")
    arr = to_rgb_array(image)
    if len(boxplot_of_interest) > 1 and are_separate(list(boxplot_of_interest), arr.shape, vertical):
        raise ValueError(
            f"Nhận {len(boxplot_of_interest)} phần tử rời nhau {list(boxplot_of_interest)[:6]}: gọi riêng cho từng "
            "phần tử, compute_boxplot_entity(image, [box], ...)."
        )
    bg = estimate_background_color(arr)
    xs1 = min(b[0] for b in boxplot_of_interest)
    ys1 = min(b[1] for b in boxplot_of_interest)
    xs2 = max(b[0] + b[2] for b in boxplot_of_interest)
    ys2 = max(b[1] + b[3] for b in boxplot_of_interest)
    segs = sorted(boxplot_of_interest, key=lambda b: b[1] if vertical else b[0])

    if vertical:
        lo_edge, hi_edge = ys2, ys1  # pixel của Q1 (dưới) và Q3 (trên)
        mid = (xs1 + xs2) // 2
        line_idx = list(range(max(0, mid - 1), min(arr.shape[1], mid + 2)))
    else:
        lo_edge, hi_edge = xs1, xs2
        mid = (ys1 + ys2) // 2
        line_idx = list(range(max(0, mid - 1), min(arr.shape[0], mid + 2)))

    # Trung vị
    if len(segs) >= 2:
        med_px = (segs[0][1] + segs[0][3] + segs[1][1]) / 2.0 if vertical else (segs[0][0] + segs[0][2] + segs[1][0]) / 2.0
        med_rule = "boundary between segments"
    else:
        inner = arr[ys1:ys2, xs1:xs2]
        # hộp rỗng ruột: nền hộp là nền ảnh, nếu không thì màu vạch trung vị bị coi là màu nền hộp
        hollow = inner.size > 0 and float((color_distance(inner, bg) > 30).mean()) < 0.5
        fill = bg if hollow else dominant_color(inner, exclude=[bg]) or bg
        if vertical:
            band = arr[ys1 + 2: ys2 - 2, xs1 + (xs2 - xs1) // 4: xs2 - (xs2 - xs1) // 4]
            score = (color_distance(band, fill) > 60).mean(axis=1) if band.size else np.array([])
            offset = ys1 + 2
        else:
            band = arr[ys1 + (ys2 - ys1) // 4: ys2 - (ys2 - ys1) // 4, xs1 + 2: xs2 - 2]
            score = (color_distance(band, fill) > 60).mean(axis=0) if band.size else np.array([])
            offset = xs1 + 2
        if score.size and score.max() >= 0.6:
            med_px = offset + run_center(drop_edge_runs(score))
            med_rule = "contrasting line inside box"
        else:
            med_px = (ys1 + ys2) / 2.0 if vertical else (xs1 + xs2) / 2.0
            med_rule = "box center (no median line found)"

    # Râu: chỉ đếm pixel cùng màu với râu ngay sát mép hộp
    if vertical:
        probe = arr[max(0, ys1 - 6): ys1, line_idx].reshape(-1, 3)
        beside = arr[max(0, ys1 - 14): max(0, ys1 - 8), xs1:xs2]  # xa hơn đường viền hộp
    else:
        probe = arr[line_idx, xs2: xs2 + 6].reshape(-1, 3)
        beside = arr[ys1:ys2, xs2 + 8: xs2 + 14]
    # nền của vùng vẽ (vd xám) có thể khác nền ảnh; không được coi nó là màu râu
    plot_bg = dominant_color(beside) or bg
    wcolor = dominant_color(probe, exclude=[bg, plot_bg])
    # màu sáng hơn nền vẽ và gần nó là đường lưới, không phải râu
    gridline = (wcolor is not None and sum(wcolor) > sum(plot_bg)
                and np.linalg.norm(np.subtract(wcolor, plot_bg)) < 60)
    if wcolor is not None and not gridline:
        wmask = color_distance(arr, wcolor) <= 60
    elif gridline or np.linalg.norm(np.subtract(plot_bg, bg)) > 15:
        wmask = np.zeros(arr.shape[:2], dtype=bool)  # không có râu
    else:
        wmask = foreground_mask(arr, bg, 40)
    if vertical:
        top_px = _scan_whisker(wmask, ys1, -1, line_idx, True)
        bot_px = _scan_whisker(wmask, ys2 - 1, +1, line_idx, True)
        max_px, min_px = top_px, bot_px
    else:
        max_px = _scan_whisker(wmask, xs2 - 1, +1, line_idx, False)
        min_px = _scan_whisker(wmask, xs1, -1, line_idx, False)

    if vertical:
        vals, pix = axis_localizer(image, axis="y", axis_threshold=max(axis_threshold, 0.15), axis_tickers=y_axis_tickers)
    else:
        vals, pix = axis_localizer(image, axis="x", axis_threshold=max(axis_threshold, 0.15), axis_tickers=x_axis_tickers)

    def v(p: float) -> float:
        """Quy đổi pixel -> giá trị trục.

        Args:
            p: Tọa độ pixel.

        Returns:
            Giá trị trục.
        """
        return interpolate_pixel_to_value(p, vals, pix)

    stats = {
        "q1": v(lo_edge), "q3": v(hi_edge), "median": v(med_px),
        "min": v(min_px), "max": v(max_px),
    }
    stats["q2"] = stats["median"]
    stats["iqr"] = stats["q3"] - stats["q1"]
    stats["range"] = stats["max"] - stats["min"]
    box = union_box(list(boxplot_of_interest))
    extra: list[str] = []
    mean_px = None
    if entity == "mean":
        mean_px = find_mean_marker(arr, box, vertical)
        if mean_px is None:
            raise ValueError("Không thấy marker giá trị trung bình (×, tam giác, chấm) trong hộp.")
        stats["mean"] = v(mean_px)
    if entity in ("min", "max", "range"):
        step = (max(pix) - min(pix)) / max(1, len(pix) - 1)
        skip = [(x1, y1, x2 - x1, y2 - y1) for x1, y1, x2, y2 in
                (b for b in (layout_box("legend", image), layout_box("title", image)) if b)]
        top, bottom = (max_px, min_px) if vertical else (min_px, max_px)
        limit = (min(pix) - step, max(pix) + 0.25 * step) if vertical else (min(pix) - 0.25 * step, max(pix) + step)
        outliers = find_outliers(arr, box, top, bottom, limit, vertical, skip)
        if outliers:
            values = ", ".join(f"{v(p):.4g}" for p in outliers[:8])
            message = (f"points beyond the whiskers (outliers): {values}. min/max returned = whisker ends; "
                       "include outliers if the question asks for the largest/smallest value.")
            extra.append(message)
            print(f"compute_boxplot_entity: {message}")

    vis = image.copy()
    draw = ImageDraw.Draw(vis)
    marks = [("q3", hi_edge, (255, 0, 255)), ("median", med_px, (255, 0, 0)), ("q1", lo_edge, (0, 160, 0)),
             ("max", max_px, (0, 90, 255)), ("min", min_px, (255, 140, 0))]
    if mean_px is not None:
        marks.append(("mean", mean_px, (0, 200, 200)))
    for name, p, col in marks:
        if vertical:
            draw.line([(xs1 - 12, p), (xs2 + 12, p)], fill=col, width=2)
            draw.text((xs2 + 14, p - 7), name, fill=col)
        else:
            draw.line([(p, ys1 - 12), (p, ys2 + 12)], fill=col, width=2)
            draw.text((p + 2, ys1 - 26), name, fill=col)
    caption = (
        "compute_boxplot_entity: " + ", ".join(f"{k}={stats[k]:.4g}" for k in ("min", "q1", "median", "q3", "max"))
        + f"\n-> {entity} = {stats[entity]:.4g} (median rule: {med_rule})"
        + "".join(f"\n{line}" for line in extra)
    )
    emit_visual(add_caption_banner(vis, caption, 13), "compute_boxplot_entity")
    return float(stats[entity])


# =============================================================================
# 6. get_edgepoints (Line, Area, Scatter)
# =============================================================================
def _target_mask(
    arr: np.ndarray,
    masks: list[dict[str, Any]] | None,
    rgb_of_interest: tuple[int, int, int] | None,
    mask_labels_of_interest: list[int] | None,
    tolerance: float = 35.0,
) -> tuple[np.ndarray, str]:
    """Dựng mặt nạ của chuỗi dữ liệu mục tiêu từ chỉ số mask, màu, hoặc toàn bộ tiền cảnh.

    Args:
        arr: Ảnh RGB dạng mảng.
        masks: Mask SAM (tùy chọn).
        rgb_of_interest: Màu chuỗi.
        mask_labels_of_interest: Số nhãn mask.
        tolerance: Ngưỡng màu.

    Returns:
        Cặp (mặt nạ bool, mô tả).
    """
    if masks and mask_labels_of_interest:
        by_label = {int(m.get("label", i + 1)): m for i, m in enumerate(masks)}
        sel = np.zeros(arr.shape[:2], dtype=bool)
        for i in mask_labels_of_interest:
            if int(i) in by_label:
                sel |= by_label[int(i)]["segmentation"]
        return sel, f"mask labels {list(mask_labels_of_interest)}"
    if rgb_of_interest is not None:
        return color_mask(arr, rgb_of_interest, tolerance), f"RGB {tuple(rgb_of_interest)}"
    return foreground_mask(arr, tolerance=40), "all foreground"


def _runs(column: np.ndarray) -> list[tuple[int, int]]:
    """Tìm các đoạn True liên tiếp trong một vector bool.

    Args:
        column: Vector bool.

    Returns:
        Danh sách (chỉ số đầu, chỉ số cuối) của từng đoạn.
    """
    idx = np.flatnonzero(column)
    if idx.size == 0:
        return []
    splits = np.where(np.diff(idx) > 1)[0]
    starts = np.concatenate([[idx[0]], idx[splits + 1]])
    ends = np.concatenate([idx[splits], [idx[-1]]])
    return list(zip(starts.tolist(), ends.tolist()))


def _join_runs(runs: list[tuple[int, int]], gap: int) -> list[tuple[int, int]]:
    """Gộp các đoạn chỉ cách nhau một khe nhỏ (vạch lưới, nét chữ cắt ngang một vùng tô).

    Args:
        runs: Các đoạn (đầu, cuối) theo thứ tự tăng dần.
        gap: Khoảng cách tối đa (pixel) còn được gộp.

    Returns:
        Danh sách đoạn sau khi gộp.
    """
    joined: list[tuple[int, int]] = []
    for start, end in runs:
        if joined and start - joined[-1][1] - 1 <= gap:
            joined[-1] = (joined[-1][0], end)
        else:
            joined.append((start, end))
    return joined


def _typical_thickness(target: np.ndarray, vertical: bool, gap: int) -> float:
    """Bề dày điển hình của chuỗi: trung vị độ dài đoạn dài nhất trên các đường quét (cách nhau 4 pixel).

    Args:
        target: Mặt nạ bool của chuỗi.
        vertical: True = quét theo cột.
        gap: Khe tối đa được gộp.

    Returns:
        Số pixel (0 nếu chuỗi rỗng). Nét đường chỉ vài pixel, vùng tô của biểu đồ miền/cột dày hơn nhiều.
    """
    lines = target.T[::4] if vertical else target[::4]
    lengths = [max(b - a + 1 for a, b in _join_runs(_runs(line), gap)) for line in lines if line.any()]
    return float(np.median(lengths)) if lengths else 0.0


def _without_layout_boxes(image: Image.Image, target: np.ndarray) -> np.ndarray:
    """Bỏ vùng tiêu đề và chú giải (bố cục ngầm) khỏi mặt nạ chuỗi: ô màu, chữ ở đó không phải dữ liệu.

    Trả mặt nạ gốc nếu bỏ xong không còn gì (hộp trích sai).
    """
    out = target.copy()
    # Hộp tiêu đề thường không gồm nét gạch chân ngay dưới chữ nên nới đáy rộng hơn
    for name, pad in (("title", (0.005, 0.005, 0.005, 0.025)), ("legend", (0.005, 0.005, 0.005, 0.005))):
        box = layout_box(name, image, pad=pad)
        if box is not None:
            out[box[1]:box[3], box[0]:box[2]] = False
    return out if out.any() else target


def _line_visual(image: Image.Image, target: np.ndarray, trace: LineTrace, vertical: bool) -> Image.Image:
    """Làm nổi màu chuỗi và vẽ đường đã dò (xanh lá đậm) để model tự kiểm."""
    vis = highlight_mask(image, target)
    draw = ImageDraw.Draw(vis)
    previous = None
    for x in sorted(trace.columns):
        y = trace.point_at(x)[0]
        here = (x, y) if vertical else (y, x)
        if previous is not None:
            draw.line([previous, here], fill=(0, 120, 60), width=2)
        previous = here
    return vis


def _line_points(image: Image.Image, target: np.ndarray, trace: LineTrace, vertical: bool, desc: str) -> LinePoints:
    """Các điểm dọc theo đường đã dò, kèm ảnh đánh dấu đầu, cuối, cao nhất, thấp nhất."""
    def xy(x: int, y: float) -> tuple[int, int]:
        return (int(x), int(round(y))) if vertical else (int(round(y)), int(x))

    points = [xy(x, y) for x, y in trace.sample()]
    start, end = xy(trace.first_x, trace.point_at(trace.first_x)[0]), xy(trace.last_x, trace.point_at(trace.last_x)[0])
    top, bottom = xy(*trace.highest()), xy(*trace.lowest())
    if not vertical:
        top, bottom = bottom, top  # trục giá trị nằm ngang: giá trị cao ở bên phải
    keys = {"đầu": start, "cuối": end, "CAO NHẤT": top, "THẤP NHẤT": bottom}
    note = ""
    if trace.other_segment:
        note = (f". CHÚ Ý: còn đoạn cùng màu ở {'x' if vertical else 'y'}={trace.other_segment[0]}.."
                f"{trace.other_segment[1]} không nối được (đường bị che/đứt, hoặc là chữ cùng màu)")

    vis = _line_visual(image, target, trace, vertical)
    draw = ImageDraw.Draw(vis)
    for px, py in points:
        draw.ellipse([px - 3, py - 3, px + 3, py + 3], outline=(0, 0, 0), width=1)
    for name, color in (("CAO NHẤT", (255, 0, 255)), ("THẤP NHẤT", (0, 90, 255))):
        px, py = keys[name]
        draw.ellipse([px - 9, py - 9, px + 9, py + 9], outline=color, width=3)
    caption = (f"get_edgepoints ({desc}): traced line (dark green), {len(points)} points\n"
               f"magenta = highest {keys['CAO NHẤT']}, blue = lowest {keys['THẤP NHẤT']}{note}")
    emit_visual(add_caption_banner(vis, caption, 13), "get_edgepoints")
    if note:
        print("get_edgepoints" + note[1:])
    return LinePoints(points, keys, note)


class EdgePoints(list):
    """Hai điểm biên của `get_edgepoints`: list bình thường, nhưng in ra có nhãn biên.

    Agent hay đọc số trong `print(edges)` rồi gõ tay lại và lấy pixel y lớn hơn làm biên trên (tưởng y tăng lên
    trên), khiến giá trị của dải ra số âm.
    """

    def __init__(self, points: Any = (), vertical: bool = True):
        """Khởi tạo.

        Args:
            points: Hai điểm, vertical: (trên, dưới); ngang: (trái, phải).
            vertical: Hướng quét.
        """
        super().__init__(points)
        self.vertical = vertical

    def __repr__(self) -> str:
        """Gắn nhãn từng điểm và nhắc công thức lấy giá trị của đoạn."""
        if len(self) != 2:
            return super().__repr__()
        first, second = ("TOP", "BOTTOM") if self.vertical else ("LEFT", "RIGHT")
        axis, diff = ("y", "TOP - BOTTOM") if self.vertical else ("x", "RIGHT - LEFT")
        note = (f"tọa độ PIXEL, chưa phải giá trị. Lấy trục bằng axis_localizer, đổi từng {axis} bằng "
                f"interpolate_pixel_to_value, rồi mới tính {diff}")
        return f"[{first} {self[0]!r}, {second} {self[1]!r}]  # {note}"


@chart_tool("chart_specific")
def get_edgepoints(
    image: Image.Image,
    masks: list[dict[str, Any]] | None = None,
    rgb_of_interest: tuple[int, int, int] | None = None,
    ticker_label: str | None = None,
    mask_labels_of_interest: list[int] | None = None,
    chart_orientation: str = "vertical",
    lineplot_get_dot: bool = False,
    axis_threshold: float = 0.15,
) -> list[tuple[int, int]]:
    """Tìm điểm biên của một chuỗi dữ liệu bằng cách quét vuông góc tại vị trí nhãn trục.

    Args:
        image: Ảnh biểu đồ (nên đã clean_chart_image để bỏ marker chú giải cùng màu).
        masks: Mask SAM (tùy chọn).
        rgb_of_interest: Màu chuỗi (đường, vùng, điểm).
        ticker_label: Nhãn trục cần quét (ví dụ "2019", "Q3"); None = trả về tâm các phần tử rời
            (hữu ích cho scatter/bubble).
        mask_labels_of_interest: Số nhãn mask của chuỗi.
        chart_orientation: "vertical" (quét dọc tại nhãn trục x) hoặc "horizontal" (quét ngang tại
            nhãn trục y).
        lineplot_get_dot: True với biểu đồ đường (dò đường theo tính liền mạch, trả điểm giữa nét vẽ); False với biểu
            đồ vùng (trả về 2 điểm biên). Bị bỏ qua nếu chuỗi là vùng tô dày (không phải nét đường).
        axis_threshold: Tỉ lệ ảnh quét tìm nhãn trục.

    Returns:
        - Có ticker_label, vertical: [(x, top_y), (x, bottom_y)] hoặc [(x, y)] nếu lineplot_get_dot.
        - Có ticker_label, horizontal: [(left_x, y), (right_x, y)] hoặc [(x, y)].
        - Không có ticker_label, lineplot_get_dot: `LinePoints` khoảng 40 điểm dọc theo đường, sắp theo x, gồm điểm
          đầu, cuối, cao nhất, thấp nhất (in ra có ghi rõ).
        - Không có ticker_label, trường hợp khác (scatter, bubble): tâm (x, y) của các thành phần liên thông.

    Raises:
        ValueError: Nếu không có pixel nào của chuỗi gần vị trí nhãn.
    """
    image = ensure_pil(image)
    arr = to_rgb_array(image)
    h, w = arr.shape[:2]
    target, desc = _target_mask(arr, masks, rgb_of_interest, mask_labels_of_interest)
    target = _without_layout_boxes(image, target)
    vertical = chart_orientation == "vertical"
    extent = h if vertical else w
    gap = max(4, int(0.012 * extent))

    filled = ""
    if lineplot_get_dot and _typical_thickness(target, vertical, gap) > 0.03 * extent:
        # Model hay truyền lineplot_get_dot=True cho biểu đồ miền: một điểm giữa vùng tô không dùng để đo được
        lineplot_get_dot = False
        filled = ", filled area: returning both boundaries"
    trace = None
    if lineplot_get_dot:
        ink = line_ink(arr)
        trace = trace_line(target if vertical else target.T, ink if vertical else ink.T)

    if ticker_label is None:
        if trace is not None:
            return _line_points(image, target, trace, vertical, desc)
        comps = connected_components(target, min_area=max(3, int(0.000005 * h * w)))
        pts = sorted((int(round(c.centroid[0])), int(round(c.centroid[1]))) for c in comps)
        vis = highlight_mask(image, target)
        draw = ImageDraw.Draw(vis)
        for (px, py) in pts[:200]:
            draw.ellipse([px - 5, py - 5, px + 5, py + 5], outline=(0, 90, 255), width=2)
        emit_visual(add_caption_banner(vis, f"get_edgepoints ({desc}): {len(pts)} element centers {pts[:12]}\n{HIGHLIGHT_NOTE}", 13),
                    "get_edgepoints")
        return pts

    center, label_box, how = _locate_ticker(image, str(ticker_label), "x" if vertical else "y", axis_threshold)
    how += filled
    c = int(round(center))
    limit = w if vertical else h

    if trace is not None:
        # Điểm nằm trên đường đã dò tại cột của nhãn (cho lệch vài pixel ở hai đầu đường)
        near = min(max(c, trace.first_x), trace.last_x)
        if abs(near - c) <= 12:
            value, interpolated = trace.point_at(near)
            point = (near, int(round(value))) if vertical else (int(round(value)), near)
            if interpolated:
                how += ", line hidden here: interpolated"
            vis = _line_visual(image, target, trace, vertical)
            draw = ImageDraw.Draw(vis)
            draw.line([(near, 0), (near, h)] if vertical else [(0, near), (w, near)], fill=(0, 170, 0), width=1)
            if label_box is not None:
                draw.rectangle(list(label_box), outline=(0, 170, 0), width=3)
            draw.ellipse([point[0] - 6, point[1] - 6, point[0] + 6, point[1] + 6], outline=(0, 0, 255), width=3)
            emit_visual(add_caption_banner(vis, f"get_edgepoints ({desc}) at '{ticker_label}' ({how}): [{point}]", 13),
                        "get_edgepoints")
            return [point]
        how += ", outside the traced line"

    found: list[tuple[int, int]] | None = None
    used = c
    for off in [0] + [s * d for d in range(1, 13) for s in (1, -1)]:
        pos = c + off
        if not (0 <= pos < limit):
            continue
        line = target[:, pos] if vertical else target[pos, :]
        runs = _runs(line)
        if runs:
            found, used = runs, pos
            break
    if not found:
        raise ValueError(
            f"get_edgepoints: không có pixel của chuỗi ({desc}) gần nhãn '{ticker_label}' (vị trí {c}px). "
            "Hãy kiểm tra màu chuỗi hoặc làm sạch ảnh."
        )

    if lineplot_get_dot:
        # Chọn đoạn gần trung vị của các đoạn ở cột lân cận (bỏ qua nhiễu, chữ cùng màu)
        neighbor_centers = []
        for d in range(-15, 16, 3):
            pos = used + d
            if 0 <= pos < limit:
                line = target[:, pos] if vertical else target[pos, :]
                neighbor_centers += [(a + b) / 2.0 for a, b in _runs(line)]
        ref = float(np.median(neighbor_centers)) if neighbor_centers else None
        best = min(found, key=lambda r: abs((r[0] + r[1]) / 2.0 - ref) if ref is not None else -(r[1] - r[0]))
        mid_pt = int(round((best[0] + best[1]) / 2.0))
        points = [(used, mid_pt)] if vertical else [(mid_pt, used)]
    else:
        # Lấy đoạn liền dài nhất: chữ, vạch lưới cùng màu ở ngoài vùng tô không được kéo giãn biên
        lo, hi = max(_join_runs(found, gap), key=lambda r: r[1] - r[0])
        points = [(used, lo), (used, hi)] if vertical else [(lo, used), (hi, used)]

    vis = highlight_mask(image, target)
    draw = ImageDraw.Draw(vis)
    if vertical:
        draw.line([(used, 0), (used, h)], fill=(0, 170, 0), width=1)
    else:
        draw.line([(0, used), (w, used)], fill=(0, 170, 0), width=1)
    if label_box is not None:
        draw.rectangle(list(label_box), outline=(0, 170, 0), width=3)
    for (px, py) in points:
        draw.ellipse([px - 6, py - 6, px + 6, py + 6], outline=(0, 0, 255), width=3)
    emit_visual(
        add_caption_banner(vis, f"get_edgepoints ({desc}) at '{ticker_label}' ({how}): {points}\n{HIGHLIGHT_NOTE}", 13),
        "get_edgepoints",
    )
    result = [(int(px), int(py)) for px, py in points]
    return EdgePoints(result, vertical) if len(result) == 2 else result


# =============================================================================
# 7-9. get_radial, analyze_radial_geometry, estimate_radial_value (Radial bar, Rose, Radar)
# =============================================================================
class RadialSegment:
    """Phân đoạn hình tròn/cực tìm được bởi get_radial.

    In ra như hộp (x, y, w, h) giống paper; kèm `contour` (mảng Nx1x2) và `mask` để dùng tiếp.

    Attributes:
        bbox: Hộp bao (x, y, w, h).
        contour: Contour OpenCV của phân đoạn.
        mask: Mặt nạ bool của phân đoạn.
    """

    def __init__(self, bbox: Box, contour: np.ndarray, mask: np.ndarray):
        """Khởi tạo phân đoạn.

        Args:
            bbox: Hộp bao.
            contour: Contour OpenCV.
            mask: Mặt nạ bool.
        """
        self.bbox = bbox
        self.contour = contour
        self.mask = mask

    def __iter__(self):
        """Cho phép unpack `x, y, w, h = segment`.

        Returns:
            Iterator qua bbox.
        """
        return iter(self.bbox)

    def __getitem__(self, i: int) -> int:
        """Truy cập phần tử bbox theo chỉ số.

        Args:
            i: Chỉ số 0-3.

        Returns:
            Thành phần bbox.
        """
        return self.bbox[i]

    def __repr__(self) -> str:
        """Biểu diễn ngắn gọn.

        Returns:
            Chuỗi dạng RadialSegment(bbox=(x, y, w, h)).
        """
        return f"RadialSegment(bbox={self.bbox}, contour_points={len(self.contour)})"


@chart_tool("chart_specific")
def get_radial(
    image: Image.Image,
    rgb_of_interest: tuple[int, int, int] | None = None,
    ticker_label: str | None = None,
    segmentation_model: str = "color",
) -> RadialSegment:
    """Tìm phân đoạn của biểu đồ cực (radial bar, rose, radar) theo màu hoặc theo mask SAM.

    Args:
        image: Ảnh biểu đồ (nên đã clean_chart_image).
        rgb_of_interest: Màu phân đoạn (từ get_marker_rgb).
        ticker_label: Nhãn hạng mục; khi có nhiều phân đoạn cùng màu thì chọn phân đoạn gần nhãn nhất.
        segmentation_model: "color" (mặc định) hoặc "SAM".

    Returns:
        `RadialSegment` (bbox, contour, mask) của phân đoạn mục tiêu.

    Raises:
        ValueError: Nếu không tìm thấy phân đoạn.
    """
    image = ensure_pil(image)
    arr = to_rgb_array(image)
    h, w = arr.shape[:2]
    reg = get_vision_registry()
    if segmentation_model.upper() == "SAM" and reg.sam_available():
        raw = reg.generate_sam_masks(image, min_area=int(0.0005 * h * w))
        masks = filter_masks(raw, arr, int(0.0005 * h * w), 0.9, 0.98, 0.9, False)
        bg = estimate_background_color(arr)
        comps = []
        for m in masks:
            rgb = dominant_color(arr[m["segmentation"]], exclude=[bg]) or (0, 0, 0)
            if rgb_of_interest is None or np.linalg.norm(np.array(rgb) - np.array(rgb_of_interest)) <= 45:
                comps.append(m["segmentation"])
        method = "SAM"
    else:
        if rgb_of_interest is None:
            raise ValueError("get_radial với segmentation_model='color' cần rgb_of_interest.")
        mask = color_mask(arr, rgb_of_interest, 35)
        mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)).astype(bool)
        comps = [c.mask for c in connected_components(mask, min_area=max(20, int(0.00005 * h * w)))]
        method = "color"
    if not comps:
        raise ValueError(f"get_radial: không tìm thấy phân đoạn ({method}, RGB={rgb_of_interest}).")

    chosen = comps[0]
    if ticker_label is not None and len(comps) > 1:
        matches = find_text_boxes(image, str(ticker_label), min_score=80)
        if matches:
            lx, ly = matches[0].center

            def d(m: np.ndarray) -> float:
                """Khoảng cách từ pixel gần nhất của mask tới nhãn.

                Args:
                    m: Mặt nạ.

                Returns:
                    Khoảng cách (pixel).
                """
                ys, xs = np.nonzero(m)
                return float(np.min((xs - lx) ** 2 + (ys - ly) ** 2))

            chosen = min(comps, key=d)
    contours, _ = cv2.findContours(chosen.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contour = max(contours, key=cv2.contourArea)
    bbox = tuple(int(v) for v in cv2.boundingRect(contour))
    vis = highlight_mask(image, chosen)
    emit_visual(add_caption_banner(vis, f"get_radial ({method}): bbox={bbox}\n{HIGHLIGHT_NOTE}", 13), "get_radial")
    return RadialSegment(bbox=bbox, contour=contour, mask=chosen)


def _estimate_polar_center(arr: np.ndarray) -> tuple[float, float, float]:
    """Ước lượng tâm và bán kính vòng ngoài của biểu đồ cực bằng Hough circle, lùi về hộp tiền cảnh.

    Args:
        arr: Ảnh RGB dạng mảng.

    Returns:
        Bộ (cx, cy, r_outer).
    """
    h, w = arr.shape[:2]
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    gray = cv2.medianBlur(gray, 3)
    circles = cv2.HoughCircles(
        gray, cv2.HOUGH_GRADIENT, dp=1.2, minDist=5, param1=80, param2=40,
        minRadius=int(0.08 * min(h, w)), maxRadius=int(0.55 * min(h, w)),
    )
    if circles is not None and len(circles[0]) >= 2:
        c = circles[0]
        cx, cy = float(np.median(c[:, 0])), float(np.median(c[:, 1]))
        close = c[(np.abs(c[:, 0] - cx) < 0.03 * w) & (np.abs(c[:, 1] - cy) < 0.03 * h)]
        if len(close):
            return cx, cy, float(close[:, 2].max())
    fg = foreground_mask(arr, tolerance=40)
    fg[: int(0.1 * h)] = False  # bỏ vùng tiêu đề
    ys, xs = np.nonzero(fg)
    if len(xs) == 0:
        return w / 2.0, h / 2.0, min(w, h) / 2.0
    x1, x2, y1, y2 = np.percentile(xs, 2), np.percentile(xs, 98), np.percentile(ys, 2), np.percentile(ys, 98)
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0, min(x2 - x1, y2 - y1) / 2.0


@chart_tool("chart_specific")
def analyze_radial_geometry(
    image: Image.Image,
    contour_of_interest: Any,
    ticker_label: str | None = None,
    center: tuple[float, float] | None = None,
    r_outer: float | None = None,
) -> tuple[Image.Image, int, int, float, float]:
    """Ước lượng hình học cực cho phân đoạn mục tiêu: tâm, bán kính vòng ngoài, bán kính cực đại.

    Args:
        image: Ảnh biểu đồ.
        contour_of_interest: `RadialSegment` từ get_radial, hoặc contour numpy (Nx1x2).
        ticker_label: (Radar) nhãn trục hạng mục; khi có, r_max là bán kính của phân đoạn theo HƯỚNG
            của nhãn đó (thay vì bán kính lớn nhất).
        center: Ghi đè tâm (cx, cy) nếu ước lượng tự động sai (nhìn ảnh kiểm chứng để quyết định).
        r_outer: Ghi đè bán kính vòng ngoài (ứng với giá trị lớn nhất của thang đo).

    Returns:
        Bộ (ảnh trực quan, center_x, center_y, r_outer, r_max).

    Raises:
        ValueError: Nếu contour rỗng.
    """
    image = ensure_pil(image)
    arr = to_rgb_array(image)
    h, w = arr.shape[:2]
    if isinstance(contour_of_interest, RadialSegment):
        contour, seg_mask = contour_of_interest.contour, contour_of_interest.mask
    else:
        contour = np.asarray(contour_of_interest).reshape(-1, 1, 2).astype(np.int32)
        seg_mask = None
    if contour.size == 0:
        raise ValueError("contour_of_interest rỗng.")

    est_cx, est_cy, est_r = _estimate_polar_center(arr)
    cx, cy = center if center is not None else (est_cx, est_cy)
    r_out = float(r_outer) if r_outer is not None else est_r

    filled = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(filled, [contour], -1, 1, thickness=cv2.FILLED)
    if seg_mask is not None:
        filled |= seg_mask.astype(np.uint8)
    pts = contour.reshape(-1, 2).astype(float)
    dists = np.hypot(pts[:, 0] - cx, pts[:, 1] - cy)
    r_max = float(dists.max())
    far_pt = pts[int(np.argmax(dists))]
    mode = "max radius"

    if ticker_label is not None:
        matches = find_text_boxes(image, str(ticker_label), min_score=80)
        if matches:
            lx, ly = matches[0].center
            theta = math.atan2(ly - cy, lx - cx)
            r_dir = 0.0
            for r in np.arange(0, 0.75 * max(h, w), 0.5):
                px, py = int(round(cx + r * math.cos(theta))), int(round(cy + r * math.sin(theta)))
                if not (0 <= px < w and 0 <= py < h):
                    break
                if filled[py, px]:
                    r_dir = float(r)
            if r_dir > 0:
                r_max = r_dir
                far_pt = np.array([cx + r_dir * math.cos(theta), cy + r_dir * math.sin(theta)])
                mode = f"radius along direction of '{ticker_label}'"

    vis = image.copy()
    draw = ImageDraw.Draw(vis)
    draw.ellipse([cx - r_out, cy - r_out, cx + r_out, cy + r_out], outline=(255, 0, 255), width=3)
    draw.ellipse([cx - 5, cy - 5, cx + 5, cy + 5], fill=(0, 0, 0))
    draw.line([(cx, cy), (float(far_pt[0]), float(far_pt[1]))], fill=(255, 0, 0), width=3)
    vis = add_caption_banner(
        vis,
        f"analyze_radial_geometry: center=({cx:.0f},{cy:.0f}) r_outer={r_out:.1f} (fuchsia) "
        f"r_max={r_max:.1f} (red, {mode})",
        13,
    )
    return vis, int(round(cx)), int(round(cy)), float(r_out), float(r_max)


@chart_tool("chart_specific")
def estimate_radial_value(
    image: Image.Image,
    center_x: int,
    center_y: int,
    r_outer: float,
    r_max: float,
    reference_circle_value: float = 100.0,
) -> float:
    """Quy đổi bán kính của phân đoạn sang giá trị theo tỉ lệ với vòng tham chiếu ngoài cùng.

    Args:
        image: Ảnh biểu đồ (giữ cho đúng chữ ký của paper).
        center_x: Hoành độ tâm.
        center_y: Tung độ tâm.
        r_outer: Bán kính vòng ngoài.
        r_max: Bán kính cực đại của phân đoạn.
        reference_circle_value: Giá trị ứng với vòng ngoài (đọc từ mốc trục cực, mặc định 100).

    Returns:
        Giá trị ước lượng = r_max / r_outer * reference_circle_value.

    Raises:
        ValueError: Nếu r_outer <= 0.
    """
    if r_outer <= 0:
        raise ValueError("Bán kính vòng ngoài r_outer phải lớn hơn 0.")
    return float(r_max) / float(r_outer) * float(reference_circle_value)


# =============================================================================
# Heatmap
# =============================================================================
def _axis_names(labels: list[str], count: int, prefix: str, what: str, notes: list[str]) -> list[str]:
    """Tên hàng / cột theo nhãn; lệch số lượng thì đặt tên theo chỉ số và ghi chú.

    Args:
        labels: Nhãn theo thứ tự (rỗng = không có).
        count: Số ô tìm thấy trên ảnh.
        prefix: "row" | "col".
        what: Tên tham số để nhắc trong ghi chú.
        notes: Danh sách ghi chú (được bổ sung).

    Returns:
        Danh sách `count` tên không trùng.
    """
    if len(labels) != count:
        given = f"nhận {len(labels)} nhãn nhưng ảnh có {count}" if labels else "chưa có nhãn"
        notes.append(f"{what}: {given}; tạm đặt {prefix}0..{prefix}{count - 1}, truyền {what} đọc từ ảnh.")
        return [f"{prefix}{i}" for i in range(count)]
    names: list[str] = []
    for label in labels:
        name, k = label, 2
        while name in names:
            name, k = f"{label} ({k})", k + 1
        names.append(name)
    return names


def _scale_from_ticks(arr: np.ndarray, bar: tuple[int, int, int, int]) -> tuple[float, float] | None:
    """Thang giá trị từ vạch mốc trên ảnh ghép với mốc thang màu của metadata (trên là lớn).

    Args:
        arr: Ảnh RGB.
        bar: Hộp thang màu.

    Returns:
        (a, b) với value = a*y + b, hoặc None khi số vạch khác số mốc hay không thẳng hàng.
    """
    image = Image.fromarray(arr)
    hint = number_lang_hint()
    values = [parse_tick_value(t, hint) for t in layout_tickers("color_bar", image)]
    marks, _length = tick_marks(arr, bar)
    if len(values) < 2 or any(v is None for v in values) or len(values) != len(marks):
        return None
    return fit_scale(list(zip(sorted((float(v) for v in values), reverse=True), marks)))


def _scale_from_ocr(arr: np.ndarray, bar: tuple[int, int, int, int]) -> tuple[float, float] | None:
    """Thang giá trị từ OCR các số bên phải thang màu (cắt bỏ vạch mốc để vạch không thành dấu trừ).

    Args:
        arr: Ảnh RGB.
        bar: Hộp thang màu.

    Returns:
        (a, b) hoặc None.
    """
    H, W = arr.shape[:2]
    x1 = bar_outer_edge(arr, bar)
    x1 += tick_marks(arr, bar)[1] + 1
    x2 = min(W, x1 + max(70, int(0.15 * W)))
    y1, y2 = max(0, bar[1] - 25), min(H, bar[3] + 25)
    if x2 - x1 < 8:
        return None
    try:
        words = get_vision_registry().run_ocr(Image.fromarray(arr[y1:y2, x1:x2]), level="word")
    except Exception:  # noqa: BLE001 - OCR hỏng thì coi như không đọc được mốc
        return None
    return fit_scale([(value, y1 + det.center[1]) for value, det in _numeric_detections(words, number_lang_hint())])


def _heatmap_values(arr: np.ndarray, colors: np.ndarray, bar: tuple[int, int, int, int] | None,
                    high_color: str | None, notes: list[str]) -> tuple[list[list[float | None]], str, str]:
    """Quy màu từng ô ra giá trị (có thang màu) hoặc điểm thứ tự (không có).

    Args:
        arr: Ảnh RGB.
        colors: Màu ô (hàng, cột, 3).
        bar: Hộp thang màu (None = không có).
        high_color: Màu ứng với giá trị lớn do model chỉ định.
        notes: Danh sách ghi chú (được bổ sung).

    Returns:
        (giá trị theo hàng, nguồn, phạm vi được so sánh).

    Raises:
        ValueError: Không đọc được mốc / không có thang màu mà thiếu `high_color`.
    """
    high = normalize_color_name(high_color) if high_color is not None else None
    if bar is not None:
        scale = _scale_from_ticks(arr, bar)
        how = "vạch mốc + mốc metadata"
        if scale is None:
            scale, how = _scale_from_ocr(arr, bar), "OCR mốc"
        ys, strip = bar_strip(arr, bar)
        pos, dist = match_to_bar(colors, ys, strip)
        far = dist > MAX_SCALE_DISTANCE
        if scale is not None:
            values = scale[0] * pos + scale[1]
            if far.any():
                notes.append(f"{int(far.sum())} ô có màu không nằm trên thang màu (giá trị None).")
            notes.append(f"giá trị quy từ thang màu ({how}), sai số nhỏ.")
            rows = [[None if far[r, c] else float(f"{values[r, c]:.4g}") for c in range(values.shape[1])]
                    for r in range(values.shape[0])]
            return rows, "color_bar", "all"
        if high is None:
            marks = len(tick_marks(arr, bar)[0])
            known = len(layout_tickers("color_bar", Image.fromarray(arr)))
            raise ValueError(f"get_heatmap_cells: thấy thang màu nhưng không đọc được mốc (vạch trên ảnh: {marks}, mốc "
                             f"metadata: {known}, OCR không đủ). Nếu chỉ cần so sánh/đếm, gọi lại với "
                             "high_color=<màu ở đầu LỚN của thang> để nhận thứ tự trên thang.")
        span = float(ys[-1] - ys[0]) or 1.0
        notes.append("không đọc được mốc: số là vị trí trên thang màu (0 = đáy, 1 = đỉnh), KHÔNG phải giá trị thật.")
        return ([[None if far[r, c] else round(float((ys[-1] - pos[r, c]) / span), 3) for c in range(pos.shape[1])]
                 for r in range(pos.shape[0])], "color_bar_position", "all")

    score = color_order(colors)
    flat = colors.reshape(-1, 3)
    low_rgb, high_rgb = flat[int(score.argmin())], flat[int(score.argmax())]
    if high is None:
        ends = [f"'{color_name(c)}' rgb{tuple(int(v) for v in c)}" for c in (low_rgb, high_rgb)]
        raise ValueError("get_heatmap_cells: biểu đồ không có thang màu nên chưa biết đầu nào là lớn. Hai đầu dải màu là "
                         f"{ends[0]} và {ends[1]}. Gọi lại với high_color=<màu ứng với giá trị LỚN>, vd "
                         f"high_color='{color_name(high_rgb)}' hoặc high_color='{color_name(low_rgb)}'.")
    ref = np.array(COLOR_REFS[high], dtype=float)
    if np.linalg.norm(low_rgb - ref) < np.linalg.norm(high_rgb - ref):
        score = 1.0 - score
    notes.append("không có thang màu: số chỉ là THỨ TỰ màu (0-1), không phải giá trị; chỉ so các ô trong cùng một cột "
                 "(nếu biểu đồ tô màu theo hàng thì chỉ so trong hàng).")
    return ([[round(float(v), 3) for v in row] for row in score], "color_rank", "column")


def _heatmap_visual(image: Image.Image, grid: Any, values: list[list[float | None]],
                    bar: tuple[int, int, int, int] | None, source: str) -> Image.Image:
    """Ảnh kiểm chứng: lưới ô đã tìm, giá trị đọc được trong từng ô, khung thang màu.

    Args:
        image: Ảnh gốc.
        grid: Lưới.
        values: Giá trị theo hàng.
        bar: Hộp thang màu.
        source: Nguồn giá trị.

    Returns:
        Ảnh có banner.
    """
    vis = image.copy()
    draw = ImageDraw.Draw(vis)
    x1, y1, x2, y2 = grid.box
    cell_w, cell_h = (x2 - x1) / grid.n_cols, (y2 - y1) / grid.n_rows
    size = int(max(9, min(cell_h * 0.55, cell_w * 0.25, image.width / 60)))
    font = get_font(size)
    for r in range(grid.n_rows):
        for c in range(grid.n_cols):
            bx1, by1, bx2, by2 = grid.cell_box(r, c)
            draw.rectangle([bx1, by1, bx2, by2], outline=(255, 0, 255), width=1)
            value = values[r][c]
            text = "?" if value is None else f"{value:.3g}"
            if cell_h >= 10:
                draw.text(((bx1 + bx2) / 2, (by1 + by2) / 2), text, font=font, anchor="mm", fill=(0, 0, 0),
                          stroke_width=2, stroke_fill=(255, 255, 255))
    if bar is not None:
        draw.rectangle([bar[0] - 2, bar[1] - 2, bar[2] + 2, bar[3] + 2], outline=(255, 0, 255), width=2)
    order_only = "" if source == "color_bar" else " - numbers are color ORDER (0-1), NOT values"
    return add_caption_banner(vis, f"get_heatmap_cells: {grid.n_rows} rows x {grid.n_cols} cols, source={source}{order_only}", 14)


@chart_tool("chart_specific")
def get_heatmap_cells(
    image: Image.Image,
    row_labels: list[str] | None = None,
    col_labels: list[str] | None = None,
    high_color: str | None = None,
) -> tuple[Image.Image, dict]:
    """Đọc toàn bộ heatmap thành bảng giá trị theo tên hàng và cột.

    Args:
        image: Ảnh biểu đồ gốc.
        row_labels: Tên hàng từ trên xuống (mặc định: mốc trục y của metadata).
        col_labels: Tên cột từ trái sang (mặc định: mốc trục x của metadata).
        high_color: Màu ứng với giá trị lớn; chỉ cần khi không có thang màu / không đọc được mốc.

    Returns:
        (ảnh lưới kèm giá trị, bảng) với bảng["values"][tên hàng][tên cột], "rows", "cols",
        "source" ("color_bar" | "color_bar_position" | "color_rank"), "compare_within", "note".

    Raises:
        ValueError: Không tìm được lưới, hoặc thiếu thông tin để biết chiều giá trị.
    """
    image = ensure_pil(image).convert("RGB")
    arr = np.asarray(image)
    rows = [str(v).strip() for v in row_labels] if row_labels else list(layout_tickers("y", image))
    cols = [str(v).strip() for v in col_labels] if col_labels else list(layout_tickers("x", image))
    grid = find_grid(arr, len(rows) or None, len(cols) or None)
    if grid is None:
        raise ValueError("get_heatmap_cells: không tìm được lưới ô (cần các ô chữ nhật đều nhau). Nếu biết số hàng/cột, "
                         "truyền row_labels (trên -> dưới) và col_labels (trái -> phải).")
    notes: list[str] = []
    row_names = _axis_names(rows, grid.n_rows, "row", "row_labels", notes)
    col_names = _axis_names(cols, grid.n_cols, "col", "col_labels", notes)
    bar = find_color_bar(arr, grid.box)
    values, source, within = _heatmap_values(arr, cell_colors(arr, grid), bar, high_color, notes)
    vis = _heatmap_visual(image, grid, values, bar, source)
    emit_visual(vis, f"get_heatmap_cells: lưới {grid.n_rows}x{grid.n_cols}, source={source}")
    table = HeatmapTable(
        rows=row_names, cols=col_names,
        values=Labelled({name: Labelled(zip(col_names, values[r])) for r, name in enumerate(row_names)}),
        source=source, compare_within=within, note=" ".join(notes),
    )
    return vis, table


# =============================================================================
# get_ring_sectors (Pie, Ring) - đồ án thêm, paper không có tool đo theo từng vành
# =============================================================================
_EXCLUDE_MAX_AREA = 0.35  # hộp tiêu đề/chú giải lớn hơn phần ảnh này là đọc nhầm, không che
_AROUND_MAX_GAP = 150.0   # nhãn phủ quanh tâm (khoảng trống góc lớn nhất dưới mức này) = nhãn đặt quanh vành


def _name_lines(lines: list, terms: list[str]) -> dict[str, tuple[int, int, int, int]]:
    """Hộp chữ của từng tên chú giải trên ảnh, kể cả tên bị xuống dòng.

    Args:
        lines: Các dòng OCR.
        terms: Tên chú giải.

    Returns:
        Tên -> hộp xyxy (mỗi dòng OCR chỉ dùng cho một tên).
    """
    candidates = [(_strip_marker_junk(d.text), d.bbox, (i,)) for i, d in enumerate(lines)]
    for i, upper in enumerate(lines):
        height = upper.bbox[3] - upper.bbox[1]
        for j, lower in enumerate(lines):
            if (i != j and -0.3 * height <= lower.bbox[1] - upper.bbox[3] <= 0.9 * height
                    and abs(lower.bbox[0] - upper.bbox[0]) <= 1.5 * height):
                text = f"{_strip_marker_junk(upper.text)} {lower.text.strip()}"
                candidates.append((text, union_xyxy([upper.bbox, lower.bbox]), (i, j)))
    scored = sorted(
        ((fuzzy_score(term, text), len(used), term, box, used)
         for term in terms for text, box, used in candidates if digits_compatible(term, text)),
        key=lambda item: (-item[0], item[1]),
    )
    found: dict[str, tuple[int, int, int, int]] = {}
    taken: set[int] = set()
    for score, _, term, box, used in scored:
        if score >= 75 and term not in found and not taken & set(used):
            found[term] = box
            taken |= set(used)
    return found


def _labels_around(boxes: dict[str, tuple[int, int, int, int]], band: Any) -> list[tuple[str, float]]:
    """Góc của các nhãn nếu chúng nằm TRÊN múi hoặc QUANH vành; chú giải gom một phía thì trả rỗng.

    Args:
        boxes: Tên -> hộp chữ.
        band: Vành ngoài cùng.

    Returns:
        (tên, góc) hoặc [].
    """
    centers = {name: ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2) for name, b in boxes.items()}
    distance = {name: math.hypot(x - band.cx, y - band.cy) for name, (x, y) in centers.items()}
    on_ring = len(centers) >= 2 and all(max(band.r_in, 0.2 * band.r_out) <= d <= band.r_out for d in distance.values())
    near = [name for name, d in distance.items() if 0.7 * band.r_out <= d <= 1.9 * band.r_out]
    if not on_ring and (len(near) < 3 or len(near) < 0.8 * len(centers)):
        return []
    labels = [(name, angle_of(band.cx, band.cy, *centers[name])) for name in (centers if on_ring else near)]
    if on_ring:
        return labels
    angles = sorted(a for _, a in labels)
    widest = max((b - a) % 360 for a, b in zip(angles, angles[1:] + angles[:1]))
    return labels if widest < _AROUND_MAX_GAP else []


def _ring_legend(image: Image.Image, arr: np.ndarray, legend: Any, bands: list) -> tuple[list, list]:
    """Màu ô chú giải và hộp chữ chú giải dùng cho biểu đồ tròn / vành khuyên.

    "Ô màu" nằm ngay trên vành thực ra là một mẩu của vành (chữ trên/cạnh vành, hoặc ô thật quá nhạt nên bị lấy nhầm).
    Ô quá nhạt được dò lại theo cỡ các ô thật (`pale_marker_color`).

    Args:
        image: Ảnh biểu đồ.
        arr: Mảng RGB của ảnh.
        legend: Tên mục chú giải (None = tự phát hiện).
        bands: Các vành đã tìm được.

    Returns:
        (danh sách (tên, màu), hộp chữ của các mục).
    """
    def on_ring(box: tuple[int, int, int, int]) -> bool:
        x, y = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        return any(b.r_in - 2 <= math.hypot(x - b.cx, y - b.cy) <= b.r_out + 2 for b in bands)

    entries = _legend_entries_in_layout(image, legend)
    real = [e for e in entries if e.marker_bbox and e.rgb and not on_ring(e.marker_bbox)]
    side = float(np.median([e.marker_bbox[2] - e.marker_bbox[0] for e in real])) if real else 0.0
    palette, boxes = [], []
    for entry in entries:
        rgb = None
        if entry in real and entry.marker_bbox[2] - entry.marker_bbox[0] >= 0.5 * side:
            rgb = entry.rgb
        elif side and _legend_terms(legend):
            rgb = pale_marker_color(arr, entry.text_bbox, side)
        if rgb:
            palette.append((entry.text, rgb))
        if rgb or _legend_terms(legend):  # tự phát hiện: chữ không có ô màu thật có thể là chữ trên vành
            boxes.append(entry.text_bbox)
    return palette, boxes


def _ring_texts(lines: list, used: list[tuple[int, int, int, int]], charts: list) -> list[list[str]]:
    """Chữ nằm trên từng vành hoặc ở tâm (vd "Q4.2025", "2019"), để biết vành nào ứng với gì.

    Args:
        lines: Các dòng OCR.
        used: Hộp chữ đã là tên chú giải.
        charts: Danh sách biểu đồ (mỗi biểu đồ là danh sách vành).

    Returns:
        Danh sách chữ theo từng vành (thứ tự duỗi phẳng của `charts`).
    """
    texts: list[list[str]] = []
    for chart in charts:
        hole = chart[-1].r_in
        for band in chart:
            found = []
            for det in lines:
                x, y = (det.bbox[0] + det.bbox[2]) / 2, (det.bbox[1] + det.bbox[3]) / 2
                distance = math.hypot(x - band.cx, y - band.cy)
                inside = band.r_in <= distance <= band.r_out or distance < hole
                overlaps = any(det.bbox[0] < u[2] and det.bbox[2] > u[0] and det.bbox[1] < u[3] and det.bbox[3] > u[1]
                               for u in used)
                if inside and not overlaps and len(det.text.strip()) > 1:
                    found.append(det.text.strip())
            texts.append(found)
    return texts


def _ring_positions(charts: list) -> list[str]:
    """Mô tả vị trí từng vành ("outer", "left chart, inner"...).

    Args:
        charts: Danh sách biểu đồ.

    Returns:
        Mô tả theo thứ tự duỗi phẳng.
    """
    sides = {1: [""], 2: ["left chart", "right chart"], 3: ["left chart", "middle chart", "right chart"]}
    chart_names = sides.get(len(charts), [f"chart {i}" for i in range(len(charts))])
    out = []
    for name, chart in zip(chart_names, charts):
        depth = {1: [""], 2: ["outer", "inner"], 3: ["outer", "middle", "inner"]}.get(
            len(chart), [f"ring {i} from outside" for i in range(len(chart))])
        out += [", ".join(p for p in (name, d) if p) or "only ring" for d in depth]
    return out


def _ring_visual(image: Image.Image, bands: list, sectors: list, names: list) -> Image.Image:
    """Ảnh kiểm chứng: đường tròn đo, ranh giới múi, phần trăm và số thứ tự vành.

    Args:
        image: Ảnh gốc.
        bands: Các vành.
        sectors: Múi theo từng vành.
        names: Tên theo từng vành.

    Returns:
        Ảnh đã vẽ.
    """
    vis = image.copy()
    draw = ImageDraw.Draw(vis)
    size = max(12, int(min(image.size) * 0.018))
    font = get_font(size)
    for i, (band, parts) in enumerate(zip(bands, sectors)):
        r = band.r_mid
        draw.ellipse([band.cx - r, band.cy - r, band.cx + r, band.cy + r], outline=(0, 0, 0), width=2)
        inner = band.r_in or 0.0
        for sector in parts:
            a = math.radians(sector.start)
            draw.line([band.cx + inner * math.sin(a), band.cy - inner * math.cos(a),
                       band.cx + band.r_out * math.sin(a), band.cy - band.r_out * math.cos(a)], fill=(0, 0, 0), width=2)
            if sector.sweep >= 10:  # múi mỏng hơn không đủ chỗ ghi số
                m = math.radians(sector.mid)
                draw.text((band.cx + r * math.sin(m), band.cy - r * math.cos(m)), f"{sector.sweep / 3.6:.1f}",
                          fill=(0, 0, 0), font=font, anchor="mm", stroke_width=3, stroke_fill=(255, 255, 255))
        draw_label(draw, (band.cx - size, band.cy - band.r_out + 4), f"rings[{i}]", size=size)
    return add_caption_banner(vis, "get_ring_sectors: percent of each ring, measured by angle", 14)


@chart_tool("chart_specific")
def get_ring_sectors(image: Image.Image, legend: list[str] | None = None) -> tuple[Image.Image, list]:
    """Đo phần trăm mọi múi của biểu đồ tròn / vành khuyên, riêng từng vành.

    Tên múi lấy theo màu ô chú giải; nhãn đặt trên múi hoặc quanh vành thì ghép theo vị trí (vành trong khớp theo màu).

    Args:
        image: Ảnh biểu đồ GỐC (còn chú giải).
        legend: Tên mục chú giải (metadata["legend"]); None = tự phát hiện.

    Returns:
        (ảnh kiểm chứng, rings): `rings[i]` = {"position": "outer"/"inner"/"left chart"..., "text": chữ trên vành hoặc
        ở tâm, "values": {tên mục: phần trăm của vành đó}}.

    Raises:
        ValueError: Không tìm được hình tròn / vành đủ vòng.
    """
    image = ensure_pil(image).convert("RGB")
    arr = np.asarray(image)
    W, H = image.size
    exclude = [box for box in (layout_box("title", image), layout_box("legend", image))
               if box and (box[2] - box[0]) * (box[3] - box[1]) < _EXCLUDE_MAX_AREA * W * H]
    measured = [[(band, read_sectors(arr, band)) for band in chart] for chart in find_bands(arr, exclude)]
    measured = [[(band, parts) for band, parts in chart if parts] for chart in measured]
    charts = [[band for band, _ in chart] for chart in measured if chart]  # bỏ vành không đủ vòng
    if not charts:
        raise ValueError("get_ring_sectors: không tìm được hình tròn/vành khuyên đủ vòng (vd múi tách rời, hình 3D). "
                         "Đo bằng compute_segment_area.")
    bands = [band for chart in charts for band in chart]
    sectors = [parts for chart in measured for _, parts in chart]

    lines = get_vision_registry().run_ocr(image, level="line")
    terms = _legend_terms(legend)
    names: list[list[str | None]] = [[None] * len(parts) for parts in sectors]
    used: list[tuple[int, int, int, int]] = []
    palette: list[tuple[str, tuple[int, int, int]]] = []
    notes: list[str] = []
    boxes = _name_lines(lines, terms) if terms and len(charts) == 1 else {}
    around = _labels_around(boxes, bands[0]) if boxes else []
    if around:
        names[0] = assign_by_position(sectors[0], around)
        palette = [(name, sector.rgb) for name, sector in zip(names[0], sectors[0]) if name]
        used = list(boxes.values())
        notes.append(f"nhãn nằm trên/quanh vành: tên múi của {_ring_positions(charts)[0]} ghép theo vị trí nhãn. "
                     + ("các vành khác theo màu của vành đó." if len(sectors) > 1 else ""))
    else:
        palette, used = _ring_legend(image, arr, legend, bands)
    for i, parts in enumerate(sectors):
        if not (around and i == 0):
            names[i] = assign_by_color(parts, palette)

    table = RingTable(notes=notes)
    for parts, ring_names, position, texts in zip(sectors, names, _ring_positions(charts),
                                                  _ring_texts(lines, used, charts)):
        values = Labelled()
        for sector, name in zip(parts, ring_names):
            key = name or f"rgb{sector.rgb}"
            values[key] = round(values.get(key, 0.0) + sector.sweep / 3.6, 2)
        table.append({"position": position, "text": " ".join(texts), "values": values})
    named = {name for ring in table for name in ring["values"]}
    missing = [t for t in terms if t not in named]
    if missing:
        table.notes.append(f"không thấy múi cho mục chú giải {missing}; múi chưa đặt tên mang khóa 'rgb(...)'.")
    vis = _ring_visual(image, bands, sectors, names)
    emit_visual(vis, f"get_ring_sectors: {len(table)} vành")
    return vis, table
