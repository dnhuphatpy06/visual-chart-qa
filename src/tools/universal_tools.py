"""7 Universal Tools dùng chung cho mọi loại biểu đồ (Appendix F, Bảng 5 và N.1.2 của ChartAgent).

| Công cụ                      | Vai trò                                                                 |
|------------------------------|-------------------------------------------------------------------------|
| annotate_legend              | Tìm chú giải, cắt vùng chú giải, đánh số từng mục để agent tự kiểm chứng |
| get_marker_rgb               | Lấy màu RGB trội của marker theo số thứ tự hoặc theo chữ (so khớp mờ)   |
| clean_chart_image            | Che tiêu đề và chú giải để không nhiễu OCR/phân đoạn                    |
| segment_and_mark             | Phân đoạn (SAM hoặc theo màu) + lọc mask nhỏ/trùng/tổng hợp/nền + đánh số |
| axis_localizer               | Đọc mốc số trên trục bằng OCR và ánh xạ sang tọa độ pixel               |
| interpolate_pixel_to_value   | Nội suy tuyến tính pixel -> giá trị theo các mốc trục                   |
| arithmetic                   | Phép tính số học chính xác (cộng, trừ, nhân, chia, %, tỉ lệ...)         |

Mọi công cụ được bọc bởi `chart_tool` (src/tools/tracing.py) nên lời gọi được ghi log tự động.
Các hàm phụ không có tiền tố `_` (`find_text_boxes`, `LegendMapping`) dùng lại ở chart_specific_tools.

Khác paper (do paper không công bố mã):
- `bbox_mapping` là `LegendMapping` (dict con) nhớ thêm vị trí marker và độ lệch vùng cắt, nên
  `get_marker_rgb` dùng được cả với `legend_image` lẫn ảnh gốc.
- `segment_and_mark` hỗ trợ thêm backend "color" (không cần trọng số SAM) cho ảnh màu phẳng.
- `axis_localizer` lọc mốc theo hàng/cột thẳng hàng và theo quan hệ tuyến tính (chống số lạ do OCR).
- Bố cục ngầm (src/tools/layout.py): khi metadata có `legend_bbox` / `title_bbox` (MLLM trích, thang 0-1000),
  `annotate_legend` chỉ OCR trong vùng chú giải và `clean_chart_image` tô thẳng hai hộp đó; không có thì chạy bằng OCR
  trên cả ảnh như cũ.
- Ô màu nằm bên trái chữ; khung chữ OCR hay bao luôn ô màu nên tìm cả ở đầu khung chữ (`_find_marker_near_text`).
- `get_marker_rgb` theo `text_of_interest`: khớp chính xác trước, sai lệch nhỏ kiểu lỗi OCR mới nhận, khác dãy số thì không
  bao giờ khớp; không chắc thì báo lỗi kèm các mục gần nhất (`match_legend_label`). Mapping rỗng thì báo lỗi.

Usage:
    from PIL import Image
    from src.tools import annotate_legend, get_marker_rgb, axis_localizer, interpolate_pixel_to_value
    img = Image.open("chart.png").convert("RGB")
    legend_img, labeled, bbox_mapping = annotate_legend(img, legend=["Ohio", "Texas"])
    rgb = get_marker_rgb(legend_img, bbox_mapping, text_of_interest="Ohio")
    vals, pixels = axis_localizer(img, axis="y")
    print(interpolate_pixel_to_value(300, vals, pixels))
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw

from src.tools.image_utils import (
    add_caption_banner,
    color_distance,
    connected_components,
    dominant_color,
    draw_label,
    ensure_pil,
    estimate_background_color,
    get_font,
    is_grayish,
    to_rgb_array,
    union_xyxy,
)
from src.tools.layout import layout_box, layout_tickers
from src.tools.models_loader import OCRDetection, get_vision_registry
from src.tools.text_utils import (
    digits_compatible,
    fuzzy_score,
    match_legend_label,
    normalize_label,
    parse_tick_value,
    split_numeric_tokens,
    strip_accents,
)
from src.tools.tracing import chart_tool, emit_visual

try:
    from rapidfuzz import fuzz as _rf_fuzz
except ImportError:  # pragma: no cover
    _rf_fuzz = None


# =============================================================================
# Hàm phụ trợ dùng chung
# =============================================================================
@dataclass
class TextMatch:
    """Kết quả tìm một chuỗi trên ảnh bằng OCR.

    Attributes:
        text: Chữ OCR đọc được (hoặc phần khớp).
        bbox: Hộp (x_min, y_min, x_max, y_max) trong hệ tọa độ ảnh gốc.
        score: Điểm so khớp mờ (0-100).
    """

    text: str
    bbox: tuple[int, int, int, int]
    score: float

    @property
    def center(self) -> tuple[float, float]:
        """Tâm hộp chữ.

        Returns:
            Cặp (cx, cy).
        """
        return (self.bbox[0] + self.bbox[2]) / 2.0, (self.bbox[1] + self.bbox[3]) / 2.0


class LegendMapping(dict):
    """Ánh xạ số thứ tự -> (chữ, hộp chữ [x_min, y_min, x_max, y_max]) trong hệ tọa độ legend_image.

    Là một dict bình thường (in ra giống paper) nhưng mang thêm thuộc tính:

    Attributes:
        offset: Góc trên-trái của vùng chú giải trong ảnh gốc (x0, y0).
        full_size: Kích thước ảnh gốc (W, H).
        crop_size: Kích thước legend_image (w, h).
        markers: Số thứ tự -> hộp marker (tọa độ legend_image), nếu phát hiện được.
        colors: Số thứ tự -> màu RGB marker ước lượng sẵn.
    """

    def __init__(self, *args: Any, **kwargs: Any):
        """Khởi tạo như dict và gán thuộc tính mặc định.

        Args:
            *args: Tham số của dict.
            **kwargs: Tham số của dict.
        """
        super().__init__(*args, **kwargs)
        self.offset: tuple[int, int] = (0, 0)
        self.full_size: tuple[int, int] = (0, 0)
        self.crop_size: tuple[int, int] = (0, 0)
        self.markers: dict[int, tuple[int, int, int, int]] = {}
        self.colors: dict[int, tuple[int, int, int]] = {}


@dataclass
class _LegendEntry:
    """Một mục chú giải tìm được trên ảnh gốc (nội bộ)."""

    text: str
    text_bbox: tuple[int, int, int, int]
    marker_bbox: tuple[int, int, int, int] | None
    rgb: tuple[int, int, int] | None


def _sub_bbox(det: OCRDetection, query: str) -> tuple[tuple[int, int, int, int], float]:
    """Ước lượng hộp con của `query` bên trong một cụm chữ OCR dài (theo vị trí ký tự).

    Args:
        det: Cụm chữ OCR (ví dụ "Apples Bananas Pears").
        query: Chuỗi cần tìm (ví dụ "Bananas").

    Returns:
        Cặp (hộp con xyxy, điểm khớp 0-100).
    """
    text = det.text
    nq, nt = normalize_label(query), text.lower()
    start = end = -1
    score = 0.0
    if _rf_fuzz is not None and nq and nt:
        aln = _rf_fuzz.partial_ratio_alignment(nq, nt)
        if aln is not None:
            start, end, score = aln.dest_start, aln.dest_end, float(aln.score)
    if start < 0:
        idx = nt.find(nq)
        if idx >= 0:
            start, end, score = idx, idx + len(nq), 100.0
    if start < 0 or len(text) == 0:
        return det.bbox, fuzzy_score(query, text)
    x1, y1, x2, y2 = det.bbox
    width = x2 - x1
    sx1 = int(x1 + width * start / len(text))
    sx2 = int(x1 + width * end / len(text))
    return (sx1, y1, max(sx1 + 1, sx2), y2), score


def find_text_boxes(
    image: Image.Image,
    query: str,
    region: tuple[int, int, int, int] | None = None,
    min_score: float = 75.0,
) -> list[TextMatch]:
    """Tìm vị trí một chuỗi trên ảnh bằng OCR (so khớp mờ, cả mức từ lẫn mức cụm).

    Không phải công cụ của agent; được các công cụ dùng để định vị nhãn trục/chú giải.

    Args:
        image: Ảnh PIL.
        query: Chuỗi cần tìm (ví dụ nhãn trục "2020").
        region: Chỉ giữ kết quả có tâm nằm trong hộp (x_min, y_min, x_max, y_max); None = cả ảnh.
        min_score: Điểm khớp tối thiểu.

    Returns:
        Danh sách TextMatch sắp theo điểm giảm dần (đã loại trùng vị trí).
    """
    reg = get_vision_registry()
    candidates: list[TextMatch] = []
    for level in ("word", "line"):
        for det in reg.run_ocr(image, level=level):
            score = fuzzy_score(query, det.text)
            bbox = det.bbox
            if level == "line" and len(det.text) > len(query) + 2:
                sub, sub_score = _sub_bbox(det, query)
                if sub_score >= score - 5:
                    bbox, score = sub, max(score, sub_score)
            if score >= min_score:
                candidates.append(TextMatch(text=det.text, bbox=bbox, score=score))
    if region is not None:
        rx1, ry1, rx2, ry2 = region
        candidates = [c for c in candidates if rx1 <= c.center[0] <= rx2 and ry1 <= c.center[1] <= ry2]
    candidates.sort(key=lambda c: c.score, reverse=True)
    unique: list[TextMatch] = []
    for c in candidates:
        if all(abs(c.center[0] - u.center[0]) > 4 or abs(c.center[1] - u.center[1]) > 4 for u in unique):
            unique.append(c)
    return unique


def _legend_terms(legend: Any) -> list[str]:
    """Chuẩn hóa tham số `legend` (list/set/tuple/dict/str/None) thành danh sách chuỗi.

    Args:
        legend: Danh sách mục chú giải ở nhiều dạng.

    Returns:
        Danh sách chuỗi không rỗng, giữ thứ tự xuất hiện, bỏ trùng.
    """
    if legend is None:
        return []
    if isinstance(legend, str):
        items = [legend]
    elif isinstance(legend, dict):
        items = []
        for k, v in legend.items():
            items.append(str(k))
            if isinstance(v, (list, tuple, set)):
                items.extend(str(x) for x in v)
    elif isinstance(legend, (list, tuple, set)):
        items = [str(x) for x in legend]
    else:
        items = [str(legend)]
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        key = normalize_label(item)
        if key and key not in seen:
            seen.add(key)
            out.append(item.strip())
    return out


def _is_colored(rgb: tuple[int, int, int]) -> bool:
    """Màu có sắc độ (không xám, không gần đen)."""
    return not (is_grayish(rgb) or max(rgb) < 60)


def _prefer_fill_color(
    pixels: np.ndarray, bg: tuple[int, int, int], rgb: tuple[int, int, int] | None
) -> tuple[int, int, int] | None:
    """Ô màu có viền xám/đen dày: viền chiếm nhiều pixel hơn phần tô nên `dominant_color` trả màu viền.

    Args:
        pixels: Các pixel của ô (HxWx3 hoặc Nx3).
        bg: Màu nền.
        rgb: Màu trội đã tính.

    Returns:
        Màu trội của phần có sắc độ nếu `rgb` là xám/đen mà phần có sắc độ chiếm từ 30% pixel khác nền;
        ngược lại giữ `rgb` (ô xám thật, chữ đen).
    """
    if rgb is None or _is_colored(rgb):
        return rgb
    px = np.asarray(pixels).reshape(-1, 3).astype(np.int32)
    ink = px[np.linalg.norm(px - np.array(bg, dtype=np.int32), axis=1) > 30]
    fill = ink[(ink.max(axis=1) - ink.min(axis=1) > 18) & (ink.max(axis=1) >= 60)]
    if len(ink) == 0 or len(fill) < 0.3 * len(ink):
        return rgb
    return dominant_color(fill)


def _text_color(
    arr: np.ndarray, bg: tuple[int, int, int], text_bbox: tuple[int, int, int, int]
) -> tuple[int, int, int] | None:
    """Màu chữ của một mục chú giải, đo trên phần sau của khung (phần đầu khung có thể chứa ô màu)."""
    x1, y1, x2, y2 = text_bbox
    start = x1 + min(2 * max(4, y2 - y1), max(0, x2 - x1) // 3)
    patch = arr[max(0, y1):max(0, y2), max(0, start):max(0, x2)]
    if patch.size == 0:
        return None
    return dominant_color(patch, exclude=[bg], exclude_tolerance=60)


def _is_line_with_dot(mask: np.ndarray, th: int) -> bool:
    """Marker "đường có điểm" (chấm đặc hoặc vòng rỗng giữa một đoạn thẳng): hai đầu là nét mảnh cùng độ cao."""
    edge = max(1, mask.shape[1] // 6)
    centers = []
    for part in (mask[:, :edge], mask[:, -edge:]):
        rows = np.flatnonzero(part.any(axis=1))
        if rows.size == 0 or rows[-1] - rows[0] + 1 > 0.5 * th:
            return False
        centers.append((rows[0] + rows[-1]) / 2.0)
    return abs(centers[0] - centers[1]) <= 2 and mask.shape[0] > 0.5 * th


def _find_marker_near_text(
    arr: np.ndarray,
    bg: tuple[int, int, int],
    text_bbox: tuple[int, int, int, int],
    max_dist: int | None = None,
    require_color: bool = True,
) -> tuple[tuple[int, int, int, int], tuple[int, int, int]] | None:
    """Tìm marker (ô màu, chấm tròn, đoạn thẳng) bên trái một mục chữ chú giải.

    Khung chữ OCR hay bao luôn ô màu, nên ngoài vùng bên trái khung còn tìm ở đầu khung chữ (2x chiều cao chữ). Nét chữ
    (của chính mục này hoặc mục đứng trước) dễ bị nhận nhầm, nên:
    - thành phần không màu (xám/đen) chỉ được nhận khi có hình marker: khối đặc gần vuông/tròn hoặc đoạn thẳng nằm ngang;
    - thành phần có màu trong khung chữ phải khá đặc.
    - thành phần bên trái khung chỉ được nhận khi giữa nó và chữ không có nét nào khác rộng hơn ~một chữ cái (không lấy
      ô màu của mục đứng trước trong chú giải nằm ngang).
    Thứ tự ưu tiên: có màu bên trái khung > có màu trong khung (khác màu chữ) > không màu bên trái khung > có màu trong
    khung nhưng trùng màu chữ (thường là một nét chữ: chữ chú giải xanh đen mà marker xám) > không màu trong khung.
    Bên trái khung lấy thành phần gần chữ nhất; trong khung lấy thành phần trái nhất (ô màu đứng trước chữ).

    Args:
        arr: Ảnh RGB dạng mảng.
        bg: Màu nền.
        text_bbox: Hộp chữ (x_min, y_min, x_max, y_max).
        max_dist: Khoảng cách tối đa (pixel) từ mép trái chữ tới marker; None = 3x chiều cao chữ.
        require_color: True thì bỏ qua thành phần xám/đen (tránh bắt nhầm trục, chữ).

    Returns:
        Cặp (hộp marker xyxy, màu RGB) hoặc None nếu không thấy.
    """
    h_img, w_img = arr.shape[:2]
    x1, y1, x2, y2 = text_bbox
    th = max(4, y2 - y1)
    dist = max_dist if max_dist is not None else 3 * th
    wx1 = max(0, x1 - dist - 3 * th)
    wx2 = min(w_img, max(x1 - 1, min(x2, x1 + 2 * th)))
    wy1 = max(0, y1 - th // 2)
    wy2 = min(h_img, y2 + th // 2)
    if wx2 - wx1 < 3 or wy2 - wy1 < 3:
        return None
    window = arr[wy1:wy2, wx1:wx2]
    text_rgb = _text_color(arr, bg, text_bbox)
    fg = color_distance(window, bg) > 50
    comps = connected_components(fg, min_area=4)
    # Nhóm ưu tiên (số nhỏ hơn tốt hơn) -> (điểm trong nhóm, hộp, màu)
    best: dict[int, tuple[float, tuple[int, int, int, int], tuple[int, int, int]]] = {}
    for comp in comps:
        cx, cy, cw, ch = comp.bbox
        if ch > 2.5 * th or cw > 5 * th:
            continue
        rgb = _prefer_fill_color(window[comp.mask], bg, dominant_color(window[comp.mask], exclude=[bg]))
        if rgb is None:
            continue
        colored = _is_colored(rgb)
        if require_color and not colored:
            continue
        box = (wx1 + cx, wy1 + cy, wx1 + cx + cw, wy1 + cy + ch)
        # Nằm bên trái khung khi phần lớn thành phần ở bên trái (chữ cái đầu thò ra 1 pixel không phải ô màu)
        is_outside = (box[0] + box[2]) / 2 < x1
        if is_outside and box[2] < x1:
            # Giữa ô màu và chữ phải gần như trống: nét khác chen giữa rộng hơn ~một chữ cái (vd chữ của mục đứng trước)
            # thì đây là ô của mục khác. Cho phép một phần chữ cái vì khung chữ chia theo tỉ lệ ký tự có thể lệch vào chữ.
            band = slice(max(0, y1 - wy1), max(0, y2 - wy1))
            between = fg[band, cx + cw: x1 - wx1] & ~comp.mask[band, cx + cw: x1 - wx1]
            if int(between.any(axis=0).sum()) > 0.8 * th:
                continue
        fill = comp.area / float(max(1, cw * ch))
        if colored:
            if not is_outside and fill < 0.45:
                continue  # chữ màu mảnh trong khung
        else:
            blob = 0.4 * th <= cw <= 3.5 * th and 0.4 * th <= ch <= 2.5 * th and fill >= 0.75
            line = cw >= th and ch <= 0.5 * th and fill >= 0.75
            dotted = cw >= 1.5 * th and ch <= 2.5 * th and _is_line_with_dot(comp.mask[cy: cy + ch, cx: cx + cw], th)
            if not (blob or line or dotted):
                continue  # nét chữ xám/đen
        if colored:
            glyph = text_rgb is not None and float(np.linalg.norm(np.subtract(rgb, text_rgb))) < 40
            group = 0 if is_outside else (3 if glyph else 1)
        else:
            group = 2 if is_outside else 4
        score = float(box[2]) if is_outside else float(-box[0])  # ngoài: gần chữ nhất; trong: trái nhất
        if group not in best or score > best[group][0]:
            best[group] = (score, box, rgb)
    if not best:
        return None
    _, box, rgb = best[min(best)]
    return box, rgb


def _direct_label_marker(
    arr: np.ndarray,
    bg: tuple[int, int, int],
    text_bbox: tuple[int, int, int, int],
    marker: tuple[tuple[int, int, int, int], tuple[int, int, int]] | None,
) -> tuple[tuple[int, int, int, int], tuple[int, int, int]] | None:
    """Tên ghi cạnh đường (không có ô màu): chữ mang màu của đường nên lấy màu chữ.

    Chỉ áp dụng cho chữ có màu đậm (chênh lệch kênh > 60, chữ chú giải xám xanh thông thường không tính) khi không
    thấy marker, hoặc "marker" tìm được khác màu chữ và cách chữ hơn một chiều cao chữ (thường là đầu mút của đường
    bên cạnh).

    Returns:
        (hộp, màu) thay cho marker; hộp là khung chữ để `get_marker_rgb` đo đúng màu chữ.
    """
    text_rgb = _text_color(arr, bg, text_bbox)
    if text_rgb is None:
        return marker
    saturated = max(text_rgb) - min(text_rgb) > 60 and _is_colored(text_rgb)
    if marker is None:
        # chữ xám vừa (không phải chữ đen thường) mà không có ô màu: chuỗi màu xám ghi tên cạnh đường
        grey_series = is_grayish(text_rgb) and 90 <= max(text_rgb) <= 190
        return (text_bbox, text_rgb) if saturated or grey_series else None
    if not saturated:
        return marker
    box, rgb = marker
    same = float(np.linalg.norm(np.subtract(rgb, text_rgb))) < 60
    if same or text_bbox[0] - box[2] <= max(4, text_bbox[3] - text_bbox[1]):
        return marker
    return text_bbox, text_rgb


def _text_after_marker(
    text_bbox: tuple[int, int, int, int], marker_bbox: tuple[int, int, int, int] | None
) -> tuple[int, int, int, int]:
    """Bỏ phần ô màu khỏi khung chữ khi OCR trả khung bao luôn ô màu.

    Args:
        text_bbox: Khung chữ OCR.
        marker_bbox: Hộp ô màu (None = không thấy).

    Returns:
        Khung chữ bắt đầu sau mép phải ô màu (giữ nguyên nếu ô màu nằm ngoài khung).
    """
    x1, y1, x2, y2 = text_bbox
    if marker_bbox is None or marker_bbox[2] <= x1 or marker_bbox[2] + 1 >= x2:
        return text_bbox
    return marker_bbox[2] + 1, y1, x2, y2


# Ô màu / đường marker hay bị OCR đọc thành một chữ cái hoặc ký hiệu đứng đầu dòng ("m Mỹ", "# Nhật Bản")
_MARKER_JUNK = re.compile(r"^(?:(?:[^\W\d_]|[^\w\s]+|_+)\s+)+(?=\S)")


def _strip_marker_junk(text: str) -> str:
    """Bỏ các chữ cái đơn / ký hiệu đứng đầu dòng (thường là ô màu bị đọc nhầm); chữ số được giữ."""
    return _MARKER_JUNK.sub("", text.strip())


def _join_row_fragments(lines: list[OCRDetection], terms: list[str]) -> list[OCRDetection]:
    """Ghép các mảnh chữ liền nhau trên một hàng khi OCR tách một tên chú giải ("Gentle" | "Breeze (3,4 m/s)").

    Chỉ trả về chuỗi ghép gần trùng một tên trong `terms`, để không nối hai mục khác nhau của chú giải nằm ngang.

    Args:
        lines: Các cụm chữ OCR.
        terms: Tên các mục chú giải.

    Returns:
        Danh sách `OCRDetection` ghép thêm (không gồm các cụm gốc).
    """
    joined: list[OCRDetection] = []
    longest = max((len(t) for t in terms), default=0)
    for first in lines:
        text, box, conf = first.text, first.bbox, first.confidence
        for det in sorted(lines, key=lambda d: d.bbox[0]):
            x1, y1, x2, y2 = det.bbox
            height = min(y2 - y1, box[3] - box[1])
            same_row = min(y2, box[3]) - max(y1, box[1]) >= 0.5 * height
            if not (same_row and x1 > box[0] and -0.3 * height <= x1 - box[2] <= 1.5 * height):
                continue
            text, box = f"{text} {det.text}", union_xyxy([box, det.bbox])
            conf = min(conf, det.confidence)
            if len(text) > longest + 3:
                break
            if any(len(text) <= len(t) + 3 and fuzzy_score(t, text) >= 85 for t in terms):
                joined.append(OCRDetection(text, box, conf))
    return joined


def _looks_like_legend_line(line: str, term: str, terms: list[str]) -> bool:
    """Cụm chữ OCR có giống dòng chú giải không (phân biệt với tiêu đề/câu văn có nhắc tên mục).

    Args:
        line: Nội dung cụm chữ OCR.
        term: Mục chú giải đang tìm.
        terms: Mọi mục chú giải.

    Returns:
        True nếu cụm chữ chỉ dài xấp xỉ `term`, hoặc ít nhất một nửa số ký tự thuộc các mục chú giải.
    """
    if len(line) <= len(term) + 3:
        return True
    rest = strip_accents(normalize_label(line))
    total = len(rest.replace(" ", ""))
    for key in sorted((strip_accents(normalize_label(t)) for t in terms), key=len, reverse=True):
        rest = rest.replace(key, " ")
    return total > 0 and len(rest.replace(" ", "")) <= total / 2


def _name_tier(term: str, line: str) -> int:
    """Mức trùng chữ giữa tên mục và cụm chữ OCR: 2 = cả cụm đúng là tên, 1 = tên nằm nguyên vẹn trong cụm, 0 = chỉ gần giống.

    Giữ ký hiệu ("%") và phân biệt theo từ, nên "Giá thuê - KV Trung tâm" không nằm trong "... KV ngoài Trung tâm".
    """
    def flat(text: str) -> str:
        return strip_accents(normalize_label(text))

    key = flat(term)
    if key in (flat(line), flat(_strip_marker_junk(line))):
        return 2
    return 1 if re.search(rf"(?<![^\W_]){re.escape(key)}(?![^\W_])", flat(line)) else 0


def _locate_legend_entries(image: Image.Image, legend: Any = None) -> list[_LegendEntry]:
    """Tìm các mục chú giải (chữ + marker) trên ảnh gốc.

    - Có `legend`: so khớp mờ từng mục với các cụm chữ OCR (kể cả khi nhiều mục bị OCR gộp vào một
      dòng, ví dụ chú giải nằm ngang), rồi tìm marker bên trái. Tên mục thường lặp lại trong tiêu đề, nên ưu tiên
      cụm chữ giống dòng chú giải, rồi cụm trùng hẳn tên (`_name_tier`), rồi cụm có marker màu. Trùng chữ đứng trước
      màu để mục có ô xám đậm không bị mục tên gần giống (ô có màu) chiếm chỗ.
    - Không có `legend`: coi mọi cụm chữ có marker màu ngay bên trái là một mục chú giải.

    Args:
        image: Ảnh biểu đồ.
        legend: Danh sách tên mục chú giải (tùy chọn).

    Returns:
        Danh sách `_LegendEntry`.
    """
    arr = to_rgb_array(image)
    bg = estimate_background_color(arr)
    lines = get_vision_registry().run_ocr(image, level="line")
    terms = _legend_terms(legend)
    entries: list[_LegendEntry] = []

    if terms:
        # Thêm (không thay) bản đã bỏ ký tự rác: tên ngắn như "Mỹ" so với "m Mỹ" không đủ điểm khớp
        cleaned = [OCRDetection(_strip_marker_junk(d.text), d.bbox, d.confidence)
                   for d in lines if _strip_marker_junk(d.text) != d.text.strip()]
        candidates = lines + cleaned + _join_row_fragments(lines + cleaned, terms)
        for term in terms:
            best: tuple[tuple[bool, int, bool, float], tuple[int, int, int, int]] | None = None
            for det in candidates:
                score = fuzzy_score(term, det.text)
                bbox = det.bbox
                if len(det.text) > len(term) + 3:
                    sub, sub_score = _sub_bbox(det, term)
                    if sub_score > score:
                        bbox, score = sub, sub_score
                if score < 70 or not digits_compatible(term, det.text):  # "Q1-2025" không lấy dòng "Q1-2024"
                    continue
                like = _looks_like_legend_line(det.text, term, terms)
                colored = _find_marker_near_text(arr, bg, bbox, require_color=True) is not None
                if not (like or colored):     # chỉ là chữ nhắc tên mục trong tiêu đề/chú thích
                    continue
                rank = (like, _name_tier(term, det.text), colored, score)
                if best is None or rank > best[0]:
                    best = (rank, bbox)
            if best is None:
                continue
            marker = _direct_label_marker(arr, bg, best[1],
                                          _find_marker_near_text(arr, bg, best[1], require_color=False))
            entries.append(
                _LegendEntry(
                    text=term,
                    text_bbox=_text_after_marker(best[1], marker[0] if marker else None),
                    marker_bbox=marker[0] if marker else None,
                    rgb=marker[1] if marker else None,
                )
            )
    else:
        for det in lines:
            if len(det.text.strip()) < 1:
                continue
            marker = _find_marker_near_text(arr, bg, det.bbox, require_color=True)
            if marker is None:
                continue
            marker = _direct_label_marker(arr, bg, det.bbox, marker)
            entries.append(_LegendEntry(text=_strip_marker_junk(det.text), text_bbox=_text_after_marker(det.bbox, marker[0]),
                                        marker_bbox=marker[0], rgb=marker[1]))

    return _unique_by_position(entries)


def _unique_by_position(entries: list[_LegendEntry]) -> list[_LegendEntry]:
    """Bỏ mục trùng vị trí (hai tên chú giải khớp cùng một cụm chữ), giữ mục đứng trước."""
    unique: list[_LegendEntry] = []
    for e in entries:
        if all(abs(e.text_bbox[0] - u.text_bbox[0]) > 3 or abs(e.text_bbox[1] - u.text_bbox[1]) > 3 for u in unique):
            unique.append(e)
    return unique


def _sort_reading_order(boxes: list[tuple[int, int, int, int]]) -> list[int]:
    """Sắp các hộp theo thứ tự đọc (từ trên xuống, trái sang phải, theo dải hàng).

    Args:
        boxes: Danh sách hộp xyxy.

    Returns:
        Danh sách chỉ số theo thứ tự đọc.
    """
    if not boxes:
        return []
    heights = [max(1, b[3] - b[1]) for b in boxes]
    band = max(4.0, float(np.median(heights)) * 1.2)
    return sorted(range(len(boxes)), key=lambda i: (round(((boxes[i][1] + boxes[i][3]) / 2) / band), boxes[i][0]))


# =============================================================================
# 1. annotate_legend
# =============================================================================
@chart_tool("universal")
def annotate_legend(
    image: Image.Image,
    legend: list[str] | set[str] | dict[str, Any] | str | None = None,
) -> tuple[Image.Image, Image.Image, LegendMapping]:
    """Định vị chú giải, cắt vùng chú giải và đánh số từng mục (marker + chữ) để agent tự kiểm chứng.

    Có bố cục ngầm (metadata có `legend_bbox`, xem src/tools/layout.py) thì chỉ tìm trong vùng chú giải đó.

    Args:
        image: Ảnh biểu đồ (PIL).
        legend: Danh sách tên mục chú giải (từ metadata). None/rỗng = tự phát hiện theo marker màu.

    Returns:
        Bộ ba (legend_image, labeled_legend, bbox_mapping):
        - legend_image: ảnh cắt vùng chú giải (hoặc cả ảnh nếu không tìm thấy chú giải).
        - labeled_legend: ảnh chú giải đã phóng to, khoanh và ghi số thứ tự từng mục (khung đỏ: cả mục; khung xanh:
          ô màu tìm được); mục có trong `legend` mà không tìm thấy được ghi ở dải "Not found".
        - bbox_mapping: `LegendMapping` {số: (tên, (x_min, y_min, x_max, y_max))} theo tọa độ
          legend_image; rỗng nếu không tìm thấy mục nào.
    """
    image = ensure_pil(image)
    W, H = image.size
    entries = _legend_entries_in_layout(image, legend)
    mapping = LegendMapping()
    mapping.full_size = (W, H)

    if not entries:
        mapping.crop_size = (W, H)
        found = [d.text for d in get_vision_registry().run_ocr(image, level="line")][:20]
        labeled = add_caption_banner(
            image.copy(),
            "annotate_legend: NO legend entries detected.\n"
            f"OCR text found: {', '.join(found)[:180]}",
        )
        return image.copy(), labeled, mapping

    boxes = []
    for e in entries:
        parts = [e.text_bbox] + ([e.marker_bbox] if e.marker_bbox else [])
        boxes.append(union_xyxy(parts))
    med_h = float(np.median([e.text_bbox[3] - e.text_bbox[1] for e in entries]))
    pad = int(max(8, 1.6 * med_h))
    lx1, ly1, lx2, ly2 = union_xyxy(boxes)
    lx1, ly1 = max(0, lx1 - pad), max(0, ly1 - pad)
    lx2, ly2 = min(W, lx2 + pad // 2), min(H, ly2 + pad // 2)
    legend_image = image.crop((lx1, ly1, lx2, ly2))
    mapping.offset = (lx1, ly1)
    mapping.crop_size = legend_image.size

    scale = float(np.clip(420.0 / max(legend_image.size), 1.0, 3.0))
    labeled = legend_image.resize(
        (int(legend_image.width * scale), int(legend_image.height * scale)), Image.LANCZOS
    )
    draw = ImageDraw.Draw(labeled)
    order = _sort_reading_order(boxes)
    font_size = int(max(14, med_h * scale * 0.9))
    for new_idx, i in enumerate(order, start=1):
        e = entries[i]
        tb = (e.text_bbox[0] - lx1, e.text_bbox[1] - ly1, e.text_bbox[2] - lx1, e.text_bbox[3] - ly1)
        mapping[new_idx] = (e.text, tb)
        if e.marker_bbox:
            mb = (e.marker_bbox[0] - lx1, e.marker_bbox[1] - ly1, e.marker_bbox[2] - lx1, e.marker_bbox[3] - ly1)
            mapping.markers[new_idx] = mb
        if e.rgb:
            mapping.colors[new_idx] = e.rgb
        bx1, by1, bx2, by2 = (v - o for v, o in zip(boxes[i], (lx1, ly1, lx1, ly1)))
        draw.rectangle(
            [bx1 * scale - 2, by1 * scale - 2, bx2 * scale + 2, by2 * scale + 2], outline=(220, 20, 60), width=2
        )
        if e.marker_bbox:  # khung ô màu: model thấy mục nào đã có ô màu, ô nào bị nhận nhầm
            mx1, my1, mx2, my2 = mapping.markers[new_idx]
            draw.rectangle([mx1 * scale - 1, my1 * scale - 1, mx2 * scale + 1, my2 * scale + 1],
                           outline=(30, 90, 220), width=2)
        draw_label(draw, (max(0, bx1 * scale - font_size * 1.1), by1 * scale - 2), str(new_idx), size=font_size)
    found_names = {normalize_label(e.text) for e in entries}
    missing = [t for t in _legend_terms(legend) if normalize_label(t) not in found_names]
    if missing:  # mục bị bỏ phải hiện ra, không để get_marker_rgb lỗi sau mới biết
        labeled = add_caption_banner(labeled, f"Not found: {', '.join(missing)}"[:200], 14)
    return legend_image, labeled, mapping


def _shift_entry(e: _LegendEntry, dx: int, dy: int) -> _LegendEntry:
    """Dời một mục chú giải tìm trên vùng cắt về tọa độ ảnh gốc.

    Args:
        e: Mục chú giải (tọa độ vùng cắt).
        dx: Độ lệch x của vùng cắt.
        dy: Độ lệch y của vùng cắt.

    Returns:
        Mục chú giải theo tọa độ ảnh gốc.
    """
    def move(b: tuple[int, int, int, int] | None) -> tuple[int, int, int, int] | None:
        return None if b is None else (b[0] + dx, b[1] + dy, b[2] + dx, b[3] + dy)

    return _LegendEntry(text=e.text, text_bbox=move(e.text_bbox), marker_bbox=move(e.marker_bbox), rgb=e.rgb)


# Phần đệm (trái, trên, phải, dưới; theo tỉ lệ ảnh) khi cắt vùng chú giải: trái rộng hơn vì ô màu đứng trước chữ.
LEGEND_CROP_PAD = (0.03, 0.01, 0.01, 0.01)


def _swatch_boxes(arr: np.ndarray, bg: tuple[int, int, int]) -> list[tuple[tuple[int, int, int, int], tuple[int, int, int]]]:
    """Tìm các ô màu (khối đặc, cùng cỡ) trong vùng chú giải bằng pixel, không cần OCR.

    Args:
        arr: Ảnh vùng chú giải.
        bg: Màu nền.

    Returns:
        Danh sách (hộp xyxy, màu) theo thứ tự đọc.
    """
    blobs = []
    for comp in connected_components(color_distance(arr, bg) > 50, min_area=36):
        x, y, w, h = comp.bbox
        if min(w, h) < 6 or not 0.6 <= w / h <= 3.5 or comp.area < 0.85 * w * h:
            continue
        pixels = arr[comp.mask]
        rgb = _prefer_fill_color(pixels, bg, dominant_color(pixels, exclude=[bg]))
        if rgb is not None:
            blobs.append(((x, y, x + w, y + h), rgb))
    return _same_size_group(blobs)


def _line_boxes(arr: np.ndarray, bg: tuple[int, int, int]) -> list[tuple[tuple[int, int, int, int], tuple[int, int, int]]]:
    """Như `_swatch_boxes` nhưng cho chú giải của biểu đồ đường: marker là đoạn thẳng ngang.

    Args:
        arr: Ảnh vùng chú giải.
        bg: Màu nền.

    Returns:
        Danh sách (hộp xyxy, màu) theo thứ tự đọc.
    """
    lines = []
    for comp in connected_components(color_distance(arr, bg) > 50, min_area=20):
        x, y, w, h = comp.bbox
        if w < 15 or h < 2 or w <= 3.5 * h or comp.area < 0.85 * w * h:
            continue
        pixels = arr[comp.mask]
        rgb = _prefer_fill_color(pixels, bg, dominant_color(pixels, exclude=[bg]))
        if rgb is not None:
            lines.append(((x, y, x + w, y + h), rgb))
    return _same_size_group(lines)


def _same_size_group(
    blobs: list[tuple[tuple[int, int, int, int], tuple[int, int, int]]]
) -> list[tuple[tuple[int, int, int, int], tuple[int, int, int]]]:
    """Nhóm cùng cỡ đông nhất (marker của một chú giải bằng nhau), sắp theo thứ tự đọc."""
    if not blobs:
        return []
    size = lambda b: (b[0][2] - b[0][0], b[0][3] - b[0][1])
    # nhóm cùng cỡ đông nhất (ô màu của một chú giải bằng nhau)
    groups = [[o for o in blobs if all(abs(p - q) <= 0.25 * max(p, q) for p, q in zip(size(o), size(b)))] for b in blobs]
    best = max(groups, key=len)
    return [best[i] for i in _sort_reading_order([b for b, _ in best])]


def _text_right_of(arr: np.ndarray, bg: tuple[int, int, int], marker: tuple[int, int, int, int],
                   limit: int) -> tuple[int, int, int, int]:
    """Khung phần chữ đứng sau một ô màu: đi sang phải tới `limit` hoặc tới khoảng trống rộng hơn 1,5 lần ô."""
    _, y1, x2, y2 = marker
    height = y2 - y1
    columns = (color_distance(arr[y1:y2, x2 + 1:max(x2 + 2, limit)], bg) > 50).any(axis=0)
    last, gap = 0, 0
    for i, ink in enumerate(columns):
        last, gap = (i + 1, 0) if ink else (last, gap + 1)
        if gap > 1.5 * height and last:
            break
    return x2 + 1, y1, x2 + 1 + max(1, last), y2


def _entries_by_swatch_order(
    crop: Image.Image, terms: list[str], found: list[_LegendEntry]
) -> list[_LegendEntry] | None:
    """Gán tên chú giải cho ô màu theo thứ tự đọc, dùng khi OCR đọc hỏng chữ nhỏ sát ô màu ("Q1" thành "Bai").

    Chỉ áp dụng khi số ô màu tìm được đúng bằng số tên và không mâu thuẫn với các mục OCR đã khớp (mục đã khớp phải
    nằm đúng ô ở vị trí của tên đó).

    Args:
        crop: Ảnh vùng chú giải.
        terms: Tên chú giải theo thứ tự trong metadata.
        found: Mục đã khớp bằng OCR (tọa độ vùng cắt).

    Returns:
        Danh sách mục đủ mọi tên (tọa độ vùng cắt), hoặc None nếu không đủ điều kiện.
    """
    arr = to_rgb_array(crop)
    bg = estimate_background_color(arr)
    swatches = _swatch_boxes(arr, bg)
    if len(swatches) != len(terms):
        swatches = _line_boxes(arr, bg)  # chú giải của biểu đồ đường
    if len(swatches) != len(terms):
        return None
    for e in found:
        if e.marker_bbox is None:
            continue
        cx, cy = (e.marker_bbox[0] + e.marker_bbox[2]) / 2, (e.marker_bbox[1] + e.marker_bbox[3]) / 2
        for i, (b, _) in enumerate(swatches):
            if b[0] <= cx <= b[2] and b[1] <= cy <= b[3] and terms[i] != e.text:
                return None
    entries = []
    for i, (term, (marker, rgb)) in enumerate(zip(terms, swatches)):
        same_row = [b[0] for b, _ in swatches if b[0] > marker[2] and b[1] < marker[3] and b[3] > marker[1]]
        row = marker
        width, height = marker[2] - marker[0], marker[3] - marker[1]
        if width > 3.5 * height:  # đoạn thẳng mỏng: dải chữ cao hơn nét nhiều
            half = max(8, width // 4)
            mid = (marker[1] + marker[3]) // 2
            row = (marker[0], max(0, mid - half), marker[2], min(arr.shape[0], mid + half))
        text_bbox = _text_right_of(arr, bg, row, min(same_row) - 1 if same_row else arr.shape[1])
        entries.append(_LegendEntry(text=term, text_bbox=text_bbox, marker_bbox=marker, rgb=rgb))
    return entries


def _legend_entries_in_layout(image: Image.Image, legend: Any) -> list[_LegendEntry]:
    """Tìm mục chú giải, chỉ trong vùng chú giải của bố cục ngầm nếu có.

    OCR trên vùng cắt có thể bỏ sót chữ mà OCR trên cả ảnh đọc được (vd mất "Gentle" trong "Gentle Breeze", khiến
    không thấy ô màu). Có danh sách `legend` mà vùng cắt còn thiếu mục hoặc thiếu ô màu thì chạy thêm trên cả ảnh và
    bổ sung theo từng mục: mục chưa có, hoặc mục chưa có ô màu mà cả ảnh tìm được ô ngay trong vùng chú giải.

    Args:
        image: Ảnh biểu đồ.
        legend: Danh sách tên mục chú giải (tùy chọn).

    Returns:
        Danh sách `_LegendEntry` theo tọa độ `image`.
    """
    box = layout_box("legend", image, pad=LEGEND_CROP_PAD)
    if box is None:
        return _locate_legend_entries(image, legend)
    x1, y1 = box[0], box[1]
    entries = [_shift_entry(e, x1, y1) for e in _locate_legend_entries(image.crop(box), legend)]
    terms = _legend_terms(legend)
    if not terms or (len(entries) >= len(terms) and all(e.marker_bbox for e in entries)):
        return entries
    found = {e.text: e for e in entries}
    for e in _locate_legend_entries(image, legend):
        old = found.get(e.text)
        cx, cy = (e.text_bbox[0] + e.text_bbox[2]) / 2, (e.text_bbox[1] + e.text_bbox[3]) / 2
        inside = box[0] <= cx <= box[2] and box[1] <= cy <= box[3]
        if old is None or (old.marker_bbox is None and e.marker_bbox is not None and inside):
            found[e.text] = e
    if any(t not in found or found[t].marker_bbox is None for t in terms):
        region = image.crop(box)
        local = [_shift_entry(e, -x1, -y1) for e in found.values()]
        ordered = _entries_by_swatch_order(region, terms, local)
        if ordered is not None:
            unread = [t for t in terms if t not in found]
            if unread:  # model đọc stdout: biết mục nào được gán theo thứ tự chứ không phải đọc được chữ
                print(f"annotate_legend: OCR không đọc được {unread}; đã gán tên theo thứ tự ô màu. "
                      "Kiểm lại trên labeled_legend.")
            return [_shift_entry(e, x1, y1) for e in ordered]
    merged = [found[t] for t in terms if t in found]
    return _unique_by_position(sorted(merged, key=lambda e: e.marker_bbox is None))  # trùng chỗ: giữ mục có ô màu


# =============================================================================
# 2. get_marker_rgb
# =============================================================================
@chart_tool("universal")
def get_marker_rgb(
    image: Image.Image,
    bbox_mapping: dict[int, tuple[str, tuple[int, int, int, int]]],
    text_of_interest: str | None = None,
    label_of_interest: int | None = None,
    distance_between_text_and_marker: int = 5,
) -> tuple[int, int, int]:
    """Lấy màu RGB trội của marker chú giải theo số thứ tự (từ labeled_legend) hoặc theo chữ.

    Chỉ nhìn trong chú giải mà `annotate_legend` đã tìm (mapping rỗng thì báo lỗi, không tìm chữ trên cả ảnh).

    Args:
        image: Ảnh legend_image (khuyến nghị) hoặc ảnh biểu đồ gốc.
        bbox_mapping: Kết quả thứ ba của `annotate_legend`.
        text_of_interest: Tên mục chú giải cần lấy màu. Khớp chính xác trước, chỉ nhận sai lệch nhỏ kiểu lỗi OCR
            và không bao giờ khớp tên khác dãy số (`match_legend_label`); không chắc thì báo lỗi kèm các mục gần nhất.
        label_of_interest: Số thứ tự mục trong `bbox_mapping`, bắt đầu từ 1 như trên labeled_legend (ưu tiên hơn
            text_of_interest).
        distance_between_text_and_marker: Khoảng cách ước lượng (pixel) giữa marker và chữ,
            chỉ dùng khi chưa biết sẵn vị trí marker.

    Returns:
        Bộ (R, G, B) màu marker.

    Raises:
        ValueError: Nếu mapping rỗng, không xác định được mục chú giải hoặc không thấy pixel màu.
    """
    image = ensure_pil(image)
    if not bbox_mapping:
        raise ValueError(
            "bbox_mapping rỗng: annotate_legend không tìm thấy mục chú giải nào nên không lấy được màu marker. Biểu đồ "
            "không có chú giải thì lấy màu bằng segment_and_mark(chart_image, segmentation_model='color') "
            "rồi đọc mask['rgb']."
        )
    idx: int | None = None
    if label_of_interest is not None:
        if int(label_of_interest) not in bbox_mapping:
            raise ValueError(f"label_of_interest={label_of_interest} không có trong bbox_mapping {list(bbox_mapping)} "
                             "(số thứ tự bắt đầu từ 1 như trên labeled_legend).")
        idx = int(label_of_interest)
    elif text_of_interest:
        keys = list(bbox_mapping)
        names = [str(bbox_mapping[k][0]) for k in keys]
        pick, ranked = match_legend_label(str(text_of_interest), names)
        if pick is None:
            near = ", ".join(f"#{keys[i]} '{names[i]}' ({s:.0f})" for i, s in ranked[:3])
            raise ValueError(f"Không có mục chú giải khớp '{text_of_interest}'. Gần nhất: {near}. "
                             "Gọi lại với label_of_interest=<số>.")
        idx = keys[pick]
    if idx is None:
        raise ValueError("Cần truyền label_of_interest hoặc text_of_interest.")

    # Quy đổi hệ tọa độ: mapping theo legend_image; nếu truyền ảnh gốc thì cộng độ lệch vùng cắt.
    dx = dy = 0
    if isinstance(bbox_mapping, LegendMapping) and image.size == bbox_mapping.full_size and bbox_mapping.offset != (0, 0):
        dx, dy = bbox_mapping.offset

    arr = to_rgb_array(image)
    bg = estimate_background_color(arr)
    markers = getattr(bbox_mapping, "markers", {})
    if idx in markers:
        mx1, my1, mx2, my2 = markers[idx]
        patch = arr[max(0, my1 + dy): my2 + dy, max(0, mx1 + dx): mx2 + dx]
        rgb = _prefer_fill_color(patch, bg, dominant_color(patch, exclude=[bg]))
        region = (mx1 + dx, my1 + dy, mx2 + dx, my2 + dy)
    else:
        x1, y1, _, y2 = bbox_mapping[idx][1]
        x1, y1, y2 = x1 + dx, y1 + dy, y2 + dy
        h = max(4, y2 - y1)
        px1 = max(0, x1 - distance_between_text_and_marker - 2 * h)
        px2 = max(px1 + 1, x1 - distance_between_text_and_marker)
        patch = arr[max(0, y1): y2, px1:px2]
        rgb = dominant_color(patch, exclude=[bg, (255, 255, 255), (0, 0, 0)], exclude_tolerance=60)
        if rgb is None:
            rgb = dominant_color(patch, exclude=[bg])
        rgb = _prefer_fill_color(patch, bg, rgb)
        region = (px1, y1, px2, y2)
    if rgb is None:
        raise ValueError(f"Không tìm thấy pixel màu của marker #{idx} ({bbox_mapping[idx][0]}).")

    # Ảnh trực quan: vùng marker phóng to + ô màu + giá trị RGB (giống Hình 8 của paper)
    rx1, ry1, rx2, ry2 = region
    crop = image.crop((max(0, rx1 - 4), max(0, ry1 - 4), rx2 + 4, ry2 + 4))
    crop = crop.resize((max(40, crop.width * 4), max(40, crop.height * 4)), Image.NEAREST)
    # Hai dòng chú thích, ảnh đủ rộng cho cả hai dòng: số RGB không bị cắt mất
    caption = f"Marker #{idx} '{bbox_mapping[idx][0]}'\nRGB: {tuple(int(c) for c in rgb)}"
    font = get_font(13)
    text_w = int(max(font.getlength(line) for line in caption.split("\n"))) + 12 if hasattr(font, "getlength") else 0
    swatch = Image.new("RGB", (max(crop.width + 90, text_w), max(crop.height, 60)), (255, 255, 255))
    swatch.paste(crop, (0, 0))
    ImageDraw.Draw(swatch).rectangle([crop.width + 10, 5, crop.width + 80, 55], fill=tuple(rgb), outline=(0, 0, 0))
    emit_visual(add_caption_banner(swatch, caption, 13), f"get_marker_rgb #{idx}")
    return tuple(int(c) for c in rgb)


# =============================================================================
# 3. clean_chart_image
# =============================================================================
# Phần diện tích ảnh tối đa được phép tô; quá mức này coi là xóa nhầm (vd cả ảnh thành trắng) và giữ ảnh gốc.
# Đo theo diện tích chứ không theo số pixel khác nền: biểu đồ đường thưa có chữ tiêu đề/chú giải chiếm quá nửa số pixel đó.
_CLEAN_MAX_AREA = 0.5


@chart_tool("universal")
def clean_chart_image(
    image: Image.Image,
    title: str | None = None,
    legend: list[str] | set[str] | dict[str, Any] | str | None = None,
) -> Image.Image:
    """Che (tô màu nền) tiêu đề và chú giải để tránh nhiễu cho OCR, phân đoạn và đo diện tích.

    Có bố cục ngầm (metadata có `title_bbox` / `legend_bbox`, xem src/tools/layout.py) thì tô thẳng cả hộp đó (bỏ luôn
    khung, ô màu, mục OCR sót); thành phần không có hộp thì tìm bằng OCR như cũ. Nếu vùng cần tô chiếm quá
    `_CLEAN_MAX_AREA` diện tích ảnh thì trả ảnh gốc và in cảnh báo (tránh trả về ảnh trắng).

    Args:
        image: Ảnh biểu đồ.
        title: Tiêu đề cần xóa (None = giữ tiêu đề).
        legend: Danh sách mục chú giải cần xóa (None = giữ chú giải).

    Returns:
        Ảnh đã làm sạch (kích thước giữ nguyên, tọa độ không đổi).
    """
    image = ensure_pil(image)
    cleaned = image.copy()
    arr = to_rgb_array(image)
    bg = estimate_background_color(arr)
    draw = ImageDraw.Draw(cleaned)
    W, H = image.size
    painted = np.zeros((H, W), dtype=bool)  # vùng đã tô, để chặn trường hợp tô gần hết ảnh

    def paint(x1: float, y1: float, x2: float, y2: float) -> None:
        xa, ya, xb, yb = max(0, int(x1)), max(0, int(y1)), min(W, int(round(x2))), min(H, int(round(y2)))
        if xb > xa and yb > ya:
            draw.rectangle([xa, ya, xb - 1, yb - 1], fill=bg)
            painted[ya:yb, xa:xb] = True

    title_box = layout_box("title", image, pad=(0.005, 0.005, 0.005, 0.005)) if title else None
    legend_box = layout_box("legend", image, pad=(0.01, 0.005, 0.005, 0.005)) if legend else None
    for box in (title_box, legend_box):
        if box is not None:
            paint(*box)

    if title and title_box is None:
        title_lines = [t for t in str(title).split("\n") if t.strip()]
        for det in get_vision_registry().run_ocr(image, level="line"):
            in_title_zone = det.center[1] < 0.25 * H or det.center[1] > 0.9 * H
            if not in_title_zone or len(det.text) < 2:
                continue
            score = max(fuzzy_score(det.text, t) for t in title_lines)
            if score >= 80:
                x1, y1, x2, y2 = det.bbox
                paint(x1 - 3, y1 - 3, x2 + 4, y2 + 4)

    if legend and legend_box is None:
        for e in _locate_legend_entries(image, legend):
            parts = [e.text_bbox] + ([e.marker_bbox] if e.marker_bbox else [])
            x1, y1, x2, y2 = union_xyxy(parts)
            paint(x1 - 3, y1 - 3, x2 + 4, y2 + 4)

    share = float(painted.mean()) if painted.size else 0.0
    if share > _CLEAN_MAX_AREA:
        print(f"clean_chart_image: vùng cần xóa chiếm {100 * share:.0f}% ảnh (quá {100 * _CLEAN_MAX_AREA:.0f}%), "
              "nhiều khả năng xóa nhầm biểu đồ nên đã giữ nguyên ảnh gốc.")
        return image.copy()
    return cleaned


# =============================================================================
# 4. segment_and_mark
# =============================================================================
def _color_segments(arr: np.ndarray, bg: tuple[int, int, int], min_area: int) -> list[dict[str, Any]]:
    """Phân đoạn theo màu (không dùng mô hình): mỗi màu lượng tử hóa -> các thành phần liên thông.

    Args:
        arr: Ảnh RGB dạng mảng.
        bg: Màu nền.
        min_area: Diện tích tối thiểu của một đoạn.

    Returns:
        Danh sách mask kiểu SAM.
    """
    fg = color_distance(arr, bg) > 30
    quant = (arr // 16).astype(np.int32)
    keys = quant[..., 0] * 256 + quant[..., 1] * 16 + quant[..., 2]
    fg_keys, counts = np.unique(keys[fg], return_counts=True)
    order = np.argsort(-counts)
    kernel = np.ones((3, 3), np.uint8)
    masks: list[dict[str, Any]] = []
    for k in fg_keys[order][:48]:
        m = (keys == k) & fg
        if m.sum() < min_area:
            continue
        m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, kernel).astype(bool)
        for comp in connected_components(m, min_area=min_area):
            masks.append(
                {
                    "segmentation": comp.mask,
                    "area": comp.area,
                    "bbox": list(comp.bbox),
                    "predicted_iou": 1.0,
                    "stability_score": 1.0,
                }
            )
    return masks


def _downsample(mask: np.ndarray, stride: int) -> np.ndarray:
    """Lấy mẫu thưa mặt nạ để tính IoU nhanh.

    Args:
        mask: Mặt nạ bool.
        stride: Bước lấy mẫu.

    Returns:
        Mặt nạ đã thu nhỏ.
    """
    return mask[::stride, ::stride]


def _boxes_overlap(a: list[int], b: list[int]) -> bool:
    """Kiểm tra hai hộp (x, y, w, h) có giao nhau không.

    Args:
        a: Hộp thứ nhất.
        b: Hộp thứ hai.

    Returns:
        True nếu giao nhau.
    """
    return not (a[0] + a[2] <= b[0] or b[0] + b[2] <= a[0] or a[1] + a[3] <= b[1] or b[1] + b[3] <= a[1])


def filter_masks(
    masks: list[dict[str, Any]],
    arr: np.ndarray,
    min_area: int,
    iou_thresh_unique: float,
    iou_thresh_composite: float,
    white_ratio_thresh: float,
    remove_background_color: bool,
) -> list[dict[str, Any]]:
    """Lọc mặt nạ nhiều bước như paper: nhỏ, nền, quá lớn, trùng lặp, tổng hợp.

    Args:
        masks: Mặt nạ kiểu SAM.
        arr: Ảnh RGB dạng mảng.
        min_area: Diện tích tối thiểu.
        iou_thresh_unique: IoU trên ngưỡng này coi là trùng (giữ mask điểm cao hơn).
        iou_thresh_composite: Mask lớn bị bỏ nếu IoU với hợp các mask con nó chứa vượt ngưỡng.
        white_ratio_thresh: Bỏ mask có tỉ lệ pixel nền/trắng vượt ngưỡng.
        remove_background_color: True thì gỡ pixel màu nền khỏi từng mask trước khi lọc.

    Returns:
        Danh sách mask đã lọc (chưa gán nhãn).
    """
    h, w = arr.shape[:2]
    total = h * w
    bg = estimate_background_color(arr)
    bg_like = (color_distance(arr, bg) < 25) | np.all(arr > 240, axis=-1)
    stride = max(1, int(np.sqrt(total / 250_000)))

    stage: list[dict[str, Any]] = []
    for m in masks:
        seg = m["segmentation"]
        if remove_background_color:
            seg = seg & ~bg_like
            m = {**m, "segmentation": seg, "area": int(seg.sum())}
            ys, xs = np.nonzero(seg)
            if len(xs) == 0:
                continue
            m["bbox"] = [int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)]
        if m["area"] < min_area or m["area"] > 0.6 * total:
            continue
        if float(bg_like[seg].mean()) > white_ratio_thresh:
            continue
        stage.append(m)

    # Loại trùng lặp: giữ mask có điểm (predicted_iou * stability_score) cao hơn
    stage.sort(key=lambda m: m.get("predicted_iou", 1.0) * m.get("stability_score", 1.0), reverse=True)
    unique: list[dict[str, Any]] = []
    small_cache: dict[int, np.ndarray] = {}
    for m in stage:
        ms = _downsample(m["segmentation"], stride)
        dup = False
        for u in unique:
            if not _boxes_overlap(m["bbox"], u["bbox"]):
                continue
            us = small_cache[id(u)]
            inter = np.logical_and(ms, us).sum()
            union = np.logical_or(ms, us).sum()
            if union and inter / union > iou_thresh_unique:
                dup = True
                break
        if not dup:
            unique.append(m)
            small_cache[id(m)] = ms

    # Loại mask tổng hợp: mask lớn gần trùng với hợp các mask nhỏ hơn nằm bên trong nó
    unique.sort(key=lambda m: m["area"], reverse=True)
    keep: list[dict[str, Any]] = []
    for i, big in enumerate(unique):
        bs = small_cache[id(big)]
        children = []
        for small in unique[i + 1:]:
            if not _boxes_overlap(big["bbox"], small["bbox"]):
                continue
            ss = small_cache[id(small)]
            if ss.sum() and np.logical_and(bs, ss).sum() / ss.sum() > 0.9:
                children.append(ss)
        if len(children) >= 2:
            union_children = np.logical_or.reduce(children)
            inter = np.logical_and(bs, union_children).sum()
            union = np.logical_or(bs, union_children).sum()
            if union and inter / union > iou_thresh_composite:
                continue
        keep.append(big)
    return keep


def _label_point(mask: np.ndarray, centroid: tuple[float, float]) -> tuple[int, int]:
    """Chọn điểm đặt số nhãn nằm trong mask (tâm nếu tâm thuộc mask, ngược lại điểm gần tâm nhất).

    Args:
        mask: Mặt nạ bool.
        centroid: Tâm hình học (cx, cy).

    Returns:
        Tọa độ (x, y).
    """
    cx, cy = int(round(centroid[0])), int(round(centroid[1]))
    h, w = mask.shape
    if 0 <= cy < h and 0 <= cx < w and mask[cy, cx]:
        return cx, cy
    ys, xs = np.nonzero(mask)
    k = int(np.argmin((xs - cx) ** 2 + (ys - cy) ** 2))
    return int(xs[k]), int(ys[k])


class MaskInfo(dict):
    """Một mask của `segment_and_mark`: dict bình thường, nhưng in ra gọn.

    `print(masks)` của agent đi thẳng vào observation; in nguyên mảng `segmentation` vừa tốn token vừa đẩy màu/vị
    trí của các mask sau ra ngoài giới hạn `max_stdout_chars`.
    """

    _ORDER = ("label", "rgb", "bbox", "area", "centroid")
    _HIDDEN = ("predicted_iou", "stability_score")
    # So theo đối tượng: so từng khóa sẽ vỡ ở mảng numpy, làm `masks.index(m)` / `m in masks` của agent báo lỗi
    __eq__ = object.__eq__
    __ne__ = object.__ne__

    def __repr__(self) -> str:
        """Các khóa hữu ích trước, mảng chỉ ghi kích thước."""
        parts = []
        for key in [k for k in self._ORDER if k in self] + [k for k in self if k not in self._ORDER + self._HIDDEN]:
            value = self[key]
            if isinstance(value, np.ndarray):
                text = f"<array {'x'.join(map(str, value.shape))}>"
            elif key == "centroid":
                text = "(" + ", ".join(f"{v:.0f}" for v in value) + ")"
            else:
                text = repr(value)
            parts.append(f"{key!r}: {text}")
        return "{" + ", ".join(parts) + "}"


class LabeledImage(Image.Image):
    """Ảnh đánh số của `segment_and_mark`: ảnh PIL bình thường, nhưng lặp/lấy chỉ số thì báo đúng thứ tự trả về.

    Model hay viết `masks, labeled_image = segment_and_mark(...)`; lỗi mặc định "'Image' object is not iterable" không
    nói nguyên nhân nên nó lặp lại nhiều bước.
    """

    _HINT = ("đây là ảnh đã đánh số, không phải danh sách mask. segment_and_mark trả về theo thứ tự "
             "(labeled_image, masks): viết `labeled_image, masks = segment_and_mark(...)`.")

    def __bool__(self) -> bool:
        return True

    def __iter__(self):
        raise TypeError(self._HINT)

    def __len__(self) -> int:
        raise TypeError(self._HINT)

    def __getitem__(self, key: Any):
        raise TypeError(self._HINT)


@chart_tool("universal")
def segment_and_mark(
    image: Image.Image,
    segmentation_model: str = "SAM",
    min_area: int = 5000,
    iou_thresh_unique: float = 0.90,
    iou_thresh_composite: float = 0.98,
    white_ratio_thresh: float = 0.95,
    remove_background_color: bool = False,
) -> tuple[Image.Image, list[dict[str, Any]]]:
    """Phân đoạn ảnh biểu đồ, lọc mask (nhỏ, trùng, tổng hợp, nền) rồi vẽ viền + số nhãn lên ảnh.

    Args:
        image: Ảnh biểu đồ (nên là ảnh đã clean_chart_image).
        segmentation_model: "SAM" (Segment Anything, mặc định) hoặc "color" (phân đoạn theo màu,
            nhanh, hợp ảnh màu phẳng). Tự chuyển sang "color" nếu không có trọng số SAM.
        min_area: Diện tích tối thiểu của mask (pixel). Được giới hạn trên bởi 0,2% diện tích ảnh
            để không bỏ sót phần tử ở ảnh nhỏ.
        iou_thresh_unique: Ngưỡng IoU để loại mask trùng lặp.
        iou_thresh_composite: Ngưỡng IoU để loại mask tổng hợp (hợp của nhiều mask nhỏ).
        white_ratio_thresh: Bỏ mask có tỉ lệ pixel nền vượt ngưỡng.
        remove_background_color: True thì gỡ pixel màu nền khỏi mask.

    Returns:
        Cặp (labeled_image, cleaned_masks): ảnh có viền + số nhãn 1..N, và danh sách mask đã lọc
        (mỗi mask là dict: segmentation, area, bbox [x, y, w, h], label, rgb).
    """
    image = ensure_pil(image)
    arr = to_rgb_array(image)
    h, w = arr.shape[:2]
    eff_min_area = int(min(min_area, max(50, 0.002 * h * w)))
    reg = get_vision_registry()
    backend = segmentation_model.lower()
    note = ""
    if backend == "sam" and not reg.sam_available():
        backend = "color"
        note = " (SAM unavailable -> color segmentation)"
    if backend == "sam":
        raw = reg.generate_sam_masks(image, min_area=eff_min_area)
    elif backend == "color":
        raw = _color_segments(arr, estimate_background_color(arr), eff_min_area)
    else:
        raise ValueError(f"segmentation_model không hỗ trợ: {segmentation_model!r} (chọn 'SAM' hoặc 'color').")

    masks = filter_masks(
        raw, arr, eff_min_area, iou_thresh_unique, iou_thresh_composite, white_ratio_thresh, remove_background_color
    )
    bg = estimate_background_color(arr)
    for m in masks:
        ys, xs = np.nonzero(m["segmentation"])
        m["centroid"] = (float(xs.mean()), float(ys.mean()))
        m["rgb"] = dominant_color(arr[m["segmentation"]], exclude=[bg]) or (0, 0, 0)
    order = _sort_reading_order([(m["bbox"][0], m["bbox"][1], m["bbox"][0] + m["bbox"][2], m["bbox"][1] + m["bbox"][3]) for m in masks])
    masks = [masks[i] for i in order]

    labeled = image.copy()
    canvas = np.array(labeled)
    palette = [(0, 102, 255), (255, 0, 102), (0, 170, 0), (255, 140, 0), (153, 0, 204), (0, 153, 153)]
    for idx, m in enumerate(masks, start=1):
        m["label"] = idx
        contours, _ = cv2.findContours(m["segmentation"].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(canvas, contours, -1, palette[idx % len(palette)], 2)
    labeled = Image.fromarray(canvas)
    draw = ImageDraw.Draw(labeled)
    font_size = int(max(14, min(w, h) / 40))
    for m in masks:
        x, y = _label_point(m["segmentation"], m["centroid"])
        draw_label(draw, (x - font_size / 3, y - font_size / 2), str(m["label"]), size=font_size)
    if note:
        labeled = add_caption_banner(labeled, f"segment_and_mark: {len(masks)} masks{note}")
    labeled.__class__ = LabeledImage
    return labeled, [MaskInfo(m) for m in masks]


# =============================================================================
# 5. axis_localizer
# =============================================================================
def _axis_region(w: int, h: int, axis: str, threshold: float) -> tuple[int, int, int, int]:
    """Vùng ảnh cần quét để tìm nhãn mốc của trục.

    Args:
        w: Chiều rộng ảnh.
        h: Chiều cao ảnh.
        axis: "x" | "y" | "right_y".
        threshold: Tỉ lệ ảnh cần quét.

    Returns:
        Hộp (x_min, y_min, x_max, y_max).

    Raises:
        ValueError: Nếu `axis` không hợp lệ.
    """
    t = float(np.clip(threshold, 0.05, 0.6))
    if axis == "y":
        return 0, 0, max(1, int(w * t)), h
    if axis == "right_y":
        return min(w - 1, int(w * (1 - t))), 0, w, h
    if axis == "x":
        return 0, min(h - 1, int(h * (1 - t))), w, h
    raise ValueError("Tham số axis chỉ nhận 'x', 'y' hoặc 'right_y'.")


def number_lang_hint() -> str | None:
    """Gợi ý dấu phân cách số theo ngôn ngữ OCR đang cấu hình: "vi" thì "50.000" là năm mươi nghìn.

    Returns:
        "vi" nếu OCR có tiếng Việt, ngược lại None (quy ước Anh).
    """
    return "vi" if "vie" in str(getattr(get_vision_registry(), "tesseract_lang", "")) else None


def _numeric_detections(dets: list[OCRDetection], lang_hint: str | None = None) -> list[tuple[float, OCRDetection]]:
    """Đọc các vùng chữ là số; tách vùng chứa nhiều số liền nhau ("2016 2017") theo vị trí ký tự.

    Args:
        dets: Vùng chữ OCR.
        lang_hint: Gợi ý ngôn ngữ cho dấu phân cách số.

    Returns:
        Danh sách (giá trị, vùng chữ con).
    """
    out: list[tuple[float, OCRDetection]] = []
    for det in dets:
        value = parse_tick_value(det.text, lang_hint)
        if value is not None:
            out.append((value, det))
            continue
        tokens = split_numeric_tokens(det.text)
        if len(tokens) < 2:
            continue
        values = [parse_tick_value(t, lang_hint) for t in tokens]
        if any(v is None for v in values):
            continue
        x1, y1, x2, y2 = det.bbox
        total_chars = max(1, len(det.text))
        cursor = 0
        for tok, val in zip(tokens, values):
            start = det.text.find(tok, cursor)
            end = start + len(tok)
            cursor = end
            sx1 = int(x1 + (x2 - x1) * start / total_chars)
            sx2 = int(x1 + (x2 - x1) * end / total_chars)
            out.append((float(val), OCRDetection(tok, (sx1, y1, sx2, y2), det.confidence, det.engine)))
    return out


def _robust_linear_inliers(values: np.ndarray, pixels: np.ndarray) -> np.ndarray:
    """Chọn tập mốc nhất quán với một quan hệ tuyến tính pixel -> giá trị (kiểu RANSAC vét cạn cặp).

    Args:
        values: Giá trị số của các mốc.
        pixels: Vị trí pixel tương ứng.

    Returns:
        Mảng bool đánh dấu mốc inlier.
    """
    n = len(values)
    if n <= 2:
        return np.ones(n, dtype=bool)
    uniq = np.unique(values)
    step = float(np.median(np.diff(uniq))) if len(uniq) > 1 else max(1.0, abs(float(uniq[0])))
    tol = 0.2 * abs(step) if step else 1e-6
    best = np.zeros(n, dtype=bool)
    for i in range(n):
        for j in range(i + 1, n):
            if pixels[i] == pixels[j] or values[i] == values[j]:
                continue
            slope = (values[j] - values[i]) / (pixels[j] - pixels[i])
            intercept = values[i] - slope * pixels[i]
            inl = np.abs(slope * pixels + intercept - values) <= tol
            if inl.sum() > best.sum():
                best = inl
    return best if best.sum() >= 2 else np.ones(n, dtype=bool)


def _axis_once(
    image: Image.Image,
    axis: str,
    threshold: float,
    axis_tickers: list[str] | None,
    engine: str,
) -> tuple[list[float], list[int], tuple[int, int, int, int], list[str], bool]:
    """Một lần thử định vị trục với một ngưỡng vùng quét và một engine OCR.

    Args:
        image: Ảnh biểu đồ.
        axis: "x" | "y" | "right_y".
        threshold: Tỉ lệ vùng quét.
        axis_tickers: Danh sách mốc gợi ý (chuỗi) từ metadata, có thể None.
        engine: Engine OCR.

    Returns:
        Bộ (giá trị, pixel, vùng quét, danh sách chữ OCR thô, khớp metadata). Phần tử cuối là False khi có
        `axis_tickers` mà dưới 2 số OCR nằm trong đó (kết quả là số thô, chỉ dùng khi không còn cách nào khác).
    """
    w, h = image.size
    region = _axis_region(w, h, axis, threshold)
    crop = image.crop(region)
    dets = get_vision_registry().run_ocr(crop, engine=engine, level="word")
    raw_texts = [d.text for d in dets]
    lang_hint = number_lang_hint()
    nums = _numeric_detections(dets, lang_hint)

    matched = True
    if axis_tickers:
        allowed = [v for v in (parse_tick_value(t, lang_hint) for t in axis_tickers) if v is not None]
        if len(allowed) >= 2:
            filtered = [(v, d) for v, d in nums if any(abs(v - a) <= 1e-6 * max(1.0, abs(a)) for a in allowed)]
            # Số ngoài metadata thường là OCR đọc sai ("2.5" thành 2.2): không trộn vào để khớp trục
            if len({v for v, _ in filtered}) >= 2:
                nums = filtered
            else:
                matched = False

    if not nums:
        return [], [], region, raw_texts, matched

    # Giữ cột (trục y) / hàng (trục x) thẳng hàng có nhiều mốc số nhất
    med_h = float(np.median([d.height for _, d in nums]))
    if axis in ("y", "right_y"):
        keyf = (lambda d: d.bbox[2]) if axis == "y" else (lambda d: d.bbox[0])
        tol = max(6.0, 1.5 * med_h)
    else:
        keyf = lambda d: d.center[1]  # noqa: E731
        tol = max(4.0, 0.7 * med_h)
    groups: list[list[tuple[float, OCRDetection]]] = []
    for item in sorted(nums, key=lambda it: keyf(it[1])):
        if groups and abs(keyf(item[1]) - keyf(groups[-1][-1][1])) <= tol:
            groups[-1].append(item)
        else:
            groups.append([item])
    nums = max(groups, key=len)

    ox, oy = region[0], region[1]
    values = np.array([v for v, _ in nums], dtype=float)
    if axis == "x":
        pixels = np.array([d.center[0] + ox for _, d in nums], dtype=float)
    else:
        pixels = np.array([d.center[1] + oy for _, d in nums], dtype=float)

    inl = _robust_linear_inliers(values, pixels)
    values, pixels = values[inl], pixels[inl]
    # Gộp mốc trùng giá trị (lấy trung vị vị trí)
    merged: dict[float, list[float]] = {}
    for v, p in zip(values, pixels):
        merged.setdefault(float(v), []).append(float(p))
    pairs = sorted((v, int(round(np.median(ps)))) for v, ps in merged.items())
    return [p[0] for p in pairs], [p[1] for p in pairs], region, raw_texts, matched


def _complete_ticks(
    values: list[float], pixels: list[int], tickers: list[str], extent: int
) -> tuple[list[float], list[int], list[float]]:
    """Bù các mốc có trong metadata mà OCR không đọc được, bằng đường thẳng khớp qua các mốc đã đọc.

    Chỉ bù khi mọi mốc metadata là số, cách đều nhau (trục tuyến tính) và các mốc đọc được nằm sát đường khớp;
    ngược lại (trục log, trục năm quay vòng "99", "00"...) giữ nguyên kết quả OCR.

    Args:
        values: Giá trị OCR đọc được.
        pixels: Vị trí pixel tương ứng.
        tickers: Mốc trục từ metadata.
        extent: Kích thước ảnh theo hướng trục (H với trục dọc, W với trục ngang).

    Returns:
        Bộ (giá trị, pixel, giá trị được bù) sắp theo giá trị tăng dần.
    """
    lang_hint = number_lang_hint()
    parsed = [parse_tick_value(t, lang_hint) for t in tickers]
    if len(parsed) < 3 or any(v is None for v in parsed) or len(values) < 2:
        return values, pixels, []
    known = sorted(float(v) for v in parsed)
    steps = np.diff(known)
    step = float(np.median(steps))
    if step <= 0 or np.any(np.abs(steps - step) > 0.01 * step):
        return values, pixels, []
    if any(min(abs(v - k) for k in known) > 0.01 * step for v in values):
        return values, pixels, []  # có số đọc được nằm ngoài metadata: không đủ tin để bù
    slope, intercept = np.polyfit(np.array(values, dtype=float), np.array(pixels, dtype=float), 1)
    if np.abs(slope * np.array(values) + intercept - np.array(pixels)).max() > max(3.0, 0.01 * extent):
        return values, pixels, []
    pairs = {float(v): int(p) for v, p in zip(values, pixels)}
    added = []
    for k in known:
        if any(abs(k - v) <= 0.01 * step for v in pairs):
            continue
        pos = int(round(slope * k + intercept))
        if 0 <= pos < extent:
            pairs[k] = pos
            added.append(k)
    ordered = sorted(pairs)
    return ordered, [pairs[v] for v in ordered], added


# Mốc trục y nằm cách mép ảnh không quá tỉ lệ này; mốc trục x thật trải trong vùng vẽ ở giữa
_Y_LABEL_MARGIN = 0.12


def _only_margin_numbers(values: list[float], pixels: list[int], tickers: list[str], width: int) -> bool:
    """Mọi số "trục x" tìm được đều nằm ở hai mép ảnh và không phải mốc x của metadata.

    Trục x ghi ngày/tháng thì dải đáy chỉ còn hai nhãn dưới cùng của trục y, và trả chúng về khiến model suy vị trí sai.
    """
    if any(_Y_LABEL_MARGIN * width <= p <= (1 - _Y_LABEL_MARGIN) * width for p in pixels):
        return False
    known = [parse_tick_value(t, number_lang_hint()) for t in tickers]
    return sum(any(k is not None and abs(v - k) <= 1e-6 * max(1.0, abs(k)) for k in known) for v in values) < 2


@chart_tool("universal")
def axis_localizer(
    image: Image.Image,
    axis: str = "y",
    axis_threshold: float = 0.20,
    axis_tickers: list[str] | None = None,
) -> tuple[list[float], list[int]]:
    """Định vị trục (x, y trái hoặc y phải) bằng cách OCR các mốc số và ánh xạ sang tọa độ pixel.

    Quy trình: quét dải ảnh sát trục -> OCR -> đọc số (hỗ trợ 1,000 / 1.000 / 2,5 / 10% / $5K /
    1.5M) -> giữ các mốc thẳng hàng -> loại mốc không khớp quan hệ tuyến tính. Nếu tìm được ít
    hơn 2 mốc thì tự thử lại với engine OCR dự phòng và dải quét rộng hơn.

    Có mốc trục của metadata (`axis_tickers`, hoặc bố cục ngầm với trục "x"/"y" dạng số) thì chỉ khớp bằng các số OCR
    nằm trong đó, rồi bù những mốc OCR không đọc được (`_complete_ticks`).

    Args:
        image: Ảnh biểu đồ.
        axis: "x" (trục ngang), "y" (trục dọc trái) hoặc "right_y" (trục dọc phải).
        axis_threshold: Tỉ lệ ảnh được quét tính từ cạnh ảnh phía trục (mặc định 0.2).
        axis_tickers: Danh sách mốc trục đọc từ metadata (tùy chọn) để lọc mốc OCR sai và bù mốc thiếu.

    Returns:
        Cặp (axis_values, axis_pixel_positions) sắp theo giá trị tăng dần.

    Raises:
        ValueError: Nếu không tìm đủ 2 mốc số sau các lần thử, hoặc trục x chỉ nhặt được số của trục y hai bên.
    """
    image = ensure_pil(image)
    if axis not in ("x", "y", "right_y"):
        raise ValueError("Tham số axis chỉ nhận 'x', 'y' hoặc 'right_y'.")
    reg = get_vision_registry()
    attempts = [("auto", axis_threshold)]
    if reg.ocr_fallback:
        attempts.append((reg.ocr_fallback, min(0.45, axis_threshold * 1.6)))
    attempts.append(("auto", min(0.45, axis_threshold * 1.6)))

    tickers = list(axis_tickers or [])
    if not tickers and axis in ("x", "y"):
        implicit = list(layout_tickers(axis, image))
        if implicit and all(parse_tick_value(t, number_lang_hint()) is not None for t in implicit):
            tickers = implicit

    seen_texts: list[str] = []
    values: list[float] = []
    pixels: list[int] = []
    region = (0, 0, 0, 0)
    raw_fit = None  # kết quả không khớp metadata, chỉ dùng khi mọi lần thử đều không khớp
    for engine, thr in attempts:
        try:
            found_values, found_pixels, found_region, raw, matched = _axis_once(image, axis, thr, tickers, engine)
        except Exception as exc:  # noqa: BLE001 - lỗi engine OCR, thử lần sau
            seen_texts.append(f"<OCR error: {exc}>")
            continue
        seen_texts.extend(raw)
        if len(found_values) >= 2:
            if matched:
                values, pixels, region = found_values, found_pixels, found_region
                break
            raw_fit = raw_fit or (found_values, found_pixels, found_region)
    added: list[float] = []
    if len(values) >= 2:
        extent = image.width if axis == "x" else image.height
        values, pixels, added = _complete_ticks(values, pixels, tickers, extent)
    elif raw_fit is not None:
        values, pixels, region = raw_fit
        print(f"axis_localizer: các số OCR đọc được {values} không khớp mốc trục của metadata {tickers}; "
              "kiểm lại trên ảnh trước khi dùng.")
    if len(values) < 2:
        raise ValueError(
            f"axis_localizer: chỉ tìm được {len(values)} mốc số trên trục '{axis}'. "
            f"OCR đọc được: {seen_texts[:25]}. Hãy thử axis_threshold lớn hơn, truyền axis_tickers, "
            "hoặc dùng trục khác."
        )

    if axis == "x" and _only_margin_numbers(values, pixels, tickers, image.width):
        raise ValueError(
            f"axis_localizer: trục x không có mốc số; các số đọc được {values} tại pixel {pixels} là mốc của trục y ở hai "
            "mép ảnh. Trục x ghi chữ/thời gian thì định vị bằng ticker_label (get_bar, get_edgepoints)."
        )

    vis = image.copy()
    draw = ImageDraw.Draw(vis)
    draw.rectangle(list(region), outline=(0, 160, 255), width=2)
    font = get_font(max(12, int(min(image.size) / 50)))
    for v, p in zip(values, pixels):
        color = (150, 0, 200) if v in added else (255, 0, 0)  # tím: mốc bù từ metadata
        if axis == "x":
            draw.line([(p, region[1]), (p, region[3])], fill=color, width=2)
            draw.text((p + 3, region[1] + 2), f"{v:g}", fill=color, font=font)
        else:
            draw.line([(region[0], p), (region[2], p)], fill=color, width=2)
            draw.text((region[0] + 2, p - 14), f"{v:g}", fill=color, font=font)
    note = f"\npurple = tick not read by OCR, placed from metadata: {added}" if added else ""
    emit_visual(add_caption_banner(vis, f"axis_localizer('{axis}'): values={values} pixels={pixels}{note}", 13),
                f"axis_localizer {axis}")
    return values, pixels


# =============================================================================
# 6. interpolate_pixel_to_value
# =============================================================================
@chart_tool("universal")
def interpolate_pixel_to_value(
    pixel: float,
    axis_values: list[float],
    axis_pixel_positions: list[int],
) -> float:
    """Nội suy tuyến tính một tọa độ pixel sang giá trị trên trục.

    Dùng hồi quy tuyến tính bậc nhất trên tất cả các mốc (bền với một mốc OCR lệch nhẹ).

    Args:
        pixel: Tọa độ pixel cần quy đổi (y với trục dọc, x với trục ngang).
        axis_values: Giá trị các mốc trục, ví dụ [0, 200, 400, 600]; nhận cả chuỗi nhãn như "20%".
        axis_pixel_positions: Tọa độ pixel tương ứng, ví dụ [950, 850, 750, 650].

    Returns:
        Giá trị nội suy.

    Raises:
        ValueError: Nếu có ít hơn 2 mốc, hai danh sách không cùng độ dài, hoặc có mốc không đọc được thành số.
    """
    if len(axis_values) < 2 or len(axis_values) != len(axis_pixel_positions):
        raise ValueError("Cần ít nhất 2 cặp (giá trị trục, tọa độ pixel) khớp nhau để nội suy.")
    lang_hint = number_lang_hint()
    parsed = [parse_tick_value(v, lang_hint) if isinstance(v, str) else v for v in axis_values]
    if any(v is None for v in parsed):
        raise ValueError(f"Mốc trục không đọc được thành số: {axis_values}")
    px = np.array(axis_pixel_positions, dtype=float)
    vals = np.array(parsed, dtype=float)
    if np.ptp(px) == 0:
        raise ValueError("Các mốc trục có cùng tọa độ pixel, không nội suy được.")
    slope, intercept = np.polyfit(px, vals, 1)
    return float(slope * float(pixel) + intercept)


def value_to_pixel(value: float, axis_values: list[float], axis_pixel_positions: list[int]) -> float:
    """Phép ngược của `interpolate_pixel_to_value`: quy đổi giá trị trục sang tọa độ pixel.

    Không phải công cụ của agent; dùng nội bộ để định vị mốc không có nhãn chữ.

    Args:
        value: Giá trị trên trục.
        axis_values: Giá trị các mốc.
        axis_pixel_positions: Tọa độ pixel tương ứng.

    Returns:
        Tọa độ pixel.
    """
    vals = np.array(axis_values, dtype=float)
    px = np.array(axis_pixel_positions, dtype=float)
    slope, intercept = np.polyfit(vals, px, 1)
    return float(slope * float(value) + intercept)


# =============================================================================
# 7. arithmetic
# =============================================================================
_OP_ALIASES = {
    "add": "add", "sum": "add", "plus": "add", "+": "add",
    "subtract": "subtract", "sub": "subtract", "minus": "subtract", "difference": "subtract", "-": "subtract",
    "multiply": "multiply", "mul": "multiply", "times": "multiply", "*": "multiply",
    "divide": "divide", "div": "divide", "/": "divide",
    "percentage": "percentage", "percent": "percentage", "%": "percentage",
    "ratio": "ratio",
    "percentage_change": "percentage_change", "pct_change": "percentage_change", "growth": "percentage_change",
    "average": "average", "mean": "average",
}


@chart_tool("universal")
def arithmetic(a: float, b: float, operation: str = "percentage") -> float:
    """Thực hiện phép tính số học giữa hai số (tránh lỗi tính nhẩm của LLM).

    Args:
        a: Toán hạng thứ nhất.
        b: Toán hạng thứ hai.
        operation: "add", "subtract", "multiply", "divide", "percentage" (a/b*100), "ratio" (a/b),
            "percentage_change" ((a-b)/b*100), "average" ((a+b)/2). Chấp nhận một số bí danh
            (sum, difference, mean...).

    Returns:
        Kết quả phép tính.

    Raises:
        ValueError: Nếu phép toán không hỗ trợ hoặc chia cho 0.
    """
    op = _OP_ALIASES.get(str(operation).lower().strip())
    a, b = float(a), float(b)
    if op is None:
        raise ValueError(f"Phép toán không hỗ trợ: '{operation}'. Chọn trong {sorted(set(_OP_ALIASES.values()))}.")
    if op == "add":
        return a + b
    if op == "subtract":
        return a - b
    if op == "multiply":
        return a * b
    if op == "average":
        return (a + b) / 2.0
    if b == 0:
        raise ValueError(f"Mẫu số bằng 0 trong phép '{op}'.")
    if op == "divide" or op == "ratio":
        return a / b
    if op == "percentage":
        return a / b * 100.0
    return (a - b) / b * 100.0  # percentage_change
