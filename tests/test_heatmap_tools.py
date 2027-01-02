"""Test cho get_heatmap_cells: tìm lưới, đọc thang màu, không có thang màu, nhãn lệch, định tuyến và ICL.

Không nạp model nào: ảnh tổng hợp, OCR thay bằng registry giả.
"""

from __future__ import annotations

import contextlib

import numpy as np
from PIL import Image, ImageDraw

from src.agent.orchestrator import ChartOrchestrator
from src.prompts.chart_types import render_chart_type_guide
from src.prompts.icl_examples import retrieve_icl_example
from src.tools import models_loader
from src.tools.chart_specific_tools import get_heatmap_cells
from src.tools.heatmap import match_to_bar
from src.tools.layout import use_chart_layout
from src.tools.models_loader import OCRDetection

WHITE, BLACK = (255, 255, 255), (0, 0, 0)
ROWS, COLS = ["A", "B", "C", "D"], ["Q1", "Q2", "Q3"]
# giá trị 0-100; hai ô kề nhau cùng giá trị để kiểm việc không gộp ô
VALUES = [[10, 10, 90], [40, 70, 20], [100, 0, 55], [30, 80, 65]]


class _OCR:
    """Registry giả: trả danh sách hộp chữ theo hàm của ảnh cắt."""

    tesseract_lang = "vie+eng"

    def __init__(self, detections=()):
        self.detections = detections

    def run_ocr(self, image, engine="auto", level="line", min_confidence=0.3):
        found = self.detections(image) if callable(self.detections) else self.detections
        return [OCRDetection(text, box, 0.9, "fake") for text, box in found]


@contextlib.contextmanager
def _registry(ocr: _OCR):
    original = models_loader._GLOBAL_REGISTRY
    models_loader._GLOBAL_REGISTRY = ocr
    try:
        yield
    finally:
        models_loader._GLOBAL_REGISTRY = original


def _mix(t: float, low: tuple, mid: tuple, high: tuple) -> tuple[int, int, int]:
    """Thang phân kỳ: 0 -> low, 0.5 -> mid, 1 -> high."""
    a, b, k = (low, mid, t * 2) if t < 0.5 else (mid, high, t * 2 - 1)
    return tuple(int(round(x + (y - x) * k)) for x, y in zip(a, b))


def test_thang_chia_bac_doc_o_giua_bac_ke_ca_bac_dinh_mui_ten():
    # 4 bậc cao 20 px, bậc dưới cùng dính mũi tên (cùng màu) dài thêm 30 px rồi đến nền trắng
    bands = [(200, 40, 40), (230, 140, 140), (140, 150, 230), (40, 70, 200)]
    strip = np.array([c for c in bands for _ in range(20)] + [bands[-1]] * 30 + [WHITE] * 10, dtype=float)
    ys = np.arange(100, 100 + len(strip))

    pos, dist = match_to_bar(np.array([bands], dtype=float), ys, strip)

    assert np.allclose(pos[0], [109.5, 129.5, 149.5, 169.5], atol=1.0), pos
    assert float(dist.max()) == 0.0


def _color(value: float) -> tuple[int, int, int]:
    return _mix(value / 100, (40, 70, 200), (250, 250, 250), (200, 40, 40))  # xanh - trắng - đỏ


def _heatmap(gap: int = 0, bar: bool = True, header: bool = False, printed: bool = False,
             ticks: bool = True) -> Image.Image:
    """Heatmap 4 x 3, ô 150 x 80, thang màu dọc 0..100 bên phải (vạch ở 0, 25, 50, 75, 100)."""
    img = Image.new("RGB", (900, 500), WHITE)
    draw = ImageDraw.Draw(img)
    x0, y0, w, h = 150, 80, 150, 80
    if header:
        draw.rectangle([0, y0 - 40, x0 + 3 * w - 1, y0 - 1], fill=(44, 92, 171))
    for r, row in enumerate(VALUES):
        for c, value in enumerate(row):
            draw.rectangle([x0 + c * w, y0 + r * h, x0 + (c + 1) * w - 1 - gap, y0 + (r + 1) * h - 1 - gap],
                           fill=_color(value))
            if printed:  # "chữ số": vài nét mảnh giữa ô
                for dx in (-14, -4, 6, 14):
                    draw.line([(x0 + c * w + w // 2 + dx, y0 + r * h + h // 2 - 9),
                               (x0 + c * w + w // 2 + dx, y0 + r * h + h // 2 + 9)], fill=BLACK, width=2)
    if bar:
        top, bottom = 80, 400
        for y in range(top, bottom):
            draw.line([(660, y), (689, y)], fill=_color(100 * (bottom - 1 - y) / (bottom - 1 - top)))
        if ticks:
            for k in range(5):
                y = round(bottom - 1 - k * (bottom - 1 - top) / 4)
                draw.line([(690, y), (697, y)], fill=BLACK, width=2)
    return img


META = {"x_axis_tickers": COLS, "y_axis_tickers": ROWS, "color_bar_tickers": ["0", "25", "50", "75", "100"]}


def _check_values(table: dict, tol: float = 2.5) -> None:
    assert table["rows"] == ROWS and table["cols"] == COLS and table["source"] == "color_bar"
    for r, row in enumerate(ROWS):
        for c, col in enumerate(COLS):
            assert abs(table["values"][row][col] - VALUES[r][c]) <= tol, (row, col, table["values"][row][col])


def test_values_from_tick_marks_and_metadata() -> None:
    """Lưới liền (ô kề cùng màu), thang phân kỳ: đọc đúng giá trị, không cần OCR."""
    img = _heatmap()
    with _registry(_OCR()), use_chart_layout(META, img):
        vis, table = get_heatmap_cells(img)
    _check_values(table)
    assert vis.size[0] == img.size[0] and "A: " in repr(table) and table["compare_within"] == "all"


def test_white_gaps_header_row_and_printed_numbers() -> None:
    """Khe trắng giữa ô, hàng tiêu đề cột và nét chữ trong ô không làm sai số hàng/cột."""
    for kwargs in ({"gap": 6}, {"header": True}, {"printed": True}, {"printed": True, "gap": 6}):
        img = _heatmap(**kwargs)
        with _registry(_OCR()), use_chart_layout(META, img):
            _, table = get_heatmap_cells(img)
        _check_values(table, tol=3)


def test_ocr_scale_is_used_when_metadata_ticks_do_not_match() -> None:
    """Metadata thiếu mốc: đọc mốc bằng OCR; mốc lạc (mất dấu, đọc nhầm) bị loại."""
    img = _heatmap()

    def words(crop: Image.Image):
        # ảnh cắt bắt đầu ở y = 55; các mốc 100..0 nằm ở y ảnh gốc 80, 160, 240, 319, 399
        return [(text, (5, y - 55 - 6, 25, y - 55 + 6)) for text, y in
                (("100", 80), ("75", 160), ("50", 240), ("7", 319), ("0", 399))]

    with _registry(_OCR(words)), use_chart_layout({"x_axis_tickers": COLS, "y_axis_tickers": ROWS}, img):
        _, table = get_heatmap_cells(img)
    _check_values(table)
    assert "OCR" in table["note"]


def test_unreadable_scale_reports_and_can_fall_back_to_order() -> None:
    """Không đọc được mốc: báo lỗi rõ; có high_color thì trả thứ tự trên thang, ghi rõ không phải giá trị."""
    img = _heatmap(ticks=False)
    with _registry(_OCR()), use_chart_layout({"x_axis_tickers": COLS, "y_axis_tickers": ROWS}, img):
        try:
            get_heatmap_cells(img)
        except ValueError as exc:
            assert "high_color" in str(exc)
        else:
            raise AssertionError("phải báo lỗi khi không đọc được mốc")
        _, table = get_heatmap_cells(img, high_color="red")
    assert table["source"] == "color_bar_position"
    assert table["values"]["C"]["Q1"] > 0.97 and table["values"]["C"]["Q2"] < 0.03


def test_without_color_bar_needs_high_color_and_keeps_order() -> None:
    """Không có thang màu: đòi high_color; thứ tự theo màu đúng chiều với cả hai lựa chọn."""
    img = _heatmap(bar=False)
    with _registry(_OCR()), use_chart_layout(META, img):
        try:
            get_heatmap_cells(img)
        except ValueError as exc:
            assert "high_color" in str(exc) and "rgb(" in str(exc)
        else:
            raise AssertionError("phải đòi high_color")
        _, red = get_heatmap_cells(img, high_color="đỏ")
        _, blue = get_heatmap_cells(img, high_color="blue")
    assert red["source"] == "color_rank" and red["compare_within"] == "column"
    for col, j in zip(COLS, range(3)):
        order = sorted(ROWS, key=lambda r: VALUES[ROWS.index(r)][j])
        got = [red["values"][r][col] for r in order]
        assert got == sorted(got), (col, got)
    assert blue["values"]["C"]["Q1"] < blue["values"]["C"]["Q2"]


def test_label_mismatch_uses_placeholders_and_unknown_label_lists_choices() -> None:
    """Số nhãn lệch số ô thì đặt tên tạm; gọi nhãn không có thì lỗi liệt kê nhãn."""
    img = _heatmap()
    with _registry(_OCR()), use_chart_layout(dict(META, y_axis_tickers=["A", "B"]), img):
        _, table = get_heatmap_cells(img)
        _, named = get_heatmap_cells(img, row_labels=ROWS)
    assert table["rows"] == ["row0", "row1", "row2", "row3"] and "row_labels" in table["note"]
    assert named["rows"] == ROWS
    try:
        table["values"]["A"]
    except KeyError as exc:
        assert "row0" in str(exc)
    else:
        raise AssertionError("phải báo KeyError")


def test_no_grid_raises() -> None:
    """Ảnh không có lưới ô thì báo lỗi thay vì trả bảng bịa."""
    img = Image.new("RGB", (400, 300), WHITE)
    with _registry(_OCR()):
        try:
            get_heatmap_cells(img)
        except ValueError as exc:
            assert "lưới" in str(exc)
        else:
            raise AssertionError("phải báo lỗi")


def test_heatmap_routing_flag_and_prompts() -> None:
    """Cờ heatmap_always_agent chỉ đổi heatmap không chú thích; ICL và hướng dẫn nhắc đúng tool."""
    heat = {"chart_family": "heatmap", "annotation_type": "unannotated"}
    assert not ChartOrchestrator.route(heat, "qualitative").use_agent
    assert ChartOrchestrator.route(heat, "qualitative", heatmap_always_agent=True).use_agent
    assert not ChartOrchestrator.route(dict(heat, annotation_type="annotated"), "numeric",
                                       heatmap_always_agent=True).use_agent
    assert not ChartOrchestrator.route(dict(heat, chart_family="bar"), "qualitative",
                                       heatmap_always_agent=True).use_agent
    for lang in ("vi", "en"):
        assert "get_heatmap_cells" in retrieve_icl_example("heatmap", lang)
        guide = render_chart_type_guide("heatmap", lang)
        assert "get_heatmap_cells" in guide and "get_marker_rgb" not in guide
