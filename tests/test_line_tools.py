"""Test cho các sửa lỗi của tool biểu đồ đường: dò đường liền mạch, màu marker chú giải, bù mốc trục.

Không nạp model nào: ảnh tổng hợp, OCR thay bằng registry giả.
"""

from __future__ import annotations

import contextlib
import copy
import io

from PIL import Image, ImageDraw

from src.tools import models_loader
from src.tools.chart_specific_tools import get_edgepoints
from src.tools.layout import use_chart_layout
from src.tools.models_loader import OCRDetection
from src.tools.text_utils import parse_tick_value
from src.tools.universal_tools import annotate_legend, axis_localizer, get_marker_rgb

WHITE, BLUE, ORANGE, RED, GREY = (255, 255, 255), (31, 119, 180), (255, 127, 14), (214, 39, 40), (165, 165, 165)
SLATE = (68, 84, 106)


class _OCR:
    """Registry giả: trả danh sách hộp chữ cố định (hoặc theo hàm của ảnh)."""

    ocr_fallback = None
    tesseract_lang = "vie+eng"

    def __init__(self, detections=()):
        self.detections = detections

    def sam_available(self) -> bool:
        return False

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


def _canvas(size=(800, 500)) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    img = Image.new("RGB", size, WHITE)
    return img, ImageDraw.Draw(img)


def _near(a: float, b: float, tol: float = 4) -> bool:
    return abs(a - b) <= tol


def test_line_without_label_returns_points_and_extremes() -> None:
    """Không có ticker_label: các điểm dọc đường, gồm đầu, cuối, cao nhất, thấp nhất; đường khác màu cắt qua vô hại."""
    img, draw = _canvas()
    draw.line([(50, 300), (250, 100), (450, 420), (750, 200)], fill=BLUE, width=5)
    draw.line([(50, 100), (750, 400)], fill=ORANGE, width=5)
    points = get_edgepoints(img, rgb_of_interest=BLUE, lineplot_get_dot=True)
    assert 10 <= len(points) <= 40 and points == sorted(points)
    assert _near(points.keys["CAO NHẤT"][1], 100) and _near(points.keys["THẤP NHẤT"][1], 420)
    assert _near(points.keys["đầu"][0], 50) and _near(points.keys["cuối"][0], 750)
    assert all(isinstance(p, tuple) for p in points)
    shown = repr(copy.deepcopy(points))
    assert "CAO NHẤT" in shown and "PIXEL" in shown


def test_line_is_bridged_where_another_colour_covers_it() -> None:
    """Đoạn dốc bị đường khác vẽ đè thì vẫn lấy được đáy nằm sau đoạn đó."""
    img, draw = _canvas()
    path = [(50, 200), (390, 200), (450, 440), (510, 200), (750, 220)]
    draw.line(path, fill=RED, width=5)
    draw.line([(390, 200), (420, 320)], fill=BLUE, width=9)  # che một khúc của đoạn lao dốc
    points = get_edgepoints(img, rgb_of_interest=RED, lineplot_get_dot=True)
    assert _near(points.keys["THẤP NHẤT"][1], 440, 6) and _near(points.keys["cuối"][0], 750)


def test_legend_box_and_same_colour_text_are_not_data() -> None:
    """Ô chú giải trong legend_bbox và tên chuỗi ghi sau đầu mút đường không thành điểm dữ liệu."""
    img, draw = _canvas()
    draw.line([(50, 250), (600, 250)], fill=BLUE, width=4)
    draw.rectangle([300, 460, 360, 466], fill=BLUE)                    # ô chú giải
    for i in range(6):                                                  # "chữ": các vòng nhỏ cùng chân dòng
        x = 630 + i * 16
        draw.rectangle([x, 222, x + 9, 236], outline=BLUE, width=2)
    with use_chart_layout({"legend_bbox": [300, 880, 600, 960]}, img):
        points = get_edgepoints(img, rgb_of_interest=BLUE, lineplot_get_dot=True)
    assert _near(points.keys["cuối"][0], 600) and _near(points.keys["CAO NHẤT"][1], 250)
    assert _near(points.keys["THẤP NHẤT"][1], 250) and "CHÚ Ý" not in repr(points)


def test_hollow_marker_reads_its_centre() -> None:
    img, draw = _canvas()
    draw.line([(50, 300), (400, 200), (750, 300)], fill=BLUE, width=6)
    draw.ellipse([386, 186, 414, 214], fill=WHITE, outline=BLUE, width=6)
    with _label_at(400):
        point = get_edgepoints(img, rgb_of_interest=BLUE, ticker_label="x", lineplot_get_dot=True)
    assert len(point) == 1 and _near(point[0][1], 200)


def test_small_hollow_marker_on_steep_line_reads_its_centre() -> None:
    img, draw = _canvas()
    draw.line([(200, 340), (400, 200), (600, 300)], fill=BLUE, width=7)
    draw.ellipse([391, 191, 409, 209], fill=WHITE, outline=BLUE, width=3)
    with _label_at(400):
        point = get_edgepoints(img, rgb_of_interest=BLUE, ticker_label="x", lineplot_get_dot=True)
    assert _near(point[0][1], 200, 2)


def test_sharp_peak_is_read_at_its_tip_not_mid_slope() -> None:
    img, draw = _canvas()
    draw.line([(100, 400), (385, 400), (400, 100), (415, 400), (700, 400)], fill=BLUE, width=6, joint="curve")
    with _label_at(400):
        point = get_edgepoints(img, rgb_of_interest=BLUE, ticker_label="x", lineplot_get_dot=True)
    assert _near(point[0][1], 100, 12)


def test_scattered_dots_are_not_traced_as_a_line() -> None:
    img, draw = _canvas()
    for x, y in ((100, 100), (250, 300), (400, 150), (550, 350), (700, 200)):
        draw.ellipse([x - 6, y - 6, x + 6, y + 6], fill=RED)
    points = get_edgepoints(img, rgb_of_interest=RED, lineplot_get_dot=True)
    assert len(points) == 5 and not getattr(points, "keys", None)


@contextlib.contextmanager
def _label_at(x: int):
    from unittest import mock

    with mock.patch("src.tools.chart_specific_tools._locate_ticker", return_value=(x, None, "test")):
        yield


def _ticks(values: dict[str, int]):
    return lambda image: [(text, (10, p - 8, 60, p + 8)) for text, p in values.items()]


def test_axis_completes_ticks_from_metadata_and_drops_misreads() -> None:
    img = Image.new("RGB", (600, 600), WHITE)
    meta = {"y_axis_tickers": ["1", "1.5", "2", "2.5", "3", "3.5"]}
    read = {"1.5": 400, "2.2": 300, "3.5": 0 + 100}
    with _registry(_OCR(_ticks(read))), use_chart_layout(meta, img):
        values, pixels = axis_localizer(img, axis="y")
    assert values == [1.0, 1.5, 2.0, 2.5, 3.0, 3.5]
    assert pixels == [475, 400, 325, 250, 175, 100]


def test_axis_does_not_complete_uneven_ticks() -> None:
    img = Image.new("RGB", (600, 600), WHITE)
    with _registry(_OCR(_ticks({"1": 500, "100": 100}))):
        values, _ = axis_localizer(img, axis="y", axis_tickers=["1", "10", "100"])
    assert values == [1.0, 100.0]


def test_axis_falls_back_to_raw_numbers_with_warning() -> None:
    """Metadata không khớp số nào trên ảnh: vẫn trả số OCR đọc được nhưng phải cảnh báo."""
    img = Image.new("RGB", (600, 600), WHITE)
    out = io.StringIO()
    with _registry(_OCR(_ticks({"20": 400, "40": 300}))), contextlib.redirect_stdout(out):
        values, _ = axis_localizer(img, axis="y", axis_tickers=["1", "2", "3"])
    assert values == [20.0, 40.0] and "không khớp" in out.getvalue()


def test_percent_with_three_decimals_stays_decimal_in_vietnamese() -> None:
    assert parse_tick_value("2.500%", "vi") == 2.5
    assert parse_tick_value("50.000", "vi") == 50000


def _legend_rgb(img: Image.Image, detections, term: str, legend: list[str]):
    with _registry(_OCR(detections)):
        crop, _, mapping = annotate_legend(img, legend=legend)
        return get_marker_rgb(crop, mapping, text_of_interest=term)


def _word(draw: ImageDraw.ImageDraw, x: int, y: int, colour, letters: int = 4) -> tuple[int, int, int, int]:
    for i in range(letters):
        draw.rectangle([x + i * 14, y, x + i * 14 + 9, y + 18], outline=colour, width=2)
    return x, y, x + letters * 14 - 5, y + 19


def _close(a, b) -> bool:
    return max(abs(p - q) for p, q in zip(a, b)) <= 12


def test_grey_line_marker_beats_letter_of_slate_text() -> None:
    """Marker xám (kể cả đường có vòng tròn rỗng) thắng nét chữ xanh đen của chính tên chuỗi."""
    for ring in (False, True):
        img, draw = _canvas((600, 120))
        draw.line([(100, 60), (170, 60)], fill=GREY, width=6)
        if ring:
            draw.ellipse([125, 50, 145, 70], fill=WHITE, outline=GREY, width=4)
        box = _word(draw, 185, 51, SLATE)
        assert _close(_legend_rgb(img, [("VNMID", box)], "VNMID", ["VNMID"]), GREY)


def test_direct_label_uses_its_text_colour() -> None:
    """Tên ghi cạnh đường: đầu mút đường bên cạnh ở xa hơn một chiều cao chữ không phải ô màu."""
    img, draw = _canvas((600, 120))
    draw.ellipse([130, 52, 142, 64], fill=(12, 132, 68))
    box = _word(draw, 190, 50, (4, 156, 220))
    assert _close(_legend_rgb(img, [("Y tế", box)], "Y tế", ["Y tế"]), (4, 156, 220))


def test_line_legend_without_ocr_is_assigned_by_order() -> None:
    img, draw = _canvas((800, 500))
    for i, colour in enumerate((BLUE, ORANGE, RED)):
        x = 100 + i * 220
        draw.line([(x, 465), (x + 50, 465)], fill=colour, width=5)
        _word(draw, x + 65, 456, SLATE)
    with use_chart_layout({"legend_bbox": [100, 880, 850, 980]}, img), contextlib.redirect_stdout(io.StringIO()):
        assert _close(_legend_rgb(img, [], "Nhì", ["Nhất", "Nhì", "Ba"]), ORANGE)
