"""Test cho các sửa lỗi của tool biểu đồ cột: OCR trên nhiều GPU, số kiểu Việt, chọn cột, nhãn trục nghiêng.

Không nạp model nào: ảnh tổng hợp, OCR thay bằng registry giả.
"""

from __future__ import annotations

import contextlib
import sys
import types
from unittest import mock

import numpy as np
from PIL import Image, ImageDraw

from src.tools import models_loader
from src.tools.chart_specific_tools import (
    _MONTH_RE,
    _Candidate,
    _grid_position,
    _locate_ticker,
    _month_index,
    _unrotate,
    compute_bar_height,
    get_bar,
)
from src.tools.image_utils import color_mask
from src.tools.layout import use_chart_layout
from src.tools.models_loader import OCRDetection, VisionModelsRegistry
from src.tools.text_utils import parse_tick_value
from src.tools.universal_tools import MaskInfo, axis_localizer, interpolate_pixel_to_value

WHITE, BLUE, GREEN, RED = (255, 255, 255), (31, 119, 180), (0, 176, 80), (255, 0, 0)


class _OCR:
    """Registry giả: trả danh sách hộp chữ cố định (hoặc theo hàm của ảnh)."""

    ocr_fallback = None

    def __init__(self, detections=(), lang: str = "vie+eng"):
        self.detections, self.tesseract_lang = detections, lang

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


def _image(size, *rects) -> Image.Image:
    img = Image.new("RGB", size, WHITE)
    draw = ImageDraw.Draw(img)
    for (x, y, w, h), color in rects:
        draw.rectangle([x, y, x + w - 1, y + h - 1], fill=color)
    return img


def _raises(call) -> str:
    try:
        call()
    except ValueError as exc:
        return str(exc)
    raise AssertionError("không báo lỗi")


def test_easyocr_reader_uses_tool_device_without_data_parallel() -> None:
    """Tool ở cuda:1: Reader nhận đúng thiết bị và model được gỡ khỏi DataParallel."""

    class Inner:
        def to(self, device):
            self.device = device
            return self

    class Reader:
        def __init__(self, langs, gpu, verbose):
            self.gpu = gpu
            self.detector = types.SimpleNamespace(module=Inner())
            self.recognizer = types.SimpleNamespace(module=Inner())

    registry = VisionModelsRegistry(device="cuda:1")
    with mock.patch.dict(sys.modules, {"easyocr": types.SimpleNamespace(Reader=Reader)}), \
            mock.patch.object(registry, "effective_device", return_value="cuda:1"):
        reader = registry.get_easyocr_reader()
    assert reader.gpu == "cuda:1"
    assert isinstance(reader.detector, Inner) and reader.recognizer.device == "cuda:1"


def test_ocr_engine_errors_are_counted() -> None:
    registry = VisionModelsRegistry(device="cpu")
    with mock.patch.object(registry, "_run_engine", side_effect=RuntimeError("hỏng")):
        assert registry._run_engine_safe("easyocr", _image((20, 20)), 0.3) == []
    assert registry.stats["ocr_errors"] == 1


def test_rgba_color_mask_dict_bar_and_mask_index() -> None:
    assert color_mask(np.asarray(_image((4, 4), ((0, 0, 4, 4), BLUE))), (*BLUE, 255)).all()

    masks = [MaskInfo(segmentation=np.zeros((2, 2), bool), label=i) for i in (1, 2)]
    assert masks.index(masks[1]) == 1 and masks[1] in masks

    img = _image((400, 300), ((100, 100, 40, 160), BLUE))
    ticks = [(str(v), (10, y - 6, 40, y + 6)) for v, y in ((0, 260), (50, 180), (100, 100))]
    with _registry(_OCR([*ticks])):
        value = compute_bar_height(img, MaskInfo(bbox=[100, 100, 40, 160]))
    assert abs(value - 100) < 3


def test_vietnamese_thousands_on_axis() -> None:
    assert parse_tick_value("50.000", "vi") == 50000
    assert parse_tick_value("0.250", "vi") == 0.25
    assert parse_tick_value("50.000") == 50.0
    ticks = [(t, (x - 20, 280, x + 20, 296)) for t, x in (("50.000", 100), ("100.000", 200), ("150.000", 300))]
    # axis_localizer OCR trên dải đã cắt: hộp trả về theo tọa độ dải (y trong khoảng 0..60)
    strip = [(t, (box[0], 40, box[2], 56)) for t, box in ticks]
    with _registry(_OCR(strip)):
        values, pixels = axis_localizer(_image((400, 300)), axis="x")
        assert values == [50000.0, 100000.0, 150000.0] and pixels == [100, 200, 300]
        assert abs(interpolate_pixel_to_value(200, ["50.000", "150.000"], [100, 300]) - 100000) < 1e-6


def _horizontal_chart():
    """3 cột ngang, nhãn hạng mục bên trái; nhãn "B" có một nét chữ trông như khối chữ nhật."""
    img = _image((600, 300), ((150, 40, 400, 30), BLUE), ((150, 130, 200, 30), BLUE), ((150, 220, 300, 30), BLUE),
                 ((60, 135, 30, 20), GREEN))
    labels = [("Alpha", (40, 45, 100, 65)), ("Beta", (40, 135, 100, 155)), ("Gamma", (40, 225, 100, 245))]
    meta = {"x_axis_tickers": ["0", "50.000", "100.000"], "y_axis_tickers": []}
    return img, labels, meta


def test_horizontal_bars_detected_and_label_glyphs_ignored() -> None:
    img, labels, meta = _horizontal_chart()
    with _registry(_OCR(labels)), use_chart_layout(meta, img):
        assert get_bar(img, ticker_label="Beta") == (150, 130, 200, 30)   # model quên bar_orientation


def test_year_axis_is_not_treated_as_horizontal() -> None:
    img = _image((600, 300), ((100, 100, 40, 160), BLUE), ((300, 60, 40, 200), BLUE), ((500, 160, 40, 100), BLUE))
    labels = [(t, (x, 270, x + 50, 286)) for t, x in (("2021", 95), ("2022", 295), ("2023", 495))]
    with _registry(_OCR(labels)), use_chart_layout({"x_axis_tickers": ["2021", "2022", "2023"]}, img):
        assert get_bar(img, ticker_label="2022") == (300, 60, 40, 200)


def test_bar_cut_by_overlaid_line_is_rejoined() -> None:
    img = _image((600, 400), ((100, 60, 40, 300), BLUE), ((300, 100, 40, 260), BLUE), ((60, 300, 480, 7), RED))
    with _registry(_OCR([("Mar", (95, 370, 145, 388))])):
        box = get_bar(img, rgb_of_interest=BLUE, ticker_label="Mar")
    assert all(abs(a - b) <= 2 for a, b in zip(box, (100, 60, 40, 300))), box


def test_wrong_color_raises_and_names_the_bar_at_the_label() -> None:
    img = _image((600, 300), ((100, 100, 40, 160), GREEN), ((400, 60, 40, 200), BLUE))
    with _registry(_OCR([("A", (105, 270, 135, 286))])):
        message = _raises(lambda: get_bar(img, rgb_of_interest=BLUE, ticker_label="A"))
        assert str(GREEN) in message, message
        message = _raises(lambda: get_bar(img, rgb_of_interest=RED, ticker_label="A"))
        assert str(GREEN) in message and str(BLUE) in message, message


def test_partial_word_does_not_match_full_label() -> None:
    with _registry(_OCR([("Ngành", (100, 270, 150, 286))])):
        _raises(lambda: _locate_ticker(_image((600, 300)), "Ngành Hóa chất", "x"))


def test_month_formats() -> None:
    def index(text: str):
        match = _MONTH_RE.fullmatch(text)
        return None if match is None else _month_index(match)

    april = 2024 * 12 + 3
    assert index("Apr-24") == index("April 2024") == index("T4.24") == index("Th4/2024") == index("04/2024") == april
    assert index("1.25") is None and index("Q1-24") is None and index("Market 24") is None
    assert [_month_index(m) for m in _MONTH_RE.finditer("T4.24 T5.24")] == [april, april + 1]


def test_unrotate_returns_original_point() -> None:
    img = _image((300, 120), ((210, 30, 7, 7), (0, 0, 0)))
    for angle in (-45, -90):
        rot = img.rotate(angle, expand=True, fillcolor=WHITE)
        ys, xs = np.nonzero(np.asarray(rot.convert("L")) < 128)
        x, y = _unrotate((xs.mean() + 0.5, ys.mean() + 0.5), angle, rot.size, img.size)
        assert abs(x - 213.5) < 2 and abs(y - 33.5) < 2, (angle, x, y)


def test_tilted_label_is_read_on_rotated_strip() -> None:
    """Chữ nghiêng 45° (dải đỏ chéo) chỉ "đọc" được sau khi xoay cho nằm ngang."""
    img = Image.new("RGB", (600, 400), WHITE)
    ImageDraw.Draw(img).line([(280, 370), (320, 330)], fill=RED, width=10)

    def read(image):
        arr = np.asarray(image.convert("RGB")).astype(int)
        ys, xs = np.nonzero((arr[..., 0] > 150) & (arr[..., 1] < 100) & (arr[..., 2] < 100))
        if len(xs) == 0 or np.ptp(xs) < 2.5 * np.ptp(ys):
            return []
        return [("FPT", (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())))]

    with _registry(_OCR(read)):
        position, _, how = _locate_ticker(img, "FPT", "x")
    assert how == "rotated_ocr" and 296 <= position <= 315, (how, position)   # neo lệch về đầu chữ sát trục


def _cands(*xs, width=20):
    return [_Candidate(bbox=(x, 100, width, 50), area=width * 50, rgb=BLUE) for x in xs]


def test_grid_position() -> None:
    full = (100, 200, 300, 400, 500)
    assert abs(_grid_position(_cands(*full), 5, 3, True) - 410) < 1
    assert abs(_grid_position(_cands(*full, 148), 5, 3, True) - 410) < 1            # mảng thừa ngoài lưới
    assert abs(_grid_position(_cands(100, 200, 400, 500), 5, 2, True) - 310) < 1    # sót một cột ở giữa
    assert _grid_position(_cands(*full), 6, 0, True) is None                        # số mốc khác số vị trí
    assert _grid_position(_cands(200, 300, 400, 500), 5, 0, True) is None           # sót cột đầu: không đoán


def test_get_bar_falls_back_to_tick_order() -> None:
    """OCR không đọc được nhãn: nhãn thứ 4 trong metadata là cột thứ 4."""
    bars = [((100 + 100 * i, 260 - h, 30, h), BLUE) for i, h in enumerate((100, 60, 150, 80, 120))]
    img = _image((700, 300), *bars)
    meta = {"x_axis_tickers": ["VCI", "MWG", "GEX", "VIX", "EIB"], "y_axis_tickers": ["0", "100"]}
    with _registry(_OCR([])):
        with use_chart_layout(meta, img):
            assert get_bar(img, ticker_label="VIX") == (400, 180, 30, 80)
            _raises(lambda: get_bar(img, ticker_label="ABC"))
        _raises(lambda: get_bar(img, ticker_label="VIX"))   # ngoài bố cục: giữ lỗi không thấy nhãn
