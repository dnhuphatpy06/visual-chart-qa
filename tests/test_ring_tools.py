"""Test cho get_ring_sectors: đo từng vành theo góc, tên múi theo màu / theo vị trí nhãn, múi tách rời và prompt.

Không nạp model nào: ảnh tổng hợp, OCR thay bằng registry giả.
"""

from __future__ import annotations

import contextlib
import math

from PIL import Image, ImageDraw

from src.prompts.chart_types import render_chart_type_guide
from src.prompts.icl_examples import retrieve_icl_example
from src.prompts.tool_definitions import render_tool_definitions
from src.tools import models_loader
from src.tools.chart_specific_tools import get_ring_sectors
from src.tools.models_loader import OCRDetection

WHITE, INK = (255, 255, 255), (30, 30, 70)
NAMES = ["Alpha", "Beta", "Gamma", "Delta"]
COLORS = [(240, 90, 40), (60, 120, 200), (90, 170, 90), (255, 234, 236)]  # màu cuối rất nhạt
OUTER, INNER = [50.0, 30.0, 19.0, 1.0], [25.0, 25.0, 40.0, 10.0]


class _OCR:
    """Registry giả: trả danh sách hộp chữ đặt sẵn."""

    tesseract_lang = "vie+eng"

    def __init__(self, words):
        self.words = words

    def run_ocr(self, image, engine="auto", level="line", min_confidence=0.3):
        return [OCRDetection(text, box, 0.9, "fake") for text, box in self.words]


@contextlib.contextmanager
def _registry(words):
    original = models_loader._GLOBAL_REGISTRY
    models_loader._GLOBAL_REGISTRY = _OCR(words)
    try:
        yield
    finally:
        models_loader._GLOBAL_REGISTRY = original


def _ring(draw: ImageDraw.ImageDraw, cx: int, cy: int, r: int, values: list[float], colors: list, hole: int = 0) -> None:
    """Vẽ một vành: múi theo chiều kim đồng hồ từ 12 giờ, ngăn bằng khe trắng; `hole` là bán kính lỗ."""
    start = -90.0
    for value, color in zip(values, colors):
        draw.pieslice([cx - r, cy - r, cx + r, cy + r], start, start + value * 3.6, fill=color)
        start += value * 3.6
    angle = -90.0
    for value in values:
        a = math.radians(angle)
        draw.line([(cx, cy), (cx + r * math.cos(a), cy + r * math.sin(a))], fill=WHITE, width=3)
        angle += value * 3.6
    if hole:
        draw.ellipse([cx - hole, cy - hole, cx + hole, cy + hole], fill=WHITE)


def _chart(legend: bool = True) -> tuple[Image.Image, list]:
    """Hai vành đồng tâm (cách nhau bởi khe trắng), chú giải ô vuông bên phải, tên năm trên mỗi vành."""
    img = Image.new("RGB", (1200, 800), WHITE)
    draw = ImageDraw.Draw(img)
    _ring(draw, 400, 400, 350, OUTER, COLORS, hole=270)
    _ring(draw, 400, 400, 230, INNER, COLORS, hole=130)
    words = [("2024", (375, 720, 425, 740)), ("2023", (375, 600, 425, 620))]
    if legend:
        for i, (name, color) in enumerate(zip(NAMES, COLORS)):
            y = 250 + 70 * i
            draw.rectangle([850, y, 874, y + 24], fill=color)
            words.append((name, (890, y, 990, y + 24)))
    return img, words


def _close(values: dict, expected: dict) -> bool:
    return set(values) == set(expected) and all(abs(values[k] - v) <= 0.4 for k, v in expected.items())


def test_moi_vanh_mot_tong_rieng_va_ten_theo_mau_chu_giai():
    img, words = _chart()
    with _registry(words):
        vis, rings = get_ring_sectors(img, legend=NAMES)

    assert [r["position"] for r in rings] == ["outer", "inner"]
    assert [r["text"] for r in rings] == ["2024", "2023"]
    assert _close(rings[0]["values"], dict(zip(NAMES, OUTER))), rings
    assert _close(rings[1]["values"], dict(zip(NAMES, INNER))), rings
    assert "rings[1] (inner) text='2023'" in repr(rings)


def test_mat_chu_giai_thi_khoa_la_mau():
    img, words = _chart(legend=False)
    with _registry(words):
        _, rings = get_ring_sectors(img, legend=None)

    assert all(name.startswith("rgb(") for name in rings[0]["values"]), rings
    assert abs(sum(rings[0]["values"].values()) - 100) < 0.5


def test_ten_ghi_tren_mui_ghep_theo_vi_tri():
    img = Image.new("RGB", (800, 800), WHITE)
    draw = ImageDraw.Draw(img)
    values = [20.0, 45.0, 35.0]
    _ring(draw, 400, 400, 350, values, COLORS[:3])
    names = ["Nước ngoài", "Khác", "Ban lãnh đạo"]
    words, start = [], 0.0
    for name, value in zip(names, values):
        a = math.radians((start + value / 2) * 3.6)
        x, y = 400 + 200 * math.sin(a), 400 - 200 * math.cos(a)
        words.append((name, (int(x) - 60, int(y) - 12, int(x) + 60, int(y) + 12)))
        start += value
    with _registry(words):
        _, rings = get_ring_sectors(img, legend=list(reversed(names)))

    assert len(rings) == 1 and _close(rings[0]["values"], dict(zip(names, values))), rings


def test_mui_tach_roi_thi_bao_loi_chu_khong_tra_so_sai():
    img = Image.new("RGB", (800, 800), WHITE)
    draw = ImageDraw.Draw(img)
    draw.pieslice([60, 60, 680, 680], 0, 250, fill=COLORS[0])
    draw.pieslice([110, 40, 730, 660], 270, 350, fill=COLORS[1])
    with _registry([]):
        try:
            get_ring_sectors(img)
        except ValueError as error:
            assert "compute_segment_area" in str(error)
        else:
            raise AssertionError("phải báo lỗi")


def test_prompt_pie_va_ring_dung_tool_do_theo_vanh():
    assert "get_ring_sectors" in render_tool_definitions("vi", "chart", "pie", "full")
    assert "get_ring_sectors" in render_tool_definitions("vi", "chart", "pie", "relevant")
    assert "get_ring_sectors" not in render_tool_definitions("vi", "chart", "bar", "full")
    assert "get_ring_sectors" not in render_tool_definitions("vi", "chart", None, "full")
    assert "get_ring_sectors" in render_chart_type_guide("pie", "vi")
    assert "get_ring_sectors" in render_chart_type_guide("ring", "en")
    assert "get_ring_sectors" in retrieve_icl_example("pie", "vi")
