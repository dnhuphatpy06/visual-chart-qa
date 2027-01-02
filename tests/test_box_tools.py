"""Test cho get_boxplot / compute_boxplot_entity: gộp hai nửa hộp, chọn đúng phần tử tại nhãn, marker, ngoại lai,
trung bình, hộp dẹt và định vị nhãn khi OCR đọc sai.

Không nạp model nào: ảnh tổng hợp, OCR thay bằng registry giả.
"""

from __future__ import annotations

import contextlib
import io

from PIL import Image, ImageDraw

from src.tools import models_loader
from src.tools.chart_specific_tools import compute_boxplot_entity, get_boxplot
from src.tools.layout import use_chart_layout
from src.tools.models_loader import OCRDetection
from src.tools.text_utils import parse_tick_value

WHITE, BLACK, BLUE, RED = (255, 255, 255), (0, 0, 0), (90, 170, 230), (130, 30, 40)
W, H = 600, 800
TICKS = ["0", "20", "40", "60", "80", "100"]


def _y(value: float) -> int:
    """Giá trị -> pixel: 0 ở y=700, 100 ở y=100."""
    return int(round(700 - 6 * value))


class _OCR:
    """Registry giả: trả chữ đặt sẵn nằm trong vùng cắt (dải dưới hoặc dải trái)."""

    tesseract_lang = "vie+eng"
    ocr_fallback = None

    def __init__(self, labels: dict[str, int]):
        self.words = [(t, 60, _y(float(t))) for t in TICKS] + [(text, x, 760) for text, x in labels.items()]

    def run_ocr(self, image, engine="auto", level="line", min_confidence=0.3):
        if image.height > H or (image.width != W and image.height != H):
            return []
        dy = H - image.height if image.width == W else 0
        return [OCRDetection(text, (x - 12, y - dy - 8, x + 12, y - dy + 8), 0.95, "fake")
                for text, x, y in self.words if 0 <= x <= image.width and 0 <= y - dy <= image.height]


@contextlib.contextmanager
def _env(labels: dict[str, int], metadata: dict | None = None, image: Image.Image | None = None):
    original = models_loader._GLOBAL_REGISTRY
    models_loader._GLOBAL_REGISTRY = _OCR(labels)
    try:
        with use_chart_layout(metadata or {}, image or Image.new("RGB", (W, H))):
            yield
    finally:
        models_loader._GLOBAL_REGISTRY = original


def _canvas() -> tuple[Image.Image, ImageDraw.ImageDraw]:
    img = Image.new("RGB", (W, H), WHITE)
    return img, ImageDraw.Draw(img)


def _box(draw, x: int, q1: float, med: float, q3: float, low: float, high: float, line: int = 3,
         fill: tuple = BLUE, width: int = 60) -> None:
    half = width // 2
    draw.rectangle([x - 1, _y(high), x, _y(q3)], fill=BLACK)
    draw.rectangle([x - 1, _y(q1), x, _y(low)], fill=BLACK)
    draw.rectangle([x - half, _y(q3), x + half, _y(q1)], fill=fill, outline=BLACK)
    top = _y(med) - line // 2
    draw.rectangle([x - half, top, x + half, top + line - 1], fill=BLACK)


def _value(img, box, entity: str = "median") -> float:
    return compute_boxplot_entity(img, [box], entity_of_interest=entity, y_axis_tickers=TICKS)


def test_vach_trung_vi_day_van_ra_mot_hop():
    for thickness in (3, 7, 12):
        img, draw = _canvas()
        _box(draw, 200, 30, 50, 70, 10, 90, line=thickness)
        with _env({"A": 200}):
            boxes = get_boxplot(img, ticker_label="A")
            assert len(boxes) == 1, (thickness, boxes)
            got = [_value(img, boxes[0], e) for e in ("q1", "median", "q3", "min", "max")]
        assert all(abs(g - t) < 0.8 for g, t in zip(got, (30, 50, 70, 10, 90))), (thickness, got)


def test_rau_cung_mau_vien_van_tim_du_hop_va_rau():
    img, draw = _canvas()
    navy = (44, 92, 156)
    for x in (200, 350):
        draw.rectangle([x - 1, _y(90), x + 1, _y(70)], fill=navy)
        draw.rectangle([x - 1, _y(30), x + 1, _y(10)], fill=navy)
        draw.rectangle([x - 30, _y(70), x + 30, _y(30)], fill=(172, 204, 235), outline=navy, width=3)
        draw.rectangle([x - 30, _y(50) - 2, x + 30, _y(50) + 2], fill=navy)
    with _env({"A": 200, "B": 350}):
        assert len(get_boxplot(img)) == 2
        box = get_boxplot(img, ticker_label="A")[0]
        got = [_value(img, box, e) for e in ("median", "min", "max")]
    assert all(abs(g - t) < 1.0 for g, t in zip(got, (50, 10, 90))), got


def test_hai_hop_cach_nhau_boi_nen_khong_bi_gop():
    img, draw = _canvas()
    draw.rectangle([170, _y(90), 230, _y(70)], fill=BLUE)
    draw.rectangle([170, _y(68), 230, _y(40)], fill=BLUE)
    with _env({}):
        assert len(get_boxplot(img)) == 2


def test_truyen_nhieu_phan_tu_roi_nhau_thi_bao_loi():
    img, draw = _canvas()
    _box(draw, 200, 30, 50, 70, 10, 90)
    _box(draw, 350, 20, 40, 60, 5, 80)
    with _env({"A": 200, "B": 350}):
        boxes = get_boxplot(img)
        assert len(boxes) == 2
        try:
            compute_boxplot_entity(img, boxes, y_axis_tickers=TICKS)
        except ValueError as error:
            assert "rời nhau" in str(error)
        else:
            raise AssertionError("phải báo lỗi khi nhận hai hộp rời nhau")


def test_chon_hop_khong_chon_cham_ngoai_lai_cung_cot():
    img, draw = _canvas()
    _box(draw, 200, 20, 30, 40, 10, 50)
    for value in (80, 82):
        draw.ellipse([197, _y(value) - 3, 203, _y(value) + 3], fill=BLUE)
    with _env({"A": 200}):
        boxes = get_boxplot(img, ticker_label="A")
    assert len(boxes) == 1 and boxes[0][2] > 50, boxes


def test_khong_co_gi_tai_nhan_thi_bao_loi_thay_vi_lay_cot_ben_canh():
    img, draw = _canvas()
    _box(draw, 400, 30, 50, 70, 10, 90)
    with _env({"A": 150, "B": 400}):
        try:
            get_boxplot(img, ticker_label="A")
        except ValueError as error:
            assert "'A'" in str(error)
        else:
            raise AssertionError("phải báo lỗi khi cột của nhãn trống")


def test_hop_det_chi_con_mot_vach():
    img, draw = _canvas()
    draw.rectangle([170, _y(47) - 3, 230, _y(47) + 3], fill=BLACK)
    _box(draw, 350, 30, 50, 70, 10, 90)
    _box(draw, 500, 20, 40, 60, 5, 80)
    with _env({"A": 200, "B": 350, "C": 500}):
        boxes = get_boxplot(img, ticker_label="A")
        assert len(boxes) == 1 and boxes[0][3] <= 10, boxes
        assert abs(_value(img, boxes[0]) - 47) < 0.8


def test_hop_rong_ruot_doc_dung_vach_trung_vi_va_trung_binh():
    img, draw = _canvas()
    draw.rectangle([170, _y(70), 230, _y(30)], outline=BLACK, width=3)
    draw.rectangle([170, _y(44) - 2, 230, _y(44) + 2], fill=(110, 110, 110))
    draw.polygon([(200, _y(56) - 9), (190, _y(56) + 8), (210, _y(56) + 8)], fill=(80, 80, 80))
    with _env({}):
        box = (170, _y(70), 61, _y(30) - _y(70) + 1)
        assert abs(_value(img, box) - 44) < 1.0
        assert abs(_value(img, box, "mean") - 56) < 1.5


def test_marker_trung_binh_de_len_vach_trung_vi():
    img, draw = _canvas()
    _box(draw, 200, 30, 50, 70, 10, 90)
    for d in (-1, 0, 1):
        draw.line([(193, _y(52) - 7 + d), (207, _y(52) + 7 + d)], fill=RED, width=1)
        draw.line([(193, _y(52) + 7 + d), (207, _y(52) - 7 + d)], fill=RED, width=1)
    with _env({}):
        box = get_boxplot(img)[0]
        assert abs(_value(img, box, "mean") - 52) < 1.0


def test_diem_ngoai_lai_duoc_in_ra():
    img, draw = _canvas()
    _box(draw, 200, 20, 30, 40, 10, 50)
    draw.ellipse([194, _y(85) - 6, 206, _y(85) + 6], fill=RED)
    with _env({"A": 200}):
        assert len(get_boxplot(img)) == 1  # chấm ngoại lai không phải hộp
        box = get_boxplot(img, ticker_label="A")[0]
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            high = _value(img, box, "max")
    assert abs(high - 50) < 0.8, high
    assert "outliers" in out.getvalue(), out.getvalue()
    point = float(out.getvalue().split("(outliers): ")[1].split(". min/max")[0])
    assert abs(point - 85) < 0.8, point


def test_marker_thoi_va_vach_trong_cung_cot():
    img, draw = _canvas()
    for value, shape in ((80, "diamond"), (60, "dash"), (20, "diamond")):
        cy = _y(value)
        if shape == "diamond":
            draw.polygon([(200, cy - 9), (209, cy), (200, cy + 9), (191, cy)], fill=BLACK)
        else:
            draw.rectangle([185, cy - 3, 215, cy + 2], fill=BLACK)
    with _env({"A": 200}):
        found = get_boxplot(img, ticker_label="A", rgb_of_interest=BLACK)
        assert len(found) == 3, found
        values = [_value(img, b) for b in found]
    assert all(abs(g - t) < 1.0 for g, t in zip(values, (80, 60, 20))), values


def test_marker_trong_chu_giai_va_tieu_de_khong_duoc_dem():
    img, draw = _canvas()
    draw.ellipse([192, _y(50) - 8, 208, _y(50) + 8], fill=RED)
    draw.ellipse([420, 780, 436, 796], fill=RED)
    meta = {"legend_bbox": [600, 950, 900, 1000]}
    with _env({}, meta, img):
        assert len(get_boxplot(img, rgb_of_interest=RED)) == 1


def test_nan_khong_bi_doi_khi_huong_la_vertical_right():
    img, draw = _canvas()
    _box(draw, 200, 30, 50, 70, 10, 90)
    with _env({"A": 200}):
        boxes = get_boxplot(img, ticker_label="A", boxplot_orientation="vertical-right")
        value = compute_boxplot_entity(img, boxes, boxplot_orientation="vertical-right", y_axis_tickers=TICKS)
    assert abs(value - 50) < 0.8


def test_ocr_doc_nham_chu_so_0_thanh_chu_o():
    img, draw = _canvas()
    _box(draw, 150, 10, 20, 30, 5, 40)
    _box(draw, 300, 40, 50, 60, 30, 70)
    with _env({"TO": 150, "T1": 300}):
        box = get_boxplot(img, ticker_label="T0")[0]
        assert abs(_value(img, box) - 20) < 0.8


def test_nhan_ocr_bo_sot_duoc_suy_tu_thu_tu_moc():
    img, draw = _canvas()
    for i, x in enumerate((150, 270, 390, 510)):
        _box(draw, x, 10 + 10 * i, 20 + 10 * i, 30 + 10 * i, 5 + 10 * i, 40 + 10 * i)
    meta = {"x_axis_tickers": ["A", "B", "C", "D"]}
    with _env({"B": 270, "C": 390, "D": 510}, meta, img):
        box = get_boxplot(img, ticker_label="A")[0]
        assert abs(_value(img, box) - 20) < 0.8


def test_moc_truc_co_hau_to_x_va_lan():
    assert parse_tick_value("9.0x") == 9.0
    assert parse_tick_value("-1.5x") == -1.5
    assert parse_tick_value("2,5 lần", "vi") == 2.5
    assert parse_tick_value("x") is None
