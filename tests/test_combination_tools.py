"""Test cho các lỗi gặp trên biểu đồ kết hợp / nhiều trục (doc/plan_combination_tool.md).

Không nạp model nào: ảnh tổng hợp, OCR thay bằng registry giả.
"""

from __future__ import annotations

import contextlib
import io

import numpy as np
from PIL import Image, ImageDraw

from src.agent.chart_agent import ChartAgent, ChartAgentConfig
from src.evaluation.vichartx import score_vi
from src.prompts.prompt_sets import get_prompts
from src.tools import models_loader
from src.tools.chart_specific_tools import _locate_ticker, compute_bar_height, get_bar
from src.tools.layout import use_chart_layout
from src.tools.models_loader import OCRDetection
from src.tools.text_utils import match_legend_label
from src.tools.universal_tools import annotate_legend, axis_localizer, get_marker_rgb, segment_and_mark
from tests.fakes import ScriptedMLLM

WHITE, BLACK = (255, 255, 255), (0, 0, 0)
BLUE, ORANGE, TEAL, SLATE = (68, 114, 196), (252, 124, 44), (132, 188, 172), (68, 81, 85)
W, H = 800, 600


class _OCR:
    """Registry giả: trả chữ đặt sẵn (tọa độ ảnh đầy đủ) nằm trong vùng đang đọc."""

    tesseract_lang = "vie+eng"
    ocr_fallback = None

    def __init__(self, image: Image.Image, words: list[tuple[str, tuple[int, int, int, int]]]):
        self.full, self.words = np.asarray(image.convert("RGB")), words

    def sam_available(self) -> bool:
        return False

    def _offset(self, crop: np.ndarray) -> tuple[int, int] | None:
        h, w = crop.shape[:2]
        height, width = self.full.shape[:2]
        for x, y in ((0, 0), (width - w, 0), (0, height - h), (width - w, height - h)):
            if x >= 0 and y >= 0 and np.array_equal(self.full[y:y + h, x:x + w], crop):
                return x, y
        return None

    def run_ocr(self, image, engine="auto", level="line", min_confidence=0.3):
        offset = self._offset(np.asarray(image.convert("RGB")))
        if offset is None:  # ảnh đã xoay / phóng to: coi như không đọc được
            return []
        ox, oy = offset
        return [OCRDetection(text, (x1 - ox, y1 - oy, x2 - ox, y2 - oy), 0.95, "fake")
                for text, (x1, y1, x2, y2) in self.words
                if ox <= (x1 + x2) / 2 <= ox + image.width and oy <= (y1 + y2) / 2 <= oy + image.height]


def _word(text: str, x: float, y: float, half: float | None = None) -> tuple[str, tuple[int, int, int, int]]:
    half = half or 4.0 * len(text)
    return text, (int(x - half), int(y - 9), int(x + half), int(y + 9))


def _canvas() -> tuple[Image.Image, ImageDraw.ImageDraw]:
    img = Image.new("RGB", (W, H), WHITE)
    draw = ImageDraw.Draw(img)
    for corner, shade in (((0, 0), 0), ((W - 3, 0), 40), ((0, H - 3), 80), ((W - 3, H - 3), 120)):
        draw.rectangle([corner, (corner[0] + 2, corner[1] + 2)], fill=(shade, shade, shade))  # để định vị vùng cắt
    return img, draw


@contextlib.contextmanager
def _env(image: Image.Image, words: list, metadata: dict | None = None):
    original = models_loader._GLOBAL_REGISTRY
    models_loader._GLOBAL_REGISTRY = _OCR(image, words)
    try:
        with use_chart_layout(metadata or {}, image):
            yield
    finally:
        models_loader._GLOBAL_REGISTRY = original


def _printed(func) -> tuple[object, str]:
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        value = func()
    return value, buffer.getvalue()


# ----------------------------------------------------------------- chú giải
def test_legend_dark_swatch_keeps_its_own_entry() -> None:
    """Mục ô xám đậm không bị mục tên gần giống (ô có màu) chiếm chỗ."""
    img, draw = _canvas()
    names = ["Giá thuê - KV Trung tâm", "Giá thuê - KV ngoài Trung tâm"]
    draw.rectangle([150, 520, 170, 534], fill=TEAL)
    draw.rectangle([150, 552, 170, 566], fill=SLATE)
    words = [(names[0], (180, 518, 360, 536)), (names[1], (180, 550, 400, 568))]
    with _env(img, words):
        legend_image, _labeled, mapping = annotate_legend(img, legend=names)
        colors = [get_marker_rgb(legend_image, mapping, text_of_interest=n) for n in names]
    assert len(mapping) == 2
    assert np.linalg.norm(np.subtract(colors[0], TEAL)) < 20 and np.linalg.norm(np.subtract(colors[1], SLATE)) < 20


def test_percent_sign_distinguishes_series() -> None:
    names = ["USDVND %", "USDVND"]
    assert match_legend_label("USDVND %", names)[0] == 0
    assert match_legend_label("usdvnd%", names)[0] == 0
    assert match_legend_label("USDVND", names)[0] == 1
    assert match_legend_label("Doanh thu.", ["Doanh thu", "Lợi nhuận"])[0] == 0


# ----------------------------------------------------------------- nhãn trục hai tầng
def _two_level(labels: list[str], years: dict[str, float]) -> tuple[Image.Image, list, list[float]]:
    img, _draw = _canvas()
    xs = [80.0 + 70 * i for i in range(len(labels))]
    words = [_word(t, x, 500, 24) for t, x in zip(labels, xs)] + [_word(y, x, 540) for y, x in years.items()]
    return img, words, xs


def test_quarter_with_year_on_two_level_axis() -> None:
    """Nhóm năm cuối chỉ có một quý: "Quý 4/2024" không được nhảy sang năm 2025."""
    labels = [f"Quý {q}" for q in (1, 2, 3, 4, 1, 2, 3, 4, 1)]
    img, words, xs = _two_level(labels, {"2023": 185.0, "2024": 465.0, "2025": 640.0})
    with _env(img, words):
        for label, index in (("Quý 3/2024", 6), ("Q4 2024", 7), ("Quý 1 năm 2025", 8), ("2023 Q2", 1)):
            x, box, how = _locate_ticker(img, label, "x")
            assert abs(x - xs[index]) < 2 and box is not None and how.startswith("ocr"), (label, x, how)
        (x, _box, _how), out = _printed(lambda: _locate_ticker(img, "Quý 3", "x"))
    assert abs(x - xs[2]) < 2                      # nhãn trần: vẫn lấy lần đầu
    assert "Quý 3/2025" in out and "2023" in out   # nhưng cho model biết cách chọn năm


def test_bare_numbers_under_years_and_unknown_period() -> None:
    labels = "1 2 3 4 1 2 3 4".split()
    img, words, xs = _two_level(labels, {"2018": 185.0, "2019": 465.0})
    with _env(img, words):
        assert abs(_locate_ticker(img, "3/2019", "x")[0] - xs[6]) < 2
        try:
            _locate_ticker(img, "3/2030", "x")
        except ValueError as exc:
            assert "3/2030" in str(exc)
        else:
            raise AssertionError("năm không có trên trục phải báo lỗi")


# ----------------------------------------------------------------- cột
def test_bar_crossed_by_line_of_same_colour() -> None:
    img, draw = _canvas()
    for i, x in enumerate((150, 300, 450)):
        draw.rectangle([x, 300 - 40 * i, x + 50, 500], fill=BLUE)
    draw.line([(100, 420), (300, 180), (420, 330), (560, 120)], fill=BLUE, width=5)
    words = [_word(t, x, 530) for t, x in (("A", 175), ("B", 325), ("C", 475))]
    with _env(img, words):
        for label, x in (("A", 150), ("B", 300), ("C", 450)):
            bx, _by, bw, bh = get_bar(img, BLUE, label, "color")
            assert abs(bx - x) <= 6 and 40 <= bw <= 62 and bh >= 150, (label, bx, bw, bh)


def test_legend_swatch_not_counted_and_all_bars_printed() -> None:
    img, draw = _canvas()
    draw.rectangle([300, 40, 340, 70], fill=ORANGE)                    # ô màu chú giải to gần bằng một cột
    for x, top in ((150, 350), (300, 200), (450, 420)):
        draw.rectangle([x, top, x + 50, 500], fill=ORANGE)
    metadata = {"legend_bbox": [340, 40, 520, 140]}
    with _env(img, [], metadata):
        box, out = _printed(lambda: get_bar(img, ORANGE, segmentation_model="color"))
    assert abs(box[0] - 300) <= 3 and box[1] < 210
    assert "3 bars found" in out and "(40" not in out.split("bars found")[0]
    assert out.count("), (") >= 2


def test_printed_extremes_respect_negative_bars() -> None:
    """Cột âm dài nhất là giá trị NHỎ nhất, không phải lớn nhất."""
    img, draw = _canvas()
    up, high, down = (150, 200, 200, 300), (300, 250, 350, 300), (450, 300, 500, 520)
    for box in (up, high, down):
        draw.rectangle(box, fill=BLUE)
    with _env(img, []):
        _box, out = _printed(lambda: get_bar(img, BLUE, segmentation_model="color"))
    largest = out.split("largest value ")[1].split(", smallest")[0]
    smallest = out.split("smallest value ")[1].split(" (negative")[0]
    assert abs(int(largest[1:4]) - 150) <= 2 and abs(int(smallest[1:4]) - 450) <= 2, out


def test_right_axis_tickers_switch_axis() -> None:
    img, draw = _canvas()
    draw.rectangle([300, 300, 360, 500], fill=BLUE)                    # nửa trục: trái 50, phải 2,5
    left = ["0", "20", "40", "60", "80", "100"]
    right = ["0", "1", "2", "3", "4", "5"]
    words = [_word(t, 50, 500 - 80 * i) for i, t in enumerate(left)]
    words += [_word(t, 750, 500 - 80 * i) for i, t in enumerate(right)]
    with _env(img, words, {"y_axis_tickers": left}):
        value, out = _printed(lambda: compute_bar_height(img, (300, 300, 60, 200), y_axis_tickers=right))
        plain = compute_bar_height(img, (300, 300, 60, 200), y_axis_tickers=left)
    assert abs(value - 2.5) < 0.05 and "PHẢI" in out
    assert abs(plain - 50) < 1


# ----------------------------------------------------------------- thông báo lỗi
def test_axis_localizer_rejects_text_x_axis() -> None:
    img, _draw = _canvas()
    # trục x ghi tháng; dải đáy chỉ còn mốc dưới cùng của trục y trái và phải
    words = [_word("-80000", 40, 560), _word("0", 765, 560)]
    words += [_word(t, 150 + 90 * i, 560) for i, t in enumerate(("9/24", "10/24", "11/24"))]
    with _env(img, words, {"x_axis_tickers": ["9/24", "10/24", "11/24"]}):
        try:
            axis_localizer(img, "x")
        except ValueError as exc:
            assert "ticker_label" in str(exc)
        else:
            raise AssertionError("mốc trục y không được trả thành mốc trục x")
    ticks = [_word(str(v), 100 + 150 * i, 560) for i, v in enumerate((0, 10, 20, 30, 40))]
    with _env(img, ticks):
        assert axis_localizer(img, "x")[0] == [0.0, 10.0, 20.0, 30.0, 40.0]


def test_segment_and_mark_wrong_unpack_order_explains() -> None:
    img, draw = _canvas()
    draw.rectangle([100, 100, 300, 400], fill=BLUE)
    with _env(img, []):
        masks, labeled = segment_and_mark(img, "color")              # gỡ ngược thứ tự như model hay viết
        assert isinstance(masks, Image.Image) and bool(masks) and np.asarray(masks).shape == (H, W, 3)
        assert isinstance(masks.copy(), Image.Image) and isinstance(labeled, list)
        for use in (lambda: list(masks), lambda: len(masks), lambda: masks[0]):
            try:
                use()
            except TypeError as exc:
                assert "(labeled_image, masks)" in str(exc)
            else:
                raise AssertionError("dùng ảnh như danh sách phải báo lỗi rõ")


# ----------------------------------------------------------------- dự phòng bị cắt
class _Truncating(ScriptedMLLM):
    """Lượt đầu báo đã dùng hết trần token."""

    def generate(self, messages, temperature=None, max_tokens=None, stop=None) -> str:
        reply = super().generate(messages, temperature, max_tokens, stop)
        self.last_usage = {"completion_tokens": max_tokens if len(self.calls) == 1 else 10}
        return reply


def _direct(replies: list[str], mllm_class=_Truncating) -> tuple[str, ScriptedMLLM]:
    agent = ChartAgent.__new__(ChartAgent)
    agent.mllm, agent.cfg, agent.prompts = mllm_class(replies), ChartAgentConfig(lang="vi"), get_prompts("vi")
    return agent._direct_answer(Image.new("RGB", (10, 10)), "Giá trị?", "fallback", None)[0], agent.mllm


def test_truncated_direct_answer_asks_again() -> None:
    answer, mllm = _direct(["Lập luận dài... chênh lệch là 3,47.\nTuy nhiên, nếu", "ANSWER: 3,47\nTERMINATE"])
    assert answer == "3,47" and len(mllm.calls) == 2 and mllm.calls[1][1].role == "assistant"
    answer, mllm = _direct(["ANSWER: 5\nnói thêm rồi bị cắt"])      # đã có dòng đáp án thì không hỏi lại
    assert answer == "5" and len(mllm.calls) == 1
    answer, mllm = _direct(["Đáp số là 7", "ANSWER: 9"], ScriptedMLLM)  # không bị cắt: giữ như cũ
    assert answer == "Đáp số là 7" and len(mllm.calls) == 1


# ----------------------------------------------------------------- bộ chấm
def test_scorer_accepts_equivalent_period_wording() -> None:
    for prediction, label in (("Q4/2016", "Quý 4/2016"), ("Quý 1 năm 2023", "Quý 1/2023"),
                              ("cuối tháng 10/2024", "Tháng 10/2024"), ("Việt Nam năm 2023", "Việt Nam 2023")):
        assert score_vi(prediction, label, 0.05, intent="extremum_rank")[0], (prediction, label)


def test_scorer_stays_strict() -> None:
    for prediction, label in (("Q1/2016", "Quý 1/2017"), ("Quý 2/2023", "Quý 1/2023"),
                              ("đầu tháng 10/2024", "cuối tháng 10/2024"), ("cuối tháng 9/2024", "Tháng 10/2024"),
                              ("Việt Bắc 2023", "Việt Nam 2023")):
        assert not score_vi(prediction, label, 0.05, intent="extremum_rank")[0], (prediction, label)
