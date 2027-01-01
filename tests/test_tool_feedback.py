"""Test cho phản hồi của công cụ và vòng ReAct: ảnh kiểm chứng, font, mốc tháng, đáp án in trong code.

Không nạp model nào: OCR được thay bằng danh sách hộp chữ giả.
"""

from __future__ import annotations

from unittest import mock

import numpy as np
from PIL import Image, ImageFont

from src.prompts.answer_parsing import extract_printed_answer
from src.tools.image_utils import get_font, highlight_mask


def test_printed_answer_only_when_code_does_nothing_else() -> None:
    """`print("ANSWER: 16")` là đáp án; code còn tính toán hay gọi tool thì phải chạy trước."""
    assert extract_printed_answer('print("ANSWER: 16")') == "16"
    assert extract_printed_answer('# Trả lời\nprint("ANSWER: 70")\nTERMINATE') == "70"
    assert extract_printed_answer('print("ANSWER: 16")\nprint("TERMINATE")') == "16"
    assert extract_printed_answer('x = 1\nprint("ANSWER: 16")') is None
    assert extract_printed_answer('print(f"ANSWER: {x}")') is None
    assert extract_printed_answer('print("ANSWER:", result)') is None
    assert extract_printed_answer('print("Chênh lệch: 16.01%")') is None
    assert extract_printed_answer('print("TERMINATE")') is None
    assert extract_printed_answer("print(") is None


def test_react_loop_accepts_answer_printed_in_code() -> None:
    """Vòng ReAct kết thúc ngay, không thực thi khối code chỉ in đáp án."""
    from src.agent.react_loop import ReActLoop

    loop = ReActLoop.__new__(ReActLoop)
    loop.protocol = mock.Mock(allow_fallback=True, require_terminate=True)
    reply = 'THOUGHT: xong.\nACTION 1:\n```python\nprint("ANSWER: 70")\n```'
    assert loop._decide(reply)[1] == "70"
    assert loop._decide(reply, cut=True)[1] is None


def test_highlight_keeps_selected_color() -> None:
    """Vùng được chọn giữ nguyên màu (không tô đỏ), có viền đen ngoài, phần còn lại nhạt đi."""
    arr = np.full((60, 60, 3), (91, 155, 213), np.uint8)
    arr[20:40] = (165, 165, 165)
    mask = np.zeros((60, 60), bool)
    mask[20:40] = True
    out = np.asarray(highlight_mask(Image.fromarray(arr), mask))
    assert tuple(out[30, 30]) == (165, 165, 165)
    assert tuple(out[18, 30]) == (0, 0, 0)
    assert all(int(v) > int(s) for v, s in zip(out[5, 30], (91, 155, 213)))

    mask[5, 5:8] = True                                 # mảnh vụn cùng màu (chữ khử răng cưa): không viền
    out = np.asarray(highlight_mask(Image.fromarray(arr), mask))
    assert tuple(out[4, 6]) != (0, 0, 0)


def test_font_falls_back_to_matplotlib_dejavu() -> None:
    """Máy không cài font hệ thống (như Kaggle): vẫn lấy được font có dấu tiếng Việt."""
    real = ImageFont.truetype

    def only_full_paths(name, size=10, *args, **kwargs):
        if isinstance(name, str) and "/" not in name and "\\" not in name:
            raise OSError("không có font hệ thống")
        return real(name, size, *args, **kwargs)

    get_font.cache_clear()
    try:
        with mock.patch.object(ImageFont, "truetype", side_effect=only_full_paths):
            assert get_font(13).getname()[0].startswith("DejaVu")
    finally:
        get_font.cache_clear()


class _Det:
    def __init__(self, text: str, bbox: tuple[int, int, int, int]):
        self.text, self.bbox = text, bbox

    @property
    def center(self) -> tuple[float, float]:
        return (self.bbox[0] + self.bbox[2]) / 2.0, (self.bbox[1] + self.bbox[3]) / 2.0


def _locate(label: str, ticks: list[str], image_width: int = 1200):
    """Chạy `_locate_ticker` với trục ghi các nhãn `ticks`, nhãn thứ i có tâm x = 100 + 100 * i."""
    from src.tools import chart_specific_tools as cs

    dets = [_Det(t, (100 + 100 * i - 25, 560, 100 + 100 * i + 25, 580)) for i, t in enumerate(ticks)]
    registry = mock.Mock()
    registry.run_ocr.return_value = dets
    image = Image.new("RGB", (image_width, 600), "white")
    with mock.patch.object(cs, "get_vision_registry", return_value=registry), \
            mock.patch("src.tools.universal_tools.get_vision_registry", return_value=registry):
        return cs._locate_ticker(image, label, "x")


def test_month_tick_without_label_is_interpolated() -> None:
    """"02/23" không in trên trục: không được nhận nhãn "01/23", phải nằm giữa 01/23 và 03/23."""
    ticks = ["07/22", "09/22", "11/22", "01/23", "03/23", "05/23"]   # cách nhau 2 tháng, 50 px mỗi tháng
    x, box, how = _locate("02/23", ticks)
    assert how == "month_interpolation" and box is None and abs(x - 450) < 1
    x, _, how = _locate("01/23", ticks)
    assert how == "ocr" and x == 400
    assert abs(_locate("06/23", ticks)[0] - 650) < 1                  # ngoại suy trong một khoảng nhãn
    try:
        _locate("12/24", ticks)
    except ValueError as exc:
        assert "12/24" in str(exc)
    else:
        raise AssertionError("mốc quá xa phải báo lỗi")


def test_month_interpolation_survives_one_misread_label() -> None:
    """Một nhãn OCR đọc sai không được kéo lệch đường khớp."""
    ticks = ["01/22", "03/22", "05/22", "01/22", "09/22", "11/22"]   # ô thứ tư lẽ ra là 07/22
    x, _, how = _locate("10/22", ticks)
    assert how == "month_interpolation" and abs(x - 550) < 1


def test_other_labels_still_require_matching_digits() -> None:
    """Năm không in trên trục không được nhận nhầm năm gần giống."""
    try:
        _locate("Q1 2025", ["Q1 2024", "Q2 2024"])
    except ValueError:
        pass
    else:
        raise AssertionError("phải báo lỗi thay vì lấy Q1 2024")
