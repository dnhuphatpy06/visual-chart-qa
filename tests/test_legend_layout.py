"""Test hộp bao tiêu đề/chú giải trích ở bước metadata và ba tool dùng chúng: annotate_legend, get_marker_rgb,
clean_chart_image (không nạp model: OCR là bản giả trả kết quả theo kích thước ảnh).

Usage:
    python tests/run_tests.py legend_layout
"""

from __future__ import annotations

import contextlib
import io

from PIL import Image, ImageDraw

from src.tools import annotate_legend, clean_chart_image, get_marker_rgb, layout_box, models_loader, use_chart_layout
from src.tools.image_utils import get_font
from src.tools.text_utils import digits_compatible, match_legend_label
from src.tools.universal_tools import LEGEND_CROP_PAD

ORANGE, GRAY = (244, 164, 44), (172, 172, 172)
Det = models_loader.OCRDetection


class FakeOCR:
    """OCR giả: trả danh sách phát hiện theo kích thước ảnh được hỏi, ghi lại các kích thước đã hỏi."""

    ocr_fallback = None

    def __init__(self, by_size: dict[tuple[int, int], list], strict: bool = False):
        self.by_size = by_size
        self.strict = strict
        self.sizes: list[tuple[int, int]] = []

    def run_ocr(self, image, engine="auto", level="line", min_confidence=0.3):
        self.sizes.append(image.size)
        if self.strict and image.size not in self.by_size:
            raise AssertionError(f"Không được OCR ảnh {image.size}")
        return list(self.by_size.get(image.size, []))


@contextlib.contextmanager
def fake_ocr(by_size: dict[tuple[int, int], list], strict: bool = False):
    """Thay registry OCR bằng bản giả trong khối `with`."""
    original = models_loader._GLOBAL_REGISTRY
    fake = FakeOCR(by_size, strict)
    models_loader._GLOBAL_REGISTRY = fake
    try:
        yield fake
    finally:
        models_loader._GLOBAL_REGISTRY = original


def _legend_row(draw: ImageDraw.ImageDraw, x: int, y: int, color: tuple[int, int, int], text: str) -> tuple[int, int, int, int]:
    """Vẽ một mục chú giải: ô màu 18px rồi chữ đen; trả khung OCR giả BAO LUÔN ô màu (lỗi L1 gặp ở trace E6)."""
    draw.rectangle([x, y, x + 18, y + 18], fill=color)
    font = get_font(18)
    draw.text((x + 26, y - 1), text, font=font, fill=(20, 20, 20))
    width = int(font.getlength(text)) if hasattr(font, "getlength") else 9 * len(text)
    return x, y - 3, x + 26 + width, y + 21


def test_parse_bbox() -> None:
    """Hộp hợp lệ ở nhiều dạng được đọc; hộp hỏng bị loại kèm lý do."""
    from src.agent.orchestrator import parse_bbox

    assert parse_bbox([100, 50, 400, 120]) == ([100, 50, 400, 120], None)
    assert parse_bbox("[100.4, 50, 400, 120]") == ([100, 50, 400, 120], None)
    assert parse_bbox({"bbox_2d": [0, 0, 1003, 80]}) == ([0, 0, 1000, 80], None)
    assert parse_bbox(None) == (None, None) and parse_bbox("null") == (None, None)
    for bad in ([400, 50, 100, 120], [10, 10, 2000, 50], [0, 0, 900, 900], [1, 2, 3], "không có"):
        box, reason = parse_bbox(bad)
        assert box is None and reason, bad


def test_layout_box_scales_and_ignores_crops() -> None:
    """Hộp 0-1000 nhân theo ảnh tool nhận; ảnh khác tỉ lệ khung (đã cắt) hoặc ngoài khối with thì không có hộp."""
    img = Image.new("RGB", (1000, 500), "white")
    with use_chart_layout({"legend_bbox": [100, 800, 900, 900], "title_bbox": None}, img):
        assert layout_box("legend", img) == (100, 400, 900, 450)
        assert layout_box("legend", img.resize((500, 250))) == (50, 200, 450, 225)
        assert layout_box("legend", img.crop((0, 0, 300, 300))) is None
        assert layout_box("title", img) is None
    assert layout_box("legend", img) is None
    with use_chart_layout({"legend": ["A"]}, img):
        assert layout_box("legend", img) is None


def test_marker_inside_ocr_box_is_found() -> None:
    """Khung chữ OCR bao luôn ô màu (cam và xám): vẫn lấy đúng màu, khung chữ trong mapping bắt đầu sau ô màu."""
    img = Image.new("RGB", (700, 120), "white")
    draw = ImageDraw.Draw(img)
    box_a = _legend_row(draw, 40, 50, ORANGE, "Ấn Độ")
    box_b = _legend_row(draw, box_a[2] + 40, 50, GRAY, "Ecuador")  # nét chữ mục trước nằm trong cửa sổ tìm
    with fake_ocr({img.size: [Det("Ấn Độ", box_a, 0.9), Det("Ecuador", box_b, 0.9)]}):
        legend_image, _, mapping = annotate_legend(img, legend=["Ấn Độ", "Ecuador"])
        colors = {n: get_marker_rgb(legend_image, mapping, text_of_interest=n) for n in ("Ấn Độ", "Ecuador")}
        on_full = get_marker_rgb(img, mapping, text_of_interest="Ecuador")
    assert colors == {"Ấn Độ": ORANGE, "Ecuador": GRAY} and on_full == GRAY, (colors, on_full)
    dx = mapping.offset[0]
    for idx, (name, tb) in mapping.items():
        assert tb[0] + dx > mapping.markers[idx][2] + dx - 1, (name, tb, mapping.markers[idx])


def test_bordered_swatch_and_split_ocr_line() -> None:
    """Ô màu viền xám dày (hoa gió rose f18) trả màu tô chứ không phải viền; dòng bị OCR tách làm hai vẫn thấy ô màu."""
    navy, teal, border = (63, 76, 138), (42, 120, 142), (51, 51, 51)
    img = Image.new("RGB", (420, 100), "white")
    draw = ImageDraw.Draw(img)
    for y, color in ((20, navy), (60, teal)):
        draw.rectangle([30, y, 76, y + 17], fill=color, outline=border, width=4)  # viền nhiều pixel hơn phần tô
    dets = [Det("Light Breeze", (88, y, 210, y + 18), 0.9) for y in (20,)]
    dets += [Det("Gentle", (88, 60, 145, 78), 0.9), Det("Breeze", (150, 60, 215, 78), 0.9)]
    names = ["Light Breeze", "Gentle Breeze"]
    with fake_ocr({img.size: dets}):
        legend_image, _, mapping = annotate_legend(img, legend=names)
        colors = [get_marker_rgb(legend_image, mapping, text_of_interest=n) for n in names]
    assert colors == [navy, teal] and len(mapping.markers) == 2, (colors, mapping, mapping.markers)


def test_full_image_ocr_fills_markers_missed_in_crop() -> None:
    """Vùng cắt đủ số mục nhưng OCR mất chữ đầu ("Gentle") nên thiếu ô màu: lấy mục đó từ OCR cả ảnh."""
    img = Image.new("RGB", (600, 400), "white")
    draw = ImageDraw.Draw(img)
    box_a = _legend_row(draw, 100, 300, ORANGE, "Light Air")
    box_b = _legend_row(draw, 100, 340, GRAY, "Gentle Breeze")
    meta = {"legend_bbox": [150, 730, 600, 920]}
    with use_chart_layout(meta, img):
        crop = layout_box("legend", img, pad=LEGEND_CROP_PAD)
        dx, dy = crop[0], crop[1]
        size = (crop[2] - dx, crop[3] - dy)
        a = (box_a[0] - dx, box_a[1] - dy, box_a[2] - dx, box_a[3] - dy)
        tail = (box_b[0] - dx + 90, box_b[1] - dy, box_b[2] - dx, box_b[3] - dy)  # chỉ còn "Breeze"
        by_size = {size: [Det("Light Air", a, 0.9), Det("Breeze", tail, 0.9)],
                   img.size: [Det("Light Air", box_a, 0.9), Det("Gentle Breeze", box_b, 0.9)]}
        with fake_ocr(by_size):
            legend_image, _, mapping = annotate_legend(img, legend=["Light Air", "Gentle Breeze"])
            color = get_marker_rgb(legend_image, mapping, text_of_interest="Gentle Breeze")
    assert len(mapping) == 2 and len(mapping.markers) == 2 and color == GRAY, (mapping, mapping.markers, color)


def test_swatch_read_as_letter_before_short_name() -> None:
    """OCR đọc ô màu thành chữ ("m Mỹ"): tên ngắn vẫn tìm được, cả khi không truyền `legend`."""
    img = Image.new("RGB", (300, 60), "white")
    draw = ImageDraw.Draw(img)
    box = _legend_row(draw, 20, 20, ORANGE, "Mỹ")
    with fake_ocr({img.size: [Det("m Mỹ", box, 0.9)]}):
        legend_image, _, mapping = annotate_legend(img, legend=["Mỹ"])
        color = get_marker_rgb(legend_image, mapping, text_of_interest="Mỹ")
        _, _, auto = annotate_legend(img)
    assert color == ORANGE and [v[0] for v in auto.values()] == ["Mỹ"], (mapping, color, auto)


def test_swatch_order_when_ocr_cannot_read() -> None:
    """OCR đọc hỏng chữ ngắn cạnh ô màu (box f15): đủ số ô thì gán tên theo thứ tự; lệch số hoặc mâu thuẫn thì không."""
    colors = [(244, 118, 110), (0, 186, 56), (97, 156, 255)]
    img = Image.new("RGB", (200, 130), "white")
    draw = ImageDraw.Draw(img)
    for i, color in enumerate(colors):
        draw.rectangle([60, 20 + 35 * i, 77, 37 + 35 * i], fill=color, outline=(51, 51, 51), width=2)
        draw.text((88, 20 + 35 * i), f"Q{i + 1}", font=get_font(16), fill=(20, 20, 20))
    meta = {"legend_bbox": [0, 0, 700, 700]}
    big = Image.new("RGB", (280, 185), "white")
    big.paste(img, (0, 0))
    with use_chart_layout(meta, big):
        crop = layout_box("legend", big, pad=(0.03, 0.01, 0.01, 0.01))
        size = (crop[2] - crop[0], crop[3] - crop[1])
        garbage = {size: [Det("Bai", (60, 20, 112, 38), 0.9), Det("EI Q3", (60, 90, 112, 108), 0.9)]}
        out = io.StringIO()
        with fake_ocr(garbage), contextlib.redirect_stdout(out):
            legend_image, _, mapping = annotate_legend(big, legend=["Q1", "Q2", "Q3"])
            got = [get_marker_rgb(legend_image, mapping, text_of_interest=f"Q{i}") for i in (1, 2, 3)]
        assert got == colors and "theo thứ tự" in out.getvalue(), (mapping, got)
        with fake_ocr(garbage):
            _, _, two = annotate_legend(big, legend=["Q1", "Q2"])  # 3 ô, 2 tên
        assert len(two) == 0, two
        with fake_ocr({size: [Det("Q1", (60, 55, 112, 73), 0.9)]}):  # OCR đọc "Q1" cạnh ô thứ hai: thứ tự không khớp
            _, _, clash = annotate_legend(big, legend=["Q1", "Q2", "Q3"])
        assert [v[0] for v in clash.values()] == ["Q1"], clash


def test_annotate_legend_reads_only_layout_region() -> None:
    """Có legend_bbox: OCR trên vùng cắt; tên mục lặp trong tiêu đề không được lấy; mục thiếu hiện ở dải Not found."""
    img = Image.new("RGB", (1000, 500), "white")
    draw = ImageDraw.Draw(img)
    draw.text((200, 20), "Ecuador và Ấn Độ tăng thị phần", font=get_font(22), fill=(20, 20, 20))
    box_a = _legend_row(draw, 150, 450, ORANGE, "Ấn Độ")
    box_b = _legend_row(draw, 450, 450, GRAY, "Ecuador")
    meta = {"legend_bbox": [140, 880, 700, 960]}
    with use_chart_layout(meta, img):
        crop_box = layout_box("legend", img, pad=(0.03, 0.01, 0.01, 0.01))
    cx, cy = crop_box[0], crop_box[1]
    crop_size = (crop_box[2] - crop_box[0], crop_box[3] - crop_box[1])

    def shift(b: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
        return b[0] - cx, b[1] - cy, b[2] - cx, b[3] - cy

    title = Det("Ecuador và Ấn Độ tăng thị phần", (200, 20, 560, 48), 0.99)
    by_size = {img.size: [title, Det("Ấn Độ", box_a, 0.9), Det("Ecuador", box_b, 0.9)],
               crop_size: [Det("Ấn Độ", shift(box_a), 0.9), Det("Ecuador", shift(box_b), 0.9)]}
    with fake_ocr(by_size) as ocr, use_chart_layout(meta, img):
        legend_image, labeled, mapping = annotate_legend(img, legend=["Ấn Độ", "Ecuador", "Việt Nam"])
        _, labeled_ok, _ = annotate_legend(img, legend=["Ấn Độ", "Ecuador"])
        rgb = get_marker_rgb(legend_image, mapping, text_of_interest="Ecuador")
    assert crop_size in ocr.sizes and rgb == GRAY
    assert sorted(v[0] for v in mapping.values()) == ["Ecuador", "Ấn Độ"]
    assert mapping.offset[1] > 300  # vùng chú giải ở đáy ảnh, không kéo lên tận tiêu đề
    assert labeled.height == labeled_ok.height + (14 + 6) + 8  # thêm đúng một dải "Not found"


def test_match_legend_label() -> None:
    """Khớp chính xác trước; sai lệch nhỏ kiểu OCR thì nhận; khác số hoặc mơ hồ thì không chọn."""
    assert match_legend_label("NT2", ["VSH", "NT2", "POW"])[0] == 1
    assert match_legend_label("Nong nghiep", ["Dịch vụ", "Nông nghiệp"])[0] == 1
    assert match_legend_label("Ecuadr", ["Ấn Độ", "Ecuador", "Indonesia"])[0] == 1
    assert match_legend_label("Ứng viên 3", ["Ứng viên 1", "Ứng viên 2", "Ứng viên 4"])[0] is None
    assert match_legend_label("Q1-2025", ["Q1-2024", "Q2-2024"])[0] is None
    assert match_legend_label("Dịch vụ", ["Dịch vụ A", "Dịch vụ B"])[0] is None
    assert digits_compatible("NT2", "NT2, -14%") and not digits_compatible("Q1-2025", "Q1-2024")
    assert digits_compatible("Q1-2025", "Q1-2024 Q2-2024 Q1-2025")


def test_get_marker_rgb_errors() -> None:
    """Mapping rỗng báo lỗi; tên không chắc chắn báo lỗi kèm số thứ tự các mục gần nhất."""
    from src.tools.universal_tools import LegendMapping

    img = Image.new("RGB", (200, 60), "white")
    try:
        get_marker_rgb(img, {}, text_of_interest="A")
        raise AssertionError("phải báo lỗi")
    except ValueError as exc:
        assert "rỗng" in str(exc)
    mapping = LegendMapping({1: ("Ứng viên 1", (30, 10, 120, 30)), 2: ("Ứng viên 2", (30, 35, 120, 55))})
    try:
        get_marker_rgb(img, mapping, text_of_interest="Ứng viên 3")
        raise AssertionError("phải báo lỗi")
    except ValueError as exc:
        assert "#1 'Ứng viên 1'" in str(exc) and "label_of_interest" in str(exc)


def test_clean_chart_image_uses_layout_and_safety_net() -> None:
    """Có hộp: tô đúng hai hộp, không đụng tên trục, không cần OCR. Không có hộp: như cũ. Hộp quá lớn: giữ ảnh gốc."""
    img = Image.new("RGB", (1000, 500), "white")
    draw = ImageDraw.Draw(img)
    draw.rectangle([300, 20, 700, 60], fill=(20, 20, 20))      # tiêu đề
    draw.rectangle([20, 200, 50, 300], fill=(20, 20, 20))      # tên trục tung
    draw.rectangle([400, 150, 480, 400], fill=(30, 90, 220))   # cột
    draw.rectangle([150, 440, 700, 475], fill=(200, 60, 60))   # chú giải
    meta = {"title_bbox": [290, 30, 710, 130], "legend_bbox": [140, 870, 710, 960]}
    with fake_ocr({}, strict=True), use_chart_layout(meta, img):
        out = clean_chart_image(img, title="Tiêu đề", legend=["A"])
    px = out.load()
    assert px[500, 40] == (255, 255, 255) and px[400, 460] == (255, 255, 255)
    assert px[35, 250] == (20, 20, 20) and px[440, 300] == (30, 90, 220)

    with fake_ocr({img.size: []}):  # không có bố cục: OCR như cũ, không thấy gì thì giữ nguyên
        assert clean_chart_image(img, title="Tiêu đề", legend=["A"]).tobytes() == img.tobytes()

    buf = io.StringIO()
    with fake_ocr({}, strict=True), use_chart_layout({"legend_bbox": [0, 0, 1000, 800]}, img), \
            contextlib.redirect_stdout(buf):
        kept = clean_chart_image(img, legend=["A"])
    assert kept.tobytes() == img.tobytes() and "giữ nguyên ảnh gốc" in buf.getvalue()


def test_executor_sets_layout_only_inside_exec() -> None:
    """Executor bọc mỗi khối code trong bố cục của metadata; ngoài khối code không còn bố cục."""
    from src.agent.executor import PythonToolExecutor

    img = Image.new("RGB", (1000, 500), "white")
    ex = PythonToolExecutor(img, metadata={"legend_bbox": [100, 800, 900, 900]}, toolset="none",
                            extra_namespace={"layout_box": layout_box})
    res = ex.execute("box = layout_box('legend', chart_image)\nprint(box)")
    assert res.success and ex.namespace["box"] == (100, 400, 900, 450), res
    assert layout_box("legend", img) is None


def test_two_step_metadata_reads_bboxes() -> None:
    """Lượt đọc trả hộp: hộp hợp lệ vào metadata, hộp hỏng thành None; prompt lượt 2 và prompt agent không chứa hộp."""
    from src.agent.chart_agent import _HIDDEN_METADATA_KEYS
    from src.agent.orchestrator import ChartOrchestrator
    from tests.fakes import ScriptedMLLM

    mllm = ScriptedMLLM([
        '{"title": "Doanh thu", "legend": ["A", "B"], "title_bbox": [200, 20, 800, 80], "legend_bbox": [900, 0, 100, 50]}',
        '{"chart_type": "line", "annotation_type": "unannotated"}',
    ])
    orch = ChartOrchestrator(mllm, lang="vi", two_step_metadata=True)
    meta = orch.extract_metadata(Image.new("RGB", (300, 200), "white"))
    assert meta["title_bbox"] == [200, 20, 800, 80] and meta["legend_bbox"] is None
    assert "title_bbox" in mllm.calls[0][0].text and "title_bbox" not in mllm.calls[1][0].text
    assert {"title_bbox", "legend_bbox"} <= set(_HIDDEN_METADATA_KEYS)
