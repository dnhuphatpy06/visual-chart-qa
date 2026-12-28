"""Kiểm tra các tool thuần tính toán / xử lý ảnh (không OCR, không SAM, không model).

Usage:
    python -m pytest tests/test_pure_tools.py -q
    python tests/run_tests.py
"""

from __future__ import annotations

from PIL import Image

from src.tools import arithmetic, capture_tool_calls, crop, interpolate_pixel_to_value, zoom


def test_arithmetic() -> None:
    """Các phép toán của tool arithmetic."""
    assert arithmetic(30, 120, "percentage") == 25.0
    assert arithmetic(2, 3, "add") == 5
    assert arithmetic(6, 3, "divide") == 2
    try:
        arithmetic(1, 0, "divide")
    except ValueError:
        pass
    else:
        raise AssertionError("chia cho 0 phải ném ValueError")


def test_interpolate_pixel_to_value() -> None:
    """Nội suy tuyến tính pixel -> giá trị (trục y ngược chiều pixel)."""
    assert abs(interpolate_pixel_to_value(50, [0, 100], [100, 0]) - 50) < 1e-6
    assert abs(interpolate_pixel_to_value(25, [0, 50, 100], [100, 50, 0]) - 75) < 1e-6


def test_crop_zoom_and_tracing() -> None:
    """crop/zoom đúng kích thước; lời gọi được ghi vào nhật ký tool với tên tham số."""
    img = Image.new("RGB", (200, 100), "white")
    with capture_tool_calls() as log:
        c = crop(img, (10, 10, 60, 40))
        z = zoom(img, 2, (0, 0, 50, 50))
    assert c.size == (50, 30) and z.size == (100, 100)
    assert [r.name for r in log.calls if r.depth == 1] == ["crop", "zoom"]   # zoom gọi crop lồng bên trong (depth 2)
    assert "box" in str(log.calls[0].args)


def test_interpolate_accepts_percent_labels() -> None:
    """Mốc trục dạng chuỗi "20%" (model lấy thẳng từ metadata) vẫn nội suy được."""
    assert abs(interpolate_pixel_to_value(75, ["0%", "20%", "40%"], [100, 50, 0]) - 10) < 1e-6
    try:
        interpolate_pixel_to_value(1, ["abc", "20%"], [0, 1])
    except ValueError:
        pass
    else:
        raise AssertionError("mốc không phải số phải ném ValueError")


def test_edgepoints_ignore_far_pixels_and_filled_area_dot() -> None:
    """Biên vùng tô không bị chữ cùng màu kéo giãn; lineplot_get_dot chỉ có tác dụng với nét đường."""
    import copy
    from unittest import mock

    from PIL import ImageDraw

    from src.tools import get_edgepoints

    gray = (165, 165, 165)
    img = Image.new("RGB", (600, 400), "white")
    draw = ImageDraw.Draw(img)
    draw.rectangle([50, 150, 550, 250], fill=gray)
    draw.line([(50, 200), (550, 200)], fill=(0, 0, 0), width=2)     # vạch cắt ngang vùng tô
    draw.rectangle([295, 370, 305, 385], fill=gray)                 # "nhãn trục" cùng màu
    line = Image.new("RGB", (600, 400), "white")
    ImageDraw.Draw(line).line([(50, 200), (550, 200)], fill=(200, 0, 0), width=4)
    with mock.patch("src.tools.chart_specific_tools._locate_ticker", return_value=(300, None, "test")):
        edges = get_edgepoints(img, rgb_of_interest=gray, ticker_label="x")
        assert edges == [(300, 150), (300, 250)] and edges[0][1] == 150
        # in ra có nhãn biên (kể cả sau deepcopy của cache tool) để model không đổi nhầm trên/dưới
        for shown in (repr(edges), repr(copy.deepcopy(edges))):
            assert shown.startswith("[TOP (300, 150), BOTTOM (300, 250)]") and "PIXEL" in shown and "interpolate_pixel_to_value" in shown
        assert get_edgepoints(img, rgb_of_interest=gray, ticker_label="x", lineplot_get_dot=True) == [(300, 150), (300, 250)]
        assert len(get_edgepoints(line, rgb_of_interest=(200, 0, 0), ticker_label="x", lineplot_get_dot=True)) == 1


def test_legend_prefers_legend_row_over_title_mentions() -> None:
    """Tên mục lặp lại trong tiêu đề không được lấy thay cho dòng chú giải."""
    from PIL import ImageDraw

    from src.tools import annotate_legend, get_marker_rgb, models_loader

    orange, gray = (244, 164, 44), (172, 172, 172)
    img = Image.new("RGB", (900, 500), "white")
    draw = ImageDraw.Draw(img)
    draw.rectangle([100, 455, 118, 473], fill=orange)
    draw.rectangle([400, 455, 418, 473], fill=gray)
    det = models_loader.OCRDetection
    detections = [det("Ecuador và Ấn Độ liên tục tăng thị phần xuất khẩu tôm", (50, 30, 700, 60), 0.99),
                  det("Ấn Độ", (125, 452, 200, 476), 0.9), det("Ecuador", (425, 452, 520, 476), 0.9)]

    class FakeOCR:
        ocr_fallback = None

        def run_ocr(self, image, engine="auto", level="line", min_confidence=0.3):
            return list(detections)

    original = models_loader._GLOBAL_REGISTRY
    models_loader._GLOBAL_REGISTRY = FakeOCR()
    try:
        legend_image, _, mapping = annotate_legend(img, legend=["Ấn Độ", "Ecuador"])
        colors = {name: get_marker_rgb(legend_image, mapping, text_of_interest=name) for name in ("Ấn Độ", "Ecuador")}
    finally:
        models_loader._GLOBAL_REGISTRY = original
    assert colors["Ấn Độ"] == orange and colors["Ecuador"] == gray, colors


def test_segment_masks_print_compactly() -> None:
    """print(masks) không đổ mảng segmentation vào observation, vẫn giữ màu và vị trí."""
    from PIL import ImageDraw

    from src.tools import segment_and_mark

    img = Image.new("RGB", (300, 200), "white")
    ImageDraw.Draw(img).rectangle([50, 50, 250, 150], fill=(200, 40, 40))
    _, masks = segment_and_mark(img, segmentation_model="color", min_area=1000)
    text = repr(masks)
    assert "rgb" in text and "bbox" in text and "False" not in text and len(text) < 400, text
    assert masks[0]["segmentation"].shape == (200, 300)


def test_ocr_words_group_into_lines_despite_vietnamese_marks() -> None:
    """Từ có dấu nặng có tâm lệch vài pixel vẫn phải ghép đúng thứ tự trái sang phải; hàng khác nhau không bị trộn."""
    from src.tools.models_loader import OCRDetection, group_words_into_lines

    def texts(*words):
        return [d.text for d in group_words_into_lines([OCRDetection(t, box, 0.9) for t, box in words])]

    assert texts(("Việt", (100, 1080, 190, 1122)), ("Nam", (205, 1083, 300, 1113))) == ["Việt Nam"]
    assert texts(("Kinh", (100, 50, 170, 80)), ("tế", (185, 50, 215, 82)), ("Nhà", (230, 49, 300, 81)),
                 ("nước", (315, 53, 400, 79))) == ["Kinh tế Nhà nước"]
    # khoảng trống lớn (hai mục chú giải) thì tách; hai hàng sát nhau thì không trộn
    assert texts(("Ấn", (100, 100, 130, 134)), ("Độ", (140, 100, 175, 138)), ("Ecuador", (300, 103, 420, 130))) == [
        "Ấn Độ", "Ecuador"]
    assert texts(("dòng", (100, 100, 170, 130)), ("một", (180, 104, 240, 134)), ("dòng", (100, 136, 170, 166)),
                 ("hai", (180, 134, 230, 164))) == ["dòng một", "dòng hai"]
