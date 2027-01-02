"""Kiểm tra bộ chạy thử tool (notebook 00c) bằng ảnh tự vẽ và OCR giả (không model).

Usage:
    python tests/run_tests.py tool_check
"""

from __future__ import annotations

import json
import tempfile
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from PIL import Image, ImageDraw

from src.experiments import tool_check
from src.tools import CHART_TOOLS_NAMESPACE, models_loader
from src.visualization.tool_report import render_tool_report

RED, BLUE = (214, 60, 60), (60, 90, 214)


def _chart() -> Image.Image:
    """Ảnh có hai cột và hai ô chú giải."""
    img = Image.new("RGB", (600, 400), "white")
    draw = ImageDraw.Draw(img)
    draw.rectangle([120, 100, 180, 340], fill=RED)
    draw.rectangle([320, 200, 380, 340], fill=BLUE)
    draw.rectangle([150, 375, 164, 389], fill=RED)
    draw.rectangle([350, 375, 364, 389], fill=BLUE)
    return img


class _FakeOCR:
    """Registry giả: chỉ đọc được chữ trên ảnh đầy đủ, không có SAM."""

    ocr_fallback = None

    def run_ocr(self, image, engine="auto", level="line", min_confidence=0.3):
        if image.size != (600, 400):
            return []
        det = models_loader.OCRDetection
        return [det("Đỏ", (170, 374, 200, 390), 0.9), det("Xanh", (370, 374, 420, 390), 0.9),
                det("2020", (130, 345, 170, 360), 0.9), det("2021", (330, 345, 370, 360), 0.9)]

    def sam_available(self):
        return False

    def effective_device(self):
        return "cpu"

    def clear_cache(self):
        pass


@contextmanager
def _fake_vision():
    original = models_loader._GLOBAL_REGISTRY
    models_loader._GLOBAL_REGISTRY = _FakeOCR()
    try:
        yield
    finally:
        models_loader._GLOBAL_REGISTRY = original


def test_every_chart_tool_is_exercised() -> None:
    """Mỗi loại chỉ chạy tool của nó; gộp lại đủ mọi tool; lỗi tool không làm dừng."""
    seen: set[str] = set()
    with _fake_vision():
        for chart_type in ("bar_chart", "line_chart", "area_chart", "pie_chart", "box", "radar", "heatmap",
                           "multi-axes", "scatter", "bubble", "treemap", "histogram", "rose", "rings"):
            res = tool_check.check_image(_chart(), chart_type, name=chart_type)
            used = {c.tool for c in res.calls}
            key = "ring" if chart_type == "rings" else ""
            assert used <= {t.__name__ for t in tool_check.tools_for(res.family, key)}, (chart_type, used)
            assert ("segment_and_mark" in used) == (chart_type in ("heatmap", "bubble", "treemap", "rings")), chart_type
            seen |= used
            assert all(c.status in tool_check.STATUSES for c in res.calls), chart_type
    assert set(CHART_TOOLS_NAMESPACE) <= seen, set(CHART_TOOLS_NAMESPACE) - seen


def test_statuses_values_and_report() -> None:
    """Trục được giả lập: chiều cao cột đo đúng; trục lỗi thì ghi "error" và báo cáo vẫn ghi được."""
    ticks = ([0.0, 50.0, 100.0], [340, 220, 100])
    meta = {"legend": ["Đỏ", "Xanh"], "x_axis_tickers": ["2020", "2021"], "y_axis_tickers": ["0", "50", "100"]}
    with _fake_vision():
        with mock.patch("src.tools.chart_specific_tools.axis_localizer", return_value=ticks), \
                mock.patch("src.tools.chart_specific_tools._locate_ticker", return_value=(150, None, "test")):
            res = tool_check.check_image(_chart(), "bar_chart", meta, name="bar.png")
        broken = tool_check.check_image(_chart(), "bar_chart", meta, name="broken.png")
    heights = [c for c in res.calls if c.tool == "compute_bar_height" and c.step.startswith("Đỏ")]
    assert heights and heights[0].status == "ok" and abs(float(heights[0].result) - 100) < 2, heights
    colors = [c.result for c in res.calls if c.tool == "get_marker_rgb"]
    assert len(colors) == 2, colors
    axis = [c for c in broken.calls if c.tool == "axis_localizer"]
    assert axis and axis[0].status == "error" and axis[0].trace
    rows = tool_check.result_rows([res, broken])
    assert {r["image"] for r in rows} == {"bar.png", "broken.png"}
    with tempfile.TemporaryDirectory() as tmp:
        html = render_tool_report([res, broken], Path(tmp) / "r.html", info={"lang": "vi"}).read_text(encoding="utf-8")
    assert "axis_localizer" in html and "data:image/jpeg;base64," in html and "LỖI" in html


def test_axis_and_boxplot_sanity_rules() -> None:
    """Luật nghi ngờ: mốc không tuyến tính, sai chiều, thứ tự hộp sai."""
    assert tool_check._check_axis(([0, 50, 100], [300, 200, 100]), "y", None) is None
    assert "tuyến tính" in tool_check._check_axis(([0, 50, 500], [300, 200, 100]), "y", None)
    assert "đơn điệu" in tool_check._check_axis(([0, 50, 100], [100, 200, 300]), "y", None)
    assert "metadata" in tool_check._check_axis(([0, 50, 100], [300, 200, 100]), "y", ["0", "20", "40"])
    assert tool_check._check_boxplot_values({"min": 1, "q1": 2, "median": 3, "q3": 4, "max": 5}) is None
    assert tool_check._check_boxplot_values({"q1": 4, "median": 3}) is not None


def test_select_images_and_metadata_cache() -> None:
    """Mỗi ảnh một mẫu, giới hạn theo loại; metadata ghép theo sample_id."""
    samples = [SimpleNamespace(sample_id=f"{t}{i}", image_path=f"/x/{t}_{i // 2}.png", source=t)
               for t in ("bar_chart", "box") for i in range(6)]
    picked = tool_check.select_images(samples, n_per_type=2)
    assert len(picked) == 4 and len({s.image_path for s in picked}) == 4
    assert [s.image_path for s in tool_check.select_images(samples, only=["box_1"])] == ["/x/box_1.png"]
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "metadata_x.jsonl"
        path.write_text(json.dumps({"sample_id": "bar_chart1", "metadata": {"legend": ["a"]}}) + "\n{cắt dở", encoding="utf-8")
        assert tool_check.load_metadata_cache([path], samples) == {"/x/bar_chart_0.png": {"legend": ["a"]}}


def test_area_chart_runs_exactly_area_tools() -> None:
    """Biểu đồ miền: đúng chuỗi của ví dụ ICL area, không phân đoạn, không đo cột, không làm sạch ảnh."""

    def axis_localizer(image, axis="y", axis_tickers=None):
        return [0.0, 50.0, 100.0], [340, 220, 100]

    tools = tuple(axis_localizer if t.__name__ == "axis_localizer" else t for t in tool_check.TOOLS_BY_FAMILY["area"])
    meta = {"legend": ["Đỏ"], "x_axis_tickers": ["2020"], "chart_type_canonical": "bar_vertical"}
    with _fake_vision(), mock.patch.dict(tool_check.TOOLS_BY_FAMILY, {"area": tools}), \
            mock.patch.object(tool_check, "axis_localizer", axis_localizer), \
            mock.patch("src.tools.chart_specific_tools._locate_ticker", return_value=(150, None, "test")):
        res = tool_check.check_image(_chart(), "area_chart", meta, name="area.png")
    assert res.family == "area"                      # loại theo dataset, không theo metadata
    assert {c.tool for c in res.calls} == {"annotate_legend", "get_marker_rgb", "get_edgepoints", "axis_localizer",
                                           "interpolate_pixel_to_value", "arithmetic"}
    band = [c for c in res.calls if c.tool == "arithmetic"]
    assert band and band[0].status == "ok" and abs(float(band[0].result) - 100) < 2, band
