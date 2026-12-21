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
