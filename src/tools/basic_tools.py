"""Công cụ xử lý ảnh thông thường (không dùng mô hình) cho ablation "ReAct + tool ảnh cơ bản".

Paper (mục 5.4) so sánh ChartAgent với ReAct dùng các thao tác ảnh tự nhiên như cắt (crop) và
phóng to (zoom) để chứng minh công cụ chuyên cho biểu đồ mới là yếu tố quyết định. Hai công cụ
này được nạp vào executor khi `toolset = "basic"` (thí nghiệm E5).

Usage:
    from PIL import Image
    from src.tools.basic_tools import crop, zoom
    img = Image.open("chart.png")
    part = crop(img, (100, 50, 400, 300))     # hộp (x1, y1, x2, y2)
    big = zoom(img, factor=2.0, box=(100, 50, 400, 300))
"""

from __future__ import annotations

from PIL import Image

from src.tools.image_utils import ensure_pil
from src.tools.tracing import chart_tool


@chart_tool("basic")
def crop(image: Image.Image, box: tuple[int, int, int, int]) -> Image.Image:
    """Cắt ảnh theo hộp (x1, y1, x2, y2) tính bằng pixel; tọa độ được kẹp trong biên ảnh.

    Args:
        image: Ảnh PIL.
        box: Hộp (x1, y1, x2, y2) — góc trên-trái và góc dưới-phải.

    Returns:
        Ảnh đã cắt.

    Raises:
        ValueError: Nếu hộp sau khi kẹp quá nhỏ (< 2 pixel mỗi chiều).
    """
    image = ensure_pil(image)
    w, h = image.size
    x1, y1, x2, y2 = box
    x1, x2 = sorted((max(0, int(x1)), min(w, int(x2))))
    y1, y2 = sorted((max(0, int(y1)), min(h, int(y2))))
    if x2 - x1 < 2 or y2 - y1 < 2:
        raise ValueError(f"Hộp cắt không hợp lệ so với ảnh {w}x{h}: {box}")
    return image.crop((x1, y1, x2, y2))


@chart_tool("basic")
def zoom(image: Image.Image, factor: float = 2.0, box: tuple[int, int, int, int] | None = None) -> Image.Image:
    """Phóng to ảnh (hoặc vùng `box`) theo hệ số `factor` (tối đa 4).

    Args:
        image: Ảnh PIL.
        factor: Hệ số phóng (> 0, bị giới hạn ở 4).
        box: Vùng cần phóng (x1, y1, x2, y2); None = cả ảnh.

    Returns:
        Ảnh đã phóng to.

    Raises:
        ValueError: Nếu `factor` <= 0.
    """
    if factor <= 0:
        raise ValueError("factor phải > 0")
    factor = min(float(factor), 4.0)
    region = crop(image, box) if box is not None else ensure_pil(image)
    return region.resize((max(1, int(region.width * factor)), max(1, int(region.height * factor))), Image.LANCZOS)


BASIC_TOOLS_NAMESPACE = {"crop": crop, "zoom": zoom}
