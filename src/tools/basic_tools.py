"""Công cụ xử lý ảnh thông thường (không dùng mô hình) cho ablation ReAct + tool ảnh cơ bản."""

from __future__ import annotations

from PIL import Image


def crop(image: Image.Image, box: tuple[int, int, int, int]) -> Image.Image:
    """Cắt ảnh theo hộp (x1, y1, x2, y2) tính bằng pixel; tọa độ được giới hạn trong ảnh."""
    w, h = image.size
    x1, y1, x2, y2 = box
    x1, x2 = sorted((max(0, int(x1)), min(w, int(x2))))
    y1, y2 = sorted((max(0, int(y1)), min(h, int(y2))))
    if x2 - x1 < 2 or y2 - y1 < 2:
        raise ValueError(f"Hộp cắt không hợp lệ so với ảnh {w}x{h}: {box}")
    return image.crop((x1, y1, x2, y2))


def zoom(image: Image.Image, factor: float = 2.0, box: tuple[int, int, int, int] | None = None) -> Image.Image:
    """Phóng to ảnh (hoặc vùng `box`) theo hệ số `factor` (tối đa 4)."""
    if factor <= 0:
        raise ValueError("factor phải > 0")
    factor = min(float(factor), 4.0)
    region = crop(image, box) if box is not None else image
    return region.resize((int(region.width * factor), int(region.height * factor)), Image.LANCZOS)


BASIC_TOOLS_NAMESPACE = {"crop": crop, "zoom": zoom}
