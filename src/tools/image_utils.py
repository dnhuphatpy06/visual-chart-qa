"""Tiện ích xử lý ảnh dùng chung cho các công cụ ChartAgent (không gọi mô hình học sâu nào).

Nhóm hàm:
- Chuyển đổi và băm ảnh: `to_rgb_array`, `image_fingerprint`, `resize_max_side`, `upscale_min_side`.
- Màu sắc: `estimate_background_color`, `color_mask`, `foreground_mask`, `dominant_color`.
- Thành phần liên thông và hình học: `connected_components`, `mask_iou`, `bbox_from_mask`,
  `rectangularity`.
- Vẽ chú thích phục vụ tự kiểm chứng trực quan: `get_font`, `draw_label`, `highlight_mask`,
  `add_caption_banner`.

Usage:
    from PIL import Image
    from src.tools.image_utils import to_rgb_array, estimate_background_color, color_mask
    arr = to_rgb_array(Image.open("chart.png"))
    bg = estimate_background_color(arr)
    mask = color_mask(arr, (31, 119, 180), tolerance=30)
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


@dataclass
class Component:
    """Một thành phần liên thông trong mặt nạ nhị phân.

    Attributes:
        label: Nhãn nội bộ của OpenCV.
        bbox: Hộp bao (x, y, w, h) theo pixel.
        area: Số pixel thuộc thành phần.
        centroid: Tâm (cx, cy).
        mask: Mặt nạ bool cùng kích thước ảnh (chỉ thành phần này).
    """

    label: int
    bbox: tuple[int, int, int, int]
    area: int
    centroid: tuple[float, float]
    mask: np.ndarray


def to_rgb_array(image: Image.Image | np.ndarray) -> np.ndarray:
    """Chuyển ảnh PIL (hoặc mảng) sang mảng uint8 HxWx3 hệ màu RGB.

    Args:
        image: Ảnh PIL bất kỳ chế độ màu, hoặc mảng numpy HxW / HxWx3 / HxWx4.

    Returns:
        Mảng numpy uint8 có 3 kênh RGB.
    """
    if isinstance(image, Image.Image):
        if image.mode == "RGBA":
            # Ghép nền trắng cho ảnh có kênh alpha để vùng trong suốt không thành màu đen.
            bg = Image.new("RGB", image.size, (255, 255, 255))
            bg.paste(image, mask=image.split()[3])
            return np.array(bg)
        return np.array(image.convert("RGB"))
    arr = np.asarray(image)
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, axis=-1)
    if arr.shape[-1] == 4:
        arr = arr[..., :3]
    return arr.astype(np.uint8)


def image_fingerprint(image: Image.Image) -> str:
    """Tạo khóa băm ổn định cho ảnh để làm khóa cache (OCR, SAM).

    Args:
        image: Ảnh PIL.

    Returns:
        Chuỗi md5 của kích thước + chế độ màu + dữ liệu pixel.
    """
    h = hashlib.md5()
    h.update(f"{image.size}{image.mode}".encode())
    h.update(image.tobytes())
    return h.hexdigest()


def resize_max_side(image: Image.Image, max_side: int) -> tuple[Image.Image, float]:
    """Thu nhỏ ảnh để cạnh dài nhất không vượt quá `max_side` (giữ tỉ lệ).

    Args:
        image: Ảnh PIL.
        max_side: Độ dài cạnh lớn nhất cho phép (pixel).

    Returns:
        Cặp (ảnh mới, hệ số scale = kích thước mới / kích thước cũ). Hệ số 1.0 nếu không đổi.
    """
    w, h = image.size
    longest = max(w, h)
    if max_side <= 0 or longest <= max_side:
        return image, 1.0
    scale = max_side / float(longest)
    new_size = (max(1, round(w * scale)), max(1, round(h * scale)))
    return image.resize(new_size, Image.LANCZOS), scale


def upscale_min_side(image: Image.Image, min_side: int, max_factor: float = 3.0) -> tuple[Image.Image, float]:
    """Phóng to ảnh nhỏ để cạnh ngắn đạt ít nhất `min_side` (giúp OCR/MLLM đọc chữ nhỏ).

    Args:
        image: Ảnh PIL.
        min_side: Cạnh ngắn tối thiểu mong muốn.
        max_factor: Hệ số phóng tối đa.

    Returns:
        Cặp (ảnh mới, hệ số scale). Hệ số 1.0 nếu ảnh đã đủ lớn.
    """
    w, h = image.size
    shortest = min(w, h)
    if shortest <= 0 or shortest >= min_side:
        return image, 1.0
    scale = min(max_factor, min_side / float(shortest))
    new_size = (max(1, round(w * scale)), max(1, round(h * scale)))
    return image.resize(new_size, Image.LANCZOS), scale


def estimate_background_color(arr: np.ndarray, border: int = 4) -> tuple[int, int, int]:
    """Ước lượng màu nền bằng màu xuất hiện nhiều nhất trên dải viền ảnh.

    Args:
        arr: Mảng RGB HxWx3.
        border: Độ dày dải viền (pixel) dùng để lấy mẫu.

    Returns:
        Bộ (R, G, B) của màu nền.
    """
    h, w = arr.shape[:2]
    b = max(1, min(border, h // 4, w // 4))
    strips = np.concatenate(
        [arr[:b].reshape(-1, 3), arr[-b:].reshape(-1, 3), arr[:, :b].reshape(-1, 3), arr[:, -b:].reshape(-1, 3)]
    )
    quant = (strips // 8).astype(np.int32)
    keys = quant[:, 0] * 1024 + quant[:, 1] * 32 + quant[:, 2]
    values, counts = np.unique(keys, return_counts=True)
    top = values[np.argmax(counts)]
    members = strips[keys == top]
    return tuple(int(c) for c in np.median(members, axis=0))


def color_distance(arr: np.ndarray, rgb: tuple[int, int, int] | list[int]) -> np.ndarray:
    """Tính khoảng cách Euclid trong không gian RGB từ mọi pixel tới một màu.

    Args:
        arr: Mảng RGB HxWx3.
        rgb: Màu tham chiếu (RGBA cũng được, kênh alpha bị bỏ qua).

    Returns:
        Mảng float HxW.
    """
    target = np.array(list(rgb)[:3], dtype=np.float32).reshape(1, 1, 3)
    return np.linalg.norm(arr.astype(np.float32) - target, axis=-1)


def color_mask(arr: np.ndarray, rgb: tuple[int, int, int] | list[int], tolerance: float = 30.0) -> np.ndarray:
    """Tạo mặt nạ các pixel có màu gần `rgb` trong ngưỡng `tolerance`.

    Args:
        arr: Mảng RGB HxWx3.
        rgb: Màu mục tiêu.
        tolerance: Khoảng cách RGB tối đa (0-441).

    Returns:
        Mặt nạ bool HxW.
    """
    return color_distance(arr, rgb) <= float(tolerance)


def foreground_mask(arr: np.ndarray, bg: tuple[int, int, int] | None = None, tolerance: float = 40.0) -> np.ndarray:
    """Tạo mặt nạ các pixel KHÔNG thuộc nền (khác màu nền quá `tolerance`).

    Args:
        arr: Mảng RGB HxWx3.
        bg: Màu nền; None để tự ước lượng.
        tolerance: Ngưỡng khoảng cách màu.

    Returns:
        Mặt nạ bool HxW (True = tiền cảnh).
    """
    bg = bg if bg is not None else estimate_background_color(arr)
    return color_distance(arr, bg) > float(tolerance)


def is_grayish(rgb: tuple[int, int, int] | np.ndarray, sat_thresh: int = 18) -> bool:
    """Kiểm tra màu có gần xám/trắng/đen (độ bão hòa thấp) hay không.

    Args:
        rgb: Bộ màu RGB.
        sat_thresh: Chênh lệch tối đa giữa kênh lớn nhất và nhỏ nhất để coi là xám.

    Returns:
        True nếu màu gần trục xám.
    """
    r, g, b = (int(c) for c in rgb)
    return max(r, g, b) - min(r, g, b) <= sat_thresh


def dominant_color(
    pixels: np.ndarray,
    exclude: list[tuple[int, int, int]] | None = None,
    exclude_tolerance: float = 30.0,
) -> tuple[int, int, int] | None:
    """Tìm màu trội của một tập pixel (lượng tử hóa rồi lấy trung vị của cụm đông nhất).

    Args:
        pixels: Mảng Nx3 (hoặc HxWx3) các pixel RGB.
        exclude: Danh sách màu cần loại (ví dụ màu nền, trắng).
        exclude_tolerance: Ngưỡng khoảng cách để loại.

    Returns:
        Bộ (R, G, B) hoặc None nếu không còn pixel nào sau khi loại.
    """
    px = np.asarray(pixels).reshape(-1, 3).astype(np.int32)
    if px.size == 0:
        return None
    keep = np.ones(len(px), dtype=bool)
    for color in exclude or []:
        dist = np.linalg.norm(px - np.array(color, dtype=np.int32), axis=1)
        keep &= dist > exclude_tolerance
    px = px[keep]
    if len(px) == 0:
        return None
    quant = px // 12
    keys = quant[:, 0] * 10000 + quant[:, 1] * 100 + quant[:, 2]
    values, counts = np.unique(keys, return_counts=True)
    top = values[np.argmax(counts)]
    members = px[keys == top]
    return tuple(int(c) for c in np.median(members, axis=0))


def connected_components(mask: np.ndarray, min_area: int = 1, connectivity: int = 8) -> list[Component]:
    """Tách mặt nạ nhị phân thành các thành phần liên thông.

    Args:
        mask: Mặt nạ bool/uint8 HxW.
        min_area: Bỏ thành phần nhỏ hơn số pixel này.
        connectivity: 4 hoặc 8.

    Returns:
        Danh sách `Component` sắp theo diện tích giảm dần.
    """
    m = mask.astype(np.uint8)
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(m, connectivity=connectivity)
    comps: list[Component] = []
    for lab in range(1, n):
        x, y, w, h, area = (int(v) for v in stats[lab])
        if area < min_area:
            continue
        comps.append(
            Component(
                label=lab,
                bbox=(x, y, w, h),
                area=area,
                centroid=(float(centroids[lab][0]), float(centroids[lab][1])),
                mask=labels == lab,
            )
        )
    comps.sort(key=lambda c: c.area, reverse=True)
    return comps


def bbox_from_mask(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    """Tính hộp bao (x, y, w, h) của các pixel True trong mặt nạ.

    Args:
        mask: Mặt nạ bool HxW.

    Returns:
        Hộp bao hoặc None nếu mặt nạ rỗng.
    """
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    x1, x2, y1, y2 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
    return x1, y1, x2 - x1 + 1, y2 - y1 + 1


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    """Tính IoU (giao trên hợp) giữa hai mặt nạ bool.

    Args:
        a: Mặt nạ thứ nhất.
        b: Mặt nạ thứ hai (cùng kích thước).

    Returns:
        IoU trong [0, 1]; 0 nếu cả hai rỗng.
    """
    union = np.logical_or(a, b).sum()
    if union == 0:
        return 0.0
    return float(np.logical_and(a, b).sum()) / float(union)


def rectangularity(area: int, bbox: tuple[int, int, int, int]) -> float:
    """Tỉ lệ diện tích thực / diện tích hộp bao (1.0 = hình chữ nhật đặc).

    Args:
        area: Diện tích (số pixel).
        bbox: Hộp bao (x, y, w, h).

    Returns:
        Tỉ lệ trong [0, 1].
    """
    _, _, w, h = bbox
    return float(area) / float(max(1, w * h))


def xyxy_to_xywh(box: tuple[float, float, float, float]) -> tuple[int, int, int, int]:
    """Đổi hộp (x_min, y_min, x_max, y_max) sang (x, y, w, h).

    Args:
        box: Hộp dạng góc trên-trái / góc dưới-phải.

    Returns:
        Hộp dạng (x, y, w, h) số nguyên.
    """
    x1, y1, x2, y2 = box
    return int(x1), int(y1), int(max(0, x2 - x1)), int(max(0, y2 - y1))


def union_xyxy(boxes: list[tuple[int, int, int, int]]) -> tuple[int, int, int, int]:
    """Hợp nhiều hộp (x_min, y_min, x_max, y_max) thành một hộp bao chung.

    Args:
        boxes: Danh sách hộp, phải khác rỗng.

    Returns:
        Hộp bao chung.
    """
    return (
        min(b[0] for b in boxes),
        min(b[1] for b in boxes),
        max(b[2] for b in boxes),
        max(b[3] for b in boxes),
    )


def _bundled_fonts() -> list[str]:
    """Đường dẫn font DejaVu đi kèm matplotlib (đủ dấu tiếng Việt, dùng khi hệ thống không cài font).

    Returns:
        Danh sách đường dẫn; rỗng nếu không có matplotlib.
    """
    try:
        import matplotlib
    except ImportError:
        return []
    folder = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    return [str(folder / name) for name in ("DejaVuSans-Bold.ttf", "DejaVuSans.ttf")]


@lru_cache(maxsize=16)
def get_font(size: int = 14) -> ImageFont.ImageFont:
    """Lấy font TrueType (DejaVu nếu có) cỡ `size`, lùi về font mặc định của Pillow.

    Args:
        size: Cỡ chữ (pixel).

    Returns:
        Đối tượng font của Pillow.
    """
    for name in ("DejaVuSans-Bold.ttf", "DejaVuSans.ttf", "arial.ttf", "Arial.ttf", *_bundled_fonts()):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    # Font mặc định của Pillow không có dấu tiếng Việt (chữ thành ô vuông): chỉ là đường lùi cuối cùng
    try:
        return ImageFont.load_default(size=size)  # Pillow >= 10.1
    except TypeError:
        return ImageFont.load_default()


def draw_label(
    draw: ImageDraw.ImageDraw,
    xy: tuple[float, float],
    text: str,
    size: int = 16,
    fill: tuple[int, int, int] = (220, 20, 60),
    outline: tuple[int, int, int] = (255, 255, 255),
) -> None:
    """Vẽ một nhãn chữ có viền tương phản (dễ đọc trên mọi nền) tại vị trí `xy`.

    Args:
        draw: Đối tượng ImageDraw.
        xy: Góc trên-trái của chữ.
        text: Nội dung.
        size: Cỡ chữ.
        fill: Màu chữ.
        outline: Màu viền chữ.
    """
    font = get_font(size)
    x, y = xy
    try:
        draw.text((x, y), text, font=font, fill=fill, stroke_width=2, stroke_fill=outline)
    except TypeError:  # Pillow quá cũ không có stroke
        draw.text((x, y), text, font=font, fill=fill)


HIGHLIGHT_NOTE = "Selected = original color with black outline; everything else is faded."


def highlight_mask(image: Image.Image, mask: np.ndarray, dim_rest: float = 0.65, width: int = 3) -> Image.Image:
    """Làm nổi vùng công cụ đã chọn mà KHÔNG đổi màu của nó: viền đen bên ngoài, phần còn lại làm nhạt.

    Tô màu đè lên vùng chọn khiến model nhìn dải xám thành dải đỏ và tưởng công cụ chọn nhầm. Mảnh vụn nhỏ hơn
    1% mảng lớn nhất (pixel khử răng cưa của chữ, vạch giữa hai dải) không được làm nổi, nếu không viền đen
    sẽ phủ kín chữ.

    Args:
        image: Ảnh gốc.
        mask: Mặt nạ bool cùng kích thước ảnh.
        dim_rest: Mức làm nhạt phần ngoài mặt nạ (0-1).
        width: Bề dày viền (pixel), vẽ NGOÀI vùng chọn để không che nét mảnh.

    Returns:
        Ảnh PIL mới.
    """
    arr = to_rgb_array(image)
    mask = np.asarray(mask, dtype=bool)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        mask = np.isin(labels, 1 + np.flatnonzero(areas >= min(areas.max(), max(30, 0.01 * areas.max()))))
    out = arr.astype(np.float32)
    out[~mask] = out[~mask] * (1 - dim_rest) + 255.0 * dim_rest
    out = np.clip(out, 0, 255).astype(np.uint8)
    grown = cv2.dilate(mask.astype(np.uint8), np.ones((2 * width + 1, 2 * width + 1), np.uint8)).astype(bool)
    out[grown & ~mask] = 0
    return Image.fromarray(out)


def add_caption_banner(image: Image.Image, text: str, size: int = 16) -> Image.Image:
    """Thêm một dải chú thích phía trên ảnh (ví dụ "Bar value: 4.2") để MLLM đọc kết quả.

    Args:
        image: Ảnh gốc.
        text: Nội dung chú thích (có thể nhiều dòng).
        size: Cỡ chữ.

    Returns:
        Ảnh mới cao hơn ảnh gốc, có dải chú thích nền vàng nhạt.
    """
    lines = text.split("\n")
    banner_h = (size + 6) * len(lines) + 8
    out = Image.new("RGB", (image.width, image.height + banner_h), (255, 250, 205))
    out.paste(image.convert("RGB"), (0, banner_h))
    draw = ImageDraw.Draw(out)
    font = get_font(size)
    for i, line in enumerate(lines):
        draw.text((6, 4 + i * (size + 6)), line, font=font, fill=(20, 20, 20))
    return out


def ensure_pil(image: Image.Image | np.ndarray) -> Image.Image:
    """Đảm bảo đầu vào là ảnh PIL RGB (chấp nhận cả mảng numpy).

    Args:
        image: Ảnh PIL hoặc mảng numpy.

    Returns:
        Ảnh PIL chế độ RGB.

    Raises:
        TypeError: Nếu đầu vào không phải ảnh.
    """
    if isinstance(image, Image.Image):
        return image if image.mode == "RGB" else Image.fromarray(to_rgb_array(image))
    if isinstance(image, np.ndarray):
        return Image.fromarray(to_rgb_array(image))
    raise TypeError(f"Cần ảnh PIL.Image hoặc numpy.ndarray, nhận được {type(image).__name__}.")
