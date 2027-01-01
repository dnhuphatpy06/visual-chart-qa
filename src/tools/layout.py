"""Bố cục biểu đồ (hộp bao tiêu đề, vùng chú giải) do MLLM trích ở bước metadata, truyền NGẦM cho tool.

MLLM trả `metadata["title_bbox"]` / `metadata["legend_bbox"]` dạng [x1, y1, x2, y2] theo thang tương đối 0-1000
(src/prompts/metadata_prompt.py, `BBOX_LINE_*`). Executor bọc mỗi khối code của agent trong `use_chart_layout`, nên
annotate_legend / clean_chart_image biết vùng chú giải và tiêu đề mà model không phải truyền thêm tham số (chữ ký tool
giữ như paper).

- Tọa độ tương đối không phụ thuộc cỡ ảnh: ảnh gửi MLLM (processor tự thu nhỏ) và ảnh đưa vào tool
  (`tool_image_max_side`) cùng tỉ lệ khung, nên chỉ cần nhân với W/H của ảnh tool nhận.
- `layout_box` chỉ trả hộp khi tỉ lệ khung của ảnh truyền vào lệch không quá `_ASPECT_TOL` so với ảnh gốc: ảnh đã cắt
  (vd `legend_image`) không bao giờ bị áp hộp sai chỗ.
- Ngoài executor (UI test, tool_check) không có bố cục nào: tool chạy như cũ, hoặc bọc `use_chart_layout` với hộp nhập tay.

Usage:
    from src.tools.layout import use_chart_layout, layout_box
    with use_chart_layout({"legend_bbox": [100, 880, 900, 960]}, chart_image):
        box = layout_box("legend", chart_image)   # (x1, y1, x2, y2) pixel trên chart_image
"""

from __future__ import annotations

import contextlib
import contextvars
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

from PIL import Image

# Lệch tỉ lệ khung tối đa (tương đối) để coi ảnh là cùng khung với ảnh gốc
_ASPECT_TOL = 0.02
_SCALE = 1000.0


@dataclass(frozen=True)
class ChartLayout:
    """Hộp bao các thành phần của một ảnh biểu đồ.

    Attributes:
        title_bbox: Hộp tiêu đề [x1, y1, x2, y2] thang 0-1000 (None = không có).
        legend_bbox: Hộp vùng chú giải thang 0-1000 (None = không có).
        aspect: Tỉ lệ W/H của ảnh gốc.
    """

    title_bbox: tuple[int, int, int, int] | None
    legend_bbox: tuple[int, int, int, int] | None
    aspect: float


_LAYOUT: contextvars.ContextVar[ChartLayout | None] = contextvars.ContextVar("_LAYOUT", default=None)


def _as_box(value: Any) -> tuple[int, int, int, int] | None:
    """Đọc hộp 0-1000 đã chuẩn hóa (list/tuple 4 số hợp lệ), ngược lại None.

    Args:
        value: Giá trị trong metadata.

    Returns:
        Hộp hoặc None.
    """
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return None
    try:
        x1, y1, x2, y2 = (int(round(float(v))) for v in value)
    except (TypeError, ValueError):
        return None
    if not (0 <= x1 < x2 <= _SCALE and 0 <= y1 < y2 <= _SCALE):
        return None
    return x1, y1, x2, y2


def layout_from_metadata(metadata: dict[str, Any] | None, image: Image.Image) -> ChartLayout | None:
    """Dựng bố cục từ metadata và ảnh gốc.

    Args:
        metadata: Metadata đã chuẩn hóa (có thể thiếu khóa bbox).
        image: Ảnh biểu đồ mà hộp được trích trên đó (hoặc ảnh cùng tỉ lệ khung).

    Returns:
        ChartLayout, hoặc None nếu không có hộp nào.
    """
    meta = metadata or {}
    title, legend = _as_box(meta.get("title_bbox")), _as_box(meta.get("legend_bbox"))
    if title is None and legend is None:
        return None
    return ChartLayout(title_bbox=title, legend_bbox=legend, aspect=image.width / max(1, image.height))


@contextlib.contextmanager
def use_chart_layout(metadata: dict[str, Any] | None, image: Image.Image) -> Iterator[ChartLayout | None]:
    """Đặt bố cục cho các tool gọi bên trong khối `with`.

    Args:
        metadata: Metadata có `title_bbox` / `legend_bbox`.
        image: Ảnh biểu đồ gốc.

    Yields:
        Bố cục đang dùng (None nếu metadata không có hộp nào).
    """
    layout = layout_from_metadata(metadata, image)
    token = _LAYOUT.set(layout)
    try:
        yield layout
    finally:
        _LAYOUT.reset(token)


def current_layout() -> ChartLayout | None:
    """Bố cục đang đặt (None ngoài `use_chart_layout`).

    Returns:
        ChartLayout hoặc None.
    """
    return _LAYOUT.get()


def layout_box(
    name: str,
    image: Image.Image,
    pad: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0),
) -> tuple[int, int, int, int] | None:
    """Hộp pixel của một thành phần trên `image`, nếu có bố cục và `image` cùng khung với ảnh gốc.

    Args:
        name: "title" | "legend".
        image: Ảnh tool đang xử lý.
        pad: Đệm (trái, trên, phải, dưới) theo tỉ lệ của W (trái/phải) và H (trên/dưới).

    Returns:
        (x1, y1, x2, y2) pixel, đã kẹp trong ảnh; None nếu không dùng được.
    """
    layout = _LAYOUT.get()
    if layout is None:
        return None
    box = layout.title_bbox if name == "title" else layout.legend_bbox if name == "legend" else None
    if box is None:
        return None
    W, H = image.size
    if W <= 0 or H <= 0 or abs(W / H - layout.aspect) > _ASPECT_TOL * layout.aspect:
        return None
    x1 = int(box[0] / _SCALE * W - pad[0] * W)
    y1 = int(box[1] / _SCALE * H - pad[1] * H)
    x2 = int(round(box[2] / _SCALE * W + pad[2] * W))
    y2 = int(round(box[3] / _SCALE * H + pad[3] * H))
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None
    return x1, y1, x2, y2
