"""Bố cục biểu đồ (hộp bao tiêu đề, vùng chú giải, mốc trục) do MLLM trích ở bước metadata, truyền NGẦM cho tool.

MLLM trả `metadata["title_bbox"]` / `metadata["legend_bbox"]` dạng [x1, y1, x2, y2] theo thang tương đối 0-1000
(src/prompts/metadata_prompt.py, `BBOX_LINE_*`). Executor bọc mỗi khối code của agent trong `use_chart_layout`, nên
annotate_legend / clean_chart_image biết vùng chú giải và tiêu đề mà model không phải truyền thêm tham số (chữ ký tool
giữ như paper).
`metadata["color_bar_tickers"]` (mốc thang màu) cũng đi đường này cho get_heatmap_cells.
`metadata["x_axis_tickers"]` / `["y_axis_tickers"]` đi cùng đường này: get_bar / compute_bar_height dùng để nhận ra cột
ngang, và get_bar suy vị trí cột theo thứ tự nhãn khi OCR không đọc được nhãn.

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
    """Hộp bao các thành phần và mốc trục của một ảnh biểu đồ.

    Attributes:
        title_bbox: Hộp tiêu đề [x1, y1, x2, y2] thang 0-1000 (None = không có).
        legend_bbox: Hộp vùng chú giải thang 0-1000 (None = không có).
        aspect: Tỉ lệ W/H của ảnh gốc.
        x_tickers: Mốc trục x theo thứ tự trái -> phải (rỗng = không có).
        y_tickers: Mốc trục y (rỗng = không có).
        color_bar_tickers: Mốc thang màu (rỗng = không có).
    """

    title_bbox: tuple[int, int, int, int] | None
    legend_bbox: tuple[int, int, int, int] | None
    aspect: float
    x_tickers: tuple[str, ...] = ()
    y_tickers: tuple[str, ...] = ()
    color_bar_tickers: tuple[str, ...] = ()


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


def _as_tickers(value: Any) -> tuple[str, ...]:
    """Đọc danh sách mốc trục của metadata thành bộ chuỗi (bỏ mốc rỗng).

    Args:
        value: Giá trị trong metadata.

    Returns:
        Bộ mốc; rỗng nếu không phải danh sách.
    """
    if not isinstance(value, (list, tuple)):
        return ()
    return tuple(str(v).strip() for v in value if v is not None and str(v).strip())


def layout_from_metadata(metadata: dict[str, Any] | None, image: Image.Image) -> ChartLayout | None:
    """Dựng bố cục từ metadata và ảnh gốc.

    Args:
        metadata: Metadata đã chuẩn hóa (có thể thiếu khóa bbox).
        image: Ảnh biểu đồ mà hộp được trích trên đó (hoặc ảnh cùng tỉ lệ khung).

    Returns:
        ChartLayout, hoặc None nếu không có hộp lẫn mốc trục.
    """
    meta = metadata or {}
    title, legend = _as_box(meta.get("title_bbox")), _as_box(meta.get("legend_bbox"))
    x_tickers, y_tickers = _as_tickers(meta.get("x_axis_tickers")), _as_tickers(meta.get("y_axis_tickers"))
    color_bar = _as_tickers(meta.get("color_bar_tickers"))
    if title is None and legend is None and not x_tickers and not y_tickers and not color_bar:
        return None
    return ChartLayout(title_bbox=title, legend_bbox=legend, aspect=image.width / max(1, image.height),
                       x_tickers=x_tickers, y_tickers=y_tickers, color_bar_tickers=color_bar)


@contextlib.contextmanager
def use_chart_layout(metadata: dict[str, Any] | None, image: Image.Image) -> Iterator[ChartLayout | None]:
    """Đặt bố cục cho các tool gọi bên trong khối `with`.

    Args:
        metadata: Metadata có `title_bbox` / `legend_bbox` / `x_axis_tickers` / `y_axis_tickers`.
        image: Ảnh biểu đồ gốc.

    Yields:
        Bố cục đang dùng (None nếu metadata không có gì dùng được).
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


def _same_frame(layout: ChartLayout, image: Image.Image) -> bool:
    """Ảnh có cùng khung (tỉ lệ W/H) với ảnh gốc của bố cục không (ảnh đã cắt thì không).

    Args:
        layout: Bố cục.
        image: Ảnh tool đang xử lý.

    Returns:
        True nếu áp được bố cục lên ảnh.
    """
    W, H = image.size
    return W > 0 and H > 0 and abs(W / H - layout.aspect) <= _ASPECT_TOL * layout.aspect


def layout_tickers(axis: str, image: Image.Image) -> tuple[str, ...]:
    """Mốc trục từ metadata, nếu có bố cục và `image` cùng khung với ảnh gốc.

    Args:
        axis: "x" | "y" | "color_bar".
        image: Ảnh tool đang xử lý.

    Returns:
        Bộ mốc (rỗng nếu không dùng được).
    """
    layout = _LAYOUT.get()
    if layout is None or not _same_frame(layout, image):
        return ()
    return {"x": layout.x_tickers, "y": layout.y_tickers, "color_bar": layout.color_bar_tickers}[axis]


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
    if not _same_frame(layout, image):
        return None
    W, H = image.size
    x1 = int(box[0] / _SCALE * W - pad[0] * W)
    y1 = int(box[1] / _SCALE * H - pad[1] * H)
    x2 = int(round(box[2] / _SCALE * W + pad[2] * W))
    y2 = int(round(box[3] / _SCALE * H + pad[3] * H))
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None
    return x1, y1, x2, y2
