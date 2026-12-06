"""9 Chart-specific Tools chuyên biệt theo từng họ biểu đồ theo Phụ lục F và N.1.2."""

from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from src.tools.universal_tools import axis_localizer, interpolate_pixel_to_value


def compute_segment_area(
    image: Image.Image,
    filter_rgb: tuple[int, int, int] | None = None,
    measure: str = "pixels",
    masks: list[dict[str, Any]] | None = None,
    filter_segment: list[int] | None = None,
    color_tolerance: int = 25,
) -> tuple[Image.Image, int]:
    """Tính diện tích vùng biểu đồ (Pie, Treemap) theo pixel màu RGB hoặc theo chỉ số mask SAM."""
    arr = np.array(image.convert("RGB"))
    vis = arr.copy()

    if measure == "pixels":
        if masks is not None and filter_segment:
            combined = np.zeros(arr.shape[:2], dtype=bool)
            for idx in filter_segment:
                if 1 <= idx <= len(masks):
                    combined |= masks[idx - 1]["segmentation"]
            area = int(np.sum(combined))
            vis[combined] = (255, 80, 80)
            return Image.fromarray(vis), area

        if filter_rgb is not None:
            target = np.array(filter_rgb, dtype=int)
            diff = np.linalg.norm(arr.astype(int) - target, axis=-1)
            mask = diff <= color_tolerance
            area = int(np.sum(mask))
            vis[mask] = (255, 80, 80)
            return Image.fromarray(vis), area

        # Đếm toàn bộ pixel không phải nền trắng
        non_white = ~np.all(arr > 240, axis=-1)
        return Image.fromarray(vis), int(np.sum(non_white))

    if measure == "discrete-dots":
        # TODO: Bổ sung đếm thành phần liên thông (connected components) cho biểu đồ dạng chấm rời rạc
        raise NotImplementedError("TODO: Cài đặt chế độ measure='discrete-dots' bằng cv2.connectedComponents.")

    raise ValueError(f"Chế độ đo không hỗ trợ: '{measure}'.")


def get_bar(
    image: Image.Image,
    rgb_of_interest: tuple[int, int, int] | None = None,
    ticker_label: str | None = None,
    segmentation_model: str = "SAM",
    bar_orientation: str = "vertical",
) -> tuple[int, int, int, int] | None:
    """Tìm bounding box (x, y, w, h) của thanh cột khớp màu RGB và nhãn trục."""
    # TODO: Cài đặt đầy đủ pipeline SAM + lọc màu RGB + tìm tọa độ ticker_label bằng OCR và chọn cột gần nhất
    raise NotImplementedError(
        "TODO: Hoàn thiện get_bar() kết hợp segment_and_mark(), lọc màu RGB và đối chiếu nhãn trục OCR."
    )


def compute_bar_height(
    image: Image.Image,
    bar_of_interest: tuple[int, int, int, int],
    bar_orientation: str = "vertical",
    axis_threshold: float = 0.15,
    x_axis_tickers: list[str] | None = None,
    y_axis_tickers: list[str] | None = None,
    x_axis_title: str | None = None,
    y_axis_title: str | None = None,
) -> float:
    """Quy đổi kích thước pixel của thanh cột sang giá trị thực theo trục số."""
    x, y, w, h = bar_of_interest
    if bar_orientation in ("vertical", "vertical-right"):
        axis_name = "y" if bar_orientation == "vertical" else "right_y"
        vals, pixels = axis_localizer(
            image, axis=axis_name, axis_threshold=axis_threshold, axis_tickers=y_axis_tickers
        )
        top_val = interpolate_pixel_to_value(y, vals, pixels)
        bottom_val = interpolate_pixel_to_value(y + h, vals, pixels)
        return float(abs(top_val - bottom_val))

    if bar_orientation == "horizontal":
        vals, pixels = axis_localizer(
            image, axis="x", axis_threshold=axis_threshold, axis_tickers=x_axis_tickers
        )
        left_val = interpolate_pixel_to_value(x, vals, pixels)
        right_val = interpolate_pixel_to_value(x + w, vals, pixels)
        return float(abs(right_val - left_val))

    raise ValueError(f"Hướng thanh cột không hợp lệ: '{bar_orientation}'.")


def get_boxplot(
    image: Image.Image,
    masks: list[dict[str, Any]],
    rgb_of_interest: tuple[int, int, int] | None = None,
    ticker_label: str | None = None,
    box_labels_of_interest: list[int] | None = None,
    boxplot_orientation: str = "vertical",
    axis_threshold: float = 0.15,
) -> list[tuple[int, int, int, int]]:
    """Lọc lấy danh sách bounding box các phân đoạn của boxplot mục tiêu."""
    raise NotImplementedError("TODO: Cài đặt get_boxplot() nếu bộ đánh giá của nhóm có Box Plot.")


def compute_boxplot_entity(
    image: Image.Image,
    boxplot_of_interest: list[tuple[int, int, int, int]],
    boxplot_orientation: str = "vertical",
    entity_of_interest: str = "median",
    axis_threshold: float = 0.15,
    x_axis_tickers: list[str] | None = None,
    y_axis_tickers: list[str] | None = None,
) -> float:
    """Tính các đại lượng thống kê (min, max, median, q1, q3, range, iqr) của boxplot."""
    raise NotImplementedError("TODO: Cài đặt compute_boxplot_entity() cho Box Plot.")


def get_edgepoints(
    image: Image.Image,
    masks: list[dict[str, Any]] | None = None,
    rgb_of_interest: tuple[int, int, int] | None = None,
    ticker_label: str | None = None,
    mask_labels_of_interest: list[int] | None = None,
    chart_orientation: str = "vertical",
    lineplot_get_dot: bool = False,
    axis_threshold: float = 0.15,
) -> list[tuple[int, int]]:
    """Quét vuông góc từ tâm nhãn trục để tìm tọa độ điểm biên trên biểu đồ Line, Area, Scatter."""
    # TODO: Ưu tiên cài đặt công cụ này cho các biểu đồ đường Unannotated từ OWID/OECD trong archive/
    raise NotImplementedError(
        "TODO: Cài đặt get_edgepoints() bằng cách định vị tọa độ ticker_label qua OCR rồi quét cột pixel theo rgb_of_interest."
    )


def get_radial(
    image: Image.Image,
    rgb_of_interest: tuple[int, int, int] | None = None,
    ticker_label: str | None = None,
    segmentation_model: str = "color",
) -> tuple[int, int, int, int]:
    """Lấy tọa độ phân đoạn trên biểu đồ Radial Bar."""
    raise NotImplementedError("TODO: Cài đặt get_radial() nếu bộ đánh giá có Radial Bar.")


def analyze_radial_geometry(
    image: Image.Image,
    contour_of_interest: np.ndarray,
) -> tuple[Image.Image, int, int, float, float]:
    """Xác định tâm, bán kính vòng ngoài và bán kính cực đại của contour trên Radial Bar."""
    raise NotImplementedError("TODO: Cài đặt analyze_radial_geometry() cho Radial Bar.")


def estimate_radial_value(
    image: Image.Image,
    center_x: int,
    center_y: int,
    r_outer: float,
    r_max: float,
    reference_circle_value: float = 100.0,
) -> float:
    """Quy đổi tỉ lệ bán kính trên biểu đồ Radial Bar sang giá trị thực."""
    if r_outer <= 0:
        raise ValueError("Bán kính vòng ngoài r_outer phải lớn hơn 0.")
    return float((r_max / r_outer) * reference_circle_value)
