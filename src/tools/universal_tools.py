"""7 Universal Tools dùng chung cho mọi loại biểu đồ theo Phụ lục F và N.1.2 của ChartAgent."""

from __future__ import annotations

import re
from collections import Counter
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from src.tools.models_loader import get_vision_registry


def annotate_legend(
    image: Image.Image,
    legend: list[str] | set[str] | dict[str, Any] | None = None,
) -> tuple[Image.Image, Image.Image, dict[int, tuple[str, tuple[int, int, int, int]]]]:
    """Định vị vùng chú giải, cắt ảnh và đánh số thứ tự từng mục để Agent tự kiểm chứng."""
    registry = get_vision_registry()
    detections = registry.run_ocr(image, engine="auto")

    target_terms: list[str] = []
    if isinstance(legend, dict):
        target_terms = [str(k).lower() for k in legend.keys()]
    elif isinstance(legend, (list, set, tuple)):
        target_terms = [str(x).lower() for x in legend]

    matched = []
    for det in detections:
        if not target_terms or any(t in det.text.lower() or det.text.lower() in t for t in target_terms):
            matched.append(det)

    # TODO: Tinh chỉnh thuật toán khoanh vùng crop riêng khối legend sát hơn theo bố cục từng biểu đồ
    legend_image = image.copy()
    labeled_legend = legend_image.copy()
    draw = ImageDraw.Draw(labeled_legend)
    bbox_mapping: dict[int, tuple[str, tuple[int, int, int, int]]] = {}

    for idx, det in enumerate(matched, start=1):
        bbox_mapping[idx] = (det.text, det.bbox)
        x1, y1, x2, y2 = det.bbox
        draw.rectangle([x1, y1, x2, y2], outline=(220, 20, 60), width=2)
        draw.text((max(0, x1 - 12), max(0, y1 - 12)), str(idx), fill=(220, 20, 60))

    return legend_image, labeled_legend, bbox_mapping


def get_marker_rgb(
    image: Image.Image,
    bbox_mapping: dict[int, tuple[str, tuple[int, int, int, int]]],
    text_of_interest: str | None = None,
    label_of_interest: int | None = None,
    distance_between_text_and_marker: int = 5,
) -> tuple[int, int, int]:
    """Trích xuất mã màu RGB trội nhất của biểu tượng màu bên cạnh nhãn chú giải."""
    target_bbox: tuple[int, int, int, int] | None = None
    if label_of_interest is not None and label_of_interest in bbox_mapping:
        target_bbox = bbox_mapping[label_of_interest][1]
    elif text_of_interest:
        needle = text_of_interest.lower().strip()
        for _, (txt, bbox) in bbox_mapping.items():
            if needle in txt.lower() or txt.lower() in needle:
                target_bbox = bbox
                break

    if target_bbox is None:
        raise ValueError("Không tìm thấy nhãn chú giải khớp trong bbox_mapping.")

    x1, y1, _, y2 = target_bbox
    h = max(4, y2 - y1)
    # Quét vùng nhỏ ngay bên trái văn bản chú giải để lấy màu marker, bỏ qua màu trắng/đen/xám nền
    patch_x1 = max(0, x1 - distance_between_text_and_marker - h - 10)
    patch_x2 = max(patch_x1 + 1, x1 - distance_between_text_and_marker)
    patch = np.array(image.convert("RGB").crop((patch_x1, y1, patch_x2, y2))).reshape(-1, 3)

    colored = [
        tuple(int(c) for c in px)
        for px in patch
        if not (px[0] > 235 and px[1] > 235 and px[2] > 235)
        and not (px[0] < 25 and px[1] < 25 and px[2] < 25)
    ]
    if not colored:
        return tuple(int(c) for c in np.median(patch, axis=0))
    return Counter(colored).most_common(1)[0][0]


def clean_chart_image(
    image: Image.Image,
    title: str | None = None,
    legend: list[str] | set[str] | dict[str, Any] | None = None,
) -> Image.Image:
    """Che trắng tiêu đề và chú giải khỏi ảnh biểu đồ để tránh nhiễu OCR và phân đoạn."""
    cleaned = image.copy().convert("RGB")
    draw = ImageDraw.Draw(cleaned)
    registry = get_vision_registry()
    detections = registry.run_ocr(cleaned, engine="auto")

    terms: list[str] = []
    if title:
        terms.extend(title.lower().split())
    if isinstance(legend, dict):
        terms.extend(str(k).lower() for k in legend.keys())
    elif isinstance(legend, (list, set, tuple)):
        terms.extend(str(x).lower() for x in legend)

    for det in detections:
        txt = det.text.lower()
        if any(t and (t in txt or txt in t) for t in terms):
            x1, y1, x2, y2 = det.bbox
            draw.rectangle([x1 - 2, y1 - 2, x2 + 2, y2 + 2], fill=(255, 255, 255))
    return cleaned


def segment_and_mark(
    image: Image.Image,
    segmentation_model: str = "SAM",
    min_area: int = 5000,
    iou_thresh_unique: float = 0.90,
    iou_thresh_composite: float = 0.98,
    white_ratio_thresh: float = 0.95,
    remove_background_color: bool = False,
) -> tuple[Image.Image, list[dict[str, Any]]]:
    """Phân đoạn biểu đồ bằng SAM ViT-H, lọc mask nhiễu và vẽ nhãn số thứ tự lên ảnh."""
    if segmentation_model.upper() != "SAM":
        raise NotImplementedError(f"Hiện mới cấu hình SAM mặc định, chưa hỗ trợ '{segmentation_model}'.")

    rgb_arr = np.array(image.convert("RGB"))
    mask_generator = get_vision_registry().get_sam_mask_generator()
    raw_masks = mask_generator.generate(rgb_arr)

    cleaned_masks: list[dict[str, Any]] = []
    for m in sorted(raw_masks, key=lambda x: x["area"], reverse=True):
        if m["area"] < min_area:
            continue
        seg = m["segmentation"]
        region_pixels = rgb_arr[seg]
        white_ratio = float(np.mean(np.all(region_pixels > 240, axis=1)))
        if white_ratio > white_ratio_thresh:
            continue
        # TODO: Bổ sung bước lọc IoU trùng lặp (iou_thresh_unique) và mask tổng hợp (iou_thresh_composite)
        cleaned_masks.append(m)

    labeled = image.copy().convert("RGB")
    draw = ImageDraw.Draw(labeled)
    for idx, m in enumerate(cleaned_masks, start=1):
        x, y, w, h = m["bbox"]
        draw.rectangle([x, y, x + w, y + h], outline=(0, 128, 255), width=2)
        draw.text((x + 4, y + 4), str(idx), fill=(220, 20, 60))

    return labeled, cleaned_masks


def axis_localizer(
    image: Image.Image,
    axis: str = "y",
    axis_threshold: float = 0.20,
    axis_tickers: list[str] | None = None,
) -> tuple[list[float], list[int]]:
    """Định vị trục x, y hoặc right_y và ánh xạ các mốc số sang tọa độ pixel bằng OCR."""
    w, h = image.size
    if axis == "y":
        crop_box = (0, 0, int(w * axis_threshold), h)
    elif axis == "right_y":
        crop_box = (int(w * (1.0 - axis_threshold)), 0, w, h)
    elif axis == "x":
        crop_box = (0, int(h * (1.0 - axis_threshold)), w, h)
    else:
        raise ValueError("Tham số axis chỉ nhận 'x', 'y' hoặc 'right_y'.")

    cropped = image.crop(crop_box)
    detections = get_vision_registry().run_ocr(cropped, engine="auto")

    pairs: list[tuple[float, int]] = []
    offset_x, offset_y = crop_box[0], crop_box[1]
    for det in detections:
        clean_num = re.sub(r"[,%$\s]", "", det.text)
        try:
            val = float(clean_num)
        except ValueError:
            continue
        x1, y1, x2, y2 = det.bbox
        pixel_pos = int((x1 + x2) / 2 + offset_x) if axis == "x" else int((y1 + y2) / 2 + offset_y)
        pairs.append((val, pixel_pos))

    # Sắp xếp tăng dần theo giá trị số
    pairs.sort(key=lambda item: item[0])
    axis_values = [p[0] for p in pairs]
    axis_pixels = [p[1] for p in pairs]
    return axis_values, axis_pixels


def interpolate_pixel_to_value(
    pixel: float,
    axis_values: list[float],
    axis_pixel_positions: list[int],
) -> float:
    """Nội suy tuyến tính tọa độ pixel sang giá trị số thực theo các mốc trục đã biết."""
    if len(axis_values) < 2 or len(axis_values) != len(axis_pixel_positions):
        raise ValueError("Cần ít nhất 2 cặp (giá trị trục, tọa độ pixel) khớp nhau để nội suy.")

    # Hồi quy tuyến tính bậc nhất giúp chống nhiễu nếu 1 mốc OCR bị lệch nhẹ
    coeffs = np.polyfit(np.array(axis_pixel_positions, dtype=float), np.array(axis_values, dtype=float), 1)
    return float(coeffs[0] * float(pixel) + coeffs[1])


def arithmetic(a: float, b: float, operation: str = "percentage") -> float:
    """Thực hiện các phép tính số học chuẩn xác tránh lỗi tính nhẩm của LLM."""
    op = operation.lower().strip()
    if op == "add":
        return float(a + b)
    if op == "subtract":
        return float(a - b)
    if op == "multiply":
        return float(a * b)
    if op == "divide":
        if b == 0:
            raise ValueError("Không thể chia cho 0.")
        return float(a / b)
    if op == "percentage":
        if b == 0:
            raise ValueError("Mẫu số bằng 0 khi tính phần trăm.")
        return float((a / b) * 100.0)
    if op == "ratio":
        if b == 0:
            raise ValueError("Mẫu số bằng 0 khi tính tỉ lệ.")
        return float(a / b)
    raise ValueError(f"Phép toán không hỗ trợ: '{operation}'.")
