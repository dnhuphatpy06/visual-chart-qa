"""Xử lý ảnh cho biểu đồ hộp: gộp hai nửa hộp, vạch trung vị, marker trung bình, điểm ngoại lai, marker không
chữ nhật. Thuần xử lý ảnh, không OCR.

Dùng bởi `get_boxplot` / `compute_boxplot_entity` (src/tools/chart_specific_tools.py). Mọi hàm viết cho hộp
đứng; hộp ngang được chuyển vị ảnh và hộp rồi dùng lại.

Usage:
    from src.tools.boxplot import group_segments
    groups = group_segments([(100, 50, 40, 30), (100, 87, 40, 30)], arr)   # [[0, 1]] nếu khe là vạch trung vị
"""

from __future__ import annotations

import cv2
import numpy as np

from src.tools.image_utils import color_distance, connected_components, dominant_color, estimate_background_color

Box = tuple[int, int, int, int]  # (x, y, w, h)

_TOUCH_GAP = 5            # khe tối đa để coi hai đoạn là liền nhau mà không cần kiểm vạch
_MAX_GAP_FRACTION = 0.015  # bề dày tối đa của vạch trung vị theo chiều cao ảnh
_LINE_COVERAGE = 0.8      # vạch trung vị phủ ít nhất chừng này bề ngang hộp


def transpose_box(box: Box) -> Box:
    """Đổi vai trục x/y của một hộp (x, y, w, h)."""
    x, y, w, h = box
    return (y, x, h, w)


def union_box(boxes: list[Box]) -> Box:
    """Hộp bao của nhiều hộp."""
    x1 = min(b[0] for b in boxes)
    y1 = min(b[1] for b in boxes)
    x2 = max(b[0] + b[2] for b in boxes)
    y2 = max(b[1] + b[3] for b in boxes)
    return (x1, y1, x2 - x1, y2 - y1)


def max_median_gap(height: int) -> int:
    """Khe lớn nhất giữa hai nửa hộp (bề dày vạch trung vị) theo chiều ảnh vuông góc với vạch."""
    return max(_TOUCH_GAP, int(round(_MAX_GAP_FRACTION * height)))


def _column_overlap(a: Box, b: Box) -> float:
    """Phần chồng theo x so với hộp hẹp hơn; 0 khi hai bề rộng khác nhau nhiều (không phải hai nửa một hộp)."""
    overlap = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    narrow, wide = sorted((a[2], b[2]))
    return overlap / narrow if narrow >= 0.8 * wide and narrow > 0 else 0.0


def _halves(a: Box, b: Box, arr: np.ndarray, bg: tuple[int, int, int], max_gap: int) -> bool:
    """Hai đoạn có phải hai nửa của một hộp đứng không: cùng cột và cách nhau bởi một vạch."""
    if _column_overlap(a, b) < 0.6:
        return False
    top, bottom = (a, b) if a[1] <= b[1] else (b, a)
    gap = bottom[1] - (top[1] + top[3])
    if -_TOUCH_GAP <= gap <= _TOUCH_GAP:
        return True
    if not _TOUCH_GAP < gap <= max_gap:
        return False
    x1, x2 = max(a[0], b[0]), min(a[0] + a[2], b[0] + b[2])
    strip = arr[top[1] + top[3]: bottom[1], x1:x2]
    if strip.size == 0:
        return False
    # Vạch trung vị phủ gần hết bề ngang; hai hộp khác nhau cách nhau bởi nền (râu chỉ là một nét hẹp)
    return float((color_distance(strip, bg) > 60).any(axis=0).mean()) >= _LINE_COVERAGE


def group_segments(boxes: list[Box], arr: np.ndarray, vertical: bool = True) -> list[list[int]]:
    """Gộp các đoạn thuộc cùng một boxplot.

    Args:
        boxes: Đoạn hộp (x, y, w, h).
        arr: Ảnh RGB dạng mảng.
        vertical: True với hộp đứng.

    Returns:
        Danh sách nhóm chỉ số; nhóm theo thứ tự trái sang phải (hộp đứng) hoặc trên xuống (hộp ngang).
    """
    if not boxes:
        return []
    if not vertical:
        arr, boxes = arr.transpose(1, 0, 2), [transpose_box(b) for b in boxes]
    bg = estimate_background_color(arr)
    max_gap = max_median_gap(arr.shape[0])
    groups: list[list[int]] = []
    for i in sorted(range(len(boxes)), key=lambda i: (boxes[i][0] + boxes[i][2] / 2.0, boxes[i][1])):
        for group in groups:
            if any(_halves(boxes[i], boxes[j], arr, bg, max_gap) for j in group):
                group.append(i)
                break
        else:
            groups.append([i])

    # Đường viền ngoài của một hộp trùng với hợp hai nửa của nó: gộp các nhóm chồng nhau cùng cỡ
    merged: list[list[int]] = []
    for group in groups:
        a = union_box([boxes[i] for i in group])
        for other in merged:
            b = union_box([boxes[i] for i in other])
            w = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
            h = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
            small, large = sorted((a[2] * a[3], b[2] * b[3]))
            if w > 0 and h > 0 and w * h >= 0.8 * small and small >= 0.5 * large:
                other.extend(group)
                break
        else:
            merged.append(list(group))
    return merged


def are_separate(boxes: list[Box], arr_shape: tuple[int, ...], vertical: bool = True) -> bool:
    """Các hộp có phải nhiều phần tử rời nhau không (không thể là các đoạn của một boxplot).

    Args:
        boxes: Các hộp được truyền vào cùng lúc.
        arr_shape: `arr.shape` của ảnh.
        vertical: True với hộp đứng.

    Returns:
        True khi có hai hộp kề nhau lệch cột hoặc cách xa hơn bề dày vạch trung vị.
    """
    height = arr_shape[0] if vertical else arr_shape[1]
    if not vertical:
        boxes = [transpose_box(b) for b in boxes]
    ordered = sorted(boxes, key=lambda b: b[1])
    for a, b in zip(ordered, ordered[1:]):
        overlap = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
        if overlap < 0.6 * min(a[2], b[2]) or b[1] - (a[1] + a[3]) > max_median_gap(height):
            return True
    return False


def run_center(score: np.ndarray, threshold: float = 0.6) -> float:
    """Tâm của dải hàng có điểm cao chứa hàng cao nhất (đơn vị: chỉ số, mép dải).

    Args:
        score: Tỉ lệ pixel tương phản của từng hàng.
        threshold: Ngưỡng để một hàng thuộc vạch.

    Returns:
        Tọa độ liên tục của tâm vạch tính từ đầu `score`.
    """
    low = high = int(np.argmax(score))
    while low > 0 and score[low - 1] >= threshold:
        low -= 1
    while high < len(score) - 1 and score[high + 1] >= threshold:
        high += 1
    return (low + high + 1) / 2.0


def drop_edge_runs(score: np.ndarray, threshold: float = 0.6) -> np.ndarray:
    """Xóa các dải điểm cao dính mép (phần còn lại của đường viền hộp dày) trước khi tìm vạch trung vị.

    Args:
        score: Tỉ lệ pixel tương phản của từng hàng.
        threshold: Ngưỡng để một hàng thuộc vạch.

    Returns:
        Bản đã xóa; trả nguyên `score` khi ngoài mép không còn hàng nào đạt ngưỡng (trung vị trùng Q1 / Q3).
    """
    out = score.copy()
    for order in (range(len(out)), range(len(out) - 1, -1, -1)):
        for i in order:
            if out[i] < threshold:
                break
            out[i] = 0.0
    return out if out.size and out.max() >= threshold else score


def find_flat_box(arr: np.ndarray, center: float, width: int, vertical: bool = True,
                  skip: list[Box] | None = None) -> Box | None:
    """Hộp suy biến (Q1 = trung vị = Q3): một vạch đậm rộng bằng các hộp khác, nằm tại cột của nhãn.

    Args:
        arr: Ảnh RGB dạng mảng.
        center: Tọa độ nhãn dọc trục hạng mục.
        width: Bề rộng hộp thường gặp trên ảnh.
        vertical: True với hộp đứng.
        skip: Hộp (x, y, w, h) cần bỏ qua (chú giải, tiêu đề), cùng hệ tọa độ ảnh gốc.

    Returns:
        Hộp (x, y, w, h) của vạch trong hệ tọa độ ảnh gốc, hoặc None khi không có đúng một vạch như vậy.
    """
    skip = list(skip or [])
    if not vertical:
        arr, skip = arr.transpose(1, 0, 2), [transpose_box(s) for s in skip]
    height, total = arr.shape[:2]
    half, reach = int(0.4 * width), int(0.75 * width)
    x1, x2, left, right = int(center) - half, int(center) + half, int(center) - reach, int(center) + reach
    if width < 10 or left < 0 or right >= total:
        return None
    column = arr[:, x1:x2]
    bg = dominant_color(column) or estimate_background_color(arr)
    # đậm hẳn so với nền (đen trên nền xám); đường lưới nhạt không lọt
    rows = (color_distance(column, bg) > 150).mean(axis=1) >= 0.95
    # đường trục, khung ảnh kéo dài quá bề rộng hộp thì không phải hộp
    for side in (left, right):
        rows &= color_distance(arr[:, side: side + 1], bg)[:, 0] <= 150
    for sx, sy, sw, sh in skip:
        if sx <= center <= sx + sw:
            rows[max(0, sy): sy + sh] = False
    idx = np.flatnonzero(rows)
    if idx.size == 0:
        return None
    runs = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)
    runs = [r for r in runs if 3 <= len(r) <= max(20, int(0.03 * height))]
    if len(runs) != 1:
        return None
    y, thickness = int(runs[0][0]), len(runs[0])
    middle = y + thickness // 2
    strong = color_distance(arr[middle: middle + 1], bg)[0] > 150
    xa = xb = int(center)
    while xa > left and strong[xa - 1]:
        xa -= 1
    while xb < right and strong[xb + 1]:
        xb += 1
    box = (xa, y, xb - xa + 1, thickness)
    return box if vertical else transpose_box(box)


def find_mean_marker(arr: np.ndarray, box: Box, vertical: bool = True) -> float | None:
    """Vị trí marker giá trị trung bình (×, tam giác, chấm) nằm trong hộp.

    Marker là khối gọn, gần vuông, giữa hộp, khác màu nền hộp. Pixel cùng màu vạch trung vị trên hàng của vạch
    bị bỏ trước, nên marker đè lên vạch bị cắt đôi vẫn ghép lại được.

    Args:
        arr: Ảnh RGB dạng mảng.
        box: Hộp của boxplot (x, y, w, h).
        vertical: True với hộp đứng.

    Returns:
        Tọa độ pixel dọc trục giá trị, hoặc None khi không thấy marker.
    """
    if not vertical:
        arr, box = arr.transpose(1, 0, 2), transpose_box(box)
    x, y, w, h = box
    mx, my = max(3, int(round(0.08 * w))), 3
    inner = arr[y + my: y + h - my, x + mx: x + w - mx]
    if inner.shape[0] < 5 or inner.shape[1] < 5:
        return None
    fill = dominant_color(inner)
    if fill is None:
        return None
    diff = color_distance(inner, fill) > 60
    line_rows = diff.mean(axis=1) >= _LINE_COVERAGE
    if line_rows.any():
        line_color = np.median(inner[line_rows].reshape(-1, 3), axis=0)
        diff[line_rows] &= color_distance(inner[line_rows], tuple(line_color)) > 60
    parts = []
    for comp in connected_components(diff, min_area=4):
        cx, cy, cw, ch = comp.bbox
        # nét râu/viền chạm mép trên, dưới; viền trái phải nằm xa tâm hộp
        if cy == 0 or cy + ch >= inner.shape[0] or cw < 3 or cw > 0.8 * inner.shape[1]:
            continue
        if abs(cx + cw / 2.0 - inner.shape[1] / 2.0) <= 0.3 * w:
            parts.append(comp.bbox)
    if not parts:
        return None
    ux, uy, uw, uh = union_box(parts)
    if uw < 5 or uh < 5 or not 0.5 <= uw / uh <= 2.0:
        return None
    return y + my + uy + uh / 2.0


def _solidity(mask: np.ndarray) -> float:
    """Diện tích viền ngoài chia diện tích bao lồi (≈1 với chấm tròn, thoi, tam giác; thấp với chữ)."""
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 0.0
    contour = max(contours, key=cv2.contourArea)
    hull = cv2.contourArea(cv2.convexHull(contour))
    return float(cv2.contourArea(contour) / hull) if hull > 0 else 0.0


def find_outliers(arr: np.ndarray, box: Box, whisker_top: float, whisker_bottom: float, limit: tuple[float, float],
                  vertical: bool = True, skip: list[Box] | None = None) -> list[float]:
    """Vị trí các điểm nằm ngoài đầu râu trong cột của hộp.

    Args:
        arr: Ảnh RGB dạng mảng.
        box: Hộp của boxplot.
        whisker_top: Pixel đầu râu phía tọa độ nhỏ.
        whisker_bottom: Pixel đầu râu phía tọa độ lớn.
        limit: (pixel nhỏ nhất, pixel lớn nhất) của vùng đồ thị dọc trục giá trị.
        vertical: True với hộp đứng.
        skip: Hộp (x, y, w, h) cần bỏ qua (chú giải, tiêu đề), cùng hệ tọa độ ảnh gốc.

    Returns:
        Danh sách pixel tâm điểm, tăng dần.
    """
    skip = list(skip or [])
    if not vertical:
        arr, box, skip = arr.transpose(1, 0, 2), transpose_box(box), [transpose_box(s) for s in skip]
    x, _y, w, _h = box
    x1, x2 = max(0, x - 2), min(arr.shape[1], x + w + 2)
    found: list[float] = []
    for above, (lo, hi) in ((True, (limit[0], whisker_top - 3)), (False, (whisker_bottom + 4, limit[1]))):
        lo, hi = max(0, int(lo)), min(arr.shape[0], int(hi))
        if hi - lo < 4:
            continue
        crop = arr[lo:hi, x1:x2]
        bg = dominant_color(crop) or estimate_background_color(arr)
        for comp in connected_components(color_distance(crop, bg) > 40, min_area=8):
            cx, cy, cw, ch = comp.bbox
            if cw < 3 or ch < 3 or cw > 0.6 * w or max(cw, ch) > 4 * min(cw, ch):
                continue
            # mảnh bị cắt ở mép phía râu là phần thò ra của hộp hay marker, không phải điểm rời
            if (cy + ch >= hi - lo) if above else (cy == 0):
                continue
            px, py = x1 + cx + cw / 2.0, lo + cy + ch / 2.0
            if any(sx <= px <= sx + sw and sy <= py <= sy + sh for sx, sy, sw, sh in skip):
                continue
            # chấm có vạch cắt ngang chỉ đặc khoảng 0,65; chữ mảnh, rỗng thấp hơn
            if _solidity(comp.mask[cy:cy + ch, cx:cx + cw]) >= 0.6:
                found.append(py)
    return sorted(found)


def marker_boxes(mask: np.ndarray, min_area: int, max_side: int) -> list[tuple[Box, int]]:
    """Marker gọn và lồi nhưng không chữ nhật (thoi, tam giác) trong mặt nạ màu.

    Args:
        mask: Mặt nạ bool của màu cần tìm.
        min_area: Diện tích tối thiểu.
        max_side: Cạnh lớn nhất của một marker.

    Returns:
        Danh sách (hộp, diện tích).
    """
    out: list[tuple[Box, int]] = []
    for comp in connected_components(mask, min_area=min_area):
        x, y, w, h = comp.bbox
        if max(w, h) > max_side or w < 5 or h < 5 or not 0.67 <= w / h <= 1.5:
            continue
        # tỉ lệ chữ nhật từ 0,6 đã được bộ tìm hộp nhận
        if 0.4 <= comp.area / (w * h) < 0.6 and _solidity(comp.mask[y:y + h, x:x + w]) >= 0.9:
            out.append((comp.bbox, comp.area))
    return out
