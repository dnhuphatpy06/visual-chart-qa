"""Đọc heatmap: tìm lưới ô, lấy màu từng ô, quy màu sang giá trị theo thang màu. Thuần xử lý ảnh, không OCR.

Dùng bởi tool `get_heatmap_cells` (src/tools/chart_specific_tools.py). Các bước:

1. `find_grid`: vùng màu phẳng lớn nhất -> bỏ hàng tiêu đề cột -> đếm ô theo vị trí đổi màu (khe trắng, đường kẻ,
   mép ô). Lọc trung vị và chỉ giữ đoạn mép dài để chữ số in trong ô không bị tính là ranh giới. Số nhãn từ
   metadata chỉ dùng khi ảnh không tự đếm được.
2. `cell_colors`: trung vị màu phần giữa mỗi ô (chữ số in trong ô chiếm thiểu số nên không làm lệch).
3. `find_color_bar`: dải hẹp, cao, bên phải lưới, đồng màu theo phương ngang (chỉ thang dọc).
4. `tick_marks` + `fit_scale`: vị trí vạch mốc (ghép với mốc của metadata) hoặc mốc OCR -> quan hệ tuyến tính
   pixel -> giá trị.
5. Không có thang màu: `color_order` xếp thứ tự theo sắc màu (hoặc độ sáng); chiều lớn-bé do người gọi chỉ định.

Usage:
    arr = np.asarray(image.convert("RGB"))
    grid = find_grid(arr)
    colors = cell_colors(arr, grid)
    bar = find_color_bar(arr, grid.box)
"""

from __future__ import annotations

import colorsys
from dataclasses import dataclass

import cv2
import numpy as np

# Khoảng cách màu (Euclid RGB) tối đa giữa một ô và điểm gần nhất trên thang màu
MAX_SCALE_DISTANCE = 40.0
_FLAT_SPREAD = 6      # chênh lệch tối đa trong cửa sổ 5x5 để coi là vùng màu phẳng
_EDGE_DIFF = 4        # chênh lệch giữa hai pixel kề để coi là mép ô
_EDGE_FRACTION = 0.06  # tỉ lệ đường quét có mép tại một vị trí để nhận là ranh giới
_MAX_CELLS = 60
_DENOISE = 7          # cỡ lọc trung vị xóa nét chữ số in trong ô trước khi tìm vùng lưới và đếm ô
# Mép ô phải liền một đoạn ít nhất chừng này pixel (nét chữ thì ngắn); thử từ dài đến ngắn cho ô nhỏ
_EDGE_LENGTHS = (19, 9, 1)
_FLAT_TOLERANCE = 1.0  # lệch tối đa mỗi kênh để hai vị trí trên thang màu thuộc cùng một màu
_MIN_BAND = 5          # thang chia bậc: phần lớn thang là các dải một màu dày ít nhất chừng này pixel

# Màu tham chiếu để hiểu `high_color`
COLOR_REFS: dict[str, tuple[int, int, int]] = {
    "red": (220, 50, 50), "orange": (245, 140, 50), "yellow": (250, 220, 70), "green": (70, 170, 90),
    "cyan": (40, 200, 210), "blue": (40, 80, 200), "purple": (130, 60, 160), "pink": (240, 130, 170),
    "white": (255, 255, 255), "black": (0, 0, 0), "dark": (0, 0, 0), "light": (255, 255, 255),
}
_COLOR_ALIASES = {
    "đỏ": "red", "cam": "orange", "vàng": "yellow", "xanh lá": "green", "xanh lục": "green", "xanh lơ": "cyan",
    "xanh dương": "blue", "xanh lam": "blue", "tím": "purple", "hồng": "pink", "trắng": "white", "đen": "black",
    "đậm": "dark", "tối": "dark", "nhạt": "light", "sáng": "light", "darkred": "red", "darkblue": "blue",
    "darkgreen": "green",
}


@dataclass(frozen=True)
class Grid:
    """Lưới ô của heatmap.

    Attributes:
        box: (x1, y1, x2, y2) pixel bao toàn bộ các ô.
        n_rows: Số hàng.
        n_cols: Số cột.
    """

    box: tuple[int, int, int, int]
    n_rows: int
    n_cols: int

    def cell_box(self, row: int, col: int) -> tuple[float, float, float, float]:
        """Hộp (x1, y1, x2, y2) của ô ở hàng `row`, cột `col`.

        Args:
            row: Chỉ số hàng từ trên xuống.
            col: Chỉ số cột từ trái sang.

        Returns:
            Hộp pixel (số thực).
        """
        x1, y1, x2, y2 = self.box
        w, h = (x2 - x1) / self.n_cols, (y2 - y1) / self.n_rows
        return x1 + col * w, y1 + row * h, x1 + (col + 1) * w, y1 + (row + 1) * h


def _runs(flags: np.ndarray) -> list[tuple[int, int]]:
    """Các đoạn True liên tiếp dạng [bắt đầu, kết thúc).

    Args:
        flags: Mảng bool 1 chiều.

    Returns:
        Danh sách đoạn.
    """
    out: list[tuple[int, int]] = []
    start = None
    for i, value in enumerate(list(flags) + [False]):
        if value and start is None:
            start = i
        elif not value and start is not None:
            out.append((start, i))
            start = None
    return out


def _longest(flags: np.ndarray) -> tuple[int, int] | None:
    """Đoạn True dài nhất.

    Args:
        flags: Mảng bool 1 chiều.

    Returns:
        (bắt đầu, kết thúc) hoặc None.
    """
    runs = _runs(flags)
    return max(runs, key=lambda r: r[1] - r[0]) if runs else None


def _plot_box(arr: np.ndarray) -> tuple[int, int, int, int] | None:
    """Hộp của vùng ô màu: thành phần liên thông lớn nhất gồm pixel màu phẳng, không trắng.

    Args:
        arr: Ảnh RGB.

    Returns:
        (x1, y1, x2, y2) hoặc None.
    """
    H, W = arr.shape[:2]
    kernel = np.ones((5, 5), np.uint8)
    spread = (cv2.dilate(arr, kernel).astype(np.int16) - cv2.erode(arr, kernel).astype(np.int16)).max(axis=2)
    flat = (spread <= _FLAT_SPREAD) & (arr.min(axis=2) <= 248)
    # đóng hình thái để nối các ô cách nhau bởi khe trắng / đường kẻ, nhưng không nối sang thang màu
    k = int(np.clip(round(max(H, W) / 120), 13, 17)) | 1
    closed = cv2.morphologyEx(flat.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
    if n < 2:
        return None
    big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, w, h = (int(stats[big, i]) for i in range(4))
    comp = labels[y:y + h, x:x + w] == big
    cols = _longest(comp.mean(axis=0) > 0.6)
    if cols is None:
        return None
    x1, x2 = x + cols[0], x + cols[1]
    rows = _longest(comp[:, cols[0]:cols[1]].mean(axis=1) > 0.6)
    if rows is None:
        return None
    y1, y2 = y + rows[0], y + rows[1]
    # hàng tiêu đề cột: màu còn kéo sang cột nhãn bên trái thì không phải hàng dữ liệu
    if x1 > 40:
        left, inside = arr[:, x1 - 30].astype(np.int16), arr[:, x1 + 5].astype(np.int16)
        header = (left.min(axis=1) < 200) & (np.abs(left - inside).max(axis=1) < _FLAT_SPREAD)
        while y1 + 4 < y2 and header[y1:y1 + 4].mean() > 0.5:
            y1 += 1
    return (x1, y1, x2, y2) if x2 - x1 >= 20 and y2 - y1 >= 20 else None


def _edge_profile(sub: np.ndarray, min_length: int) -> np.ndarray:
    """Tỉ lệ đường quét có mép màu tại từng vị trí dọc theo chiều cột.

    Args:
        sub: Ảnh (hàng, cột, 3).
        min_length: Chỉ tính đoạn mép liền nhau (theo phương vuông góc) dài ít nhất chừng này.

    Returns:
        Mảng độ dài (số cột - 1).
    """
    edges = (np.abs(np.diff(sub.astype(np.int16), axis=1)).max(axis=2) > _EDGE_DIFF).astype(np.uint8)
    if min_length > 1:
        edges = cv2.morphologyEx(edges, cv2.MORPH_OPEN, np.ones((min_length, 1), np.uint8))
    return edges.mean(axis=0)


def _edge_points(profile: np.ndarray, length: int) -> list[float]:
    """Vị trí các ranh giới: gộp mép sát nhau (hai mép của một khe / đường kẻ).

    Args:
        profile: Kết quả `_edge_profile`.
        length: Chiều dài vùng lưới theo trục đang xét.

    Returns:
        Danh sách vị trí, bỏ viền ngoài.
    """
    groups: list[list[float]] = []
    for start, end in _runs(profile > _EDGE_FRACTION):
        mid = (start + end) / 2
        if groups and mid - groups[-1][-1] < 10:
            groups[-1].append(mid)
        else:
            groups.append([mid])
    return [p for p in (float(np.mean(g)) for g in groups) if 8 < p < length - 8]


def _fit_count(points: list[float], length: int) -> int | None:
    """Số ô đều nhỏ nhất sao cho mọi ranh giới nằm đúng chỗ chia và thấy được đa số chỗ chia.

    Args:
        points: Vị trí ranh giới.
        length: Chiều dài vùng lưới.

    Returns:
        Số ô, hoặc None.
    """
    for n in range(2, _MAX_CELLS + 1):
        w = length / n
        if len(points) >= 0.6 * (n - 1) and points and all(
                min(p % w, w - p % w) <= max(3.0, 0.12 * w) for p in points):
            return n
    return None


def _count_cells(arr: np.ndarray, box: tuple[int, int, int, int], axis: str, hint: int | None) -> int | None:
    """Số hàng (axis="rows") hoặc số cột (axis="cols") của lưới.

    Đếm từ ảnh với đoạn mép dài trước (bỏ được nét chữ), ngắn dần cho lưới ô nhỏ. Không đếm được thì nhận số nhãn
    `hint` nếu ít nhất 3/4 chỗ chia theo `hint` có mép màu.

    Args:
        arr: Ảnh RGB đã lọc trung vị.
        box: Hộp lưới.
        axis: "rows" | "cols".
        hint: Số nhãn trên trục (None = không có).

    Returns:
        Số ô, hoặc None.
    """
    x1, y1, x2, y2 = box
    sub = arr[y1:y2, x1:x2]
    if axis == "rows":
        sub = sub.transpose(1, 0, 2)
    length = sub.shape[1]
    for min_length in _EDGE_LENGTHS:
        count = _fit_count(_edge_points(_edge_profile(sub, min_length), length), length)
        if count is not None:
            return count
    if hint and hint >= 1:
        w = length / hint
        tol = int(max(3, 0.12 * w))
        profile = _edge_profile(sub, 1)
        found = [profile[max(0, int(k * w) - tol): int(k * w) + tol + 1].max(initial=0) > _EDGE_FRACTION
                 for k in range(1, hint)]
        if hint == 1 or np.mean(found) >= 0.75:
            return hint
    return None


def find_grid(arr: np.ndarray, row_hint: int | None = None, col_hint: int | None = None) -> Grid | None:
    """Tìm lưới ô của heatmap.

    Args:
        arr: Ảnh RGB.
        row_hint: Số nhãn hàng (dùng khi ảnh không tự đếm được).
        col_hint: Số nhãn cột.

    Returns:
        Grid, hoặc None nếu không tìm được lưới.
    """
    arr = cv2.medianBlur(arr, _DENOISE)
    box = _plot_box(arr)
    if box is None:
        return None
    n_rows = _count_cells(arr, box, "rows", row_hint)
    n_cols = _count_cells(arr, box, "cols", col_hint)
    if n_rows is None or n_cols is None:
        return None
    return Grid(box, n_rows, n_cols)


def cell_colors(arr: np.ndarray, grid: Grid) -> np.ndarray:
    """Màu trung vị phần giữa của từng ô.

    Args:
        arr: Ảnh RGB.
        grid: Lưới.

    Returns:
        Mảng (số hàng, số cột, 3).
    """
    out = np.zeros((grid.n_rows, grid.n_cols, 3))
    for r in range(grid.n_rows):
        for c in range(grid.n_cols):
            x1, y1, x2, y2 = grid.cell_box(r, c)
            w, h = x2 - x1, y2 - y1
            patch = arr[int(y1 + 0.2 * h): int(y2 - 0.2 * h) + 1, int(x1 + 0.2 * w): int(x2 - 0.2 * w) + 1]
            out[r, c] = np.median(patch.reshape(-1, 3), axis=0)
    return out


def find_color_bar(arr: np.ndarray, box: tuple[int, int, int, int]) -> tuple[int, int, int, int] | None:
    """Tìm thang màu dọc bên phải lưới.

    Args:
        arr: Ảnh RGB.
        box: Hộp lưới.

    Returns:
        (x1, y1, x2, y2) phần lõi đồng màu của thang, hoặc None.
    """
    H, W = arr.shape[:2]
    left = box[2] + 10
    if W - left < 10:
        return None
    mask = np.pad((arr[:, left:].min(axis=2) < 248).astype(np.uint8), 60)
    # đóng theo phương dọc: thang phân kỳ có đoạn giữa gần trắng
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((41, 1), np.uint8))[60:-60, 60:-60]
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    best = None
    for i in range(1, n):
        x, y, w, h = (int(stats[i, k]) for k in range(4))
        if h <= 0.3 * H or w >= 0.12 * W:
            continue
        cols = _longest((labels[y:y + h, x:x + w] == i).mean(axis=0) > 0.8)
        if cols is None or cols[1] - cols[0] < 8:
            continue
        x1, x2 = left + x + cols[0], left + x + cols[1]
        if y + 3 >= y + h - 3:
            continue
        profile = arr[y + 3: y + h - 3, x1:x2].astype(np.int16)
        ref = profile[:, (x2 - x1) // 3]
        same = _longest(np.abs(profile - ref[:, None, :]).max(axis=2).mean(axis=0) < 6)
        if same is None or same[1] - same[0] < 6:
            continue
        x1, x2 = x1 + same[0], x1 + same[1]
        strip = arr[y + 3: y + h - 3, x1:x2].astype(float)
        if strip.std(axis=1).mean() < 8 and strip.mean(axis=1).std(axis=0).max() > 15:
            if best is None or h > best[3] - best[1]:
                best = (x1, y, x2, y + h)
    return best


def bar_strip(arr: np.ndarray, bar: tuple[int, int, int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Hồ sơ màu dọc thang màu (bỏ viền hai đầu).

    Args:
        arr: Ảnh RGB.
        bar: Hộp thang màu.

    Returns:
        (tọa độ y, màu tại mỗi y).
    """
    x1, y1, x2, y2 = bar
    inner = arr[y1 + 2: y2 - 2, x1:x2]
    return np.arange(y1 + 2, y2 - 2), np.median(inner, axis=1)


def bar_outer_edge(arr: np.ndarray, bar: tuple[int, int, int, int]) -> int:
    """Cột đầu tiên bên phải thang màu đã hết phần thang và viền.

    Args:
        arr: Ảnh RGB.
        bar: Hộp thang màu.

    Returns:
        Hoành độ.
    """
    _x1, y1, x2, y2 = bar
    x = x2
    while x < arr.shape[1] - 1 and (arr[y1:y2, x].min(axis=1) < 235).mean() > 0.6:
        x += 1
    return x


def tick_marks(arr: np.ndarray, bar: tuple[int, int, int, int]) -> tuple[list[float], int]:
    """Tung độ các vạch mốc CHÍNH (dài) ngay bên phải thang màu, kèm độ dài vạch.

    Args:
        arr: Ảnh RGB.
        bar: Hộp thang màu.

    Returns:
        (tung độ từ trên xuống, độ dài vạch dài nhất); ([], 0) nếu không có vạch.
    """
    H, W = arr.shape[:2]
    x = bar_outer_edge(arr, bar)
    gray = arr.mean(axis=2)
    _x1, y1, _x2, y2 = bar
    top = max(0, y1 - 4)
    lengths = []
    for y in range(top, min(H, y2 + 4)):
        n = 0
        while n < 20 and x + n < W and gray[y, x + n] < 170:
            n += 1
        lengths.append(n)
    ticks = []
    for start, end in _runs(np.array(lengths) >= 2):
        if end - start <= 6:  # vạch mốc mảnh; đoạn dày là chữ sát thang
            ticks.append((top + (start + end - 1) / 2, max(lengths[start:end])))
    if not ticks:
        return [], 0
    longest = max(length for _y, length in ticks)
    return [y for y, length in ticks if length >= 0.75 * longest], longest


def fit_scale(pairs: list[tuple[float, float]], tol_px: float = 8.0) -> tuple[float, float] | None:
    """Khớp value = a * y + b cho thang dọc (a < 0: trên lớn, dưới bé), bỏ mốc lạc (vd OCR mất dấu trừ).

    Args:
        pairs: Các cặp (giá trị, tung độ).
        tol_px: Sai lệch tối đa tính theo pixel.

    Returns:
        (a, b), hoặc None nếu dưới hai mốc hay dưới 60% số mốc nhất quán.
    """
    if len(pairs) < 2:
        return None
    values = np.array([p[0] for p in pairs], dtype=float)
    ys = np.array([p[1] for p in pairs], dtype=float)
    best = np.zeros(len(pairs), dtype=bool)
    for i in range(len(pairs)):
        for j in range(len(pairs)):
            if ys[j] <= ys[i] or values[j] >= values[i]:
                continue
            a = (values[j] - values[i]) / (ys[j] - ys[i])
            b = values[i] - a * ys[i]
            inliers = np.abs(ys - (values - b) / a) <= tol_px
            if inliers.sum() > best.sum():
                best = inliers
    if best.sum() < 2 or best.sum() < 0.6 * len(pairs):
        return None
    a, b = np.polyfit(ys[best], values[best], 1)
    return float(a), float(b)


def _band_centres(strip: np.ndarray) -> np.ndarray:
    """Với mỗi vị trí trên thang màu: chỉ số giữa của dải cùng màu chứa nó.

    Thang chia bậc tô cả một bậc bằng một màu; đọc ở giữa bậc thì sai số nhỏ nhất. Bậc ngoài cùng
    có thể dính liền mũi tên nối dài (`extend` của matplotlib) nên dải quá dài được cắt về bề dày
    một bậc, tính từ phía giáp bậc kế bên.
    """
    n = len(strip)
    runs: list[tuple[int, int]] = []
    start = 0
    for i in range(1, n + 1):
        if i == n or np.abs(strip[i] - strip[start]).max() > _FLAT_TOLERANCE:
            runs.append((start, i))
            start = i
    lengths = np.array([b - a for a, b in runs])
    typical = int(np.median(np.repeat(lengths, lengths)))  # bề dày dải chứa pixel "điển hình"

    centres = np.empty(n)
    for a, b in runs:
        low, high = a, b
        if typical >= _MIN_BAND and b - a > 1.5 * typical:
            above = np.linalg.norm(strip[a - 1] - strip[a]) if a > 0 else np.inf
            below = np.linalg.norm(strip[b] - strip[a]) if b < n else np.inf
            if above <= below:
                high = a + typical
            else:
                low = b - typical
        centres[a:b] = (low + high - 1) / 2
    return centres


def match_to_bar(colors: np.ndarray, ys: np.ndarray, strip: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Tung độ trên thang màu gần nhất với mỗi ô.

    Args:
        colors: Màu ô (hàng, cột, 3).
        ys: Tung độ dọc thang.
        strip: Màu thang tại mỗi tung độ.

    Returns:
        (tung độ khớp, khoảng cách màu), cùng cỡ (hàng, cột).
    """
    strip = strip.astype(float)
    dist = np.linalg.norm(colors[:, :, None, :] - strip[None, None, :, :], axis=3)
    return ys[0] + _band_centres(strip)[dist.argmin(axis=2)], dist.min(axis=2)


def color_name(rgb: np.ndarray | tuple[int, int, int]) -> str:
    """Tên màu thô (tiếng Anh, khớp khóa `COLOR_REFS`).

    Args:
        rgb: Màu.

    Returns:
        Tên màu.
    """
    h, l, s = colorsys.rgb_to_hls(*(float(v) / 255 for v in rgb))
    if l > 0.93:
        return "white"
    if l < 0.1:
        return "black"
    if s < 0.15:
        return "light" if l > 0.5 else "dark"
    for limit, name in ((0.04, "red"), (0.11, "orange"), (0.19, "yellow"), (0.45, "green"), (0.54, "cyan"),
                        (0.7, "blue"), (0.83, "purple"), (0.95, "pink")):
        if h < limit:
            return name
    return "red"


def color_order(colors: np.ndarray) -> np.ndarray:
    """Vị trí 0-1 của mỗi ô trên dải màu suy từ chính các ô (chiều chưa xác định).

    Sắc màu trải rộng (vd xanh - vàng - đỏ) thì xếp theo sắc; thang một màu thì xếp theo độ sáng.

    Args:
        colors: Màu ô (hàng, cột, 3).

    Returns:
        Mảng (hàng, cột) trong [0, 1].
    """
    flat = colors.reshape(-1, 3) / 255.0
    hls = np.array([colorsys.rgb_to_hls(*c) for c in flat])
    hue = np.where(hls[:, 0] > 0.8, hls[:, 0] - 1, hls[:, 0])  # đỏ nằm quanh 0
    saturated = hls[:, 2] > 0.2
    key = hue if saturated.mean() > 0.8 and np.ptp(hue[saturated]) > 0.12 else hls[:, 1]
    span = float(np.ptp(key))
    norm = (key - key.min()) / span if span > 1e-9 else np.zeros_like(key)
    return norm.reshape(colors.shape[:2])


def normalize_color_name(name: str) -> str:
    """Đưa `high_color` về khóa của `COLOR_REFS`.

    Args:
        name: Tên màu tiếng Anh hoặc tiếng Việt.

    Returns:
        Khóa chuẩn.

    Raises:
        ValueError: Tên màu không nhận ra.
    """
    key = " ".join(str(name).strip().lower().split())
    key = _COLOR_ALIASES.get(key, _COLOR_ALIASES.get(key.replace(" ", ""), key))
    if key not in COLOR_REFS:
        raise ValueError(f"high_color không hợp lệ: {name!r}. Chọn một trong: {', '.join(sorted(COLOR_REFS))}.")
    return key


class Labelled(dict):
    """Dict theo nhãn; truy cập nhãn không có thì báo các nhãn đang có."""

    def __missing__(self, key):
        raise KeyError(f"không có nhãn {key!r}; chọn trong {list(self)}")


class HeatmapTable(dict):
    """Kết quả `get_heatmap_cells`; `print` ra dạng bảng gọn để không bị cắt trong observation."""

    def __repr__(self) -> str:
        cols = self["cols"]
        lines = [f"source={self['source']} | compare_within={self['compare_within']}", "cols: " + " | ".join(cols)]
        for row in self["rows"]:
            cells = " ".join("-" if self["values"][row][c] is None else f"{self['values'][row][c]:g}" for c in cols)
            lines.append(f"{row}: {cells}")
        if self.get("note"):
            lines.append("note: " + self["note"])
        return "\n".join(lines)

    __str__ = __repr__
