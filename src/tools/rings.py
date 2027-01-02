"""Đọc biểu đồ tròn / vành khuyên: tìm tâm và bán kính, tách từng vòng, đo góc từng múi. Thuần xử lý ảnh, không OCR.

Dùng bởi tool `get_ring_sectors` (src/tools/chart_specific_tools.py). Các bước:

1. `find_bands`: vùng khác nền -> đóng/mở hình thái (lấp khe trắng giữa múi, bỏ nét chữ) -> khớp đường tròn vào viền
   ngoài và lỗ giữa của mỗi mảng lớn. Các đường tròn đồng tâm thuộc một biểu đồ; nhiều biểu đồ xếp trái -> phải.
2. `split_band`: hai vòng dính nhau được tách ở bán kính có đường viền tròn mảnh, hoặc nơi màu đổi trên nhiều góc.
3. `read_sectors`: lấy màu dọc nhiều đường tròn trong vành (đa số thắng, để chữ đè lên vành không làm lệch), gom
   các góc liền nhau cùng màu thành múi; khe phân cách chia đôi cho hai múi kề. Phần trăm = góc múi / 360.
4. `assign_by_color` (theo màu ô chú giải) hoặc `assign_by_position` (nhãn đặt quanh vành) đặt tên cho múi.

Góc tính theo độ, 0 ở hướng 12 giờ, tăng theo chiều kim đồng hồ.

Usage:
    arr = np.asarray(image.convert("RGB"))
    charts = find_bands(arr)
    sectors = read_sectors(arr, charts[0][0])   # vòng ngoài cùng của biểu đồ trái nhất
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from src.tools.image_utils import estimate_background_color

_FG_DISTANCE = 12.0        # khác nền quá mức này là hình (múi rất nhạt như (238, 243, 255) cách nền trắng ~21)
_MIN_SIZE = 0.15           # đường kính nhỏ nhất của một vòng, theo cạnh ngắn của ảnh
_FIT_INLIERS = 0.7         # tỉ lệ điểm viền phải nằm trên đường tròn
_SAME_CENTER = 0.06        # tâm lệch không quá chừng này bán kính thì đồng tâm
_MIN_BAND = 0.08           # bề dày vòng nhỏ nhất, theo bán kính ngoài cùng
_LINE_DIFF = 18.0          # hai màu cách nhau quá mức này là khác nhau khi tìm ranh giới vòng
_SAME_COLOR = 8.0          # hai mẫu góc liền nhau cùng một múi
_MIN_ARC_PX = 2.0          # cung ngắn hơn là khe phân cách / viền chuyển màu
_ANGLES = 3600
_MAX_HOLE = 0.12           # tỉ lệ góc không thuộc múi nào (khe, chữ) tối đa của một vành đủ vòng
_RADII = (0.5, 0.4, 0.6, 0.3, 0.7)  # vị trí lấy mẫu trong bề dày vành, ưu tiên giữa vành


@dataclass(frozen=True)
class Band:
    """Một vành (hoặc hình tròn đặc khi `r_in` = 0).

    Attributes:
        cx / cy: Tâm (pixel).
        r_in / r_out: Bán kính trong và ngoài (pixel).
    """

    cx: float
    cy: float
    r_in: float
    r_out: float

    @property
    def r_mid(self) -> float:
        """Bán kính giữa vành."""
        return (self.r_in + self.r_out) / 2.0 if self.r_in > 0 else 0.65 * self.r_out


@dataclass(frozen=True)
class Sector:
    """Một múi của vành.

    Attributes:
        rgb: Màu múi.
        start: Góc bắt đầu (độ, theo chiều kim đồng hồ từ 12 giờ).
        sweep: Góc quét (độ).
    """

    rgb: tuple[int, int, int]
    start: float
    sweep: float

    @property
    def mid(self) -> float:
        """Góc giữa múi (độ, 0-360)."""
        return (self.start + self.sweep / 2.0) % 360.0

    def contains(self, angle: float) -> bool:
        """Góc `angle` (độ) có nằm trong múi không.

        Args:
            angle: Góc theo chiều kim đồng hồ từ 12 giờ.

        Returns:
            True nếu nằm trong.
        """
        return (angle - self.start) % 360.0 <= self.sweep


def angle_of(cx: float, cy: float, x: float, y: float) -> float:
    """Góc của điểm (x, y) nhìn từ tâm (độ, 0 ở 12 giờ, thuận kim đồng hồ).

    Args:
        cx / cy: Tâm.
        x / y: Điểm.

    Returns:
        Góc trong [0, 360).
    """
    return math.degrees(math.atan2(x - cx, cy - y)) % 360.0


def _fit_circle(points: np.ndarray) -> tuple[float, float, float, float] | None:
    """Khớp đường tròn bình phương tối thiểu, lặp lại sau khi bỏ điểm lệch (chữ, ô màu dính vào viền).

    Args:
        points: Mảng Nx2 các điểm viền.

    Returns:
        (cx, cy, r, tỉ lệ điểm nằm trên đường tròn), hoặc None.
    """
    if len(points) < 30:
        return None
    x, y = points[:, 0].astype(float), points[:, 1].astype(float)
    keep = np.ones(len(x), dtype=bool)
    cx = cy = r = 0.0
    for step in range(8):
        a = np.stack([x[keep], y[keep], np.ones(int(keep.sum()))], axis=1)
        (d, e, f), *_ = np.linalg.lstsq(a, x[keep] ** 2 + y[keep] ** 2, rcond=None)
        cx, cy = d / 2.0, e / 2.0
        square = f + cx ** 2 + cy ** 2
        if square <= 0:
            return None
        r = math.sqrt(square)
        error = np.abs(np.hypot(x - cx, y - cy) - r)
        tolerance = max(3.0, 0.015 * r)
        # nới ngưỡng ở các vòng đầu để lần khớp đầu (bị phần thò ra kéo lệch) không loại mất viền thật
        keep = error <= max(tolerance, float(np.percentile(error, 75)) if step < 4 else tolerance)
        if keep.sum() < 30:
            return None
    inliers = np.abs(np.hypot(x - cx, y - cy) - r) <= max(3.0, 0.015 * r)
    return cx, cy, r, float(inliers.mean())


def _sample(arr: np.ndarray, cx: float, cy: float, r: float, n: int) -> np.ndarray:
    """Màu tại `n` góc cách đều trên đường tròn bán kính `r` (ngoài ảnh thì kẹp vào mép).

    Args:
        arr: Ảnh RGB.
        cx / cy: Tâm.
        r: Bán kính.
        n: Số góc.

    Returns:
        Mảng nx3 (float).
    """
    theta = np.arange(n) * 2.0 * math.pi / n
    xs = np.clip(np.round(cx + r * np.sin(theta)).astype(int), 0, arr.shape[1] - 1)
    ys = np.clip(np.round(cy - r * np.cos(theta)).astype(int), 0, arr.shape[0] - 1)
    return arr[ys, xs].astype(float)


def split_band(arr: np.ndarray, band: Band, n: int = 720) -> list[Band]:
    """Tách một vành thành các vòng dính nhau (ngoài -> trong).

    Ranh giới là bán kính mà (a) phần lớn góc có một đường mảnh (khác cả hai phía trong và ngoài), hoặc (b) nhiều góc
    đổi màu giữa hai phía.

    Args:
        arr: Ảnh RGB.
        band: Vành lấy từ viền ngoài và lỗ giữa.
        n: Số góc lấy mẫu.

    Returns:
        Danh sách vành, ngoài trước.
    """
    low, high = int(band.r_in) + 8, int(band.r_out) - 8
    if high - low < 2 * _MIN_BAND * band.r_out:
        return [band]
    rings = {r: _sample(arr, band.cx, band.cy, r, n) for r in range(low - 7, high + 8)}

    def differ(a: int, b: int) -> np.ndarray:
        return np.linalg.norm(rings[a] - rings[b], axis=1) > _LINE_DIFF

    boundaries: list[int] = []
    for r in range(low, high + 1):
        line = np.zeros(n, dtype=bool)
        for j in range(-2, 3):  # tâm lệch vài pixel thì đường viền không nằm đúng một bán kính
            line |= differ(r + j, r - 5) & differ(r + j, r + 5)
        if line.mean() > 0.6 or differ(r - 5, r + 5).mean() > 0.4:
            boundaries.append(r)
    groups: list[list[int]] = []
    for r in boundaries:
        if groups and r - groups[-1][-1] <= 4:
            groups[-1].append(r)
        else:
            groups.append([r])
    edges = [band.r_in] + [float(np.mean(g)) for g in groups] + [band.r_out]
    parts = [Band(band.cx, band.cy, a, b) for a, b in zip(edges, edges[1:]) if b - a >= _MIN_BAND * band.r_out]
    return list(reversed(parts)) or [band]


def find_bands(arr: np.ndarray, exclude: list[tuple[int, int, int, int]] | None = None) -> list[list[Band]]:
    """Tìm các biểu đồ tròn / vành khuyên trên ảnh.

    Args:
        arr: Ảnh RGB HxWx3.
        exclude: Các hộp (x1, y1, x2, y2) bỏ qua (tiêu đề, chú giải).

    Returns:
        Danh sách biểu đồ (trái -> phải, trên -> dưới), mỗi biểu đồ là danh sách vành (ngoài -> trong).
    """
    height, width = arr.shape[:2]
    bg = np.array(estimate_background_color(arr), dtype=float)
    mask = (np.linalg.norm(arr.astype(float) - bg, axis=-1) > _FG_DISTANCE).astype(np.uint8)
    for x1, y1, x2, y2 in exclude or []:
        mask[y1:y2, x1:x2] = 0
    k = max(5, int(round(0.005 * max(width, height)))) | 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if hierarchy is None:
        return []
    smallest = _MIN_SIZE * min(width, height)
    found: list[Band] = []
    for i, contour in enumerate(contours):
        if hierarchy[0][i][3] >= 0:  # viền lỗ, xét cùng viền ngoài
            continue
        _, _, w, h = cv2.boundingRect(contour)
        if min(w, h) < smallest:
            continue
        outer = _fit_circle(contour[:, 0, :])
        if outer is None or outer[3] < _FIT_INLIERS or 2 * outer[2] < smallest:
            continue
        cx, cy, r_out, _ = outer
        r_in = 0.0
        child = hierarchy[0][i][2]
        while child >= 0:
            hole = _fit_circle(contours[child][:, 0, :])
            if (hole is not None and hole[3] >= _FIT_INLIERS and hole[2] > 0.15 * r_out
                    and math.hypot(hole[0] - cx, hole[1] - cy) <= _SAME_CENTER * r_out):
                r_in = max(r_in, hole[2])
            child = hierarchy[0][child][0]
        found.append(Band(cx, cy, r_in, r_out))

    charts: list[list[Band]] = []
    for band in sorted(found, key=lambda b: -b.r_out):
        for chart in charts:
            if math.hypot(band.cx - chart[0].cx, band.cy - chart[0].cy) <= _SAME_CENTER * chart[0].r_out:
                chart.append(band)
                break
        else:
            charts.append([band])
    charts = [[part for band in sorted(chart, key=lambda b: -b.r_out) for part in split_band(arr, band)]
              for chart in charts]
    return sorted(charts, key=lambda c: (round(c[0].cy / max(1.0, c[0].r_out)), c[0].cx))


def _border_color(arr: np.ndarray, band: Band, colors: np.ndarray) -> np.ndarray | None:
    """Màu đường viền của vành (nét kẻ quanh vành và giữa các múi), nếu có.

    Viền phủ đều mép ngoài nhưng ở giữa vành chỉ là vài nét mảnh; màu của một múi lớn thì có nhiều ở cả hai nơi.

    Args:
        arr: Ảnh RGB.
        band: Vành.
        colors: Màu theo góc ở giữa vành (Nx3).

    Returns:
        Màu viền, hoặc None.
    """
    inside_max, edge_min = 0.1, 0.7
    for offset in (1.5, 0.0, 3.0):  # mép lấy từ ranh giới tách vòng có thể lệch vài pixel so với nét viền
        edge = _sample(arr, band.cx, band.cy, band.r_out - offset, len(colors))
        color = np.median(edge, axis=0)
        on_edge = np.mean(np.linalg.norm(edge - color, axis=1) <= _LINE_DIFF)
        if on_edge > edge_min and np.mean(np.linalg.norm(colors - color, axis=1) <= _LINE_DIFF) < inside_max:
            return color
    return None


def read_sectors(arr: np.ndarray, band: Band) -> list[Sector]:
    """Đo các múi của một vành theo góc.

    Args:
        arr: Ảnh RGB HxWx3.
        band: Vành cần đọc.

    Returns:
        Các múi theo chiều kim đồng hồ, tổng góc = 360; rỗng nếu vành không đủ vòng.
    """
    bg = np.array(estimate_background_color(arr), dtype=float)
    width = band.r_out - band.r_in
    radii = [band.r_in + f * width for f in _RADII] if band.r_in > 0 else [f * band.r_out for f in (0.65, 0.55, 0.75, 0.45, 0.85)]
    samples = np.stack([_sample(arr, band.cx, band.cy, r, _ANGLES) for r in radii])  # 5 x N x 3
    support = (np.linalg.norm(samples[:, None] - samples[None], axis=-1) <= _LINE_DIFF * 0.5).sum(axis=1)
    colors = samples[np.argmax(support, axis=0), np.arange(_ANGLES)]  # N x 3: màu được nhiều bán kính đồng ý

    step = np.linalg.norm(colors - np.roll(colors, 1, axis=0), axis=1)
    start = int(np.argmax(step))
    order = np.roll(np.arange(_ANGLES), -start)
    runs: list[list[int]] = [[int(order[0])]]
    for i in order[1:]:
        if np.linalg.norm(colors[i] - colors[runs[-1][0]]) <= _SAME_COLOR:
            runs[-1].append(int(i))
        else:
            runs.append([int(i)])
    border = _border_color(arr, band, colors)
    min_len = _MIN_ARC_PX / max(1.0, 2.0 * math.pi * band.r_mid) * _ANGLES
    owner = np.full(_ANGLES, -1)
    kept: list[np.ndarray] = []
    for run in runs:
        color = np.median(colors[run], axis=0)
        if border is not None and np.linalg.norm(color - border) <= _SAME_COLOR * 2:
            continue
        if len(run) >= min_len and np.linalg.norm(color - bg) > _FG_DISTANCE * 0.8:
            owner[run] = len(kept)
            kept.append(color)
    if not kept or np.mean(owner < 0) > _MAX_HOLE:  # thiếu một phần vành (múi tách rời, cung tròn): không đo được
        return []
    # Khe phân cách và pixel chuyển màu: chia cho múi gần nhất theo góc
    known = np.flatnonzero(owner >= 0)
    around = np.concatenate([known - _ANGLES, known, known + _ANGLES])
    index = np.arange(_ANGLES)
    j = np.searchsorted(around, index)
    left, right = around[j - 1], around[np.minimum(j, len(around) - 1)]
    owner = owner[np.where(index - left <= right - index, left, right) % _ANGLES]
    changes = np.flatnonzero(owner != np.roll(owner, 1))
    if len(changes) == 0:
        return [Sector(tuple(int(v) for v in kept[int(owner[0])]), 0.0, 360.0)]
    sectors: list[Sector] = []
    for a, b in zip(changes, np.roll(changes, -1)):
        length = (int(b) - int(a)) % _ANGLES or _ANGLES
        color = tuple(int(v) for v in kept[int(owner[a])])
        sectors.append(Sector(color, float(a) * 360.0 / _ANGLES, float(length) * 360.0 / _ANGLES))
    return _merge_same_color(sectors)


def _merge_same_color(sectors: list[Sector]) -> list[Sector]:
    """Gộp các đoạn kề nhau cùng màu (một múi bị chữ hoặc đường dẫn cắt đôi), kể cả đoạn vắt qua mốc 0.

    Args:
        sectors: Các đoạn theo chiều kim đồng hồ.

    Returns:
        Các múi.
    """
    def same(a: Sector, b: Sector) -> bool:
        return float(np.linalg.norm(np.subtract(a.rgb, b.rgb))) <= _SAME_COLOR

    def join(a: Sector, b: Sector) -> Sector:
        return Sector((a if a.sweep >= b.sweep else b).rgb, a.start, a.sweep + b.sweep)

    merged: list[Sector] = []
    for sector in sectors:
        if merged and same(merged[-1], sector):
            merged[-1] = join(merged[-1], sector)
        else:
            merged.append(sector)
    if len(merged) > 1 and same(merged[-1], merged[0]):
        last = merged.pop()
        merged[0] = join(last, merged[0])
    return merged


def assign_by_color(sectors: list[Sector], palette: list[tuple[str, tuple[int, int, int]]],
                    max_distance: float = 30.0) -> list[str | None]:
    """Đặt tên múi theo màu chú giải: ghép cặp gần nhất trước, mỗi tên dùng một lần trong một vành.

    Args:
        sectors: Các múi của một vành.
        palette: (tên, màu) từ chú giải.
        max_distance: Khoảng cách màu tối đa.

    Returns:
        Tên theo thứ tự múi (None = không có màu chú giải nào đủ gần).
    """
    pairs = sorted(
        (float(np.linalg.norm(np.subtract(s.rgb, rgb))), i, j)
        for i, s in enumerate(sectors) for j, (_, rgb) in enumerate(palette)
    )
    names: list[str | None] = [None] * len(sectors)
    used: set[int] = set()
    for distance, i, j in pairs:
        if distance <= max_distance and names[i] is None and j not in used:
            names[i] = palette[j][0]
            used.add(j)
    return names


def assign_by_position(sectors: list[Sector], labels: list[tuple[str, float]]) -> list[str | None]:
    """Đặt tên múi khi nhãn nằm quanh vành.

    Số nhãn bằng số múi thì ghép theo thứ tự vòng tròn (nhãn của múi nhỏ thường bị đẩy lệch khỏi múi), chọn điểm bắt
    đầu làm tổng lệch góc nhỏ nhất. Khác số lượng thì mỗi nhãn nhận múi chứa góc của nó.

    Args:
        sectors: Các múi (theo chiều kim đồng hồ).
        labels: (tên, góc của nhãn nhìn từ tâm).

    Returns:
        Tên theo thứ tự múi (None = không có nhãn).
    """
    names: list[str | None] = [None] * len(sectors)
    if not sectors or not labels:
        return names

    def gap(a: float, b: float) -> float:
        return abs((a - b + 180.0) % 360.0 - 180.0)

    n = len(sectors)
    if len(labels) == n:
        ordered = sorted(labels, key=lambda item: item[1])
        turn = min(range(n), key=lambda k: sum(gap(ordered[(i + k) % n][1], s.mid) for i, s in enumerate(sectors)))
        return [ordered[(i + turn) % n][0] for i in range(n)]
    best: dict[int, tuple[float, str]] = {}
    for name, angle in labels:
        for i, sector in enumerate(sectors):
            if sector.contains(angle) and (i not in best or gap(angle, sector.mid) < best[i][0]):
                best[i] = (gap(angle, sector.mid), name)
    for i, (_, name) in best.items():
        names[i] = name
    return names


def pale_marker_color(arr: np.ndarray, text_box: tuple[int, int, int, int],
                      size: float) -> tuple[int, int, int] | None:
    """Màu ô chú giải rất nhạt (dưới ngưỡng "khác nền" của phần đọc chú giải), tìm theo cỡ các ô đã thấy.

    Args:
        arr: Ảnh RGB.
        text_box: Hộp chữ của mục (có thể bao luôn ô màu).
        size: Cạnh ô màu của các mục khác trong chú giải.

    Returns:
        Màu ô, hoặc None.
    """
    x1, y1, _, y2 = text_box
    height = y2 - y1
    left, right = max(0, int(x1 - 3 * height)), min(arr.shape[1], int(x1 + 1.5 * height))
    top, bottom = max(0, int(y1 - 0.3 * height)), min(arr.shape[0], int(y2 + 0.3 * height))
    window = arr[top:bottom, left:right]
    if window.size == 0:
        return None
    bg = np.array(estimate_background_color(arr), dtype=float)
    mask = (np.linalg.norm(window.astype(float) - bg, axis=-1) > 8).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    best: tuple[float, int] | None = None
    for i in range(1, count):
        x, y, w, h, area = stats[i]
        if 0.7 * size <= w <= 1.4 * size and 0.7 * size <= h <= 1.4 * size and area >= 0.75 * w * h:
            gap = abs(left + x + w - x1)  # ô gần chữ nhất
            if best is None or gap < best[0]:
                best = (gap, i)
    if best is None:
        return None
    x, y, w, h, _ = stats[best[1]]
    core = window[y + h // 4: y + h - h // 4, x + w // 4: x + w - w // 4].reshape(-1, 3)
    return tuple(int(v) for v in np.median(core, axis=0))


class RingTable(list):
    """Kết quả `get_ring_sectors`: mỗi phần tử là một vành {"position", "text", "values"}; `print` ra mỗi vành một dòng.

    Attributes:
        notes: Ghi chú (múi không đặt được tên, mục chú giải không thấy).
    """

    notes: list[str]

    def __init__(self, items: list[dict] | None = None, notes: list[str] | None = None):
        """Tạo bảng.

        Args:
            items: Các vành.
            notes: Ghi chú.
        """
        super().__init__(items or [])
        self.notes = list(notes or [])

    def __repr__(self) -> str:
        lines = [f"{len(self)} ring(s); values = percent of that ring (sum 100)"]
        for i, ring in enumerate(self):
            cells = " | ".join(f"{name}: {value:g}" for name, value in ring["values"].items())
            text = f" text={ring['text']!r}" if ring["text"] else ""
            lines.append(f"rings[{i}] ({ring['position']}){text}: {cells}")
        lines += [f"note: {note}" for note in self.notes]
        return "\n".join(lines)

    __str__ = __repr__
