"""Dò một đường của biểu đồ đường theo tính liền mạch, dùng cho `get_edgepoints(lineplot_get_dot=True)`.

Lọc theo màu còn lẫn chữ, ô chú giải, đầu mút đường khác; lấy tâm từng mảng thì một đường liền chỉ cho một điểm lơ
lửng giữa hình. Ở đây mỗi cột ảnh được tách thành các đoạn cùng màu, đoạn ở những cột kề nhau được nối lại và lấy chuỗi
dài nhất (quy hoạch động). Đoạn đường bị đường khác vẽ đè thì được nối qua khi đường thẳng nối hai đầu nằm trên nét vẽ
(không phải nền). Biểu đồ đường ngang (`chart_orientation="horizontal"`) được xử lý bằng cách chuyển vị mặt nạ.

Không phải công cụ của agent.

Usage:
    trace = trace_line(color_mask(arr, rgb, 35), line_ink(arr))
    if trace:
        print(trace.point_at(300), trace.highest(), trace.lowest())
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from src.tools.image_utils import foreground_mask

# Ngưỡng, theo tỉ lệ cạnh ảnh
_REACH = 0.04        # nhảy cột bình thường (nét đứt, khe do vạch lưới)
_JOIN = 0.008        # lệch dọc bình thường giữa hai cột kề
_FAR_X = 0.15        # nhảy cột xa nhất khi nối qua đoạn bị che
_FAR_Y = 0.35        # lệch dọc lớn nhất khi nối qua đoạn bị che (cú lao dốc)
_ON_INK = 0.85       # tỉ lệ điểm trên đường nối phải nằm trên nét vẽ
_BRIDGE_TRIES = 15
_BLANK_GAP = 0.012   # khe trống rộng hơn chừng này thì xét đoạn ở đầu/cuối có phải chữ không
_MIN_SPAN = 0.1      # chuỗi phải rộng ít nhất chừng này mới coi là đường
_MIN_COVER = 0.5     # và phủ ít nhất chừng này số cột trong khoảng của nó (chấm rời của scatter không đạt)


def line_ink(arr: np.ndarray) -> np.ndarray:
    """Mọi nét vẽ: pixel không phải nền sáng trung tính (trắng, xám nhạt của khung, vạch lưới mờ).

    Không so với một màu nền duy nhất: biểu đồ có khung xám quanh vùng vẽ trắng thì cả vùng vẽ sẽ bị coi là nét vẽ.
    """
    low, high = arr[..., :3].min(axis=2), arr[..., :3].max(axis=2)
    ink = (low < 200) | (high.astype(np.int16) - low > 25)
    if ink.mean() > 0.5:  # nền tối: lấy pixel khác màu nền
        ink = foreground_mask(arr, tolerance=40)
    return ink


def _runs_by_column(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mọi đoạn True dọc theo từng cột, sắp theo (cột, đầu đoạn): trả ba mảng (x, đầu, cuối)."""
    padded = np.zeros((mask.shape[0] + 2, mask.shape[1]), dtype=np.int8)
    padded[1:-1] = mask
    diff = np.diff(padded, axis=0)
    starts = np.argwhere(diff.T == 1)
    ends = np.argwhere(diff.T == -1)
    return starts[:, 0], starts[:, 1], ends[:, 1] - 1


def _on_ink(ink: np.ndarray, x0: int, y0: float, x1: int, y1: float) -> bool:
    """Đường thẳng (x0, y0)-(x1, y1) có nằm gần như trọn trên nét vẽ không."""
    n = int(max(abs(x1 - x0), abs(y1 - y0))) + 1
    xs = np.linspace(x0, x1, n).round().astype(int)
    ys = np.linspace(y0, y1, n).round().astype(int)
    return float(ink[ys, xs].mean()) >= _ON_INK


def _longest_chain(xs: np.ndarray, lo: np.ndarray, hi: np.ndarray, ink: np.ndarray) -> list[int]:
    """Chỉ số các đoạn tạo thành chuỗi liền mạch dài nhất (theo x tăng dần)."""
    height, width = ink.shape
    reach, join = max(4, int(_REACH * width)), max(3, int(_JOIN * height))
    far_x, far_y = max(reach, int(_FAR_X * width)), _FAR_Y * height
    count = len(xs)
    score = np.zeros(count)
    prev = np.full(count, -1)
    first_of_column = np.searchsorted(xs, xs, side="left")
    for i in range(count):
        x = int(xs[i])
        start = int(np.searchsorted(xs, x - far_x, side="left"))
        end = int(first_of_column[i])
        best, link = 0.0, -1
        if end > start:
            dx = x - xs[start:end]
            gap = np.maximum(0, np.maximum(lo[i] - hi[start:end], lo[start:end] - hi[i]))
            normal = (dx <= reach) & (gap <= join + 1.5 * (dx - 1))
            value = score[start:end] - 0.5 * (dx - 1) - np.where(normal, 0.2, 0.05) * gap
            if normal.any():
                k = int(np.flatnonzero(normal)[np.argmax(value[normal])])
                if value[k] > best:
                    best, link = float(value[k]), start + k
            bridges = np.flatnonzero(~normal & (gap <= far_y) & (value > best))
            for k in bridges[np.argsort(-value[bridges], kind="stable")][:_BRIDGE_TRIES]:
                j = start + int(k)
                # nối hai đầu gần nhau nhất của hai đoạn
                y0 = hi[j] if lo[i] > hi[j] else lo[j] if hi[i] < lo[j] else (max(lo[i], lo[j]) + min(hi[i], hi[j])) / 2
                y1 = min(max(y0, lo[i]), hi[i])
                if _on_ink(ink, int(xs[j]), float(y0), x, float(y1)):
                    best, link = float(value[k]), j
                    break
        score[i], prev[i] = best + 1.0, link
    if count == 0:
        return []
    chain = [int(np.argmax(score))]
    while prev[chain[-1]] >= 0:
        chain.append(int(prev[chain[-1]]))
    return chain[::-1]


def _looks_like_text(nodes: list[tuple[int, int, int]], labels: np.ndarray, stats: np.ndarray, thickness: float) -> bool:
    """Đoạn của chuỗi có phải chữ cùng màu không.

    Chữ: đoạn ngắn, nằm gọn trong một dải ngang, gồm ít nhất hai mảng cao hơn nét vẽ, không dài, cùng chân dòng. Mảnh
    đường bị đứt thì trải theo chiều dọc hoặc là một mảng dài, không đạt.
    """
    if nodes[-1][0] - nodes[0][0] > 0.25 * labels.shape[1]:
        return False
    touched = {int(labels[(a + b) // 2, x]) for x, a, b in nodes} - {0}
    largest = 0.06 * labels.shape[0]  # chữ nhãn không cao quá 6% ảnh
    letters = [stats[k] for k in touched
               if 1.2 * thickness <= stats[k, cv2.CC_STAT_HEIGHT] <= largest
               and stats[k, cv2.CC_STAT_WIDTH] <= 2.2 * stats[k, cv2.CC_STAT_HEIGHT]]
    total = sum(stats[k, cv2.CC_STAT_AREA] for k in touched)
    if len(letters) < 2 or sum(r[cv2.CC_STAT_AREA] for r in letters) < 0.6 * total:
        return False
    height = float(np.median([r[cv2.CC_STAT_HEIGHT] for r in letters]))
    bottoms = np.array([r[cv2.CC_STAT_TOP] + r[cv2.CC_STAT_HEIGHT] for r in letters])
    aligned = int((np.abs(bottoms - np.median(bottoms)) <= 0.25 * height).sum())
    extent = max(b for _, _, b in nodes) - min(a for _, a, _ in nodes)
    return aligned >= 2 and extent <= 4.5 * height  # nhãn có thể xuống dòng


def _trim_text(nodes: list[tuple[int, int, int]], mask: np.ndarray, ink: np.ndarray,
               labels: np.ndarray, stats: np.ndarray) -> list[tuple[int, int, int]]:
    """Bỏ tên chuỗi ghi cạnh đầu/cuối đường mà chuỗi đã nhảy sang (đoạn sau khe trống, trông như chữ)."""
    width = mask.shape[1]
    thickness = float(np.median([b - a + 1 for _, a, b in nodes]))
    pieces = [[nodes[0]]]
    for before, node in zip(nodes, nodes[1:]):
        if node[0] - before[0] > _BLANK_GAP * width and not _on_ink(
                ink, before[0], (before[1] + before[2]) / 2, node[0], (node[1] + node[2]) / 2):
            pieces.append([])
        pieces[-1].append(node)
    longest = max(range(len(pieces)), key=lambda i: len(pieces[i]))
    start, end = 0, len(pieces) - 1
    while start < longest and _looks_like_text(pieces[start], labels, stats, thickness):
        start += 1
    while end > longest and _looks_like_text(pieces[end], labels, stats, thickness):
        end -= 1
    return [node for piece in pieces[start:end + 1] for node in piece]


@dataclass
class LineTrace:
    """Một đường đã dò, trong hệ tọa độ (x = trục chạy dọc đường, y = trục giá trị).

    Attributes:
        columns: Cột x -> (đầu đoạn, cuối đoạn) của đường tại cột đó.
        runs: Cột x -> mọi đoạn cùng màu ở cột đó (để nhận marker rỗng).
        thickness: Bề dày nét.
        markers: Hộp (x, y, w, h) và tâm y của các marker đặc.
        other_segment: Khoảng (x0, x1) của đoạn cùng màu đáng kể không nối được (None = không có).
    """

    columns: dict[int, tuple[int, int]]
    runs: dict[int, list[tuple[int, int]]]
    thickness: float
    height: int
    markers: list[tuple[int, int, int, int, float]] = field(default_factory=list)
    other_segment: tuple[int, int] | None = None

    @property
    def first_x(self) -> int:
        return min(self.columns)

    @property
    def last_x(self) -> int:
        return max(self.columns)

    def _marker_y(self, x: int, lo: int, hi: int) -> float | None:
        for mx, my, mw, mh, cy in self.markers:
            if mx <= x < mx + mw and my <= hi and my + mh - 1 >= lo:
                return cy
        return None

    def _hollow_y(self, x: int, lo: int, hi: int) -> float | None:
        """Marker rỗng: hai đoạn mảnh sát nhau ở cột x, mà cả bên trái lẫn bên phải đều nhập lại thành một đoạn."""
        thick = self.thickness
        if hi - lo + 1 > 2 * thick:
            return None
        limit = min(6 * thick, 0.04 * self.height)
        for a, b in self.runs.get(x, []):
            sep = max(a - hi, lo - b) - 1
            if not (0 < sep <= limit) or b - a + 1 > 2 * thick:
                continue
            c1, c2 = (lo + hi) / 2, (a + b) / 2
            span = int(2 * limit) + 2

            # thành bên của vòng tròn: một đoạn chạm cả hai cung (đoạn trên và đoạn dưới ở cột x)
            upper_end, lower_start = (hi, a) if a > hi else (b, lo)

            # thành vòng tròn cong vào nên không với tới đúng mép cung ở cột x: cho hụt nửa bề dày nét
            def merged(step: int) -> bool:
                return any(s <= upper_end + thick / 2 and e >= lower_start - thick / 2 for d in range(1, span)
                           for s, e in self.runs.get(x + step * d, []))

            if merged(-1) and merged(1):
                return (c1 + c2) / 2
        return None

    def _vertex_y(self, x: int, lo: int, hi: int) -> float | None:
        """Đỉnh/đáy nhọn: đoạn ở cột x cao hơn nét nhiều vì gồm cả hai sườn, lấy giữa đoạn sẽ hụt mất đỉnh."""
        if hi - lo + 1 <= 1.5 * self.thickness:
            return None
        step = max(2, int(round(self.thickness)))
        left, right = self.columns.get(x - step), self.columns.get(x + step)
        if left is None or right is None:
            return None
        peak = left[0] > lo and right[0] > lo  # hai bên đều thấp hơn trên ảnh
        trough = left[1] < hi and right[1] < hi
        if peak == trough:
            return None
        half = (self.thickness - 1) / 2
        return lo + half if peak else hi - half

    def _y_of(self, x: int, lo: int, hi: int, center: float) -> float:
        marker = self._marker_y(x, lo, hi)
        if marker is not None:
            return marker
        hollow = self._hollow_y(x, lo, hi)
        if hollow is not None:
            return hollow
        vertex = self._vertex_y(x, lo, hi)
        return center if vertex is None else vertex

    def point_at(self, x: int) -> tuple[float, bool] | None:
        """Giá trị y của đường tại cột x.

        Args:
            x: Cột cần đọc.

        Returns:
            (y, nội suy) — nội suy = True khi cột đó bị che/đứt nét và y lấy từ hai cột hai bên; None khi x ngoài đường.
        """
        if x in self.columns:
            lo, hi = self.columns[x]
            return self._y_of(x, lo, hi, (lo + hi) / 2), False
        if not (self.first_x <= x <= self.last_x):
            return None
        left = max(c for c in self.columns if c < x)
        right = min(c for c in self.columns if c > x)
        y0, _ = self.point_at(left)
        y1, _ = self.point_at(right)
        return y0 + (y1 - y0) * (x - left) / (right - left), right - left > 3

    def _extreme(self, top: bool) -> tuple[int, float]:
        x, (lo, hi) = (min(self.columns.items(), key=lambda it: it[1][0]) if top
                       else max(self.columns.items(), key=lambda it: it[1][1]))
        half = (min(self.thickness, hi - lo + 1) - 1) / 2
        return x, self._y_of(x, lo, hi, lo + half if top else hi - half)

    def highest(self) -> tuple[int, float]:
        """Điểm cao nhất trên ảnh (y pixel nhỏ nhất)."""
        return self._extreme(True)

    def lowest(self) -> tuple[int, float]:
        """Điểm thấp nhất trên ảnh (y pixel lớn nhất)."""
        return self._extreme(False)

    def sample(self, count: int = 36) -> list[tuple[int, float]]:
        """Khoảng `count` điểm rải đều dọc đường, luôn gồm đầu, cuối, cao nhất, thấp nhất; sắp theo x."""
        cols = sorted(self.columns)
        picked = {cols[int(round(i))]: None for i in np.linspace(0, len(cols) - 1, min(count, len(cols)))}
        points = {x: self.point_at(x)[0] for x in picked}
        for x, y in (self.highest(), self.lowest()):
            points[x] = y
        return sorted(points.items())


def _filled_markers(mask: np.ndarray, thickness: float) -> list[tuple[int, int, int, int, float]]:
    """Marker đặc to hơn nét vẽ: phần còn lại sau phép mở bằng hình tròn lớn hơn nét."""
    size = max(5, int(round(1.8 * thickness)) | 1)
    opened = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN,
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)))
    n, _, stats, centroids = cv2.connectedComponentsWithStats(opened, connectivity=8)
    found = []
    for i in range(1, n):
        x, y, w, h = (int(v) for v in stats[i][:4])
        if max(w, h) <= 8 * thickness and 0.6 <= w / h <= 1.7:
            found.append((x, y, w, h, float(centroids[i][1])))
    return found


def trace_line(mask: np.ndarray, ink: np.ndarray) -> LineTrace | None:
    """Dò đường liền mạch dài nhất trong mặt nạ màu.

    Args:
        mask: Mặt nạ bool HxW của màu chuỗi.
        ink: Mặt nạ bool HxW mọi nét vẽ (khác nền), dùng để nối qua đoạn bị đường khác che.

    Returns:
        LineTrace, hoặc None nếu mặt nạ không giống một đường (trống, quá ngắn, các chấm rời).
    """
    if not mask.any():
        return None
    height, width = mask.shape
    ink = cv2.dilate((ink | mask).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    xs, lo, hi = _runs_by_column(mask)
    chain = _longest_chain(xs, lo, hi, ink)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    nodes = _trim_text([(int(xs[i]), int(lo[i]), int(hi[i])) for i in chain], mask, ink, labels, stats)
    columns = {x: (a, b) for x, a, b in nodes}
    span = max(columns) - min(columns) + 1
    if span < _MIN_SPAN * width or len(columns) < _MIN_COVER * span:
        return None
    thickness = float(np.median([b - a + 1 for a, b in columns.values()]))
    runs: dict[int, list[tuple[int, int]]] = {}
    for x, a, b in zip(xs.tolist(), lo.tolist(), hi.tolist()):
        runs.setdefault(x, []).append((a, b))

    # Còn đoạn cùng màu đáng kể ngoài khoảng của chuỗi chính thì báo, để model không tưởng đã có cả đường
    rest = mask.copy()
    rest[:, max(0, min(columns) - 2): max(columns) + 3] = False
    other = None
    if rest.any():
        rx, rlo, rhi = _runs_by_column(rest)
        second = [(int(rx[i]), int(rlo[i]), int(rhi[i])) for i in _longest_chain(rx, rlo, rhi, ink)]
        cols = [x for x, _, _ in second]
        if not _looks_like_text(second, labels, stats, thickness) and max(cols) - min(cols) + 1 >= _MIN_SPAN * width and len(set(cols)) >= _MIN_COVER * (max(cols) - min(cols) + 1):
            other = (min(cols), max(cols))

    trace = LineTrace(columns, runs, thickness, height, _filled_markers(mask, thickness), other)
    return trace


class LinePoints(list):
    """Các điểm dọc theo đường của `get_edgepoints`: list (x, y) bình thường, in ra có ghi điểm đầu/cuối/cao/thấp."""

    def __init__(self, points: list[tuple[int, int]] = (), keys: dict[str, tuple[int, int]] | None = None,
                 note: str = ""):
        super().__init__(points)
        self.keys = dict(keys or {})
        self.note = note

    def __repr__(self) -> str:
        if not self.keys:
            return super().__repr__()
        marks = ", ".join(f"{name}={point}" for name, point in self.keys.items())
        return (f"{super().__repr__()}  # {len(self)} điểm dọc theo đường, tọa độ PIXEL (y nhỏ = giá trị cao). "
                f"{marks}. Đổi sang giá trị bằng axis_localizer + interpolate_pixel_to_value{self.note}")
