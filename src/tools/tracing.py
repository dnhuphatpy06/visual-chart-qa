"""Ghi vết (tracing) mọi lời gọi công cụ và kênh "ảnh trực quan" do công cụ tự phát ra.

Vì sao cần:
- Notebook thí nghiệm phải lưu TOÀN BỘ quá trình suy luận: công cụ nào được gọi, với tham số gì,
  trả về gì, mất bao lâu, lỗi gì. Decorator `chart_tool` tự ghi lại các thông tin này vào
  `ToolCallLog` đang hoạt động (nếu có), không làm thay đổi hành vi của công cụ.
- Một số công cụ chỉ trả về số (ví dụ `compute_bar_height`) nhưng paper (Hình 9) cho agent xem
  ảnh trực quan (cột được khoanh, mốc trục...) để TỰ KIỂM CHỨNG. Công cụ gọi `emit_visual(...)`
  để đẩy ảnh đó vào log; executor sẽ gửi ảnh cho MLLM như một phần của OBSERVATION.

Chỉ lời gọi ở cấp ngoài cùng (depth = 1) mới được phát ảnh cho agent; lời gọi lồng nhau
(ví dụ `compute_bar_height` gọi `axis_localizer` bên trong) vẫn được ghi log nhưng không phát ảnh.

Cache kết quả tool theo ảnh (tùy chọn, `configure_tool_cache(True)`): một ảnh ViChartX có nhiều câu hỏi, các câu đó
thường gọi lại cùng tool với cùng tham số (annotate_legend, axis_localizer, segment_and_mark...). Tool có tham số là
ảnh PIL (trừ nhóm rẻ trong `_NO_CACHE_TOOLS`) được cache theo (tên tool, tham số chuẩn hóa); ảnh được nhận diện bằng
dấu vân tay nội dung. Lần gọi trùng trả bản sao sâu của kết quả và PHÁT LẠI các ảnh kiểm chứng của lần đầu, nên
observation gửi cho model giống hệt. Chỉ giữ `max_images` ảnh gần nhất (mask SAM rất nặng). Chỉ cache lần gọi thành công.

Usage:
    from src.tools.tracing import capture_tool_calls, configure_tool_cache, tool_cache_stats
    from src.tools import get_bar
    configure_tool_cache(True, max_images=4)      # tùy chọn: cache kết quả tool theo ảnh
    with capture_tool_calls() as log:
        bbox = get_bar(img, rgb_of_interest=(31, 119, 180), ticker_label="2020")
    for call in log.calls:
        print(call.name, call.duration_sec, call.result, call.cache_hit)
    print(tool_cache_stats())
"""

from __future__ import annotations

import contextvars
import copy
import functools
import hashlib
import inspect
import time
import traceback
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator

import numpy as np
from PIL import Image


@dataclass
class ToolCallRecord:
    """Thông tin một lần gọi công cụ.

    Attributes:
        name: Tên công cụ.
        category: Nhóm công cụ ("universal", "chart_specific", "basic").
        depth: Độ sâu lồng (1 = do agent gọi trực tiếp).
        args: Tham số đã tóm tắt thành chuỗi ngắn.
        result: Kết quả đã tóm tắt thành chuỗi ngắn.
        error: Thông báo lỗi (None nếu thành công).
        duration_sec: Thời gian chạy (giây).
        visuals: Danh sách (chú thích, ảnh) do công cụ phát ra trong lần gọi này.
        cache_hit: True nếu kết quả lấy từ cache tool (không chạy lại tool).
    """

    name: str
    category: str
    depth: int
    args: dict[str, str]
    result: str = ""
    error: str | None = None
    duration_sec: float = 0.0
    visuals: list[tuple[str, Image.Image]] = field(default_factory=list)
    cache_hit: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Chuyển sang dict có thể ghi JSON (bỏ ảnh, chỉ giữ chú thích ảnh).

        Returns:
            Dict mô tả lời gọi công cụ.
        """
        return {
            "name": self.name,
            "category": self.category,
            "depth": self.depth,
            "args": self.args,
            "result": self.result,
            "error": self.error,
            "duration_sec": round(self.duration_sec, 4),
            "visual_captions": [cap for cap, _ in self.visuals],
            "cache_hit": self.cache_hit,
        }


@dataclass
class ToolCallLog:
    """Bộ sưu tập lời gọi công cụ trong một khối mã (một bước ReAct).

    Attributes:
        calls: Danh sách lời gọi theo thứ tự thời gian.
        emitted: Ảnh trực quan do công cụ cấp ngoài cùng phát ra (để gửi cho agent).
    """

    calls: list[ToolCallRecord] = field(default_factory=list)
    emitted: list[tuple[str, Image.Image]] = field(default_factory=list)


@dataclass(frozen=True)
class ToolSpec:
    """Thông tin đăng ký của một công cụ.

    Attributes:
        name: Tên hàm.
        category: Nhóm công cụ.
        func: Hàm đã bọc tracing.
    """

    name: str
    category: str
    func: Callable[..., Any]


TOOL_REGISTRY: dict[str, ToolSpec] = {}

_ACTIVE_LOG: contextvars.ContextVar[ToolCallLog | None] = contextvars.ContextVar("_ACTIVE_LOG", default=None)
_DEPTH: contextvars.ContextVar[int] = contextvars.ContextVar("_DEPTH", default=0)
_CURRENT_CALL: contextvars.ContextVar[ToolCallRecord | None] = contextvars.ContextVar(
    "_CURRENT_CALL", default=None
)


# ----------------------------------------------------------------------------------------------
# Cache kết quả tool theo ảnh
# ----------------------------------------------------------------------------------------------
# Tool rẻ hoặc chỉ biến đổi ảnh đơn giản: chạy lại nhanh hơn băm tham số, không cache
_NO_CACHE_TOOLS = frozenset({"arithmetic", "interpolate_pixel_to_value", "crop", "zoom"})


class _Uncacheable(Exception):
    """Tham số có đối tượng không chuẩn hóa được thành khóa cache."""


def _fingerprint_image(image: Image.Image) -> str:
    """Dấu vân tay nội dung ảnh (cùng cách với `image_utils.image_fingerprint`).

    Args:
        image: Ảnh PIL.

    Returns:
        Chuỗi md5.
    """
    h = hashlib.md5()
    h.update(f"{image.size}{image.mode}".encode())
    h.update(image.tobytes())
    return h.hexdigest()


def _key_part(value: Any, images: list[str]) -> str:
    """Chuẩn hóa một tham số thành chuỗi ổn định để làm khóa cache.

    Args:
        value: Tham số.
        images: Danh sách dấu vân tay ảnh gặp được (được nối thêm).

    Returns:
        Chuỗi khóa.

    Raises:
        _Uncacheable: Gặp đối tượng không biết cách chuẩn hóa.
    """
    if isinstance(value, Image.Image):
        fp = _fingerprint_image(value)
        images.append(fp)
        return f"<img:{fp}>"
    if isinstance(value, np.ndarray):
        arr = np.ascontiguousarray(value)
        return f"<nd:{arr.shape}:{arr.dtype}:{hashlib.md5(arr.tobytes()).hexdigest()}>"
    if value is None or isinstance(value, (bool, int, float, str, bytes, np.generic)):
        return repr(value)
    # Kiểu riêng của bộ tool (LegendMapping là dict kèm offset/màu, RadialSegment giữ bbox/contour/mask): tính cả thuộc tính
    state = ""
    if type(value).__module__.startswith("src.tools") and hasattr(value, "__dict__"):
        state = f"<{type(value).__name__}:{_key_part(vars(value), images) if vars(value) else ''}>"
        if not isinstance(value, dict):
            return state
    if isinstance(value, (list, tuple)):
        inner = ",".join(_key_part(v, images) for v in value)
        return f"{type(value).__name__}[{inner}]"
    if isinstance(value, (set, frozenset)):
        return "set[" + ",".join(sorted(_key_part(v, images) for v in value)) + "]"
    if isinstance(value, dict):
        return state + "dict{" + ",".join(f"{_key_part(k, images)}:{_key_part(v, images)}"
                                          for k, v in sorted(value.items(), key=lambda kv: repr(kv[0]))) + "}"
    raise _Uncacheable(type(value).__name__)


@dataclass
class _CachedCall:
    """Một kết quả tool đã cache.

    Attributes:
        result: Kết quả gốc (bản sao sâu).
        visuals: Các ảnh kiểm chứng tool đã phát (chú thích, ảnh).
        duration_sec: Thời gian chạy lần đầu (để tính thời gian tiết kiệm).
    """

    result: Any
    visuals: list[tuple[str, Image.Image]]
    duration_sec: float


class ToolResultCache:
    """Cache kết quả tool, gom theo ảnh và chỉ giữ `max_images` ảnh gần nhất (LRU).

    Attributes:
        max_images: Số ảnh giữ trong cache.
        stats: Thống kê hits / misses / stores / uncacheable / saved_sec / evicted_images.
    """

    def __init__(self, max_images: int = 4):
        """Khởi tạo cache rỗng.

        Args:
            max_images: Số ảnh tối đa (mỗi ảnh có thể có nhiều kết quả tool).
        """
        self.max_images = max(1, int(max_images))
        self._data: OrderedDict[str, dict[str, _CachedCall]] = OrderedDict()
        self.stats: dict[str, Any] = {"hits": 0, "misses": 0, "stores": 0, "uncacheable": 0, "saved_sec": 0.0,
                                      "evicted_images": 0, "by_tool": {}}

    def make_key(self, name: str, args: tuple[Any, ...], kwargs: dict[str, Any]) -> tuple[str, str] | None:
        """Tạo khóa (ảnh, lời gọi) cho một lời gọi tool.

        Args:
            name: Tên tool.
            args: Tham số vị trí.
            kwargs: Tham số từ khóa.

        Returns:
            (dấu vân tay ảnh đầu tiên, khóa lời gọi) hoặc None nếu không cache được.
        """
        images: list[str] = []
        try:
            body = _key_part(list(args), images) + "|" + _key_part(dict(kwargs), images)
        except _Uncacheable:
            self.stats["uncacheable"] += 1
            return None
        if not images:
            return None
        return images[0], hashlib.sha1(f"{name}|{body}".encode()).hexdigest()

    def _tool_stats(self, name: str) -> dict[str, Any]:
        """Thống kê của một tool (tạo nếu chưa có)."""
        return self.stats["by_tool"].setdefault(name, {"hits": 0, "misses": 0, "saved_sec": 0.0})

    def get(self, name: str, key: tuple[str, str]) -> _CachedCall | None:
        """Tra cache.

        Args:
            name: Tên tool (để thống kê).
            key: Khóa từ `make_key`.

        Returns:
            Kết quả đã cache hoặc None.
        """
        img_key, call_key = key
        bucket = self._data.get(img_key)
        hit = bucket.get(call_key) if bucket is not None else None
        per_tool = self._tool_stats(name)
        if hit is None:
            self.stats["misses"] += 1
            per_tool["misses"] += 1
            return None
        self._data.move_to_end(img_key)
        self.stats["hits"] += 1
        self.stats["saved_sec"] = round(self.stats["saved_sec"] + hit.duration_sec, 3)
        per_tool["hits"] += 1
        per_tool["saved_sec"] = round(per_tool["saved_sec"] + hit.duration_sec, 3)
        return hit

    def put(self, key: tuple[str, str], entry: _CachedCall) -> None:
        """Lưu kết quả, đẩy ảnh cũ nhất ra khi vượt `max_images`.

        Args:
            key: Khóa từ `make_key`.
            entry: Kết quả cần lưu.
        """
        img_key, call_key = key
        self._data.setdefault(img_key, {})[call_key] = entry
        self._data.move_to_end(img_key)
        self.stats["stores"] += 1
        while len(self._data) > self.max_images:
            self._data.popitem(last=False)
            self.stats["evicted_images"] += 1

    def clear(self) -> None:
        """Xóa mọi kết quả (giữ thống kê)."""
        self._data.clear()


_TOOL_CACHE: ToolResultCache | None = None


def configure_tool_cache(enabled: bool = True, max_images: int = 4) -> ToolResultCache | None:
    """Bật/tắt cache kết quả tool (toàn cục cho mọi tool `@chart_tool`).

    Gọi lại với cùng `max_images` khi cache đang bật thì GIỮ cache cũ (để lượt demo và lượt chạy chính dùng chung).

    Args:
        enabled: True = bật.
        max_images: Số ảnh gần nhất giữ trong cache.

    Returns:
        Cache đang dùng (None nếu tắt).
    """
    global _TOOL_CACHE
    if not enabled:
        _TOOL_CACHE = None
    elif _TOOL_CACHE is None or _TOOL_CACHE.max_images != max(1, int(max_images)):
        _TOOL_CACHE = ToolResultCache(max_images)
    return _TOOL_CACHE


def get_tool_cache() -> ToolResultCache | None:
    """Cache tool đang dùng (None nếu tắt).

    Returns:
        ToolResultCache | None.
    """
    return _TOOL_CACHE


def tool_cache_stats() -> dict[str, Any]:
    """Thống kê cache tool (rỗng nếu tắt).

    Returns:
        Dict thống kê, có thêm `enabled` và `max_images`.
    """
    if _TOOL_CACHE is None:
        return {"enabled": False}
    return {"enabled": True, "max_images": _TOOL_CACHE.max_images, "images_cached": len(_TOOL_CACHE._data),
            **copy.deepcopy(_TOOL_CACHE.stats)}


def clear_tool_cache() -> None:
    """Xóa kết quả trong cache tool (nếu đang bật)."""
    if _TOOL_CACHE is not None:
        _TOOL_CACHE.clear()


def summarize_value(value: Any, max_len: int = 200) -> str:
    """Tóm tắt một giá trị bất kỳ thành chuỗi ngắn, an toàn để ghi log/JSON.

    Ảnh PIL -> "<Image 800x600 RGB>", mảng numpy -> shape/dtype, danh sách mask SAM -> số lượng.

    Args:
        value: Giá trị cần tóm tắt.
        max_len: Độ dài tối đa của chuỗi trả về.

    Returns:
        Chuỗi tóm tắt.
    """
    if isinstance(value, Image.Image):
        text = f"<Image {value.width}x{value.height} {value.mode}>"
    elif isinstance(value, np.ndarray):
        text = f"<ndarray shape={tuple(value.shape)} dtype={value.dtype}>"
    elif isinstance(value, (list, tuple)) and value and isinstance(value[0], dict) and "segmentation" in value[0]:
        text = f"<{len(value)} masks>"
    elif isinstance(value, tuple):
        text = "(" + ", ".join(summarize_value(v, max_len) for v in value) + ")"
    else:
        try:
            text = repr(value)
        except Exception:  # noqa: BLE001 - repr của đối tượng lạ có thể lỗi
            text = f"<{type(value).__name__}>"
    return text if len(text) <= max_len else text[: max_len - 3] + "..."


def emit_visual(image: Image.Image, caption: str = "") -> None:
    """Phát một ảnh trực quan từ bên trong công cụ để agent tự kiểm chứng.

    Không làm gì nếu không có `ToolCallLog` đang hoạt động hoặc lời gọi đang ở cấp lồng (depth > 1).
    Ảnh luôn được gắn vào bản ghi của lời gọi hiện tại để lưu vào trace.

    Args:
        image: Ảnh PIL.
        caption: Chú thích ngắn mô tả ảnh.
    """
    log = _ACTIVE_LOG.get()
    current = _CURRENT_CALL.get()
    if log is None or current is None:
        return
    current.visuals.append((caption, image))
    if current.depth == 1:
        log.emitted.append((caption, image))


@contextmanager
def capture_tool_calls() -> Iterator[ToolCallLog]:
    """Context manager kích hoạt ghi log công cụ trong phạm vi `with`.

    Yields:
        `ToolCallLog` sẽ được điền dần khi các công cụ được gọi.
    """
    log = ToolCallLog()
    token = _ACTIVE_LOG.set(log)
    try:
        yield log
    finally:
        _ACTIVE_LOG.reset(token)


def chart_tool(category: str) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Decorator đăng ký một hàm là công cụ ChartAgent và bọc thêm phần ghi vết.

    Args:
        category: Nhóm công cụ ("universal", "chart_specific", "basic").

    Returns:
        Decorator nhận hàm gốc và trả về hàm đã bọc (giữ nguyên tên, docstring, chữ ký).
    """

    def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
        """Bọc hàm công cụ `func`.

        Args:
            func: Hàm công cụ gốc.

        Returns:
            Hàm đã bọc.
        """

        sig = inspect.signature(func)

        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            """Gọi công cụ, đo thời gian, ghi tham số/kết quả/lỗi vào log đang hoạt động.

            Args:
                *args: Tham số vị trí của công cụ.
                **kwargs: Tham số từ khóa của công cụ.

            Returns:
                Kết quả của công cụ gốc.
            """
            log = _ACTIVE_LOG.get()
            depth = _DEPTH.get() + 1
            cache = _TOOL_CACHE if func.__name__ not in _NO_CACHE_TOOLS else None
            key = cache.make_key(func.__name__, args, kwargs) if cache is not None else None
            hit = cache.get(func.__name__, key) if key is not None else None
            if log is None:
                if hit is not None:
                    return copy.deepcopy(hit.result)
                # Không có log thì không thu được ảnh kiểm chứng: chạy thật và KHÔNG lưu cache
                depth_token = _DEPTH.set(depth)
                try:
                    return func(*args, **kwargs)
                finally:
                    _DEPTH.reset(depth_token)

            param_names = list(sig.parameters)
            arg_summary = {
                (param_names[i] if i < len(param_names) else f"arg{i}"): summarize_value(a) for i, a in enumerate(args)
            }
            arg_summary.update({k: summarize_value(v) for k, v in kwargs.items()})
            record = ToolCallRecord(name=func.__name__, category=category, depth=depth, args=arg_summary)
            log.calls.append(record)
            depth_token = _DEPTH.set(depth)
            call_token = _CURRENT_CALL.set(record)
            t0 = time.perf_counter()
            try:
                if hit is not None:  # trả bản sao kết quả cũ và phát lại ảnh kiểm chứng như lần đầu
                    record.cache_hit = True
                    for caption, image in hit.visuals:
                        emit_visual(image.copy(), caption)
                    result = copy.deepcopy(hit.result)
                else:
                    result = func(*args, **kwargs)
                    if key is not None:
                        cache.put(key, _CachedCall(copy.deepcopy(result), [(c, im.copy()) for c, im in record.visuals],
                                                   time.perf_counter() - t0))
                record.result = summarize_value(result, 300)
                return result
            except Exception as exc:
                record.error = f"{type(exc).__name__}: {exc}"
                record.result = "".join(traceback.format_exception_only(type(exc), exc)).strip()[:300]
                raise
            finally:
                record.duration_sec = time.perf_counter() - t0
                _CURRENT_CALL.reset(call_token)
                _DEPTH.reset(depth_token)

        TOOL_REGISTRY[func.__name__] = ToolSpec(name=func.__name__, category=category, func=wrapper)
        return wrapper

    return decorator
