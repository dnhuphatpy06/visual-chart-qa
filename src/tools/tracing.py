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

Usage:
    from src.tools.tracing import capture_tool_calls
    from src.tools import get_bar
    with capture_tool_calls() as log:
        bbox = get_bar(img, rgb_of_interest=(31, 119, 180), ticker_label="2020")
    for call in log.calls:
        print(call.name, call.duration_sec, call.result)
"""

from __future__ import annotations

import contextvars
import functools
import inspect
import time
import traceback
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
    """

    name: str
    category: str
    depth: int
    args: dict[str, str]
    result: str = ""
    error: str | None = None
    duration_sec: float = 0.0
    visuals: list[tuple[str, Image.Image]] = field(default_factory=list)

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
            if log is None:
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
                result = func(*args, **kwargs)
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
