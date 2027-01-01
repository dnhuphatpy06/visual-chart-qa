"""Môi trường thực thi mã Python từng bước (mô phỏng Jupyter notebook) cho vòng ReAct.

- Namespace giữ trạng thái giữa các bước (biến của bước trước dùng được ở bước sau).
- Nạp sẵn bộ công cụ theo `toolset` ("chart" | "chart+basic" | "basic" | "none"), `chart_image`,
  `metadata`, `display`, `Image`, `np`, `math`.
- `display(...)` thu ảnh PIL / numpy để gửi lại cho MLLM (visual self-verification); đối tượng khác
  được in ra stdout như Jupyter.
- Ghi lại mọi lời gọi tool (tên, tham số, kết quả, lỗi, thời gian) qua `capture_tool_calls`, cùng
  các ảnh kiểm chứng do tool tự phát (`emit_visual`).
- Giới hạn thời gian mỗi khối code (SIGALRM, chỉ trên Linux/Kaggle) và cắt stdout quá dài.
- Thông báo lỗi rút gọn: dòng code gây lỗi + loại lỗi + thông điệp (dễ cho model sửa).
- Mỗi khối code chạy trong `use_chart_layout(metadata, chart_image)`: tool đọc ngầm hộp tiêu đề/chú giải trong
  metadata (src/tools/layout.py), model không phải truyền.

Usage:
    from PIL import Image
    from src.agent.executor import PythonToolExecutor
    ex = PythonToolExecutor(Image.new("RGB", (200, 100), "white"), metadata={}, toolset="none")
    res = ex.execute("x = 2 + 3\\nprint(x)")
    print(res.success, res.stdout)        # True 5
"""

from __future__ import annotations

import contextlib
import io
import math
import signal
import threading
import time
import traceback
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from PIL import Image

from src.tools import capture_tool_calls, tools_namespace
from src.tools.layout import use_chart_layout


class ExecutionTimeout(Exception):
    """Khối code chạy quá thời gian cho phép."""


@dataclass
class ExecutionResult:
    """Kết quả thực thi một khối code.

    Attributes:
        success: Không có ngoại lệ.
        stdout: Kết quả in ra (đã cắt nếu quá dài).
        error: Thông báo lỗi rút gọn (None nếu thành công).
        error_full: Traceback đầy đủ (lưu trace).
        displayed_images: Ảnh do code gọi display().
        tool_visuals: (chú thích, ảnh) do tool tự phát.
        tool_calls: Danh sách lời gọi tool (dict).
        duration_sec: Thời gian chạy.
    """

    success: bool
    stdout: str
    error: str | None = None
    error_full: str | None = None
    displayed_images: list[Image.Image] = field(default_factory=list)
    tool_visuals: list[tuple[str, Image.Image]] = field(default_factory=list)
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    duration_sec: float = 0.0

    def observation_images(self, max_images: int, include_tool_visuals: bool = True) -> list[Image.Image]:
        """Chọn ảnh gửi kèm OBSERVATION: ưu tiên ảnh code display(), sau đó ảnh tool tự phát.

        Args:
            max_images: Số ảnh tối đa.
            include_tool_visuals: Có lấy ảnh do tool tự phát không.

        Returns:
            Danh sách ảnh.
        """
        imgs = list(self.displayed_images)
        if include_tool_visuals:
            imgs += [img for _, img in self.tool_visuals]
        # Giữ ảnh mới nhất khi vượt giới hạn (thường là ảnh kiểm chứng của tool cuối)
        return imgs[-max_images:] if max_images > 0 else []


def _truncate(text: str, max_chars: int) -> str:
    """Cắt chuỗi dài, giữ phần đầu và phần cuối.

    Args:
        text: Chuỗi.
        max_chars: Số ký tự tối đa.

    Returns:
        Chuỗi đã cắt.
    """
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    head = int(max_chars * 0.6)
    tail = max_chars - head
    return f"{text[:head]}\n... [{len(text) - max_chars} characters truncated] ...\n{text[-tail:]}"


def _concise_error(exc: BaseException, code: str) -> str:
    """Thông báo lỗi ngắn gọn: dòng code người dùng gây lỗi + loại lỗi + thông điệp.

    Args:
        exc: Ngoại lệ.
        code: Mã nguồn đã chạy.

    Returns:
        Chuỗi lỗi.
    """
    lineno = None
    for frame in traceback.extract_tb(exc.__traceback__):
        if frame.filename == "<agent_cell>":
            lineno = frame.lineno
    if isinstance(exc, SyntaxError) and exc.lineno:
        lineno = exc.lineno
    msg = f"{type(exc).__name__}: {exc}"
    if lineno:
        lines = code.splitlines()
        if 0 < lineno <= len(lines):
            return f"Line {lineno}: {lines[lineno - 1].strip()}\n{msg}"
    return msg


@contextlib.contextmanager
def _time_limit(seconds: float):
    """Giới hạn thời gian bằng SIGALRM (chỉ hoạt động trên Unix, ở luồng chính).

    Args:
        seconds: Số giây (<= 0 = không giới hạn).

    Yields:
        None.

    Raises:
        ExecutionTimeout: Khi quá thời gian.
    """
    usable = seconds and seconds > 0 and hasattr(signal, "SIGALRM") and threading.current_thread() is threading.main_thread()
    if not usable:
        yield
        return

    def _handler(signum, frame):  # noqa: ARG001
        """Ném ExecutionTimeout khi hết thời gian (SIGALRM)."""
        raise ExecutionTimeout(f"Code execution exceeded {seconds:.0f}s time limit.")

    old = signal.signal(signal.SIGALRM, _handler)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


@contextlib.contextmanager
def _fallback_image_open(chart_image: Image.Image | None):
    """Nếu agent gọi `Image.open('chart.png')` cho file không tồn tại, trả về `chart_image` đã nạp sẵn.

    Chỉ bật khi `chart_image` có trong namespace (tắt ở E4 `toolset="none"` để cô lập hoàn toàn ảnh).
    """
    if chart_image is None:
        yield
        return
    real_open = Image.open

    def _safe_open(fp: Any, *args: Any, **kwargs: Any) -> Image.Image:
        try:
            return real_open(fp, *args, **kwargs)
        except FileNotFoundError:
            if isinstance(fp, (str, bytes)) or hasattr(fp, "__fspath__"):
                return chart_image.copy()
            raise

    Image.open = _safe_open  # type: ignore[assignment]
    try:
        yield
    finally:
        Image.open = real_open  # type: ignore[assignment]


class PythonToolExecutor:
    """Phiên notebook giữ trạng thái biến giữa các bước ReAct."""

    def __init__(
        self,
        chart_image: Image.Image,
        metadata: dict[str, Any] | None = None,
        toolset: str = "chart",
        timeout_sec: float = 180.0,
        max_stdout_chars: int = 2500,
        extra_namespace: dict[str, Any] | None = None,
    ):
        """Khởi tạo phiên.

        Args:
            chart_image: Ảnh biểu đồ (biến `chart_image`).
            metadata: Metadata (biến `metadata`).
            toolset: Bộ công cụ nạp sẵn.
            timeout_sec: Giới hạn thời gian mỗi khối code.
            max_stdout_chars: Số ký tự stdout tối đa đưa lại cho model.
            extra_namespace: Biến bổ sung.
        """
        self.toolset = toolset
        self.timeout_sec = timeout_sec
        self.max_stdout_chars = max_stdout_chars
        self._step_images: list[Image.Image] = []
        self._stdout: io.StringIO | None = None
        # Giữ riêng: code của agent có thể gán đè biến `chart_image` / `metadata` trong namespace
        self._chart_image = chart_image
        self._metadata = metadata or {}
        self.namespace: dict[str, Any] = {
            "__name__": "__agent__",
            **tools_namespace(toolset),
            "chart_image": chart_image,
            "metadata": metadata or {},
            "display": self._display,
            "Image": Image,
            "np": np,
            "math": math,
            **(extra_namespace or {}),
        }
        self.history: list[dict[str, Any]] = []

    def _display(self, *objs: Any, image: Any = None, **_: Any) -> None:
        """Thay thế IPython.display.display: thu ảnh, in đối tượng khác.

        Hỗ trợ cả `display(img)` lẫn `display(image=img)` như ví dụ ICL của paper.

        Args:
            *objs: Đối tượng cần hiển thị.
            image: Ảnh truyền theo tên.
        """
        items = list(objs) + ([image] if image is not None else [])
        for obj in items:
            if isinstance(obj, Image.Image):
                self._step_images.append(obj.copy())
            elif isinstance(obj, np.ndarray) and obj.ndim in (2, 3) and obj.size > 0 and obj.shape[0] > 4 and obj.shape[1] > 4:
                arr = obj
                if arr.dtype != np.uint8:
                    arr = np.clip(arr * (255 if arr.max() <= 1 else 1), 0, 255).astype(np.uint8)
                self._step_images.append(Image.fromarray(arr))
            else:
                print(repr(obj))

    def execute(self, code: str) -> ExecutionResult:
        """Thực thi một khối code trong namespace của phiên.

        Args:
            code: Mã Python.

        Returns:
            ExecutionResult.
        """
        self._step_images = []
        buf = io.StringIO()
        start = time.perf_counter()
        error = error_full = None
        # Bố cục (hộp tiêu đề/chú giải trong metadata) cho tool dùng ngầm; ảnh gốc là `chart_image` lúc khởi tạo
        with capture_tool_calls() as log, use_chart_layout(self._metadata, self._chart_image):
            try:
                compiled = compile(code, "<agent_cell>", "exec")
                with contextlib.redirect_stdout(buf), _time_limit(self.timeout_sec), _fallback_image_open(self.namespace.get("chart_image")):
                    exec(compiled, self.namespace)  # noqa: S102 - môi trường thực thi của agent
            except (Exception, SystemExit) as exc:  # noqa: BLE001 - mọi lỗi đều trả về cho agent (Ctrl+C vẫn dừng)
                error = _concise_error(exc, code)
                error_full = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))[-4000:]
        result = ExecutionResult(
            success=error is None,
            stdout=_truncate(buf.getvalue().strip(), self.max_stdout_chars),
            error=error,
            error_full=error_full,
            displayed_images=list(self._step_images),
            tool_visuals=list(log.emitted),
            tool_calls=[c.to_dict() for c in log.calls],
            duration_sec=round(time.perf_counter() - start, 3),
        )
        self.history.append({"code": code, "success": result.success, "duration_sec": result.duration_sec})
        return result


__all__ = ["ExecutionResult", "ExecutionTimeout", "PythonToolExecutor"]
