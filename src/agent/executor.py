"""Môi trường thực thi mã Python từng bước cho vòng lặp ReAct và thu thập ảnh trung gian."""

from __future__ import annotations

import contextlib
import io
import traceback
from dataclasses import dataclass, field
from typing import Any

from PIL import Image

from src.tools import CHART_TOOLS_NAMESPACE


@dataclass
class ExecutionResult:
    success: bool
    stdout: str
    error: str | None = None
    displayed_images: list[Image.Image] = field(default_factory=list)


class PythonToolExecutor:
    """Mô phỏng phiên Jupyter Notebook lưu trạng thái biến giữa các bước ReAct."""

    def __init__(self, chart_image: Image.Image, metadata: dict[str, Any]):
        self._step_images: list[Image.Image] = []
        self.namespace: dict[str, Any] = {
            **CHART_TOOLS_NAMESPACE,
            "chart_image": chart_image,
            "metadata": metadata,
            "display": self._display,
        }

    def _display(self, obj: Any) -> None:
        if isinstance(obj, Image.Image):
            self._step_images.append(obj.copy())

    def execute(self, code: str) -> ExecutionResult:
        self._step_images = []
        stdout_buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(stdout_buf):
                exec(code, self.namespace)
            return ExecutionResult(
                success=True,
                stdout=stdout_buf.getvalue().strip(),
                displayed_images=list(self._step_images),
            )
        except Exception:
            return ExecutionResult(
                success=False,
                stdout=stdout_buf.getvalue().strip(),
                error=traceback.format_exc(),
                displayed_images=list(self._step_images),
            )
