"""Giao diện thống nhất (plug-and-play) cho API MLLM và MLLM mã nguồn mở chạy local.

Mọi adapter (Gemini, OpenAI/OpenRouter, HuggingFace local) cài đặt cùng phương thức
`generate(messages, temperature, max_tokens, stop) -> str`, nên ChartAgent và các baseline chỉ cần
đổi khóa preset trong configs/models.yaml để thay MLLM. Sau mỗi lần gọi, adapter ghi thông tin
sử dụng (số token, độ trễ, số ảnh) vào `last_usage` để trace của pipeline lưu lại.

Usage:
    from src.config import load_project_config
    from src.mllm.base import MultimodalMessage, build_mllm, generate_with_retry
    cfg = load_project_config()
    mllm = build_mllm("qwen25_vl_7b_local", cfg)      # chỉ nạp trọng số ở lần gọi đầu
    msgs = [MultimodalMessage("user", "What is the title?", [img])]
    text, info = generate_with_retry(mllm, msgs, max_tokens=128)
"""

from __future__ import annotations

import base64
import io
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from PIL import Image


@dataclass
class MultimodalMessage:
    """Một lượt hội thoại đa phương thức gồm văn bản và danh sách ảnh đi kèm.

    Attributes:
        role: "system" | "user" | "assistant".
        text: Nội dung văn bản.
        images: Danh sách ảnh PIL gửi kèm (đặt trước văn bản khi dựng prompt cho model local).
    """

    role: str
    text: str
    images: list[Image.Image] = field(default_factory=list)


def pil_to_base64_png(image: Image.Image) -> str:
    """Chuyển ảnh PIL sang chuỗi base64 PNG để gửi qua API.

    Args:
        image: Ảnh PIL.

    Returns:
        Chuỗi base64 (không có tiền tố data URI).
    """
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def apply_stop_sequences(text: str, stop: list[str] | None) -> str:
    """Cắt văn bản tại chuỗi dừng xuất hiện sớm nhất (dùng khi backend không tự dừng).

    Trong vòng ReAct, model hay "tự bịa" phần Observation sau khối code; cắt tại
    "OBSERVATION:" giúp chỉ thực thi đúng hành động model đề xuất.

    Args:
        text: Văn bản model sinh ra.
        stop: Danh sách chuỗi dừng (None/rỗng = giữ nguyên).

    Returns:
        Văn bản đã cắt (không gồm chuỗi dừng).
    """
    if not stop:
        return text
    cut = len(text)
    for s in stop:
        if not s:
            continue
        idx = text.find(s)
        # Bỏ qua chuỗi dừng ở ngay đầu (model mở đầu bằng "Observation:" của bước trước)
        if 0 < idx < cut:
            cut = idx
    return text[:cut]


class BaseMLLM(ABC):
    """Lớp trừu tượng chung giúp ChartAgent đổi MLLM chỉ qua cấu hình YAML.

    Attributes:
        model_name: Tên model (HF hub id hoặc tên API).
        temperature: Nhiệt độ mặc định (paper dùng 0).
        max_tokens: Số token sinh tối đa mặc định.
        last_usage: Thông tin lần gọi gần nhất (prompt_tokens, completion_tokens, latency_sec, n_images).
        stop_at_code_end: Vòng ReAct bật cờ này để model local dừng sinh ngay khi khối code đầu tiên đóng
            (client API không hỗ trợ thì bỏ qua).
    """

    stop_at_code_end: bool = False

    def __init__(self, model_name: str, temperature: float = 0.0, max_tokens: int = 2048):
        """Khởi tạo thuộc tính chung.

        Args:
            model_name: Tên model.
            temperature: Nhiệt độ mặc định.
            max_tokens: Số token sinh tối đa mặc định.
        """
        self.model_name = model_name
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.last_usage: dict[str, Any] = {}

    @property
    def supports_multiturn(self) -> bool:
        """Model có hỗ trợ hội thoại nhiều lượt / system prompt hay không (ChartInstruct thì không)."""
        return True

    @abstractmethod
    def generate(
        self,
        messages: list[MultimodalMessage],
        temperature: float | None = None,
        max_tokens: int | None = None,
        stop: list[str] | None = None,
    ) -> str:
        """Sinh phản hồi văn bản từ chuỗi hội thoại đa phương thức.

        Args:
            messages: Danh sách lượt hội thoại.
            temperature: Ghi đè nhiệt độ (None = mặc định).
            max_tokens: Ghi đè số token sinh tối đa.
            stop: Chuỗi dừng (cắt phản hồi tại chuỗi xuất hiện sớm nhất).

        Returns:
            Văn bản phản hồi.
        """

    def describe(self) -> dict[str, Any]:
        """Mô tả ngắn cấu hình model (ghi vào run_config.json của thí nghiệm).

        Returns:
            Dict thông tin model.
        """
        return {
            "class": type(self).__name__,
            "model_name": self.model_name,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }


def _is_retryable(exc: Exception) -> bool:
    """Đoán lỗi có nên thử lại không (lỗi mạng / rate limit / quá tải phía API).

    Args:
        exc: Ngoại lệ.

    Returns:
        True nếu nên thử lại.
    """
    text = f"{type(exc).__name__} {exc}".lower()
    keys = ("rate", "429", "quota", "timeout", "temporarily", "unavailable", "503", "500", "connection", "overloaded")
    return any(k in text for k in keys)


def generate_with_retry(
    mllm: BaseMLLM,
    messages: list[MultimodalMessage],
    temperature: float | None = None,
    max_tokens: int | None = None,
    stop: list[str] | None = None,
    retries: int = 3,
    backoff_sec: float = 5.0,
) -> tuple[str, dict[str, Any]]:
    """Gọi `mllm.generate` có thử lại khi lỗi tạm thời và trả về kèm thông tin để ghi trace.

    Args:
        mllm: Adapter MLLM.
        messages: Hội thoại.
        temperature: Nhiệt độ.
        max_tokens: Số token sinh tối đa.
        stop: Chuỗi dừng.
        retries: Số lần thử lại tối đa cho lỗi tạm thời (lỗi khác ném ngay).
        backoff_sec: Thời gian chờ cơ sở (tăng gấp đôi mỗi lần).

    Returns:
        (văn bản, info) với info gồm latency_sec, attempts, usage, error (nếu đã thử lại).

    Raises:
        Exception: Lỗi cuối cùng nếu hết lượt thử hoặc lỗi không thử lại được.
    """
    attempt = 0
    errors: list[str] = []
    start = time.perf_counter()
    while True:
        attempt += 1
        try:
            text = mllm.generate(messages, temperature=temperature, max_tokens=max_tokens, stop=stop)
            info = {
                "latency_sec": round(time.perf_counter() - start, 3),
                "attempts": attempt,
                "usage": dict(mllm.last_usage),
                "errors": errors,
            }
            return text, info
        except Exception as exc:  # noqa: BLE001 - phân loại lỗi ngay dưới
            errors.append(f"{type(exc).__name__}: {exc}"[:300])
            if attempt > retries or not _is_retryable(exc):
                raise
            time.sleep(backoff_sec * (2 ** (attempt - 1)))


def build_mllm(model_key: str, project_config: dict[str, Any], **overrides: Any) -> BaseMLLM:
    """Khởi tạo đúng adapter MLLM dựa trên khóa preset trong configs/models.yaml.

    Args:
        model_key: Khóa preset (vd "qwen25_vl_7b_local").
        project_config: Cấu hình đã gộp (có khóa "models").
        **overrides: Ghi đè trường của preset (vd device="cuda:1").

    Returns:
        Adapter MLLM (chưa nạp trọng số với model local).

    Raises:
        KeyError: Preset không tồn tại.
        ValueError: Backend không được hỗ trợ.
    """
    models = project_config.get("models", {})
    if model_key not in models:
        raise KeyError(
            f"Không tìm thấy preset '{model_key}' trong configs/models.yaml. "
            f"Các preset hiện có: {list(models.keys())}"
        )

    spec = {**models[model_key], **overrides}
    backend = spec["backend"]

    if backend == "gemini":
        from src.mllm.api_client import GeminiAPIClient

        return GeminiAPIClient(
            model_name=spec["model_name"],
            api_key_env=spec.get("api_key_env", "GEMINI_API_KEY"),
            temperature=spec.get("temperature", 0.0),
            max_tokens=spec.get("max_tokens", 2048),
        )

    if backend in ("openai", "openai_compatible"):
        from src.mllm.api_client import OpenAICompatibleClient

        return OpenAICompatibleClient(
            model_name=spec["model_name"],
            api_key_env=spec.get("api_key_env", "OPENAI_API_KEY"),
            base_url=spec.get("base_url"),
            temperature=spec.get("temperature", 0.0),
            max_tokens=spec.get("max_tokens", 2048),
            seed=spec.get("seed", 42),
        )

    if backend == "local_hf":
        from src.mllm.local_vlm import LocalHFVLMClient

        return LocalHFVLMClient(
            model_name=spec["model_name"],
            family=spec.get("family", "qwen2_5_vl"),
            device=spec.get("device", "cuda:0"),
            load_in_4bit=spec.get("load_in_4bit", True),
            temperature=spec.get("temperature", 0.0),
            max_tokens=spec.get("max_tokens", 1024),
            max_pixels=spec.get("max_pixels"),
            dtype=spec.get("dtype", "float16"),
            max_memory=spec.get("max_memory"),
            prompt_template=spec.get("prompt_template"),
            num_beams=spec.get("num_beams", 1),
            max_tiles=spec.get("max_tiles", 6),
            loop_repeats=spec.get("loop_repeats", 10),
            load_in_8bit=spec.get("load_in_8bit", False),
            enable_thinking=spec.get("enable_thinking", False),
        )

    raise ValueError(f"Backend không được hỗ trợ: '{backend}'")
