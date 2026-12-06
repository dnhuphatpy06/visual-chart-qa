"""Giao diện thống nhất (Plug-and-Play) cho cả API MLLM và Open-source local MLLM."""

from __future__ import annotations

import base64
import io
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from PIL import Image


@dataclass
class MultimodalMessage:
    """Một lượt hội thoại đa phương thức gồm văn bản và danh sách ảnh đi kèm."""

    role: str  # "system" | "user" | "assistant"
    text: str
    images: list[Image.Image] = field(default_factory=list)


def pil_to_base64_png(image: Image.Image) -> str:
    """Chuyển ảnh PIL sang chuỗi base64 PNG để gửi qua OpenAI-compatible API."""
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


class BaseMLLM(ABC):
    """Lớp trừu tượng chung giúp ChartAgent thay đổi MLLM chỉ qua cấu hình YAML."""

    def __init__(self, model_name: str, temperature: float = 0.0, max_tokens: int = 2048):
        self.model_name = model_name
        self.temperature = temperature
        self.max_tokens = max_tokens

    @abstractmethod
    def generate(
        self,
        messages: list[MultimodalMessage],
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str:
        """Sinh phản hồi văn bản từ chuỗi hội thoại đa phương thức."""


def build_mllm(model_key: str, project_config: dict[str, Any]) -> BaseMLLM:
    """Khởi tạo đúng adapter MLLM dựa trên khóa preset trong configs/models.yaml."""
    models = project_config.get("models", {})
    if model_key not in models:
        raise KeyError(
            f"Không tìm thấy preset '{model_key}' trong configs/models.yaml. "
            f"Các preset hiện có: {list(models.keys())}"
        )

    spec = models[model_key]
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
        )

    raise ValueError(f"Backend không được hỗ trợ: '{backend}'")
