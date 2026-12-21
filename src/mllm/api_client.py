"""Adapter API cho Google Gemini, OpenAI và các dịch vụ OpenAI-compatible (OpenRouter, vLLM server...).

Cả hai adapter hỗ trợ chuỗi dừng (`stop`) và ghi `last_usage` (token, độ trễ) cho trace.

Usage:
    from src.mllm.api_client import GeminiAPIClient
    from src.mllm.base import MultimodalMessage
    client = GeminiAPIClient("gemini-2.5-flash")       # cần biến môi trường GEMINI_API_KEY
    print(client.generate([MultimodalMessage("user", "Hello")]))
"""

from __future__ import annotations

import io
import time
from typing import Any

from src.config import get_env_var
from src.mllm.base import BaseMLLM, MultimodalMessage, apply_stop_sequences, pil_to_base64_png


class OpenAICompatibleClient(BaseMLLM):
    """Hỗ trợ GPT-4o, GPT-4o-mini và model mở trên OpenRouter như Qwen2.5-VL-72B."""

    def __init__(
        self,
        model_name: str,
        api_key_env: str = "OPENAI_API_KEY",
        base_url: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        seed: int | None = 42,
    ):
        """Khởi tạo adapter.

        Args:
            model_name: Tên model trên API.
            api_key_env: Tên biến môi trường chứa API key.
            base_url: URL gốc (None = OpenAI).
            temperature: Nhiệt độ mặc định.
            max_tokens: Số token tối đa mặc định.
            seed: Seed (paper dùng 42) để tăng tính tái lập.
        """
        super().__init__(model_name=model_name, temperature=temperature, max_tokens=max_tokens)
        self.api_key_env = api_key_env
        self.base_url = base_url
        self.seed = seed
        self._client: Any = None

    def _get_client(self) -> Any:
        """Tạo client OpenAI lười (chỉ khi gọi lần đầu).

        Returns:
            Đối tượng `openai.OpenAI`.
        """
        if self._client is None:
            from openai import OpenAI

            api_key = get_env_var(self.api_key_env, required=True)
            self._client = OpenAI(api_key=api_key, base_url=self.base_url)
        return self._client

    def generate(
        self,
        messages: list[MultimodalMessage],
        temperature: float | None = None,
        max_tokens: int | None = None,
        stop: list[str] | None = None,
    ) -> str:
        """Gọi Chat Completions với ảnh dạng data URI base64.

        Args:
            messages: Hội thoại.
            temperature: Nhiệt độ.
            max_tokens: Số token tối đa.
            stop: Chuỗi dừng (API cho tối đa 4 chuỗi).

        Returns:
            Văn bản phản hồi.
        """
        payload: list[dict[str, Any]] = []
        n_images = 0
        for msg in messages:
            if not msg.images:
                payload.append({"role": msg.role, "content": msg.text})
                continue
            content: list[dict[str, Any]] = [{"type": "text", "text": msg.text}]
            for img in msg.images:
                n_images += 1
                content.append(
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{pil_to_base64_png(img)}"}}
                )
            payload.append({"role": msg.role, "content": content})

        kwargs: dict[str, Any] = {
            "model": self.model_name,
            "messages": payload,
            "temperature": self.temperature if temperature is None else temperature,
            "max_tokens": self.max_tokens if max_tokens is None else max_tokens,
        }
        if stop:
            kwargs["stop"] = [s for s in stop if s][:4]
        if self.seed is not None:
            kwargs["seed"] = self.seed
        start = time.perf_counter()
        resp = self._get_client().chat.completions.create(**kwargs)
        text = resp.choices[0].message.content or ""
        usage = getattr(resp, "usage", None)
        self.last_usage = {
            "prompt_tokens": getattr(usage, "prompt_tokens", None),
            "completion_tokens": getattr(usage, "completion_tokens", None),
            "latency_sec": round(time.perf_counter() - start, 3),
            "n_images": n_images,
        }
        return apply_stop_sequences(text, stop)


class GeminiAPIClient(BaseMLLM):
    """Adapter cho Google Gemini qua SDK chính thức `google-genai`."""

    def __init__(
        self,
        model_name: str = "gemini-2.5-flash",
        api_key_env: str = "GEMINI_API_KEY",
        temperature: float = 0.0,
        max_tokens: int = 2048,
    ):
        """Khởi tạo adapter.

        Args:
            model_name: Tên model Gemini.
            api_key_env: Tên biến môi trường chứa API key.
            temperature: Nhiệt độ mặc định.
            max_tokens: Số token tối đa mặc định.
        """
        super().__init__(model_name=model_name, temperature=temperature, max_tokens=max_tokens)
        self.api_key_env = api_key_env
        self._client: Any = None

    def _get_client(self) -> Any:
        """Tạo client `google.genai` lười.

        Returns:
            Đối tượng `genai.Client`.
        """
        if self._client is None:
            from google import genai

            api_key = get_env_var(self.api_key_env, required=True)
            self._client = genai.Client(api_key=api_key)
        return self._client

    def generate(
        self,
        messages: list[MultimodalMessage],
        temperature: float | None = None,
        max_tokens: int | None = None,
        stop: list[str] | None = None,
    ) -> str:
        """Gọi `generate_content`; system message được gộp vào `system_instruction`.

        Args:
            messages: Hội thoại.
            temperature: Nhiệt độ.
            max_tokens: Số token tối đa.
            stop: Chuỗi dừng (Gemini cho tối đa 5 chuỗi).

        Returns:
            Văn bản phản hồi.
        """
        from google.genai import types

        system_chunks: list[str] = []
        contents: list[Any] = []
        n_images = 0
        for msg in messages:
            if msg.role == "system":
                system_chunks.append(msg.text)
                continue
            role = "model" if msg.role == "assistant" else "user"
            parts: list[Any] = []
            for img in msg.images:
                n_images += 1
                buf = io.BytesIO()
                img.convert("RGB").save(buf, format="PNG")
                parts.append(types.Part.from_bytes(data=buf.getvalue(), mime_type="image/png"))
            parts.append(types.Part.from_text(text=msg.text))
            contents.append(types.Content(role=role, parts=parts))

        config = types.GenerateContentConfig(
            system_instruction="\n\n".join(system_chunks) if system_chunks else None,
            temperature=self.temperature if temperature is None else temperature,
            max_output_tokens=self.max_tokens if max_tokens is None else max_tokens,
            stop_sequences=[s for s in (stop or []) if s][:5] or None,
            seed=42,
        )
        start = time.perf_counter()
        resp = self._get_client().models.generate_content(model=self.model_name, contents=contents, config=config)
        meta = getattr(resp, "usage_metadata", None)
        self.last_usage = {
            "prompt_tokens": getattr(meta, "prompt_token_count", None),
            "completion_tokens": getattr(meta, "candidates_token_count", None),
            "latency_sec": round(time.perf_counter() - start, 3),
            "n_images": n_images,
        }
        return apply_stop_sequences(resp.text or "", stop)
