"""Adapter API cho Google Gemini, OpenAI và các dịch vụ OpenAI-compatible như OpenRouter."""

from __future__ import annotations

from typing import Any

from src.config import get_env_var
from src.mllm.base import BaseMLLM, MultimodalMessage, pil_to_base64_png


class OpenAICompatibleClient(BaseMLLM):
    """Hỗ trợ GPT-4o, GPT-4o-mini, và các model mở trên OpenRouter như Qwen2.5-VL-72B."""

    def __init__(
        self,
        model_name: str,
        api_key_env: str = "OPENAI_API_KEY",
        base_url: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 2048,
    ):
        super().__init__(model_name=model_name, temperature=temperature, max_tokens=max_tokens)
        self.api_key_env = api_key_env
        self.base_url = base_url
        self._client: Any = None

    def _get_client(self) -> Any:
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
    ) -> str:
        payload: list[dict[str, Any]] = []
        for msg in messages:
            if not msg.images:
                payload.append({"role": msg.role, "content": msg.text})
            else:
                content: list[dict[str, Any]] = [{"type": "text", "text": msg.text}]
                for img in msg.images:
                    b64 = pil_to_base64_png(img)
                    content.append(
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}
                    )
                payload.append({"role": msg.role, "content": content})

        resp = self._get_client().chat.completions.create(
            model=self.model_name,
            messages=payload,
            temperature=self.temperature if temperature is None else temperature,
            max_tokens=self.max_tokens if max_tokens is None else max_tokens,
        )
        return resp.choices[0].message.content or ""


class GeminiAPIClient(BaseMLLM):
    """Adapter cho Google Gemini qua SDK chính thức google-genai."""

    def __init__(
        self,
        model_name: str = "gemini-2.5-flash",
        api_key_env: str = "GEMINI_API_KEY",
        temperature: float = 0.0,
        max_tokens: int = 2048,
    ):
        super().__init__(model_name=model_name, temperature=temperature, max_tokens=max_tokens)
        self.api_key_env = api_key_env
        self._client: Any = None

    def _get_client(self) -> Any:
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
    ) -> str:
        from google.genai import types

        system_chunks: list[str] = []
        contents: list[types.Content] = []

        for msg in messages:
            if msg.role == "system":
                system_chunks.append(msg.text)
                continue
            role = "model" if msg.role == "assistant" else "user"
            parts: list[Any] = [msg.text]
            for img in msg.images:
                parts.append(img.convert("RGB"))
            contents.append(types.Content(role=role, parts=parts))

        config = types.GenerateContentConfig(
            system_instruction="\n\n".join(system_chunks) if system_chunks else None,
            temperature=self.temperature if temperature is None else temperature,
            max_output_tokens=self.max_tokens if max_tokens is None else max_tokens,
        )
        resp = self._get_client().models.generate_content(
            model=self.model_name,
            contents=contents,
            config=config,
        )
        return resp.text or ""
