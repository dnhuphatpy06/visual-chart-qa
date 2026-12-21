"""Tiện ích gọi MLLM có ghi vết dùng chung cho orchestrator, ChartAgent, ReAct và baseline.

`traced_generate` = `generate_with_retry` + ghi lượt gọi vào `TraceRecorder` (mục đích, phản hồi,
độ trễ, token, số ảnh) + (tùy chọn) thu nhỏ ảnh trước khi gửi để tiết kiệm VRAM/token.

Usage:
    from src.agent.llm_utils import traced_generate
    text = traced_generate(mllm, messages, purpose="metadata", trace=rec, max_tokens=512)
"""

from __future__ import annotations

from typing import Any

from PIL import Image

from src.agent.trace import TraceRecorder
from src.mllm.base import BaseMLLM, MultimodalMessage, generate_with_retry


def resize_for_mllm(image: Image.Image, max_side: int | None) -> Image.Image:
    """Thu nhỏ ảnh để cạnh dài không vượt `max_side` (giữ tỉ lệ).

    Args:
        image: Ảnh PIL.
        max_side: Cạnh dài tối đa (None/<=0 = giữ nguyên).

    Returns:
        Ảnh (có thể là chính ảnh gốc).
    """
    if not max_side or max_side <= 0 or max(image.size) <= max_side:
        return image
    scale = max_side / max(image.size)
    return image.resize((max(1, int(image.width * scale)), max(1, int(image.height * scale))), Image.LANCZOS)


def traced_generate(
    mllm: BaseMLLM,
    messages: list[MultimodalMessage],
    purpose: str,
    trace: TraceRecorder | None = None,
    max_tokens: int | None = None,
    stop: list[str] | None = None,
    temperature: float | None = None,
    retries: int = 2,
    log_prompt: bool = True,
) -> str:
    """Gọi MLLM (có thử lại) và ghi lượt gọi vào trace.

    Args:
        mllm: Adapter MLLM.
        messages: Hội thoại.
        purpose: Mục đích lượt gọi (ghi vào trace).
        trace: Bộ ghi vết (None = không ghi).
        max_tokens: Số token sinh tối đa.
        stop: Chuỗi dừng.
        temperature: Nhiệt độ (None = mặc định của model).
        retries: Số lần thử lại khi lỗi tạm thời (API).
        log_prompt: Ghi prompt (văn bản lượt user cuối) vào trace.

    Returns:
        Phản hồi văn bản.

    Raises:
        Exception: Lỗi của MLLM sau khi hết lượt thử (được ghi vào trace trước khi ném).
    """
    n_images = sum(len(m.images) for m in messages)
    prompt = messages[-1].text if (log_prompt and messages) else None
    try:
        text, info = generate_with_retry(mllm, messages, temperature=temperature, max_tokens=max_tokens, stop=stop, retries=retries)
    except Exception as exc:
        if trace is not None:
            trace.log_mllm_call(purpose, "", {"error": f"{type(exc).__name__}: {exc}"[:500]}, prompt=prompt, n_images=n_images)
        raise
    if trace is not None:
        trace.log_mllm_call(purpose, text, info, prompt=prompt, n_images=n_images)
    return text


def describe_messages(messages: list[MultimodalMessage]) -> list[dict[str, Any]]:
    """Tóm tắt hội thoại (vai trò, độ dài, số ảnh) để in/debug.

    Args:
        messages: Hội thoại.

    Returns:
        Danh sách dict tóm tắt.
    """
    return [{"role": m.role, "chars": len(m.text), "images": len(m.images)} for m in messages]
