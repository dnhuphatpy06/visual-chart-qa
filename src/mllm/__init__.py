"""Lớp trừu tượng MLLM và các adapter (API Gemini/OpenAI-compatible, model HF local trên GPU).

Usage:
    from src.mllm import build_mllm, MultimodalMessage
    mllm = build_mllm("qwen25_vl_7b_local", cfg)          # chỉ chạy trên máy có GPU
    text = mllm.generate([MultimodalMessage(role="user", text="Q?", images=[img])])
"""

from src.mllm.base import BaseMLLM, MultimodalMessage, build_mllm

__all__ = ["BaseMLLM", "MultimodalMessage", "build_mllm"]
