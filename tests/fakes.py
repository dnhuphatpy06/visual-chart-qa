"""MLLM giả cho kiểm thử offline: trả lời theo kịch bản soạn sẵn, không nạp model nào.

Usage:
    from tests.fakes import ScriptedMLLM
    mllm = ScriptedMLLM(['{"question_type": "numeric"}', "ANSWER: 3 TERMINATE"])
"""

from __future__ import annotations

from src.mllm.base import BaseMLLM, MultimodalMessage, apply_stop_sequences


class ScriptedMLLM(BaseMLLM):
    """MLLM trả lần lượt các phản hồi cho trước (áp dụng stop sequence như model thật).

    Attributes:
        replies: Phản hồi còn lại.
        calls: Danh sách hội thoại đã nhận (để kiểm tra ảnh/tin nhắn gửi đi).
    """

    def __init__(self, replies: list[str]):
        """Khởi tạo.

        Args:
            replies: Các phản hồi theo thứ tự lượt gọi.
        """
        super().__init__("scripted")
        self.replies = list(replies)
        self.calls: list[list[MultimodalMessage]] = []

    def describe(self) -> dict:
        """Mô tả model.

        Returns:
            Dict mô tả.
        """
        return {"name": "scripted"}

    def generate(self, messages, temperature=None, max_tokens=None, stop=None) -> str:
        """Trả phản hồi tiếp theo.

        Args:
            messages: Hội thoại.
            temperature: Bỏ qua.
            max_tokens: Bỏ qua.
            stop: Stop sequences.

        Returns:
            Phản hồi (đã cắt theo stop).
        """
        self.calls.append(list(messages))
        self.last_usage = {"n_messages": len(messages)}
        if not self.replies:
            raise RuntimeError("ScriptedMLLM: hết phản hồi")
        return apply_stop_sequences(self.replies.pop(0), stop)
