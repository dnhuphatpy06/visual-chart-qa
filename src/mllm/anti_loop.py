"""Cắt vòng lặp khi model local sinh văn bản (vd mốc trục `"9/24", "9/24", ...` đến hết max_tokens làm hỏng JSON).

Chỉ can thiệp khi phần đuôi đang sinh là MỘT ĐOẠN lặp liên tiếp đủ nhiều lần: cấm token mở đầu lần lặp kế tiếp,
buộc model chọn token khác. Đầu ra không lặp thì không đổi (khác `repetition_penalty` / `no_repeat_ngram_size`, vốn
phạt cả dấu ngoặc, dấu phẩy và các mốc số hợp lệ). Không import torch/transformers nên test được trên máy không GPU.

Usage:
    from src.mllm.anti_loop import BreakRepetition
    kw["logits_processor"] = LogitsProcessorList([BreakRepetition(repeats=10)])
"""

from __future__ import annotations

from math import ceil
from typing import Any

MAX_PERIOD = 40   # độ dài tối đa (token) của một đoạn lặp
MIN_TOKENS = 30   # đoạn lặp ngắn phải phủ ít nhất chừng này token (số như 100000000000 có hơn 10 chữ số 0 liền nhau)


def next_in_loop(
    ids: list[int], repeats: int = 10, max_period: int = MAX_PERIOD, min_tokens: int = MIN_TOKENS
) -> int | None:
    """Token sẽ được sinh tiếp nếu vòng lặp ở cuối `ids` còn tiếp diễn.

    Args:
        ids: Dãy token đã có.
        repeats: Số lần lặp liên tiếp tối thiểu.
        max_period: Độ dài tối đa của đoạn lặp.
        min_tokens: Tổng số token tối thiểu mà các lần lặp phải phủ.

    Returns:
        Token mở đầu lần lặp kế tiếp, None nếu không có vòng lặp.
    """
    for period in range(1, max_period + 1):
        times = max(repeats, ceil(min_tokens / period))
        span = period * times
        if span <= len(ids) and ids[-span:] == ids[-period:] * times:
            return ids[-period]
    return None


class BreakRepetition:
    """Logits processor: đặt -inf cho token mở đầu lần lặp kế tiếp (dùng một đối tượng cho mỗi lượt sinh).

    Attributes:
        blocked: Số lần đã can thiệp.
    """

    def __init__(self, repeats: int = 10):
        """Khởi tạo.

        Args:
            repeats: Số lần lặp liên tiếp mới coi là vòng lặp (nhãn tháng thật trên trục lặp khoảng 4-5 lần).
        """
        self.repeats = repeats
        self.window = max(repeats * MAX_PERIOD, MIN_TOKENS + MAX_PERIOD)
        self.blocked = 0

    def __call__(self, input_ids: Any, scores: Any) -> Any:
        """Chặn token tiếp diễn vòng lặp của từng dòng trong batch.

        Args:
            input_ids: Tensor (batch, độ dài) các token đã có.
            scores: Tensor (batch, vocab) điểm của token kế tiếp.

        Returns:
            `scores` (sửa tại chỗ).
        """
        for row in range(input_ids.shape[0]):
            token = next_in_loop(input_ids[row, -self.window:].tolist(), self.repeats)
            if token is not None:
                scores[row, token] = float("-inf")
                self.blocked += 1
        return scores
