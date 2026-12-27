"""Kiểu dữ liệu đầu ra chung cho mọi hệ thống trả lời (baseline, ReAct, ChartAgent).

Mỗi hệ thống trả về `SystemOutput`; runner thí nghiệm gộp nó với thông tin mẫu (manifest) thành một
dòng trong `predictions.jsonl` và ghi trace đầy đủ ra `traces/<sample_id>.json`.

Usage:
    from src.agent.types import SystemOutput
    out = SystemOutput(answer="4.2", route="agent_loop", termination="answer", steps=5)
    print(out.to_record())
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class SystemOutput:
    """Kết quả của một hệ thống trên một mẫu.

    Attributes:
        answer: Đáp án cuối (chuỗi đã tách).
        route: "baseline" | "direct_mllm" | "agent_loop" | "fallback_mllm" | "react".
        termination: Cách kết thúc ("direct", "answer", "fallback_requested", "max_steps", "stalled", "forced_answer", "error"...).
        steps: Số bước ReAct (0 với baseline/direct).
        latency_sec: Tổng thời gian xử lý mẫu.
        raw_response: Phản hồi thô cuối cùng của MLLM (để kiểm tra parser).
        metadata: Metadata biểu đồ (ChartAgent).
        question_type: "numeric" | "qualitative" | None.
        routing_reason: Lý do định tuyến.
        fallback_reason: Lý do fallback (nếu có).
        agent_answer: Đáp án vòng agent trước khi fallback (nếu có).
        mllm_calls: Số lượt gọi MLLM.
        tool_calls: Số lời gọi tool cấp ngoài cùng.
        tool_errors: Số lời gọi tool lỗi.
        error: Lỗi hệ thống (nếu mẫu bị lỗi).
        trace: Trace đầy đủ (dict) — runner ghi ra file riêng, không đưa vào predictions.jsonl.
    """

    answer: str
    route: str
    termination: str
    steps: int = 0
    latency_sec: float = 0.0
    raw_response: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    question_type: str | None = None
    routing_reason: str | None = None
    fallback_reason: str | None = None
    agent_answer: str | None = None
    mllm_calls: int = 0
    tool_calls: int = 0
    tool_errors: int = 0
    error: str | None = None
    trace: dict[str, Any] | None = None

    def to_record(self) -> dict[str, Any]:
        """Dict để ghi predictions.jsonl (bỏ trace và rút gọn metadata).

        Returns:
            Dict kết quả.
        """
        rec = asdict(self)
        rec.pop("trace", None)
        rec["prediction"] = rec.pop("answer")
        rec["raw_response"] = (self.raw_response or "")[:2000]
        md = self.metadata or {}
        rec["metadata"] = {
            k: md.get(k)
            for k in ("chart_type", "chart_type_canonical", "chart_family", "annotation_type", "title", "legend", "x_axis_tickers", "y_axis_tickers")
            if k in md
        }
        return rec
