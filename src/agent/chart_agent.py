"""Lõi ChartAgent: Smart Routing + Vòng lặp ReAct + Visual Self-Verification + Fallback."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any

from PIL import Image

from src.agent.executor import PythonToolExecutor
from src.agent.orchestrator import ChartOrchestrator
from src.mllm.base import BaseMLLM, MultimodalMessage
from src.prompts import (
    BASELINE_COT_VI,
    SYSTEM_PROMPT_VI,
    TOOL_DEFINITIONS_SUMMARY,
    retrieve_icl_example,
)


@dataclass
class AgentRunResult:
    answer: str
    route: str  # "direct_mllm" | "agent_loop" | "fallback_mllm"
    steps: int
    latency_sec: float
    metadata: dict[str, Any] = field(default_factory=dict)
    trajectory: list[dict[str, Any]] = field(default_factory=list)


def _extract_python_code(text: str) -> str | None:
    match = re.search(r"```python\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    return match.group(1).strip() if match else None


def _extract_answer(text: str) -> str | None:
    match = re.search(r"ANSWER\s*:\s*(.+)", text, flags=re.IGNORECASE)
    if not match:
        return None
    ans = match.group(1).strip()
    return re.sub(r"\s*TERMINATE.*$", "", ans, flags=re.IGNORECASE).strip()


class ChartAgent:
    """Triển khai khung ChartAgent hướng tiếng Việt theo bài báo ACL 2026."""

    def __init__(
        self,
        reasoning_mllm: BaseMLLM,
        orchestrator_mllm: BaseMLLM | None = None,
        max_steps: int = 15,
        enable_smart_routing: bool = True,
        enable_fallback: bool = True,
        use_few_shot_icl: bool = True,
    ):
        self.mllm = reasoning_mllm
        self.orchestrator = ChartOrchestrator(orchestrator_mllm or reasoning_mllm)
        self.max_steps = max_steps
        self.enable_smart_routing = enable_smart_routing
        self.enable_fallback = enable_fallback
        self.use_few_shot_icl = use_few_shot_icl

    def _direct_answer(self, chart_image: Image.Image, query: str) -> str:
        prompt = BASELINE_COT_VI.format(query=query)
        resp = self.mllm.generate([MultimodalMessage(role="user", text=prompt, images=[chart_image])])
        return _extract_answer(resp) or resp.strip()

    def run(self, chart_image: Image.Image, query: str) -> AgentRunResult:
        t0 = time.perf_counter()
        metadata = self.orchestrator.extract_metadata(chart_image)
        qtype = self.orchestrator.classify_question(query)

        if self.enable_smart_routing and not self.orchestrator.should_use_agent_loop(metadata, qtype):
            ans = self._direct_answer(chart_image, query)
            return AgentRunResult(
                answer=ans,
                route="direct_mllm",
                steps=1,
                latency_sec=round(time.perf_counter() - t0, 3),
                metadata={**metadata, "question_type": qtype},
            )

        icl_block = retrieve_icl_example(metadata.get("chart_type", "")) if self.use_few_shot_icl else ""
        init_user_text = "\n\n".join(
            part
            for part in [
                TOOL_DEFINITIONS_SUMMARY,
                icl_block,
                f"CHART METADATA:\n{json.dumps(metadata, ensure_ascii=False, indent=2)}",
                f"CÂU HỎI CỦA NGƯỜI DÙNG: {query}",
            ]
            if part
        )

        messages: list[MultimodalMessage] = [
            MultimodalMessage(role="system", text=SYSTEM_PROMPT_VI),
            MultimodalMessage(role="user", text=init_user_text, images=[chart_image]),
        ]
        executor = PythonToolExecutor(chart_image=chart_image, metadata=metadata)
        trajectory: list[dict[str, Any]] = []

        for step in range(1, self.max_steps + 1):
            reply = self.mllm.generate(messages)
            messages.append(MultimodalMessage(role="assistant", text=reply))

            if "FALLBACK:" in reply.upper() and self.enable_fallback:
                ans = self._direct_answer(chart_image, query)
                trajectory.append({"step": step, "assistant": reply, "event": "fallback"})
                return AgentRunResult(
                    answer=ans,
                    route="fallback_mllm",
                    steps=step,
                    latency_sec=round(time.perf_counter() - t0, 3),
                    metadata={**metadata, "question_type": qtype},
                    trajectory=trajectory,
                )

            final_ans = _extract_answer(reply)
            if final_ans is not None and "TERMINATE" in reply.upper():
                trajectory.append({"step": step, "assistant": reply, "event": "terminate"})
                return AgentRunResult(
                    answer=final_ans,
                    route="agent_loop",
                    steps=step,
                    latency_sec=round(time.perf_counter() - t0, 3),
                    metadata={**metadata, "question_type": qtype},
                    trajectory=trajectory,
                )

            code = _extract_python_code(reply)
            if not code:
                messages.append(
                    MultimodalMessage(
                        role="user",
                        text="OBSERVATION: Không tìm thấy khối mã ```python```. Hãy viết mã gọi tool hoặc kết thúc bằng ANSWER: ... TERMINATE.",
                    )
                )
                trajectory.append({"step": step, "assistant": reply, "event": "no_code"})
                continue

            exec_res = executor.execute(code)
            obs_text = (
                f"OBSERVATION (Thực thi thành công):\n{exec_res.stdout or '(Không có stdout)'}\n"
                f"Số ảnh trực quan trung gian: {len(exec_res.displayed_images)}. "
                "Hãy quan sát ảnh và tự kiểm chứng kết quả trước khi đi tiếp."
                if exec_res.success
                else f"OBSERVATION (Lỗi thực thi):\n{exec_res.error}\nHãy sửa mã hoặc chọn công cụ thay thế."
            )
            messages.append(MultimodalMessage(role="user", text=obs_text, images=exec_res.displayed_images))
            trajectory.append(
                {
                    "step": step,
                    "assistant": reply,
                    "code": code,
                    "exec_success": exec_res.success,
                    "stdout": exec_res.stdout,
                    "error": exec_res.error,
                    "num_images": len(exec_res.displayed_images),
                }
            )

        # Hết max_steps -> Fallback an toàn về Base MLLM
        ans = self._direct_answer(chart_image, query) if self.enable_fallback else ""
        return AgentRunResult(
            answer=ans,
            route="fallback_mllm" if self.enable_fallback else "agent_loop",
            steps=self.max_steps,
            latency_sec=round(time.perf_counter() - t0, 3),
            metadata={**metadata, "question_type": qtype},
            trajectory=trajectory,
        )
