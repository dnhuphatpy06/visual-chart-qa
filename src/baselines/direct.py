"""Baseline trả lời trực tiếp bằng một lượt gọi MLLM (không tool):

- E1 `style="zeroshot"`: prompt N.2.1 (một từ / cụm từ ngắn).
- E2 `style="cot"`: prompt N.2.2 (suy luận từng bước, "My final answer is ...").
- E3 `style="chart_specific"`: model chuyên biệt cho biểu đồ (ChartInstruct-LLaMA2 / ChartGemma),
  truyền câu hỏi trần; khuôn prompt riêng nằm ở `prompt_template` của preset model.

Trace của baseline gồm prompt, phản hồi thô, đáp án đã tách và độ trễ.

Usage:
    from src.baselines.direct import DirectBaseline
    base = DirectBaseline(mllm, style="cot", lang="en")
    out = base.run(img, "What is the value of A in 2020?", sample_id="demo", echo=True)
    print(out.answer)
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from PIL import Image

from src.agent.llm_utils import traced_generate
from src.agent.trace import TraceRecorder
from src.agent.types import SystemOutput
from src.mllm.base import BaseMLLM, MultimodalMessage
from src.prompts import get_prompts
from src.prompts.answer_parsing import extract_final_answer, parse_free_answer


def parse_direct_answer(response: str, style: str) -> str:
    """Tách đáp án từ phản hồi baseline (bao của `parse_free_answer`).

    Args:
        response: Phản hồi thô.
        style: "zeroshot" | "cot" | "chart_specific".

    Returns:
        Đáp án.
    """
    return parse_free_answer(response, style)


class DirectBaseline:
    """Baseline một lượt gọi MLLM."""

    def __init__(self, mllm: BaseMLLM, style: str = "zeroshot", lang: str = "en", max_tokens: int | None = None):
        """Khởi tạo baseline.

        Args:
            mllm: MLLM.
            style: "zeroshot" | "cot" | "chart_specific".
            lang: "en" | "vi".
            max_tokens: Token tối đa (None: zeroshot 128, cot 1024, chart_specific 256).
        """
        self.mllm = mllm
        self.style = style
        self.lang = lang
        self.prompts = get_prompts(lang)
        self.template = self.prompts.baseline(style)
        self.max_tokens = max_tokens or {"zeroshot": 128, "cot": 1024}.get(style, 256)
        self.system_name = f"baseline_{style}"

    def run(
        self,
        chart_image: Image.Image,
        query: str,
        sample_id: str = "sample",
        artifacts_dir: str | Path | None = None,
        echo: bool = False,
        sample_info: dict[str, Any] | None = None,
    ) -> SystemOutput:
        """Trả lời một câu hỏi.

        Args:
            chart_image: Ảnh biểu đồ.
            query: Câu hỏi.
            sample_id: Mã mẫu.
            artifacts_dir: (không dùng — baseline không có ảnh trung gian).
            echo: In tiến trình.
            sample_info: Thông tin mẫu ghi kèm trace.

        Returns:
            SystemOutput.
        """
        t0 = time.perf_counter()
        trace = TraceRecorder(sample_id, None, echo=echo, system=self.system_name, query=query, **(sample_info or {}))
        prompt = self.template.format(query=query)
        trace.stage("prompt", style=self.style, lang=self.lang, prompt=prompt, image_size=list(chart_image.size))
        out = SystemOutput(answer="", route="baseline", termination="direct")
        try:
            resp = traced_generate(self.mllm, [MultimodalMessage("user", prompt, [chart_image.convert("RGB")])],
                                   purpose=f"baseline_{self.style}", trace=trace, max_tokens=self.max_tokens)
            out.raw_response = resp
            out.answer = parse_direct_answer(resp, self.style)
            trace.stage("parse", answer=out.answer, parsed_by_pattern=extract_final_answer(resp) is not None)
        except Exception as exc:  # noqa: BLE001
            out.error = f"{type(exc).__name__}: {exc}"[:800]
            out.termination = "error"
            trace.stage("error", error=out.error)
        out.latency_sec = round(time.perf_counter() - t0, 3)
        out.mllm_calls = len(trace.data["mllm_calls"])
        trace.finalize(out.answer, out.route, out.termination, error=out.error)
        out.trace = trace.to_dict()
        return out
