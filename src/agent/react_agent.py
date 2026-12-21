"""Agent ReAct cho hai ablation của paper (mục 5.4, prompt N.2.3):

- E4 `toolset="none"`: ReAct không có công cụ thị giác. Action là code Python thuần để tính toán trên
  các giá trị model TỰ ƯỚC LƯỢNG từ ảnh; không truy cập được `chart_image` (để cô lập vai trò của tool).
- E5 `toolset="basic"`: ReAct + `crop`/`zoom`; model có thể phóng to vùng ảnh và display() để nhìn lại.

Khác ChartAgent: không trích metadata, không Smart Routing, không ICL theo loại biểu đồ, không tool
chuyên biệt, không fallback (hết bước thì yêu cầu model chốt đáp án).

Usage:
    from src.agent.react_agent import ReActAgent
    agent = ReActAgent(mllm, toolset="basic", lang="en", max_steps=6)
    out = agent.run(img, "What is the value of A in 2020?", sample_id="demo", echo=True)
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from PIL import Image

from src.agent.executor import ExecutionResult, PythonToolExecutor
from src.agent.react_loop import ReActLoop, ReActProtocol
from src.agent.trace import TraceRecorder
from src.agent.types import SystemOutput
from src.mllm.base import BaseMLLM, MultimodalMessage
from src.prompts import get_prompts


class ReActAgent:
    """ReAct agent (không tool / tool ảnh cơ bản) có ghi vết."""

    def __init__(
        self,
        mllm: BaseMLLM,
        toolset: str = "none",
        lang: str = "en",
        max_steps: int = 6,
        max_new_tokens_per_step: int = 768,
        max_images_per_step: int = 2,
        max_images_in_context: int = 3,
        intermediate_image_max_side: int = 896,
        exec_timeout_sec: float = 60.0,
        max_stdout_chars: int = 2500,
        stop_sequences: list[str] | None = None,
        **_: Any,
    ):
        """Khởi tạo agent.

        Args:
            mllm: MLLM.
            toolset: "none" (E4) | "basic" (E5).
            lang: "en" | "vi".
            max_steps: Số bước tối đa.
            max_new_tokens_per_step: Token tối đa mỗi bước.
            max_images_per_step: Ảnh tối đa gửi lại mỗi bước.
            max_images_in_context: Ảnh trung gian tối đa trong ngữ cảnh.
            intermediate_image_max_side: Cạnh dài tối đa ảnh trung gian.
            exec_timeout_sec: Giới hạn thời gian mỗi khối code.
            max_stdout_chars: Số ký tự stdout tối đa.
            stop_sequences: Chuỗi dừng (mặc định "Observation:").
            **_: Bỏ qua khóa cấu hình không dùng.

        Raises:
            ValueError: toolset không hợp lệ.
        """
        if toolset not in ("none", "basic"):
            raise ValueError("ReActAgent chỉ hỗ trợ toolset 'none' hoặc 'basic'.")
        self.mllm = mllm
        self.toolset = toolset
        self.lang = lang
        self.prompts = get_prompts(lang)
        self.max_steps = max_steps
        self.max_new_tokens = max_new_tokens_per_step
        self.max_images_per_step = max_images_per_step
        self.max_images_in_context = max_images_in_context
        self.image_max_side = intermediate_image_max_side
        self.exec_timeout_sec = exec_timeout_sec
        self.max_stdout_chars = max_stdout_chars
        self.stop = stop_sequences or ["\nObservation:", "Observation:"]
        self.system_name = f"react_{toolset}"

    def _observation(self, res: ExecutionResult, n_images: int, attached: bool) -> str:  # noqa: ARG002
        """Observation theo định dạng ReAct.

        Args:
            res: Kết quả thực thi.
            n_images: Số ảnh gửi kèm.
            attached: (không dùng) ảnh luôn được gửi.

        Returns:
            Chuỗi Observation.
        """
        return self.prompts.react_observation(res.stdout, n_images, res.error)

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
            artifacts_dir: Thư mục ảnh trung gian.
            echo: In tiến trình.
            sample_info: Thông tin mẫu ghi kèm trace.

        Returns:
            SystemOutput.
        """
        t0 = time.perf_counter()
        chart_image = chart_image.convert("RGB")
        trace = TraceRecorder(sample_id, artifacts_dir, echo=echo, system=self.system_name, query=query, **(sample_info or {}))
        trace.stage("config", lang=self.lang, toolset=self.toolset, max_steps=self.max_steps, image_size=list(chart_image.size))
        executor = PythonToolExecutor(chart_image, {}, toolset=self.toolset, timeout_sec=self.exec_timeout_sec,
                                      max_stdout_chars=self.max_stdout_chars)
        if self.toolset == "none":
            # E4: không cho truy cập ảnh / thư viện ảnh -> chỉ tính toán số học
            for key in ("chart_image", "Image", "np"):
                executor.namespace.pop(key, None)
        prompt = self.prompts.react_user_prompt(query, self.toolset)
        messages = [MultimodalMessage("user", prompt, [chart_image])]
        trace.add_message("user", prompt, [chart_image], tag="input")
        protocol = ReActProtocol(
            observation=self._observation,
            no_code_text=self.prompts.react_obs_no_action,
            force_answer_text=self.prompts.react_force_answer,
            allow_fallback=False,
            require_terminate=False,
        )
        loop = ReActLoop(
            self.mllm, executor, protocol, trace=trace, max_steps=self.max_steps, max_new_tokens=self.max_new_tokens,
            stop=self.stop, visual_feedback=True, include_tool_visuals=False,
            max_images_per_step=self.max_images_per_step, max_images_in_context=self.max_images_in_context,
            image_max_side=self.image_max_side, on_max_steps="force_answer",
        )
        out = SystemOutput(answer="", route="react", termination="")
        res = loop.run(messages)
        out.answer = res.answer or ""
        out.termination = res.termination
        out.raw_response = res.last_reply
        out.tool_calls, out.tool_errors, out.error = res.tool_calls, res.tool_errors, res.error
        out.latency_sec = round(time.perf_counter() - t0, 3)
        out.mllm_calls = len(trace.data["mllm_calls"])
        trace.finalize(out.answer, out.route, out.termination, error=out.error)
        out.steps = len(trace.data["steps"])
        out.trace = trace.to_dict()
        return out
