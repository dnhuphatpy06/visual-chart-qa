"""Lõi ChartAgent (paper mục 3, Hình 2): Orchestrator (metadata + phân loại câu hỏi + Smart Routing)
-> vòng ReAct với 16 tool thị giác + Visual Self-Verification -> Fallback về MLLM gốc.

Các thành phần có thể bật/tắt để ablation qua `ChartAgentConfig`:
- `enable_smart_routing`: tắt = mọi câu hỏi đều vào vòng agent.
- `use_few_shot_icl`: tắt = không chèn ví dụ ICL theo loại biểu đồ.
- `enable_visual_self_verification`: tắt = không gửi ảnh trung gian cho model (chỉ gửi văn bản).
- `enable_fallback`: tắt = khi agent thất bại vẫn dùng đáp án của agent (hoặc rỗng).
- `toolset`: "chart" (paper) | "chart+basic".
- `segmentation_backend` (cấu hình tool): "sam" | "color".

Luồng của một mẫu (mọi bước ghi vào trace):
1. metadata = orchestrator.extract_metadata(ảnh)        -> stage "metadata"
2. qtype = orchestrator.classify_question(câu hỏi)      -> stage "question_type"
3. routing = orchestrator.route(metadata, qtype)        -> stage "routing"
   (cần agent và `metadata_repair_rounds` > 0: orchestrator.repair_axes hỏi lại thông tin trục -> stage "metadata_repair")
4a. Không cần agent -> trả lời trực tiếp (prompt CoT N.2.2) -> route "direct_mllm".
4b. Cần agent -> chọn ICL -> dựng prompt N.1 -> ReActLoop -> route "agent_loop";
    FALLBACK / hết bước / lỗi -> trả lời trực tiếp -> route "fallback_mllm".

Usage:
    from src.agent.chart_agent import ChartAgent, ChartAgentConfig
    agent = ChartAgent(mllm, config=ChartAgentConfig(lang="en", max_steps=10))
    out = agent.run(img, "What is the GDP growth of India in 2020?", sample_id="demo", echo=True)
    print(out.answer, out.route, out.termination)
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

from PIL import Image

from src.agent.executor import ExecutionResult, PythonToolExecutor
from src.agent.llm_utils import resize_for_mllm, traced_generate
from src.agent.orchestrator import ChartOrchestrator
from src.agent.react_loop import ReActLoop, ReActProtocol
from src.agent.trace import TraceRecorder
from src.agent.types import SystemOutput
from src.mllm.base import BaseMLLM, MultimodalMessage
from src.prompts import get_prompts
from src.prompts.answer_parsing import parse_free_answer
from src.prompts.icl_examples import icl_key_for


@dataclass
class ChartAgentConfig:
    """Cấu hình ChartAgent (khóa trùng tên với mục `agent` trong configs/default.yaml).

    Xem giải thích từng khóa trong configs/default.yaml.
    """

    lang: str = "en"
    max_steps: int = 10
    enable_smart_routing: bool = True
    enable_visual_self_verification: bool = True
    enable_fallback: bool = True
    use_few_shot_icl: bool = True
    question_classifier: str = "llm"
    split_classification: bool = False
    two_step_metadata: bool = False
    disambiguate_area_stacked: bool = False
    metadata_repair_rounds: int = 0
    metadata_max_tokens: int = 768
    repair_max_tokens: int = 512
    tool_definitions: str = "full"
    include_chart_type_guide: bool = True
    include_basic_tools: bool = False
    max_images_in_context: int = 3
    max_images_per_step: int = 2
    intermediate_image_max_side: int = 896
    tool_image_max_side: int = 2000
    max_new_tokens_per_step: int = 768
    stop_sequences: list[str] = field(default_factory=lambda: ["OBSERVATION:", "\nObservation:"])
    exec_timeout_sec: float = 180.0
    max_stdout_chars: int = 2500
    on_max_steps: str = "fallback"
    direct_answer_style: str = "cot"
    auto_display_tool_visuals: bool = True

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None, **overrides: Any) -> "ChartAgentConfig":
        """Tạo cấu hình từ dict (bỏ qua khóa lạ như orchestrator_model).

        Args:
            d: Dict cấu hình (vd cfg["agent"]).
            **overrides: Ghi đè.

        Returns:
            ChartAgentConfig.
        """
        names = {f.name for f in fields(cls)}
        merged = {**(d or {}), **overrides}
        return cls(**{k: v for k, v in merged.items() if k in names})


class ChartAgent:
    """Tác tử đa phương thức trả lời câu hỏi biểu đồ theo ChartAgent (ACL 2026)."""

    system_name = "chartagent"

    def __init__(self, reasoning_mllm: BaseMLLM, orchestrator_mllm: BaseMLLM | None = None, config: ChartAgentConfig | None = None):
        """Khởi tạo agent.

        Args:
            reasoning_mllm: MLLM cho vòng ReAct và trả lời trực tiếp.
            orchestrator_mllm: MLLM cho metadata/phân loại (None = dùng chung).
            config: Cấu hình.
        """
        self.cfg = config or ChartAgentConfig()
        self.mllm = reasoning_mllm
        self.prompts = get_prompts(self.cfg.lang)
        self.orchestrator = ChartOrchestrator(
            orchestrator_mllm or reasoning_mllm, lang=self.cfg.lang, question_classifier=self.cfg.question_classifier,
            split_classification=self.cfg.split_classification,
            two_step_metadata=self.cfg.two_step_metadata,
            disambiguate_area_stacked=self.cfg.disambiguate_area_stacked,
            repair_rounds=self.cfg.metadata_repair_rounds,
            metadata_max_tokens=self.cfg.metadata_max_tokens, repair_max_tokens=self.cfg.repair_max_tokens,
        )
        self.toolset = "chart+basic" if self.cfg.include_basic_tools else "chart"

    # ------------------------------------------------------------------
    def _direct_answer(self, image: Image.Image, query: str, purpose: str, trace: TraceRecorder | None) -> tuple[str, str]:
        """Trả lời trực tiếp bằng MLLM gốc (đường direct và fallback).

        Args:
            image: Ảnh biểu đồ.
            query: Câu hỏi.
            purpose: "direct_answer" | "fallback".
            trace: Bộ ghi vết.

        Returns:
            (đáp án đã tách, phản hồi thô).
        """
        prompt = self.prompts.baseline(self.cfg.direct_answer_style).format(query=query)
        resp = traced_generate(self.mllm, [MultimodalMessage("user", prompt, [image])], purpose=purpose, trace=trace, max_tokens=768)
        return parse_free_answer(resp, self.cfg.direct_answer_style), resp

    def _observation(self, res: ExecutionResult, n_images: int, attached: bool) -> str:
        """OBSERVATION theo prompt của ChartAgent.

        Args:
            res: Kết quả thực thi.
            n_images: Số ảnh (gửi kèm hoặc tạo ra).
            attached: Ảnh có được gửi không.

        Returns:
            Chuỗi OBSERVATION.
        """
        return self.prompts.observation(res.stdout, n_images, res.error, images_attached=attached)

    # ------------------------------------------------------------------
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
            sample_id: Mã mẫu (tên file trace/ảnh).
            artifacts_dir: Thư mục lưu ảnh trung gian (None = không lưu).
            echo: In tiến trình (demo).
            sample_info: Thông tin mẫu ghi kèm trace (label, image_path, chart_type...).

        Returns:
            SystemOutput (kèm trace đầy đủ).
        """
        t0 = time.perf_counter()
        cfg = self.cfg
        trace = TraceRecorder(sample_id, artifacts_dir, echo=echo, system=self.system_name, query=query, **(sample_info or {}))
        trace.stage("config", lang=cfg.lang, toolset=self.toolset, max_steps=cfg.max_steps,
                    smart_routing=cfg.enable_smart_routing, icl=cfg.use_few_shot_icl,
                    visual_self_verification=cfg.enable_visual_self_verification, fallback=cfg.enable_fallback,
                    image_size=list(chart_image.size))
        chart_image = chart_image.convert("RGB")
        out = SystemOutput(answer="", route="", termination="")
        try:
            metadata = self.orchestrator.extract_metadata(chart_image, trace)
            qtype = self.orchestrator.classify_question(query, trace)
            decision = self.orchestrator.route(metadata, qtype, cfg.enable_smart_routing)
            trace.stage("routing", use_agent=decision.use_agent, reason=decision.reason,
                        annotation_type=metadata.get("annotation_type"), question_type=qtype)
            out.metadata, out.question_type, out.routing_reason = metadata, qtype, decision.reason

            if not decision.use_agent:
                ans, resp = self._direct_answer(chart_image, query, "direct_answer", trace)
                out.answer, out.route, out.termination, out.raw_response = ans, "direct_mllm", "direct", resp
            else:
                # Chỉ sửa trục cho mẫu vào agent: đường trả lời trực tiếp không dùng metadata
                metadata = out.metadata = self.orchestrator.repair_axes(chart_image, metadata, trace)
                self._run_agent(chart_image, query, metadata, trace, out)
        except Exception as exc:  # noqa: BLE001 - lỗi một mẫu không được làm dừng cả thí nghiệm
            out.error = f"{type(exc).__name__}: {exc}"[:800]
            trace.stage("error", error=out.error)
            if cfg.enable_fallback and not out.answer:
                try:
                    ans, resp = self._direct_answer(chart_image, query, "fallback", trace)
                    out.answer, out.raw_response = ans, resp
                    out.route, out.termination, out.fallback_reason = "fallback_mllm", "error", out.error
                except Exception as exc2:  # noqa: BLE001
                    out.route, out.termination = out.route or "error", "error"
                    out.error += f" | fallback failed: {exc2}"[:300]
            else:
                out.route, out.termination = out.route or "error", "error"

        out.latency_sec = round(time.perf_counter() - t0, 3)
        out.mllm_calls = len(trace.data["mllm_calls"])
        trace.finalize(out.answer, out.route, out.termination, fallback_reason=out.fallback_reason,
                       agent_answer=out.agent_answer, error=out.error)
        out.steps = len(trace.data["steps"])
        out.trace = trace.to_dict()
        return out

    def _run_agent(self, chart_image: Image.Image, query: str, metadata: dict[str, Any], trace: TraceRecorder, out: SystemOutput) -> None:
        """Chạy vòng ReAct với tool và xử lý fallback; ghi kết quả vào `out`.

        Args:
            chart_image: Ảnh biểu đồ.
            query: Câu hỏi.
            metadata: Metadata.
            trace: Bộ ghi vết.
            out: Đầu ra cần điền.
        """
        cfg = self.cfg
        chart_type = metadata.get("chart_type") or metadata.get("chart_type_canonical")
        icl_key = icl_key_for(chart_type) if cfg.use_few_shot_icl else None
        trace.stage("icl", enabled=cfg.use_few_shot_icl, chart_type=chart_type,
                    chart_type_canonical=metadata.get("chart_type_canonical"), chart_family=metadata.get("chart_family"),
                    icl_example=icl_key)
        user_prompt = self.prompts.agent_user_prompt(
            query=query,
            metadata_json=json.dumps({k: v for k, v in metadata.items() if k not in ("chart_type_canonical", "chart_family", "chart_type_evidence")}, ensure_ascii=False, indent=1),
            chart_type=chart_type,
            toolset=self.toolset,
            tool_definitions=cfg.tool_definitions,
            use_icl=cfg.use_few_shot_icl,
            include_chart_type_guide=cfg.include_chart_type_guide,
        )
        # Ảnh cho tool: thu nhỏ ảnh quá lớn (ChartX có ảnh > 10MP) để OCR/SAM không quá chậm
        tool_image = resize_for_mllm(chart_image, cfg.tool_image_max_side)
        if tool_image.size != chart_image.size:
            trace.stage("tool_image_resized", original=list(chart_image.size), resized=list(tool_image.size))
        executor = PythonToolExecutor(tool_image, metadata, toolset=self.toolset, timeout_sec=cfg.exec_timeout_sec,
                                      max_stdout_chars=cfg.max_stdout_chars)
        messages: list[MultimodalMessage] = []
        for role, text, imgs, tag in (("system", self.prompts.system_prompt, [], "system"),
                                      ("user", user_prompt, [chart_image], "input")):
            messages.append(MultimodalMessage(role, text, imgs))
            trace.add_message(role, text, imgs, tag=tag)
        protocol = ReActProtocol(
            observation=self._observation,
            no_code_text=self.prompts.obs_no_code,
            force_answer_text=self.prompts.force_answer,
            allow_fallback=cfg.enable_fallback,
            require_terminate=True,
        )
        loop = ReActLoop(
            self.mllm, executor, protocol, trace=trace, max_steps=cfg.max_steps,
            max_new_tokens=cfg.max_new_tokens_per_step, stop=cfg.stop_sequences,
            visual_feedback=cfg.enable_visual_self_verification, include_tool_visuals=cfg.auto_display_tool_visuals,
            max_images_per_step=cfg.max_images_per_step, max_images_in_context=cfg.max_images_in_context,
            image_max_side=cfg.intermediate_image_max_side, on_max_steps=cfg.on_max_steps,
        )
        res = loop.run(messages)
        out.tool_calls, out.tool_errors, out.raw_response = res.tool_calls, res.tool_errors, res.last_reply
        out.agent_answer = res.answer
        trace.stage("agent_loop_end", termination=res.termination, answer=res.answer, steps=res.steps,
                    fallback_reason=res.fallback_reason, tool_calls=res.tool_calls, tool_errors=res.tool_errors,
                    exec_errors=res.exec_errors, error=res.error)
        if res.answer is not None:
            out.answer, out.route, out.termination = res.answer, "agent_loop", res.termination
            return
        out.termination = res.termination
        out.fallback_reason = res.fallback_reason or res.termination
        if cfg.enable_fallback:
            ans, resp = self._direct_answer(chart_image, query, "fallback", trace)
            out.answer, out.route, out.raw_response = ans, "fallback_mllm", resp
        else:
            out.answer, out.route = "", "agent_loop"
