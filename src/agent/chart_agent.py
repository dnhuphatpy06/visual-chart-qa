"""Lõi ChartAgent (paper mục 3, Hình 2): Orchestrator (metadata + phân loại câu hỏi + Smart Routing)
-> vòng ReAct với 16 tool thị giác + Visual Self-Verification -> Fallback về MLLM gốc.

Các thành phần có thể bật/tắt để ablation qua `ChartAgentConfig`:
- `enable_smart_routing`: tắt = mọi câu hỏi đều vào vòng agent.
- `use_few_shot_icl`: tắt = không chèn ví dụ ICL theo loại biểu đồ.
- `enable_visual_self_verification`: tắt = không gửi ảnh trung gian cho model (chỉ gửi văn bản).
- `enable_fallback`: tắt = khi agent thất bại vẫn dùng đáp án của agent (hoặc rỗng).
- `toolset`: "chart" (paper) | "chart+basic".
- `segmentation_backend` (cấu hình tool): "sam" | "color".

Cấu hình metadata ghi đè được (vd bộ cấu hình đã thử ở notebook 00b): `metadata_prompt` / `question_prompt` thay prompt
P1 / P2, `retry_chart_type`, `metadata_image_max_side`. `metadata_cache_path` bật cache metadata theo ảnh
(src/agent/metadata_cache.py): các câu hỏi cùng một ảnh dùng lại metadata của câu đầu, không gọi lại MLLM.

Luồng của một mẫu (mọi bước ghi vào trace):
1. metadata = orchestrator.extract_metadata(ảnh)        -> stage "metadata" (cache hit: cache_hit=True, không gọi MLLM)
2. qtype = orchestrator.classify_question(câu hỏi)      -> stage "question_type"
3. routing = orchestrator.route(metadata, qtype)        -> stage "routing"
   (cần agent và `metadata_repair_rounds` > 0: orchestrator.repair_axes hỏi lại thông tin trục -> stage "metadata_repair")
4a. Không cần agent -> trả lời trực tiếp (prompt CoT N.2.2) -> route "direct_mllm".
4b. Cần agent -> chọn ICL -> dựng prompt N.1 -> ReActLoop -> route "agent_loop";
    Hết bước hoặc `max_stalls` bước không tiến triển -> yêu cầu agent chốt đáp án (`on_max_steps: force_answer`).
    FALLBACK / không chốt được đáp án / lỗi -> trả lời trực tiếp -> route "fallback_mllm".

Usage:
    from src.agent.chart_agent import ChartAgent, ChartAgentConfig
    agent = ChartAgent(mllm, config=ChartAgentConfig(lang="en", max_steps=10))
    out = agent.run(img, "What is the GDP growth of India in 2020?", sample_id="demo", echo=True)
    print(out.answer, out.route, out.termination)
"""

from __future__ import annotations

import copy
import json
import time
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Any, Callable

from PIL import Image

from src.agent.executor import ExecutionResult, PythonToolExecutor
from src.agent.llm_utils import resize_for_mllm, traced_generate
from src.agent.metadata_cache import MetadataCache, metadata_namespace
from src.agent.orchestrator import ChartOrchestrator
from src.agent.react_loop import ReActLoop, ReActProtocol
from src.agent.trace import TraceRecorder
from src.agent.types import SystemOutput
from src.mllm.base import BaseMLLM, MultimodalMessage
from src.prompts import get_prompts
from src.prompts.answer_parsing import extract_final_answer, parse_free_answer
from src.prompts.icl_examples import icl_key_for

# Khóa metadata không đưa vào prompt của agent (khóa nội bộ hoặc chỉ để tool dùng ngầm)
_HIDDEN_METADATA_KEYS = ("chart_type_canonical", "chart_family", "chart_type_evidence", "title_bbox", "legend_bbox")


@dataclass
class ChartAgentConfig:
    """Cấu hình ChartAgent (khóa trùng tên với mục `agent` trong configs/default.yaml).

    Xem giải thích từng khóa trong configs/default.yaml.
    """

    lang: str = "en"
    max_steps: int = 10
    enable_smart_routing: bool = True
    heatmap_always_agent: bool = False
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
    metadata_prompt: str | None = None
    question_prompt: str | None = None
    retry_chart_type: bool = True
    metadata_image_max_side: int | None = None
    metadata_cache_path: str | None = None
    tool_cache: bool = False
    tool_cache_images: int = 4
    tool_definitions: str = "full"
    include_chart_type_guide: bool = True
    include_basic_tools: bool = False
    max_images_in_context: int = 3
    max_images_per_step: int = 2
    intermediate_image_max_side: int = 896
    tool_image_max_side: int = 2000
    max_new_tokens_per_step: int = 1024
    force_max_tokens: int = 256
    direct_max_tokens: int = 1536
    max_stalls: int = 2
    stop_sequences: list[str] = field(default_factory=lambda: ["OBSERVATION:", "\nObservation:"])
    exec_timeout_sec: float = 180.0
    max_stdout_chars: int = 2500
    on_max_steps: str = "force_answer"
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
        cfg = self.cfg
        orch_mllm = orchestrator_mllm or reasoning_mllm
        self.orchestrator = ChartOrchestrator(
            orch_mllm, lang=cfg.lang, question_classifier=cfg.question_classifier,
            image_max_side=cfg.metadata_image_max_side,
            split_classification=cfg.split_classification,
            two_step_metadata=cfg.two_step_metadata,
            disambiguate_area_stacked=cfg.disambiguate_area_stacked,
            repair_rounds=cfg.metadata_repair_rounds,
            metadata_max_tokens=cfg.metadata_max_tokens, repair_max_tokens=cfg.repair_max_tokens,
            retry_chart_type=cfg.retry_chart_type,
        )
        if cfg.metadata_prompt or cfg.question_prompt:  # prompt ghi đè (vd prompt P1 đã thử ở notebook 00b)
            base = self.orchestrator.prompts
            self.orchestrator.prompts = replace(base, metadata_extraction=cfg.metadata_prompt or base.metadata_extraction,
                                                question_type=cfg.question_prompt or base.question_type)
        self.toolset = "chart+basic" if cfg.include_basic_tools else "chart"
        self.metadata_cache: MetadataCache | None = None
        if cfg.metadata_cache_path:
            self.metadata_cache = MetadataCache(cfg.metadata_cache_path, self._metadata_namespace(orch_mllm))

    def _metadata_namespace(self, mllm: BaseMLLM) -> str:
        """Băm mọi yếu tố quyết định kết quả trích metadata (đổi một yếu tố thì cache cũ không còn dùng).

        Args:
            mllm: MLLM của orchestrator.

        Returns:
            Chuỗi namespace của cache.
        """
        cfg, o = self.cfg, self.orchestrator
        two_step = cfg.two_step_metadata and not cfg.split_classification
        prompts = {"metadata": o.prompts.metadata_extraction}
        if two_step:
            prompts = {"read": o.prompts.metadata_read, "type": o.prompts.metadata_type(None)}
        if cfg.split_classification:
            prompts["classify"] = o.prompts.classify
        if cfg.disambiguate_area_stacked:
            prompts["disambiguate"] = o.prompts.area_vs_stacked
        model = {k: v for k, v in (mllm.describe() or {}).items() if k != "device"}
        return metadata_namespace({
            "model": model, "lang": cfg.lang, "prompts": prompts, "two_step": two_step,
            "split": cfg.split_classification, "disambiguate": cfg.disambiguate_area_stacked,
            "retry_chart_type": cfg.retry_chart_type, "max_tokens": cfg.metadata_max_tokens,
            "image_max_side": cfg.metadata_image_max_side,
            # kết quả hỏi lại trục cũng nằm trong cache này
            "repair_rounds": cfg.metadata_repair_rounds, "repair_max_tokens": cfg.repair_max_tokens,
        })

    @property
    def cache_stats(self) -> dict[str, Any]:
        """Thống kê cache metadata (rỗng nếu tắt).

        Returns:
            Dict hits / misses / stores / loaded / saved_sec / path / namespace.
        """
        return dict(self.metadata_cache.stats) if self.metadata_cache is not None else {"enabled": False}

    def _cached_stage(self, image: Image.Image, kind: str, compute: Callable[[], dict[str, Any]],
                      trace: TraceRecorder) -> dict[str, Any]:
        """Lấy metadata (hoặc metadata sau khi hỏi lại trục) từ cache theo ảnh; chưa có thì tính rồi lưu.

        Hit: ghi lại stage của lần trích gốc kèm `cache_hit=True`, `cached_from`, `cached_latency_sec`, `cached_calls`
        (prompt/phản hồi của các lượt gọi gốc) và KHÔNG thêm lượt gọi MLLM nào vào trace.

        Args:
            image: Ảnh biểu đồ gốc (RGB).
            kind: "metadata" | "repair".
            compute: Hàm () -> metadata, ghi stage vào `trace` như bình thường.
            trace: Bộ ghi vết.

        Returns:
            Metadata.
        """
        stage_name = "metadata" if kind == "metadata" else "metadata_repair"
        cache = self.metadata_cache
        if cache is None:
            return compute()
        trace.metadata_cache_on = True
        entry = cache.get(image, kind)
        if entry is not None:
            payload = {k: v for k, v in (entry.get("stage") or {}).items() if k not in ("name", "t", "cache_hit")}
            if kind == "metadata" or payload:
                trace.stage(stage_name, **payload, cache_hit=True, cached_from=entry.get("sample_id"),
                            cached_latency_sec=entry.get("latency_sec"), cached_calls=entry.get("calls", []))
            return copy.deepcopy(entry["metadata"])  # code của agent có thể sửa `metadata`: không dùng chung bản cache
        n_calls, n_stages = len(trace.data["mllm_calls"]), len(trace.data["stages"])
        t0 = time.perf_counter()
        metadata = compute()
        stage = next((st for st in trace.data["stages"][n_stages:] if st.get("name") == stage_name), None)
        if stage is not None:
            stage["cache_hit"] = False
        calls = [{k: v for k, v in c.items()} for c in trace.data["mllm_calls"][n_calls:]]
        cache.put(image, {"metadata": metadata, "stage": stage or {}, "calls": calls, "sample_id": trace.sample_id,
                          "latency_sec": round(time.perf_counter() - t0, 3)}, kind)
        return metadata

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
        messages = [MultimodalMessage("user", prompt, [image])]
        resp = traced_generate(self.mllm, messages, purpose=purpose, trace=trace, max_tokens=self.cfg.direct_max_tokens)
        used = (getattr(self.mllm, "last_usage", None) or {}).get("completion_tokens") or 0
        if used >= self.cfg.direct_max_tokens and extract_final_answer(resp) is None:
            # Bị cắt giữa lập luận: dòng cuối là câu dở dang, không phải đáp án -> xin riêng đáp án trong một lượt ngắn
            messages += [MultimodalMessage("assistant", resp), MultimodalMessage("user", self.prompts.force_answer)]
            try:
                closing = traced_generate(self.mllm, messages, purpose=f"{purpose}_close", trace=trace,
                                          max_tokens=self.cfg.force_max_tokens, log_prompt=False)
            except Exception:  # noqa: BLE001 - lượt xin đáp án hỏng thì giữ phản hồi đầu
                closing = ""
            answer = extract_final_answer(closing)
            if answer is not None:
                return answer, f"{resp}\n\n{closing}"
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
            metadata = self._cached_stage(chart_image, "metadata",
                                          lambda: self.orchestrator.extract_metadata(chart_image, trace), trace)
            qtype = self.orchestrator.classify_question(query, trace)
            decision = self.orchestrator.route(metadata, qtype, cfg.enable_smart_routing, cfg.heatmap_always_agent)
            trace.stage("routing", use_agent=decision.use_agent, reason=decision.reason,
                        annotation_type=metadata.get("annotation_type"), question_type=qtype)
            out.metadata, out.question_type, out.routing_reason = metadata, qtype, decision.reason

            if not decision.use_agent:
                ans, resp = self._direct_answer(chart_image, query, "direct_answer", trace)
                out.answer, out.route, out.termination, out.raw_response = ans, "direct_mllm", "direct", resp
            else:
                # Chỉ sửa trục cho mẫu vào agent: đường trả lời trực tiếp không dùng metadata
                if self.orchestrator.repair_rounds > 0:
                    meta0 = metadata
                    metadata = self._cached_stage(chart_image, "repair",
                                                  lambda: self.orchestrator.repair_axes(chart_image, meta0, trace), trace)
                out.metadata = metadata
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
            # Hộp bao tiêu đề/chú giải chỉ để tool dùng ngầm (src/tools/layout.py), model không cần đọc
            metadata_json=json.dumps({k: v for k, v in metadata.items() if k not in _HIDDEN_METADATA_KEYS}, ensure_ascii=False, indent=1),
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
            truncated_text=self.prompts.obs_truncated,
            truncated_note=self.prompts.obs_truncated_note,
            repeated_note=self.prompts.obs_repeated,
            force_answer_text=self.prompts.force_answer,
            allow_fallback=cfg.enable_fallback,
            require_terminate=True,
        )
        loop = ReActLoop(
            self.mllm, executor, protocol, trace=trace, max_steps=cfg.max_steps,
            max_new_tokens=cfg.max_new_tokens_per_step, stop=cfg.stop_sequences,
            visual_feedback=cfg.enable_visual_self_verification, include_tool_visuals=cfg.auto_display_tool_visuals,
            max_images_per_step=cfg.max_images_per_step, max_images_in_context=cfg.max_images_in_context,
            image_max_side=cfg.intermediate_image_max_side, on_max_steps=cfg.on_max_steps, max_stalls=cfg.max_stalls,
            force_max_tokens=cfg.force_max_tokens,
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
