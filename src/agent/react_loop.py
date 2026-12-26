"""Vòng lặp ReAct dùng chung cho ChartAgent (E6) và các ablation ReAct (E4/E5).

Mỗi bước:
1. Gọi MLLM với hội thoại hiện tại (ảnh cũ được lược bớt, chỉ giữ ảnh gốc + K ảnh trung gian gần nhất).
2. Cắt phản hồi ngay sau khối code đầu tiên (bỏ phần OBSERVATION/ANSWER model tự bịa trước khi thấy kết quả).
3. Nếu có FALLBACK (trước khối code) -> dừng, báo fallback. Nếu có đáp án cuối (trước khối code) -> dừng.
4. Nếu có code -> thực thi trong executor; OBSERVATION = stdout/lỗi + ảnh trung gian (visual self-verification).
   Nếu không có code -> nhắc lại định dạng.
5. Hết `max_steps`: "fallback" (báo cho hệ thống gọi MLLM gốc) hoặc "force_answer" (yêu cầu model chốt đáp án).

Mọi bước được ghi vào `TraceRecorder`: phản hồi thô, THOUGHT, code, stdout, lỗi (ngắn + đầy đủ),
lời gọi tool, ảnh (đường dẫn PNG) và ảnh nào thực sự được gửi cho model.

Usage:
    from src.agent.react_loop import ReActLoop, ReActProtocol
    loop = ReActLoop(mllm, executor, protocol, trace=rec, max_steps=10)
    result = loop.run(messages)
    print(result.answer, result.termination)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from PIL import Image

from src.agent.executor import ExecutionResult, PythonToolExecutor
from src.agent.llm_utils import resize_for_mllm, traced_generate
from src.agent.trace import TraceRecorder
from src.mllm.base import BaseMLLM, MultimodalMessage
from src.prompts.answer_parsing import (
    detect_fallback,
    extract_final_answer,
    extract_python_code,
    extract_thought,
    has_terminate,
    strip_code_blocks,
    truncate_after_first_action,
)


@dataclass
class ReActProtocol:
    """Giao thức văn bản của một biến thể ReAct.

    Attributes:
        observation: Hàm (ExecutionResult, số ảnh gửi kèm, ảnh có được gửi không) -> chuỗi OBSERVATION.
        no_code_text: Nhắc khi phản hồi không có code và không có đáp án.
        force_answer_text: Yêu cầu chốt đáp án khi hết bước.
        allow_fallback: Có nhận diện "FALLBACK:" không (chỉ ChartAgent).
        require_terminate: Đáp án chỉ được chấp nhận khi có TERMINATE (hoặc không còn code).
    """

    observation: Callable[[ExecutionResult, int, bool], str]
    no_code_text: str
    force_answer_text: str
    allow_fallback: bool = True
    require_terminate: bool = False


@dataclass
class LoopResult:
    """Kết quả vòng ReAct.

    Attributes:
        answer: Đáp án (None nếu không có).
        termination: "answer" | "fallback_requested" | "max_steps" | "forced_answer" | "mllm_error".
        steps: Số bước đã chạy.
        fallback_reason: Lý do fallback.
        last_reply: Phản hồi thô cuối cùng.
        tool_calls: Số lời gọi tool cấp ngoài cùng.
        tool_errors: Số lời gọi tool lỗi.
        error: Lỗi MLLM (nếu có).
    """

    answer: str | None
    termination: str
    steps: int
    fallback_reason: str | None = None
    last_reply: str = ""
    tool_calls: int = 0
    tool_errors: int = 0
    error: str | None = None
    exec_errors: int = 0
    notes: list[str] = field(default_factory=list)


def _normalize_code(code: str) -> str:
    """Bỏ dòng trống và dòng chỉ có chú thích `#` để phát hiện code lặp lại."""
    return "\n".join(
        ln.strip() for ln in code.splitlines() if ln.strip() and not ln.lstrip().startswith("#")
    )


def prune_images(messages: list[MultimodalMessage], keep_last: int) -> list[MultimodalMessage]:
    """Tạo bản sao hội thoại chỉ giữ ảnh của tin nhắn đầu tiên có ảnh (ảnh biểu đồ gốc) và
    `keep_last` ảnh trung gian gần nhất.

    Args:
        messages: Hội thoại đầy đủ.
        keep_last: Số ảnh trung gian giữ lại (<0 = giữ tất cả).

    Returns:
        Hội thoại mới (không sửa danh sách gốc).
    """
    if keep_last < 0:
        return list(messages)
    first_img_idx = next((i for i, m in enumerate(messages) if m.images), None)
    budget = keep_last
    out: list[MultimodalMessage] = []
    for i in range(len(messages) - 1, -1, -1):
        m = messages[i]
        if not m.images or i == first_img_idx:
            out.append(m)
            continue
        keep = m.images[-budget:] if budget > 0 else []
        budget -= len(keep)
        out.append(MultimodalMessage(m.role, m.text, keep))
    return list(reversed(out))


def compact_history(messages: list[MultimodalMessage], keep_recent_msgs: int = 2) -> list[MultimodalMessage]:
    """Thu gọn các lượt ReAct cũ để chặn prompt phình to gây OOM trên T4 (không sửa list gốc)."""
    first_img_idx = next((i for i, m in enumerate(messages) if m.images), 0)
    prefix_end = first_img_idx + 1
    if len(messages) - prefix_end <= keep_recent_msgs:
        return list(messages)
    out = list(messages[:prefix_end])
    for m in messages[prefix_end:-keep_recent_msgs]:
        if m.role == "assistant":
            code = extract_python_code(m.text)
            if code:
                thought = extract_thought(m.text)
                t_short = f"{thought[:160]}..." if len(thought) > 160 else thought
                text = f"THOUGHT: {t_short}\nACTION:\n```python\n{code}\n```"
            else:
                text = f"{m.text[:240]}..." if len(m.text) > 240 else m.text
        else:
            text = f"{m.text[:300]}... [truncated]" if len(m.text) > 300 else m.text
        out.append(MultimodalMessage(m.role, text, list(m.images)))
    out.extend(messages[-keep_recent_msgs:])
    return out


class ReActLoop:
    """Bộ chạy vòng ReAct có ghi vết."""

    def __init__(
        self,
        mllm: BaseMLLM,
        executor: PythonToolExecutor,
        protocol: ReActProtocol,
        trace: TraceRecorder | None = None,
        max_steps: int = 10,
        max_new_tokens: int = 768,
        stop: list[str] | None = None,
        visual_feedback: bool = True,
        include_tool_visuals: bool = True,
        max_images_per_step: int = 2,
        max_images_in_context: int = 3,
        image_max_side: int = 896,
        on_max_steps: str = "fallback",
    ):
        """Khởi tạo vòng lặp.

        Args:
            mllm: MLLM suy luận.
            executor: Môi trường thực thi.
            protocol: Giao thức văn bản.
            trace: Bộ ghi vết.
            max_steps: Số bước tối đa.
            max_new_tokens: Token tối đa mỗi bước.
            stop: Chuỗi dừng (vd "OBSERVATION:").
            visual_feedback: Gửi ảnh trung gian cho model (visual self-verification).
            include_tool_visuals: Gửi cả ảnh kiểm chứng do tool tự phát.
            max_images_per_step: Ảnh tối đa mỗi bước.
            max_images_in_context: Ảnh trung gian tối đa trong ngữ cảnh.
            image_max_side: Cạnh dài tối đa của ảnh trung gian khi gửi.
            on_max_steps: "fallback" | "force_answer".
        """
        self.mllm = mllm
        self.executor = executor
        self.protocol = protocol
        self.trace = trace
        self.max_steps = max_steps
        self.max_new_tokens = max_new_tokens
        self.stop = stop
        self.visual_feedback = visual_feedback
        self.include_tool_visuals = include_tool_visuals
        self.max_images_per_step = max_images_per_step
        self.max_images_in_context = max_images_in_context
        self.image_max_side = image_max_side
        self.on_max_steps = on_max_steps

    def _add(self, messages: list[MultimodalMessage], role: str, text: str, images: list[Image.Image] | None = None, tag: str = "obs") -> None:
        """Thêm tin nhắn vào hội thoại và trace.

        Args:
            messages: Hội thoại.
            role: Vai trò.
            text: Nội dung.
            images: Ảnh kèm theo.
            tag: Nhãn ảnh khi lưu.
        """
        messages.append(MultimodalMessage(role, text, list(images or [])))
        if self.trace is not None:
            self.trace.add_message(role, text, images, tag=tag)

    def _decide(self, reply: str) -> tuple[str | None, str | None, str | None]:
        """Phân tích phản hồi: (fallback_reason, final_answer, code).

        Chỉ xét FALLBACK/ANSWER nằm TRƯỚC khối code (phần sau code là model tự bịa).

        Args:
            reply: Phản hồi đã cắt sau khối code đầu tiên.

        Returns:
            Bộ ba (lý do fallback | None, đáp án | None, code | None).
        """
        code = extract_python_code(reply)
        prefix = reply.split("```", 1)[0] if code else reply
        fallback = detect_fallback(prefix) if self.protocol.allow_fallback else None
        answer = extract_final_answer(prefix)
        # Có code mà đáp án thiếu TERMINATE: coi là suy nghĩ dở dang, thực thi code trước.
        # Không có code: chấp nhận đáp án dù thiếu TERMINATE (model nhỏ hay quên).
        if answer is not None and code and self.protocol.require_terminate and not has_terminate(prefix):
            answer = None
        return fallback, answer, code

    def run(self, messages: list[MultimodalMessage]) -> LoopResult:
        """Chạy vòng ReAct.

        Args:
            messages: Hội thoại khởi đầu (system + user có ảnh); sẽ được nối thêm trong quá trình chạy.

        Returns:
            LoopResult.
        """
        n_tool_calls = n_tool_errors = n_exec_errors = 0
        last_reply = ""
        prev_code: str | None = None
        repeat_streak = 0
        for step in range(self.max_steps):
            try:
                reply_raw = traced_generate(
                    self.mllm, compact_history(prune_images(messages, self.max_images_in_context)), purpose=f"react_step_{step}",
                    trace=self.trace, max_tokens=self.max_new_tokens, stop=self.stop, log_prompt=False,
                )
            except Exception as exc:  # noqa: BLE001
                return LoopResult(None, "mllm_error", step, last_reply=last_reply, tool_calls=n_tool_calls,
                                  tool_errors=n_tool_errors, error=f"{type(exc).__name__}: {exc}"[:500], exec_errors=n_exec_errors)
            reply = truncate_after_first_action(reply_raw).strip()
            last_reply = reply
            fallback, answer, code = self._decide(reply)
            step_rec = {
                "step": step,
                "raw_reply": reply_raw,
                "reply_used": reply,
                "thought": extract_thought(reply),
                "code": code,
                "truncated": reply != reply_raw.strip(),
            }
            self._add(messages, "assistant", reply, tag=f"step{step}_assistant")

            if fallback is not None:
                step_rec.update(event="fallback_requested", fallback_reason=fallback)
                self._log_step(step_rec)
                return LoopResult(None, "fallback_requested", step + 1, fallback, reply, n_tool_calls, n_tool_errors, exec_errors=n_exec_errors)
            if answer is not None:
                step_rec.update(event="final_answer", answer=answer)
                self._log_step(step_rec)
                return LoopResult(answer, "answer", step + 1, None, reply, n_tool_calls, n_tool_errors, exec_errors=n_exec_errors)
            if not code:
                step_rec.update(event="no_code")
                self._log_step(step_rec)
                self._add(messages, "user", self.protocol.no_code_text, tag=f"step{step}_obs")
                continue

            res = self.executor.execute(code)
            top_calls = [c for c in res.tool_calls if c.get("depth", 1) == 1]
            n_tool_calls += len(top_calls)
            n_tool_errors += sum(1 for c in top_calls if c.get("error"))
            n_exec_errors += 0 if res.success else 1
            send = res.observation_images(self.max_images_per_step, self.include_tool_visuals) if self.visual_feedback else []
            send = [resize_for_mllm(img, self.image_max_side) for img in send]
            n_produced = len(res.displayed_images) + len(res.tool_visuals)
            obs = self.protocol.observation(res, n_produced if not self.visual_feedback else len(send), self.visual_feedback)
            norm_code = _normalize_code(code)
            if prev_code is not None and norm_code == prev_code:
                repeat_streak += 1
                obs += (
                    "\nNote: You just executed the exact same code as the previous step. "
                    "Do NOT repeat it — either write different code (with print()/display()) or output your final answer now."
                )
            else:
                repeat_streak = 0
            prev_code = norm_code
            saved_all = []
            if self.trace is not None:
                saved_all = [p for p in (self.trace.save_image(img, f"step{step}_display{i}") for i, img in enumerate(res.displayed_images)) if p]
                saved_all += [p for p in (self.trace.save_image(img, f"step{step}_{cap[:40]}") for cap, img in res.tool_visuals) if p]
            step_rec.update(
                event="executed" if res.success else "exec_error",
                stdout=res.stdout,
                error=res.error,
                error_full=res.error_full,
                tool_calls=res.tool_calls,
                tool_visual_captions=[cap for cap, _ in res.tool_visuals],
                images=saved_all,
                n_images_sent=len(send),
                exec_duration_sec=res.duration_sec,
                observation=obs,
            )
            self._log_step(step_rec)
            self._add(messages, "user", obs, send, tag=f"step{step}_obs")
            if repeat_streak >= 2:
                # Lặp y hệt 3 bước liên tiếp -> dừng sớm tránh tốn thời gian & phình KV-cache gây OOM
                if self.protocol.allow_fallback:
                    return LoopResult(None, "fallback_requested", step + 1, "repeated_identical_code", reply,
                                      n_tool_calls, n_tool_errors, exec_errors=n_exec_errors)
                break

        # Hết số bước
        if self.on_max_steps == "force_answer":
            self._add(messages, "user", self.protocol.force_answer_text, tag="force")
            try:
                reply = traced_generate(self.mllm, compact_history(prune_images(messages, self.max_images_in_context)), purpose="force_answer",
                                        trace=self.trace, max_tokens=self.max_new_tokens, stop=self.stop, log_prompt=False)
            except Exception as exc:  # noqa: BLE001
                return LoopResult(None, "mllm_error", self.max_steps, last_reply=last_reply, tool_calls=n_tool_calls,
                                  tool_errors=n_tool_errors, error=f"{type(exc).__name__}: {exc}"[:500], exec_errors=n_exec_errors)
            self._add(messages, "assistant", reply, tag="force_reply")
            body = strip_code_blocks(reply)
            fb = detect_fallback(body) if self.protocol.allow_fallback else None
            ans = extract_final_answer(body)
            if self.trace is not None:
                self.trace.stage("force_answer", reply=reply, answer=ans, fallback=fb)
            if fb is not None:
                return LoopResult(None, "fallback_requested", self.max_steps, fb, reply, n_tool_calls, n_tool_errors, exec_errors=n_exec_errors)
            return LoopResult(ans, "forced_answer" if ans else "max_steps", self.max_steps, None, reply, n_tool_calls, n_tool_errors, exec_errors=n_exec_errors)
        return LoopResult(None, "max_steps", self.max_steps, None, last_reply, n_tool_calls, n_tool_errors, exec_errors=n_exec_errors)

    def _log_step(self, rec: dict) -> None:
        """Ghi bước vào trace (nếu có).

        Args:
            rec: Bản ghi bước.
        """
        if self.trace is not None:
            self.trace.add_step(rec)
