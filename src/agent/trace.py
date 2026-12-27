"""Ghi vết (trace) toàn bộ quá trình suy luận của một mẫu: metadata, phân loại câu hỏi, định tuyến,
ICL, từng bước ReAct (phản hồi thô, THOUGHT, code, stdout, lỗi, lời gọi tool, ảnh trung gian),
mọi lượt gọi MLLM (mục đích, độ trễ, token) và kết quả cuối (đáp án, cách kết thúc, fallback).

Trace được lưu thành JSON (`traces/<sample_id>.json`), ảnh trung gian lưu PNG trong
`artifacts/<sample_id>/`; `src/visualization/trace_viewer.py` dựng HTML từ các file này.

Cấu trúc JSON chính:
    {
      "sample_id", "system", "query", "label", "image_path", "chart_type_gt",
      "stages":   [{"name": "metadata" | "question_type" | "routing" | "icl" | ..., ...}],
      "conversation": [{"role", "text", "images": [đường dẫn PNG]}],   # toàn bộ hội thoại với MLLM
      "mllm_calls":  [{"purpose", "conversation_len", "response", "latency_sec", "usage", ...}],
      "steps":       [{"step", "raw_reply", "thought", "code", "stdout", "error", "tool_calls", "images", "event"}],
      "final":       {"answer", "route", "termination", "fallback_reason", "steps", "latency_sec"}
    }

Mức in tiến trình (`echo`): False = im lặng; True / "short" = mỗi sự kiện một dòng rút gọn (demo); "full" = in đầy đủ
phản hồi MLLM, JSON metadata (ghi rõ cache hit/miss), mọi bước ReAct, mọi lời gọi tool (cả lời gọi lồng, tham số, kết
quả, lỗi, thời gian, có lấy từ cache không), stdout, observation và ảnh. `set_log_file(path)` ghi thêm mọi dòng in ra
vào file (output notebook Kaggle dài sẽ bị cắt, file thì không).

Usage:
    from src.agent.trace import TraceRecorder, set_log_file
    set_log_file("outputs/run/run.log")          # tùy chọn
    rec = TraceRecorder("chartx_bar_87", artifacts_dir="outputs/run/artifacts", echo="full")
    rec.stage("metadata", metadata={"chart_type": "bar chart"})
    rec.finalize(answer="4.2", route="agent_loop", termination="answer")
    rec.save("outputs/run/traces")
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

from PIL import Image

_SAFE_RE = re.compile(r"[^A-Za-z0-9._-]+")


def safe_name(text: str, max_len: int = 120) -> str:
    """Chuyển chuỗi thành tên file an toàn.

    Args:
        text: Chuỗi gốc (vd sample_id).
        max_len: Độ dài tối đa.

    Returns:
        Tên file chỉ gồm chữ, số, '.', '_', '-'.
    """
    return _SAFE_RE.sub("_", str(text))[:max_len].strip("_") or "sample"


_LOG_FILE: Path | None = None


def set_log_file(path: str | Path | None) -> Path | None:
    """Ghi thêm mọi dòng tiến trình (`_say` / `log_line`) vào file (None = tắt).

    Args:
        path: File log (ghi nối).

    Returns:
        Đường dẫn file đang dùng.
    """
    global _LOG_FILE
    _LOG_FILE = Path(path) if path else None
    if _LOG_FILE is not None:
        _LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    return _LOG_FILE


def _say(text: str) -> None:
    """In ra màn hình (và file log nếu đã đặt), không bao giờ ném lỗi mã hóa (console Windows không phải UTF-8).

    Args:
        text: Chuỗi cần in.
    """
    try:
        print(text, flush=True)
    except UnicodeEncodeError:
        import sys

        enc = sys.stdout.encoding or "ascii"
        print(text.encode(enc, errors="replace").decode(enc, errors="replace"), flush=True)
    if _LOG_FILE is not None:
        try:
            with _LOG_FILE.open("a", encoding="utf-8") as f:
                f.write(text + "\n")
        except OSError:
            pass


log_line = _say


def _short(text: str | None, n: int | None = 300) -> str:
    """Rút gọn chuỗi để in ra màn hình.

    Args:
        text: Chuỗi.
        n: Số ký tự tối đa (None = không cắt).

    Returns:
        Chuỗi đã rút gọn (một dòng).
    """
    text = (text or "").replace("\n", " | ")
    return text if n is None or len(text) <= n else text[: n - 3] + "..."


def _block(text: str | None, indent: str = "      ") -> str:
    """Giữ nguyên xuống dòng, thụt lề mọi dòng (dùng ở mức echo "full").

    Args:
        text: Chuỗi.
        indent: Tiền tố mỗi dòng.

    Returns:
        Chuỗi nhiều dòng.
    """
    return "\n".join(indent + ln for ln in str(text or "").splitlines()) or indent + "(rỗng)"


def _json(value: Any, indent: int | None = None) -> str:
    """JSON tiếng Việt không escape, không lỗi với đối tượng lạ."""
    return json.dumps(value, ensure_ascii=False, default=str, indent=indent)


class TraceRecorder:
    """Bộ ghi vết cho một mẫu.

    Attributes:
        data: Dict trace (xem cấu trúc ở docstring module).
        artifacts_dir: Thư mục lưu ảnh của mẫu (None = không lưu ảnh).
        echo: In tiến trình ra màn hình (chế độ demo trong notebook).
    """

    def __init__(
        self,
        sample_id: str,
        artifacts_dir: str | Path | None = None,
        save_images: bool = True,
        echo: bool | str = False,
        image_max_side: int = 1024,
        system: str = "",
        **fields: Any,
    ):
        """Khởi tạo trace.

        Args:
            sample_id: Mã mẫu.
            artifacts_dir: Thư mục gốc chứa ảnh (ảnh của mẫu nằm ở `<artifacts_dir>/<sample_id>/`).
            save_images: Có lưu ảnh trung gian không.
            echo: In tiến trình khi chạy: False | True / "short" (rút gọn) | "full" (đầy đủ).
            image_max_side: Cạnh dài tối đa khi lưu ảnh (giảm dung lượng).
            system: Tên hệ thống/thí nghiệm (vd "chartagent").
            **fields: Thông tin mẫu bổ sung (query, label, image_path, chart_type_gt...).
        """
        self.sample_id = sample_id
        self.echo = bool(echo)
        self.full = echo == "full"
        self.metadata_cache_on = False  # ChartAgent bật khi có cache metadata (để log ghi "CACHE MISS")
        self.image_max_side = image_max_side
        self.artifacts_root = Path(artifacts_dir) if artifacts_dir else None
        self.save_images = save_images and self.artifacts_root is not None
        self._img_counter = 0
        self._t0 = time.perf_counter()
        self.data: dict[str, Any] = {
            "sample_id": sample_id,
            "system": system,
            **fields,
            "stages": [],
            "conversation": [],
            "mllm_calls": [],
            "steps": [],
            "final": {},
            "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }

    # ------------------------------------------------------------------
    # Ảnh
    # ------------------------------------------------------------------
    @property
    def sample_dir(self) -> Path | None:
        """Thư mục ảnh của mẫu."""
        return self.artifacts_root / safe_name(self.sample_id) if self.artifacts_root else None

    def save_image(self, image: Image.Image, tag: str) -> str | None:
        """Lưu một ảnh PNG và trả về đường dẫn tương đối (so với thư mục artifacts gốc).

        Args:
            image: Ảnh PIL.
            tag: Nhãn ngắn (vd "step2_get_bar").

        Returns:
            Đường dẫn tương đối dạng "<sample>/<idx>_<tag>.png" hoặc None nếu không lưu.
        """
        if not self.save_images or image is None:
            return None
        self._img_counter += 1
        folder = self.sample_dir
        folder.mkdir(parents=True, exist_ok=True)
        name = f"{self._img_counter:03d}_{safe_name(tag, 60)}.png"
        img = image.convert("RGB")
        if max(img.size) > self.image_max_side:
            scale = self.image_max_side / max(img.size)
            img = img.resize((max(1, int(img.width * scale)), max(1, int(img.height * scale))), Image.LANCZOS)
        img.save(folder / name)
        return f"{folder.name}/{name}"

    # ------------------------------------------------------------------
    # Ghi sự kiện
    # ------------------------------------------------------------------
    def stage(self, name: str, **payload: Any) -> None:
        """Ghi một giai đoạn của pipeline (metadata, question_type, routing, icl, ...).

        Args:
            name: Tên giai đoạn.
            **payload: Dữ liệu của giai đoạn (phải ghi được JSON).
        """
        rec = {"name": name, "t": round(time.perf_counter() - self._t0, 3), **payload}
        self.data["stages"].append(rec)
        if self.full:
            self._echo_stage_full(name, payload)
        elif self.echo:
            body = ", ".join(f"{k}={_short(json.dumps(v, ensure_ascii=False, default=str), 160)}" for k, v in payload.items())
            _say(f"[{self.sample_id}] >> {name}: {body}")

    def _echo_stage_full(self, name: str, payload: dict[str, Any]) -> None:
        """In đầy đủ một giai đoạn (mức echo "full").

        Args:
            name: Tên giai đoạn.
            payload: Dữ liệu giai đoạn.
        """
        head = f"[{self.sample_id}] >> {name}"
        if name in ("metadata", "metadata_repair"):
            if payload.get("cache_hit"):
                head += (f"  [CACHE HIT: dùng lại kết quả của {payload.get('cached_from')}, "
                         f"không gọi MLLM, tiết kiệm ~{payload.get('cached_latency_sec')}s]")
            elif "cache_hit" in payload or self.metadata_cache_on:
                head += "  [CACHE MISS: trích mới]"
            _say(head)
            skip = {"metadata", "merged", "cached_calls", "cache_hit", "cached_from", "cached_latency_sec", "after", "before"}
            for k, v in payload.items():
                if k not in skip:
                    _say(f"    {k}: {_json(v)}")
            if payload.get("cache_hit"):
                for c in payload.get("cached_calls") or []:
                    _say(f"    (lượt gọi gốc) [{c.get('purpose')}] {c.get('latency_sec')}s -> phản hồi:\n"
                         + _block(c.get("response")))
            if "before" in payload or "after" in payload:
                _say(f"    trước: {_json(payload.get('before'))}\n    sau  : {_json(payload.get('after'))}")
            if payload.get("metadata") is not None:
                _say("    METADATA:\n" + _block(_json(payload["metadata"], indent=1)))
            return
        _say(head + ":")
        for k, v in payload.items():
            _say(f"    {k}: {_json(v)}")

    def add_message(self, role: str, text: str, images: list[Image.Image] | None = None, tag: str = "msg") -> list[str]:
        """Ghi một tin nhắn được đưa vào hội thoại với MLLM.

        Args:
            role: "system" | "user" | "assistant".
            text: Nội dung.
            images: Ảnh đính kèm.
            tag: Nhãn ảnh khi lưu.

        Returns:
            Danh sách đường dẫn ảnh đã lưu.
        """
        paths = [p for p in (self.save_image(img, f"{tag}_{i}") for i, img in enumerate(images or [])) if p]
        self.data["conversation"].append({"role": role, "text": text, "images": paths, "n_images": len(images or [])})
        return paths

    def log_mllm_call(self, purpose: str, response: str, info: dict[str, Any] | None = None, prompt: str | None = None, n_images: int = 0) -> None:
        """Ghi một lượt gọi MLLM.

        Args:
            purpose: Mục đích ("metadata", "question_type", "react_step", "direct_answer", "fallback", ...).
            response: Phản hồi thô.
            info: Thông tin từ `generate_with_retry` (latency, usage, attempts, errors).
            prompt: Prompt (ghi lại với các lượt gọi một-lượt; lượt ReAct xem `conversation`).
            n_images: Số ảnh gửi kèm trong lượt gọi.
        """
        rec = {
            "purpose": purpose,
            "conversation_len": len(self.data["conversation"]),
            "n_images": n_images,
            "response": response,
            **(info or {}),
        }
        if prompt is not None:
            rec["prompt"] = prompt
        self.data["mllm_calls"].append(rec)
        if self.echo and (info or {}).get("error"):
            _say(f"[{self.sample_id}] [LLM] [{purpose}] LỖI ({n_images} ảnh): {info['error']}")
        elif self.full:
            lat = (info or {}).get("latency_sec")
            usage = _json((info or {}).get("usage") or {})
            _say(f"[{self.sample_id}] [LLM] [{purpose}] {lat}s, {n_images} ảnh, usage={usage}\n" + _block(response))
        elif self.echo:
            lat = (info or {}).get("latency_sec")
            _say(f"[{self.sample_id}] [LLM] [{purpose}] ({lat}s): {_short(response, 400)}")

    def add_step(self, step: dict[str, Any]) -> None:
        """Ghi một bước ReAct.

        Args:
            step: Dict mô tả bước (step, raw_reply, thought, code, stdout, error, tool_calls, images, event).
        """
        self.data["steps"].append(step)
        if self.full:
            self._echo_step_full(step)
        elif self.echo:
            _say(f"[{self.sample_id}] -- step {step.get('step')} [{step.get('event')}]")
            if step.get("thought"):
                _say(f"    THOUGHT: {_short(step['thought'], 400)}")
            if step.get("code"):
                _say("    CODE:\n" + "\n".join("      " + ln for ln in step["code"].splitlines()))
            for call in step.get("tool_calls", []):
                if call.get("depth", 1) == 1:
                    status = "ERROR " + _short(call.get("error"), 160) if call.get("error") else _short(call.get("result"), 160)
                    _say(f"    [tool] {call['name']}({_short(json.dumps(call.get('args', {}), ensure_ascii=False), 160)}) -> {status} [{call.get('duration_sec')}s]")
            if step.get("stdout"):
                _say(f"    STDOUT: {_short(step['stdout'], 400)}")
            if step.get("error"):
                _say(f"    ERROR: {_short(step['error'], 400)}")
            if step.get("images"):
                _say(f"    [img] {len(step['images'])} image(s): {step['images']}")

    def _echo_step_full(self, step: dict[str, Any]) -> None:
        """In đầy đủ một bước ReAct (mức echo "full").

        Args:
            step: Bản ghi bước.
        """
        _say(f"[{self.sample_id}] -- step {step.get('step')} [{step.get('event')}]"
             + (" (phản hồi bị cắt sau ACTION đầu)" if step.get("truncated") else ""))
        if step.get("thought"):
            _say("    THOUGHT:\n" + _block(step["thought"]))
        if step.get("code"):
            _say("    CODE:\n" + _block(step["code"]))
        if step.get("fallback_reason"):
            _say(f"    FALLBACK: {step['fallback_reason']}")
        if step.get("answer") is not None:
            _say(f"    ANSWER: {step['answer']!r}")
        calls = step.get("tool_calls", [])
        if calls:
            n_hit = sum(1 for c in calls if c.get("cache_hit"))
            _say(f"    TOOL CALLS ({len(calls)} lời gọi, {n_hit} lấy từ cache):")
        for call in calls:
            pad = "      " + "  " * (int(call.get("depth", 1)) - 1)
            tag = " [cache]" if call.get("cache_hit") else ""
            status = f"LỖI {call.get('error')}" if call.get("error") else str(call.get("result"))
            _say(f"{pad}{call['name']}({_json(call.get('args', {}))}) [{call.get('duration_sec')}s]{tag}\n"
                 f"{pad}  -> {status}")
            for cap in call.get("visual_captions") or []:
                _say(f"{pad}  [ảnh kiểm chứng] {cap}")
        if step.get("stdout"):
            _say("    STDOUT:\n" + _block(step["stdout"]))
        if step.get("error"):
            _say("    ERROR:\n" + _block(step["error"]))
        if step.get("images"):
            _say(f"    [img] đã lưu {len(step['images'])} ảnh, gửi model {step.get('n_images_sent', 0)}: {step['images']}")
        if step.get("exec_duration_sec") is not None:
            _say(f"    thời gian thực thi code: {step['exec_duration_sec']}s")
        if step.get("observation"):
            _say("    OBSERVATION gửi model:\n" + _block(step["observation"]))

    def finalize(self, answer: str, route: str, termination: str, **extra: Any) -> dict[str, Any]:
        """Ghi kết quả cuối.

        Args:
            answer: Đáp án cuối.
            route: "direct_mllm" | "agent_loop" | "fallback_mllm" | "baseline" | "react".
            termination: Cách kết thúc ("answer", "fallback_requested", "max_steps", "error", "direct", ...).
            **extra: Thông tin thêm (fallback_reason, agent_answer...).

        Returns:
            Dict "final".
        """
        n_calls = len(self.data["mllm_calls"])
        final = {
            "answer": answer,
            "route": route,
            "termination": termination,
            "steps": len(self.data["steps"]),
            "mllm_calls": n_calls,
            "latency_sec": round(time.perf_counter() - self._t0, 3),
            **extra,
        }
        self.data["final"] = final
        if self.echo:
            _say(f"[{self.sample_id}] [FINAL] ({route}/{termination}): {answer!r} in {final['latency_sec']}s, {final['steps']} step(s), {n_calls} MLLM call(s)")
        return final

    # ------------------------------------------------------------------
    # Xuất
    # ------------------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        """Trả về dict trace (ghi được JSON).

        Returns:
            Dict trace.
        """
        return self.data

    def save(self, traces_dir: str | Path) -> Path:
        """Ghi trace JSON ra `<traces_dir>/<sample_id>.json`.

        Args:
            traces_dir: Thư mục traces.

        Returns:
            Đường dẫn file đã ghi.
        """
        out = Path(traces_dir)
        out.mkdir(parents=True, exist_ok=True)
        path = out / f"{safe_name(self.sample_id)}.json"
        path.write_text(json.dumps(self.data, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
        return path
