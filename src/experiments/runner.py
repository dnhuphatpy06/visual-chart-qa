"""Chạy một thí nghiệm trên một manifest và lưu TOÀN BỘ thông tin suy luận.

Thư mục kết quả `<out_root>/<experiment>__<model>/`:
    run_config.json      định nghĩa thí nghiệm, cấu hình hiệu lực, mô tả model, prompt đã dùng, môi trường
    predictions.jsonl    mỗi dòng = thông tin mẫu + kết quả hệ thống (prediction, route, termination,
                         steps, latency, metadata, fallback...) + cờ `correct`
    traces/<id>.json     trace đầy đủ (metadata, phân loại, định tuyến, hội thoại, mọi lượt gọi MLLM,
                         mọi bước ReAct với code / stdout / lỗi / lời gọi tool / ảnh)
    artifacts/<id>/*.png ảnh đầu vào và ảnh trung gian (tool tự phát + display())
    eval.json            độ đo + phân rã + thống kê quỹ đạo
    summary.md           tóm tắt dạng bảng
    report.html          báo cáo HTML xem từng mẫu (ảnh, bước, tool)
    run.log              (khi `log_detail`) log chi tiết từng ảnh / câu hỏi / bước ReAct / lời gọi tool
    cache_stats.json     (ChartAgent) thống kê cache metadata theo ảnh, cache tool, cache OCR/SAM

Hỗ trợ chạy tiếp (`resume`): bỏ qua sample_id đã có trong predictions.jsonl; giới hạn thời gian
(`runtime.max_runtime_hours`) để không vượt phiên Kaggle 12h.

Usage (trong notebook trên GPU Kaggle):
    from src.experiments.runner import run_experiment
    out_dir = run_experiment("E6_chartagent", manifest="/kaggle/working/manifests/chartx_per10.json",
                             out_root="/kaggle/working/results", limit=None, demo_samples=1)
    # log đầy đủ mọi mẫu (in ra màn hình + <out_dir>/run.log)
    out_dir = run_experiment("E6_chartagent", manifest=..., log_detail="full")
"""

from __future__ import annotations

import json
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any

from PIL import Image

from src.agent.trace import log_line, set_log_file
from src.config import load_project_config, resolve_path
from src.data.chartqa_vn import ChartQASample
from src.data.sampling import load_manifest
from src.evaluation.metrics import evaluate_predictions, is_answer_correct
from src.evaluation.vichartx import question_intent
from src.evaluation.trajectory_stats import load_traces, trajectory_summary
from src.experiments.registry import build_system, exp_model_key, experiment_config, get_experiment, get_mllm
from src.prompts import get_prompts
from src.prompts.agent_prompt import build_agent_user_prompt
from src.prompts.react_prompt import build_react_prompt


class _StallWatch:
    """Cảnh báo khi một mẫu chạy quá lâu: in sample_id và stack của mọi luồng để biết đang kẹt ở đâu.

    Chỉ chẩn đoán, không ngắt mẫu. Chạy bằng luồng timer nên vẫn in được khi luồng chính kẹt trong
    `model.generate` / I/O (các lệnh gọi này nhả GIL). Stack lấy bằng `sys._current_frames` (không cần
    `fileno` của stderr như faulthandler, vốn không có trong notebook Kaggle) và in ra stdout GỐC lúc khởi tạo:
    executor chuyển hướng `sys.stdout` khi chạy code agent, in vào đó thì cảnh báo lọt vào observation.
    Lặp lại sau mỗi `after` giây đến khi `stop()`.
    """

    def __init__(self, sample_id: str, after: float):
        """Bắt đầu đếm giờ.

        Args:
            sample_id: Mã mẫu đang chạy.
            after: Số giây trước lần cảnh báo đầu tiên (<= 0 = tắt).
        """
        self.sample_id = sample_id
        self.after = after
        self._out = sys.stdout
        self._t0 = time.time()
        self._timer: threading.Timer | None = None
        self._stopped = False
        if after > 0:
            self._arm()

    def _arm(self) -> None:
        """Đặt lần cảnh báo kế tiếp."""
        self._timer = threading.Timer(self.after, self._fire)
        self._timer.daemon = True
        self._timer.start()

    def _fire(self) -> None:
        """In cảnh báo + stack rồi hẹn lần sau (trừ khi đã stop)."""
        if self._stopped:
            return
        head = f"[stall] {self.sample_id} đã chạy {time.time() - self._t0:.0f}s chưa xong; stack luồng chính (12 khung cuối):"
        frame = sys._current_frames().get(threading.main_thread().ident)
        stack = "".join(traceback.format_stack(frame)[-12:]) if frame is not None else "(không lấy được stack)\n"
        print(head + "\n" + stack, file=self._out, flush=True)
        if not self._stopped:
            self._arm()

    def stop(self) -> None:
        """Hủy cảnh báo (gọi khi mẫu xong)."""
        self._stopped = True
        if self._timer is not None:
            self._timer.cancel()


def _jsonl_ids(path: Path) -> set[str]:
    """Các sample_id đã có trong predictions.jsonl.

    Args:
        path: File JSONL.

    Returns:
        Tập id.
    """
    if not path.exists():
        return set()
    ids = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                ids.add(json.loads(line)["sample_id"])
            except (json.JSONDecodeError, KeyError):
                continue
    return ids


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Đọc JSONL.

    Args:
        path: File.

    Returns:
        Danh sách dòng.
    """
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def open_image(path: str) -> Image.Image:
    """Mở ảnh theo đường dẫn manifest (tương đối gốc project hoặc tuyệt đối).

    Args:
        path: Đường dẫn.

    Returns:
        Ảnh RGB.
    """
    p = Path(path)
    if not p.is_absolute():
        p = resolve_path(p)
    return Image.open(p).convert("RGB")


def prompts_used(exp: dict[str, Any], cfg: dict[str, Any], lang: str) -> dict[str, str]:
    """Các prompt mà thí nghiệm sử dụng (ghi vào run_config.json và hiển thị trong notebook).

    Args:
        exp: Định nghĩa thí nghiệm.
        cfg: Cấu hình hiệu lực.
        lang: Ngôn ngữ.

    Returns:
        Dict tên prompt -> nội dung.
    """
    p = get_prompts(lang)
    agent = cfg.get("agent", {})
    if agent.get("metadata_prompt") or agent.get("question_prompt"):  # prompt ghi đè (vd prompt P1 của notebook 00b)
        from dataclasses import replace

        p = replace(p, metadata_extraction=agent.get("metadata_prompt") or p.metadata_extraction,
                    question_type=agent.get("question_prompt") or p.question_type)
    system = exp.get("system")
    if system == "baseline":
        return {"baseline_prompt": p.baseline(exp.get("style", "zeroshot"))}
    if system == "react":
        return {"react_prompt_template": build_react_prompt("{query}", exp.get("toolset", "none"), lang)}
    if agent.get("two_step_metadata") and not agent.get("split_classification"):
        metadata_prompts = {"metadata_read_prompt": p.metadata_read, "metadata_type_prompt": p.metadata_type(None)}
    else:
        metadata_prompts = {"metadata_prompt": p.metadata_extraction}
    return {
        "system_prompt": p.system_prompt,
        **metadata_prompts,
        "question_type_prompt": p.question_type,
        "direct_answer_prompt": p.baseline(agent.get("direct_answer_style", "cot")),
        "agent_user_prompt_example_bar": build_agent_user_prompt(
            lang, "{query}", "{metadata_json}", chart_type="bar chart",
            toolset="chart+basic" if agent.get("include_basic_tools") else "chart",
            tool_definitions=agent.get("tool_definitions", "full"), use_icl=agent.get("use_few_shot_icl", True),
            include_chart_type_guide=agent.get("include_chart_type_guide", True),
        ),
    }


def resolve_lang(lang: str | None, samples: list[ChartQASample], cfg: dict[str, Any]) -> str:
    """Xác định ngôn ngữ prompt.

    Args:
        lang: "en" | "vi" | "auto" | None.
        samples: Mẫu (đoán theo đa số trường `lang`).
        cfg: Cấu hình (project.language).

    Returns:
        "en" | "vi".
    """
    lang = lang or cfg.get("project", {}).get("language", "en")
    if lang == "auto":
        vi = sum(1 for s in samples if s.lang == "vi")
        return "vi" if vi > len(samples) / 2 else "en"
    return lang


def run_experiment(
    experiment: str,
    manifest: str | Path | list[ChartQASample],
    out_root: str | Path = "outputs",
    model: str | None = None,
    lang: str | None = None,
    limit: int | None = None,
    resume: bool = True,
    overrides: dict[str, Any] | None = None,
    demo_samples: int = 1,
    cfg: dict[str, Any] | None = None,
    run_name: str | None = None,
    write_report: bool = True,
    log_detail: str | None = None,
    log_file: str | Path | None = None,
) -> Path:
    """Chạy thí nghiệm và ghi kết quả.

    Args:
        experiment: Tên thí nghiệm trong configs/experiments.yaml.
        manifest: File manifest JSON hoặc danh sách mẫu.
        out_root: Thư mục gốc kết quả.
        model: Ghi đè preset MLLM.
        lang: "en" | "vi" | "auto" (None = project.language).
        limit: Chỉ chạy N mẫu đầu.
        resume: Bỏ qua mẫu đã có kết quả.
        overrides: Ghi đè cấu hình (vd {"agent": {"max_steps": 8}}).
        demo_samples: Số mẫu đầu in chi tiết từng bước (echo) ra màn hình.
        cfg: Cấu hình đã nạp (None = load_project_config()).
        run_name: Tên thư mục kết quả (None = "<experiment>__<model>").
        write_report: Ghi report.html.
        log_detail: None = như cũ (chỉ `demo_samples` mẫu đầu in rút gọn); "short" | "full" = in MỌI mẫu ở mức đó,
            kèm đầu mỗi ảnh / mỗi câu hỏi và dòng kết quả từng câu.
        log_file: File ghi thêm log (None + có `log_detail` = `<out_dir>/run.log`).

    Returns:
        Thư mục kết quả.
    """
    from src.tools.models_loader import configure_from_config, get_vision_registry

    base_cfg = cfg or load_project_config()
    exp = get_experiment(base_cfg, experiment)
    ecfg = experiment_config(base_cfg, exp, overrides)
    samples = manifest if isinstance(manifest, list) else load_manifest(manifest)
    if limit:
        samples = samples[:limit]
    lang = resolve_lang(lang, samples, ecfg)
    model_key = exp_model_key(exp, ecfg, model)
    out_dir = Path(out_root) / (run_name or f"{experiment}__{model_key}")
    traces_dir, artifacts_dir = out_dir / "traces", out_dir / "artifacts"
    traces_dir.mkdir(parents=True, exist_ok=True)
    pred_path = out_dir / "predictions.jsonl"
    if not resume and pred_path.exists():
        pred_path.unlink()

    if exp.get("system") == "chartagent":
        from src.tools.tracing import configure_tool_cache

        configure_from_config(ecfg, lang=lang)
        agent_cfg = ecfg.get("agent", {})
        configure_tool_cache(bool(agent_cfg.get("tool_cache")), int(agent_cfg.get("tool_cache_images", 4)))
    mllm = get_mllm(model_key, ecfg)
    system = build_system(exp, ecfg, mllm, lang=lang)

    from src.experiments.environment import environment_snapshot

    run_config = {
        "experiment": exp,
        "model_key": model_key,
        "model": mllm.describe(),
        "lang": lang,
        "n_samples": len(samples),
        "manifest": str(manifest) if not isinstance(manifest, list) else "<in-memory>",
        "agent_config": ecfg.get("agent"),
        "tools_config": ecfg.get("tools"),
        "evaluation_config": ecfg.get("evaluation"),
        "prompts": prompts_used(exp, ecfg, lang),
        "environment": environment_snapshot(),
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (out_dir / "run_config.json").write_text(json.dumps(run_config, ensure_ascii=False, indent=1, default=str), encoding="utf-8")

    done = _jsonl_ids(pred_path) if resume else set()
    budget_sec = float(ecfg.get("runtime", {}).get("max_runtime_hours", 11.0)) * 3600
    stall_sec = float(ecfg.get("runtime", {}).get("stall_warn_sec", 120.0))  # 0 = tắt cảnh báo mẫu chạy quá lâu
    tol = float(ecfg.get("evaluation", {}).get("relative_tolerance", 0.05))
    t_start = time.time()
    todo = [s for s in samples if s.sample_id not in done]
    if log_detail:
        set_log_file(log_file or out_dir / "run.log")
    say = log_line if log_detail else print
    say(f"[{experiment}] model={model_key} lang={lang} samples={len(samples)} done={len(done)} todo={len(todo)} -> {out_dir}")
    # Đánh số ảnh để log theo ảnh (các câu cùng ảnh nên nằm liền nhau để cache tool trong RAM trúng)
    img_order: dict[str, int] = {}
    img_total: dict[str, int] = {}
    for s in todo:
        img_order.setdefault(s.image_path, len(img_order) + 1)
        img_total[s.image_path] = img_total.get(s.image_path, 0) + 1
    img_seen: dict[str, int] = {}
    prev_image: str | None = None
    n_correct = n_run = 0
    try:
        for i, s in enumerate(todo):
            if time.time() - t_start > budget_sec:
                say(f"[{experiment}] Hết thời gian cho phép ({budget_sec / 3600:.1f}h); chạy lại với resume=True để tiếp tục.")
                break
            img_seen[s.image_path] = img_seen.get(s.image_path, 0) + 1
            if log_detail:
                if s.image_path != prev_image:
                    say(f"\n{'#' * 100}\n### Ảnh {img_order[s.image_path]}/{len(img_order)}: {Path(s.image_path).name} "
                        f"— {img_total[s.image_path]} câu hỏi trong lô | loại gốc={s.chart_type or s.source} "
                        f"| annotated={s.is_annotated}\n### {s.image_path}\n{'#' * 100}")
                say(f"\n{'=' * 100}\n[{i + 1}/{len(todo)}] {s.sample_id} (câu {img_seen[s.image_path]}/"
                    f"{img_total[s.image_path]} của ảnh)\n  câu hỏi: {s.query}\n  đáp án : {s.label!r}\n{'=' * 100}")
            prev_image = s.image_path
            n_correct, n_run = _run_one(system, s, i, len(todo), demo_samples, log_detail, artifacts_dir, traces_dir,
                                        pred_path, tol, stall_sec, experiment, model_key, n_correct, n_run, say)
    finally:
        if log_detail:
            if exp.get("system") == "chartagent":
                from src.tools.tracing import tool_cache_stats

                tc = tool_cache_stats()
                say(f"\n[{experiment}] cache metadata: {json.dumps(getattr(system, 'cache_stats', {}), ensure_ascii=False)}\n"
                    f"[{experiment}] cache tool: hits={tc.get('hits', 0)} misses={tc.get('misses', 0)} "
                    f"tiết kiệm ~{tc.get('saved_sec', 0)}s (enabled={tc.get('enabled')})")
            set_log_file(None)

    finalize_run(out_dir, ecfg, write_report=write_report)
    if exp.get("system") == "chartagent":
        from src.tools.tracing import tool_cache_stats

        stats = dict(getattr(get_vision_registry(), "stats", {}) or {})
        (out_dir / "vision_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
        cache_stats = {"metadata_cache": getattr(system, "cache_stats", {"enabled": False}),
                       "tool_cache": tool_cache_stats(), "vision_registry": stats}
        (out_dir / "cache_stats.json").write_text(json.dumps(cache_stats, ensure_ascii=False, indent=1, default=str),
                                                  encoding="utf-8")
    return out_dir


def _run_one(
    system: Any, s: ChartQASample, i: int, n_todo: int, demo_samples: int, log_detail: str | None,
    artifacts_dir: Path, traces_dir: Path, pred_path: Path, tol: float, stall_sec: float, experiment: str,
    model_key: str, n_correct: int, n_run: int, say: Any,
) -> tuple[int, int]:
    """Chạy một mẫu, chấm điểm, ghi trace + dòng predictions.jsonl và in kết quả.

    Args:
        system: Hệ thống trả lời.
        s: Mẫu.
        i: Chỉ số trong danh sách cần chạy.
        n_todo: Tổng số mẫu cần chạy.
        demo_samples: Số mẫu đầu in rút gọn (khi không có `log_detail`).
        log_detail: None | "short" | "full".
        artifacts_dir: Thư mục ảnh trung gian.
        traces_dir: Thư mục trace.
        pred_path: File predictions.jsonl.
        tol: Sai số tương đối khi chấm.
        stall_sec: Ngưỡng cảnh báo mẫu chạy quá lâu.
        experiment: Tên thí nghiệm.
        model_key: Khóa model.
        n_correct: Số câu đúng đến trước mẫu này.
        n_run: Số câu đã chạy đến trước mẫu này.
        say: Hàm in (print hoặc log_line).

    Returns:
        (n_correct, n_run) sau mẫu này.
    """
    echo: bool | str = log_detail or (i < demo_samples)
    info = {"label": s.label, "image_path": s.image_path, "source": s.source, "chart_type_gt": s.chart_type,
            "is_annotated": s.is_annotated, "lang": s.lang}
    watch = _StallWatch(s.sample_id, stall_sec)
    try:
        img = open_image(s.image_path)
        out = system.run(img, s.query, sample_id=s.sample_id, artifacts_dir=artifacts_dir, echo=echo, sample_info=info)
    except Exception as exc:  # noqa: BLE001 - lỗi đọc ảnh / hệ thống: ghi lại và đi tiếp
        from src.agent.types import SystemOutput

        out = SystemOutput(answer="", route="error", termination="error", error=f"{type(exc).__name__}: {exc}"[:800])
    finally:
        watch.stop()
    ok, atype = is_answer_correct(out.answer, s.label, tol, lang=s.lang, intent=question_intent(s.sample_id))
    rec = {
        **{k: v for k, v in s.to_dict().items() if k != "extra"},
        **out.to_record(),
        "correct": ok,
        "answer_type": atype,
        "experiment": experiment,
        "model_key": model_key,
    }
    if out.trace is not None:
        out.trace["evaluation"] = {"label": s.label, "prediction": out.answer, "correct": ok, "answer_type": atype}
        path = traces_dir / f"{_safe(s.sample_id)}.json"
        path.write_text(json.dumps(out.trace, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    with pred_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
    n_run += 1
    n_correct += int(ok)
    if echo or (i + 1) % 10 == 0 or i == n_todo - 1:
        extra = ""
        if log_detail:
            meta_stage = next((st for st in (out.trace or {}).get("stages", []) if st.get("name") == "metadata"), {})
            cache = {True: " | metadata: cache HIT", False: " | metadata: cache MISS"}.get(meta_stage.get("cache_hit"), "")
            extra = (f" | {out.mllm_calls} lượt gọi MLLM, {out.steps} bước, {out.tool_calls} tool"
                     f" | termination={out.termination}{cache}" + (f" | lỗi: {out.error}" if out.error else ""))
        say(f"[{experiment}] {i + 1}/{n_todo} {s.sample_id}: pred={out.answer!r} label={s.label!r} "
            f"{'OK' if ok else 'WRONG'} route={out.route} ({out.latency_sec}s) | running acc "
            f"{100 * n_correct / max(1, n_run):.1f}%{extra}")
    return n_correct, n_run


def _safe(sample_id: str) -> str:
    """Tên file an toàn cho sample_id (giống TraceRecorder).

    Args:
        sample_id: Mã mẫu.

    Returns:
        Tên file.
    """
    from src.agent.trace import safe_name

    return safe_name(sample_id)


def finalize_run(out_dir: str | Path, cfg: dict[str, Any] | None = None, write_report: bool = True) -> dict[str, Any]:
    """Tính eval.json, summary.md, report.html từ predictions + traces (chạy lại được bất cứ lúc nào).

    Args:
        out_dir: Thư mục kết quả.
        cfg: Cấu hình (ngưỡng đánh giá, số mẫu trong report).
        write_report: Ghi report.html.

    Returns:
        Dict eval.
    """
    out_dir = Path(out_dir)
    cfg = cfg or load_project_config()
    ev_cfg = cfg.get("evaluation", {})
    records = _read_jsonl(out_dir / "predictions.jsonl")
    summary = evaluate_predictions(records, ev_cfg.get("relative_tolerance", 0.05), ev_cfg.get("multi_tolerances"))
    traces = load_traces(out_dir / "traces")
    correct_by_id = {r["sample_id"]: bool(r.get("correct")) for r in records}
    summary["trajectory"] = trajectory_summary(traces, correct_by_id)
    (out_dir / "eval.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    (out_dir / "summary.md").write_text(summary_markdown(out_dir.name, summary), encoding="utf-8")
    if write_report:
        from src.visualization.trace_viewer import write_run_report

        write_run_report(out_dir, max_samples=int(cfg.get("runtime", {}).get("report_max_samples", 60)))
    return summary


def summary_markdown(name: str, summary: dict[str, Any]) -> str:
    """Tóm tắt kết quả dạng Markdown.

    Args:
        name: Tên lần chạy.
        summary: Dict eval.

    Returns:
        Chuỗi Markdown.
    """
    lines = [f"# {name}", "", f"- Samples: {summary.get('total', 0)}", f"- Accuracy (5% tol): **{summary.get('overall_accuracy', 0)}%**",
             f"- Contains-accuracy (lenient): {summary.get('contains_accuracy', 0)}%", f"- System errors: {summary.get('n_errors_system', 0)}"]
    if summary.get("multi_tolerance_accuracy"):
        lines.append("- Tolerance sweep: " + ", ".join(f"{k}: {v}%" for k, v in summary["multi_tolerance_accuracy"].items()))
    for key in ("by_chart_type", "by_route", "by_termination", "by_answer_type", "by_is_annotated"):
        if summary.get(key):
            lines += ["", f"## {key}", "", "| group | n | acc |", "|---|---|---|"]
            lines += [f"| {g} | {v['n']} | {v['acc']} |" for g, v in summary[key].items()]
    traj = summary.get("trajectory", {})
    if traj.get("tool_usage"):
        lines += ["", "## Tool usage", "", "| tool | calls | samples | error rate | avg time (s) |", "|---|---|---|---|---|"]
        lines += [f"| {t} | {u['calls']} | {u['samples']} | {u['error_rate']} | {u['avg_time_sec']} |" for t, u in traj["tool_usage"].items()]
    if traj:
        lines += ["", "## Trajectory", "", f"- Routes: {traj.get('route_distribution')}", f"- Terminations: {traj.get('termination_distribution')}",
                  f"- Steps: {traj.get('steps')}", f"- Latency (s): {traj.get('latency_sec')}", f"- Fallback rate: {traj.get('fallback_rate')}",
                  f"- Self-recovery: {traj.get('self_recovery')}"]
    return "\n".join(lines) + "\n"
