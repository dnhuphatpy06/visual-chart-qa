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

Hỗ trợ chạy tiếp (`resume`): bỏ qua sample_id đã có trong predictions.jsonl; giới hạn thời gian
(`runtime.max_runtime_hours`) để không vượt phiên Kaggle 12h.

Usage (trong notebook trên GPU Kaggle):
    from src.experiments.runner import run_experiment
    out_dir = run_experiment("E6_chartagent", manifest="/kaggle/working/manifests/chartx_per10.json",
                             out_root="/kaggle/working/results", limit=None, demo_samples=1)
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
    `fileno` của stderr như faulthandler, vốn không có trong notebook Kaggle) và in ra stdout.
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
        print(head + "\n" + stack, flush=True)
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
    system = exp.get("system")
    if system == "baseline":
        return {"baseline_prompt": p.baseline(exp.get("style", "zeroshot"))}
    if system == "react":
        return {"react_prompt_template": build_react_prompt("{query}", exp.get("toolset", "none"), lang)}
    agent = cfg.get("agent", {})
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
        configure_from_config(ecfg, lang=lang)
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
    print(f"[{experiment}] model={model_key} lang={lang} samples={len(samples)} done={len(done)} todo={len(todo)} -> {out_dir}")
    n_correct = n_run = 0
    for i, s in enumerate(todo):
        if time.time() - t_start > budget_sec:
            print(f"[{experiment}] Hết thời gian cho phép ({budget_sec / 3600:.1f}h); chạy lại với resume=True để tiếp tục.")
            break
        echo = i < demo_samples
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
        if echo or (i + 1) % 10 == 0 or i == len(todo) - 1:
            print(f"[{experiment}] {i + 1}/{len(todo)} {s.sample_id}: pred={out.answer!r} label={s.label!r} "
                  f"{'OK' if ok else 'WRONG'} route={out.route} ({out.latency_sec}s) | running acc {100 * n_correct / max(1, n_run):.1f}%",
                  flush=True)

    finalize_run(out_dir, ecfg, write_report=write_report)
    if exp.get("system") == "chartagent":
        stats = dict(getattr(get_vision_registry(), "stats", {}) or {})
        (out_dir / "vision_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return out_dir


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
