"""Hiển thị trace suy luận: HTML cho từng mẫu và báo cáo HTML cho cả lần chạy.

Một mẫu được hiển thị theo đúng thứ tự pipeline:
1. Ảnh đầu vào, câu hỏi, đáp án đúng, dự đoán (đúng/sai).
2. Metadata trích xuất (JSON), phân loại câu hỏi, quyết định định tuyến + lý do, ví dụ ICL được chọn.
3. Từng bước ReAct: phản hồi thô của model, THOUGHT, code, lời gọi tool (tham số, kết quả, lỗi, thời gian),
   stdout / lỗi, ảnh trung gian (ảnh tool tự phát + display()), OBSERVATION gửi lại model.
4. Mọi lượt gọi MLLM (mục đích, độ trễ, token) và kết quả cuối (route, termination, fallback).

Ảnh được nhúng base64 (thu nhỏ) để file HTML tự chứa, mở được sau khi tải zip kết quả từ Kaggle.

Usage:
    from src.visualization.trace_viewer import render_trace_html, write_run_report, show_trace
    html = render_trace_html(trace_dict, artifacts_dir="outputs/run/artifacts")
    write_run_report("outputs/E6_chartagent__qwen25_vl_7b_local")
    show_trace("outputs/run", "chartx_bar_chart_bar_87")       # trong notebook: hiển thị inline
"""

from __future__ import annotations

import base64
import html
import io
import json
from pathlib import Path
from typing import Any

from PIL import Image


def _img_b64(path: Path, max_side: int = 640) -> str | None:
    """Đọc ảnh, thu nhỏ và mã hóa base64 PNG.

    Args:
        path: Đường dẫn ảnh.
        max_side: Cạnh dài tối đa.

    Returns:
        Data URI hoặc None nếu không đọc được.
    """
    try:
        img = Image.open(path).convert("RGB")
    except (OSError, ValueError):
        return None
    if max(img.size) > max_side:
        s = max_side / max(img.size)
        img = img.resize((max(1, int(img.width * s)), max(1, int(img.height * s))))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _esc(text: Any) -> str:
    """Escape HTML.

    Args:
        text: Giá trị bất kỳ.

    Returns:
        Chuỗi an toàn.
    """
    return html.escape("" if text is None else str(text))


def _pre(text: Any, cls: str = "") -> str:
    """Khối <pre>.

    Args:
        text: Nội dung.
        cls: Lớp CSS.

    Returns:
        HTML.
    """
    return f'<pre class="{cls}">{_esc(text)}</pre>' if text not in (None, "") else ""


def _imgs(paths: list[str], artifacts_dir: Path | None, max_side: int = 520) -> str:
    """Dải ảnh.

    Args:
        paths: Đường dẫn tương đối (so với artifacts_dir).
        artifacts_dir: Thư mục artifacts.
        max_side: Cạnh tối đa.

    Returns:
        HTML.
    """
    if not paths or artifacts_dir is None:
        return ""
    out = []
    for p in paths:
        uri = _img_b64(artifacts_dir / p, max_side)
        if uri:
            out.append(f'<figure><img src="{uri}"/><figcaption>{_esc(Path(p).name)}</figcaption></figure>')
    return f'<div class="imgs">{"".join(out)}</div>'


CSS = """
body{font-family:system-ui,Segoe UI,Arial,sans-serif;margin:16px;color:#1f2328;max-width:1200px}
h1{font-size:20px}h2{font-size:17px;margin-top:22px}h3{font-size:15px;margin:10px 0 4px}
pre{background:#f6f8fa;border:1px solid #d0d7de;border-radius:6px;padding:8px;white-space:pre-wrap;word-break:break-word;font-size:12.5px;max-height:420px;overflow:auto}
pre.code{background:#0d1117;color:#e6edf3}pre.err{background:#fff1f0;border-color:#ffccc7}
.ok{color:#1a7f37;font-weight:600}.bad{color:#cf222e;font-weight:600}
.card{border:1px solid #d0d7de;border-radius:8px;padding:10px 14px;margin:10px 0}
.step{border-left:4px solid #0969da;padding-left:10px;margin:12px 0}
.step.exec_error{border-color:#cf222e}.step.final_answer{border-color:#1a7f37}.step.fallback_requested{border-color:#bf8700}
.imgs{display:flex;flex-wrap:wrap;gap:8px}figure{margin:0}figure img{max-width:520px;border:1px solid #d0d7de;border-radius:4px}
figcaption{font-size:11px;color:#57606a}table{border-collapse:collapse;font-size:13px}td,th{border:1px solid #d0d7de;padding:3px 8px;text-align:left}
details summary{cursor:pointer;font-weight:600}.kv td:first-child{color:#57606a;white-space:nowrap}
"""


def render_trace_html(trace: dict[str, Any], artifacts_dir: str | Path | None = None, standalone: bool = True) -> str:
    """Dựng HTML cho một trace.

    Args:
        trace: Dict trace (TraceRecorder.to_dict hoặc file traces/<id>.json).
        artifacts_dir: Thư mục artifacts của lần chạy (để nhúng ảnh).
        standalone: Bọc trong <html> đầy đủ.

    Returns:
        Chuỗi HTML.
    """
    adir = Path(artifacts_dir) if artifacts_dir else None
    fin = trace.get("final", {})
    ev = trace.get("evaluation", {})
    ok = ev.get("correct")
    verdict = "" if ok is None else (f'<span class="ok">CORRECT</span>' if ok else f'<span class="bad">WRONG</span>')
    parts = [f"<h1>{_esc(trace.get('sample_id'))} — {_esc(trace.get('system'))} {verdict}</h1>"]
    rows = [("Question", trace.get("query")), ("Ground truth", trace.get("label")), ("Prediction", fin.get("answer")),
            ("Route / termination", f"{fin.get('route')} / {fin.get('termination')}"), ("Fallback reason", fin.get("fallback_reason")),
            ("Steps / MLLM calls / latency", f"{fin.get('steps')} / {fin.get('mllm_calls')} / {fin.get('latency_sec')}s"),
            ("Dataset chart type", f"{trace.get('source')} ({trace.get('chart_type_gt')}), annotated={trace.get('is_annotated')}"),
            ("Error", fin.get("error"))]
    parts.append('<table class="kv">' + "".join(f"<tr><td>{_esc(k)}</td><td>{_esc(v)}</td></tr>" for k, v in rows if v not in (None, "", "None / None")) + "</table>")
    conv = trace.get("conversation", [])
    first_imgs = next((m.get("images") for m in conv if m.get("images")), [])
    if first_imgs:
        parts.append(_imgs(first_imgs[:1], adir, 700))
    elif trace.get("image_path"):
        # Baseline không lưu artifacts: lấy ảnh gốc theo đường dẫn manifest (nếu còn truy cập được)
        p = Path(trace["image_path"])
        if not p.is_absolute():
            from src.config import resolve_path

            p = resolve_path(p)
        uri = _img_b64(p, 700) if p.exists() else None
        if uri:
            parts.append(f'<div class="imgs"><figure><img src="{uri}"/><figcaption>input</figcaption></figure></div>')

    parts.append("<h2>Pipeline stages</h2>")
    for st in trace.get("stages", []):
        name = st.get("name")
        body = {k: v for k, v in st.items() if k not in ("name", "t")}
        parts.append(f'<div class="card"><h3>{_esc(name)} <small>(t={_esc(st.get("t"))}s)</small></h3>{_pre(json.dumps(body, ensure_ascii=False, indent=1, default=str))}</div>')

    if trace.get("steps"):
        parts.append("<h2>ReAct steps</h2>")
        for st in trace["steps"]:
            ev_name = st.get("event", "")
            seg = [f'<div class="step {_esc(ev_name)}"><h3>Step {_esc(st.get("step"))} — {_esc(ev_name)}</h3>']
            if st.get("thought"):
                seg.append(f"<b>THOUGHT</b>{_pre(st['thought'])}")
            if st.get("code"):
                seg.append(f"<b>ACTION (code)</b>{_pre(st['code'], 'code')}")
            calls = [c for c in st.get("tool_calls", []) if c.get("depth", 1) == 1]
            if calls:
                seg.append("<b>Tool calls</b><table><tr><th>tool</th><th>args</th><th>result</th><th>error</th><th>s</th></tr>")
                for c in calls:
                    seg.append(f"<tr><td>{_esc(c.get('name'))}</td><td>{_esc(json.dumps(c.get('args'), ensure_ascii=False))}</td>"
                               f"<td>{_esc(c.get('result'))}</td><td>{_esc(c.get('error'))}</td><td>{_esc(c.get('duration_sec'))}</td></tr>")
                seg.append("</table>")
            if st.get("answer") is not None:
                seg.append(f"<b>ANSWER</b>{_pre(st['answer'])}")
            if st.get("fallback_reason"):
                seg.append(f"<b>FALLBACK</b>{_pre(st['fallback_reason'])}")
            if st.get("stdout"):
                seg.append(f"<b>stdout</b>{_pre(st['stdout'])}")
            if st.get("error"):
                seg.append(f"<b>error</b>{_pre(st['error'], 'err')}")
            seg.append(_imgs(st.get("images", []), adir))
            if st.get("observation"):
                seg.append(f"<details><summary>OBSERVATION sent to model ({_esc(st.get('n_images_sent', 0))} image(s))</summary>{_pre(st['observation'])}</details>")
            seg.append(f"<details><summary>Raw model reply</summary>{_pre(st.get('raw_reply'))}</details></div>")
            parts.append("".join(seg))

    calls = trace.get("mllm_calls", [])
    if calls:
        parts.append("<h2>MLLM calls</h2><table><tr><th>#</th><th>purpose</th><th>latency (s)</th><th>images</th><th>usage</th><th>response (start)</th></tr>")
        for i, c in enumerate(calls):
            parts.append(f"<tr><td>{i}</td><td>{_esc(c.get('purpose'))}</td><td>{_esc(c.get('latency_sec'))}</td><td>{_esc(c.get('n_images'))}</td>"
                         f"<td>{_esc(json.dumps(c.get('usage', {})))}</td><td>{_esc((c.get('response') or c.get('error') or '')[:200])}</td></tr>")
        parts.append("</table>")
    if conv:
        parts.append("<h2>Full conversation</h2>")
        for m in conv:
            parts.append(f"<details><summary>{_esc(m.get('role'))} — {len(m.get('text') or '')} chars, {m.get('n_images', 0)} image(s)</summary>{_pre(m.get('text'))}</details>")
    body = "\n".join(p for p in parts if p)
    if not standalone:
        return f"<style>{CSS}</style>{body}"
    return f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{_esc(trace.get('sample_id'))}</title><style>{CSS}</style></head><body>{body}</body></html>"


def write_run_report(out_dir: str | Path, max_samples: int = 60) -> Path:
    """Ghi report.html cho một lần chạy: bảng kết quả + trace chi tiết của tối đa `max_samples` mẫu
    (ưu tiên trộn mẫu đúng/sai và các route khác nhau).

    Args:
        out_dir: Thư mục kết quả của lần chạy.
        max_samples: Số mẫu có trace chi tiết.

    Returns:
        Đường dẫn report.html.
    """
    out_dir = Path(out_dir)
    preds = [json.loads(l) for l in (out_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()] if (out_dir / "predictions.jsonl").exists() else []
    ev = json.loads((out_dir / "eval.json").read_text(encoding="utf-8")) if (out_dir / "eval.json").exists() else {}
    rows = ["<tr><th>#</th><th>sample</th><th>type</th><th>question</th><th>label</th><th>prediction</th><th>route</th><th>term.</th><th>steps</th><th>s</th></tr>"]
    for i, r in enumerate(preds):
        cls = "ok" if r.get("correct") else "bad"
        rows.append(f"<tr><td>{i}</td><td><a href='#{_esc(r['sample_id'])}'>{_esc(r['sample_id'])}</a></td><td>{_esc(r.get('source'))}</td>"
                    f"<td>{_esc(r.get('query'))}</td><td>{_esc(r.get('label'))}</td><td class='{cls}'>{_esc(r.get('prediction'))}</td>"
                    f"<td>{_esc(r.get('route'))}</td><td>{_esc(r.get('termination'))}</td><td>{_esc(r.get('steps'))}</td><td>{_esc(r.get('latency_sec'))}</td></tr>")
    # Chọn mẫu hiển thị chi tiết: xen kẽ sai/đúng, ưu tiên agent_loop/fallback
    wrong = [r for r in preds if not r.get("correct")]
    right = [r for r in preds if r.get("correct")]
    key = lambda r: 0 if r.get("route") in ("agent_loop", "fallback_mllm", "react") else 1  # noqa: E731
    wrong.sort(key=key)
    right.sort(key=key)
    chosen = []
    while (wrong or right) and len(chosen) < max_samples:
        if wrong:
            chosen.append(wrong.pop(0))
        if right and len(chosen) < max_samples:
            chosen.append(right.pop(0))
    from src.agent.trace import safe_name

    details = []
    for r in chosen:
        tp = out_dir / "traces" / f"{safe_name(r['sample_id'])}.json"
        if tp.exists():
            tr = json.loads(tp.read_text(encoding="utf-8"))
            details.append(f"<hr id='{_esc(r['sample_id'])}'/>" + render_trace_html(tr, out_dir / "artifacts", standalone=False))
    summary = {k: v for k, v in ev.items() if k not in ("per_sample", "sample_errors", "trajectory")}
    html_doc = (
        f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{_esc(out_dir.name)}</title><style>{CSS}</style></head><body>"
        f"<h1>Run report: {_esc(out_dir.name)}</h1>"
        f"<h2>Metrics</h2>{_pre(json.dumps(summary, ensure_ascii=False, indent=1))}"
        f"<h2>Trajectory statistics</h2>{_pre(json.dumps(ev.get('trajectory', {}), ensure_ascii=False, indent=1))}"
        f"<h2>All predictions ({len(preds)})</h2><table>{''.join(rows)}</table>"
        f"<h2>Detailed traces ({len(details)} samples)</h2>{''.join(details)}</body></html>"
    )
    path = out_dir / "report.html"
    path.write_text(html_doc, encoding="utf-8")
    return path


def show_trace(out_dir: str | Path, sample_id: str) -> None:
    """Hiển thị trace một mẫu inline trong Jupyter/Kaggle.

    Args:
        out_dir: Thư mục kết quả.
        sample_id: Mã mẫu.
    """
    from IPython.display import HTML, display

    from src.agent.trace import safe_name

    out_dir = Path(out_dir)
    tr = json.loads((out_dir / "traces" / f"{safe_name(sample_id)}.json").read_text(encoding="utf-8"))
    display(HTML(render_trace_html(tr, out_dir / "artifacts", standalone=False)))
