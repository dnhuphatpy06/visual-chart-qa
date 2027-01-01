"""Báo cáo HTML (một file, mở offline) cho kết quả kiểm tra tool của `src/experiments/tool_check.py`.

Gồm: kiểm tra môi trường, bảng tool x trạng thái, bảng loại biểu đồ x trạng thái, lỗi gom theo thông báo, rồi từng ảnh
với đầu vào đã dùng, từng lời gọi tool và ảnh kiểm chứng.

Usage:
    from src.visualization.tool_report import render_tool_report
    render_tool_report(results, "outputs/tool_check_report.html", environment=rows, info={"lang": "vi"})
"""

from __future__ import annotations

import base64
import io
import json
import re
from collections import Counter, defaultdict
from html import escape
from pathlib import Path
from typing import Any

from PIL import Image

_LABEL = {"ok": "OK", "suspect": "NGHI NGỜ", "error": "LỖI", "skipped": "BỎ QUA"}

_CSS = """
body{margin:0;padding:20px;font:14px/1.5 system-ui,Segoe UI,sans-serif;background:#f5f6f8;color:#1d2330}
.card{background:#fff;border:1px solid #dde1e8;border-radius:10px;padding:14px;margin:14px 0}
table{border-collapse:collapse;width:100%;margin:6px 0}th,td{border:1px solid #dde1e8;padding:4px 8px;text-align:left;vertical-align:top}
th{background:#eef0f4}td{word-break:break-word}
img{max-width:100%;border:1px solid #dde1e8;border-radius:6px}
.s{display:inline-block;padding:1px 8px;border-radius:10px;font-weight:700;font-size:12px;white-space:nowrap}
.ok .s,.s.ok{background:#e3f2e6;color:#1d6b34}.suspect .s,.s.suspect{background:#fff0c2;color:#7a5200}
.error .s,.s.error{background:#fde2e0;color:#b3261e}.skipped .s,.s.skipped{background:#e8eaef;color:#5a6070}
pre{background:#f0f2f6;padding:8px;border-radius:6px;white-space:pre-wrap;word-break:break-word;margin:4px 0;max-height:300px;overflow:auto}
.vis{display:flex;gap:10px;flex-wrap:wrap}.vis figure{margin:0;max-width:420px}figcaption{font-size:12px;color:#5a6070}
details{margin:4px 0}summary{cursor:pointer;font-weight:600}
.bar{position:sticky;top:0;background:#f5f6f8;padding:8px 0;z-index:2}button,select{padding:5px 12px;margin-right:6px;cursor:pointer}
body.only-error tr.call:not(.error),body.only-bad tr.call.ok,body.only-bad tr.call.skipped{display:none}
"""

_JS = """
function mode(m){document.body.className=m;apply()}
function apply(){const m=document.body.className,t=document.getElementById('type').value;
document.querySelectorAll('.card.image').forEach(c=>{
const okType=!t||c.dataset.type===t;
const okMode=!m||(m==='only-error'?c.dataset.error!=='0':(c.dataset.error!=='0'||c.dataset.suspect!=='0'));
c.style.display=okType&&okMode?'':'none'})}
"""


def _data_uri(image: Image.Image) -> str:
    """Ảnh -> data URI JPEG."""
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="JPEG", quality=82)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _badge(status: str) -> str:
    """Nhãn trạng thái."""
    return f'<span class="s {status}">{_LABEL.get(status, status)}</span>'


def _table(header: list[str], rows: list[list[str]]) -> str:
    """Bảng HTML từ các ô đã là HTML."""
    head = "".join(f"<th>{escape(h)}</th>" for h in header)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f"<table><tr>{head}</tr>{body}</table>"


def _count_row(name: str, counts: Counter, seconds: float | None = None) -> list[str]:
    """Một dòng của bảng tổng hợp."""
    cells = [escape(name)] + [str(counts.get(k, 0) or "") for k in _LABEL] + [str(sum(counts.values()))]
    if seconds is not None:
        called = sum(counts.values()) - counts.get("skipped", 0)
        cells.append(f"{seconds / called:.2f}" if called else "")
    return cells


def _summary(results: list[Any]) -> str:
    """Bảng theo tool, theo loại biểu đồ và danh sách lỗi gom nhóm."""
    by_tool: dict[str, Counter] = defaultdict(Counter)
    seconds: dict[str, float] = defaultdict(float)
    by_type: dict[str, Counter] = defaultdict(Counter)
    groups: dict[tuple[str, str, str], list[int]] = defaultdict(list)
    for i, res in enumerate(results):
        for c in res.calls:
            by_tool[c.tool][c.status] += 1
            seconds[c.tool] += c.duration_sec
            by_type[res.chart_type][c.status] += 1
            if c.status in ("error", "suspect"):
                # gom các thông báo chỉ khác nhau ở con số / chuỗi
                pattern = re.sub(r"\d+(\.\d+)?", "N", re.sub(r"'[^']*'", "'…'", c.note))[:200]
                groups[(c.status, c.tool, pattern)].append(i)
    head = ["", *_LABEL.values(), "Tổng"]
    tools = _table(["Tool", *head[1:], "giây/lần"],
                   [_count_row(t, by_tool[t], seconds[t]) for t in sorted(by_tool)])
    types = _table(["Loại biểu đồ", *head[1:]], [_count_row(t, by_type[t]) for t in sorted(by_type)])
    ordered = sorted(groups.items(), key=lambda kv: (kv[0][0] != "error", -len(kv[1])))
    rows = []
    for (status, tool, pattern), ids in ordered:
        links = " ".join(f'<a href="#img{i}">{escape(results[i].name[-30:])}</a>' for i in sorted(set(ids))[:4])
        rows.append([_badge(status), escape(tool), escape(pattern), str(len(ids)), links])
    errors = _table(["", "Tool", "Thông báo (số thay bằng N)", "Số lần", "Ví dụ"], rows) if rows else "<p>Không có.</p>"
    return (f"<div class='card'><h2>Theo tool</h2>{tools}<h2>Theo loại biểu đồ</h2>{types}</div>"
            f"<div class='card'><h2>Lỗi và nghi ngờ (gom theo thông báo)</h2>{errors}</div>")


def _call_row(call: Any) -> str:
    """Một dòng lời gọi tool (ảnh kiểm chứng mở sẵn khi lỗi/nghi ngờ)."""
    args = "<br>".join(f"<code>{escape(k)}={escape(v)}</code>" for k, v in call.args.items())
    body = ""
    if call.note:
        body += f"<div><b>{escape(call.note)}</b></div>"
    if call.result:
        body += f"<div>{escape(call.result)}</div>"
    if call.trace:
        body += f"<details><summary>traceback</summary><pre>{escape(call.trace)}</pre></details>"
    if call.images:
        figures = "".join(
            f"<figure><img loading='lazy' src='{_data_uri(im)}'><figcaption>{escape(cap)}</figcaption></figure>"
            for cap, im in call.images)
        opened = " open" if call.status in ("error", "suspect") else ""
        body += f"<details{opened}><summary>{len(call.images)} ảnh</summary><div class='vis'>{figures}</div></details>"
    return (f"<tr class='call {call.status}'><td>{_badge(call.status)}</td>"
            f"<td><b>{escape(call.tool)}</b><br>{escape(call.step)}</td><td>{args}</td><td>{body}</td>"
            f"<td>{call.duration_sec:.2f}</td></tr>")


def _image_card(i: int, res: Any) -> str:
    """Khối của một ảnh."""
    counts = " ".join(f"{_badge(k)} {res.count(k)}" for k in _LABEL if res.count(k))
    inputs = _table(["Đầu vào", "Giá trị"], [
        [escape(str(k)), escape(v if isinstance(v, str) else json.dumps(v, ensure_ascii=False, default=str))]
        for k, v in res.inputs.items()])
    picture = f"<img loading='lazy' src='{_data_uri(res.image)}'>" if res.image is not None else ""
    notes = "".join(f"<p>⚠ {escape(n)}</p>" for n in res.notes)
    error = f"<pre>{escape(res.error)}</pre>" if res.error else ""
    calls = "".join(_call_row(c) for c in res.calls)
    annotated = {True: "có số", False: "không số", None: "?"}[res.annotated]
    return (
        f"<div class='card image' id='img{i}' data-type='{escape(res.chart_type)}' "
        f"data-error='{res.count('error') + bool(res.error)}' data-suspect='{res.count('suspect')}'>"
        f"<h3>{escape(res.chart_type)} · {escape(res.name)} <small>({annotated})</small></h3><p>{counts}</p>{error}{notes}"
        f"<details open><summary>Ảnh gốc và đầu vào</summary>{picture}{inputs}</details>"
        f"<table><tr><th></th><th>Tool</th><th>Tham số</th><th>Kết quả</th><th>giây</th></tr>{calls}</table></div>"
    )


def render_tool_report(results: list[Any], path: str | Path, environment: list[dict[str, str]] | None = None,
                       info: dict[str, Any] | None = None) -> Path:
    """Ghi báo cáo HTML.

    Args:
        results: Danh sách ImageCheck.
        path: File đích.
        environment: Kết quả `check_environment`.
        info: Thông tin lượt chạy (in ở đầu trang).

    Returns:
        Đường dẫn file đã ghi.
    """
    total = Counter(c.status for r in results for c in r.calls)
    head = " · ".join(f"{escape(str(k))}: <b>{escape(str(v))}</b>" for k, v in (info or {}).items())
    counts = " ".join(f"{_badge(k)} {total.get(k, 0)}" for k in _LABEL)
    env = ""
    if environment:
        env = "<div class='card'><h2>Môi trường</h2>" + _table(["Thành phần", "", "Chi tiết"], [
            [escape(r["component"]), _badge(r["status"]), escape(r["detail"])] for r in environment]) + "</div>"
    options = "".join(f"<option value='{escape(t)}'>{escape(t)}</option>"
                      for t in sorted({r.chart_type for r in results}))
    cards = "".join(_image_card(i, r) for i, r in enumerate(results))
    html = (
        "<!DOCTYPE html><html lang='vi'><head><meta charset='utf-8'><title>Kiểm tra tool</title>"
        f"<style>{_CSS}</style></head><body><h1>Kiểm tra tool thị giác</h1><p>{head}</p>"
        f"<p>{len(results)} ảnh · {counts}</p>"
        "<p>OK chỉ có nghĩa tool chạy xong và không vi phạm luật kiểm tra; cần nhìn ảnh kiểm chứng để biết đúng hay sai.</p>"
        f"{env}{_summary(results)}"
        "<div class='bar'><button onclick=\"mode('')\">Tất cả</button>"
        "<button onclick=\"mode('only-bad')\">Lỗi + nghi ngờ</button>"
        "<button onclick=\"mode('only-error')\">Chỉ lỗi</button>"
        f"<select id='type' onchange='apply()'><option value=''>Mọi loại</option>{options}</select></div>"
        f"{cards}<script>{_JS}</script></body></html>"
    )
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    return out
