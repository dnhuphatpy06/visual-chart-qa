"""Báo cáo HTML (một file, mở offline) cho luồng metadata: ảnh, nhãn gốc, metadata trích được, mọi prompt/phản hồi thô và
cách pipeline xử lý từng phản hồi.

Usage:
    from src.visualization.metadata_report import render_metadata_report
    render_metadata_report([item], "outputs/p1_metadata_report.html")

Mỗi `item` là dict (khóa thiếu thì phần tương ứng để trống):
    sample_id, image (PIL.Image), lang, gt_type, gt_annot,
    questions: [{"query", "label", "qa_type", "question_type", "route"}],
    metadata_first (sau lượt đầu), metadata_final (sau hỏi lại),
    stages, calls (lấy từ TraceRecorder.data["stages"] / ["mllm_calls"]; orchestrator ghi thêm `processing`, `parsed`
    vào mỗi lượt gọi), note, error.
"""

from __future__ import annotations

import base64
import io
import json
from html import escape
from pathlib import Path
from typing import Any

from PIL import Image

_PURPOSE = {
    "classify": "Phân loại ngắn (chart_type + annotation_type)",
    "metadata_read": "Đọc thông tin (lượt 1)",
    "metadata": "Trích metadata",
    "metadata_chart_type": "Hỏi lại chart_type",
    "disambiguate": "Phân biệt area / cột chồng",
    "question_type": "Phân loại câu hỏi",
    "metadata_repair": "Hỏi lại trục (feedback)",
}

_CSS = """
body{margin:0;padding:20px;font:14px/1.5 system-ui,Segoe UI,sans-serif;background:#f5f6f8;color:#1d2330}
.card{background:#fff;border:1px solid #dde1e8;border-radius:10px;padding:14px;margin:14px 0}
.top{display:flex;gap:16px;flex-wrap:wrap}.top>div{flex:1 1 380px;min-width:0}
img{max-width:100%;border:1px solid #dde1e8;border-radius:6px}
table{border-collapse:collapse;width:100%;margin:6px 0}th,td{border:1px solid #dde1e8;padding:4px 8px;text-align:left;vertical-align:top}
th{background:#eef0f4}.bad{color:#b3261e;font-weight:700}.ok{color:#1d6b34}.chg{background:#fff3c4}
pre{background:#f0f2f6;padding:10px;border-radius:6px;white-space:pre-wrap;word-break:break-word;margin:4px 0}
pre.raw{max-height:340px;overflow:auto;border-left:4px solid #5b6bd6}
ul.proc{background:#eef7ee;border-left:4px solid #1d6b34;border-radius:6px;padding:8px 8px 8px 28px;margin:4px 0}
details{margin:6px 0}summary{cursor:pointer;font-weight:600}
.bar{position:sticky;top:0;background:#f5f6f8;padding:8px 0}button{padding:5px 12px;margin-right:6px;cursor:pointer}
"""

_JS = """
function show(f){document.querySelectorAll('.card').forEach(c=>{c.style.display=(f==='all'||c.dataset[f]==='1')?'':'none'})}
"""


def _text(value: Any) -> str:
    """Giá trị bất kỳ -> chuỗi đã escape (list/dict viết dạng JSON)."""
    if value is None:
        return ""
    if isinstance(value, (list, dict)):
        value = json.dumps(value, ensure_ascii=False)
    return escape(str(value))


def _image_tag(image: Image.Image | None, max_side: int) -> str:
    """Ảnh nhúng base64 (thu nhỏ để file không quá nặng)."""
    if image is None:
        return "<p>(không mở được ảnh)</p>"
    img = image.convert("RGB")
    img.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=85)
    return f'<img src="data:image/jpeg;base64,{base64.b64encode(buf.getvalue()).decode()}">'


def _compare(name: str, gold: Any, pred: Any) -> str:
    """Một dòng so nhãn gốc với dự đoán."""
    cls = "ok" if gold == pred else "bad"
    return f'<tr><th>{name}</th><td>{_text(gold)}</td><td class="{cls}">{_text(pred)}</td></tr>'


def _metadata_table(first: dict[str, Any], final: dict[str, Any], merged: dict[str, Any] | None = None) -> str:
    """Bảng mọi khóa metadata: model viết gì -> sau chuẩn hóa -> sau hỏi lại. Dòng pipeline thay đổi được tô vàng.

    Args:
        first: Metadata sau lượt đầu (đã chuẩn hóa).
        final: Metadata cuối cùng.
        merged: Dữ liệu thô đã gộp từ các lượt, trước chuẩn hóa (None = trace cũ, không có cột này).
    """
    rows = []
    for key in dict.fromkeys([*first, *final]):
        a, b = first.get(key), final.get(key, first.get(key))
        changed = a != b
        raw_cell = ""
        if merged is not None:
            if key in merged:
                raw_cell = f"<td>{_text(merged[key])}</td>"
                changed = changed or merged[key] != a
            elif key in ("chart_type_canonical", "chart_family"):
                raw_cell = "<td><i>pipeline suy ra từ chart_type</i></td>"
            else:
                raw_cell = "<td><i>không có, dùng mặc định</i></td>"
        rows.append(f'<tr class="{"chg" if changed else ""}"><th>{_text(key)}</th>{raw_cell}'
                    f"<td>{_text(a)}</td><td>{_text(b)}</td></tr>")
    head = "<th>Model viết (gộp các lượt)</th><th>Sau chuẩn hóa</th>" if merged is not None else "<th>Lượt đầu</th>"
    return f"<table><tr><th>Khóa</th>{head}<th>Cuối cùng</th></tr>" + "".join(rows) + "</table>"


def _call_block(index: int, call: dict[str, Any]) -> str:
    """Một lượt gọi model: prompt, phản hồi thô, cách pipeline xử lý và dữ liệu lấy ra."""
    purpose = call.get("purpose", "")
    meta = [f"{call.get('n_images', 0)} ảnh"]
    if call.get("latency_sec") is not None:
        meta.append(f"{call['latency_sec']}s")
    if (call.get("usage") or {}).get("completion_tokens") is not None:
        meta.append(f"{call['usage']['completion_tokens']} token sinh")
    error = f'<p class="bad">Lỗi: {_text(call["error"])}</p>' if call.get("error") else ""
    steps = "".join(f"<li>{_text(line)}</li>" for line in call.get("processing") or [])
    processing = f'<b>Pipeline xử lý</b><ul class="proc">{steps}</ul>' if steps else ""
    parsed = call.get("parsed")
    data = "" if parsed is None else (
        "<details><summary>Dữ liệu lấy ra từ phản hồi này</summary>"
        f"<pre>{escape(json.dumps(parsed, ensure_ascii=False, indent=1, default=str))}</pre></details>")
    opened = "" if purpose == "question_type" else " open"  # lượt phân loại câu hỏi nhiều và ngắn: gập lại
    return (f"<details{opened}><summary>{index}. {_text(_PURPOSE.get(purpose, purpose))} ({', '.join(meta)})</summary>{error}"
            f"<details><summary>Prompt gửi model</summary><pre>{_text(call.get('prompt'))}</pre></details>"
            f'<b>Phản hồi thô của model</b><pre class="raw">{_text(call.get("response"))}</pre>'
            f"{processing}{data}</details>")


def _card(item: dict[str, Any], max_side: int) -> str:
    """Một mẫu."""
    first = item.get("metadata_first") or {}
    final = item.get("metadata_final") or first
    calls = item.get("calls") or []
    gt_type, gt_annot = item.get("gt_type"), item.get("gt_annot")
    wrong = final.get("chart_type_canonical") != gt_type or final.get("annotation_type") != gt_annot
    repaired = any(c.get("purpose") == "metadata_repair" for c in calls)
    questions = "".join(
        "<tr>" + "".join(f"<td>{_text(q.get(k))}</td>" for k in ("query", "label", "qa_type", "question_type", "route")) + "</tr>"
        for q in item.get("questions") or []
    )
    stages = list(item.get("stages") or [])
    merged = next((s.get("merged") for s in stages if s.get("name") == "metadata"), None)
    notes = "".join(f"<p>{_text(item[k])}</p>" for k in ("note", "error") if item.get(k))
    return (
        f'<div class="card" data-wrong="{int(wrong)}" data-repaired="{int(repaired)}">'
        f"<h3>{_text(item.get('sample_id'))} <small>({_text(item.get('lang'))})</small></h3>"
        f'<div class="top"><div>{_image_tag(item.get("image"), max_side)}</div><div>'
        "<table><tr><th>Nhãn</th><th>Gốc (dataset)</th><th>Model (cuối cùng)</th></tr>"
        + _compare("Loại biểu đồ", gt_type, final.get("chart_type_canonical"))
        + _compare("Ký hiệu số", gt_annot, final.get("annotation_type"))
        + f"</table>{notes}</div></div>"
        "<h4>Câu hỏi và đáp án gốc</h4>"
        "<table><tr><th>Câu hỏi</th><th>Đáp án</th><th>qa_type</th><th>Model phân loại</th><th>Routing</th></tr>"
        f"{questions}</table>"
        f"<h4>Metadata trích xuất</h4>{_metadata_table(first, final, merged)}"
        f"<h4>Các lượt gọi model ({len(calls)})</h4>" + "".join(_call_block(i, c) for i, c in enumerate(calls, 1))
        + f"<details><summary>Các bước xử lý (trace)</summary><pre>{escape(json.dumps(stages, ensure_ascii=False, indent=1, default=str))}</pre></details></div>"
    )


def render_metadata_report(items: list[dict[str, Any]], path: str | Path, image_max_side: int = 900, summary_html: str = "") -> Path:
    """Ghi báo cáo HTML.

    Args:
        items: Danh sách mẫu (xem docstring của module).
        path: File đích.
        image_max_side: Cạnh dài tối đa của ảnh nhúng.
        summary_html: Khối HTML tổng hợp (bảng độ chính xác...) đặt ngay dưới tiêu đề; rỗng = không có.

    Returns:
        Đường dẫn file đã ghi.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    page = (
        '<!DOCTYPE html><html lang="vi"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1"><title>Luồng metadata</title>'
        f"<style>{_CSS}</style></head><body><h1>Luồng metadata: {len(items)} mẫu</h1>"
        + summary_html
        + '<div class="bar"><button onclick="show(\'all\')">Tất cả</button>'
        "<button onclick=\"show('wrong')\">Sai loại hoặc ký hiệu số</button>"
        "<button onclick=\"show('repaired')\">Có hỏi lại trục</button></div>"
        + "".join(_card(i, image_max_side) for i in items)
        + f"<script>{_JS}</script></body></html>"
    )
    path.write_text(page, encoding="utf-8")
    return path


__all__ = ["render_metadata_report"]
