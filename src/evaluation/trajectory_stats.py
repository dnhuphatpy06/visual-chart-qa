"""Thống kê quỹ đạo suy luận (phân tích định tính/định lượng hành vi agent) từ các file trace.

Các chỉ số:
- Phân bố route (direct / agent_loop / fallback) và cách kết thúc (answer / fallback_requested / max_steps...).
- Số bước, số lượt gọi MLLM, độ trễ (trung bình, trung vị, p90).
- Tần suất gọi từng tool, tỉ lệ lỗi theo tool, thời gian chạy tool.
- Tự phục hồi (self-recovery): mẫu có lỗi thực thi/tool ở một bước nhưng vẫn kết thúc bằng đáp án của agent.
- Metadata: tỉ lệ JSON hợp lệ, phân bố loại biểu đồ dự đoán, độ khớp annotation_type với nhãn dataset.
- Phân loại câu hỏi: tỉ lệ numeric/qualitative, độ khớp LLM vs luật.
- Ví dụ ICL được dùng.

Usage:
    from src.evaluation.trajectory_stats import load_traces, trajectory_summary
    traces = load_traces("outputs/chartagent_qwen/traces")
    stats = trajectory_summary(traces)
    print(stats["tool_usage"])
"""

from __future__ import annotations

import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def load_traces(traces_dir: str | Path) -> list[dict[str, Any]]:
    """Đọc mọi trace JSON trong thư mục.

    Args:
        traces_dir: Thư mục traces.

    Returns:
        Danh sách trace (dict).
    """
    out = []
    for p in sorted(Path(traces_dir).glob("*.json")):
        try:
            out.append(json.loads(p.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError):
            continue
    return out


def _stage(trace: dict[str, Any], name: str) -> dict[str, Any] | None:
    """Lấy giai đoạn đầu tiên có tên `name`.

    Args:
        trace: Trace.
        name: Tên giai đoạn.

    Returns:
        Dict giai đoạn hoặc None.
    """
    return next((s for s in trace.get("stages", []) if s.get("name") == name), None)


def _describe(values: list[float]) -> dict[str, float]:
    """Thống kê mô tả.

    Args:
        values: Danh sách số.

    Returns:
        Dict mean/median/p90/max.
    """
    if not values:
        return {}
    vs = sorted(values)
    return {
        "mean": round(statistics.fmean(vs), 3),
        "median": round(statistics.median(vs), 3),
        "p90": round(vs[min(len(vs) - 1, int(0.9 * len(vs)))], 3),
        "max": round(vs[-1], 3),
    }


def trajectory_summary(traces: list[dict[str, Any]], correct_by_id: dict[str, bool] | None = None) -> dict[str, Any]:
    """Tổng hợp thống kê quỹ đạo.

    Args:
        traces: Danh sách trace.
        correct_by_id: (tùy chọn) sample_id -> đúng/sai để tính accuracy theo route/termination/tool.

    Returns:
        Dict thống kê.
    """
    n = len(traces)
    if n == 0:
        return {"n": 0}
    routes, terms = Counter(), Counter()
    steps, calls, lat = [], [], []
    tool_count, tool_err, tool_time = Counter(), Counter(), defaultdict(float)
    tools_per_sample: Counter[str] = Counter()
    recovery = {"had_error": 0, "recovered": 0}
    meta_ok, chart_types, ann_match, ann_total = 0, Counter(), 0, 0
    qtypes, qtype_agree, qtype_total = Counter(), 0, 0
    icl = Counter()
    acc_by: dict[str, dict[str, list[bool]]] = defaultdict(lambda: defaultdict(list))

    for tr in traces:
        fin = tr.get("final", {})
        route, term = fin.get("route", "?"), fin.get("termination", "?")
        routes[route] += 1
        terms[term] += 1
        steps.append(len(tr.get("steps", [])))
        calls.append(len(tr.get("mllm_calls", [])))
        if fin.get("latency_sec") is not None:
            lat.append(float(fin["latency_sec"]))
        had_err = False
        used = set()
        for st in tr.get("steps", []):
            if st.get("event") == "exec_error":
                had_err = True
            for c in st.get("tool_calls", []):
                if c.get("depth", 1) != 1:
                    continue
                tool_count[c["name"]] += 1
                tool_time[c["name"]] += float(c.get("duration_sec") or 0)
                used.add(c["name"])
                if c.get("error"):
                    tool_err[c["name"]] += 1
                    had_err = True
        for t in used:
            tools_per_sample[t] += 1
        if had_err:
            recovery["had_error"] += 1
            if route == "agent_loop" and term in ("answer", "forced_answer"):
                recovery["recovered"] += 1
        md = _stage(tr, "metadata")
        if md:
            meta_ok += int(bool(md.get("parse_ok")))
            meta = md.get("metadata") or {}
            chart_types[meta.get("chart_type_canonical", "?")] += 1
            gt_ann = tr.get("is_annotated")
            if gt_ann is not None:
                ann_total += 1
                ann_match += int((meta.get("annotation_type") == "annotated") == bool(gt_ann))
        qt = _stage(tr, "question_type")
        if qt:
            qtypes[qt.get("question_type")] += 1
            qtype_total += 1
            qtype_agree += int(qt.get("question_type") == qt.get("rule_based"))
        ic = _stage(tr, "icl")
        if ic:
            icl[str(ic.get("icl_example"))] += 1
        if correct_by_id is not None and tr.get("sample_id") in correct_by_id:
            ok = correct_by_id[tr["sample_id"]]
            acc_by["route"][route].append(ok)
            acc_by["termination"][term].append(ok)
            for t in used:
                acc_by["tool_used"][t].append(ok)

    out: dict[str, Any] = {
        "n": n,
        "route_distribution": dict(routes),
        "termination_distribution": dict(terms),
        "steps": _describe(steps),
        "mllm_calls": _describe(calls),
        "latency_sec": _describe(lat),
        "tool_usage": {
            t: {
                "calls": tool_count[t],
                "samples": tools_per_sample[t],
                "error_rate": round(tool_err[t] / tool_count[t], 3) if tool_count[t] else 0.0,
                "avg_time_sec": round(tool_time[t] / tool_count[t], 3) if tool_count[t] else 0.0,
            }
            for t in sorted(tool_count, key=lambda k: -tool_count[k])
        },
        "self_recovery": {**recovery, "rate": round(recovery["recovered"] / recovery["had_error"], 3) if recovery["had_error"] else None},
        "fallback_rate": round(routes.get("fallback_mllm", 0) / n, 3),
        "metadata": {
            "json_ok_rate": round(meta_ok / n, 3),
            "chart_type_pred": dict(chart_types),
            "annotation_type_agreement": round(ann_match / ann_total, 3) if ann_total else None,
        },
        "question_type": {"distribution": dict(qtypes), "llm_rule_agreement": round(qtype_agree / qtype_total, 3) if qtype_total else None},
        "icl_examples": dict(icl),
    }
    if correct_by_id is not None:
        out["accuracy_by"] = {
            dim: {k: {"n": len(v), "acc": round(100 * sum(v) / len(v), 2)} for k, v in grp.items()} for dim, grp in acc_by.items()
        }
    return out
