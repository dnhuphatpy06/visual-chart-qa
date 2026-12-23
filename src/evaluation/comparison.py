"""So sánh nhiều hệ thống trên CÙNG tập mẫu: bảng accuracy, khoảng tin cậy bootstrap, kiểm định McNemar.

Đầu vào là các file predictions.jsonl của từng thí nghiệm (E1..E6); chỉ so trên giao các sample_id
chung để công bằng (README 5.7: cùng tập con, cùng ngưỡng 5%).

Usage:
    from src.evaluation.comparison import load_predictions, compare_systems
    systems = {"E1 zero-shot": load_predictions("outputs/e1/predictions.jsonl"),
               "E6 ChartAgent": load_predictions("outputs/e6/predictions.jsonl")}
    table = compare_systems(systems, group_field="chart_type")
    print(table["overall"])
"""

from __future__ import annotations

import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

from src.evaluation.metrics import is_answer_correct
from src.evaluation.vichartx import question_intent


def load_predictions(path: str | Path) -> list[dict[str, Any]]:
    """Đọc predictions.jsonl.

    Args:
        path: File JSONL.

    Returns:
        Danh sách dòng.
    """
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def bootstrap_ci(flags: list[bool], n_boot: int = 1000, alpha: float = 0.05, seed: int = 42) -> tuple[float, float]:
    """Khoảng tin cậy bootstrap cho accuracy (%).

    Args:
        flags: Cờ đúng/sai.
        n_boot: Số lần lấy mẫu lại.
        alpha: Mức ý nghĩa.
        seed: Seed.

    Returns:
        (cận dưới, cận trên) theo %.
    """
    if not flags:
        return (0.0, 0.0)
    rng = random.Random(seed)
    n = len(flags)
    accs = sorted(100.0 * sum(rng.choice(flags) for _ in range(n)) / n for _ in range(n_boot))
    lo = accs[int(alpha / 2 * n_boot)]
    hi = accs[min(n_boot - 1, int((1 - alpha / 2) * n_boot))]
    return (round(lo, 2), round(hi, 2))


def mcnemar_exact(a: list[bool], b: list[bool]) -> dict[str, float]:
    """Kiểm định McNemar chính xác (nhị thức) giữa hai hệ thống trên cùng mẫu.

    Args:
        a: Cờ đúng của hệ thống A.
        b: Cờ đúng của hệ thống B (cùng thứ tự).

    Returns:
        Dict {b01: A sai B đúng, b10: A đúng B sai, p_value}.
    """
    b01 = sum(1 for x, y in zip(a, b) if not x and y)
    b10 = sum(1 for x, y in zip(a, b) if x and not y)
    n = b01 + b10
    if n == 0:
        return {"b01": 0, "b10": 0, "p_value": 1.0}
    k = min(b01, b10)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return {"b01": b01, "b10": b10, "p_value": round(min(1.0, 2 * p), 4)}


def compare_systems(
    systems: dict[str, list[dict[str, Any]]],
    tolerance: float = 0.05,
    group_field: str | None = "chart_type",
    baseline: str | None = None,
    n_boot: int = 1000,
) -> dict[str, Any]:
    """So sánh các hệ thống trên giao các mẫu chung.

    Args:
        systems: Tên hệ thống -> danh sách dòng predictions.
        tolerance: Sai số tương đối.
        group_field: Trường phân rã (None = không phân rã).
        baseline: Hệ thống làm mốc cho McNemar (None = hệ thống đầu tiên).
        n_boot: Số lần bootstrap.

    Returns:
        Dict {common_n, overall: [{system, acc, ci, ...}], by_group: {group: {system: acc}}, mcnemar: {...}}.
    """
    by_id = {name: {r["sample_id"]: r for r in rows} for name, rows in systems.items()}
    common = sorted(set.intersection(*(set(d) for d in by_id.values()))) if by_id else []
    flags = {
        name: [is_answer_correct(d[sid].get("prediction"), d[sid].get("label"), tolerance, lang=d[sid].get("lang"),
                                 intent=question_intent(sid))[0] for sid in common]
        for name, d in by_id.items()
    }
    overall = []
    for name, fl in flags.items():
        acc = round(100.0 * sum(fl) / len(fl), 2) if fl else 0.0
        rows = [by_id[name][sid] for sid in common]
        lat = [float(r.get("latency_sec") or 0) for r in rows]
        overall.append({
            "system": name,
            "n": len(fl),
            "acc": acc,
            "ci95": bootstrap_ci(fl, n_boot),
            "avg_latency_sec": round(sum(lat) / len(lat), 2) if lat else None,
            "avg_steps": round(sum(int(r.get("steps") or 0) for r in rows) / len(rows), 2) if rows else None,
        })
    result: dict[str, Any] = {"common_n": len(common), "overall": overall}
    if group_field:
        groups: dict[str, dict[str, list[bool]]] = defaultdict(lambda: defaultdict(list))
        first = next(iter(by_id.values()), {})
        for i, sid in enumerate(common):
            g = str(first[sid].get(group_field))
            for name in flags:
                groups[g][name].append(flags[name][i])
        result["by_group"] = {
            g: {name: {"n": len(v), "acc": round(100 * sum(v) / len(v), 2)} for name, v in d.items()} for g, d in sorted(groups.items())
        }
    base = baseline or next(iter(flags), None)
    if base:
        result["mcnemar_vs"] = base
        result["mcnemar"] = {name: mcnemar_exact(flags[base], fl) for name, fl in flags.items() if name != base}
    return result


def comparison_markdown(result: dict[str, Any]) -> str:
    """Dựng bảng Markdown từ kết quả `compare_systems`.

    Args:
        result: Kết quả so sánh.

    Returns:
        Chuỗi Markdown.
    """
    lines = [f"Common samples: {result['common_n']}", "", "| System | Acc (%) | 95% CI | Avg latency (s) | Avg steps | McNemar p |", "|---|---|---|---|---|---|"]
    mc = result.get("mcnemar", {})
    for row in result["overall"]:
        p = mc.get(row["system"], {}).get("p_value", "—")
        lines.append(f"| {row['system']} | {row['acc']} | {row['ci95'][0]}–{row['ci95'][1]} | {row['avg_latency_sec']} | {row['avg_steps']} | {p} |")
    if result.get("by_group"):
        names = [r["system"] for r in result["overall"]]
        lines += ["", "| Group | n | " + " | ".join(names) + " |", "|---|---|" + "---|" * len(names)]
        for g, d in result["by_group"].items():
            n = next(iter(d.values()))["n"]
            lines.append(f"| {g} | {n} | " + " | ".join(str(d[s]["acc"]) for s in names) + " |")
    return "\n".join(lines)
