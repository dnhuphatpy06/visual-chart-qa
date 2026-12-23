"""Chấm kết quả phân loại loại biểu đồ / ký hiệu số của prompt P1 (metadata) theo LỚP ROUTING.

Vì sao cần: prompt P1 chủ ý gộp vài loại vào một nhãn (histogram, bar_3d -> bar_vertical; ring -> pie), vì
chúng dùng chung nhóm tool và ví dụ ICL. So khóa chuẩn thẳng với nhãn gốc sẽ tính các cặp đã gộp là SAI dù
agent đi đúng đường. Module này chấm theo hậu quả với agent: so (nhóm tool, khóa ICL) của loại gốc với loại đoán.

Tầng lỗi loại biểu đồ (`type_error_tier`):
- exact      : cùng khóa chuẩn.
- equivalent : khác khóa nhưng cùng nhóm tool và cùng ICL (histogram <-> bar_vertical, ring <-> pie).
- light      : cùng nhóm tool, khác ICL (radar <-> rose, bar_vertical <-> bar_stacked).
- medium     : nhóm tool giao nhau nhưng không bằng nhau (combination <-> bar_vertical).
- heavy      : nhóm tool rời nhau, hoặc loại không có nhóm tool (area/box/treemap -> bar_vertical).

Ngoài ra có các hàm thuần (không cần pandas) tính confusion matrix, precision/recall/F1 cho `annotation_type`
và thống kê lỗi theo loại biểu đồ; notebook 00b gọi các hàm này.

Usage:
    from src.evaluation.chart_type_eval import type_error_tier, routing_ok, binary_prf
    type_error_tier("histogram", "bar_vertical")   # "equivalent"
    routing_ok("radar", "rose")                     # False
    binary_prf(rows, "annotated")                   # {"precision": ..., "recall": ..., "f1": ..., "support": ...}

Không chạy model.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Iterable, Mapping, Sequence

from src.prompts.chart_types import canonicalize_chart_type, chart_family
from src.prompts.icl_examples import icl_key_for
from src.prompts.tool_definitions import FAMILY_TOOL_GROUPS

TIERS = ("exact", "equivalent", "light", "medium", "heavy")
OK_TIERS = frozenset({"exact", "equivalent"})


def routing_signature(chart_type: str | None) -> tuple[frozenset[str] | None, str | None]:
    """Chữ ký routing của một loại biểu đồ: (nhóm tool chuyên biệt, khóa ICL).

    Args:
        chart_type: Khóa chuẩn hoặc tên tự do.

    Returns:
        (frozenset nhóm tool, khóa ICL). Nhóm tool là None nếu họ biểu đồ không có trong
        `FAMILY_TOOL_GROUPS` (vd "other"), khi đó agent nhận toàn bộ tool.
    """
    key = canonicalize_chart_type(chart_type)
    groups = FAMILY_TOOL_GROUPS.get(chart_family(key))
    return (frozenset(groups) if groups is not None else None), icl_key_for(key)


def type_error_tier(gt: str | None, pred: str | None) -> str:
    """Tầng lỗi khi đoán `pred` cho biểu đồ có loại gốc `gt`.

    Args:
        gt: Loại gốc (khóa chuẩn hoặc tên tự do).
        pred: Loại model đoán.

    Returns:
        Một trong `TIERS`.
    """
    g, p = canonicalize_chart_type(gt), canonicalize_chart_type(pred)
    if g == p:
        return "exact"
    (g_groups, g_icl), (p_groups, p_icl) = routing_signature(g), routing_signature(p)
    if not g_groups or not p_groups:  # loại không có nhóm tool (heatmap, other): khác khóa là lệch hẳn
        return "heavy"
    if g_groups == p_groups:
        return "equivalent" if g_icl == p_icl else "light"
    return "medium" if g_groups & p_groups else "heavy"


def routing_ok(gt: str | None, pred: str | None) -> bool:
    """True nếu agent đi đúng đường (cùng nhóm tool và ICL) dù khóa chuẩn có thể khác.

    Args:
        gt: Loại gốc.
        pred: Loại model đoán.

    Returns:
        bool.
    """
    return type_error_tier(gt, pred) in OK_TIERS


def tier_counts(pairs: Iterable[tuple[str | None, str | None]]) -> dict[str, int]:
    """Đếm số cặp (gốc, đoán) theo tầng lỗi.

    Args:
        pairs: Các cặp (loại gốc, loại đoán).

    Returns:
        Dict tầng -> số lượng (đủ mọi tầng, kể cả 0).
    """
    c = Counter(type_error_tier(g, p) for g, p in pairs)
    return {t: c.get(t, 0) for t in TIERS}


def confusion_counts(pairs: Iterable[tuple[str, str]]) -> dict[str, dict[str, int]]:
    """Ma trận nhầm lẫn dạng dict lồng: `result[gốc][đoán] = số lượng`.

    Args:
        pairs: Các cặp (nhãn gốc, nhãn đoán); None được ghi thành "None".

    Returns:
        Dict lồng đã sắp theo khóa.
    """
    out: dict[str, Counter] = defaultdict(Counter)
    for g, p in pairs:
        out[str(g)][str(p)] += 1
    return {g: dict(sorted(out[g].items())) for g in sorted(out)}


def binary_prf(rows: Sequence[Mapping], positive: str, gt_key: str = "gt_annot", pred_key: str = "pred_annot") -> dict[str, float]:
    """Precision / recall / F1 của một lớp (vd "annotated") trong bài toán annotation_type.

    Args:
        rows: Các dòng có khóa nhãn gốc và nhãn đoán.
        positive: Giá trị coi là lớp dương.
        gt_key: Tên khóa nhãn gốc.
        pred_key: Tên khóa nhãn đoán.

    Returns:
        Dict precision, recall, f1, support (số mẫu gốc thuộc lớp dương); 0.0 khi mẫu số bằng 0.
    """
    tp = sum(1 for r in rows if r.get(gt_key) == positive and r.get(pred_key) == positive)
    fp = sum(1 for r in rows if r.get(gt_key) != positive and r.get(pred_key) == positive)
    fn = sum(1 for r in rows if r.get(gt_key) == positive and r.get(pred_key) != positive)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"precision": prec, "recall": rec, "f1": f1, "support": tp + fn}


def annotation_summary(rows: Sequence[Mapping], gt_key: str = "gt_annot", pred_key: str = "pred_annot") -> dict:
    """Tổng hợp chất lượng phân loại annotation_type (bỏ qua mẫu không có nhãn gốc "annotated"/"unannotated").

    Args:
        rows: Các dòng có nhãn gốc và nhãn đoán.
        gt_key: Tên khóa nhãn gốc.
        pred_key: Tên khóa nhãn đoán.

    Returns:
        Dict: n, accuracy, macro_f1, majority_baseline (độ chính xác khi luôn đoán lớp đông nhất),
        annotated / unannotated (precision/recall/f1/support).
    """
    valid = [r for r in rows if r.get(gt_key) in ("annotated", "unannotated")]
    n = len(valid)
    per = {c: binary_prf(valid, c, gt_key, pred_key) for c in ("annotated", "unannotated")}
    counts = Counter(r[gt_key] for r in valid)
    return {
        "n": n,
        "accuracy": sum(r[gt_key] == r.get(pred_key) for r in valid) / n if n else 0.0,
        "macro_f1": sum(v["f1"] for v in per.values()) / 2,
        "majority_baseline": max(counts.values()) / n if n else 0.0,
        **per,
    }


def annotation_errors_by_type(rows: Sequence[Mapping], type_key: str = "gt_type", gt_key: str = "gt_annot",
                              pred_key: str = "pred_annot") -> dict[str, dict[str, int]]:
    """Số lỗi annotation_type theo loại biểu đồ gốc, tách hướng sai.

    Args:
        rows: Các dòng kết quả P1.
        type_key: Khóa loại biểu đồ gốc.
        gt_key: Khóa nhãn annotation gốc.
        pred_key: Khóa nhãn annotation đoán.

    Returns:
        `{loại: {"n": tổng, "wrong": số sai, "false_annotated": gốc unannotated nhưng đoán annotated,
        "false_unannotated": ngược lại}}`, sắp theo số lỗi giảm dần.
    """
    out: dict[str, dict[str, int]] = defaultdict(lambda: {"n": 0, "wrong": 0, "false_annotated": 0, "false_unannotated": 0})
    for r in rows:
        if r.get(gt_key) not in ("annotated", "unannotated"):
            continue
        d = out[str(r.get(type_key))]
        d["n"] += 1
        if r.get(gt_key) != r.get(pred_key):
            d["wrong"] += 1
            d["false_annotated" if r.get(pred_key) == "annotated" else "false_unannotated"] += 1
    return dict(sorted(out.items(), key=lambda kv: (-kv[1]["wrong"], kv[0])))
