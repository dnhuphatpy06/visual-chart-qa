"""Test chấm P1 theo lớp routing và thống kê annotation (offline, không nạp model)."""

from __future__ import annotations

from src.evaluation.chart_type_eval import (
    annotation_errors_by_type,
    annotation_summary,
    binary_prf,
    confusion_counts,
    routing_ok,
    tier_counts,
    type_error_tier,
)

# Các cặp (gốc, đoán) của log 53 ảnh ViChartX: 36 đúng khóa + 17 sai khóa
_LOG_ERRORS = (
    [("histogram", "bar_vertical")] * 4
    + [("ring", "pie")] * 4
    + [("radar", "rose")] * 4
    + [("bar_vertical", "bar_stacked"), ("combination", "bar_vertical")]
    + [("area", "bar_stacked"), ("box", "bar_vertical"), ("treemap", "bar_vertical")]
)


def test_tier_of_log_pairs() -> None:
    """Từng cặp trong log rơi đúng tầng."""
    assert type_error_tier("area", "area") == "exact"
    assert type_error_tier("histogram", "bar_vertical") == "equivalent"
    assert type_error_tier("ring", "pie") == "equivalent"
    assert type_error_tier("radar", "rose") == "light"
    assert type_error_tier("bar_vertical", "bar_stacked") == "light"
    assert type_error_tier("combination", "bar_vertical") == "medium"
    for gt, pred in (("area", "bar_stacked"), ("box", "bar_vertical"), ("treemap", "bar_vertical")):
        assert type_error_tier(gt, pred) == "heavy", (gt, pred)


def test_tier_counts_match_report() -> None:
    """Khớp báo cáo p1_metadata_errors.html: 8 tương đương / 5 nhẹ / 1 vừa / 3 nặng; 44/53 đúng lớp routing."""
    counts = tier_counts(_LOG_ERRORS)
    assert counts == {"exact": 0, "equivalent": 8, "light": 5, "medium": 1, "heavy": 3}
    assert 36 + counts["equivalent"] == 44
    assert sum(routing_ok(g, p) for g, p in _LOG_ERRORS) == 8


def test_tier_accepts_free_text_and_unknown() -> None:
    """Tên tự do được chuẩn hóa; loại không có nhóm tool (heatmap, other) mà khác khóa là lỗi nặng."""
    assert type_error_tier("histogram", "biểu đồ cột") == "equivalent"
    assert type_error_tier("heatmap", "bar_vertical") == "heavy"
    assert type_error_tier("bar_vertical", "waterfall") == "heavy"
    assert type_error_tier("bar_vertical", None) == "heavy"


def test_confusion_counts() -> None:
    """Ma trận nhầm lẫn dạng dict lồng."""
    cm = confusion_counts([("a", "a"), ("a", "b"), ("b", "b"), ("a", None)])
    assert cm == {"a": {"None": 1, "a": 1, "b": 1}, "b": {"b": 1}}


def _rows():
    return [
        {"gt_type": "pie", "gt_annot": "annotated", "pred_annot": "annotated"},
        {"gt_type": "pie", "gt_annot": "annotated", "pred_annot": "annotated"},
        {"gt_type": "box", "gt_annot": "unannotated", "pred_annot": "annotated"},
        {"gt_type": "box", "gt_annot": "unannotated", "pred_annot": "unannotated"},
        {"gt_type": "heatmap", "gt_annot": "annotated", "pred_annot": "unannotated"},
        {"gt_type": "heatmap", "gt_annot": "?", "pred_annot": "annotated"},  # không có nhãn gốc: bỏ qua
    ]


def test_binary_prf_and_summary() -> None:
    """Precision/recall/F1 và baseline đa số."""
    rows = _rows()[:5]
    p = binary_prf(rows, "annotated")
    assert p["support"] == 3 and abs(p["precision"] - 2 / 3) < 1e-9 and abs(p["recall"] - 2 / 3) < 1e-9
    s = annotation_summary(_rows())
    assert s["n"] == 5 and abs(s["accuracy"] - 3 / 5) < 1e-9
    assert abs(s["majority_baseline"] - 3 / 5) < 1e-9
    assert abs(s["macro_f1"] - (s["annotated"]["f1"] + s["unannotated"]["f1"]) / 2) < 1e-9
    assert binary_prf([], "annotated")["f1"] == 0.0


def test_annotation_errors_by_type() -> None:
    """Lỗi theo loại, tách hướng sai, sắp theo số lỗi giảm dần."""
    out = annotation_errors_by_type(_rows())
    assert out["box"] == {"n": 2, "wrong": 1, "false_annotated": 1, "false_unannotated": 0}
    assert out["heatmap"] == {"n": 1, "wrong": 1, "false_annotated": 0, "false_unannotated": 1}
    assert out["pie"]["wrong"] == 0
    assert list(out)[-1] == "pie"
