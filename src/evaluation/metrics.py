"""Đánh giá Relaxed Accuracy (sai số tương đối 5%) và Exact Match theo chuẩn Chart VQA."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from src.evaluation.normalizer import normalize_text, parse_numeric


def is_answer_correct(
    prediction: str,
    ground_truth: str,
    relative_tolerance: float = 0.05,
    enable_vi_en_mapping: bool = True,
) -> tuple[bool, str]:
    """Kiểm tra đúng/sai hai bước: so sánh số học với ngưỡng sai số tương đối, hoặc so khớp chuỗi."""
    gt_num = parse_numeric(ground_truth)
    pred_num = parse_numeric(prediction)

    if gt_num is not None and pred_num is not None:
        if gt_num == 0:
            return abs(pred_num) <= relative_tolerance, "numeric"
        rel_err = abs(pred_num - gt_num) / abs(gt_num)
        return rel_err <= relative_tolerance, "numeric"

    gt_norm = normalize_text(ground_truth, enable_vi_en_mapping=enable_vi_en_mapping)
    pred_norm = normalize_text(prediction, enable_vi_en_mapping=enable_vi_en_mapping)
    return pred_norm == gt_norm, "text"


def evaluate_predictions(
    records: list[dict[str, Any]],
    relative_tolerance: float = 0.05,
    multi_tolerances: list[float] | None = None,
    enable_vi_en_mapping: bool = True,
) -> dict[str, Any]:
    """Tính Accuracy tổng thể, phân rã theo nguồn ảnh/luồng chạy và khảo sát đa ngưỡng dung sai."""
    if not records:
        return {"total": 0, "overall_accuracy": 0.0}

    correct_count = 0
    by_source: dict[str, list[bool]] = defaultdict(list)
    by_route: dict[str, list[bool]] = defaultdict(list)
    by_answer_type: dict[str, list[bool]] = defaultdict(list)
    errors: list[dict[str, Any]] = []

    for rec in records:
        ok, atype = is_answer_correct(
            rec.get("prediction", ""),
            rec.get("label", ""),
            relative_tolerance=relative_tolerance,
            enable_vi_en_mapping=enable_vi_en_mapping,
        )
        correct_count += int(ok)
        by_source[rec.get("source", "unknown")].append(ok)
        by_route[rec.get("route", "baseline")].append(ok)
        by_answer_type[atype].append(ok)
        if not ok:
            errors.append(
                {
                    "sample_id": rec.get("sample_id"),
                    "imgname": rec.get("imgname"),
                    "source": rec.get("source"),
                    "route": rec.get("route"),
                    "query": rec.get("query"),
                    "label": rec.get("label"),
                    "prediction": rec.get("prediction"),
                }
            )

    def _acc(flags: list[bool]) -> float:
        return round(100.0 * sum(flags) / len(flags), 2) if flags else 0.0

    summary: dict[str, Any] = {
        "total": len(records),
        "correct": correct_count,
        "overall_accuracy": round(100.0 * correct_count / len(records), 2),
        "tolerance": relative_tolerance,
        "by_answer_type": {k: {"n": len(v), "acc": _acc(v)} for k, v in by_answer_type.items()},
        "by_source": {k: {"n": len(v), "acc": _acc(v)} for k, v in by_source.items()},
        "by_route": {k: {"n": len(v), "acc": _acc(v)} for k, v in by_route.items()},
        "num_errors": len(errors),
        "sample_errors": errors[:50],
    }

    if multi_tolerances:
        sweep = {}
        for tol in multi_tolerances:
            hits = sum(
                int(
                    is_answer_correct(
                        r.get("prediction", ""),
                        r.get("label", ""),
                        relative_tolerance=tol,
                        enable_vi_en_mapping=enable_vi_en_mapping,
                    )[0]
                )
                for r in records
            )
            sweep[f"{tol * 100:.1f}%"] = round(100.0 * hits / len(records), 2)
        summary["multi_tolerance_accuracy"] = sweep

    return summary
