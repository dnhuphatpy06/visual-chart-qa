"""Độ đo chính: Accuracy với sai số tương đối 5% cho đáp án số và so khớp chuỗi cho đáp án chữ
(paper mục 4.3), cùng các phân rã phục vụ phân tích định lượng.

Quy tắc so số (theo N.3.1, không cần LLM): đúng nếu MỘT trong các cách so sau nằm trong ngưỡng:
1. phần số gốc vs phần số gốc (cùng đơn vị, hoặc chỉ một bên có đơn vị: "16M" vs "16");
2. giá trị đã quy đổi vs giá trị đã quy đổi ("21K" vs "21000");
3. phần trăm vs tỉ lệ ("40%" vs "0.4").
Nếu dự đoán là cả câu và đáp án đúng là số: lấy số CUỐI CÙNG trong câu (đánh dấu `extracted`).

Phân rã: theo `source`, `chart_type`, `chart_family`, `route`, `termination`, `question_type`,
`is_annotated`, `lang`, loại đáp án (numeric/text) + quét nhiều ngưỡng sai số + danh sách lỗi.

Usage:
    from src.evaluation.metrics import is_answer_correct, evaluate_predictions
    is_answer_correct("4.3", "4.2")                 # (True, "numeric")
    summary = evaluate_predictions(records)         # records: dòng predictions.jsonl
    print(summary["overall_accuracy"], summary["by_chart_type"])
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from src.evaluation.normalizer import ParsedNumber, extract_numbers, normalize_text, parse_number, strip_accents

DEFAULT_GROUP_FIELDS = ("source", "chart_type", "chart_family", "route", "termination", "question_type", "is_annotated", "lang")


def _within(a: float, b: float, tol: float) -> bool:
    """So hai số với sai số tương đối `tol` (so với b là đáp án đúng).

    Args:
        a: Dự đoán.
        b: Đáp án đúng.
        tol: Sai số tương đối.

    Returns:
        True nếu trong ngưỡng.
    """
    if b == 0:
        return abs(a) <= tol
    return abs(a - b) / abs(b) <= tol


def numbers_match(pred: ParsedNumber, gt: ParsedNumber, tol: float) -> bool:
    """So hai số theo các quy tắc N.3.1.

    Args:
        pred: Số dự đoán.
        gt: Số đáp án.
        tol: Sai số tương đối.

    Returns:
        True nếu khớp.
    """
    if _within(pred.base, gt.base, tol) or _within(pred.value, gt.value, tol):
        return True
    if pred.percent != gt.percent:
        if pred.percent and _within(pred.value / 100.0, gt.value, tol):
            return True
        if gt.percent and _within(pred.value * 100.0, gt.value, tol):
            return True
    return False


def is_answer_correct(
    prediction: str | None,
    ground_truth: str | None,
    relative_tolerance: float = 0.05,
    enable_vi_en_mapping: bool = True,
    extract_from_sentence: bool = True,
    lang: str | None = None,
    intent: str | None = None,
) -> tuple[bool, str]:
    """Kiểm tra đúng/sai một dự đoán.

    Args:
        prediction: Dự đoán.
        ground_truth: Đáp án đúng.
        relative_tolerance: Sai số tương đối cho số.
        enable_vi_en_mapping: Ánh xạ Việt-Anh khi so chữ.
        extract_from_sentence: Cho phép lấy số cuối trong câu dự đoán dài.
        lang: "vi" dùng bộ chấm ViChartX (`vichartx.py`).
        intent: Ý định câu hỏi (chỉ bộ chấm "vi"): `count`/`extremum_rank` phải chính xác, còn lại theo sai số.

    Returns:
        (đúng?, loại so sánh: "numeric" | "numeric_extracted" | "text").
    """
    if lang == "vi":
        # ViChartX: dấu phân cách kiểu Việt, nhãn kèm đơn vị, quy đổi đơn vị, câu đếm/xếp hạng chấm chính xác
        from .vichartx import score_vi

        return score_vi(prediction, ground_truth, relative_tolerance, extract_from_sentence, intent)
    gt = parse_number(ground_truth)
    if gt is not None:
        pred = parse_number(prediction)
        if pred is not None:
            return numbers_match(pred, gt, relative_tolerance), "numeric"
        if extract_from_sentence:
            nums = extract_numbers(prediction)
            if nums:
                return numbers_match(nums[-1], gt, relative_tolerance), "numeric_extracted"
        return False, "numeric"
    gt_norm = normalize_text(ground_truth, enable_vi_en_mapping)
    pred_norm = normalize_text(prediction, enable_vi_en_mapping)
    if pred_norm == gt_norm:
        return True, "text"
    # So khớp bỏ dấu (VI) và bỏ khoảng trắng/dấu câu nội bộ
    squash = lambda t: "".join(ch for ch in strip_accents(t) if ch.isalnum())  # noqa: E731
    return (bool(gt_norm) and squash(pred_norm) == squash(gt_norm)), "text"


def is_answer_contained(prediction: str | None, ground_truth: str | None) -> bool:
    """Độ đo phụ (lỏng): đáp án chữ nằm trong dự đoán (hữu ích với đáp án dài của ChartX).

    Args:
        prediction: Dự đoán.
        ground_truth: Đáp án đúng.

    Returns:
        True nếu chứa.
    """
    gt = normalize_text(ground_truth)
    pred = normalize_text(prediction)
    return bool(gt) and (gt in pred or (len(pred) >= 3 and pred in gt))


def _acc(flags: list[bool]) -> float:
    """Accuracy (%) của danh sách cờ đúng/sai.

    Args:
        flags: Danh sách bool.

    Returns:
        Phần trăm (2 chữ số).
    """
    return round(100.0 * sum(flags) / len(flags), 2) if flags else 0.0


def _score_record(rec: dict[str, Any], tol: float, enable_vi_en_mapping: bool = True) -> tuple[bool, str]:
    """Chấm một dòng predictions (ý định câu hỏi lấy từ hậu tố `sample_id`).

    Args:
        rec: Dòng predictions.
        tol: Sai số tương đối.
        enable_vi_en_mapping: Ánh xạ Việt-Anh.

    Returns:
        (đúng?, loại so sánh).
    """
    from .vichartx import question_intent

    return is_answer_correct(rec.get("prediction"), rec.get("label"), tol, enable_vi_en_mapping,
                             lang=rec.get("lang"), intent=question_intent(rec.get("sample_id")))


def score_records(records: list[dict[str, Any]], relative_tolerance: float = 0.05, enable_vi_en_mapping: bool = True) -> list[dict[str, Any]]:
    """Chấm từng dòng, trả về danh sách {sample_id, correct, answer_type, contained}.

    Args:
        records: Dòng predictions.
        relative_tolerance: Sai số tương đối.
        enable_vi_en_mapping: Ánh xạ Việt-Anh.

    Returns:
        Danh sách kết quả từng mẫu (cùng thứ tự).
    """
    out = []
    for rec in records:
        ok, atype = _score_record(rec, relative_tolerance, enable_vi_en_mapping)
        out.append({
            "sample_id": rec.get("sample_id"),
            "correct": ok,
            "answer_type": atype,
            "contained": ok or is_answer_contained(rec.get("prediction"), rec.get("label")),
        })
    return out


def evaluate_predictions(
    records: list[dict[str, Any]],
    relative_tolerance: float = 0.05,
    multi_tolerances: list[float] | None = None,
    enable_vi_en_mapping: bool = True,
    group_fields: tuple[str, ...] = DEFAULT_GROUP_FIELDS,
    max_errors: int = 100,
) -> dict[str, Any]:
    """Tính Accuracy tổng thể và các phân rã.

    Args:
        records: Dòng predictions.jsonl (cần `prediction`, `label`; các trường nhóm nếu có).
        relative_tolerance: Sai số tương đối chính (paper: 5%).
        multi_tolerances: Danh sách ngưỡng để quét (vd [0.01, 0.05, 0.1]).
        enable_vi_en_mapping: Ánh xạ Việt-Anh.
        group_fields: Các trường dùng phân rã.
        max_errors: Số lỗi tối đa liệt kê.

    Returns:
        Dict tổng hợp: total, correct, overall_accuracy, contains_accuracy, by_answer_type,
        by_<field>, multi_tolerance_accuracy, llm_accuracy (nếu có), per_sample, sample_errors.
    """
    if not records:
        return {"total": 0, "overall_accuracy": 0.0}
    scored = score_records(records, relative_tolerance, enable_vi_en_mapping)
    groups: dict[str, dict[str, list[bool]]] = {f: defaultdict(list) for f in group_fields}
    by_answer_type: dict[str, list[bool]] = defaultdict(list)
    errors: list[dict[str, Any]] = []
    for rec, sc in zip(records, scored):
        ok = sc["correct"]
        by_answer_type[sc["answer_type"]].append(ok)
        for f in group_fields:
            if f in rec:
                groups[f][str(rec.get(f))].append(ok)
        if not ok and len(errors) < max_errors:
            errors.append({k: rec.get(k) for k in ("sample_id", "source", "chart_type", "route", "termination", "query", "label", "prediction")})

    flags = [s["correct"] for s in scored]
    summary: dict[str, Any] = {
        "total": len(records),
        "correct": sum(flags),
        "overall_accuracy": _acc(flags),
        "contains_accuracy": _acc([s["contained"] for s in scored]),
        "tolerance": relative_tolerance,
        "n_errors_system": sum(1 for r in records if r.get("error")),
        "by_answer_type": {k: {"n": len(v), "acc": _acc(v)} for k, v in sorted(by_answer_type.items())},
    }
    for f, grp in groups.items():
        if grp:
            summary[f"by_{f}"] = {k: {"n": len(v), "acc": _acc(v)} for k, v in sorted(grp.items())}
    if multi_tolerances:
        summary["multi_tolerance_accuracy"] = {
            f"{tol * 100:g}%": _acc([_score_record(r, tol, enable_vi_en_mapping)[0] for r in records])
            for tol in multi_tolerances
        }
    if any("llm_correct" in r for r in records):
        llm_flags = [bool(r.get("llm_correct")) for r in records if "llm_correct" in r]
        summary["llm_accuracy"] = {"n": len(llm_flags), "acc": _acc(llm_flags)}
    summary["per_sample"] = scored
    summary["sample_errors"] = errors
    return summary
