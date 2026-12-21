"""Kiểm tra chuẩn hóa đáp án và chấm điểm (Relaxed Accuracy 5%, Việt–Anh, đơn vị, phần trăm). Không chạy model.

Usage:
    python -m pytest tests/test_evaluation.py -q
    python tests/run_tests.py
"""

from __future__ import annotations

from src.evaluation.comparison import bootstrap_ci, compare_systems, mcnemar_exact
from src.evaluation.metrics import evaluate_predictions, is_answer_correct
from src.evaluation.normalizer import extract_numbers, normalize_text, parse_numeric


def test_parse_numeric_formats() -> None:
    """Đọc số theo nhiều định dạng (dấu phân cách EN/VI, hậu tố K/M, phần trăm, chữ số bằng chữ)."""
    assert parse_numeric("3,5") == 3.5
    assert parse_numeric("1.234,5") == 1234.5
    assert parse_numeric("1,234.5") == 1234.5
    assert parse_numeric("12K") == 12000.0
    assert parse_numeric("abc") is None


def test_extract_numbers_keeps_percent() -> None:
    """Trích số từ câu vẫn giữ dấu %."""
    nums = extract_numbers("The share is 42% in 2020")
    assert nums[0].percent and nums[0].base == 42.0 and not nums[1].percent


def test_relaxed_accuracy() -> None:
    """Sai số tương đối 5%, phần trăm ↔ tỉ lệ, triệu ↔ số đầy đủ, chữ không phân biệt hoa thường."""
    assert is_answer_correct("4.1", "4.2")[0]
    assert not is_answer_correct("3.5", "4.2")[0]
    assert is_answer_correct("Answer is 42%", "0.42")[0]
    assert is_answer_correct("1.2 million", "1,200,000")[0]
    assert is_answer_correct("July", "july")[0]
    assert not is_answer_correct("", "12")[0]
    assert not is_answer_correct(None, "12")[0]


def test_vietnamese_text_normalization() -> None:
    """Đáp án tiếng Việt thông dụng được ánh xạ sang tiếng Anh (Tăng == increase)."""
    assert normalize_text("Tăng") == normalize_text("increase")
    assert is_answer_correct("Tăng", "Increase")[0]


def test_evaluate_predictions_breakdown() -> None:
    """Tổng hợp độ đo và phân rã theo nhóm."""
    recs = [
        {"sample_id": "a", "prediction": "10", "label": "10", "chart_type": "bar_vertical", "route": "agent_loop"},
        {"sample_id": "b", "prediction": "5", "label": "10", "chart_type": "pie", "route": "direct_mllm"},
    ]
    s = evaluate_predictions(recs, 0.05)
    assert s["total"] == 2 and s["overall_accuracy"] == 50.0
    assert s["by_chart_type"]["bar_vertical"]["acc"] == 100.0


def test_comparison_statistics() -> None:
    """Bootstrap CI và McNemar chạy đúng trên dữ liệu nhỏ."""
    lo, hi = bootstrap_ci([True, False, True, True], n_boot=200)
    assert 0 <= lo <= hi <= 100
    assert mcnemar_exact([True] * 5, [False] * 5)["p_value"] < 0.1
    rows_a = [{"sample_id": str(i), "prediction": "1", "label": "1", "chart_type": "x"} for i in range(4)]
    rows_b = [{"sample_id": str(i), "prediction": "2", "label": "1", "chart_type": "x"} for i in range(4)]
    res = compare_systems({"A": rows_a, "B": rows_b}, n_boot=100)
    assert res["common_n"] == 4 and res["overall"][0]["acc"] == 100.0
