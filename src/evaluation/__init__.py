"""Đánh giá: chấm theo luật (5% cho số), chấm bằng LLM (N.3), thống kê quỹ đạo, so sánh hệ thống.

Usage:
    from src.evaluation import evaluate_predictions, is_answer_correct, compare_systems, trajectory_summary
"""

from src.evaluation.comparison import compare_systems, comparison_markdown, load_predictions, mcnemar_exact
from src.evaluation.metrics import evaluate_predictions, is_answer_contained, is_answer_correct, score_records
from src.evaluation.normalizer import extract_numbers, normalize_text, parse_number, parse_numeric
from src.evaluation.trajectory_stats import load_traces, trajectory_summary

__all__ = [
    "compare_systems",
    "comparison_markdown",
    "evaluate_predictions",
    "extract_numbers",
    "is_answer_contained",
    "is_answer_correct",
    "load_predictions",
    "load_traces",
    "mcnemar_exact",
    "normalize_text",
    "parse_number",
    "parse_numeric",
    "score_records",
    "trajectory_summary",
]
