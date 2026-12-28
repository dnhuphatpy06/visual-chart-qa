"""Kiểm tra parser giao thức ReAct / đáp án (ANSWER, TERMINATE, FALLBACK, code, JSON). Không chạy model.

Usage:
    python -m pytest tests/test_parsing.py -q
    python tests/run_tests.py
"""

from __future__ import annotations

from src.prompts.answer_parsing import (detect_fallback, extract_final_answer, extract_python_code, extract_thought,
                                        has_terminate, parse_free_answer, parse_json_object, truncate_after_first_action)


def test_final_answer_patterns() -> None:
    """Nhận các mẫu kết thúc của paper và tiếng Việt; bỏ placeholder."""
    assert extract_final_answer("THOUGHT: done\nANSWER: 4.2\nTERMINATE") == "4.2"
    assert extract_final_answer("Step 1...\nMy final answer is {42}.") == "42"
    assert extract_final_answer("Đáp án: 12") == "12"
    assert extract_final_answer("ANSWER: <your answer> TERMINATE") is None
    assert has_terminate("ANSWER: 1 TERMINATE")


def test_fallback_detection() -> None:
    """FALLBACK được nhận và lý do được trích."""
    assert detect_fallback("THOUGHT: tools fail\nFALLBACK: no bars detected") == "no bars detected"
    assert detect_fallback("ANSWER: 3") is None


def test_code_extraction_and_truncation() -> None:
    """Lấy code từ khối ```python``` và cắt phần model tự bịa sau ACTION đầu tiên."""
    reply = "THOUGHT 0: look\nACTION 0:\n```python\nx = 1\nprint(x)\n```\nOBSERVATION: 1\nANSWER: 1 TERMINATE"
    cut = truncate_after_first_action(reply)
    assert "OBSERVATION" not in cut and "ANSWER" not in cut
    assert extract_python_code(cut).strip() == "x = 1\nprint(x)"
    assert extract_thought(cut).startswith("look")


def test_json_object_parsing() -> None:
    """Đọc JSON lỗi nhẹ (trailing comma, literal Python, bọc trong code block)."""
    assert parse_json_object('```json\n{"a": 1, "b": [1, 2,],}\n```') == {"a": 1, "b": [1, 2]}
    assert parse_json_object("{'a': True, 'b': None}") == {"a": True, "b": None}
    assert parse_json_object("no json") is None


def test_free_answer_parsing() -> None:
    """Đáp án tự do của baseline: bỏ code block, lấy câu kết luận."""
    assert parse_free_answer("Answer: 2016.", "zeroshot") == "2016"
    assert parse_free_answer("```python\nprint(1)\n```\nMy final answer is 40%", "cot") == "40%"


def test_unclosed_code_block() -> None:
    """Khối ```python bị cắt: lấy phần đã viết xong, không biến chữ "python" thành code, không bắt đáp án trong đó."""
    from src.prompts.answer_parsing import extract_final_answer, extract_python_code

    head = "THOUGHT 0: x\n\nACTION 0:\n```python\n"
    assert extract_python_code(head + "a = 1\n# chú thích dài bị cắt # -") == "a = 1\n# chú thích dài bị cắt # -"
    assert extract_python_code(head + "a = 1\nb = get_marker_rgb(legend_image, ") == "a = 1"
    assert extract_python_code(head + "a = 1\nv = 1", drop_last_line=True) == "a = 1"
    assert extract_python_code(head + "# chỉ có chú thích") is None
    assert extract_python_code(head + "foo(") is None
    assert extract_python_code("```python\nprint(1)\n```\ntiếp: ```python\nfoo(") == "print(1)"
    assert extract_final_answer(head + "x = 1\n# ANSWER: 9\nfoo(") is None
    assert extract_final_answer("ANSWER: 5\n```") == "5"


def test_fallback_after_answer_prefix() -> None:
    """"ANSWER: FALLBACK: ..." là yêu cầu fallback, không phải đáp án; câu chỉ nhắc chữ fallback thì không."""
    from src.prompts.answer_parsing import detect_fallback

    for head in ("", "ANSWER: ", "Final Answer: ", "**ANSWER:** ", "Đáp án: "):
        assert detect_fallback(f"THOUGHT: x\n{head}FALLBACK: tool sai dải.\nTERMINATE") == "tool sai dải.", head
    assert detect_fallback("THOUGHT: không cần FALLBACK: kết quả ổn\nANSWER: 3") is None
