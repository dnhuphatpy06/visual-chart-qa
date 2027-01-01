"""Chuẩn hóa + chấm đáp án ViChartX: dấu phân cách kiểu Việt, quy đổi đơn vị, count/extremum_rank chính xác,
các câu hỏi giá trị trong sai số 5%. Không chạy model."""

from src.evaluation.metrics import evaluate_predictions, is_answer_correct
from src.evaluation.vichartx import question_intent


def _check(cases):
    for pred, label, intent, expected in cases:
        got = is_answer_correct(pred, label, 0.05, lang="vi", intent=intent)[0]
        assert got == expected, (pred, label, intent, got)


def test_question_intent():
    assert question_intent("vichartx_a__f01_co_so_lieu_compare_diff") == "compare_diff"
    assert question_intent("vichartx_a__f01_khong_so_lieu_extremum_rank") == "extremum_rank"
    assert question_intent("vichartx_a__f01") is None


def test_vi_units_conversion():
    _check([
        ("8160 tỷ VND", "8.160 tỷ đồng", "lookup", True),
        ("1.000 tỷ đồng", "1 nghìn tỷ đồng", "lookup", True),
        ("1000 tỷ đồng", "1 nghìn tỷ đồng", "lookup", True),
        ("1 tỷ đồng", "1 nghìn tỷ đồng", "lookup", False),
        ("2 triệu USD", "2 tỷ USD", "lookup", False),
        ("2 tỷ VND", "2 tỷ USD", "lookup", False),  # khác loại tiền: không quy đổi được
        ("5%", "5 điểm %", "compare_diff", True),  # % ≡ điểm %
        ("5 điểm phần trăm", "4,957 điểm %", "compare_diff", True),
        ("4957", "4,957 điểm %", "compare_diff", False),  # 4,957 là số thập phân kiểu Việt
        ("0.449", "44,9%", "lookup", True),  # tỉ lệ ↔ phần trăm
        ("2.06 lần", "2,06x", "lookup", True),
        ("-5550", "-5.550", "lookup", True),
        ("1346.07", "1.346,07 điểm", "lookup", True),
        ("21 nghìn thí sinh", "21.312 thí sinh", "aggregate", True),
        ("2,5 triệu", "2.500.000 đồng", "lookup", True),
        ("33 USD", "33 USD/ngày", "lookup", True),
        ("Kết quả là 20 tỷ đồng.", "20 triệu đồng", "lookup", False),
        ("Kết quả là 20 tỷ đồng.", "20 tỷ đồng", "lookup", True),
        ("khoảng 13.741 phần trăm tổng số thí sinh", "13,89%", "proportion", True),
        ("10 người", "10%", "lookup", False),
        ("5 tỷ đồng", "5 cửa hàng", "lookup", False),
    ])


def test_vi_value_questions_use_tolerance():
    _check([
        ("10,4", "10", "lookup", True),
        ("10,6", "10", "lookup", False),
        ("-10.9%", "-10,9 điểm %", "compare_diff", True),
        ("10,9%", "-10,9 điểm %", "compare_diff", False),  # sai dấu
        ("8.66", "8,66x", "lookup", True),
        ("16.65x", "8,66x", "lookup", False),
        ("RoBERTa", "RoBERTa", "compare_diff", True),
        ("BERT", "RoBERTa", "compare_diff", False),
    ])


def test_vi_count_and_rank_are_exact():
    _check([
        ("3", "3", "count", True),
        ("3 nước", "3", "count", True),
        ("ba", "3", "count", True),
        ("4", "3", "count", False),  # lệch 33%: không có sai số cho câu đếm
        ("3,1", "3", "count", False),
        ("0.449", "44,9%", "extremum_rank", False),  # không áp quy đổi tỉ lệ cho câu xếp hạng
        ("2022", "2021", "extremum_rank", False),  # năm lệch 0,05% vẫn sai
        ("năm 2021", "2021", "extremum_rank", True),
        ("tháng 1 năm 2024", "2021", "extremum_rank", False),
        ("8,5", "8.5", "extremum_rank", True),
        ("8.6", "8.5", "extremum_rank", False),
        ("Việt Nam", "Vietnam", "extremum_rank", True),
        ("Q1 2024", "Q1 24", "extremum_rank", True),
        ("Tháng 3", "Th3", "extremum_rank", True),
        ("Cơ sở hạ tầng", "3. Cơ sở hạ tầng", "extremum_rank", True),
        ("ESE", "Đông Đông Nam (ESE)", "extremum_rank", True),
        ("ENE", "Đông Đông Nam (ESE)", "extremum_rank", False),
        ("27/03/2024", "26/03/2024", "extremum_rank", False),
        ("27/03/2024", "27/03/2024", "extremum_rank", True),
        ("Dịch vụ", "Công nghiệp", "extremum_rank", False),
    ])


def test_vi_empty_prediction_and_evaluate():
    _check([("", "12", "lookup", False), (None, "12", "count", False)])
    rows = [
        dict(sample_id="x_co_so_lieu_compare_diff", lang="vi", prediction="5%", label="5 điểm %"),
        dict(sample_id="y_co_so_lieu_count", lang="vi", prediction="4", label="3"),
    ]
    assert evaluate_predictions(rows)["overall_accuracy"] == 50.0


def test_vi_period_code_answers_year_and_filler_words() -> None:
    """"J-21" trả lời câu hỏi "năm nào"; từ đệm "ở" không làm sai đáp án chữ."""
    from src.evaluation.vichartx import score_vi

    def ok(pred: str, label: str) -> bool:
        return score_vi(pred, label, 0.05, intent="extremum_rank")[0]

    assert ok("J-21", "2021") and ok("T1.21", "2021") and ok("01/2021", "2021")
    assert not ok("J-22", "2021") and not ok("1.21", "2021") and not ok("21", "2021")
    assert ok("Non mall ở Q4.2025", "Non mall Q4.2025")
    assert not ok("Mall ở Q4.2025", "Non mall Q4.2025")
