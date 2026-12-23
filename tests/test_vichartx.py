"""Chuẩn hóa đáp án ViChartX: dấu phân cách kiểu Việt, nhãn kèm đơn vị (tỷ đồng, điểm %, lần...). Không chạy model."""

from src.evaluation.metrics import evaluate_predictions, is_answer_correct


def test_vi_units():
    for pred, label, expected in [
        ("8160 tỷ VND", "8.160 tỷ đồng", True),
        ("1.000 tỷ đồng", "1 nghìn tỷ đồng", True),
        ("1 tỷ đồng", "1 nghìn tỷ đồng", False),
        ("2 triệu USD", "2 tỷ USD", False),
        ("2 tỷ VND", "2 tỷ USD", False),
        ("5%", "5 điểm %", False),
        ("5 điểm phần trăm", "4,957 điểm %", True),
        ("4957", "4,957 điểm %", False),
        ("0.449", "44,9%", True),
        ("2.06 lần", "2,06x", True),
        ("-5550", "-5.550", True),
        ("1346.07", "1.346,07 điểm", True),
        ("2023", "2024", False),
        ("27/03/2024", "26/03/2024", False),
        ("Kết quả là 20 tỷ đồng.", "20 triệu đồng", False),
        ("Kết quả là 20 tỷ đồng.", "20 tỷ đồng", True),
    ]:
        assert is_answer_correct(pred, label, lang="vi")[0] == expected, (pred, label)
    assert evaluate_predictions([dict(sample_id="a", lang="vi", prediction="5%", label="5 điểm %")])["overall_accuracy"] == 0
