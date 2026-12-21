"""Prompt cho các baseline trả lời trực tiếp: Zero-shot (N.2.1), Chain-of-Thought (N.2.2), Tabular QA (N.2.4)
và mẫu truyền thẳng câu hỏi cho model chart-specific (ChartInstruct/ChartGemma).

- Bản EN lấy nguyên văn Appendix N.2.1/N.2.2; CoT yêu cầu định dạng `My final answer is ...`.
- Bản VI tự soạn, cùng ý nghĩa, dùng định dạng `ANSWER: ...` để parser tách đáp án.
- `BASELINE_CHART_SPECIFIC`: model chart-specific được huấn luyện với câu hỏi trần, nên chỉ truyền
  `{query}`; khuôn dạng riêng của từng model (vd "<image>\\n Question: ... Answer:") nằm ở
  `prompt_template` trong configs/models.yaml.
- `TABULAR_QA_EN`: dùng khi một baseline xuất bảng dữ liệu thay vì đáp án (N.2.4) — để mở rộng.

Usage:
    from src.prompts.baseline_prompt import get_baseline_prompt
    prompt = get_baseline_prompt("cot", "en").format(query="What is the value of A in 2020?")
"""

from __future__ import annotations

BASELINE_ZEROSHOT_VI = """Bạn là chuyên gia phân tích biểu đồ dữ liệu.
Hãy quan sát kỹ ảnh biểu đồ và trả lời câu hỏi sau một cách chính xác và ngắn gọn nhất (một từ hoặc cụm từ ngắn).
- Nếu đáp án là con số, chỉ ghi giá trị số.
- Nếu câu hỏi hỏi tên hạng mục, quốc gia hoặc thực thể có trên biểu đồ, giữ nguyên tên hiển thị.

Câu hỏi: {query}
Định dạng trả lời bắt buộc ở dòng cuối:
ANSWER: <câu trả lời ngắn gọn>
"""

BASELINE_COT_VI = """Bạn là chuyên gia phân tích dữ liệu giàu kinh nghiệm đọc biểu đồ.
Hãy phân tích ảnh biểu đồ theo từng bước:
1. Xác định loại biểu đồ, tiêu đề, chú giải và thang đo các trục.
2. Xác định chính xác phần tử dữ liệu liên quan đến câu hỏi.
3. Đọc giá trị hoặc tính toán từng bước rõ ràng.
4. Kết luận ở dòng cuối cùng theo đúng định dạng:
ANSWER: <câu trả lời ngắn gọn>

Câu hỏi: {query}
"""

BASELINE_ZEROSHOT_EN = """You are a data analyst skilled at analyzing chart data.
Carefully examine the chart and answer the User's question with a single word or short phrase.

Question: {query}
"""

BASELINE_COT_EN = """You are a data analyst skilled at analyzing chart data.
Analyze the user's chart, carefully examine it, think step by step, and answer the user's question.
Provide your final answer in the exact format: `My final answer is {{answer here}}'.

Question: {query}
"""

BASELINE_CHART_SPECIFIC = "{query}"

TABULAR_QA_EN = """Given the data table and the user's question, use the table to determine and provide the answer in a single word or short phrase.

<extracted_table> {table}
<user_question> {query}
"""

_BASELINES = {
    ("zeroshot", "en"): BASELINE_ZEROSHOT_EN,
    ("zeroshot", "vi"): BASELINE_ZEROSHOT_VI,
    ("cot", "en"): BASELINE_COT_EN,
    ("cot", "vi"): BASELINE_COT_VI,
    ("chart_specific", "en"): BASELINE_CHART_SPECIFIC,
    ("chart_specific", "vi"): BASELINE_CHART_SPECIFIC,
}


def get_baseline_prompt(style: str, lang: str = "en") -> str:
    """Lấy mẫu prompt baseline (chứa "{query}").

    Args:
        style: "zeroshot" | "cot" | "chart_specific".
        lang: "en" | "vi".

    Returns:
        Mẫu prompt.

    Raises:
        ValueError: Nếu style/lang không hỗ trợ.
    """
    try:
        return _BASELINES[(style, lang)]
    except KeyError:
        raise ValueError(f"Không có prompt baseline cho style={style!r}, lang={lang!r}.") from None
