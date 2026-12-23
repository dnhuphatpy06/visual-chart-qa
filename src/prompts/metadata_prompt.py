"""Prompt trích xuất Chart Metadata (Appendix N.1.3) và phân loại câu hỏi numeric/qualitative.

- `METADATA_EXTRACTION_PROMPT_EN` bám nguyên văn N.1.3; khóa JSON viết snake_case vì ICL/executor đọc
  các khóa này (`metadata["y_axis_tickers"]`...).
- `METADATA_EXTRACTION_PROMPT_VI` là bản tiếng Việt cùng bộ khóa.
- `build_metadata_prompt(lang, with_vocabulary)`: có thể nối thêm danh sách tên loại biểu đồ chuẩn
  (src/prompts/chart_types.py) để model nhỏ trả `chart_type` dễ chuẩn hóa hơn — đây là phần BỔ SUNG
  của đồ án (paper không có), bật/tắt bằng tham số.
- `QUESTION_TYPE_PROMPT_TEMPLATE_*`: paper có khái niệm numeric/qualitative trong Smart Routing nhưng
  KHÔNG in prompt; cả hai bản là prompt của đồ án.
- `METADATA_DEFAULTS`: giá trị mặc định khi model bỏ sót khóa.

Usage:
    from src.prompts.metadata_prompt import build_metadata_prompt, QUESTION_TYPE_PROMPT_TEMPLATE_EN
    print(build_metadata_prompt("en", with_vocabulary=True))
    print(QUESTION_TYPE_PROMPT_TEMPLATE_EN.format(query="What is the value of A in 2020?"))
"""

from __future__ import annotations

from typing import Any

from src.prompts.chart_types import chart_type_vocabulary

METADATA_EXTRACTION_PROMPT_EN = """Instruction:
You are a vision-language model tasked with analyzing a data visualization chart image.
Extract and return the following information as a JSON dictionary using the exact keys specified below.

- "chart_type": e.g., pie chart, multi-ring pie chart, bar chart, line chart, box plot, etc.
- "title": Exact chart title as shown.
- "legend": List or dictionary of all legend entries.
- "highlevel_legend_categories" and "finegrained_legend_subcategories": If the chart shows category hierarchy, list both, even if names overlap.
- "legend_embedded": true if legend is within the chart; false if outside.
- "x_axis_label", "y_axis_label", "right_y_axis_label", "color_bar_label": Axis labels (strings). May be empty.
- "x_axis_tickers", "y_axis_tickers", "right_y_axis_tickers", "color_bar_tickers", "radial_axis_tickers": Tick values (List). May be empty.
- "annotation_type": Either "annotated" or "unannotated".
  - "annotated" - if numeric values are written directly in the chart.
  - "unannotated" - if such values are not shown in the chart.
- "visual_description": Concise summary of the chart's visual structure.
Only output the JSON object.
"""

METADATA_EXTRACTION_PROMPT_VI = """Hướng dẫn:
Bạn là mô hình ngôn ngữ thị giác có nhiệm vụ phân tích ảnh biểu đồ dữ liệu.
Hãy trích xuất và trả về các thông tin sau dưới dạng MỘT đối tượng JSON với đúng các khóa dưới đây.

- "chart_type": loại biểu đồ, vd biểu đồ tròn, biểu đồ tròn nhiều vòng, biểu đồ cột, biểu đồ đường, biểu đồ hộp...
- "title": tiêu đề chính xác như hiển thị (giữ nguyên ngôn ngữ trên ảnh).
- "legend": danh sách hoặc dict mọi mục chú giải (giữ nguyên chữ trên ảnh).
- "highlevel_legend_categories" và "finegrained_legend_subcategories": nếu chú giải có phân cấp, liệt kê cả hai cấp.
- "legend_embedded": true nếu chú giải nằm trong vùng đồ thị; false nếu nằm ngoài.
- "x_axis_label", "y_axis_label", "right_y_axis_label", "color_bar_label": tên các trục (chuỗi, có thể rỗng).
- "x_axis_tickers", "y_axis_tickers", "right_y_axis_tickers", "color_bar_tickers", "radial_axis_tickers": các mốc trên trục (danh sách, có thể rỗng).
- "annotation_type": "annotated" hoặc "unannotated".
  - "annotated": giá trị số được in trực tiếp trên biểu đồ.
  - "unannotated": không in giá trị số.
- "visual_description": tóm tắt ngắn gọn cấu trúc trực quan của biểu đồ.
Chỉ xuất đối tượng JSON.
"""

CHART_TYPE_ONLY_PROMPT_EN = """Look at the chart image and identify its chart type.
Return only a JSON object with a single key: {"chart_type": "<chart type>"}.
"""

CHART_TYPE_ONLY_PROMPT_VI = """Hãy nhìn ảnh biểu đồ và xác định loại biểu đồ.
Chỉ trả về một đối tượng JSON với đúng một khóa: {"chart_type": "<loại biểu đồ>"}.
"""

_VOCAB_HINT_EN = 'For "chart_type", prefer one of: {vocab}.'
_VOCAB_HINT_VI = 'Với "chart_type", ưu tiên dùng một trong các tên: {vocab}.'

METADATA_DEFAULTS: dict[str, Any] = {
    "chart_type": "",
    "title": "",
    "legend": [],
    "highlevel_legend_categories": [],
    "finegrained_legend_subcategories": [],
    "legend_embedded": False,
    "x_axis_label": "",
    "y_axis_label": "",
    "right_y_axis_label": "",
    "color_bar_label": "",
    "x_axis_tickers": [],
    "y_axis_tickers": [],
    "right_y_axis_tickers": [],
    "color_bar_tickers": [],
    "radial_axis_tickers": [],
    "annotation_type": "unannotated",
    "visual_description": "",
}

QUESTION_TYPE_PROMPT_TEMPLATE_VI = """Phân loại câu hỏi sau về biểu đồ thành một trong hai loại:
- "numeric": câu hỏi yêu cầu một con số cụ thể, đo giá trị, đếm chính xác hoặc tính toán số học.
- "qualitative": câu hỏi định tính hoặc nhận diện tổng thể không cần con số chính xác, vd chọn đối tượng cao nhất/thấp nhất, màu sắc, xu hướng chung, tiêu đề.

Câu hỏi: {query}
Chỉ trả về JSON: {{"question_type": "numeric" hoặc "qualitative"}}
"""

QUESTION_TYPE_PROMPT_TEMPLATE_EN = """Classify the following question about a chart into one of two types:
- "numeric": The question asks for a specific number, a measured value, an exact count, or an arithmetic computation.
- "qualitative": The question is qualitative or about overall recognition and does not need an exact number, for example picking the highest or lowest item, a color, the general trend, or the title.

Question: {query}
Return only JSON: {{"question_type": "numeric" or "qualitative"}}
"""


def build_metadata_prompt(lang: str = "en", with_vocabulary: bool = True) -> str:
    """Dựng prompt trích metadata.

    Args:
        lang: "en" | "vi".
        with_vocabulary: Nối thêm danh sách tên loại biểu đồ chuẩn (bổ sung của đồ án).

    Returns:
        Prompt hoàn chỉnh.
    """
    base = METADATA_EXTRACTION_PROMPT_VI if lang == "vi" else METADATA_EXTRACTION_PROMPT_EN
    if not with_vocabulary:
        return base
    hint = (_VOCAB_HINT_VI if lang == "vi" else _VOCAB_HINT_EN).format(vocab=chart_type_vocabulary(lang))
    return base.rstrip() + "\n" + hint + "\n"


def build_chart_type_prompt(lang: str = "en", with_vocabulary: bool = True) -> str:
    """Dựng prompt chỉ hỏi `chart_type` (dùng khi JSON metadata thiếu trường này).

    Args:
        lang: "en" | "vi".
        with_vocabulary: Nối danh sách tên loại biểu đồ chuẩn (như prompt metadata).

    Returns:
        Prompt hoàn chỉnh.
    """
    base = CHART_TYPE_ONLY_PROMPT_VI if lang == "vi" else CHART_TYPE_ONLY_PROMPT_EN
    if not with_vocabulary:
        return base
    hint = (_VOCAB_HINT_VI if lang == "vi" else _VOCAB_HINT_EN).format(vocab=chart_type_vocabulary(lang))
    return base.rstrip() + "\n" + hint + "\n"
