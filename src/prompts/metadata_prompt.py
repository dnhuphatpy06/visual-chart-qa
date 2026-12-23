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

# Nhãn loại biểu đồ cho prompt tiếng Việt: (nhãn model ghi, khóa chuẩn trong chart_types.py, dấu hiệu nhận dạng).
# Tên nhãn là tiếng Anh ngắn (không kèm chữ "biểu đồ"); `canonicalize_chart_type` đã nhận các nhãn này
# (tests/test_agent_offline.py kiểm từng nhãn). Prompt metadata và prompt gọi lại chart_type cùng dùng khối này.
CHART_TYPE_LABELS_VI: tuple[tuple[str, str, str], ...] = (
    ("bar", "bar_vertical", "các cột/thanh chữ nhật 2D RỜI NHAU (có khe hở), đứng hoặc ngang, một trục giá trị; cột nhóm đặt nhiều thanh cạnh nhau."),
    ("stacked bar", "bar_stacked", "như bar nhưng mỗi cột chia thành các đoạn màu xếp chồng lên nhau (kể cả chồng 100%)."),
    ("line", "line", "một hay nhiều đường nối các điểm theo trục hoành có thứ tự, KHÔNG tô màu vùng bên dưới."),
    ("area", "area", "đường có TÔ KÍN vùng bên dưới, vùng liền mạch theo trục hoành (có thể xếp chồng nhiều lớp)."),
    ("pie", "pie", "hình tròn đầy chia thành các miếng, KHÔNG có lỗ ở giữa."),
    ("ring", "ring", "vành khuyên (donut), RỖNG ở giữa, có thể nhiều vòng."),
    ("rose", "rose", "hoa hồng (Nightingale): các múi quạt có GÓC BẰNG NHAU lấp từ tâm ra ngoài, mỗi múi có bán kính khác nhau."),
    ("radar", "radar", "mạng nhện: nhiều trục tỏa ra từ một tâm, giá trị trên mỗi trục nối thành ĐA GIÁC (có thể tô màu)."),
    ("3D bar", "bar_3d", "cột vẽ phối cảnh 3D (có chiều sâu/trục z)."),
    ("box", "box", "box plot: hộp có trung vị, râu và điểm ngoại lai."),
    ("bubble", "bubble", "phân tán, mỗi điểm là hình tròn có kích thước thay đổi."),
    ("candlestick", "candlestick", "nến tài chính (thân nến + bấc: mở/cao/thấp/đóng) theo trục thời gian."),
    ("funnel", "funnel", "phễu, các khối ngang xếp chồng theo chiều dọc, căn giữa và thu hẹp dần."),
    ("heatmap", "heatmap", "lưới ô vuông tô màu theo giá trị, hai trục đều là hạng mục, thường có số trong ô và thanh thang màu; KHÔNG có cột hay đường."),
    ("histogram", "histogram", "các cột LIỀN SÁT, không khe hở, trục hoành ghi các khoảng giá trị liên tục (vd 0-10, 10-20); phân phối tần suất."),
    ("multi-axes", "combination", "nhiều chuỗi (thường cột + đường) với từ hai trục tung có thang số khác nhau trở lên."),
    ("treemap", "treemap", "các hình chữ nhật lồng nhau lát kín khung, diện tích tỷ lệ giá trị, KHÔNG có trục tọa độ."),
)
CHART_TYPE_OTHER_LABEL_VI = "other"

CHART_TYPE_CONFUSIONS_VI: tuple[str, ...] = (
    "area và stacked bar: biên trên của mỗi lớp area là đường gấp khúc/lượn nối các mốc liên tiếp trên trục hoành, vùng tô liền mạch, không khe hở; stacked bar là các khối chữ nhật tách nhau bởi khe hở.",
    "area và line: có tô vùng bên dưới đường thì là area. Chỉ có dải/ô màu đánh dấu giai đoạn (không phải vùng dưới đường) thì vẫn là line.",
    "radar và rose: radar nối giá trị trên các trục thành đa giác (đường, có thể tô); rose là các múi quạt rời nhau có bán kính khác nhau.",
    "bar và histogram: cột liền sát, trục hoành ghi khoảng liên tục thì là histogram; cột có khe hở, hạng mục rời rạc thì là bar.",
    "bar và 3D bar: có phối cảnh 3D thì là 3D bar.",
    "line, bar và multi-axes: nếu ảnh có CẢ cột lẫn đường thì không phải line; một trục tung thì là bar, chỉ ghi multi-axes khi thấy trục tung thứ hai có thang số riêng. Chỉ khi toàn đường thì mới là line (nhiều đường trên cùng một trục vẫn là line).",
    "bar và funnel: thanh ngang xếp giảm dần, các thanh chạm trục trái thì là bar; các khối căn giữa và thu hẹp dần thì là funnel.",
    "bar và heatmap: heatmap là LƯỚI ô tô màu theo giá trị (hai trục là hạng mục), không phải các cột.",
    "bar và treemap: treemap không có trục tọa độ, các ô chữ nhật nhiều cỡ lát kín khung; có trục tọa độ thì không phải treemap.",
    "pie và ring: có lỗ ở giữa thì là ring.",
    "pie và rose: các múi có góc bằng nhau, chỉ bán kính khác nhau thì là rose.",
    "box và candlestick: nhiều kỳ liên tiếp theo trục thời gian, mỗi kỳ có thân + bấc thì là candlestick; vài hộp theo nhóm có trung vị thì là box.",
)


def render_chart_type_guide_vi() -> str:
    """Khối hướng dẫn nhãn loại biểu đồ (tiếng Việt): danh sách nhãn + dấu hiệu + các ca dễ nhầm.

    Returns:
        Chuỗi nhiều dòng, dùng chung cho prompt metadata và prompt gọi lại chart_type.
    """
    lines = ["Các loại biểu đồ và dấu hiệu nhận dạng (nhìn HÌNH DẠNG các phần tử, không dựa vào màu sắc):"]
    lines += [f"- {label}: {cue}" for label, _key, cue in CHART_TYPE_LABELS_VI]
    lines.append(
        "Biểu đồ thật nhưng ngoài các loại trên (scatter không có kích thước điểm, waterfall, gauge/đồng hồ, "
        f'sankey, gantt...) thì ghi "{CHART_TYPE_OTHER_LABEL_VI}".'
    )
    lines.append("")
    lines.append("Các trường hợp dễ nhầm:")
    lines += [f"- {c}" for c in CHART_TYPE_CONFUSIONS_VI]
    lines.append("")
    lines.append(
        'Trường "chart_type" chỉ ghi đúng MỘT nhãn như trên (vd "bar", "stacked bar", "area"), không thêm chữ "biểu đồ".'
    )
    return "\n".join(lines)


# Hai dòng của prompt gốc (paper) được thay khi dùng bản có nhãn: nhãn loại biểu đồ và legend gọn hơn
_VI_CHART_TYPE_LINE_OLD = '- "chart_type": loại biểu đồ, vd biểu đồ tròn, biểu đồ tròn nhiều vòng, biểu đồ cột, biểu đồ đường, biểu đồ hộp...'
_VI_CHART_TYPE_LINE_NEW = '- "chart_type": loại biểu đồ, chỉ ghi MỘT nhãn trong danh sách "Các loại biểu đồ" ở cuối (vd "bar", "area").'
_VI_LEGEND_LINE_OLD = '- "legend": danh sách hoặc dict mọi mục chú giải (giữ nguyên chữ trên ảnh).'
_VI_LEGEND_LINE_NEW = '- "legend": danh sách chuỗi tên các mục chú giải (giữ nguyên chữ trên ảnh, không dùng dict), tối đa 15 mục.'
_VI_OUTPUT_ORDER = 'Ghi "chart_type" và "annotation_type" ĐẦU TIÊN trong đối tượng JSON (phòng khi phản hồi bị cắt giữa chừng).'
_VI_TAIL = "Chỉ xuất đối tượng JSON."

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
    if lang == "vi":
        head = base.replace(_VI_CHART_TYPE_LINE_OLD, _VI_CHART_TYPE_LINE_NEW).replace(_VI_LEGEND_LINE_OLD, _VI_LEGEND_LINE_NEW)
        head = head.rsplit(_VI_TAIL, 1)[0].rstrip()
        return head + "\n\n" + render_chart_type_guide_vi() + "\n" + _VI_OUTPUT_ORDER + "\n" + _VI_TAIL + "\n"
    hint = _VOCAB_HINT_EN.format(vocab=chart_type_vocabulary(lang))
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
    if lang == "vi":  # cùng nhãn và quy tắc với prompt metadata để kết quả hai lượt thống nhất
        return base.rstrip() + "\n\n" + render_chart_type_guide_vi() + "\n"
    hint = _VOCAB_HINT_EN.format(vocab=chart_type_vocabulary(lang))
    return base.rstrip() + "\n" + hint + "\n"
