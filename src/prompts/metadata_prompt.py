"""Prompt trích xuất Chart Metadata (Appendix N.1.3) và phân loại câu hỏi numeric/qualitative.

- `METADATA_EXTRACTION_PROMPT_EN` bám nguyên văn N.1.3; khóa JSON viết snake_case vì ICL/executor đọc
  các khóa này (`metadata["y_axis_tickers"]`...).
- `METADATA_EXTRACTION_PROMPT_VI` là bản tiếng Việt cùng bộ khóa.
- `build_metadata_prompt(lang, with_vocabulary)`: có thể nối thêm danh sách tên loại biểu đồ chuẩn
  (src/prompts/chart_types.py) để model nhỏ trả `chart_type` dễ chuẩn hóa hơn — đây là phần BỔ SUNG
  của đồ án (paper không có), bật/tắt bằng tham số.
- `QUESTION_TYPE_PROMPT_TEMPLATE_*`: paper có khái niệm numeric/qualitative trong Smart Routing nhưng
  KHÔNG in prompt; cả hai bản là prompt của đồ án.
- `build_classification_prompt` + `build_metadata_given_class_prompt`: chế độ TÁCH LỜI GỌI (opt-in,
  `agent.split_classification`): lượt 1 chỉ hỏi `chart_type` + `annotation_type` (JSON rất ngắn), lượt 2 trích
  phần metadata còn lại với hai giá trị đã biết (không còn phải ghi lại hai khóa đó).
- `build_area_stacked_prompt`: lượt phân loại lại area / bar bằng cây quyết định (opt-in, `agent.disambiguate_area_stacked`),
  chỉ gọi khi lượt phân loại chính trả area hoặc một loại cột/thanh; model ghi lại `chart_type_evidence` + `chart_type`.
- `build_axis_repair_prompt`: lượt hỏi lại riêng thông tin trục khi metadata thiếu/mâu thuẫn (opt-in,
  `agent.metadata_repair_rounds`, luật ở src/agent/metadata_check.py).
- `render_evidence_examples(lang)`: few-shot cho `chart_type_evidence`, chỉ nối khi `with_vocabulary=True` và cờ
  `USE_EVIDENCE_EXAMPLES` bật (mặc định TẮT).
- `build_metadata_read_prompt` + `build_metadata_type_prompt`: chế độ HAI LƯỢT (`agent.two_step_metadata`): lượt 1 đọc
  chữ/số in trên ảnh, lượt 2 phân loại (evidence, chart_type, annotation_type, mô tả), có kèm kết quả lượt 1.
  Lượt 1 hỏi thêm `title_bbox` / `legend_bbox` (thang 0-1000, `BBOX_LINE_*`); các chế độ khác không hỏi hai khóa này.
- `METADATA_DEFAULTS`: giá trị mặc định khi model bỏ sót khóa.

Usage:
    from src.prompts.metadata_prompt import build_metadata_prompt, QUESTION_TYPE_PROMPT_TEMPLATE_EN
    print(build_metadata_prompt("en", with_vocabulary=True))
    print(QUESTION_TYPE_PROMPT_TEMPLATE_EN.format(query="What is the value of A in 2020?"))
"""

from __future__ import annotations

import json
from typing import Any

from src.prompts.chart_types import chart_type_vocabulary

# Model hay ghi nhãn số liệu sát mép phải (hoặc mốc trục trái/hoành) thành trục tung phải, nên tả rõ khi nào KHÔNG phải trục
RIGHT_AXIS_RULES_VI = """- Trục tung PHẢI (nhiều biểu đồ KHÔNG có): chỉ coi là có khi ở bên phải, NGOÀI vùng vẽ, có một CỘT mốc số thẳng hàng dọc, cách đều nhau và không gắn với điểm, đường hay cột dữ liệu nào. Khi có thì đọc từ DƯỚI lên TRÊN, không trộn với trục trái.
- KHÔNG phải trục phải: số nằm cạnh điểm cuối của đường hoặc cạnh cột cuối cùng (thường cùng màu với chuỗi hoặc có đường nối tới điểm), số nằm trong vùng vẽ, các số cách nhau không đều. Đó là nhãn số liệu.
- Không chép lại mốc trục trái, không lấy mốc trục hoành, không tự nghĩ ra dãy số. Không có trục phải thì "right_y_axis_tickers": [] và "right_y_axis_label": "".
"""
RIGHT_AXIS_RULES_EN = """- Right vertical axis (many charts have NONE): it exists only when, on the right side and OUTSIDE the plot area, there is a vertically aligned COLUMN of evenly spaced numeric ticks that is not attached to any point, line or bar. If it exists, read it bottom to top and do not mix it with the left axis.
- NOT a right axis: numbers next to the last point of a line or next to the last bar (often in the series color or joined by a leader line), numbers inside the plot area, unevenly spaced numbers. Those are data labels.
- Do not copy the left axis ticks, do not use the horizontal axis ticks, do not invent a sequence. Without a right axis use "right_y_axis_tickers": [] and "right_y_axis_label": "".
"""

METADATA_EXTRACTION_PROMPT_EN = """Instruction:
You are a vision-language model tasked with analyzing a data visualization chart image.
Extract and return the following information as a JSON dictionary using the exact keys specified below.

- "chart_type_evidence": One sentence (at most 40 words) explaining the chart type through the defining features of that type as SEEN in this image (shape of the data marks, axes, how they are arranged); for easily confused types, also say which feature rules the other one out. Do not just restate the type name, title or topic. Write it before choosing "chart_type".
- "chart_type": e.g., pie chart, multi-ring pie chart, bar chart, line chart, box plot, etc.
- "title": Exact chart title as shown.
- "legend": List or dictionary of all legend entries.
- "highlevel_legend_categories" and "finegrained_legend_subcategories": If the chart shows category hierarchy, list both, even if names overlap.
- "legend_embedded": true if legend is within the chart; false if outside.
- "x_axis_label", "y_axis_label", "right_y_axis_label", "color_bar_label": Axis labels (strings). May be empty.
- "x_axis_tickers", "y_axis_tickers", "right_y_axis_tickers", "color_bar_tickers", "radial_axis_tickers": Tick values (List). May be empty.
- "annotation_type": Either "annotated" or "unannotated".
  - "annotated" - if numeric values are written directly in the chart.
  - "unannotated" - if such values are not shown in the chart. A total printed in the center of a donut/ring (e.g. "5.35 billion") is not a value of any slice: it does not make the chart "annotated".
- "visual_description": Concise summary of the chart's visual structure.
""" + RIGHT_AXIS_RULES_EN + """Only output the JSON object.
"""

# Cách đọc trục: mốc trục số phải tăng/giảm dần và đúng như in trên ảnh thì tool mới nội suy được giá trị
AXIS_READING_VI = """Cách đọc các trục:
- Trục tung TRÁI: đọc dãy chữ ở mép trái vùng vẽ, theo thứ tự từ DƯỚI lên TRÊN. Các mốc của trục tung thường nằm thẳng trên MỘT CỘT và cách đều nhau.
""" + RIGHT_AXIS_RULES_VI + """- Trục hoành: đọc dãy chữ ở mép dưới, theo thứ tự từ TRÁI sang PHẢI. Các mốc của trục hoành thường nằm thẳng trên MỘT HÀNG và cách đều nhau.
- Thanh ngang thì ngược lại: tên hạng mục nằm ở trục tung, dãy số giá trị nằm ở trục hoành.
- Chép mỗi mốc ĐÚNG như in trên ảnh, giữ nguyên dấu chấm, dấu phẩy, dấu âm và %. Không tự thêm, bỏ hay suy ra mốc.
- Mốc trục là chữ nằm NGOÀI vùng vẽ, thẳng hàng dọc theo trục. Số in cạnh cột, điểm hay miếng là số liệu, KHÔNG phải mốc.
- Tên trục là dòng chữ ghi tên đại lượng hoặc đơn vị cạnh trục. Không có thì để "", không lấy tiêu đề hay chú giải thay vào.
- Không nhìn thấy trục nào thì để danh sách rỗng [].
"""

# Hai luật chống JSON hỏng, dùng cho lượt ĐỌC thông tin và lượt hỏi lại trục
TICK_RULES_VI = """- Mỗi mốc là MỘT chuỗi trong ngoặc kép: ["0%", "20%"], KHÔNG viết [0%, 20%].
- Trục có nhiều nhãn GIỐNG NHAU liền nhau (vd "1/24", "1/24", "1/24", "2/24") thì mỗi nhãn chỉ ghi MỘT lần: ["1/24", "2/24"]. Hết nhãn khác thì đóng danh sách và viết tiếp khóa sau.
"""
TICK_RULES_EN = """- Write every tick as a quoted string: ["0%", "20%"], NOT [0%, 20%].
- When identical labels follow each other on an axis (e.g. "1/24", "1/24", "1/24", "2/24"), write each one ONCE: ["1/24", "2/24"]. When no new label is left, close the list and go on to the next key.
"""

# Dòng "chart_type" của prompt gốc tiếng Việt: liệt kê 12 nhãn hợp lệ của tập ViChartX (ChartX tiếng Việt) kèm dấu hiệu ngắn.
# PHẢI nằm trên MỘT dòng (`_key_line` chỉ lấy một dòng cho lượt hai của chế độ hai lượt). Nhãn là khóa chuẩn của
# `CHART_TYPE_STEPS_VI`; ánh xạ từ nhãn gốc của ViChartX: bar_chart -> bar_vertical/bar_horizontal/bar_stacked,
# line_chart -> line, area_chart -> area, multi-axes -> combination, pie_chart + rings -> pie, histogram -> bar_vertical.
CHART_TYPE_LINE_VICHARTX_VI = (
    '- "chart_type": chỉ ghi MỘT nhãn hợp lệ sau, chép đúng nguyên văn (kể cả dấu gạch dưới), không dịch: '
    '"bar_vertical" (cột đứng mọc từ trục hoành, gồm cả cột nhóm và histogram), '
    '"bar_horizontal" (thanh nằm ngang, hạng mục ở trục tung), '
    '"bar_stacked" (mỗi cột chia thành nhiều đoạn màu nối tiếp, kể cả chồng 100%), '
    '"line" (một hay nhiều đường, không tô vùng bên dưới), '
    '"area" (vùng màu tô kín liền mạch, kể cả miền chồng), '
    '"combination" (kết hợp nhiều dạng như cột + đường, thường có hai trục tung trái và phải), '
    '"pie" (hình tròn hoặc vành khuyên, một hay nhiều vòng, chia miếng theo góc), '
    '"radar" (các trục tỏa từ tâm, điểm giá trị nối thành đa giác khép kín), '
    '"rose" (các múi quạt cùng góc, bán kính khác nhau), '
    '"treemap" (các hình chữ nhật ghép sát lát kín khung), '
    '"box" (hộp có vạch trung vị và râu), '
    '"heatmap" (lưới ô, màu đậm nhạt thể hiện giá trị).'
)

METADATA_EXTRACTION_PROMPT_VI = """Hướng dẫn:
Bạn là mô hình ngôn ngữ thị giác có nhiệm vụ phân tích ảnh biểu đồ dữ liệu.
Hãy trích xuất và trả về các thông tin sau dưới dạng MỘT đối tượng JSON với đúng các khóa dưới đây.

- "chart_type_evidence": MỘT câu (tối đa 40 từ) giải thích loại biểu đồ bằng đặc điểm của chính loại đó NHÌN THẤY trên ảnh này (hình dạng phần tử dữ liệu, hệ trục, cách sắp xếp). Không chỉ lặp lại tên loại, tiêu đề hay chủ đề.
""" + CHART_TYPE_LINE_VICHARTX_VI + """
- "title": tiêu đề chính xác như hiển thị (giữ nguyên ngôn ngữ trên ảnh).
- "legend": danh sách hoặc dict mọi mục chú giải (giữ nguyên chữ trên ảnh).
- "highlevel_legend_categories" và "finegrained_legend_subcategories": nếu chú giải có phân cấp, liệt kê cả hai cấp.
- "legend_embedded": true nếu chú giải nằm trong vùng đồ thị; false nếu nằm ngoài.
- "x_axis_label", "y_axis_label", "right_y_axis_label", "color_bar_label": tên các trục (chuỗi, có thể rỗng).
- "x_axis_tickers", "y_axis_tickers", "right_y_axis_tickers", "color_bar_tickers", "radial_axis_tickers": các mốc trên trục (danh sách, có thể rỗng), tối đa 20 mốc mỗi danh sách. Chỉ ghi "right_y_axis_tickers" khi thật sự có trục tung phải (xem mục đọc trục bên dưới).
- "annotation_type": "annotated" hoặc "unannotated".
  - "annotated": giá trị số được in trực tiếp trên biểu đồ.
  - "unannotated": không in giá trị số. Số tổng in ở TÂM vành khuyên (vd "5.35 nghìn tỷ đồng") không phải giá trị của miếng nào, không làm biểu đồ thành "annotated".
- "visual_description": tóm tắt ngắn gọn cấu trúc trực quan của biểu đồ.

""" + AXIS_READING_VI + """
Chỉ xuất đối tượng JSON.
"""

CHART_TYPE_ONLY_PROMPT_EN = """Look at the chart image and identify its chart type.
Return only a JSON object with a single key: {"chart_type": "<chart type>"}.
"""

CHART_TYPE_ONLY_PROMPT_VI = """Hãy nhìn ảnh biểu đồ và xác định loại biểu đồ.
Chỉ trả về một đối tượng JSON với đúng một khóa: {"chart_type": "<loại biểu đồ>"}.
"""

# Quy trình phân loại loại biểu đồ cho prompt tiếng Việt, chia theo BƯỚC và kiểm tra lần lượt (gặp điều kiện
# đúng đầu tiên thì chọn nhãn đó và dừng). Thứ tự bước chính là cách xử lý các ca dễ nhầm (treemap trước cột,
# radar/rose trước pie, combination trước line/cột, area trước cột chồng...), nên không cần danh sách "ca dễ nhầm" riêng.
# Mỗi phần tử của một bước là (khóa, dấu hiệu) hoặc (None, dòng ghi chú). Nhãn model ghi CHÍNH LÀ khóa chuẩn
# (bar_vertical, bar_stacked, combination...), nên không cần bước đổi tên; `canonicalize_chart_type` vẫn chạy làm
# lưới an toàn (model ghi "bar vertical", "biểu đồ pie"...).
# Mỗi khóa là một lớp routing: các loại cùng nhóm tool và cùng ICL (histogram, bar_3d, ring, radial_bar) được
# gộp vào một khóa, không chia mịn hơn. Prompt metadata, prompt gọi lại chart_type và prompt phân loại cùng dùng khối này.
CHART_TYPE_STEPS_VI: tuple[tuple[str, tuple[tuple[str | None, str], ...]], ...] = (
    (
        "Bước 1. Biểu đồ KHÔNG có hệ trục hoành - tung",
        (
            ("treemap", "nhiều HÌNH CHỮ NHẬT to nhỏ khác nhau, TẤT CẢ ghép SÁT nhau LÁT KÍN một khung lớn; tên thường ghi ngay trong ô (có thể kèm số hoặc không). Các ô không mọc lên từ một đường đáy chung và không có vạch chia giá trị. Dù có ô trông giống cột cao thấp, vẫn là treemap."),
            ("radar", "nhiều trục tỏa ra từ một tâm; các điểm giá trị trên những trục này được NỐI với nhau thành một đường khép kín thành hình đa giác hoặc ngôi sao (cạnh đôi khi cong mượt). Có thể có một hoặc nhiều đường như vậy chồng lên nhau. Vẫn là radar khi bên trong được tô màu hoặc lưới nền là vòng tròn."),
            ("rose", "mỗi giá trị là một múi quạt RIÊNG, cạnh ngoài là CUNG TRÒN, hai cạnh bên đi về phía tâm; các múi có góc bằng nhau nhưng bán kính khác nhau (có thể xếp chồng nhiều màu). Không có đường nối giữa các giá trị. Số (nếu có in) nằm ở đầu ngoài mỗi múi."),
            ("pie", "hình tròn hoặc vành khuyên (donut, có LỖ TRỐNG ở giữa, một hay nhiều vòng), được chia thành các miếng theo góc; đường viền ngoài là một vòng tròn đều."),
            ("funnel", "các khối ngang xếp chồng theo chiều dọc, căn giữa, thu hẹp dần. Số (nếu có in) nằm trong từng khối."),
        ),
    ),
    (
        "Bước 2. Biểu đồ CÓ hệ trục: trước tiên đếm trục tung",
        (
            ("combination", "có HAI trục tung, một bên TRÁI và một bên PHẢI, mỗi bên có dãy số riêng."),
        ),
    ),
    (
        "Bước 3. Biểu đồ CÓ hệ trục: có một trục tung",
        (
            ("heatmap", "lưới ô chữ nhật BẰNG NHAU phủ kín vùng vẽ theo hàng và cột, màu đậm nhạt thể hiện giá trị; thường có thang màu ở bên cạnh. CẢ HAI trục đều ghi tên hạng mục hoặc mốc, KHÔNG có trục giá trị để đo chiều cao. Không có ô nào cao hay dài hơn ô khác, phía trên các ô không có khoảng trống; giá trị đọc theo MÀU, không theo chiều dài. Số (nếu có in) nằm trong ô."),
            ("box", "hộp hoặc đoạn thẳng đứng có vạch ngang trung vị và râu, theo nhóm. Hộp LƠ LỬNG trong vùng vẽ, không nhất thiết mọc từ trục hoành: giữa đáy hộp hoặc đầu râu dưới và trục hoành thường có khoảng trống, mỗi hộp bắt đầu ở một độ cao khác nhau."),
            ("candlestick", "thân nến và bấc theo thời gian (mở, cao, thấp, đóng)."),
            ("area", "vùng màu TÔ KÍN gồm nhiều lớp màu xếp chồng lên nhau, LIỀN MẠCH, KHÔNG có khoảng trống hay khe hở so với các trục. Ranh giới giữa các lớp và mép trên là đường gấp khúc, các điểm gấp khúc THẲNG HÀNG theo chiều dọc tại các mốc trục hoành. Trục hoành có nhiều mốc KHÔNG có nghĩa là có nhiều cột: hãy nhìn KHOẢNG GIỮA hai mốc liền nhau, nếu vùng màu chạy LIÊN TỤC qua đó, không có khe trắng, thì là area."),
            ("line", "chỉ có đường (có hoặc không có điểm đánh dấu), không tô vùng bên dưới; nhiều đường trên cùng một trục vẫn là line. Dải màu đánh dấu giai đoạn không tính là tô vùng. Số (nếu có in) nằm cạnh các điểm."),
            ("bubble", "các hình tròn rời, kích thước thay đổi theo giá trị. Số (nếu có in) nằm trong hoặc cạnh bong bóng."),
            ("scatter", "các điểm rời cùng kích thước, hai trục số."),
        ),
    ),
    (
        "Bước 4. Biểu đồ cột hoặc thanh (khối chữ nhật, đỉnh phẳng, cạnh thẳng). Chỉ chọn bước này khi KHOẢNG GIỮA các mốc trục hoành (hoặc giữa các nhóm cột) có khe trắng; nhiều mốc trên trục hoành không đủ để kết luận là cột",
        (
            ("bar_stacked", "mỗi hạng mục là MỘT cột riêng; giữa các cột PHẢI CÓ KHOẢNG TRỐNG và cột đầu, cột cuối không chạm trục. Mỗi cột được chia thành nhiều đoạn màu NỐI TIẾP theo chiều dài (đoạn này bắt đầu nơi đoạn kia kết thúc), đứng hoặc ngang, kể cả chồng 100%; ranh giới giữa các đoạn luôn THẲNG và SONG SONG với trục, KHÔNG XIÊN. Nhiều cột màu, độ cao khác nhau đứng CẠNH nhau là cột nhóm, KHÔNG phải bar_stacked. Mỗi cột chỉ có một màu thì KHÔNG phải bar_stacked. Số (nếu có in) nằm trong từng đoạn."),
            ("bar_horizontal", "thanh nằm ngang, xuất phát từ trục tung; hạng mục ghi ở trục tung, giá trị đọc theo trục hoành. Số (nếu có in) nằm ở đầu thanh hoặc trong thân thanh."),
            ("bar_vertical", "cột đứng, mọc từ trục hoành; hạng mục ghi ở trục hoành, giá trị đọc theo trục tung. Gồm cả cột nhóm, cột 3D và histogram (các cột DÍNH LIỀN nhau, trục hoành là các khoảng số như 0-10, 10-20, trục tung là tần số). Xác định đứng hay ngang theo HƯỚNG CỦA THANH, không theo hướng chữ hay tỉ lệ khung ảnh. Số (nếu có in) nằm ở đỉnh hoặc trong thân cột."),
        ),
    ),
    (
        "Bước 5. Còn lại",
        (
            ("other", "biểu đồ thật nhưng không thuộc loại nào ở trên (waterfall, gauge, sankey, gantt...)."),
        ),
    ),
)

# Khóa và dấu hiệu theo thứ tự kiểm tra (test và các nơi khác dùng danh sách phẳng này)
CHART_TYPE_LABELS_VI: tuple[tuple[str, str], ...] = tuple(
    (key, cue) for _heading, items in CHART_TYPE_STEPS_VI for key, cue in items if key is not None
)
CHART_TYPE_OTHER_LABEL_VI = "other"

# Quy tắc annotation_type: xét ĐỘC LẬP với loại biểu đồ (loại đoán sai không kéo theo annotation sai).
# Vị trí số liệt kê theo hình dạng phần tử dữ liệu, KHÔNG gắn với nhãn loại. Dùng chung cho prompt phân loại
# (lượt 1 tách lời gọi) và prompt metadata đầy đủ.
ANNOTATION_RULE_VI = (
    '- "annotation_type": "annotated" hoặc "unannotated". Xét độc lập với loại biểu đồ.\n'
    '  - "annotated": có CHỮ SỐ là giá trị dữ liệu in sát hoặc bên trong từng phần tử dữ liệu của chính biểu đồ '
    '(cột, điểm, miếng, múi, ô...). Vị trí số tùy hình dạng phần tử: ở đỉnh hoặc trong thân cột/thanh; cạnh các điểm '
    'hoặc mốc của đường/miền; trong hoặc ngoài miếng tròn/múi quạt (có thể có đường dẫn); cạnh các đỉnh đa giác; '
    'trong ô lưới hoặc ô chữ nhật (heatmap có số trong ô, ô treemap ghi cả giá trị đều là annotated); '
    'cạnh hộp (trung vị, Q1, Q3, râu).\n'
    '  - "unannotated": không in giá trị dữ liệu lên các phần tử đó. Số chỉ nằm trên trục, vòng lưới, thang màu, '
    'chú giải, tiêu đề hoặc chú thích thì vẫn là unannotated; ô treemap chỉ ghi tên (không có số) cũng là unannotated. '
    'Số tổng hay năm in ở TÂM vành khuyên không phải giá trị của miếng nào, cũng vẫn là unannotated.\n'
    '  - Tự kiểm trước khi ghi "annotated": phải chỉ ra được một con số nằm sát một phần tử dữ liệu và KHÔNG phải '
    'mốc trên trục (trái, phải hay hoành).'
)


def render_chart_type_guide_vi() -> str:
    """Khối hướng dẫn phân loại loại biểu đồ (tiếng Việt): quy trình kiểm tra theo bước + nhãn + dấu hiệu.

    Returns:
        Chuỗi nhiều dòng, dùng chung cho prompt metadata, prompt gọi lại chart_type và prompt phân loại.
    """
    lines = [
        "Các loại biểu đồ và cách phân loại. Nhìn HÌNH DẠNG của phần tử dữ liệu, không dựa vào màu sắc, tiêu đề hay chủ đề.",
        "Đọc trục xong rồi mới phân loại. Gặp điều kiện đúng đầu tiên thì chọn nhãn đó và dừng.",
        "Vị trí số in trên biểu đồ (nếu có) chỉ là bằng chứng phụ để xác nhận loại; biểu đồ không in số vẫn thuộc loại đó.",
    ]
    lines += [
        "",
        "Bước 0. ĐỌC TRỤC trước khi chọn nhãn",
        "- Nhìn lần lượt mép TRÁI, mép PHẢI và mép DƯỚI của vùng vẽ: mỗi mép có trục không, trên đó là dãy số hay tên hạng mục.",
        "- Không có hệ trục hoành - tung: xét Bước 1. Có hệ trục: bỏ qua Bước 1, xét từ Bước 2.",
    ]
    for heading, items in CHART_TYPE_STEPS_VI:
        lines.append("")
        lines.append(heading)
        lines += [f"- {key}: {text}" if key is not None else text for key, text in items]
    lines.append("")
    lines.append(
        'Trường "chart_type" chỉ ghi đúng MỘT nhãn như trên (vd "bar_vertical", "bar_horizontal", "bar_stacked", "area"), '
        'chép đúng nguyên văn tên nhãn (kể cả dấu gạch dưới), không dịch, không thêm chữ "biểu đồ".'
    )
    return "\n".join(lines)


# Few-shot cho "chart_type_evidence": mỗi ví dụ giải thích bằng đặc điểm của đúng loại đó (chỉ có chữ, không kèm ảnh).
# Ưu tiên nêu đặc điểm loại trừ cho các cặp hay nhầm: area/bar_stacked, rose/radar, bubble/scatter, heatmap/treemap/cột.
# Cờ bật/tắt few-shot trong prompt metadata (tạm TẮT)
USE_EVIDENCE_EXAMPLES = False

EVIDENCE_EXAMPLES_VI: tuple[tuple[str, str], ...] = (
    ("treemap", "Các hình chữ nhật to nhỏ khác nhau ghép sát nhau lát kín khung, không mọc từ đường đáy chung và không có trục giá trị."),
    ("radar", "Nhiều trục tỏa từ một tâm, các điểm trên trục được nối thành đa giác khép kín; không có múi quạt riêng."),
    ("rose", "Các múi quạt riêng có góc bằng nhau nhưng bán kính khác nhau, cạnh ngoài là cung tròn; không có đường nối các giá trị."),
    ("pie", "Hình tròn chia miếng theo góc, mọi miếng cùng bán kính nên viền ngoài là một vòng tròn đều."),
    ("funnel", "Các khối ngang căn giữa, xếp dọc và thu hẹp dần xuống dưới; không có trục giá trị."),
    ("combination", "Có trục tung ở cả bên trái và bên phải, mỗi bên một dãy số, các chuỗi cột và đường dùng chung trục hoành."),
    ("heatmap", "Lưới ô bằng nhau phủ kín theo hàng và cột, giá trị thể hiện bằng màu đậm nhạt; không ô nào cao hay dài hơn ô khác."),
    ("box", "Mỗi nhóm có một hộp với vạch trung vị và hai râu, hộp lơ lửng chứ không mọc từ trục hoành."),
    ("candlestick", "Theo trục thời gian, mỗi mốc có một thân nến và bấc hoặc vạch mở, đóng; không có vạch trung vị như biểu đồ hộp."),
    ("area", "Các lớp màu chồng nhau liền mạch suốt trục hoành, không có khe trắng, ranh giới là đường gấp khúc xiên nối các mốc."),
    ("line", "Chỉ có các đường gấp khúc nối điểm theo trục hoành, vùng dưới đường không được tô màu."),
    ("bubble", "Các hình tròn rời trên hai trục số có kích thước KHÁC nhau rõ rệt, kích thước mã hóa thêm một đại lượng."),
    ("scatter", "Các điểm rời CÙNG kích thước đặt trên hai trục số, không nối thành đường."),
    ("bar_stacked", "Các cột tách nhau bằng khe trắng, mỗi cột gồm nhiều đoạn màu nối tiếp, ranh giới đoạn nằm ngang."),
    ("bar_horizontal", "Các thanh nằm ngang xuất phát từ trục tung, hạng mục ghi ở trục tung, giá trị đọc theo trục hoành."),
    ("bar_vertical", "Các cột mọc từ trục hoành, nhiều màu đứng cạnh nhau chứ không nối tiếp trong cùng một cột."),
)

EVIDENCE_EXAMPLES_EN: tuple[tuple[str, str], ...] = (
    ("treemap", "Rectangles of different sizes are packed edge to edge and fill the frame, with no common baseline and no value axis."),
    ("radar (spider) chart", "Several spokes leave one center and the points on them are joined into closed polygons; there are no separate wedges."),
    ("rose (Nightingale) chart", "Separate wedges share the same angle but have different radii and arc-shaped outer edges; no line joins the values."),
    ("pie chart", "A full circle is cut into sectors by angle, all with the same radius, so the outline is one even circle."),
    ("donut / ring chart", "Sectors are divided by angle around an empty hole in the center, forming one or more rings."),
    ("funnel chart", "Centered horizontal blocks are stacked vertically and narrow downwards; there is no value axis."),
    ("combination / multi-axes chart", "There are numeric axes on both left and right, and bar and line series share the horizontal axis."),
    ("heatmap", "Equal cells fill a row by column grid and color shade gives the value; no cell is taller or longer than another."),
    ("box plot", "Each group has a box with a median line and two whiskers, floating above the axis rather than rising from it."),
    ("candlestick chart", "Along a time axis each date has a body with wicks or open/close ticks; there is no median line as in a box plot."),
    ("area chart", "Colored layers run continuously across the horizontal axis with no white gaps, and their boundaries are slanted lines between ticks."),
    ("line chart", "Only polylines join the points along the horizontal axis; the region under them is not filled."),
    ("bubble chart", "Separate circles on two numeric axes have clearly DIFFERENT sizes, so size encodes an extra variable."),
    ("scatter plot", "Separate markers of the SAME size are placed on two numeric axes and are not joined."),
    ("stacked bar chart", "Bars are separated by white gaps and each bar is made of colored segments end to end with flat boundaries."),
    ("horizontal bar chart", "Bars run sideways from the vertical axis, categories are on that axis and values are read on the horizontal one."),
    ("vertical bar chart", "Bars rise from the horizontal axis and different colors stand side by side instead of on top of each other."),
    ("histogram", "Adjacent bars touch each other over consecutive numeric intervals and bar height is a frequency."),
)

_FEW_SHOT_HEAD_VI = (
    'Ví dụ cách viết "chart_type_evidence" đi cùng "chart_type". Đây là các ảnh KHÁC: chỉ học cách giải thích, '
    "không chép câu; chỉ nêu điều thật sự thấy trên ảnh này."
)
_FEW_SHOT_HEAD_EN = (
    'Examples of "chart_type_evidence" with its "chart_type". They describe OTHER images: learn how to explain, '
    "do not copy the sentences; only state what you really see in this image."
)


def render_evidence_examples(lang: str = "en") -> str:
    """Khối few-shot cho `chart_type_evidence`.

    Args:
        lang: "en" | "vi".

    Returns:
        Chuỗi nhiều dòng, mỗi ví dụ là một đoạn JSON hai khóa.
    """
    vi = lang == "vi"
    lines = [_FEW_SHOT_HEAD_VI if vi else _FEW_SHOT_HEAD_EN]
    lines += [f'{{"chart_type_evidence": "{evidence}", "chart_type": "{label}"}}'
              for label, evidence in (EVIDENCE_EXAMPLES_VI if vi else EVIDENCE_EXAMPLES_EN)]
    return "\n".join(lines)


# Hai dòng của prompt gốc (paper) được thay khi dùng bản có nhãn: nhãn loại biểu đồ và legend gọn hơn
_VI_CHART_TYPE_LINE_OLD = CHART_TYPE_LINE_VICHARTX_VI
_VI_CHART_TYPE_LINE_NEW = '- "chart_type": loại biểu đồ, chỉ ghi MỘT nhãn trong danh sách "Các loại biểu đồ" ở cuối (vd "bar_vertical", "area").'
_VI_LEGEND_LINE_OLD = '- "legend": danh sách hoặc dict mọi mục chú giải (giữ nguyên chữ trên ảnh).'
_VI_LEGEND_LINE_NEW = '- "legend": danh sách chuỗi tên các mục chú giải (giữ nguyên chữ trên ảnh, không dùng dict), tối đa 15 mục.'
_VI_DESC_LINE_OLD = '- "visual_description": tóm tắt ngắn gọn cấu trúc trực quan của biểu đồ.'
_VI_DESC_LINE_NEW = '- "visual_description": MỘT câu ngắn (tối đa 30 từ) tóm tắt cấu trúc trực quan của biểu đồ.'
_VI_ANNOT_OLD = (
    '- "annotation_type": "annotated" hoặc "unannotated".\n'
    '  - "annotated": giá trị số được in trực tiếp trên biểu đồ.\n'
    '  - "unannotated": không in giá trị số. Số tổng in ở TÂM vành khuyên (vd "5.35 nghìn tỷ đồng") không phải giá trị '
    'của miếng nào, không làm biểu đồ thành "annotated".'
)
_VI_TAIL = "Chỉ xuất đối tượng JSON."

_VOCAB_HINT_EN = 'For "chart_type", prefer one of: {vocab}.'
_VOCAB_HINT_VI = 'Với "chart_type", ưu tiên dùng một trong các tên: {vocab}.'

METADATA_DEFAULTS: dict[str, Any] = {
    "chart_type_evidence": "",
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
    # Hộp bao [x1, y1, x2, y2] thang tương đối 0-1000 (chỉ lượt đọc của chế độ hai lượt hỏi); tool dùng ngầm qua
    # src/tools/layout.py. None = không có hoặc model không trả được hộp hợp lệ.
    "title_bbox": None,
    "legend_bbox": None,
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
        with_vocabulary: Nối thêm danh sách tên loại biểu đồ chuẩn (bổ sung của đồ án); few-shot cho evidence chỉ được nối
            khi thêm cờ `USE_EVIDENCE_EXAMPLES` bật.

    Returns:
        Prompt hoàn chỉnh.
    """
    base = METADATA_EXTRACTION_PROMPT_VI if lang == "vi" else METADATA_EXTRACTION_PROMPT_EN
    if not with_vocabulary:
        return base
    if lang == "vi":
        head = base.replace(_VI_CHART_TYPE_LINE_OLD, _VI_CHART_TYPE_LINE_NEW).replace(_VI_LEGEND_LINE_OLD, _VI_LEGEND_LINE_NEW)
        head = head.replace(_VI_DESC_LINE_OLD, _VI_DESC_LINE_NEW).replace(_VI_ANNOT_OLD, ANNOTATION_RULE_VI)
        head = head.rsplit(_VI_TAIL, 1)[0].rstrip()
        blocks = [head, render_chart_type_guide_vi()]
        if USE_EVIDENCE_EXAMPLES:
            blocks.append(render_evidence_examples("vi"))
        return "\n\n".join(blocks) + "\n" + _VI_TAIL + "\n"
    hint = _VOCAB_HINT_EN.format(vocab=chart_type_vocabulary(lang))
    head, tail = base.rstrip().rsplit("\n", 1)  # tail = "Only output the JSON object."
    examples = [render_evidence_examples("en")] if USE_EVIDENCE_EXAMPLES else []
    return "\n".join([head, hint, *examples, tail]) + "\n"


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


# ----------------------------------------------------------------------------------------------
# Chế độ tách lời gọi: lượt phân loại ngắn + lượt metadata đã biết loại/ký hiệu số
# ----------------------------------------------------------------------------------------------
_CLASSIFY_HEAD_VI = (
    "Hướng dẫn:\n"
    "Bạn là mô hình ngôn ngữ thị giác. Hãy nhìn ảnh biểu đồ và xác định HAI thông tin, trả về MỘT đối tượng JSON có đúng hai khóa:\n"
    '- "chart_type": loại biểu đồ, chỉ ghi MỘT nhãn trong danh sách "Các loại biểu đồ" ở cuối.\n'
    + ANNOTATION_RULE_VI
    + "\n"
)

_CLASSIFY_TAIL_VI = 'Chỉ xuất đối tượng JSON, đúng dạng {"chart_type": "<nhãn>", "annotation_type": "annotated" hoặc "unannotated"}, không thêm khóa nào khác.'

_CLASSIFY_PROMPT_EN = """Instruction:
You are a vision-language model. Look at the chart image and return ONE JSON object with exactly two keys:
- "chart_type": e.g., pie chart, multi-ring pie chart, bar chart, line chart, box plot, etc.
- "annotation_type": "annotated" if the data values are written as numbers directly on or next to each bar, point, slice, cell, etc.; "unannotated" otherwise (numbers only on axes, color bars, legends, titles, notes or the center of a donut/ring do not count).
Only output the JSON object, e.g. {"chart_type": "line chart", "annotation_type": "unannotated"}.
"""

_ANNOT_DESC_VI = {
    "annotated": "giá trị số được in trực tiếp trên biểu đồ",
    "unannotated": "không in giá trị số trên các phần tử biểu đồ",
}

_GIVEN_CLASS_VI = """Hướng dẫn:
Bạn là mô hình ngôn ngữ thị giác có nhiệm vụ phân tích ảnh biểu đồ dữ liệu.
Đã biết: loại biểu đồ = {chart_type}; ký hiệu số = {annotation_type} ({annotation_desc}). KHÔNG ghi lại hai thông tin này.
Hãy trích xuất các thông tin còn lại dưới dạng MỘT đối tượng JSON với đúng các khóa dưới đây, không thêm khóa nào khác.

- "title": tiêu đề chính xác như hiển thị (giữ nguyên ngôn ngữ trên ảnh).
- "legend": danh sách chuỗi tên các mục chú giải (giữ nguyên chữ trên ảnh, không dùng dict), tối đa 15 mục.
- "highlevel_legend_categories" và "finegrained_legend_subcategories": nếu chú giải có phân cấp, liệt kê cả hai cấp.
- "legend_embedded": true nếu chú giải nằm trong vùng đồ thị; false nếu nằm ngoài.
- "x_axis_label", "y_axis_label", "right_y_axis_label", "color_bar_label": tên các trục (chuỗi, có thể rỗng).
- "x_axis_tickers", "y_axis_tickers", "right_y_axis_tickers", "color_bar_tickers", "radial_axis_tickers": các mốc trên trục (danh sách, có thể rỗng), tối đa 20 mốc mỗi danh sách. Chỉ ghi "right_y_axis_tickers" khi thật sự có trục tung phải (xem mục đọc trục bên dưới).
- "visual_description": MỘT câu ngắn (tối đa 30 từ) tóm tắt cấu trúc trực quan của biểu đồ.

""" + AXIS_READING_VI + """
Chỉ xuất đối tượng JSON.
"""

_GIVEN_CLASS_EN = """Instruction:
You are a vision-language model tasked with analyzing a data visualization chart image.
Already known: chart type = {chart_type}; annotation type = {annotation_type}. Do NOT repeat these two.
Extract and return the remaining information as a JSON dictionary using exactly the keys below, with no extra keys.

- "title": Exact chart title as shown.
- "legend": List of strings, all legend entries (at most 15).
- "highlevel_legend_categories" and "finegrained_legend_subcategories": If the chart shows category hierarchy, list both, even if names overlap.
- "legend_embedded": true if legend is within the chart; false if outside.
- "x_axis_label", "y_axis_label", "right_y_axis_label", "color_bar_label": Axis labels (strings). May be empty.
- "x_axis_tickers", "y_axis_tickers", "right_y_axis_tickers", "color_bar_tickers", "radial_axis_tickers": Tick values (List, at most 20 each). May be empty.
- "visual_description": One short sentence (at most 30 words) summarizing the chart's visual structure.
""" + RIGHT_AXIS_RULES_EN + """Only output the JSON object.
"""


def build_classification_prompt(lang: str = "en", with_vocabulary: bool = True) -> str:
    """Dựng prompt phân loại ngắn: chỉ hỏi `chart_type` và `annotation_type` (chế độ tách lời gọi).

    Args:
        lang: "en" | "vi".
        with_vocabulary: Nối danh sách nhãn loại biểu đồ (như prompt metadata).

    Returns:
        Prompt hoàn chỉnh.
    """
    if lang == "vi":
        if not with_vocabulary:
            return _CLASSIFY_HEAD_VI + _CLASSIFY_TAIL_VI + "\n"
        return _CLASSIFY_HEAD_VI + "\n" + render_chart_type_guide_vi() + "\n" + _CLASSIFY_TAIL_VI + "\n"
    if not with_vocabulary:
        return _CLASSIFY_PROMPT_EN
    return _CLASSIFY_PROMPT_EN.rstrip() + "\n" + _VOCAB_HINT_EN.format(vocab=chart_type_vocabulary(lang)) + "\n"


# ----------------------------------------------------------------------------------------------
# Lượt PHÂN LOẠI LẠI area / bar bằng cây quyết định (opt-in, `agent.disambiguate_area_stacked`; tên cờ giữ nguyên)
# ----------------------------------------------------------------------------------------------
# Lý do: lượt phân loại 17 nhãn hay ghi miền chồng (area) thành cột, vì trục hoành nhiều mốc và các lớp màu chồng trông
# như cột chồng. Lượt này chỉ chạy khi nhãn đã chọn là area hoặc một loại cột/thanh; model đi theo MỘT cây câu hỏi nông
# (3 tầng) rồi tự ghi lại `chart_type_evidence` + `chart_type`. Code không áp luật nào lên nhãn trả về (chỉ kiểm nhãn
# thuộc BAR_AREA_LABELS). Ví dụ trong prompt chỉ là văn bản (không kèm ảnh).
# Điều kiện của cây chọn theo cấu trúc, không theo chủ đề: khe nền giữa các khối (N1), cạnh dọc thẳng đứng bên trong
# mảng màu (N2), hướng khối và đoạn màu nối tiếp (N3). Cố ý KHÔNG dùng "ranh giới nghiêng" (miền chồng 100% có thể có
# ranh giới phẳng), "ít nhất 2 cột" hay "trục 0-100%" vì các tín hiệu đó không phân biệt được area với cột.
BAR_AREA_LABELS: tuple[str, ...] = ("area", "bar_stacked", "bar_vertical", "bar_horizontal")

_BAR_AREA_RECHECK_VI = """Hướng dẫn:
Ảnh là biểu đồ miền hoặc biểu đồ cột/thanh. Hãy đi theo cây câu hỏi dưới đây. Mỗi câu chỉ trả lời bằng điều NHÌN THẤY trên ảnh này (không dựa vào tiêu đề hay chủ đề), rồi chốt nhãn.

N1. Giữa hai phần tử dữ liệu kề nhau, sát trục hoành (hoặc sát trục tung nếu thanh nằm ngang) có khoảng nền xen vào không? Hình nối, mũi tên, chú thích giữa các khối không tính là phần tử dữ liệu. Chỉ cần có khe ở ÍT NHẤT MỘT chỗ (ví dụ giữa các nhóm cột) là trả lời CÓ.
- KHÔNG (các phần tử liền sát nhau): sang N2.
- CÓ (các khối rời nhau): sang N3.

N2. Bên trong mảng màu có cạnh DỌC thẳng đứng giữa hai khối kề nhau (đỉnh dạng bậc thang) không?
- KHÔNG: mảng màu chạy liền từ mép trái đến mép phải, ranh giới giữa các lớp nối các mốc (nghiêng hoặc ngang): "area". Vẫn là area khi trục tung chạy 0-100%, khi chỉ có vài mốc, hoặc khi ranh giới gần như phẳng.
- CÓ: các khối sát nhau với đỉnh bậc thang (như histogram): "bar_vertical" nếu khối mọc lên từ trục hoành, "bar_horizontal" nếu khối kéo ngang từ trục tung.

N3. Khối mọc lên từ trục hoành (đứng) hay kéo ngang từ trục tung (ngang)? Mỗi hạng mục có MỘT khối được chia thành các đoạn màu nối tiếp (đầu đoạn này là cuối đoạn kia) không?
- CÓ: "bar_stacked" (đứng hoặc ngang, kể cả chồng 100%).
- KHÔNG (chỉ một khối, hoặc nhiều khối đứng cạnh nhau mà mỗi khối bắt đầu từ trục): "bar_vertical" nếu đứng, "bar_horizontal" nếu ngang.

Ví dụ minh họa cách đi theo cây (là các biểu đồ KHÁC, chỉ để học cách trả lời):
1. Quan sát: mảng màu bốn lớp liền từ trục tung đến mép phải, giữa hai mốc năm không có khe nền, bên trong không có cạnh dọc. Đường đi: N1 không, N2 không.
{"chart_type_evidence": "Các lớp màu liền sát nhau qua cả khoảng giữa các mốc năm, không có khe nền và không có cạnh dọc thẳng đứng bên trong vùng màu.", "chart_type": "area"}
2. Quan sát: mỗi năm có một cột đứng riêng, giữa các cột có khe nền; mỗi cột chia thành các đoạn màu nối tiếp, ranh giới đoạn nằm ngang. Đường đi: N1 có, N3 đứng và một khối chia đoạn nối tiếp.
{"chart_type_evidence": "Các cột đứng tách nhau bằng khe nền, mỗi cột chia thành các đoạn màu nối tiếp nhau theo chiều dọc.", "chart_type": "bar_stacked"}
3. Quan sát: mỗi quý có một thanh nằm ngang riêng, có khe nền giữa các thanh; mỗi thanh chia thành các đoạn màu nối tiếp theo chiều ngang. Đường đi: N1 có, N3 ngang và một khối chia đoạn nối tiếp.
{"chart_type_evidence": "Các thanh ngang tách nhau bằng khe nền, mỗi thanh chia thành các đoạn màu nối tiếp nhau theo chiều ngang.", "chart_type": "bar_stacked"}
4. Quan sát: các cột đứng mọc từ trục hoành; trong mỗi khu vực, ba cột khác màu đứng cạnh nhau, giữa các khu vực có khe nền. Đường đi: N1 có, N3 đứng, không chia đoạn.
{"chart_type_evidence": "Các cột đứng mọc từ trục hoành, các cột khác màu đứng cạnh nhau thành nhóm, không chồng lên nhau và không chia đoạn; giữa các nhóm có khe nền.", "chart_type": "bar_vertical"}
5. Quan sát: các thanh nằm ngang xuất phát từ trục tung; mỗi khu vực có một nhóm thanh khác màu xếp cạnh nhau theo chiều dọc, giữa các nhóm có khe nền. Đường đi: N1 có, N3 ngang, không chia đoạn.
{"chart_type_evidence": "Các thanh ngang xuất phát từ trục tung, mỗi nhóm có các thanh khác màu xếp cạnh nhau, không chồng lên nhau và không chia đoạn; giữa các nhóm có khe nền.", "chart_type": "bar_horizontal"}

Bây giờ làm với ảnh được gửi. Ghi "chart_type_evidence" TRƯỚC: MỘT câu (tối đa 40 từ) nêu câu trả lời quan sát ở các nút đã đi qua. Sau đó chọn "chart_type", đúng một trong "area", "bar_stacked", "bar_vertical", "bar_horizontal".
Chỉ xuất một đối tượng JSON, đúng dạng {"chart_type_evidence": "...", "chart_type": "..."}.
"""

_BAR_AREA_RECHECK_EN = """Instruction:
The image is an area chart or a bar/column chart. Follow the question tree below. Answer each question only with what you SEE in this image (not from the title or topic), then pick the label.

N1. Between two neighbouring data elements, right next to the horizontal axis (or the vertical axis if the bars are horizontal), is there background space? Connectors, arrows and notes between blocks are not data elements. A gap in AT LEAST ONE place (e.g. between groups of columns) means YES.
- NO (the elements touch each other): go to N2.
- YES (separate blocks): go to N3.

N2. Inside the coloured mass, is there a VERTICAL straight edge between two neighbouring blocks (a staircase top)?
- NO: the coloured mass runs continuously from the left edge to the right edge, the boundaries between layers join the ticks (sloped or flat): "area". It is still area when the y axis runs 0-100%, with only a few ticks, or when the boundaries are almost flat.
- YES: blocks touch each other with a staircase top (like a histogram): "bar_vertical" if the blocks rise from the horizontal axis, "bar_horizontal" if they extend sideways from the vertical axis.

N3. Do the blocks rise from the horizontal axis (vertical) or extend sideways from the vertical axis (horizontal)? Does each category have ONE block split into consecutive coloured segments (the start of one segment is the end of the previous one)?
- YES: "bar_stacked" (vertical or horizontal, including 100% stacked).
- NO (a single block, or several blocks side by side each starting at the axis): "bar_vertical" if vertical, "bar_horizontal" if horizontal.

Examples showing how to walk the tree (they describe OTHER charts, only to learn how to answer):
1. Seen: a four-layer coloured mass runs from the y axis to the right edge, no background gap between two year ticks, no vertical edge inside. Path: N1 no, N2 no.
{"chart_type_evidence": "The layers touch each other across the whole space between year ticks, with no background gap and no vertical straight edge inside the coloured area.", "chart_type": "area"}
2. Seen: each year has its own vertical column with background gaps between columns; each column is split into consecutive coloured segments with horizontal boundaries. Path: N1 yes, N3 vertical and one block split into segments.
{"chart_type_evidence": "Vertical columns are separated by background gaps, and each column is split into consecutive coloured segments stacked vertically.", "chart_type": "bar_stacked"}
3. Seen: each quarter has its own horizontal bar with gaps between bars; each bar is split into consecutive coloured segments along the horizontal direction. Path: N1 yes, N3 horizontal and one block split into segments.
{"chart_type_evidence": "Horizontal bars are separated by background gaps, and each bar is split into consecutive coloured segments side by side.", "chart_type": "bar_stacked"}
4. Seen: vertical columns rise from the x axis; in each region three columns of different colours stand side by side, with gaps between regions. Path: N1 yes, N3 vertical, not split.
{"chart_type_evidence": "Vertical columns rise from the x axis, columns of different colours stand side by side in groups without overlapping or splitting; there are gaps between groups.", "chart_type": "bar_vertical"}
5. Seen: horizontal bars start at the y axis; each region has a group of bars of different colours placed one under another, with gaps between groups. Path: N1 yes, N3 horizontal, not split.
{"chart_type_evidence": "Horizontal bars start at the y axis, each group has bars of different colours placed side by side without overlapping or splitting; there are gaps between groups.", "chart_type": "bar_horizontal"}

Now do the same for the attached image. Write "chart_type_evidence" FIRST: ONE sentence (at most 40 words) stating the answers observed at the nodes you passed. Then pick "chart_type", exactly one of "area", "bar_stacked", "bar_vertical", "bar_horizontal".
Output only one JSON object, exactly {"chart_type_evidence": "...", "chart_type": "..."}.
"""


def build_area_stacked_prompt(lang: str = "en") -> str:
    """Dựng prompt lượt phân loại lại area / bar bằng cây quyết định (tên hàm giữ cho tương thích).

    Args:
        lang: "en" | "vi".

    Returns:
        Prompt hoàn chỉnh (model trả JSON có khóa `chart_type_evidence`, `chart_type`).
    """
    return _BAR_AREA_RECHECK_VI if lang == "vi" else _BAR_AREA_RECHECK_EN


# ----------------------------------------------------------------------------------------------
# Lượt hỏi lại thông tin trục (opt-in, `agent.metadata_repair_rounds`)
# ----------------------------------------------------------------------------------------------
_AXIS_NAME_VI = {"x": "trục hoành (x)", "y": "trục tung bên trái (y)", "right_y": "trục tung bên phải"}
_AXIS_NAME_EN = {"x": "the horizontal (x) axis", "y": "the left vertical (y) axis", "right_y": "the right vertical axis"}
_AXIS_ISSUE_VI = {
    "missing": "Chưa đọc được mốc nào trên {axis}.",
    "not_numeric": "Mốc của {axis} phải là các số tăng hoặc giảm dần, lần đọc trước chưa đúng.",
    "no_value_axis": "Chưa thấy trục giá trị: trục x hoặc trục y phải có các mốc là số.",
    "confirm_right": "Lần đọc trước ghi có trục tung bên phải. Hãy nhìn mép phải biểu đồ để xác nhận có thật hay không.",
}
_AXIS_ISSUE_EN = {
    "missing": "No tick was read on {axis}.",
    "not_numeric": "The ticks of {axis} must be increasing or decreasing numbers; the previous reading was not.",
    "no_value_axis": "No value axis was found: the x axis or the y axis must have numeric ticks.",
    "confirm_right": "The previous reading reported a right vertical axis. Check the right edge of the chart to confirm it really exists.",
}

# Khối thêm khi phải xét lại loại biểu đồ: hỏi điều NHÌN THẤY, không hỏi thẳng tên loại (tránh model lặp lại nhãn cũ)
_TYPE_HEAD_VI = 'Lần đọc trước ghi loại biểu đồ là {chart_type}, có thể SAI. Thông tin trục cũng có vấn đề:'
_TYPE_HEAD_EN = "The previous reading said the chart type is {chart_type}, which may be WRONG. Its axes also have problems:"
_TYPE_KEYS_VI = """- "bar_series": tên các chuỗi dữ liệu vẽ bằng cột hoặc thanh (theo chú giải; không có chú giải thì gọi theo màu), tối đa 6; [] nếu không có.
- "line_series": tên các chuỗi dữ liệu vẽ bằng đường hoặc điểm đánh dấu rời, tối đa 6; [] nếu không có. KHÔNG tính đường lưới, đường trục, viền cột, đường trung bình tham chiếu, râu sai số.
- "has_bars": true chỉ khi "bar_series" có ít nhất một tên.
- "has_lines": true chỉ khi "line_series" có ít nhất một tên khác với các chuỗi trong "bar_series".
"""
_TYPE_KEYS_EN = """- "bar_series": names of the data series drawn as bars (from the legend; without a legend, name them by color), at most 6; [] if none.
- "line_series": names of the data series drawn as lines or separate point markers, at most 6; [] if none. Gridlines, axis lines, bar borders, reference average lines and error whiskers do NOT count.
- "has_bars": true only if "bar_series" has at least one name.
- "has_lines": true only if "line_series" has at least one name that is not in "bar_series".
"""

_AXIS_REPAIR_VI = """Hướng dẫn:
{head}
{issues}
Hãy nhìn lại ảnh và trả về MỘT đối tượng JSON đúng các khóa sau:
{type_keys}- "x_axis_label", "y_axis_label", "right_y_axis_label": tên trục in trên ảnh (chuỗi, "" nếu không có).
- "y_axis_tickers": các nhãn trên trục tung bên trái, từ dưới lên trên.
- "has_right_y_axis": true chỉ khi bên phải, NGOÀI vùng vẽ, có một cột mốc số cách đều nhau; số nằm cạnh điểm hay cột là nhãn số liệu, không tính. Ngược lại false.
- "right_y_axis_tickers": các nhãn trên trục tung bên phải, từ dưới lên trên.
- "x_axis_tickers": các nhãn trên trục hoành, từ trái sang phải.
{tick_rules}Chỉ ghi nhãn (số hoặc chữ) thật sự in trên ảnh, tối đa 20 mốc mỗi danh sách. Trục không tồn tại thì để danh sách rỗng [], KHÔNG tự suy ra.
Chỉ xuất đối tượng JSON.
"""

_AXIS_REPAIR_EN = """Instruction:
{head}
{issues}
Look at the image again and return ONE JSON object with exactly these keys:
{type_keys}- "x_axis_label", "y_axis_label", "right_y_axis_label": axis titles printed on the image (strings, "" if none).
- "y_axis_tickers": labels on the left vertical axis, bottom to top.
- "has_right_y_axis": true only if there is a column of evenly spaced numeric ticks on the right, OUTSIDE the plot area; numbers next to points or bars are data labels and do not count. Otherwise false.
- "right_y_axis_tickers": labels on the right vertical axis, bottom to top.
- "x_axis_tickers": labels on the horizontal axis, left to right.
{tick_rules}Only write labels that are really printed, at most 20 per list. If an axis does not exist, use an empty list []; do NOT infer it.
Only output the JSON object.
"""


def build_axis_repair_prompt(lang: str, chart_type: str, issues: list[dict[str, str]], check_type: bool = False) -> str:
    """Dựng prompt hỏi lại thông tin trục.

    Args:
        lang: "en" | "vi".
        chart_type: Loại biểu đồ trong metadata.
        issues: Kết quả `src.agent.metadata_check.find_axis_issues`.
        check_type: True = hỏi thêm `has_bars`, `has_lines` để xét lại loại biểu đồ (`needs_type_check`).

    Returns:
        Prompt hoàn chỉnh (model trả JSON các khóa trục + `has_right_y_axis`, thêm hai khóa trên khi `check_type`).
    """
    vi = lang == "vi"
    names, texts = (_AXIS_NAME_VI, _AXIS_ISSUE_VI) if vi else (_AXIS_NAME_EN, _AXIS_ISSUE_EN)
    lines = "\n".join("- " + texts[i["code"]].format(axis=names.get(i["axis"], "")) for i in issues)
    if check_type:
        head, type_keys = (_TYPE_HEAD_VI, _TYPE_KEYS_VI) if vi else (_TYPE_HEAD_EN, _TYPE_KEYS_EN)
    else:
        head = ("Ảnh là biểu đồ loại {chart_type}. Lần đọc trước thông tin trục có vấn đề:" if vi
                else "The image is a {chart_type}. The previous reading of its axes has problems:")
        type_keys = ""
    return (_AXIS_REPAIR_VI if vi else _AXIS_REPAIR_EN).format(
        head=head.format(chart_type=chart_type), issues=lines, type_keys=type_keys,
        tick_rules=TICK_RULES_VI if vi else TICK_RULES_EN)


def build_metadata_given_class_prompt(lang: str, chart_type: str, annotation_type: str) -> str:
    """Dựng prompt metadata cho lượt 2 của chế độ tách lời gọi (đã biết loại và ký hiệu số).

    Args:
        lang: "en" | "vi".
        chart_type: Loại biểu đồ đã xác định ở lượt 1 (nguyên văn model ghi).
        annotation_type: "annotated" | "unannotated".

    Returns:
        Prompt hoàn chỉnh (không yêu cầu ghi lại `chart_type`/`annotation_type`).
    """
    ann = "annotated" if str(annotation_type).strip().lower().startswith("annot") else "unannotated"
    if lang == "vi":
        return _GIVEN_CLASS_VI.format(chart_type=chart_type, annotation_type=ann, annotation_desc=_ANNOT_DESC_VI[ann])
    return _GIVEN_CLASS_EN.format(chart_type=chart_type, annotation_type=ann)


# ----------------------------------------------------------------------------------------------
# Chế độ HAI LƯỢT (`agent.two_step_metadata`): lượt 1 đọc chữ/số in trên ảnh, lượt 2 phân loại biểu đồ
# ----------------------------------------------------------------------------------------------
# Hộp bao tiêu đề và vùng chú giải (chỉ lượt 1 hỏi). Thang tương đối 0-1000 là quy ước gốc của Qwen3-VL/Qwen3.5,
# không phụ thuộc cỡ ảnh processor đưa vào model; Qwen2.5-VL vốn trả pixel tuyệt đối nên với model đó độ chính xác
# chưa biết. Hộp chú giải phải ôm cả ô màu bên trái chữ (tool cắt theo hộp này rồi mới tìm ô màu).
BBOX_LINE_VI = (
    '- "title_bbox" và "legend_bbox": hộp bao [x1, y1, x2, y2] của tiêu đề và của TOÀN BỘ vùng chú giải (gồm cả các ô màu '
    'bên trái chữ), tọa độ tương đối theo thang 0-1000: góc trên-trái ảnh là [0, 0], góc dưới-phải là [1000, 1000]. '
    'Không có tiêu đề hoặc chú giải thì ghi null.'
)
BBOX_LINE_EN = (
    '- "title_bbox" and "legend_bbox": bounding box [x1, y1, x2, y2] of the title and of the WHOLE legend area (including '
    'the color markers left of the text), in relative coordinates on a 0-1000 scale: the top-left corner of the image is '
    '[0, 0] and the bottom-right corner is [1000, 1000]. Use null if there is no title or legend.'
)

_READ_PROMPT_VI = """Hướng dẫn:
Bạn là mô hình ngôn ngữ thị giác có nhiệm vụ đọc ảnh biểu đồ dữ liệu.
Hãy ĐỌC các thông tin in trên ảnh và trả về MỘT đối tượng JSON với đúng các khóa dưới đây, không thêm khóa nào khác.

- "title": tiêu đề chính xác như hiển thị (giữ nguyên ngôn ngữ trên ảnh).
- "legend": danh sách chuỗi tên các mục chú giải (giữ nguyên chữ trên ảnh, không dùng dict), tối đa 15 mục.
- "highlevel_legend_categories" và "finegrained_legend_subcategories": nếu chú giải có phân cấp, liệt kê cả hai cấp.
- "legend_embedded": true nếu chú giải nằm trong vùng đồ thị; false nếu nằm ngoài.
""" + BBOX_LINE_VI + """
- "has_right_y_axis": true chỉ khi có trục tung phải theo đúng mô tả ở mục đọc trục bên dưới, ngược lại false.
- "x_axis_label", "y_axis_label", "right_y_axis_label", "color_bar_label": tên các trục (chuỗi, có thể rỗng).
- "y_axis_tickers", "right_y_axis_tickers", "x_axis_tickers", "color_bar_tickers", "radial_axis_tickers": các mốc trên trục (danh sách, có thể rỗng), tối đa 20 mốc mỗi danh sách. Chỉ ghi "right_y_axis_tickers" khi thật sự có trục tung phải (xem mục đọc trục bên dưới).

""" + AXIS_READING_VI + TICK_RULES_VI + """
Chỉ xuất đối tượng JSON.
"""

_READ_PROMPT_EN = """Instruction:
You are a vision-language model tasked with reading a data visualization chart image.
Read the information printed on the image and return it as a JSON dictionary using exactly the keys below, with no extra keys.

- "title": Exact chart title as shown.
- "legend": List or dictionary of all legend entries.
- "highlevel_legend_categories" and "finegrained_legend_subcategories": If the chart shows category hierarchy, list both, even if names overlap.
- "legend_embedded": true if legend is within the chart; false if outside.
""" + BBOX_LINE_EN + """
- "has_right_y_axis": true only if there is a right vertical axis as described below, false otherwise.
- "x_axis_label", "y_axis_label", "right_y_axis_label", "color_bar_label": Axis labels (strings). May be empty.
- "y_axis_tickers", "right_y_axis_tickers", "x_axis_tickers", "color_bar_tickers", "radial_axis_tickers": Tick values (List, at most 20 each). May be empty.
""" + RIGHT_AXIS_RULES_EN + TICK_RULES_EN + """Only output the JSON object.
"""

_TYPE_HEAD_STEP2_VI = """Hướng dẫn:
Bạn là mô hình ngôn ngữ thị giác có nhiệm vụ phân loại ảnh biểu đồ dữ liệu.
Hãy trả về MỘT đối tượng JSON với đúng các khóa dưới đây, không thêm khóa nào khác.
"""

_TYPE_HEAD_STEP2_EN = """Instruction:
You are a vision-language model tasked with classifying a data visualization chart image.
Return ONE JSON dictionary with exactly the keys below, with no extra keys.
"""

_READ_INFO_VI = "Thông tin đã đọc từ chính ảnh này ở lượt trước (để tham khảo, có thể thiếu hoặc sai; ảnh là căn cứ chính):"
_READ_INFO_EN = "Information already read from this same image (for reference, may be incomplete or wrong; the image is the ground truth):"
_MAX_INFO_ITEMS = 20


def _key_line(prompt: str, key: str) -> str:
    """Dòng mô tả khóa `key` trong prompt metadata một lượt.

    Args:
        prompt: Prompt gốc.
        key: Tên khóa.

    Returns:
        Dòng bắt đầu bằng `- "key":`.
    """
    return next(line for line in prompt.splitlines() if line.startswith(f'- "{key}":'))


def build_metadata_read_prompt(lang: str = "en") -> str:
    """Prompt lượt 1 của chế độ hai lượt: chỉ đọc tiêu đề, chú giải, tên trục và mốc trục.

    Args:
        lang: "en" | "vi".

    Returns:
        Prompt hoàn chỉnh.
    """
    return _READ_PROMPT_VI if lang == "vi" else _READ_PROMPT_EN


def build_metadata_type_prompt(lang: str = "en", read_info: dict[str, Any] | None = None, with_vocabulary: bool = True) -> str:
    """Prompt lượt 2 của chế độ hai lượt: evidence, loại biểu đồ, ký hiệu số, mô tả trực quan.

    Args:
        lang: "en" | "vi".
        read_info: JSON lượt 1 đọc được (None/rỗng = không chèn, khi lượt 1 hỏng).
        with_vocabulary: Nối danh sách tên loại biểu đồ (như prompt metadata một lượt).

    Returns:
        Prompt hoàn chỉnh.
    """
    vi = lang == "vi"
    base = METADATA_EXTRACTION_PROMPT_VI if vi else METADATA_EXTRACTION_PROMPT_EN
    keys = [_key_line(base, "chart_type_evidence")]
    if vi:
        keys.append(_VI_CHART_TYPE_LINE_NEW if with_vocabulary else _key_line(base, "chart_type"))
        keys += [ANNOTATION_RULE_VI, _VI_DESC_LINE_NEW]
    else:
        start = base.index('- "annotation_type":')
        keys += [_key_line(base, "chart_type"), base[start:base.index('- "visual_description":')].rstrip(),
                 _key_line(base, "visual_description")]
    blocks = [(_TYPE_HEAD_STEP2_VI if vi else _TYPE_HEAD_STEP2_EN) + "\n" + "\n".join(keys)]
    if read_info:
        info = {k: v[:_MAX_INFO_ITEMS] if isinstance(v, list) else v for k, v in read_info.items()}
        blocks.append((_READ_INFO_VI if vi else _READ_INFO_EN) + "\n" + json.dumps(info, ensure_ascii=False))
    if with_vocabulary:
        blocks.append(render_chart_type_guide_vi() if vi else _VOCAB_HINT_EN.format(vocab=chart_type_vocabulary(lang)))
        if USE_EVIDENCE_EXAMPLES:
            blocks.append(render_evidence_examples(lang))
    tail = _VI_TAIL if vi else "Only output the JSON object."
    return "\n\n".join(blocks) + "\n" + tail + "\n"
