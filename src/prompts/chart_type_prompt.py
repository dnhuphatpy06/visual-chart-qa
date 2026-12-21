"""Prompt phân loại ảnh cắt từ báo cáo: có phải biểu đồ dữ liệu không, và nếu có thì thuộc loại nào (15 loại, rút gọn từ 18 loại của ChartX).

`bar_chart_num` được gộp vào `bar_chart` và `line_chart_num` gộp vào `line_chart`.
Ngoài 15 loại còn hai nhãn đặc biệt: `other_chart` (biểu đồ dữ liệu thật nhưng ngoài 15 loại, ví dụ scatter, bản đồ nhiệt địa lý)
và `not_chart` (không phải biểu đồ dữ liệu, kèm `non_chart_kind`) để pipeline loại bỏ ảnh cắt nhầm.
Prompt này KHÔNG phân loại annotated/unannotated: biểu đồ unannotated được tạo bằng cách
che chú thích số trên biểu đồ có chú thích (xem `question_gen_prompt.py`).
"""

from __future__ import annotations

import json
import re

CHART_TYPES: tuple[str, ...] = (
    "bar_chart",
    "line_chart",
    "pie_chart",
    "3D-Bar",
    "area_chart",
    "box",
    "bubble",
    "candlestick",
    "funnel",
    "histogram",
    "multi-axes",
    "radar",
    "rings",
    "rose",
    "treemap",
)

OTHER_CHART = "other_chart"
NOT_CHART = "not_chart"
# Các giá trị hợp lệ của `chart_type` ngoài CHART_TYPES.
SPECIAL_LABELS: tuple[str, ...] = (OTHER_CHART, NOT_CHART)

NON_CHART_KINDS: tuple[str, ...] = (
    "photo",
    "table",
    "diagram",
    "map",
    "screenshot",
    "equation",
    "logo_or_icon",
    "text_block",
    "other",
)

CHART_TYPE_PROMPT = """Bạn là mô hình ngôn ngữ thị giác chuyên phân loại ảnh cắt từ báo cáo.
Ảnh đầu vào được cắt tự động từ tài liệu nên có thể KHÔNG phải biểu đồ. Hãy làm theo hai bước.

BƯỚC 1. Xác định ảnh có phải biểu đồ dữ liệu không.
Biểu đồ dữ liệu là hình biểu diễn số liệu bằng các yếu tố trực quan (cột, đường, miếng, điểm, vùng, ô...) gắn với trục, nhãn hoặc chú giải.
KHÔNG phải biểu đồ dữ liệu (chọn chart_type = "not_chart" và ghi "non_chart_kind"):
- "photo": ảnh chụp, hình minh họa, tranh vẽ.
- "table": bảng số liệu hoặc bảng chữ (có dòng cột nhưng không có yếu tố vẽ biểu diễn giá trị).
- "diagram": sơ đồ khối, lưu đồ, sơ đồ tổ chức, sơ đồ quy trình, cây phả hệ, mô hình kiến trúc.
- "map": bản đồ địa lý thuần túy (nếu là bản đồ tô màu theo số liệu có chú giải giá trị thì vẫn tính là biểu đồ: dùng "other_chart").
- "screenshot": ảnh chụp màn hình, giao diện phần mềm, đoạn mã.
- "equation": công thức toán, ký hiệu.
- "logo_or_icon": logo, biểu tượng, hình trang trí.
- "text_block": khung văn bản, hộp trích dẫn, tiêu đề cách điệu.
- "other": không thuộc các loại trên.
Nếu ảnh bị cắt dở (chỉ thấy một phần biểu đồ, thiếu trục hoặc thiếu phần lớn dữ liệu) thì cũng chọn "not_chart" với non_chart_kind = "other".
Nếu ảnh gồm nhiều biểu đồ ghép lại (subplot) thì chọn "not_chart" với non_chart_kind = "other" và nêu rõ "ghép nhiều biểu đồ" trong reason.

BƯỚC 2. Nếu là biểu đồ dữ liệu, phân loại vào ĐÚNG MỘT trong 15 loại sau (dùng chính xác tên tiếng Anh bên trái):
- "bar_chart": biểu đồ cột/thanh 2D (đứng hoặc ngang, nhóm hoặc chồng), một trục giá trị.
- "line_chart": một hay nhiều đường nối các điểm theo trục hoành có thứ tự.
- "pie_chart": hình tròn đầy chia thành các miếng, không có lỗ ở giữa.
- "rings": biểu đồ vành khuyên (donut), giống pie nhưng rỗng ở giữa, có thể nhiều vòng.
- "rose": biểu đồ hoa hồng (Nightingale/polar area), các cung có góc bằng nhau nhưng bán kính khác nhau.
- "radar": biểu đồ mạng nhện, nhiều trục tỏa ra từ một tâm, giá trị nối thành đa giác.
- "area_chart": biểu đồ đường có tô kín vùng bên dưới đường (có thể xếp chồng).
- "3D-Bar": biểu đồ cột vẽ theo phối cảnh 3D (có chiều sâu/trục z).
- "box": biểu đồ hộp (box plot): hộp, đường trung vị, râu và các điểm ngoại lai.
- "bubble": biểu đồ phân tán trong đó mỗi điểm là hình tròn có kích thước thay đổi.
- "candlestick": biểu đồ nến tài chính, mỗi kỳ gồm thân nến và bóng trên/dưới (mở/cao/thấp/đóng).
- "funnel": biểu đồ phễu, các khối nằm ngang xếp chồng và thu hẹp dần từ trên xuống.
- "histogram": các cột liền sát nhau, không có khe hở, biểu diễn phân phối tần suất của biến liên tục.
- "multi-axes": kết hợp nhiều chuỗi (thường cột + đường) với từ hai trục tung khác nhau trở lên.
- "treemap": các hình chữ nhật lồng nhau, diện tích tỷ lệ với giá trị.
Nếu là biểu đồ dữ liệu nhưng KHÔNG thuộc loại nào trong 15 loại trên (ví dụ scatter plot không có kích thước điểm,
bản đồ tô màu theo số liệu, sankey, gantt, heatmap, word cloud có số liệu) thì chọn "other_chart" và ghi tên loại trong reason.
Không ép một biểu đồ ngoài danh sách vào loại gần giống nhất.

Quy tắc phân biệt các loại dễ nhầm:
- pie_chart và rings: có lỗ trống ở giữa thì là rings.
- pie_chart và rose: góc bằng nhau nhưng bán kính khác nhau thì là rose.
- bar_chart và histogram: cột liền sát nhau, trục hoành là khoảng giá trị liên tục thì là histogram.
- bar_chart và 3D-Bar: có phối cảnh 3D thì là 3D-Bar.
- line_chart và area_chart: có tô vùng dưới đường thì là area_chart.
- Cột + đường trên hai trục tung khác nhau thì là multi-axes, không phải bar_chart hay line_chart.

Chỉ trả về DUY NHẤT một đối tượng JSON hợp lệ, không dùng markdown, không thêm giải thích ngoài JSON:
{"chart_type": "<một trong 15 loại ở trên, hoặc \\"other_chart\\", hoặc \\"not_chart\\">", "non_chart_kind": "<chỉ khi not_chart, ngược lại để chuỗi rỗng>", "reason": "<tối đa 20 từ>"}
"""

CHART_TYPE_USER_PROMPT = "Hãy phân loại ảnh này."

_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


def parse_chart_type_response(text: str) -> dict:
    """Parse đầu ra của `CHART_TYPE_PROMPT`.

    Trả về dict có:
    - `chart_type`: một trong CHART_TYPES, "other_chart", "not_chart" hoặc "unknown" (đầu ra hỏng/không hợp lệ);
    - `is_chart`: True nếu là biểu đồ thuộc 15 loại; False nếu là "not_chart"; None nếu "unknown" (chưa kết luận);
      "other_chart" cũng là True (biểu đồ thật) nhưng pipeline có thể loại riêng vì ngoài phạm vi 15 loại;
    - `non_chart_kind`: một trong NON_CHART_KINDS khi `not_chart`, ngược lại chuỗi rỗng;
    - `reason`.
    Không ném lỗi khi đầu ra sai định dạng để pipeline có thể chạy lại hoặc bỏ qua mẫu.
    """
    result = {"chart_type": "unknown", "is_chart": None, "non_chart_kind": "", "reason": ""}
    match = _JSON_RE.search(text or "")
    if not match:
        return result
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return result
    if not isinstance(data, dict):
        return result
    chart_type = str(data.get("chart_type", "")).strip()
    by_lower = {t.lower(): t for t in (*CHART_TYPES, *SPECIAL_LABELS)}
    label = by_lower.get(chart_type.lower(), "unknown")
    result["chart_type"] = label
    result["is_chart"] = None if label == "unknown" else label != NOT_CHART
    if label == NOT_CHART:
        kind = str(data.get("non_chart_kind", "")).strip().lower()
        result["non_chart_kind"] = kind if kind in NON_CHART_KINDS else "other"
    result["reason"] = str(data.get("reason", "")).strip()
    return result
