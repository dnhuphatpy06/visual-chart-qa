"""Prompt sinh câu hỏi–đáp tiếng Việt cho biểu đồ cắt từ báo cáo/văn bản, mỗi ý định câu hỏi một prompt.

Nguyên tắc thiết kế: đáp án và mọi số liệu dùng để tính ra đáp án phải có BẰNG CHỨNG tường minh,
hoặc là chữ/số được in trên chính biểu đồ (nhãn dữ liệu), hoặc được nêu trong văn bản ngữ cảnh.
Model không được ước lượng bằng cách đo hay gióng trục, vì sai số đo sẽ làm đáp án chuẩn không đáng tin.
Phiên bản unannotated của một ảnh được tạo SAU, bằng cách che các chú thích số trên biểu đồ có chú thích,
nên prompt này chỉ chạy trên biểu đồ có chú thích (hoặc biểu đồ có số liệu trong ngữ cảnh), không phân loại annotated/unannotated.

Sáu ý định (theo thống kê ChartX): count, compare_diff, lookup, proportion, aggregate, extremum_rank.
Đầu vào của mỗi prompt: ảnh biểu đồ + caption + đoạn văn trước/sau (từ `src/data/pdf_context.py`).
Đầu ra: mảng JSON, mỗi phần tử có `question`, `answer`, `answer_kind`, `evidence`, ... (xem `_OUTPUT_FORMAT`).
"""

from __future__ import annotations

import json
import re

QUESTION_INTENTS: tuple[str, ...] = (
    "count",
    "compare_diff",
    "lookup",
    "proportion",
    "aggregate",
    "extremum_rank",
)

ANSWER_KINDS: tuple[str, ...] = ("numeric", "text")
EVIDENCE_SOURCES: tuple[str, ...] = ("image", "context")

_HEADER = """Bạn là chuyên gia xây dựng bộ câu hỏi đánh giá khả năng hiểu biểu đồ.
Bạn được cung cấp ẢNH một biểu đồ cắt từ một báo cáo, cùng văn bản xung quanh nó trong báo cáo.

Thông tin ngữ cảnh:
- Loại biểu đồ (có thể trống): <<CHART_TYPE>>
- Chú thích dưới/trên ảnh (caption): <<CAPTION>>
- Đoạn văn liền trước: <<CONTEXT_BEFORE>>
- Đoạn văn liền sau: <<CONTEXT_AFTER>>

Nhiệm vụ: viết tối đa <<N>> câu hỏi tiếng Việt thuộc ĐÚNG MỘT ý định được mô tả bên dưới.

NGUYÊN TẮC BẰNG CHỨNG (quan trọng nhất):
1. Đáp án và MỌI số liệu dùng để tính ra đáp án phải được VIẾT RÕ RÀNG ở một trong hai nơi:
   (a) "image": chữ hoặc số in trực tiếp trên ảnh biểu đồ (nhãn dữ liệu trên cột, điểm, miếng, ô; nhãn trục; chú giải);
   (b) "context": con số hoặc phát biểu nêu trong caption hoặc các đoạn văn, và chắc chắn nói về CHÍNH biểu đồ này
       (cùng đối tượng, cùng mốc thời gian, cùng đơn vị).
2. TUYỆT ĐỐI không ước lượng giá trị bằng cách gióng theo trục, đo độ cao cột, góc miếng hay diện tích.
   Nếu một giá trị cần dùng không được in trên ảnh và không có trong văn bản thì BỎ câu hỏi đó, đừng đoán.
3. Nếu số liệu trên ảnh và trong văn bản mâu thuẫn nhau, bỏ câu hỏi liên quan, không tự chọn bên nào.
4. Ghi trong "evidence" từng số liệu đã dùng, kèm nguồn ("image" hoặc "context"), đúng như được in/nêu.
   Phép tính dùng đúng các số này; đáp án phải khớp với chúng.

Quy tắc khác:
5. Không đưa đáp án hoặc số liệu cần tìm vào câu hỏi. Dùng tên nhãn, tên chuỗi, mốc thời gian đúng như chữ trên ảnh.
6. Câu hỏi phải tự đứng được: không viết "trong ảnh trên", "theo đoạn văn", "như đã nói ở trên".
7. Sau này các số in trên biểu đồ sẽ bị che để tạo phiên bản không chú thích. Vì vậy chỉ hỏi những đối tượng
   mà khi mất nhãn số vẫn còn nhận ra bằng trục, đường lưới, chú giải hoặc hình dạng; tránh thông tin chỉ có trong nhãn số.
8. Tránh hòa: không đặt câu hỏi mà hai đối tượng có giá trị bằng nhau khiến đáp án không duy nhất.
9. Đáp án số ghi kèm đơn vị đúng như trên biểu đồ (%, triệu đồng, nghìn tấn, ...). Đáp án chữ ghi đúng nhãn trên ảnh.
10. Nếu ảnh không phải biểu đồ dữ liệu, hoặc không đủ số liệu có bằng chứng để đặt câu hỏi thuộc ý định này, trả về [].
11. Các câu hỏi trong cùng một lần trả lời phải khác nhau về đối tượng được hỏi và về cách hỏi.
"""

_OUTPUT_FORMAT = """
Chỉ trả về DUY NHẤT một mảng JSON hợp lệ, không dùng markdown, không thêm giải thích ngoài JSON. Mỗi phần tử:
{
  "question": "<câu hỏi tiếng Việt>",
  "answer": "<đáp án ngắn gọn>",
  "answer_kind": "numeric" hoặc "text",
  "intent": "<<INTENT>>",
  "steps": "single" nếu chỉ cần một số liệu, "multi" nếu cần từ hai số liệu trở lên,
  "evidence": [
    {"item": "<nhãn/đối tượng/chuỗi và mốc, đúng như chữ trên ảnh>", "value": "<giá trị in/nêu, kèm đơn vị>", "source": "image" hoặc "context"}
  ],
  "calculation": "<phép tính hoặc suy luận ngắn từ evidence tới đáp án, tối đa 30 từ>"
}
"""

# Phần mô tả riêng cho từng ý định.
_INTENT_SPECS: dict[str, str] = {
    "count": """Ý ĐỊNH: count (đếm).
Hỏi số lượng phần tử trên biểu đồ thỏa một điều kiện. Đáp án luôn là SỐ NGUYÊN.
Các kiểu điều kiện nên dùng:
- Đếm theo ngưỡng: số cột/điểm/nhóm có giá trị lớn hơn hoặc nhỏ hơn một mốc. Mốc nên là số tròn, không trùng
  với giá trị nào trên biểu đồ, và mọi giá trị đem so với mốc đều phải được in trên ảnh.
- Đếm theo xu hướng: số kỳ mà giá trị tăng hoặc giảm so với kỳ trước (các giá trị in trên ảnh).
- Đếm theo so sánh với một đối tượng: số nhóm có giá trị cao hơn nhóm X.
- Đếm phần tử rời có thể đếm chắc chắn bằng mắt (ví dụ số điểm ngoại lai của box, số miếng, số cột), khi chúng rõ ràng và không chồng nhau.
Không hỏi "có bao nhiêu mục trong chú giải" hay đếm tất cả phần tử một cách tầm thường.
Không dùng "nhiều hơn bao nhiêu" (đó là ý định compare_diff).
answer_kind luôn là "numeric"; steps luôn là "multi". Với trường hợp đếm trực tiếp, "evidence" ghi các phần tử đã đếm.
Ví dụ: "Có bao nhiêu quý có doanh thu vượt 50 tỷ đồng?" -> "5".
""",
    "compare_diff": """Ý ĐỊNH: compare_diff (so sánh/chênh lệch giữa các đối tượng được nêu tên trong câu hỏi).
Có HAI kiểu con, cần có cả hai kiểu nếu số câu hỏi từ 2 trở lên:
(a) Độ chênh (answer_kind = "numeric"): "A nhiều/ít/cao/thấp hơn B bao nhiêu?", "Chênh lệch giữa A và B là bao nhiêu?".
    Đáp án là số kèm đơn vị, bằng hiệu của hai giá trị đã in/nêu.
(b) Chọn đối tượng (answer_kind = "text"): trong 2 hoặc 3 đối tượng do câu hỏi chỉ định, "đối tượng nào lớn hơn/nhỏ hơn/tăng nhanh hơn?".
    Đáp án là nhãn của đối tượng được chọn; mọi giá trị đem so sánh phải được in/nêu.
Khác với extremum_rank: tập đối tượng so sánh do CÂU HỎI chỉ định, không phải cực trị trên toàn biểu đồ.
Có thể so sánh giữa hai nhãn cùng một chuỗi, hai chuỗi tại cùng một mốc, hoặc cùng một đối tượng ở hai mốc thời gian.
steps luôn là "multi".
Ví dụ (a): "Doanh thu quý 4 cao hơn quý 1 bao nhiêu triệu đồng?" -> "30 triệu đồng".
Ví dụ (b): "Trong Facebook, Instagram và TikTok, nền tảng nào có tỷ lệ người dùng cao nhất ở nhóm 18-24 tuổi?" -> "TikTok".
""",
    "lookup": """Ý ĐỊNH: lookup (đọc một giá trị).
Hỏi giá trị tại MỘT nhãn, MỘT chuỗi, hoặc MỘT mốc thời gian được nêu tên. Không so sánh, không tính toán.
Giá trị này phải được in trên ảnh hoặc nêu trong văn bản. Phần lớn đáp án là SỐ kèm đơn vị (answer_kind = "numeric").
Có thể có tối đa một câu đáp án chữ: nêu một giá trị đã in và hỏi nhãn/mốc tương ứng ("vào tháng nào", "hạng mục nào"),
nhưng giá trị đó phải xuất hiện đúng một lần để đáp án duy nhất.
Nếu số liệu của một đối tượng chỉ có trong văn bản (ví dụ "doanh thu quý 3 đạt 120 tỷ" mà chart không in số), có thể hỏi đối tượng đó,
với bằng chứng nguồn "context". steps luôn là "single".
Đa dạng đối tượng: các câu hỏi nên lấy các nhãn hoặc chuỗi khác nhau, không hỏi hai lần cùng một cột.
Ví dụ: "Giá trị xuất khẩu gạo năm 2021 là bao nhiêu triệu USD?" -> "3200 triệu USD".
""",
    "proportion": """Ý ĐỊNH: proportion (tỷ lệ phần trăm/cấu phần).
Hỏi về phần trăm hoặc tỷ trọng của một phần trong tổng.
Các kiểu nên dùng:
- Đọc tỷ lệ của một miếng/ô/cột chồng đã in phần trăm trên ảnh (pie, rings, treemap, rose, cột chồng 100%) -> đáp án số, ví dụ "25%".
- Tính tỷ lệ của một giá trị đã in so với tổng các giá trị đã in (cần hai giá trị trở lên; tổng có thể in sẵn hoặc cộng từ các phần đã in)
  -> đáp án số, làm tròn tối đa một chữ số thập phân. Chỉ hỏi khi toàn bộ các phần cấu thành tổng đều được in.
- Chọn đối tượng theo tỷ lệ: "nhóm nào chiếm tỷ trọng lớn nhất/nhỏ nhất ở năm X?" -> đáp án chữ (tối đa một câu).
Không đặt câu hỏi phần trăm khi biểu đồ không có khái niệm "tổng" hợp lý để tính tỷ trọng (ví dụ đường nhiệt độ theo ngày).
Ví dụ: "Phương tiện đường bộ chiếm bao nhiêu phần trăm tổng lượng vận chuyển?" -> "45%".
""",
    "aggregate": """Ý ĐỊNH: aggregate (tổng hợp/thống kê trên nhiều giá trị).
Hỏi kết quả của một phép tính trên TỪ HAI GIÁ TRỊ TRỞ LÊN: tổng, trung bình, trung vị, khoảng biến thiên (max - min),
hoặc tỷ số giữa hai đại lượng. TẤT CẢ giá trị đưa vào phép tính phải được in trên ảnh hoặc nêu trong văn bản.
Nêu rõ phạm vi cần tính trong câu hỏi (những nhãn nào, giai đoạn nào), để đáp án duy nhất.
Phần lớn đáp án là SỐ (answer_kind = "numeric"). Có thể có tối đa một câu đáp án chữ,
ví dụ "nhóm nào có mức trung bình thấp nhất" khi biểu đồ có nhiều chuỗi.
Chọn tập giá trị sao cho kết quả không quá lẻ; làm tròn tối đa một chữ số thập phân.
Chỉ dùng thống kê mà biểu đồ in đủ dữ liệu để tính: không hỏi khoảng tứ phân vị hoặc trung vị của box nếu các mốc đó không in số.
Ghi đủ các giá trị đã cộng/lấy trung bình trong "evidence", phép tính trong "calculation". steps luôn là "multi".
Ví dụ: "Tổng doanh thu của ba quý đầu năm là bao nhiêu tỷ đồng?" -> "120 tỷ đồng".
""",
    "extremum_rank": """Ý ĐỊNH: extremum_rank (cực trị/xếp hạng trên toàn biểu đồ hoặc trong một chuỗi).
Hỏi đối tượng có giá trị cao nhất, thấp nhất, hoặc đứng hạng thứ hai/thứ ba. Phần lớn đáp án là NHÃN (answer_kind = "text").
Mở đầu bằng "Nhóm/Năm/Quốc gia/Hạng mục nào ...". Với câu "Năm nào/Tháng nào", đáp án là nhãn thời gian đúng như trên ảnh.
Có thể có tối đa một câu đáp án SỐ: "Giá trị cao nhất/thấp nhất của ... là bao nhiêu?" (answer_kind = "numeric").
Để xác định cực trị phải CÓ ĐỦ giá trị đã in của các đối tượng trong phạm vi hỏi, và cực trị đó duy nhất, hơn hẳn hạng kế tiếp.
Thứ hạng hỏi không sâu quá hạng ba. Nếu biểu đồ có nhiều chuỗi, chỉ rõ chuỗi hoặc mốc cần xét trong câu hỏi.
"evidence" liệt kê các giá trị đem ra so sánh (ít nhất giá trị của đối tượng được chọn và đối tượng kế tiếp).
steps là "multi" (phải xem nhiều giá trị mới biết cực trị), trừ khi cả biểu đồ chỉ có hai phần tử.
Ví dụ: "Quốc gia nào có số lượng sinh viên tốt nghiệp nhiều nhất năm 2021?" -> "Pháp".
""",
}

QUESTION_GEN_PROMPTS: dict[str, str] = {
    intent: _HEADER + "\n" + spec + _OUTPUT_FORMAT.replace("<<INTENT>>", intent)
    for intent, spec in _INTENT_SPECS.items()
}


def build_question_gen_prompt(
    intent: str,
    *,
    caption: str = "",
    context_before: str = "",
    context_after: str = "",
    chart_type: str = "",
    n_questions: int = 3,
) -> str:
    """Dựng prompt hoàn chỉnh cho một ý định; ảnh được gửi kèm tin nhắn dưới dạng ảnh."""
    if intent not in QUESTION_GEN_PROMPTS:
        raise ValueError(f"Ý định không hợp lệ: {intent!r}. Hợp lệ: {QUESTION_INTENTS}")
    prompt = QUESTION_GEN_PROMPTS[intent]
    for key, value in {
        "<<CHART_TYPE>>": chart_type or "(chưa biết)",
        "<<CAPTION>>": caption or "(không có)",
        "<<CONTEXT_BEFORE>>": context_before or "(không có)",
        "<<CONTEXT_AFTER>>": context_after or "(không có)",
        "<<N>>": str(n_questions),
    }.items():
        prompt = prompt.replace(key, value)
    return prompt


_JSON_RE = re.compile(r"\[.*\]", re.DOTALL)


def _clean_evidence(raw) -> list[dict]:
    """Giữ các mục bằng chứng đủ `item`, `value` và `source` hợp lệ."""
    if not isinstance(raw, list):
        return []
    out = []
    for e in raw:
        if not isinstance(e, dict):
            continue
        item, value = str(e.get("item", "")).strip(), str(e.get("value", "")).strip()
        source = str(e.get("source", "")).strip().lower()
        if item and value and source in EVIDENCE_SOURCES:
            out.append({"item": item, "value": value, "source": source})
    return out


def parse_question_gen_response(text: str, intent: str) -> list[dict]:
    """Parse mảng JSON do model trả về.

    Loại phần tử thiếu `question`/`answer` hoặc KHÔNG có bằng chứng hợp lệ (mỗi câu phải có ít nhất một mục
    `evidence` với nguồn "image" hoặc "context"). Không ném lỗi khi sai định dạng: trả về danh sách rỗng
    để pipeline bỏ qua ảnh đó.
    """
    match = _JSON_RE.search(text or "")
    if not match:
        return []
    try:
        items = json.loads(match.group(0))
    except json.JSONDecodeError:
        return []
    if not isinstance(items, list):
        return []
    out: list[dict] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        question = str(item.get("question", "")).strip()
        answer = str(item.get("answer", "")).strip()
        evidence = _clean_evidence(item.get("evidence"))
        if not question or not answer or not evidence:
            continue
        kind = str(item.get("answer_kind", "")).strip().lower()
        out.append(
            {
                "question": question,
                "answer": answer,
                "answer_kind": kind if kind in ANSWER_KINDS else ("numeric" if re.search(r"\d", answer) else "text"),
                "intent": intent,
                "steps": item.get("steps") if item.get("steps") in ("single", "multi") else "multi",
                "evidence": evidence,
                "calculation": str(item.get("calculation", "")).strip(),
            }
        )
    return out
