"""Prompt tiếng Việt cho các mô hình đối chứng Baseline (Zero-shot và Chain-of-Thought)."""

BASELINE_ZEROSHOT_VI = """Bạn là chuyên gia phân tích biểu đồ dữ liệu.
Hãy quan sát kỹ ảnh biểu đồ và trả lời câu hỏi sau bằng tiếng Việt một cách chính xác và ngắn gọn nhất.
- Nếu đáp án là con số, chỉ ghi giá trị số chính xác kèm đơn vị nếu câu hỏi yêu cầu.
- Nếu câu hỏi hỏi tên hạng mục, quốc gia hoặc thực thể có sẵn trên biểu đồ, giữ nguyên tên hiển thị chính xác.

Câu hỏi: {query}
Định dạng trả lời bắt buộc ở dòng cuối:
ANSWER: <câu trả lời ngắn gọn>
"""

BASELINE_COT_VI = """Bạn là chuyên gia phân tích dữ liệu giàu kinh nghiệm đọc biểu đồ.
Hãy phân tích ảnh biểu đồ theo từng bước logic bằng tiếng Việt:
1. Xác định loại biểu đồ, tiêu đề, chú giải và thang đo các trục.
2. Xác định chính xác phần tử dữ liệu liên quan đến câu hỏi.
3. Thực hiện đọc giá trị hoặc tính toán từng bước rõ ràng.
4. Kết luận câu trả lời ngắn gọn ở dòng cuối cùng theo đúng định dạng:
ANSWER: <câu trả lời ngắn gọn>

Câu hỏi: {query}
"""
