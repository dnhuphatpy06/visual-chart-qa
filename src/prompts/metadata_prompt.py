"""Prompt trích xuất Chart Metadata theo Phụ lục N.1.3 của ChartAgent, tinh chỉnh cho dữ liệu tiếng Việt."""

METADATA_EXTRACTION_PROMPT = """Bạn là mô hình ngôn ngữ thị giác chuyên phân tích hình ảnh biểu đồ dữ liệu.
Hãy phân tích ảnh biểu đồ đầu vào và trả về DUY NHẤT một đối tượng JSON hợp lệ với đúng các khóa sau:
- "chart_type": Loại biểu đồ, ví dụ "bar chart", "stacked bar chart", "line chart", "pie chart", "box plot", "area chart", "scatter plot", "radial bar chart", "combination chart".
- "title": Tiêu đề chính xác như hiển thị trên biểu đồ, giữ nguyên ngôn ngữ gốc trên ảnh.
- "legend": Danh sách chuỗi tên các mục chú giải trên biểu đồ, rỗng nếu không có.
- "legend_embedded": true nếu chú giải nằm bên trong vùng đồ thị, false nếu nằm bên ngoài.
- "x_axis_label": Nhãn trục ngang nếu có, ngược lại chuỗi rỗng.
- "y_axis_label": Nhãn trục dọc trái nếu có, ngược lại chuỗi rỗng.
- "right_y_axis_label": Nhãn trục dọc phải nếu có, ngược lại chuỗi rỗng.
- "x_axis_tickers": Danh sách các mốc giá trị trên trục ngang.
- "y_axis_tickers": Danh sách các mốc giá trị trên trục dọc trái.
- "annotation_type": Chỉ chọn một trong hai giá trị "annotated" hoặc "unannotated".
  * "annotated": giá trị số được in trực tiếp ngay trên hoặc sát các cột, miếng, điểm dữ liệu.
  * "unannotated": không in trực tiếp giá trị số trên hình khối, buộc phải gióng trục hoặc đo kích thước để suy ra số liệu.
- "chart_language": Ngôn ngữ chữ hiển thị trên ảnh biểu đồ, ví dụ "en", "vi", hoặc "mixed".
- "visual_description": Tóm tắt ngắn gọn cấu trúc trực quan của biểu đồ bằng tiếng Việt.

Chỉ xuất JSON thuần, không thêm giải thích ngoài JSON.
"""

QUESTION_TYPE_PROMPT_TEMPLATE = """Phân loại câu hỏi tiếng Việt sau về biểu đồ thành một trong hai loại:
- "numeric": Câu hỏi yêu cầu trích xuất con số cụ thể, đo đạc giá trị, đếm chính xác hoặc tính toán số học.
- "qualitative": Câu hỏi định tính hoặc nhận diện tổng thể không cần đo con số chính xác, ví dụ chọn đối tượng cao nhất, thấp nhất, màu sắc hoặc xu hướng chung.

Câu hỏi: {query}
Chỉ trả về JSON: {{"question_type": "numeric" hoặc "qualitative"}}
"""
