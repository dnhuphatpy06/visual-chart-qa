"""Kho ví dụ Few-shot ICL tiếng Việt theo từng loại biểu đồ (chỉ chọn mẫu từ tập train)."""

from __future__ import annotations

ICL_EXAMPLES_BY_TYPE: dict[str, str] = {
    "bar": """VÍ DỤ MẪU CHO BIỂU ĐỒ CỘT (Bar Chart):
Câu hỏi: Nhiệt độ trung bình của Ohio vào tháng 8 (Aug) là bao nhiêu?
THOUGHT: Biểu đồ cột chồng không ghi sẵn số. Trước tiên cần cắt và đánh số chú giải để tìm màu đại diện của Ohio.
ACTION:
```python
legend_img, labeled_legend, bbox_mapping = annotate_legend(chart_image, legend=metadata.get("legend"))
display(labeled_legend)
```
OBSERVATION: Ảnh chú giải đã đánh số. Nhãn Ohio tương ứng với ô số 3.
THOUGHT: Trích xuất mã màu RGB của ô số 3 để xác định phân đoạn cột của Ohio.
ACTION:
```python
rgb = get_marker_rgb(legend_img, bbox_mapping, label_of_interest=3)
print("RGB Ohio:", rgb)
```
OBSERVATION: RGB Ohio: (251, 188, 6).
THOUGHT: Tìm đúng thanh cột có màu (251, 188, 6) tại nhãn trục "Aug".
ACTION:
```python
bar_bbox = get_bar(chart_image, rgb_of_interest=rgb, ticker_label="Aug", bar_orientation="vertical")
print("Bar bbox:", bar_bbox)
```
OBSERVATION: Đã xác định đúng phân đoạn cột cho Ohio tại tháng Aug.
THOUGHT: Quy đổi tọa độ pixel của thanh cột sang giá trị thực theo trục Y.
ACTION:
```python
val = compute_bar_height(chart_image, bar_bbox, bar_orientation="vertical", y_axis_tickers=metadata.get("y_axis_tickers"))
print("Giá trị đo được:", val)
```
OBSERVATION: Giá trị đo được: 37.5.
ANSWER: 37.5
TERMINATE
""",
    "line": """VÍ DỤ MẪU CHO BIỂU ĐỒ ĐƯỜNG (Line Chart):
Câu hỏi: Giá trị tỷ lệ tử vong của Zambia vào năm 2010 là bao nhiêu?
THOUGHT: Biểu đồ đường không ghi số trên từng điểm. Cần lấy mã màu đường Zambia và tìm điểm biên tương ứng với năm 2010 trên trục X.
ACTION:
```python
legend_img, labeled_legend, bbox_mapping = annotate_legend(chart_image, legend=metadata.get("legend"))
display(labeled_legend)
```
OBSERVATION: Đã xác định nhãn Zambia và lấy được màu đường tương ứng.
THOUGHT: Tìm tọa độ điểm dữ liệu của đường Zambia tại mốc "2010" và nội suy theo trục Y.
ACTION:
```python
axis_vals, axis_pixels = axis_localizer(chart_image, axis="y", axis_tickers=metadata.get("y_axis_tickers"))
pts = get_edgepoints(chart_image, rgb_of_interest=rgb, ticker_label="2010", lineplot_get_dot=True)
val = interpolate_pixel_to_value(pts[0][1], axis_vals, axis_pixels)
print("Giá trị nội suy:", round(val, 2))
```
OBSERVATION: Giá trị nội suy: 26.2.
ANSWER: 26.2
TERMINATE
""",
    "pie": """VÍ DỤ MẪU CHO BIỂU ĐỒ TRÒN (Pie Chart):
Câu hỏi: Tỷ lệ phần trăm của hạng mục PC là bao nhiêu?
THOUGHT: Biểu đồ tròn không in số phần trăm. Cần lấy mã màu của PC từ chú giải rồi tính tỉ lệ diện tích vùng màu đó trên toàn bộ biểu đồ.
ACTION:
```python
legend_img, labeled_legend, bbox_mapping = annotate_legend(chart_image, legend=metadata.get("legend"))
display(labeled_legend)
```
OBSERVATION: PC ứng với ô số 1.
THOUGHT: Lấy RGB của ô số 1, xóa chú giải/tiêu đề rồi tính tỉ lệ pixel của PC so với toàn biểu đồ.
ACTION:
```python
rgb = get_marker_rgb(legend_img, bbox_mapping, label_of_interest=1)
cleaned = clean_chart_image(chart_image, title=metadata.get("title"), legend=metadata.get("legend"))
_, total_area = compute_segment_area(cleaned, measure="pixels")
vis, pc_area = compute_segment_area(cleaned, filter_rgb=rgb, measure="pixels")
display(vis)
pct = arithmetic(pc_area, total_area, operation="percentage")
print("Tỷ lệ %:", round(pct, 2))
```
OBSERVATION: Tỷ lệ %: 40.05.
ANSWER: 40.05%
TERMINATE
""",
}


def retrieve_icl_example(chart_type: str) -> str:
    """Truy xuất ví dụ Few-shot ICL khớp với loại biểu đồ trích từ metadata."""
    ct = (chart_type or "").lower()
    if "bar" in ct and "radial" not in ct:
        return ICL_EXAMPLES_BY_TYPE["bar"]
    if "line" in ct or "area" in ct or "scatter" in ct:
        return ICL_EXAMPLES_BY_TYPE["line"]
    if "pie" in ct or "ring" in ct or "treemap" in ct:
        return ICL_EXAMPLES_BY_TYPE["pie"]
    return ""
