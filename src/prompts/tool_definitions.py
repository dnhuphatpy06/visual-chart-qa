"""Định nghĩa công cụ đưa vào prompt của agent (Tool Definitions Prompt, Appendix N.1.2 của paper).

Mỗi công cụ được mô tả dạng dữ liệu (`ToolDoc`) gồm chữ ký, mô tả EN/VI, tham số, giá trị trả về và
ví dụ; hàm `render_tool_definitions` dựng thành khối ```python ...``` giống N.1.2. Cách lưu dạng dữ liệu
cho phép:
- Chọn ngôn ngữ (EN bám nguyên văn paper, VI là bản dịch).
- Chỉ đưa các tool liên quan tới loại biểu đồ (`tool_definitions: relevant` trong config) để rút ngắn
  prompt cho model 7B; mặc định đưa đủ 16 tool như paper.
- Thêm 2 tool ảnh cơ bản (crop/zoom) cho ablation E5.
- `get_heatmap_cells`, `get_ring_sectors` (paper không có) thuộc nhóm `EXTRA_GROUPS`: chỉ đưa vào prompt khi biểu đồ
  là heatmap / pie, để prompt của các loại khác giữ đúng 16 tool.

Khác paper: chữ ký được chỉnh để KHỚP với cài đặt thật trong src/tools (vd `get_radial` trả về
`RadialSegment` vừa là bbox vừa mang contour; `analyze_radial_geometry` nhận thêm `ticker_label`
cho radar; tham số tùy chọn có giá trị mặc định).

Usage:
    from src.prompts.tool_definitions import render_tool_definitions
    print(render_tool_definitions(lang="en", toolset="chart"))
    print(render_tool_definitions(lang="vi", toolset="chart", chart_family="bar"))
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ToolDoc:
    """Mô tả một công cụ cho prompt.

    Attributes:
        name: Tên hàm.
        group: Nhóm hiển thị ("universal", "pie_treemap", "bar", "box", "line_area_scatter", "radial", "heatmap",
            "basic").
        signature: Chữ ký hàm (kèm kiểu trả về).
        desc_en / desc_vi: Mô tả chức năng.
        args: Danh sách (tên, mô tả EN, mô tả VI).
        returns_en / returns_vi: Mô tả giá trị trả về.
        example: Đoạn code ví dụ (giữ nguyên giữa hai ngôn ngữ).
    """

    name: str
    group: str
    signature: str
    desc_en: str
    desc_vi: str
    args: tuple[tuple[str, str, str], ...]
    returns_en: str
    returns_vi: str
    example: str
    families: tuple[str, ...] = field(default_factory=tuple)


_GROUP_TITLES = {
    "universal": ("Universal Tools", "Công cụ dùng chung (Universal Tools)"),
    "pie_treemap": ("Chart-specific Tools\nPie Chart | Treemap", "Công cụ chuyên biệt\nBiểu đồ tròn | Treemap"),
    "bar": ("Bar Chart", "Biểu đồ cột"),
    "box": ("Box Plot", "Biểu đồ hộp"),
    "line_area_scatter": ("Line | Area | Scatter Plots", "Biểu đồ đường | miền | phân tán"),
    "radial": ("Radial Bar Plot | Radar", "Biểu đồ cột cực | Radar"),
    "heatmap": ("Heatmap", "Bản đồ nhiệt"),
    "ring": ("Pie | Donut / Ring", "Biểu đồ tròn | vành khuyên"),
    "basic": ("Basic Image Tools", "Công cụ ảnh cơ bản"),
}

# Nhóm ngoài 16 tool của paper: chỉ đưa vào prompt cho đúng họ biểu đồ
EXTRA_GROUPS = ("heatmap", "ring")

TOOL_DOCS: tuple[ToolDoc, ...] = (
    # ------------------------------------------------------------------ Universal
    ToolDoc(
        "annotate_legend", "universal",
        "def annotate_legend(image: PIL.Image.Image, legend: list[str] | None = None) -> tuple[PIL.Image.Image, PIL.Image.Image, dict[int, tuple[str, tuple[int,int,int,int]]]]:",
        "Detects legend coordinates, crops the legend, and annotates it with numeric labels.",
        "Dò vị trí chú giải (legend), cắt vùng chú giải và đánh số từng mục.",
        (("image (PIL.Image.Image)", "Input chart image", "Ảnh biểu đồ đầu vào"),
         ("legend (list[str] or None)", "Legend strings (e.g. metadata['legend'])", "Danh sách tên mục chú giải (vd metadata['legend'])")),
        "legend_image (PIL.Image.Image): Cropped legend image\nlabeled_legend (PIL.Image.Image): Annotated legend image with numeric label mappings\nbbox_mapping (dict[int, (str, (int,int,int,int))]): Maps numeric labels to (text, bounding box [x_min,y_min,x_max,y_max]).",
        "legend_image: ảnh chú giải đã cắt\nlabeled_legend: ảnh chú giải đã đánh số\nbbox_mapping: ánh xạ số -> (chữ, hộp [x_min,y_min,x_max,y_max]).",
        'legend_image, labeled_legend, bbox_mapping = annotate_legend(chart_image, legend=metadata.get("legend"))\ndisplay(labeled_legend)\nprint(bbox_mapping)',
    ),
    ToolDoc(
        "get_marker_rgb", "universal",
        "def get_marker_rgb(image: PIL.Image.Image, bbox_mapping: dict, text_of_interest: str | None = None, label_of_interest: int | None = None, distance_between_text_and_marker: int = 5) -> tuple[int, int, int]:",
        "Retrieves the dominant RGB color of a legend marker, either by label (from an annotated legend image) or by associated text (fuzzy matching).",
        "Lấy màu RGB chủ đạo của ký hiệu chú giải theo số nhãn (từ annotate_legend) hoặc theo chữ (so khớp mờ).",
        (("image (PIL.Image.Image)", "Legend image returned by annotate_legend (or the full chart)", "Ảnh chú giải trả về từ annotate_legend (hoặc cả biểu đồ)"),
         ("bbox_mapping (dict)", "Mapping returned by annotate_legend", "Ánh xạ trả về từ annotate_legend"),
         ("text_of_interest (str, optional)", "Legend text whose marker color should be retrieved", "Chữ của mục chú giải cần lấy màu"),
         ("label_of_interest (int, optional)", "Label number in bbox_mapping, starting from 1 as drawn on labeled_legend", "Số nhãn trong bbox_mapping, bắt đầu từ 1 như số ghi trên labeled_legend"),
         ("distance_between_text_and_marker (int)", "Approximate pixel distance between text and marker (default 5)", "Khoảng cách xấp xỉ (pixel) giữa chữ và ký hiệu (mặc định 5)")),
        "tuple[int, int, int]: The (R, G, B) color of the detected marker.",
        "tuple[int, int, int]: màu (R, G, B) của ký hiệu.",
        'rgb = get_marker_rgb(legend_image, bbox_mapping, text_of_interest="Rock")\nrgb = get_marker_rgb(legend_image, bbox_mapping, label_of_interest=5)\nprint("Detected RGB color:", rgb)',
    ),
    ToolDoc(
        "clean_chart_image", "universal",
        "def clean_chart_image(image: PIL.Image.Image, title: str | None = None, legend: list[str] | None = None) -> PIL.Image.Image:",
        "Cleans a chart image by removing the title and legend (painted with the background color) so that pixel counting is not polluted.",
        "Làm sạch ảnh: xóa tiêu đề và chú giải (tô màu nền) để việc đếm pixel không bị nhiễu.",
        (("image (PIL.Image.Image)", "Input chart image", "Ảnh biểu đồ"),
         ("title (str or None)", "Title to remove (None to skip)", "Tiêu đề cần xóa (None = bỏ qua)"),
         ("legend (list[str] or None)", "Legend strings to remove (None to skip)", "Các mục chú giải cần xóa (None = bỏ qua)")),
        "cleaned_image (PIL.Image.Image): Cleaned chart image",
        "cleaned_image: ảnh đã làm sạch",
        'cleaned_image = clean_chart_image(chart_image, title=metadata.get("title"), legend=metadata.get("legend"))\ndisplay(cleaned_image)',
    ),
    ToolDoc(
        "segment_and_mark", "universal",
        'def segment_and_mark(image: PIL.Image.Image, segmentation_model: str = "SAM", min_area: int = 5000, iou_thresh_unique: float = 0.9, iou_thresh_composite: float = 0.98, white_ratio_thresh: float = 0.95, remove_background_color: bool = False) -> tuple[PIL.Image.Image, list[dict]]:',
        "Segments the image (Segment Anything, or 'color' for color-based segmentation) and filters small, duplicate, composite and background-dominated masks. Returns a labeled image with drawn contours and numbered labels, plus the cleaned masks (each mask: 'segmentation', 'area', 'bbox' [x,y,w,h], 'label', 'rgb').",
        "Phân đoạn ảnh (SAM, hoặc 'color' = phân đoạn theo màu) và lọc mask nhỏ/trùng/ghép/toàn nền. Trả ảnh có viền + số nhãn và danh sách mask (mỗi mask: 'segmentation', 'area', 'bbox' [x,y,w,h], 'label', 'rgb').",
        (("image (PIL.Image.Image)", "Input chart image", "Ảnh biểu đồ"),
         ("segmentation_model (str)", '"SAM" (default) or "color"', '"SAM" (mặc định) hoặc "color"'),
         ("min_area (int)", "Minimum pixel area to keep a mask (5000 default, capped relative to image size)", "Diện tích tối thiểu (mặc định 5000, tự giảm theo kích thước ảnh)"),
         ("iou_thresh_unique (float)", "IoU threshold for duplicate removal (0.9)", "Ngưỡng IoU loại mask trùng (0.9)"),
         ("iou_thresh_composite (float)", "IoU threshold for composite mask removal (0.98)", "Ngưỡng IoU loại mask ghép (0.98)"),
         ("white_ratio_thresh (float)", "White pixel ratio to discard mask (0.95)", "Tỉ lệ pixel trắng để loại mask (0.95)"),
         ("remove_background_color (bool)", "If True, remove background-colored pixels", "True = bỏ pixel màu nền")),
        "labeled_image (PIL.Image.Image): Segmented image with contours and numeric labels\ncleaned_masks (list[dict]): Cleaned segmentation masks",
        "labeled_image: ảnh có viền và số nhãn\ncleaned_masks: danh sách mask đã lọc",
        'labeled_image, masks = segment_and_mark(chart_image)\ndisplay(labeled_image)\nprint(f"Total masks: {len(masks)}")',
    ),
    ToolDoc(
        "axis_localizer", "universal",
        'def axis_localizer(image: PIL.Image.Image, axis: str = "y", axis_threshold: float = 0.2, axis_tickers: list | None = None) -> tuple[list[float], list[int]]:',
        "Localizes the specified axis ('x', 'y' = left y-axis, or 'right_y') by detecting its numeric tick values with OCR (Tesseract + EasyOCR) and mapping them to pixel positions. Only for NUMERIC ticks: on an x-axis with text or date labels it raises an error (locate those with ticker_label).",
        "Định vị trục ('x', 'y' = trục dọc trái, 'right_y' = trục dọc phải) bằng OCR các mốc số và ánh xạ sang vị trí pixel. Chỉ dùng cho mốc SỐ: trục x ghi chữ hoặc ngày tháng thì báo lỗi (định vị các nhãn đó bằng ticker_label).",
        (("image (PIL.Image.Image)", "Input chart image", "Ảnh biểu đồ"),
         ("axis (str)", "'x', 'y' or 'right_y'", "'x', 'y' hoặc 'right_y'"),
         ("axis_threshold (float)", "Fraction of the image scanned for tick labels (0.2 default)", "Tỉ lệ ảnh quét tìm mốc trục (mặc định 0.2)"),
         ("axis_tickers (list or None)", "Optional tick strings (e.g. metadata['y_axis_tickers']) to improve matching", "Danh sách mốc trục đọc sẵn (vd metadata['y_axis_tickers'])")),
        "axis_values (list[float]): Detected numeric tick values (e.g., [0, 200, 400, 600])\naxis_pixel_positions (list[int]): Corresponding pixel positions (e.g., [950, 850, 750, 650])",
        "axis_values: giá trị các mốc (vd [0, 200, 400, 600])\naxis_pixel_positions: vị trí pixel tương ứng (vd [950, 850, 750, 650])",
        'axis_values, axis_pixel_positions = axis_localizer(chart_image, axis="y", axis_tickers=metadata.get("y_axis_tickers"))\nprint(axis_values, axis_pixel_positions)',
    ),
    ToolDoc(
        "interpolate_pixel_to_value", "universal",
        "def interpolate_pixel_to_value(pixel: float, axis_values: list[float], axis_pixel_positions: list[int]) -> float:",
        "Maps a pixel coordinate to its axis value by linear interpolation between known ticks and their pixel positions.",
        "Quy đổi tọa độ pixel sang giá trị trục bằng nội suy tuyến tính giữa các mốc đã biết.",
        (("pixel (float)", "Pixel coordinate to map", "Tọa độ pixel"),
         ("axis_values (list[float])", "Numeric tick values", "Giá trị các mốc"),
         ("axis_pixel_positions (list[int])", "Pixel positions of the ticks", "Vị trí pixel các mốc")),
        "float: Interpolated axis value",
        "float: giá trị nội suy",
        "val = interpolate_pixel_to_value(800, [0, 200, 400, 600], [950, 850, 750, 650])\nprint(val)  # 300.0",
    ),
    ToolDoc(
        "arithmetic", "universal",
        'def arithmetic(a: float, b: float, operation: str = "percentage") -> float:',
        'Performs an arithmetic operation: "add", "subtract", "multiply", "divide", "percentage" (a / b * 100), "ratio", "percentage_change" ((a - b) / b * 100), "average".',
        'Phép tính số học: "add", "subtract", "multiply", "divide", "percentage" (a / b * 100), "ratio", "percentage_change" ((a - b) / b * 100), "average".',
        (("a (float)", "First operand", "Toán hạng thứ nhất"),
         ("b (float)", "Second operand", "Toán hạng thứ hai"),
         ("operation (str)", "Operation name", "Tên phép tính")),
        "float: Result (ValueError on unsupported operation or division by zero)",
        "float: kết quả (ValueError nếu phép tính không hỗ trợ hoặc chia cho 0)",
        'result = arithmetic(300, 1200, operation="percentage")\nprint("Percentage:", result)  # 25.0',
    ),
    # ------------------------------------------------------------------ Pie / treemap
    ToolDoc(
        "compute_segment_area", "pie_treemap",
        'def compute_segment_area(image: PIL.Image.Image, filter_rgb: tuple[int,int,int] | None = None, measure: str = "pixels", masks: list | None = None, filter_segment: list[int] | None = None) -> tuple[PIL.Image.Image, int]:',
        "Computes the area of a chart segment by (1) counting discrete visual elements of a color, (2) counting pixels of a color, or (3) counting pixels of segments selected by label ID. Commonly used for pie charts, donut/ring charts and treemaps. With filter_rgb=None and no masks it returns the area of the whole chart (all non-background pixels), which is the denominator for percentages.",
        "Tính diện tích một phân đoạn bằng (1) đếm phần tử rời theo màu, (2) đếm pixel theo màu, hoặc (3) đếm pixel của các mask theo số nhãn. Dùng cho biểu đồ tròn/vành khuyên/treemap. filter_rgb=None và không có masks: trả diện tích toàn biểu đồ (mẫu số khi tính phần trăm).",
        (("image (PIL.Image.Image)", "Input chart image (cleaned with clean_chart_image if necessary)", "Ảnh biểu đồ (nên làm sạch trước bằng clean_chart_image)"),
         ("filter_rgb (tuple or None)", "RGB values to filter by; None = full chart", "Màu cần lọc; None = toàn biểu đồ"),
         ("measure (str)", '"pixels" or "discrete-dots"', '"pixels" hoặc "discrete-dots"'),
         ("masks (list, optional)", "Masks from segment_and_mark", "Mask từ segment_and_mark"),
         ("filter_segment (list[int], optional)", "Mask label numbers to include", "Các số nhãn mask cần tính")),
        "visualization (PIL.Image.Image): Image with the measured area highlighted\nint: Computed area (pixels or number of dots)",
        "visualization: ảnh tô sáng vùng được đo\nint: diện tích (pixel hoặc số chấm)",
        'vis, total = compute_segment_area(cleaned_image, measure="pixels")\nvis, part = compute_segment_area(cleaned_image, filter_rgb=(255, 0, 0), measure="pixels")\nprint(arithmetic(part, total, "percentage"))\nlabeled_img, masks = segment_and_mark(cleaned_image)\nvis, area = compute_segment_area(cleaned_image, measure="pixels", masks=masks, filter_segment=[3, 5, 7])',
    ),
    # ------------------------------------------------------------------ Pie / ring (đo theo góc, đồ án thêm)
    ToolDoc(
        "get_ring_sectors", "ring",
        "def get_ring_sectors(image: PIL.Image.Image, legend: list[str] | None = None) -> tuple[PIL.Image.Image, list]:",
        "Measures the percentage of EVERY sector of a pie or donut chart, separately for each ring (and each donut when there are several), by the sector angle, and names the sectors from the legend. One call answers percentage, difference, sum and counting questions. Pass the original chart image, not a cleaned one.",
        "Đo phần trăm MỌI múi của biểu đồ tròn / vành khuyên, riêng từng vành (và từng hình khi có nhiều), theo góc múi, và đặt tên múi theo chú giải. Một lần gọi đủ cho câu hỏi tỉ lệ, hiệu, tổng, đếm. Truyền ảnh biểu đồ gốc, không truyền ảnh đã làm sạch.",
        (("image (PIL.Image.Image)", "Original chart image (with its legend)", "Ảnh biểu đồ gốc (còn chú giải)"),
         ("legend (list[str] or None)", "Legend strings (metadata['legend'])", "Tên mục chú giải (metadata['legend'])")),
        "visualization (PIL.Image.Image): rings and sector borders with their percentages\nrings (list): rings[i] = {'position': 'outer'/'inner'/'left chart'..., 'text': words printed on that ring or in its center, 'values': {legend name: percent of that ring}}",
        "visualization: ảnh vẽ các vành, ranh giới múi và phần trăm\nrings (list): rings[i] = {'position': 'outer'/'inner'/'left chart'..., 'text': chữ in trên vành hoặc ở tâm, 'values': {tên mục: phần trăm của vành đó}}",
        "vis, rings = get_ring_sectors(chart_image, legend=metadata.get('legend'))\ndisplay(vis)\nprint(rings)\nprint(rings[0]['values'])",
    ),
    # ------------------------------------------------------------------ Bar
    ToolDoc(
        "get_bar", "bar",
        'def get_bar(image: PIL.Image.Image, rgb_of_interest: tuple[int,int,int] | None = None, ticker_label: str | None = None, segmentation_model: str = "SAM", bar_orientation: str = "vertical") -> tuple[int, int, int, int] | None:',
        "Detects and returns the bounding box of the bar that matches a color and/or axis label: segments bar regions, filters by color, locates the axis label with OCR and selects the bar at that label. Raises an error (with the colors found) instead of returning a wrong bar. Without ticker_label it returns the largest bar and PRINTS every bar found (use it to count or to find the tallest/shortest). Shows a verification image with the chosen bar.",
        "Tìm hộp bao của thanh cột khớp màu và/hoặc nhãn trục: phân đoạn các thanh, lọc theo màu, định vị nhãn trục bằng OCR và chọn thanh tại nhãn đó. Không có thanh phù hợp thì báo lỗi (kèm màu tìm được) thay vì trả thanh sai. Không truyền ticker_label thì trả thanh lớn nhất và IN RA mọi thanh tìm được (dùng để đếm, tìm thanh cao/thấp nhất). Hiển thị ảnh kiểm chứng thanh được chọn.",
        (("image (PIL.Image.Image)", "Input chart image", "Ảnh biểu đồ"),
         ("rgb_of_interest (tuple, optional)", "RGB color of target bar", "Màu thanh cần tìm"),
         ("ticker_label (str, optional)", "Axis label text of interest (category on the x-axis, or y-axis for horizontal bars). When quarters/months repeat under year labels, include the year: 'Quý 3/2024'", "Nhãn hạng mục trên trục. Quý/tháng lặp lại dưới các nhãn năm thì ghi kèm năm: 'Quý 3/2024'"),
         ("segmentation_model (str)", '"SAM" (default) or "color"', '"SAM" (mặc định) hoặc "color"'),
         ("bar_orientation (str)", '"vertical", "horizontal", or "vertical-right" (bar measured on the right y-axis)', '"vertical", "horizontal" hoặc "vertical-right" (đo theo trục phải)')),
        "tuple[int,int,int,int]: Bounding box (x, y, w, h); raises ValueError if no bar matches the color at that label",
        "tuple[int,int,int,int]: hộp (x, y, w, h); báo ValueError nếu không có thanh đúng màu tại nhãn đó",
        'bbox = get_bar(chart_image, rgb_of_interest=(100, 128, 45), ticker_label="2016")\nprint(bbox)  # e.g., (50, 100, 30, 200)',
    ),
    ToolDoc(
        "compute_bar_height", "bar",
        'def compute_bar_height(image: PIL.Image.Image, bar_of_interest: tuple[int,int,int,int], bar_orientation: str = "vertical", axis_threshold: float = 0.15, x_axis_tickers: list | None = None, y_axis_tickers: list | None = None, x_axis_title: str | None = None, y_axis_title: str | None = None) -> float:',
        "Computes a bar's value (height or length) by mapping its pixel bounding box to axis values using OCR-based axis localization. Supports left/right y-axes for vertical bars and the x-axis for horizontal bars; negative bars and stacked segments (top minus bottom) are handled.",
        "Tính giá trị của thanh (chiều cao/chiều dài) bằng cách ánh xạ hộp pixel sang giá trị trục (OCR). Hỗ trợ trục trái/phải cho cột đứng, trục x cho cột ngang; xử lý cột âm và đoạn cột chồng (đỉnh trừ đáy).",
        (("image (PIL.Image.Image)", "Input chart image", "Ảnh biểu đồ"),
         ("bar_of_interest (tuple)", "Bounding box (x, y, w, h) from get_bar()", "Hộp (x, y, w, h) từ get_bar()"),
         ("bar_orientation (str)", '"vertical", "vertical-right", or "horizontal"', '"vertical", "vertical-right" hoặc "horizontal"'),
         ("axis_threshold (float)", "Fraction of the image scanned for tick labels (0.15)", "Tỉ lệ ảnh quét mốc trục (0.15)"),
         ("x_axis_tickers / y_axis_tickers (list or None)", "Optional pre-read tick labels", "Mốc trục đọc sẵn"),
         ("x_axis_title / y_axis_title (str or None)", "Axis titles, if available", "Tên trục nếu có")),
        "float: Estimated bar value (height for vertical; length for horizontal)",
        "float: giá trị ước lượng của thanh",
        'bar_height = compute_bar_height(chart_image, bbox, bar_orientation="vertical", y_axis_tickers=metadata.get("y_axis_tickers"))\nprint(bar_height)',
    ),
    # ------------------------------------------------------------------ Box
    ToolDoc(
        "get_boxplot", "box",
        'def get_boxplot(image: PIL.Image.Image, masks: list | None = None, rgb_of_interest: tuple[int,int,int] | None = None, ticker_label: str | None = None, box_labels_of_interest: list[int] | None = None, boxplot_orientation: str = "vertical", axis_threshold: float = 0.15) -> list[tuple[int,int,int,int]]:',
        "Detects boxplots filtered by color, axis label, or segmentation indices and returns ONE box per boxplot (the two halves split by the median line are merged). With both ticker_label and rgb_of_interest it returns every element of that color in that column (marker charts: dots, diamonds, dashes), sorted top to bottom. Handles vertical and horizontal boxplots (also usable for candlestick bodies).",
        "Tìm boxplot theo màu, nhãn trục hoặc số nhãn mask, trả MỘT hộp cho mỗi boxplot (hai nửa tách bởi vạch trung vị đã được gộp). Truyền cả ticker_label và rgb_of_interest thì trả mọi phần tử màu đó trong cột (biểu đồ marker: chấm, thoi, vạch), xếp từ trên xuống. Hỗ trợ hộp đứng/ngang (dùng được cho thân nến candlestick).",
        (("image (PIL.Image.Image)", "Input chart image", "Ảnh biểu đồ"),
         ("masks (list or None)", "Masks from segment_and_mark (None = detect by color)", "Mask từ segment_and_mark (None = dò theo màu)"),
         ("rgb_of_interest (tuple or None)", "RGB color to filter segments", "Màu cần lọc"),
         ("ticker_label (str or None)", 'Axis label (e.g., "Tuesday")', 'Nhãn trục (vd "Tuesday")'),
         ("box_labels_of_interest (list or None)", "Mask label numbers to select", "Số nhãn mask cần chọn"),
         ("boxplot_orientation (str)", '"vertical" or "horizontal"', '"vertical" hoặc "horizontal"'),
         ("axis_threshold (float)", "Fraction of image scanned for axis values (0.15)", "Tỉ lệ ảnh quét mốc trục (0.15)")),
        "list[tuple[int,int,int,int]]: one (x, y, w, h) per boxplot or marker; raises ValueError if nothing is found at ticker_label",
        "list[tuple]: một (x, y, w, h) cho mỗi boxplot hoặc marker; ValueError nếu không thấy gì tại ticker_label",
        'boxes = get_boxplot(chart_image, ticker_label="Tuesday")\nprint(boxes)',
    ),
    ToolDoc(
        "compute_boxplot_entity", "box",
        'def compute_boxplot_entity(image: PIL.Image.Image, boxplot_of_interest: list[tuple[int,int,int,int]], boxplot_orientation: str = "vertical", entity_of_interest: str = "median", axis_threshold: float = 0.15, x_axis_tickers: list | None = None, y_axis_tickers: list | None = None) -> float:',
        'Computes a statistic of ONE boxplot ("median", "q2", "q1", "q3", "min", "max", "range", "iqr", "mean") by mapping its pixel coordinates (box edges, median line, whisker ends, mean marker) to values with axis localization. "min"/"max" are the whisker ends; outlier points beyond them are printed. On a marker (dot, diamond, dash) use "median" to get its center.',
        'Tính đại lượng thống kê của MỘT boxplot ("median", "q2", "q1", "q3", "min", "max", "range", "iqr", "mean") bằng cách ánh xạ tọa độ pixel (cạnh hộp, vạch trung vị, đầu râu, marker trung bình) sang giá trị trục. "min"/"max" là đầu râu; điểm ngoại lai ngoài râu được in ra. Với marker (chấm, thoi, vạch) dùng "median" để lấy tâm.',
        (("image (PIL.Image.Image)", "Input chart image", "Ảnh biểu đồ"),
         ("boxplot_of_interest (list)", "ONE box from get_boxplot() in a list, e.g. [boxes[0]]", "MỘT hộp từ get_boxplot() đặt trong danh sách, vd [boxes[0]]"),
         ("boxplot_orientation (str)", '"vertical" or "horizontal"', '"vertical" hoặc "horizontal"'),
         ("entity_of_interest (str)", "Statistic to compute", "Đại lượng cần tính"),
         ("axis_threshold (float)", "Fraction of image scanned for tick labels (0.15)", "Tỉ lệ ảnh quét mốc trục (0.15)"),
         ("x_axis_tickers / y_axis_tickers (list or None)", "Optional pre-read tick labels", "Mốc trục đọc sẵn")),
        "float: Value of the requested entity",
        "float: giá trị đại lượng",
        'median_val = compute_boxplot_entity(chart_image, [boxes[0]], entity_of_interest="median", y_axis_tickers=metadata.get("y_axis_tickers"))\nprint(median_val)',
    ),
    # ------------------------------------------------------------------ Line / area / scatter
    ToolDoc(
        "get_edgepoints", "line_area_scatter",
        'def get_edgepoints(image: PIL.Image.Image, masks: list | None = None, rgb_of_interest: tuple[int,int,int] | None = None, ticker_label: str | None = None, mask_labels_of_interest: list[int] | None = None, chart_orientation: str = "vertical", lineplot_get_dot: bool = False, axis_threshold: float = 0.15) -> list[tuple[int, int]]:',
        "Computes edge points of a chart segment filtered by color, axis label, or mask indices, scanning perpendicular to the center of the matched axis label. For line plots set lineplot_get_dot=True: the line of that colour is traced continuously; with ticker_label it returns the point of the line at that label, without ticker_label it returns about 40 points along the whole line, including the start, end, highest and lowest points. Without ticker_label and lineplot_get_dot=False, returns the centroids of all matching markers (scatter plots).",
        "Tìm điểm biên của phân đoạn (lọc theo màu, nhãn trục, số nhãn mask) bằng cách quét vuông góc tại tâm nhãn trục. Biểu đồ đường: lineplot_get_dot=True thì đường cùng màu được dò liền mạch; có ticker_label trả điểm của đường tại nhãn, không có ticker_label trả khoảng 40 điểm dọc cả đường, gồm điểm đầu, cuối, cao nhất, thấp nhất. Không ticker_label và lineplot_get_dot=False: trả tâm của mọi điểm cùng màu (biểu đồ phân tán).",
        (("image (PIL.Image.Image)", "Input chart image", "Ảnh biểu đồ"),
         ("masks (list or None)", "Masks from segment_and_mark", "Mask từ segment_and_mark"),
         ("rgb_of_interest (tuple or None)", "Target RGB color", "Màu cần tìm"),
         ("ticker_label (str or None)", 'Axis label (e.g., "Q3"; with year labels below the quarters/months write "Q3 2024")', 'Nhãn trục (vd "Q3"; dưới quý/tháng có hàng năm thì ghi "Q3 2024")'),
         ("mask_labels_of_interest (list or None)", "Mask label numbers to select", "Số nhãn mask cần chọn"),
         ("chart_orientation (str)", '"vertical" or "horizontal"', '"vertical" hoặc "horizontal"'),
         ("lineplot_get_dot (bool)", "True for line plot dots, False for area segments", "True cho điểm của đường, False cho vùng miền"),
         ("axis_threshold (float)", "Portion of the image scanned for axis labels (0.15)", "Tỉ lệ ảnh quét nhãn trục (0.15)")),
        "list[tuple[int,int]]: Vertical: [(x, top_y), (x, bottom_y)]; Horizontal: [(left_x, y), (right_x, y)]; line plots (lineplot_get_dot=True): [(x, y)] at the label, or points along the line sorted by x. Image y grows DOWNWARD, so top_y < bottom_y (the highest value has the SMALLEST y) and the value of a stacked band is value(top_y) - value(bottom_y)",
        "list[tuple[int,int]]: đứng: [(x, top_y), (x, bottom_y)]; ngang: [(left_x, y), (right_x, y)]; biểu đồ đường (lineplot_get_dot=True): [(x, y)] tại nhãn, hoặc các điểm dọc đường sắp theo x. Tọa độ y của ảnh tăng XUỐNG DƯỚI, nên top_y < bottom_y (giá trị cao nhất có y NHỎ nhất) và giá trị một dải chồng = giá trị(top_y) - giá trị(bottom_y)",
        'edge_points = get_edgepoints(chart_image, rgb_of_interest=(106, 184, 209), ticker_label="Q2")\nline_dots = get_edgepoints(chart_image, rgb_of_interest=(237, 0, 209), ticker_label="Q1", lineplot_get_dot=True)\nprint(edge_points, line_dots)',
    ),
    # ------------------------------------------------------------------ Radial / radar
    ToolDoc(
        "get_radial", "radial",
        'def get_radial(image: PIL.Image.Image, rgb_of_interest: tuple[int,int,int] | None = None, ticker_label: str | None = None, segmentation_model: str = "color") -> RadialSegment:',
        "Finds the radial segment of interest (radial bar, rose petal, or radar polygon) by color filtering or segmentation. The result prints and unpacks like a bounding box (x, y, w, h) and also carries .contour and .mask.",
        "Tìm phân đoạn cực cần quan tâm (cột cực, cánh hoa hồng, đa giác radar) theo màu hoặc phân đoạn. Kết quả in/unpack như hộp (x, y, w, h) và có thêm .contour, .mask.",
        (("image (PIL.Image.Image)", "Input chart image", "Ảnh biểu đồ"),
         ("rgb_of_interest (tuple or None)", "Target RGB color of segment", "Màu phân đoạn"),
         ("ticker_label (str or None)", "Category label used to pick among several segments", "Nhãn hạng mục để chọn giữa nhiều phân đoạn"),
         ("segmentation_model (str)", '"color" (default) or "SAM"', '"color" (mặc định) hoặc "SAM"')),
        "RadialSegment: bounding box (x, y, w, h) of the segment, with .contour and .mask",
        "RadialSegment: hộp (x, y, w, h) kèm .contour và .mask",
        'segment = get_radial(chart_image, rgb_of_interest=(106, 184, 209), ticker_label="Q2")\nprint(segment)',
    ),
    ToolDoc(
        "analyze_radial_geometry", "radial",
        "def analyze_radial_geometry(image: PIL.Image.Image, contour_of_interest, ticker_label: str | None = None, center: tuple | None = None, r_outer: float | None = None) -> tuple[PIL.Image.Image, int, int, float, float]:",
        "Estimates the radial geometry for the segment of interest: chart center, outer circle (maximum value) and the maximum radial extent of the contour. For radar charts pass ticker_label to measure the radius along that category's direction. center / r_outer can be overridden if the verification image shows a wrong estimate.",
        "Ước lượng hình học cực của phân đoạn: tâm, vòng tròn ngoài (giá trị lớn nhất) và bán kính lớn nhất của contour. Radar: truyền ticker_label để đo bán kính theo hướng hạng mục đó. Có thể ghi đè center / r_outer nếu ảnh kiểm chứng cho thấy ước lượng sai.",
        (("image (PIL.Image.Image)", "Input chart image", "Ảnh biểu đồ"),
         ("contour_of_interest", "Segment from get_radial() (or an OpenCV contour)", "Phân đoạn từ get_radial() (hoặc contour OpenCV)"),
         ("ticker_label (str or None)", "Radar: category whose radius is measured", "Radar: hạng mục cần đo bán kính"),
         ("center (tuple or None)", "Override center (cx, cy)", "Ghi đè tâm (cx, cy)"),
         ("r_outer (float or None)", "Override outer circle radius", "Ghi đè bán kính vòng ngoài")),
        "PIL.Image.Image: image with outer circle and center marked; int center_x; int center_y; float r_outer; float r_max",
        "Ảnh kiểm chứng; center_x; center_y; r_outer; r_max",
        "image_radial_geometry, center_x, center_y, r_outer, r_max = analyze_radial_geometry(chart_image, segment)\ndisplay(image_radial_geometry)",
    ),
    ToolDoc(
        "estimate_radial_value", "radial",
        "def estimate_radial_value(image: PIL.Image.Image, center_x: int, center_y: int, r_outer: float, r_max: float, reference_circle_value: float = 100.0) -> float:",
        "Estimates the value of a radial segment by scaling its radial length relative to the outer circle. The value of the outer circle (largest radial tick) must be provided, default 100.",
        "Ước lượng giá trị phân đoạn cực theo tỉ lệ bán kính so với vòng ngoài; cần cung cấp giá trị của vòng ngoài (mốc lớn nhất), mặc định 100.",
        (("image (PIL.Image.Image)", "Input chart image", "Ảnh biểu đồ"),
         ("center_x, center_y (int)", "Circle center", "Tâm"),
         ("r_outer (float)", "Radius of the outer circle", "Bán kính vòng ngoài"),
         ("r_max (float)", "Radius of the segment", "Bán kính phân đoạn"),
         ("reference_circle_value (float)", "Value of the outer circle (e.g. max of metadata['radial_axis_tickers'])", "Giá trị vòng ngoài (vd mốc lớn nhất của radial_axis_tickers)")),
        "float: Estimated value of the radial segment",
        "float: giá trị ước lượng",
        "radial_value = estimate_radial_value(chart_image, center_x, center_y, r_outer, r_max, reference_circle_value=100)\nprint(radial_value)",
    ),
    # ------------------------------------------------------------------ Heatmap (đồ án thêm)
    ToolDoc(
        "get_heatmap_cells", "heatmap",
        "def get_heatmap_cells(image: PIL.Image.Image, row_labels: list[str] | None = None, col_labels: list[str] | None = None, high_color: str | None = None) -> tuple[PIL.Image.Image, dict]:",
        "Reads a whole heatmap into a table: finds the cell grid, takes each cell color and converts it with the color bar. Use it instead of cropping cells or computing pixel positions yourself.",
        "Đọc cả heatmap thành bảng: tìm lưới ô, lấy màu từng ô và quy ra giá trị theo thang màu. Dùng tool này thay vì tự cắt ô hay tính tọa độ pixel.",
        (("image (PIL.Image.Image)", "The original chart image", "Ảnh biểu đồ gốc"),
         ("row_labels (list or None)", "Row names top to bottom; default = y ticks from metadata", "Tên hàng từ trên xuống; mặc định lấy mốc trục y của metadata"),
         ("col_labels (list or None)", "Column names left to right; default = x ticks from metadata", "Tên cột từ trái sang; mặc định lấy mốc trục x của metadata"),
         ("high_color (str or None)", "Color of the LARGE values, e.g. 'red'; only needed when there is no color bar", "Màu ứng với giá trị LỚN, vd 'red'; chỉ cần khi không có thang màu")),
        "tuple: (verification image with the grid and values, table) where table['rows'], table['cols'], table['values'][row][col],\ntable['source'] ('color_bar' = real values; 'color_rank' / 'color_bar_position' = order only, not values),\ntable['compare_within'] ('all' or 'column')",
        "(ảnh kiểm chứng có lưới và giá trị, bảng) với bảng['rows'], bảng['cols'], bảng['values'][hàng][cột],\nbảng['source'] ('color_bar' = giá trị thật; 'color_rank' / 'color_bar_position' = chỉ là thứ tự),\nbảng['compare_within'] ('all' hoặc 'column' = chỉ so trong cùng cột)",
        "vis, hm = get_heatmap_cells(chart_image)\ndisplay(vis)\nprint(hm['rows'], hm['cols'])\nprint({r: hm['values'][r][hm['cols'][0]] for r in hm['rows']})",
    ),
    # ------------------------------------------------------------------ Basic (ablation)
    ToolDoc(
        "crop", "basic",
        "def crop(image: PIL.Image.Image, box: tuple[int, int, int, int]) -> PIL.Image.Image:",
        "Crops the image to the box (x1, y1, x2, y2) in pixels.",
        "Cắt ảnh theo hộp (x1, y1, x2, y2) tính bằng pixel.",
        (("image (PIL.Image.Image)", "Input image", "Ảnh"),
         ("box (tuple)", "(x1, y1, x2, y2) corners", "Hộp (x1, y1, x2, y2)")),
        "PIL.Image.Image: Cropped image",
        "Ảnh đã cắt",
        "part = crop(chart_image, (100, 50, 400, 300))\ndisplay(part)",
    ),
    ToolDoc(
        "zoom", "basic",
        "def zoom(image: PIL.Image.Image, factor: float = 2.0, box: tuple[int, int, int, int] | None = None) -> PIL.Image.Image:",
        "Zooms into the image (or the region box) by factor (max 4).",
        "Phóng to ảnh (hoặc vùng box) theo hệ số factor (tối đa 4).",
        (("image (PIL.Image.Image)", "Input image", "Ảnh"),
         ("factor (float)", "Zoom factor", "Hệ số phóng"),
         ("box (tuple or None)", "Optional region (x1, y1, x2, y2)", "Vùng tùy chọn (x1, y1, x2, y2)")),
        "PIL.Image.Image: Zoomed image",
        "Ảnh đã phóng to",
        "big = zoom(chart_image, factor=2, box=(100, 50, 400, 300))\ndisplay(big)",
    ),
)

TOOL_DOCS_BY_NAME = {t.name: t for t in TOOL_DOCS}

# Nhóm tool chuyên biệt liên quan tới từng họ biểu đồ (xem src/prompts/chart_types.py)
FAMILY_TOOL_GROUPS: dict[str, tuple[str, ...]] = {
    "bar": ("bar",),
    "stacked_bar": ("bar",),
    "line": ("line_area_scatter",),
    "area": ("line_area_scatter",),
    "scatter": ("line_area_scatter",),
    "bubble": ("line_area_scatter", "pie_treemap"),
    "pie": ("pie_treemap", "ring"),
    "treemap": ("pie_treemap",),
    "box": ("box",),
    "candlestick": ("box",),
    "radial": ("radial",),
    "radar": ("radial",),
    "heatmap": ("heatmap",),
    "funnel": ("bar", "pie_treemap"),
    "combination": ("bar", "line_area_scatter", "pie_treemap"),
    "histogram": ("bar",),
}


def tool_names_for_family(chart_family: str | None) -> list[str]:
    """Danh sách tool (universal + chuyên biệt) phù hợp một họ biểu đồ.

    Args:
        chart_family: Họ biểu đồ (vd "bar"); None/không biết = toàn bộ 16 tool của paper.

    Returns:
        Danh sách tên tool.
    """
    groups = FAMILY_TOOL_GROUPS.get(chart_family or "")
    if groups is None:
        return _full_names(chart_family)
    return [t.name for t in TOOL_DOCS if t.group == "universal" or t.group in groups]


def _full_names(chart_family: str | None) -> list[str]:
    """16 tool của paper, thêm tool ngoài paper của đúng họ biểu đồ.

    Args:
        chart_family: Họ biểu đồ.

    Returns:
        Danh sách tên tool.
    """
    extra = set(FAMILY_TOOL_GROUPS.get(chart_family or "", ())) & set(EXTRA_GROUPS)
    return [t.name for t in TOOL_DOCS if t.group != "basic" and (t.group not in EXTRA_GROUPS or t.group in extra)]


def _render_one(doc: ToolDoc, lang: str) -> str:
    """Dựng phần mô tả của 1 tool theo kiểu docstring N.1.2.

    Args:
        doc: Mô tả tool.
        lang: "en" | "vi".

    Returns:
        Chuỗi định nghĩa.
    """
    vi = lang == "vi"
    lines = [doc.signature, '"""' + (doc.desc_vi if vi else doc.desc_en)]
    lines.append("Tham số:" if vi else "Args:")
    for name, en, vi_text in doc.args:
        lines.append(f"    {name}: {vi_text if vi else en}")
    lines.append("Trả về:" if vi else "Returns:")
    for ln in (doc.returns_vi if vi else doc.returns_en).splitlines():
        lines.append(f"    {ln}")
    lines.append("Ví dụ:" if vi else "Example:")
    for ln in doc.example.splitlines():
        lines.append(f"    {ln}")
    lines.append('"""')
    return "\n".join(lines)


def render_tool_definitions(
    lang: str = "en",
    toolset: str = "chart",
    chart_family: str | None = None,
    mode: str = "full",
) -> str:
    """Dựng khối định nghĩa tool cho prompt.

    Args:
        lang: "en" (theo paper) | "vi".
        toolset: "chart" | "chart+basic" | "basic" | "none".
        chart_family: Họ biểu đồ (dùng khi mode="relevant").
        mode: "full" (16 tool như paper) | "relevant" (universal + tool của họ biểu đồ).

    Returns:
        Chuỗi ```python ...``` chứa định nghĩa; rỗng nếu toolset="none".
    """
    if toolset == "none":
        return ""
    if toolset == "basic":
        names = ["crop", "zoom"]
    else:
        names = tool_names_for_family(chart_family) if mode == "relevant" else _full_names(chart_family)
        if toolset == "chart+basic":
            names += ["crop", "zoom"]
    parts = ["```python"]
    current_group = None
    for name in names:
        doc = TOOL_DOCS_BY_NAME[name]
        if doc.group != current_group:
            current_group = doc.group
            title_en, title_vi = _GROUP_TITLES[doc.group]
            parts.append(f"# {title_vi if lang == 'vi' else title_en}".replace("\n", "\n# "))
        parts.append(_render_one(doc, lang))
    parts.append("```")
    return "\n".join(parts)


def render_tool_summary(lang: str = "en", toolset: str = "chart", chart_family: str | None = None) -> str:
    """Bản rút gọn 1 dòng/tool (dùng khi prompt quá dài, vd model ngữ cảnh ngắn).

    Args:
        lang: "en" | "vi".
        toolset: Bộ công cụ.
        chart_family: Họ biểu đồ (để thêm tool ngoài paper của họ đó).

    Returns:
        Danh sách chữ ký, mỗi dòng một tool.
    """
    if toolset == "none":
        return ""
    if toolset == "basic":
        docs = [TOOL_DOCS_BY_NAME["crop"], TOOL_DOCS_BY_NAME["zoom"]]
    else:
        names = _full_names(chart_family) + (["crop", "zoom"] if toolset == "chart+basic" else [])
        docs = [TOOL_DOCS_BY_NAME[n] for n in names]
    head = "CÔNG CỤ ĐÃ NẠP SẴN:" if lang == "vi" else "TOOLS PRE-LOADED IN THE NOTEBOOK:"
    return head + "\n" + "\n".join("- " + d.signature.removeprefix("def ").rstrip(":") for d in docs)
