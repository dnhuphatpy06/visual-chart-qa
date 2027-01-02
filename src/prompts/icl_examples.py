"""Kho ví dụ Few-shot ICL theo loại biểu đồ (Appendix N.1.4) + hướng dẫn tự kiểm chứng / phục hồi / fallback.

Paper chỉ in 1 ví dụ (cột nhóm đứng, GDP India 2020) và ghi rằng prompt thật còn "hướng dẫn chi tiết về
tự kiểm chứng, chiến lược phục hồi, đổi tham số tool, dùng tool thay thế khi quỹ đạo sai và fallback về
MLLM gốc" nhưng không in ra. Đồ án:
- Giữ nguyên ví dụ cột của paper (rút gọn câu trả lời cuối thành số để khớp bộ chấm).
- TỰ DỰNG các ví dụ còn lại theo cùng cấu trúc THOUGHT i / ACTION i / OBSERVATION cho các họ:
  bar_horizontal, stacked_bar, line, area, scatter, pie (dùng chung cho ring), treemap, box, candlestick,
  radial (rose / radial bar), radar, combination, heatmap (ví dụ cho get_heatmap_cells, tool đồ án thêm).
  Họ không có ví dụ (funnel, other) -> không chèn ICL (đúng như paper).
- Viết khối GUIDELINES (EN/VI) mô tả tự kiểm chứng, phục hồi và FALLBACK.

Mỗi ví dụ lưu dạng dữ liệu (`ICLExample`) để dựng cả bản EN và VI từ cùng một kịch bản code.

Usage:
    from src.prompts.icl_examples import retrieve_icl_example, ICL_GUIDELINES_EN
    print(retrieve_icl_example("stacked bar chart", lang="en"))
    print(retrieve_icl_example("biểu đồ tròn", lang="vi"))
"""

from __future__ import annotations

from dataclasses import dataclass

from src.prompts.chart_types import canonicalize_chart_type, chart_family


@dataclass(frozen=True)
class ICLStep:
    """Một bước của ví dụ: suy nghĩ (EN/VI), mã hành động và quan sát (EN/VI)."""

    thought_en: str
    thought_vi: str
    code: str
    obs_en: str
    obs_vi: str


@dataclass(frozen=True)
class ICLExample:
    """Một ví dụ ICL hoàn chỉnh.

    Attributes:
        title_en / title_vi: Câu dẫn mô tả loại biểu đồ.
        question_en / question_vi: Câu hỏi mẫu.
        steps: Các bước THOUGHT/ACTION/OBSERVATION.
        answer: Đáp án cuối (ngắn gọn).
        source: "paper" (N.1.4) hoặc "repo" (tự dựng).
    """

    title_en: str
    title_vi: str
    question_en: str
    question_vi: str
    steps: tuple[ICLStep, ...]
    answer: str
    source: str = "repo"


_S = ICLStep

ICL_EXAMPLES: dict[str, ICLExample] = {
    # ----------------------------------------------------------------- Bar (paper N.1.4)
    "bar": ICLExample(
        "Below is an example of how to use the tools to solve a user query with a vertical grouped bar chart.",
        "Dưới đây là ví dụ dùng tool để trả lời câu hỏi trên biểu đồ cột nhóm đứng.",
        "According to this chart, what is the GDP growth rate for India in 2020?",
        "Theo biểu đồ, tốc độ tăng trưởng GDP của India năm 2020 là bao nhiêu?",
        (
            _S("First, I will display and read the image.", "Đầu tiên, tôi hiển thị và đọc ảnh.",
               "display(chart_image)", "Execution success. The chart image is displayed.", "Thực thi thành công. Ảnh biểu đồ đã hiển thị."),
            _S("Next, I will read the chart components such as title, legend, and axes.",
               "Tiếp theo, tôi ghi lại các thành phần: tiêu đề, chú giải, các trục.",
               'title_text = "Annual GDP Growth Rate"\nlegend_texts = ["Singapore", "India", "United States", "United Kingdom", "China"]\nx_axis_tickers = ["2016", "2017", "2018", "2019", "2020"]\ny_axis_tickers = ["0", "1.50", "3.0", "4.50", "6.0", "7.50", "9.0", "10.50"]\nx_axis_title = "Year"\ny_axis_title = "GDP Growth Rate (%)"\nprint(title_text, legend_texts)',
               "Execution success. Title, legend, and axes are recorded.", "Thực thi thành công. Đã ghi tiêu đề, chú giải, trục."),
            _S('Now, I should annotate the legend so that I can correctly identify the marker of the category of interest "India".',
               'Tôi đánh số chú giải để xác định đúng ký hiệu của hạng mục "India".',
               "legend_image, labeled_legend, bbox_mapping = annotate_legend(chart_image, legend_texts)\ndisplay(labeled_legend)\nprint(bbox_mapping)",
               "Execution success. Labeled legend image is displayed.", "Thực thi thành công. Ảnh chú giải đã đánh số được hiển thị."),
            _S("In the labeled legend, the India marker (red, to the left of its text) has the number 5 above it, so label_of_interest = 5. I will extract its RGB color.",
               "Trong ảnh chú giải, ký hiệu của India (màu đỏ, bên trái chữ) mang số 5, nên label_of_interest = 5. Tôi lấy màu RGB của nó.",
               'rgb_of_interest = get_marker_rgb(legend_image, bbox_mapping, label_of_interest=5)\nprint("Detected RGB color:", rgb_of_interest)',
               "Execution success. Output: Detected RGB color: (145, 20, 45)", "Thực thi thành công. Kết quả: Detected RGB color: (145, 20, 45)"),
            _S("I will clean the chart by removing the title and the legend so they do not interfere with bar detection. If the legend touches the axes, I only remove the title.",
               "Tôi làm sạch ảnh (xóa tiêu đề và chú giải) để không ảnh hưởng việc dò cột. Nếu chú giải sát trục thì chỉ xóa tiêu đề.",
               "cleaned_image = clean_chart_image(chart_image, title=title_text, legend=legend_texts)\ndisplay(cleaned_image)",
               "Execution success. Cleaned image displayed without title and legend.", "Thực thi thành công. Ảnh đã làm sạch được hiển thị."),
            _S('I will detect the bar of India (rgb_of_interest) at year "2020" (ticker_label). The bars are vertical.',
               'Tôi tìm cột của India (rgb_of_interest) tại năm "2020" (ticker_label). Cột đứng.',
               'bar_of_interest = get_bar(cleaned_image, rgb_of_interest=rgb_of_interest, ticker_label="2020", bar_orientation="vertical")\nprint(bar_of_interest)',
               "Execution success. Output: (120, 210, 35, 180). The verification image highlights a red bar above 2020.",
               "Thực thi thành công. Kết quả: (120, 210, 35, 180). Ảnh kiểm chứng tô sáng cột đỏ phía trên 2020."),
            _S("The highlighted bar is the correct one. I will map its pixel height to the y-axis scale using the tickers read before.",
               "Cột được tô đúng. Tôi quy đổi chiều cao pixel sang thang trục y với các mốc đã đọc.",
               'value_height = compute_bar_height(cleaned_image, bar_of_interest, bar_orientation="vertical", axis_threshold=0.2, x_axis_tickers=x_axis_tickers, y_axis_tickers=y_axis_tickers, x_axis_title=x_axis_title, y_axis_title=y_axis_title)\nprint("Bar value height:", value_height)',
               "Execution success. Output: Bar value height: 4.2", "Thực thi thành công. Kết quả: Bar value height: 4.2"),
        ),
        "4.2",
        source="paper",
    ),
    # ----------------------------------------------------------------- Horizontal bar
    "bar_horizontal": ICLExample(
        "Below is an example with a horizontal bar chart.",
        "Ví dụ với biểu đồ thanh ngang.",
        "What is the number of visitors of Museum C?",
        "Số lượng khách tham quan của Museum C là bao nhiêu?",
        (
            _S("This is a single-series horizontal bar chart without printed values; categories are on the y-axis and the value is the bar length along the x-axis.",
               "Đây là biểu đồ thanh ngang một chuỗi, không in số; hạng mục trên trục y, giá trị là chiều dài thanh theo trục x.",
               'bar = get_bar(chart_image, ticker_label="Museum C", bar_orientation="horizontal")\nprint(bar)',
               "Execution success. Output: (210, 300, 412, 38). The verification image highlights the bar next to 'Museum C'.",
               "Thực thi thành công. Kết quả: (210, 300, 412, 38). Ảnh kiểm chứng tô sáng thanh cạnh 'Museum C'."),
            _S("The bar is correct. I will convert its length using the x-axis ticks.",
               "Thanh đúng. Tôi quy đổi chiều dài theo các mốc trục x.",
               'value = compute_bar_height(chart_image, bar, bar_orientation="horizontal", x_axis_tickers=metadata.get("x_axis_tickers"))\nprint(value)',
               "Execution success. Output: 2483.6", "Thực thi thành công. Kết quả: 2483.6"),
        ),
        "2483.6",
    ),
    # ----------------------------------------------------------------- Stacked bar
    "stacked_bar": ICLExample(
        "Below is an example with a stacked bar chart (the value of a series is the height of ITS segment, not the cumulative top).",
        "Ví dụ với biểu đồ cột chồng (giá trị của một chuỗi là chiều cao ĐOẠN của nó, không phải đỉnh tích lũy).",
        "What is the average temperature of Ohio in Aug?",
        "Nhiệt độ trung bình của Ohio vào tháng Aug là bao nhiêu?",
        (
            _S("I need the color of Ohio. I will annotate the legend.", "Tôi cần màu của Ohio, nên đánh số chú giải.",
               'legend_image, labeled_legend, bbox_mapping = annotate_legend(chart_image, legend=metadata.get("legend"))\ndisplay(labeled_legend)\nprint(bbox_mapping)',
               "Execution success. Labeled legend displayed; bbox_mapping = {1: ('Texas', ...), 2: ('Utah', ...), 3: ('Ohio', ...)}",
               "Thực thi thành công. Ảnh chú giải hiển thị; bbox_mapping = {1: ('Texas', ...), 2: ('Utah', ...), 3: ('Ohio', ...)}"),
            _S("Ohio is label 3. I extract its color.", "Ohio là nhãn 3. Tôi lấy màu của nó.",
               "rgb = get_marker_rgb(legend_image, bbox_mapping, label_of_interest=3)\nprint(rgb)",
               "Execution success. Output: (251, 188, 6)", "Thực thi thành công. Kết quả: (251, 188, 6)"),
            _S('I locate the Ohio segment of the "Aug" bar.', 'Tôi tìm đoạn của Ohio trong cột "Aug".',
               'segment = get_bar(chart_image, rgb_of_interest=rgb, ticker_label="Aug")\nprint(segment)',
               "Execution success. Output: (402, 188, 44, 96). The verification image highlights only the yellow middle segment.",
               "Thực thi thành công. Kết quả: (402, 188, 44, 96). Ảnh kiểm chứng chỉ tô đoạn giữa màu vàng."),
            _S("Only the yellow segment is highlighted, which is correct. compute_bar_height measures top minus bottom of the segment.",
               "Chỉ đoạn vàng được tô, đúng. compute_bar_height đo đỉnh trừ đáy của đoạn.",
               'value = compute_bar_height(chart_image, segment, y_axis_tickers=metadata.get("y_axis_tickers"))\nprint(value)',
               "Execution success. Output: 37.5", "Thực thi thành công. Kết quả: 37.5"),
        ),
        "37.5",
    ),
    # ----------------------------------------------------------------- Line
    "line": ICLExample(
        "Below is an example with a multi-series line chart.",
        "Ví dụ với biểu đồ đường nhiều chuỗi.",
        "What was the mortality rate of Zambia in 2010?",
        "Tỷ lệ tử vong của Zambia năm 2010 là bao nhiêu?",
        (
            _S("Values are not printed. I need the color of the Zambia line.", "Không có số in sẵn. Tôi cần màu đường Zambia.",
               'legend_image, labeled_legend, bbox_mapping = annotate_legend(chart_image, legend=metadata.get("legend"))\nrgb = get_marker_rgb(legend_image, bbox_mapping, text_of_interest="Zambia")\ndisplay(labeled_legend)\nprint(rgb)',
               "Execution success. Output: (31, 119, 180)", "Thực thi thành công. Kết quả: (31, 119, 180)"),
            _S('I find the point of this line above the x tick "2010".', 'Tôi tìm điểm của đường này phía trên mốc "2010".',
               'dots = get_edgepoints(chart_image, rgb_of_interest=rgb, ticker_label="2010", lineplot_get_dot=True)\nprint(dots)',
               "Execution success. Output: [(512, 233), (512, 239)]. The verification image marks the line at 2010.",
               "Thực thi thành công. Kết quả: [(512, 233), (512, 239)]. Ảnh kiểm chứng đánh dấu đường tại 2010."),
            _S("The marked point is on the blue line. I use the middle y pixel (236) and map it with the y-axis.",
               "Điểm đánh dấu nằm trên đường xanh. Tôi lấy y giữa (236) và quy đổi theo trục y.",
               'axis_values, axis_pixels = axis_localizer(chart_image, axis="y", axis_tickers=metadata.get("y_axis_tickers"))\ny = (dots[0][1] + dots[1][1]) / 2\nprint(interpolate_pixel_to_value(y, axis_values, axis_pixels))',
               "Execution success. Output: 26.2", "Thực thi thành công. Kết quả: 26.2"),
        ),
        "26.2",
    ),
    # ----------------------------------------------------------------- Area
    "area": ICLExample(
        "Below is an example with a stacked area chart (a band's value is its thickness).",
        "Ví dụ với biểu đồ miền chồng (giá trị của một dải là độ dày của nó).",
        "How many units did Product B sell in Q2?",
        "Product B bán được bao nhiêu đơn vị trong Q2?",
        (
            _S("I need the color of Product B.", "Tôi cần màu của Product B.",
               'legend_image, labeled_legend, bbox_mapping = annotate_legend(chart_image, legend=metadata.get("legend"))\nrgb = get_marker_rgb(legend_image, bbox_mapping, text_of_interest="Product B")\nprint(rgb)',
               "Execution success. Output: (255, 127, 14)", "Thực thi thành công. Kết quả: (255, 127, 14)"),
            _S('I get the top and bottom edges of the orange band at "Q2".', 'Tôi lấy biên trên và dưới của dải cam tại "Q2".',
               'edges = get_edgepoints(chart_image, rgb_of_interest=rgb, ticker_label="Q2")\nprint(edges)',
               "Execution success. Output: [(388, 210), (388, 302)]", "Thực thi thành công. Kết quả: [(388, 210), (388, 302)]"),
            _S("The band is stacked, so its value is value(top) - value(bottom).", "Dải được chồng nên giá trị = giá trị(biên trên) - giá trị(biên dưới).",
               'vals, pix = axis_localizer(chart_image, axis="y", axis_tickers=metadata.get("y_axis_tickers"))\ntop = interpolate_pixel_to_value(edges[0][1], vals, pix)\nbottom = interpolate_pixel_to_value(edges[1][1], vals, pix)\nprint(top, bottom, arithmetic(top, bottom, "subtract"))',
               "Execution success. Output: 85.0 40.0 45.0", "Thực thi thành công. Kết quả: 85.0 40.0 45.0"),
        ),
        "45",
    ),
    # ----------------------------------------------------------------- Scatter / bubble
    "scatter": ICLExample(
        "Below is an example with a scatter plot.",
        "Ví dụ với biểu đồ phân tán.",
        "What is the highest y value among the green points?",
        "Giá trị y lớn nhất trong các điểm màu xanh lá là bao nhiêu?",
        (
            _S("I take the color of the green series and get the centroids of all its markers (no ticker_label).",
               "Tôi lấy màu chuỗi xanh lá và tâm của mọi điểm (không truyền ticker_label).",
               'legend_image, labeled_legend, bbox_mapping = annotate_legend(chart_image, legend=metadata.get("legend"))\nrgb = get_marker_rgb(legend_image, bbox_mapping, text_of_interest="Group B")\npoints = get_edgepoints(chart_image, rgb_of_interest=rgb)\nprint(rgb, points)',
               "Execution success. Output: (44, 160, 44) [(120, 300), (260, 180), (402, 95)]",
               "Thực thi thành công. Kết quả: (44, 160, 44) [(120, 300), (260, 180), (402, 95)]"),
            _S("The highest point has the smallest pixel y (95). I convert it with the y-axis.",
               "Điểm cao nhất có y pixel nhỏ nhất (95). Tôi quy đổi theo trục y.",
               'vals, pix = axis_localizer(chart_image, axis="y", axis_tickers=metadata.get("y_axis_tickers"))\nprint(interpolate_pixel_to_value(min(p[1] for p in points), vals, pix))',
               "Execution success. Output: 8.7", "Thực thi thành công. Kết quả: 8.7"),
        ),
        "8.7",
    ),
    # ----------------------------------------------------------------- Pie / ring
    "pie": ICLExample(
        "Below is an example with an unannotated pie chart (percentage = category pixels / all chart pixels).",
        "Ví dụ với biểu đồ tròn không ghi số (phần trăm = pixel hạng mục / pixel toàn biểu đồ).",
        "What percentage of devices are PCs?",
        "Thiết bị PC chiếm bao nhiêu phần trăm?",
        (
            _S("I need the color of PC from the legend.", "Tôi cần màu của PC từ chú giải.",
               'legend_image, labeled_legend, bbox_mapping = annotate_legend(chart_image, legend=metadata.get("legend"))\nrgb = get_marker_rgb(legend_image, bbox_mapping, text_of_interest="PC")\ndisplay(labeled_legend)\nprint(rgb)',
               "Execution success. Output: (187, 59, 40)", "Thực thi thành công. Kết quả: (187, 59, 40)"),
            _S("I remove the title and legend so that only the pie remains, then measure the whole pie and the PC slice.",
               "Tôi xóa tiêu đề và chú giải để chỉ còn hình tròn, rồi đo toàn bộ hình tròn và múi PC.",
               'cleaned = clean_chart_image(chart_image, title=metadata.get("title"), legend=metadata.get("legend"))\nvis_total, total = compute_segment_area(cleaned, measure="pixels")\nvis_pc, pc = compute_segment_area(cleaned, filter_rgb=rgb, measure="pixels")\nprint(total, pc)',
               "Execution success. Output: 87400 35000. The verification images show the whole pie and only the PC slice highlighted.",
               "Thực thi thành công. Kết quả: 87400 35000. Ảnh kiểm chứng tô toàn hình tròn và chỉ múi PC."),
            _S("Both highlights are correct. I compute the percentage.", "Cả hai vùng tô đều đúng. Tôi tính phần trăm.",
               'print(arithmetic(pc, total, "percentage"))', "Execution success. Output: 40.05", "Thực thi thành công. Kết quả: 40.05"),
        ),
        "40.05",
    ),
    # ----------------------------------------------------------------- Heatmap
    "heatmap": ICLExample(
        "Below is an example with a heatmap whose cells have no printed values.",
        "Ví dụ với bản đồ nhiệt không in số trong ô.",
        "In column 'Q3', how many regions are higher than 'Region B'?",
        "Ở cột 'Q3', có bao nhiêu khu vực cao hơn 'Region B'?",
        (
            _S("I read the whole grid with one tool call and check the verification image. I do not crop cells myself.",
               "Tôi đọc cả lưới bằng một lần gọi tool và xem ảnh kiểm chứng. Tôi không tự cắt ô.",
               "vis, hm = get_heatmap_cells(chart_image)\ndisplay(vis)\nprint(hm['rows'])\nprint(hm['cols'])\nprint(hm['source'], hm['compare_within'])",
               "Execution success. Output: ['Region A', 'Region B', 'Region C', 'Region D'] ['Q1', 'Q2', 'Q3'] color_bar all. "
               "The verification image shows a 4 x 3 grid with one value in each cell. (Without a color bar the tool asks "
               "for high_color; call it again with the color of the large values.)",
               "Thực thi thành công. Kết quả: ['Region A', 'Region B', 'Region C', 'Region D'] ['Q1', 'Q2', 'Q3'] color_bar all. "
               "Ảnh kiểm chứng là lưới 4 x 3, mỗi ô một giá trị. (Không có thang màu thì tool yêu cầu high_color; gọi lại "
               "với màu ứng với giá trị lớn.)"),
            _S("The grid matches the chart. I take column 'Q3' by name and list the regions above 'Region B'.",
               "Lưới khớp với biểu đồ. Tôi lấy cột 'Q3' theo tên và liệt kê các khu vực cao hơn 'Region B'.",
               "col = {r: hm['values'][r]['Q3'] for r in hm['rows']}\nhigher = [r for r, v in col.items() if v > col['Region B']]\nprint(col)\nprint(higher, len(higher))",
               "Execution success. Output: {'Region A': 71.2, 'Region B': 48.5, 'Region C': 33.0, 'Region D': 64.9} ['Region A', 'Region D'] 2",
               "Thực thi thành công. Kết quả: {'Region A': 71.2, 'Region B': 48.5, 'Region C': 33.0, 'Region D': 64.9} ['Region A', 'Region D'] 2"),
        ),
        "2",
    ),
    # ----------------------------------------------------------------- Treemap
    "treemap": ICLExample(
        "Below is an example with a treemap without printed values.",
        "Ví dụ với treemap không in số.",
        "What share of the total does the 'Energy' tile represent (in %)?",
        "Ô 'Energy' chiếm bao nhiêu phần trăm tổng?",
        (
            _S("I segment the tiles and look at their numbers.", "Tôi phân đoạn các ô và xem số nhãn của chúng.",
               'labeled, masks = segment_and_mark(clean_chart_image(chart_image, title=metadata.get("title")))\ndisplay(labeled)\nprint([(m["label"], m["bbox"]) for m in masks])',
               "Execution success. 6 masks; the 'Energy' tile carries label 2.", "Thực thi thành công. 6 mask; ô 'Energy' mang nhãn 2."),
            _S("I measure tile 2 and all tiles.", "Tôi đo ô 2 và toàn bộ các ô.",
               'vis, part = compute_segment_area(chart_image, masks=masks, filter_segment=[2])\nvis, total = compute_segment_area(chart_image, masks=masks, filter_segment=[m["label"] for m in masks])\nprint(arithmetic(part, total, "percentage"))',
               "Execution success. Output: 23.8", "Thực thi thành công. Kết quả: 23.8"),
        ),
        "23.8",
    ),
    # ----------------------------------------------------------------- Box
    "box": ICLExample(
        "Below is an example with a vertical box plot.",
        "Ví dụ với biểu đồ hộp đứng.",
        "What is the median delivery time on Tuesday?",
        "Trung vị thời gian giao hàng vào Tuesday là bao nhiêu?",
        (
            _S('I locate the box above the "Tuesday" tick.', 'Tôi tìm hộp phía trên mốc "Tuesday".',
               'boxes = get_boxplot(chart_image, ticker_label="Tuesday")\nprint(boxes)',
               "Execution success. Output: [(300, 140, 48, 52), (300, 192, 48, 61)]. The verification image highlights the Tuesday box.",
               "Thực thi thành công. Kết quả: [(300, 140, 48, 52), (300, 192, 48, 61)]. Ảnh kiểm chứng tô hộp Tuesday."),
            _S("The box is correct. I compute the median.", "Hộp đúng. Tôi tính trung vị.",
               'print(compute_boxplot_entity(chart_image, boxes, entity_of_interest="median", y_axis_tickers=metadata.get("y_axis_tickers")))',
               "Execution success. Output: 31.6", "Thực thi thành công. Kết quả: 31.6"),
        ),
        "31.6",
    ),
    # ----------------------------------------------------------------- Candlestick
    "candlestick": ICLExample(
        "Below is an example with a candlestick chart (candle body = open/close, wick = low/high).",
        "Ví dụ với biểu đồ nến (thân = giá mở/đóng, bấc = giá thấp/cao).",
        "What was the highest price on 2019-05-03?",
        "Giá cao nhất ngày 2019-05-03 là bao nhiêu?",
        (
            _S("I treat the candle as a box and locate it by its date.", "Tôi xem cây nến như một hộp và tìm theo ngày.",
               'candle = get_boxplot(chart_image, ticker_label="2019-05-03")\nprint(candle)',
               "Execution success. Output: [(455, 210, 14, 60)]", "Thực thi thành công. Kết quả: [(455, 210, 14, 60)]"),
            _S("The highest price is the top end of the wick, i.e. the 'max' entity.", "Giá cao nhất là đầu trên của bấc, tức đại lượng 'max'.",
               'print(compute_boxplot_entity(chart_image, candle, entity_of_interest="max", y_axis_tickers=metadata.get("y_axis_tickers")))',
               "Execution success. Output: 52.3", "Thực thi thành công. Kết quả: 52.3"),
        ),
        "52.3",
    ),
    # ----------------------------------------------------------------- Radial / rose
    "radial": ICLExample(
        "Below is an example with a rose (polar area) chart whose radius encodes the value.",
        "Ví dụ với biểu đồ hoa hồng (bán kính mã hóa giá trị).",
        "What is the value for 'Sports'?",
        "Giá trị của 'Sports' là bao nhiêu?",
        (
            _S("I get the color of Sports and its petal.", "Tôi lấy màu của Sports và cánh tương ứng.",
               'legend_image, labeled_legend, bbox_mapping = annotate_legend(chart_image, legend=metadata.get("legend"))\nrgb = get_marker_rgb(legend_image, bbox_mapping, text_of_interest="Sports")\nsegment = get_radial(chart_image, rgb_of_interest=rgb)\nprint(rgb, segment)',
               "Execution success. Output: (148, 103, 189) (410, 150, 120, 170)", "Thực thi thành công. Kết quả: (148, 103, 189) (410, 150, 120, 170)"),
            _S("I estimate the center, the outer reference circle and the petal radius, then check the image.",
               "Tôi ước lượng tâm, vòng tham chiếu ngoài và bán kính cánh, rồi kiểm tra ảnh.",
               "vis, cx, cy, r_outer, r_max = analyze_radial_geometry(chart_image, segment)\ndisplay(vis)\nprint(cx, cy, r_outer, r_max)",
               "Execution success. Output: 400 400 300.0 180.0. The center and outer circle are drawn correctly.",
               "Thực thi thành công. Kết quả: 400 400 300.0 180.0. Tâm và vòng ngoài được vẽ đúng."),
            _S("The outermost circle corresponds to 100 (largest radial tick).", "Vòng ngoài cùng ứng với 100 (mốc bán kính lớn nhất).",
               "print(estimate_radial_value(chart_image, cx, cy, r_outer, r_max, reference_circle_value=100))",
               "Execution success. Output: 60.0", "Thực thi thành công. Kết quả: 60.0"),
        ),
        "60",
    ),
    # ----------------------------------------------------------------- Radar
    "radar": ICLExample(
        "Below is an example with a radar chart (value = distance from the center along the category spoke).",
        "Ví dụ với biểu đồ radar (giá trị = khoảng cách từ tâm theo nan của hạng mục).",
        "What score does Team A have in 'Defense'?",
        "Team A đạt bao nhiêu điểm ở 'Defense'?",
        (
            _S("I get the color of Team A and its polygon.", "Tôi lấy màu Team A và đa giác của nó.",
               'legend_image, labeled_legend, bbox_mapping = annotate_legend(chart_image, legend=metadata.get("legend"))\nrgb = get_marker_rgb(legend_image, bbox_mapping, text_of_interest="Team A")\npolygon = get_radial(chart_image, rgb_of_interest=rgb)\nprint(rgb, polygon)',
               "Execution success. Output: (214, 39, 40) (220, 160, 380, 360)", "Thực thi thành công. Kết quả: (214, 39, 40) (220, 160, 380, 360)"),
            _S("I measure the polygon radius along the 'Defense' spoke.", "Tôi đo bán kính đa giác theo nan 'Defense'.",
               'vis, cx, cy, r_outer, r_max = analyze_radial_geometry(chart_image, polygon, ticker_label="Defense")\ndisplay(vis)\nprint(cx, cy, r_outer, r_max)',
               "Execution success. Output: 410 340 250.0 175.0. The ray toward 'Defense' hits the red polygon.",
               "Thực thi thành công. Kết quả: 410 340 250.0 175.0. Tia hướng 'Defense' chạm đa giác đỏ."),
            _S("The outer ring is the largest radial tick.", "Vòng ngoài là mốc bán kính lớn nhất.",
               'outer_value = max(float(t) for t in metadata.get("radial_axis_tickers") or [100])\nprint(estimate_radial_value(chart_image, cx, cy, r_outer, r_max, reference_circle_value=outer_value))',
               "Execution success. Output: 70.0", "Thực thi thành công. Kết quả: 70.0"),
        ),
        "70",
    ),
    # ----------------------------------------------------------------- Combination / multi-axes
    "combination": ICLExample(
        "Below is an example with a bar + line chart with two y-axes.",
        "Ví dụ với biểu đồ cột + đường có hai trục y.",
        "What is the profit margin (line, right axis) in 2018?",
        "Biên lợi nhuận (đường, trục phải) năm 2018 là bao nhiêu?",
        (
            _S("The line series uses the right y-axis. I get its color and its point at 2018.",
               "Chuỗi đường dùng trục y phải. Tôi lấy màu và điểm của nó tại 2018.",
               'legend_image, labeled_legend, bbox_mapping = annotate_legend(chart_image, legend=metadata.get("legend"))\nrgb = get_marker_rgb(legend_image, bbox_mapping, text_of_interest="Profit margin")\ndots = get_edgepoints(chart_image, rgb_of_interest=rgb, ticker_label="2018", lineplot_get_dot=True)\nprint(rgb, dots)',
               "Execution success. Output: (255, 127, 14) [(388, 150), (388, 156)]", "Thực thi thành công. Kết quả: (255, 127, 14) [(388, 150), (388, 156)]"),
            _S("I map the y pixel with the RIGHT axis.", "Tôi quy đổi y theo trục PHẢI.",
               'vals, pix = axis_localizer(chart_image, axis="right_y", axis_tickers=metadata.get("right_y_axis_tickers"))\nprint(interpolate_pixel_to_value(153, vals, pix))',
               "Execution success. Output: 12.4", "Thực thi thành công. Kết quả: 12.4"),
        ),
        "12.4",
    ),
}

# Ánh xạ khóa chuẩn / họ biểu đồ -> khóa ví dụ
_EXAMPLE_FOR: dict[str, str] = {
    "bar_horizontal": "bar_horizontal",
    "bar": "bar", "histogram": "bar",
    "stacked_bar": "stacked_bar",
    "line": "line", "area": "area",
    "scatter": "scatter", "bubble": "scatter",
    "pie": "pie", "treemap": "treemap",
    "box": "box", "candlestick": "candlestick",
    "radial": "radial", "radar": "radar",
    "combination": "combination",
    "heatmap": "heatmap",
}

ICL_GUIDELINES_EN = """GUIDELINES (self-verification, recovery and fallback):
- After every tool call that shows an image, LOOK at it: is the highlighted bar/segment/point the one the question asks about (right color, right category, right axis)? If not, change parameters (e.g. another ticker_label spelling, rgb from a different legend label, bar_orientation, axis='right_y', segmentation_model='color' instead of 'SAM') or switch to an alternative tool.
- If annotate_legend finds no legend, pick the series color from segment_and_mark masks ('rgb' field).
- If axis_localizer fails, pass axis_tickers from the metadata or increase axis_threshold (e.g. 0.3).
- Check that values are plausible (within the axis range, a share between 0 and 100, the sign makes sense). Doubt a tool only when its verification image highlights the WRONG element (wrong color, category or axis) or the result is implausible. When the tool picked the right element, a value converted through the axis is more accurate than your visual estimate: do not discard it just because it differs from what you see, give the ANSWER.
- If the chart already prints the needed numbers, you may read them directly without tools.
- If, after several attempts, tool results stay unreliable (empty edge points, no bar found, implausible values), output a line FALLBACK: <short reason>.
- Give the final answer as a single number or short phrase (no units unless asked): ANSWER: <answer> then TERMINATE."""

ICL_GUIDELINES_VI = """HƯỚNG DẪN (tự kiểm chứng, phục hồi và fallback):
- Sau mỗi lần tool hiển thị ảnh, hãy QUAN SÁT: thanh/đoạn/điểm được tô có đúng đối tượng câu hỏi hỏi (đúng màu, đúng hạng mục, đúng trục) không? Nếu sai, đổi tham số (vd cách viết ticker_label khác, lấy rgb từ nhãn chú giải khác, bar_orientation, axis='right_y', segmentation_model='color' thay cho 'SAM') hoặc đổi sang tool khác.
- Nếu annotate_legend không thấy chú giải, lấy màu từ trường 'rgb' của mask trong segment_and_mark.
- Nếu axis_localizer lỗi, truyền axis_tickers từ metadata hoặc tăng axis_threshold (vd 0.3).
- Kiểm tra tính hợp lý (nằm trong khoảng trục, tỉ lệ từ 0 đến 100, dấu hợp lý). Chỉ nghi ngờ tool khi ảnh kiểm chứng tô SAI đối tượng (sai màu, sai hạng mục, sai trục) hoặc kết quả vô lý. Khi tool đã chọn đúng đối tượng, số quy đổi qua trục chính xác hơn ước lượng bằng mắt: không bỏ số đó chỉ vì lệch so với cảm nhận trên ảnh, hãy đưa ra ANSWER.
- Nếu biểu đồ đã in sẵn con số cần tìm, có thể đọc trực tiếp không cần tool.
- Nếu sau vài lần thử kết quả tool vẫn không đáng tin (không có điểm biên, không thấy cột, giá trị vô lý), xuất dòng FALLBACK: <lý do ngắn>.
- Trả lời cuối bằng một con số hoặc cụm từ ngắn (không kèm đơn vị trừ khi được hỏi): ANSWER: <đáp án> rồi TERMINATE."""


def render_icl_example(example: ICLExample, lang: str = "en") -> str:
    """Dựng một ví dụ ICL thành văn bản THOUGHT/ACTION/OBSERVATION.

    Args:
        example: Ví dụ.
        lang: "en" | "vi".

    Returns:
        Văn bản ví dụ.
    """
    vi = lang == "vi"
    lines = [
        example.title_vi if vi else example.title_en,
        f"# USER REQUEST #: <chart image> {example.question_vi if vi else example.question_en}",
        "# USER IMAGE stored in chart_image, as a PIL image.",
    ]
    for i, st in enumerate(example.steps):
        lines += [
            f"THOUGHT {i}: {st.thought_vi if vi else st.thought_en}",
            f"ACTION {i}:",
            f"```python\n{st.code}\n```",
            f"OBSERVATION: {st.obs_vi if vi else st.obs_en}",
            "—",
        ]
    lines.append(f"ANSWER: {example.answer}\nTERMINATE")
    return "\n".join(lines)


def icl_key_for(chart_type: str | None) -> str | None:
    """Khóa ví dụ ICL ứng với một loại biểu đồ.

    Args:
        chart_type: Tên loại (tự do hoặc chuẩn).

    Returns:
        Khóa trong ICL_EXAMPLES hoặc None nếu không có ví dụ phù hợp.
    """
    key = canonicalize_chart_type(chart_type)
    return _EXAMPLE_FOR.get(key) or _EXAMPLE_FOR.get(chart_family(key))


def retrieve_icl_example(chart_type: str | None, lang: str = "en", include_guidelines: bool = True) -> str:
    """Lấy khối ICL cho loại biểu đồ (rỗng nếu không có ví dụ, đúng như paper).

    Args:
        chart_type: Loại biểu đồ từ metadata.
        lang: "en" | "vi".
        include_guidelines: Thêm khối GUIDELINES sau ví dụ.

    Returns:
        Văn bản ICL (có thể rỗng).
    """
    key = icl_key_for(chart_type)
    if key is None:
        return ""
    text = render_icl_example(ICL_EXAMPLES[key], lang)
    if include_guidelines:
        text += "\n\n" + (ICL_GUIDELINES_VI if lang == "vi" else ICL_GUIDELINES_EN)
    return text


def retrieve_icl_example_en(chart_type: str | None) -> str:
    """Tương thích ngược: ICL tiếng Anh.

    Args:
        chart_type: Loại biểu đồ.

    Returns:
        Văn bản ICL.
    """
    return retrieve_icl_example(chart_type, "en")


def retrieve_icl_example_vi(chart_type: str | None) -> str:
    """Tương thích ngược: ICL tiếng Việt.

    Args:
        chart_type: Loại biểu đồ.

    Returns:
        Văn bản ICL.
    """
    return retrieve_icl_example(chart_type, "vi")
