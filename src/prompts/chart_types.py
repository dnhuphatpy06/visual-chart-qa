"""Danh mục loại biểu đồ: mô tả, dấu hiệu nhận biết và chiến lược dùng tool cho từng loại.

Paper (Bảng 5, Appendix F) chỉ liệt kê loại biểu đồ mà mỗi tool phục vụ; đồ án bổ sung danh mục này để:
1. Chuẩn hóa tên loại biểu đồ từ nhiều nguồn (ChartX: `bar_chart_num`, `multi-axes`, `rings`...;
   ChartBench: `vertical_stacked`, `InteSun`...; ViChart: `bar_v`, `combo`...; và chuỗi tự do do MLLM
   trả về trong metadata như "stacked bar chart", "donut chart") về một khóa chuẩn (`canonicalize_chart_type`).
2. Gom khóa chuẩn thành HỌ biểu đồ (`family`) để chọn ví dụ ICL và nhóm tool liên quan.
3. Đưa vào prompt một đoạn "hướng dẫn theo loại biểu đồ" (`render_chart_type_guide`) mô tả cách đọc
   biểu đồ và chuỗi tool nên dùng — giúp model nhỏ (7B) bớt chọn sai tool.
4. Thống kê kết quả theo loại/họ biểu đồ trong notebook phân tích.

Usage:
    from src.prompts.chart_types import canonicalize_chart_type, get_chart_type_info, render_chart_type_guide
    key = canonicalize_chart_type("Stacked bar chart")      # "bar_stacked"
    info = get_chart_type_info(key); print(info.family)      # "stacked_bar"
    print(render_chart_type_guide(key, lang="vi"))
"""

from __future__ import annotations

import re
from dataclasses import dataclass


# Biểu đồ tròn và vành khuyên dùng chung: metadata gọi cả hai là "pie"
PIE_STRATEGY_EN = (
    "Printed values: read them. Otherwise call get_ring_sectors(chart_image, legend=metadata.get('legend')) ONCE and "
    "compute on rings[i]['values'] (already percentages of ring i; never add up sectors of different rings). Choose the "
    "ring by rings[i]['text'] / ['position'] and the verification image; use the exact names shown. A difference in "
    "percentage points is a plain subtraction. Only if the tool raises an error: compute_segment_area for the whole "
    "chart and for the category color -> arithmetic(part, total, 'percentage')."
)
PIE_STRATEGY_VI = (
    "Có số in sẵn: đọc trực tiếp. Nếu không: gọi get_ring_sectors(chart_image, legend=metadata.get('legend')) MỘT lần "
    "rồi tính trên rings[i]['values'] (đã là phần trăm của vành i; không cộng múi của các vành khác nhau). Chọn vành theo "
    "rings[i]['text'] / ['position'] và ảnh kiểm chứng; dùng đúng tên in ra. Chênh lệch điểm phần trăm là phép trừ. Chỉ "
    "khi tool báo lỗi: compute_segment_area cho toàn biểu đồ và cho màu hạng mục -> arithmetic(part, total, 'percentage')."
)


@dataclass(frozen=True)
class ChartTypeInfo:
    """Thông tin một loại biểu đồ.

    Attributes:
        key: Khóa chuẩn (snake_case).
        family: Họ biểu đồ (dùng chọn ICL/tool): bar, stacked_bar, line, area, scatter, bubble, pie,
            treemap, box, candlestick, radial, radar, heatmap, funnel, combination, histogram, other.
        name_en / name_vi: Tên hiển thị.
        description_en / description_vi: Mô tả cấu trúc trực quan và cách mã hóa dữ liệu.
        strategy_en / strategy_vi: Chiến lược trả lời câu hỏi số bằng tool.
    """

    key: str
    family: str
    name_en: str
    name_vi: str
    description_en: str
    description_vi: str
    strategy_en: str
    strategy_vi: str


_BAR_STRAT_EN = "annotate_legend + get_marker_rgb (if several series) -> get_bar(rgb_of_interest, ticker_label) -> check the verification image -> compute_bar_height(bar, y_axis_tickers=metadata['y_axis_tickers']). To count, sum or compare shares over many categories, loop over the category tick labels and call get_bar for each one; with a single series do NOT pass a color (negative bars often use another color)."
_COMBO_STRAT_EN = (
    "Pick the axis by the UNIT and NAME of the quantity asked (axis titles, legend, axis title colors), not the left axis by default. "
    "Bars and a line may share one color: they are different quantities, decide which one the question is about first. "
    "Negative bars often use a color that is not in the legend: with a single bar series do NOT pass a color. "
    "If quarters/months repeat under year labels, add the year to ticker_label (e.g. 'Quý 3/2024'). "
    "To count or find the tallest/shortest bar, call get_bar without ticker_label: it prints every bar. "
    "Bars on the right axis: get_bar(..., bar_orientation='vertical-right') + compute_bar_height(..., 'vertical-right'); "
    "lines on the right axis: axis_localizer(axis='right_y')."
)
_COMBO_STRAT_VI = (
    "Chọn trục theo ĐƠN VỊ và TÊN của đại lượng được hỏi (tên trục, chú giải, màu tên trục), không mặc định trục trái. "
    "Cột và đường có thể cùng màu: đó là hai đại lượng khác nhau, xác định câu hỏi về cột hay đường trước khi đọc. "
    "Cột âm thường có màu không có trong chú giải: biểu đồ chỉ một chuỗi cột thì KHÔNG truyền màu. "
    "Quý/tháng lặp lại dưới các nhãn năm thì ghi ticker_label kèm năm (vd 'Quý 3/2024'). "
    "Đếm hoặc tìm cột cao/thấp nhất: gọi get_bar không có ticker_label, tool in ra mọi cột. "
    "Cột theo trục phải: get_bar(..., bar_orientation='vertical-right') + compute_bar_height(..., 'vertical-right'); "
    "đường theo trục phải: axis_localizer(axis='right_y')."
)
_BAR_STRAT_VI = "annotate_legend + get_marker_rgb (nếu nhiều chuỗi) -> get_bar(rgb_of_interest, ticker_label) -> kiểm tra ảnh -> compute_bar_height(bar, y_axis_tickers=metadata['y_axis_tickers']). Đếm, cộng hay tính tỉ lệ qua nhiều hạng mục thì lặp trên các mốc của trục hạng mục và gọi get_bar cho từng mốc; biểu đồ một chuỗi thì KHÔNG truyền màu (cột âm thường khác màu)."

CHART_TYPES: dict[str, ChartTypeInfo] = {
    info.key: info
    for info in [
        ChartTypeInfo(
            "bar_vertical", "bar", "vertical bar chart", "biểu đồ cột đứng",
            "Rectangular bars rising from a baseline; bar HEIGHT along the y-axis encodes the value, categories on the x-axis. Grouped bars place one bar per series side by side.",
            "Các thanh chữ nhật mọc từ đường gốc; CHIỀU CAO theo trục y mã hóa giá trị, hạng mục nằm trên trục x. Cột nhóm đặt mỗi chuỗi một thanh cạnh nhau.",
            _BAR_STRAT_EN, _BAR_STRAT_VI,
        ),
        ChartTypeInfo(
            "bar_horizontal", "bar", "horizontal bar chart", "biểu đồ thanh ngang",
            "Bars extend horizontally; bar LENGTH along the x-axis encodes the value, categories are on the y-axis.",
            "Thanh nằm ngang; CHIỀU DÀI theo trục x mã hóa giá trị, hạng mục nằm trên trục y.",
            "get_bar(..., bar_orientation='horizontal') -> compute_bar_height(bar, bar_orientation='horizontal', x_axis_tickers=metadata['x_axis_tickers']).",
            "get_bar(..., bar_orientation='horizontal') -> compute_bar_height(bar, bar_orientation='horizontal', x_axis_tickers=metadata['x_axis_tickers']).",
        ),
        ChartTypeInfo(
            "bar_stacked", "stacked_bar", "stacked bar chart", "biểu đồ cột chồng",
            "Each bar is split into colored segments, one per series, stacked on top of each other; a segment's value is its own height (top minus bottom), not the cumulative top.",
            "Mỗi cột chia thành các đoạn màu (mỗi chuỗi một đoạn) chồng lên nhau; giá trị của một đoạn là chiều cao riêng của nó (đỉnh trừ đáy), không phải đỉnh tích lũy.",
            "Get the series color from the legend, get_bar with that color and the category label (returns only that segment), then compute_bar_height (it measures top minus bottom of the segment).",
            "Lấy màu chuỗi từ chú giải, get_bar với màu đó và nhãn hạng mục (chỉ trả về đúng đoạn đó), rồi compute_bar_height (đo đỉnh trừ đáy của đoạn).",
        ),
        ChartTypeInfo(
            "bar_percent_stacked", "stacked_bar", "100% stacked bar chart", "biểu đồ cột chồng 100%",
            "Stacked bars that all reach 100%; each segment encodes a share of the category total.",
            "Cột chồng có tổng luôn bằng 100%; mỗi đoạn là tỉ trọng trong tổng của hạng mục.",
            "Same as stacked bars; the axis is 0-100 so compute_bar_height directly gives the percentage.",
            "Như cột chồng; trục 0-100 nên compute_bar_height trả về trực tiếp phần trăm.",
        ),
        ChartTypeInfo(
            "bar_3d", "bar", "3D bar chart", "biểu đồ cột 3D",
            "Bars drawn with perspective on a 3D grid (several rows of bars); heights are distorted by perspective, so pixel measurements are approximate.",
            "Cột vẽ phối cảnh trên lưới 3 chiều (nhiều hàng cột); chiều cao bị méo phối cảnh nên đo pixel chỉ xấp xỉ.",
            "Try get_bar + compute_bar_height on the front face; if the axis cannot be localized or the result is implausible, output FALLBACK.",
            "Thử get_bar + compute_bar_height trên mặt trước của cột; nếu không định vị được trục hoặc kết quả vô lý thì FALLBACK.",
        ),
        ChartTypeInfo(
            "histogram", "histogram", "histogram", "biểu đồ tần suất (histogram)",
            "Adjacent bars without gaps over numeric bins; bar height is the frequency/count of the bin.",
            "Các cột liền nhau không khe hở trên các khoảng giá trị (bin); chiều cao là tần suất của khoảng.",
            "Treat as a vertical (or horizontal) bar chart: get_bar(ticker_label=<bin label>) -> compute_bar_height.",
            "Xử lý như biểu đồ cột: get_bar(ticker_label=<nhãn khoảng>) -> compute_bar_height.",
        ),
        ChartTypeInfo(
            "line", "line", "line chart", "biểu đồ đường",
            "Points connected by lines (one line per series, optionally with markers); the y position at each x tick encodes the value.",
            "Các điểm nối bằng đường (mỗi chuỗi một đường, có thể có điểm đánh dấu); vị trí theo trục y tại mỗi mốc x là giá trị.",
            "get_marker_rgb for the series -> get_edgepoints(rgb_of_interest, ticker_label, lineplot_get_dot=True) -> axis_localizer('y') -> interpolate_pixel_to_value(y). For the maximum, minimum, first/last value or counting turns, call get_edgepoints(rgb_of_interest, lineplot_get_dot=True) WITHOUT ticker_label: it returns points along the whole line and names the start, end, highest and lowest ones (smallest pixel y = highest value).",
            "get_marker_rgb lấy màu đường -> get_edgepoints(rgb_of_interest, ticker_label, lineplot_get_dot=True) -> axis_localizer('y') -> interpolate_pixel_to_value(y). Hỏi cao nhất, thấp nhất, giá trị đầu/cuối kỳ thì gọi get_edgepoints(rgb_of_interest, lineplot_get_dot=True) KHÔNG truyền ticker_label: nhận các điểm dọc cả đường, có ghi điểm đầu, cuối, cao nhất, thấp nhất (pixel y nhỏ nhất = giá trị cao nhất).",
        ),
        ChartTypeInfo(
            "area", "area", "area chart", "biểu đồ miền",
            "Like a line chart with the region under the line filled; in stacked area charts each band's value is its thickness (top minus bottom edge) at the x tick.",
            "Giống biểu đồ đường nhưng tô kín vùng dưới đường; với miền chồng, giá trị của mỗi dải là độ dày (biên trên trừ biên dưới) tại mốc x.",
            "get_edgepoints(rgb_of_interest, ticker_label) -> [(x, top), (x, bottom)] -> interpolate both with axis_localizer('y') and subtract (stacked) or use the top (single area). Sum of several adjacent stacked bands = value(top edge of the highest band) - value(bottom edge of the lowest band); the shared edge of two adjacent bands may differ by a few pixels, which is normal.",
            "get_edgepoints(rgb_of_interest, ticker_label) -> [(x, top), (x, bottom)] -> nội suy cả hai bằng axis_localizer('y') rồi trừ (miền chồng) hoặc lấy biên trên (một miền). Tổng nhiều dải chồng liền nhau = giá trị(biên trên của dải cao nhất) - giá trị(biên dưới của dải thấp nhất); biên chung của hai dải kề nhau lệch vài pixel là bình thường.",
        ),
        ChartTypeInfo(
            "scatter", "scatter", "scatter plot", "biểu đồ phân tán",
            "Individual markers positioned by two numeric axes; values are read from both x and y positions.",
            "Các điểm rời đặt theo hai trục số; giá trị đọc từ cả vị trí x và y.",
            "get_edgepoints(rgb_of_interest) without ticker_label returns marker centroids; map x and y with axis_localizer('x'/'y') + interpolate_pixel_to_value.",
            "get_edgepoints(rgb_of_interest) không truyền ticker_label để lấy tâm các điểm; quy đổi x, y bằng axis_localizer('x'/'y') + interpolate_pixel_to_value.",
        ),
        ChartTypeInfo(
            "bubble", "bubble", "bubble chart", "biểu đồ bong bóng",
            "A scatter plot whose marker AREA encodes a third variable (and sometimes color a fourth).",
            "Biểu đồ phân tán trong đó DIỆN TÍCH bong bóng mã hóa biến thứ ba (đôi khi màu là biến thứ tư).",
            "Positions: as scatter. Relative sizes: compute_segment_area(filter_rgb=...) or segment_and_mark masks' 'area'. Size legends are often needed to convert area to value.",
            "Vị trí: như phân tán. Kích thước tương đối: compute_segment_area(filter_rgb=...) hoặc 'area' của mask từ segment_and_mark; thường cần chú giải kích thước để quy đổi.",
        ),
        ChartTypeInfo(
            "pie", "pie", "pie chart", "biểu đồ tròn",
            "A circle divided into sectors; each sector's ANGLE/AREA is proportional to its share of the total.",
            "Hình tròn chia thành các múi; GÓC/DIỆN TÍCH mỗi múi tỉ lệ với phần của nó trong tổng.",
            PIE_STRATEGY_EN,
            PIE_STRATEGY_VI,
        ),
        ChartTypeInfo(
            "ring", "pie", "donut / ring chart", "biểu đồ vành khuyên",
            "A pie chart with a hollow center; multi-ring charts stack several rings (each ring is its own distribution).",
            "Biểu đồ tròn rỗng tâm; biểu đồ nhiều vòng xếp nhiều vành (mỗi vành là một phân phối riêng).",
            PIE_STRATEGY_EN,
            PIE_STRATEGY_VI,
        ),
        ChartTypeInfo(
            "rose", "radial", "rose (Nightingale) chart", "biểu đồ hoa hồng (Nightingale)",
            "Equal-angle sectors whose RADIUS encodes the value, with concentric reference circles as the radial axis.",
            "Các múi có góc bằng nhau, BÁN KÍNH mã hóa giá trị; các vòng tròn đồng tâm là trục bán kính.",
            "get_radial(rgb_of_interest) -> analyze_radial_geometry(segment) -> estimate_radial_value(..., reference_circle_value=<value of the outermost circle>).",
            "get_radial(rgb_of_interest) -> analyze_radial_geometry(segment) -> estimate_radial_value(..., reference_circle_value=<giá trị vòng ngoài cùng>).",
        ),
        ChartTypeInfo(
            "radial_bar", "radial", "radial bar chart", "biểu đồ cột cực",
            "Bars bent into concentric arcs; the arc length/angle (or radius) encodes the value relative to a full circle.",
            "Các thanh uốn thành cung đồng tâm; độ dài cung/góc (hoặc bán kính) mã hóa giá trị so với vòng đầy.",
            "get_radial -> analyze_radial_geometry -> estimate_radial_value with the value of the reference circle.",
            "get_radial -> analyze_radial_geometry -> estimate_radial_value với giá trị của vòng tham chiếu.",
        ),
        ChartTypeInfo(
            "radar", "radar", "radar (spider) chart", "biểu đồ radar (mạng nhện)",
            "Each category is a spoke from the center; a series is a polygon whose distance from the center along a spoke encodes the value.",
            "Mỗi hạng mục là một nan từ tâm; mỗi chuỗi là một đa giác, khoảng cách từ tâm theo nan là giá trị.",
            "get_radial(rgb_of_interest) -> analyze_radial_geometry(segment, ticker_label=<category>) (radius along that spoke) -> estimate_radial_value with the outer ring value from metadata['radial_axis_tickers'].",
            "get_radial(rgb_of_interest) -> analyze_radial_geometry(segment, ticker_label=<hạng mục>) (bán kính theo nan đó) -> estimate_radial_value với giá trị vòng ngoài từ metadata['radial_axis_tickers'].",
        ),
        ChartTypeInfo(
            "treemap", "treemap", "treemap", "biểu đồ treemap",
            "Nested rectangles whose AREA is proportional to the value; labels (often with values) are printed inside the tiles.",
            "Các hình chữ nhật lồng nhau có DIỆN TÍCH tỉ lệ với giá trị; nhãn (thường kèm số) in bên trong ô.",
            "If values are printed, read them. Otherwise segment_and_mark -> compute_segment_area(masks=..., filter_segment=[...]) for the tile and for all tiles -> percentage.",
            "Nếu số đã in sẵn thì đọc trực tiếp. Nếu không: segment_and_mark -> compute_segment_area(masks=..., filter_segment=[...]) cho ô cần tìm và toàn bộ ô -> tính phần trăm.",
        ),
        ChartTypeInfo(
            "box", "box", "box plot", "biểu đồ hộp",
            "Each box spans Q1 to Q3 with a median line; whiskers extend to the min and max (outliers as dots).",
            "Mỗi hộp trải từ Q1 tới Q3 với vạch trung vị; râu kéo tới min và max (điểm ngoại lai là chấm).",
            "get_boxplot(ticker_label; add rgb_of_interest when there are several series) returns one box per boxplot -> compute_boxplot_entity(chart_image, [box], entity_of_interest='median'|'q1'|'q3'|'min'|'max'|'iqr'|'range'|'mean'), one call per box. Charts drawn with markers (dots, diamonds, dashes) instead of boxes: pass rgb_of_interest and use 'median' on each returned element (its center), not 'max'/'min', and do not convert pixels by hand. For the largest/smallest observation include the outliers the tool prints. Multi-panel figure: crop tightly to one panel first, keeping its axis labels at the left edge. An average of n values is their sum divided once by n.",
            "get_boxplot(ticker_label; thêm rgb_of_interest khi có nhiều chuỗi) trả một hộp cho mỗi boxplot -> compute_boxplot_entity(chart_image, [box], entity_of_interest='median'|'q1'|'q3'|'min'|'max'|'iqr'|'range'|'mean'), mỗi hộp một lần gọi. Biểu đồ vẽ bằng marker (chấm, thoi, vạch) thay cho hộp: truyền rgb_of_interest và dùng 'median' trên từng phần tử trả về (tâm của nó), không dùng 'max'/'min', không tự quy đổi pixel. Hỏi giá trị quan sát lớn nhất/nhỏ nhất thì tính cả điểm ngoại lai tool in ra. Hình nhiều khung: cắt sát riêng một khung trước, nhãn trục của khung nằm ở mép trái. Trung bình của n giá trị là tổng của chúng chia một lần cho n.",
        ),
        ChartTypeInfo(
            "candlestick", "candlestick", "candlestick chart", "biểu đồ nến (candlestick)",
            "Financial chart: each candle's body spans open to close (color shows up/down), wicks span low to high.",
            "Biểu đồ tài chính: thân nến trải từ giá mở tới giá đóng (màu thể hiện tăng/giảm), bấc nến trải từ giá thấp tới giá cao.",
            "Treat candles as boxes: get_boxplot(ticker_label=<date>) -> compute_boxplot_entity with 'q1'/'q3' for the body ends and 'min'/'max' for the wick ends; the candle color tells which end is open vs close.",
            "Xem nến như hộp: get_boxplot(ticker_label=<ngày>) -> compute_boxplot_entity với 'q1'/'q3' cho hai đầu thân, 'min'/'max' cho hai đầu bấc; màu nến cho biết đầu nào là mở/đóng.",
        ),
        ChartTypeInfo(
            "heatmap", "heatmap", "heatmap", "bản đồ nhiệt (heatmap)",
            "A grid of cells whose COLOR encodes the value via a color bar; values are often printed in the cells.",
            "Lưới ô mà MÀU mã hóa giá trị theo thanh màu; giá trị thường in sẵn trong ô.",
            "Printed values: read them. Otherwise call get_heatmap_cells ONCE and compute on table['values']; never crop cells or compute pixel positions yourself. Use the exact names in table['rows'] / table['cols'] and print the list you count. No color bar: pass high_color and compare only within table['compare_within']. Write short code without comments.",
            "Có số in sẵn: đọc trực tiếp. Nếu không: gọi get_heatmap_cells MỘT lần rồi tính trên table['values']; không tự cắt ô hay tính tọa độ pixel. Dùng đúng tên trong table['rows'] / table['cols'] và in danh sách được đếm. Không có thang màu: truyền high_color và chỉ so trong phạm vi table['compare_within']. Viết code ngắn, không chú thích.",
        ),
        ChartTypeInfo(
            "funnel", "funnel", "funnel chart", "biểu đồ phễu",
            "Stacked horizontal stages narrowing downward; stage WIDTH encodes the value, values/percentages are often printed.",
            "Các tầng nằm ngang thu hẹp dần; ĐỘ RỘNG tầng mã hóa giá trị, số/phần trăm thường in sẵn.",
            "Read printed values when present; otherwise compare stage widths with segment_and_mark mask bboxes (ratio to the widest stage).",
            "Đọc số in sẵn nếu có; nếu không so độ rộng các tầng bằng bbox mask từ segment_and_mark (tỉ lệ với tầng rộng nhất).",
        ),
        ChartTypeInfo(
            "combination", "combination", "combination / multi-axes chart", "biểu đồ kết hợp / nhiều trục",
            "Several chart types (e.g. bars + lines) sharing the x-axis, often with a second y-axis on the right; each series is read against ITS OWN axis.",
            "Nhiều dạng biểu đồ (vd cột + đường) dùng chung trục x, thường có trục y thứ hai bên phải; mỗi chuỗi đọc theo TRỤC CỦA NÓ.",
            _COMBO_STRAT_EN,
            _COMBO_STRAT_VI,
        ),
        ChartTypeInfo(
            "other", "other", "other chart", "loại biểu đồ khác",
            "A chart type without dedicated tools (e.g. node-link diagram, table-like chart).",
            "Loại biểu đồ chưa có tool chuyên biệt (vd sơ đồ nút-cạnh, biểu đồ dạng bảng).",
            "Use universal tools only if they clearly help; otherwise output FALLBACK.",
            "Chỉ dùng tool chung khi thật sự hữu ích; nếu không thì FALLBACK.",
        ),
    ]
}

# Bí danh theo bộ dữ liệu -> khóa chuẩn (so khớp chính xác sau khi chuẩn hóa)
_ALIASES: dict[str, str] = {
    # ChartX
    "3d-bar": "bar_3d", "3d_bar": "bar_3d", "bar_chart": "bar_vertical", "bar_chart_num": "bar_vertical",
    "line_chart": "line", "line_chart_num": "line", "area_chart": "area", "pie_chart": "pie",
    "rings": "ring", "multi-axes": "combination", "multi_axes": "combination",
    # ChartBench (image_type)
    "vertical_single": "bar_vertical", "vertical_multi": "bar_vertical", "vertical_single_wi_anno": "bar_vertical",
    "horizontal_single": "bar_horizontal", "horizontal_multi": "bar_horizontal", "horizontal_single_wi_anno": "bar_horizontal",
    "vertical_stacked": "bar_stacked", "horizontal_stacked": "bar_stacked", "threed_stacked": "bar_stacked",
    "vertical_percent_stacked": "bar_percent_stacked", "horizontal_percent_stacked": "bar_percent_stacked",
    "threed_percent_stacked": "bar_percent_stacked", "threed_bar_multi": "bar_3d",
    "area_stack": "area", "area_percent": "area", "line_err": "line", "line_multi": "line", "line_single": "line",
    "line_multi_wi_anno": "line", "line_single_wi_anno": "line", "box_h": "box", "box_v": "box", "stock": "candlestick",
    "scatter_2d": "scatter", "scatter_2d_smooth": "scatter", "scatter_3d": "scatter",
    "intesun": "ring", "ring_wi_anno": "ring", "sector": "pie",
    "radar_multi": "radar", "radar_multi_fill": "radar", "radar_single": "radar", "radar_single_wi_anno": "radar",
    "bar_line": "combination", "line_line": "combination", "pie_bar": "combination", "pie_pie": "combination",
    "node_link_dir": "other", "node_link_undir": "other", "node_link": "other",
    # ViChart
    "bar_v": "bar_vertical", "bar_h": "bar_horizontal", "bar_grouped": "bar_vertical", "area_stacked": "area",
    "hist": "histogram", "combo": "combination",
}

# Từ khóa trong chuỗi tự do (metadata do MLLM sinh, có thể tiếng Việt) -> khóa chuẩn; xét theo thứ tự
_KEYWORDS: list[tuple[str, str]] = [
    (r"candle|nến", "candlestick"),
    (r"box|hộp", "box"),
    (r"radar|spider|mạng nhện", "radar"),
    (r"rose|nightingale|hoa hồng", "rose"),
    (r"radial|polar|cực", "radial_bar"),
    (r"donut|doughnut|ring|vành", "ring"),
    (r"pie|tròn|sector", "pie"),
    (r"treemap", "treemap"),
    (r"heat|nhiệt", "heatmap"),
    (r"funnel|phễu", "funnel"),
    (r"bubble|bong bóng", "bubble"),
    (r"scatter|phân tán", "scatter"),
    (r"histogram|tần suất", "histogram"),
    (r"combination|combo|multi-?ax|kết hợp|nhiều trục|dual|bar.*line|line.*bar", "combination"),
    (r"area|miền", "area"),
    (r"line|đường", "line"),
    (r"3d", "bar_3d"),
    (r"100%|percent.*stack|stack.*percent", "bar_percent_stacked"),
    (r"stack|chồng", "bar_stacked"),
    (r"horizontal|ngang", "bar_horizontal"),
    (r"bar|column|cột", "bar_vertical"),
]


def canonicalize_chart_type(text: str | None) -> str:
    """Đưa tên loại biểu đồ bất kỳ về khóa chuẩn.

    Args:
        text: Tên loại (từ dataset hoặc từ metadata MLLM), có thể None.

    Returns:
        Khóa chuẩn trong CHART_TYPES ("other" nếu không nhận ra).
    """
    if not text:
        return "other"
    raw = str(text).strip().lower()
    norm = re.sub(r"\s+", "_", raw)
    if norm in CHART_TYPES:
        return norm
    if norm in _ALIASES:
        return _ALIASES[norm]
    for pattern, key in _KEYWORDS:
        if re.search(pattern, raw):
            return key
    return "other"


def get_chart_type_info(key_or_text: str | None) -> ChartTypeInfo:
    """Lấy thông tin loại biểu đồ (chấp nhận cả tên chưa chuẩn hóa).

    Args:
        key_or_text: Khóa chuẩn hoặc tên tự do.

    Returns:
        ChartTypeInfo tương ứng.
    """
    return CHART_TYPES[canonicalize_chart_type(key_or_text)]


def chart_family(key_or_text: str | None) -> str:
    """Họ biểu đồ của một loại.

    Args:
        key_or_text: Khóa chuẩn hoặc tên tự do.

    Returns:
        Tên họ (vd "bar", "pie", "other").
    """
    return get_chart_type_info(key_or_text).family


def chart_type_vocabulary(lang: str = "en") -> str:
    """Danh sách tên loại biểu đồ (dùng gợi ý trong prompt trích metadata).

    Args:
        lang: "en" | "vi".

    Returns:
        Chuỗi các tên cách nhau bằng dấu phẩy.
    """
    return ", ".join(i.name_vi if lang == "vi" else i.name_en for i in CHART_TYPES.values() if i.key != "other")


def render_chart_type_guide(key_or_text: str | None, lang: str = "en") -> str:
    """Đoạn hướng dẫn theo loại biểu đồ chèn vào prompt của agent.

    Args:
        key_or_text: Loại biểu đồ (khóa chuẩn hoặc tên tự do từ metadata).
        lang: "en" | "vi".

    Returns:
        Đoạn văn bản nhiều dòng (rỗng nếu không biết loại).
    """
    info = get_chart_type_info(key_or_text)
    if info.key == "other" and not key_or_text:
        return ""
    if lang == "vi":
        return (
            f"HƯỚNG DẪN THEO LOẠI BIỂU ĐỒ ({info.name_vi}):\n"
            f"- Cấu trúc: {info.description_vi}\n"
            f"- Chiến lược gợi ý: {info.strategy_vi}"
        )
    return (
        f"CHART TYPE GUIDE ({info.name_en}):\n"
        f"- Structure: {info.description_en}\n"
        f"- Suggested strategy: {info.strategy_en}"
    )
