"""Export toàn bộ 16 công cụ ChartAgent sẵn sàng nạp vào môi trường thực thi Python."""

from src.tools.chart_specific_tools import (
    analyze_radial_geometry,
    compute_bar_height,
    compute_boxplot_entity,
    compute_segment_area,
    estimate_radial_value,
    get_bar,
    get_boxplot,
    get_edgepoints,
    get_radial,
)
from src.tools.models_loader import VisionModelsRegistry, configure_vision_models, get_vision_registry
from src.tools.universal_tools import (
    annotate_legend,
    arithmetic,
    axis_localizer,
    clean_chart_image,
    get_marker_rgb,
    interpolate_pixel_to_value,
    segment_and_mark,
)

CHART_TOOLS_NAMESPACE = {
    # 7 Universal Tools
    "annotate_legend": annotate_legend,
    "get_marker_rgb": get_marker_rgb,
    "clean_chart_image": clean_chart_image,
    "segment_and_mark": segment_and_mark,
    "axis_localizer": axis_localizer,
    "interpolate_pixel_to_value": interpolate_pixel_to_value,
    "arithmetic": arithmetic,
    # 9 Chart-specific Tools
    "compute_segment_area": compute_segment_area,
    "get_bar": get_bar,
    "compute_bar_height": compute_bar_height,
    "get_boxplot": get_boxplot,
    "compute_boxplot_entity": compute_boxplot_entity,
    "get_edgepoints": get_edgepoints,
    "get_radial": get_radial,
    "analyze_radial_geometry": analyze_radial_geometry,
    "estimate_radial_value": estimate_radial_value,
}

__all__ = ["CHART_TOOLS_NAMESPACE", "VisionModelsRegistry", "configure_vision_models", "get_vision_registry"]
