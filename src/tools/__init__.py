"""Thư viện công cụ của ChartAgent: 16 công cụ của paper (7 universal + 9 chart-specific) + 2 công cụ ảnh
cơ bản cho ablation, cùng hàm dựng namespace cho executor theo bộ công cụ.

Bộ công cụ (`toolset`) dùng trong các thí nghiệm:
- "chart": 16 công cụ của paper (ChartAgent, E6) + get_heatmap_cells, get_ring_sectors (đồ án thêm; chỉ mô tả
  trong prompt của heatmap / pie).
- "chart+basic": 16 công cụ + crop/zoom (biến thể tùy chọn).
- "basic": chỉ crop/zoom (ablation E5: ReAct + tool ảnh thông thường).
- "none": không công cụ thị giác, chỉ Python tính toán (ablation E4: ReAct không tool).

Usage:
    from src.tools import CHART_TOOLS_NAMESPACE, tool_names_for
    print(len(CHART_TOOLS_NAMESPACE))      # 18
    print(tool_names_for("basic"))         # ['crop', 'zoom']
"""

from src.tools.basic_tools import BASIC_TOOLS_NAMESPACE, crop, zoom
from src.tools.chart_specific_tools import (
    RadialSegment,
    analyze_radial_geometry,
    compute_bar_height,
    compute_boxplot_entity,
    compute_segment_area,
    estimate_radial_value,
    get_bar,
    get_boxplot,
    get_edgepoints,
    get_heatmap_cells,
    get_radial,
    get_ring_sectors,
)
from src.tools.layout import ChartLayout, current_layout, layout_box, use_chart_layout
from src.tools.models_loader import (
    SAM_CHECKPOINT_URLS,
    VisionModelsRegistry,
    configure_from_config,
    configure_vision_models,
    get_vision_registry,
)
from src.tools.tracing import (TOOL_REGISTRY, capture_tool_calls, clear_tool_cache, configure_tool_cache, emit_visual,
                               tool_cache_stats)
from src.tools.universal_tools import (
    LegendMapping,
    annotate_legend,
    arithmetic,
    axis_localizer,
    clean_chart_image,
    get_marker_rgb,
    interpolate_pixel_to_value,
    segment_and_mark,
)

UNIVERSAL_TOOLS = {
    "annotate_legend": annotate_legend,
    "get_marker_rgb": get_marker_rgb,
    "clean_chart_image": clean_chart_image,
    "segment_and_mark": segment_and_mark,
    "axis_localizer": axis_localizer,
    "interpolate_pixel_to_value": interpolate_pixel_to_value,
    "arithmetic": arithmetic,
}

CHART_SPECIFIC_TOOLS = {
    "compute_segment_area": compute_segment_area,
    "get_bar": get_bar,
    "compute_bar_height": compute_bar_height,
    "get_boxplot": get_boxplot,
    "compute_boxplot_entity": compute_boxplot_entity,
    "get_edgepoints": get_edgepoints,
    "get_radial": get_radial,
    "analyze_radial_geometry": analyze_radial_geometry,
    "estimate_radial_value": estimate_radial_value,
    "get_heatmap_cells": get_heatmap_cells,  # ngoài 16 tool của paper, chỉ đưa vào prompt cho heatmap
    "get_ring_sectors": get_ring_sectors,    # ngoài 16 tool của paper, chỉ đưa vào prompt cho pie / ring
}

CHART_TOOLS_NAMESPACE = {**UNIVERSAL_TOOLS, **CHART_SPECIFIC_TOOLS}

TOOLSETS = ("none", "basic", "chart", "chart+basic")


def tool_names_for(toolset: str) -> list[str]:
    """Danh sách tên công cụ thuộc một bộ công cụ.

    Args:
        toolset: "none" | "basic" | "chart" | "chart+basic".

    Returns:
        Danh sách tên công cụ.

    Raises:
        ValueError: Nếu bộ công cụ không hợp lệ.
    """
    if toolset == "none":
        return []
    if toolset == "basic":
        return list(BASIC_TOOLS_NAMESPACE)
    if toolset == "chart":
        return list(CHART_TOOLS_NAMESPACE)
    if toolset == "chart+basic":
        return list(CHART_TOOLS_NAMESPACE) + list(BASIC_TOOLS_NAMESPACE)
    raise ValueError(f"toolset không hợp lệ: {toolset!r} (chọn {TOOLSETS}).")


def tools_namespace(toolset: str) -> dict:
    """Dict tên -> hàm của một bộ công cụ (để nạp vào executor).

    Args:
        toolset: Tên bộ công cụ.

    Returns:
        Dict công cụ.
    """
    all_tools = {**CHART_TOOLS_NAMESPACE, **BASIC_TOOLS_NAMESPACE}
    return {name: all_tools[name] for name in tool_names_for(toolset)}


__all__ = [
    "BASIC_TOOLS_NAMESPACE",
    "CHART_SPECIFIC_TOOLS",
    "CHART_TOOLS_NAMESPACE",
    "ChartLayout",
    "LegendMapping",
    "RadialSegment",
    "SAM_CHECKPOINT_URLS",
    "TOOLSETS",
    "TOOL_REGISTRY",
    "UNIVERSAL_TOOLS",
    "VisionModelsRegistry",
    "capture_tool_calls",
    "clear_tool_cache",
    "configure_from_config",
    "configure_tool_cache",
    "configure_vision_models",
    "crop",
    "current_layout",
    "emit_visual",
    "get_vision_registry",
    "layout_box",
    "tool_cache_stats",
    "tool_names_for",
    "tools_namespace",
    "use_chart_layout",
    "zoom",
    *CHART_TOOLS_NAMESPACE.keys(),
]
