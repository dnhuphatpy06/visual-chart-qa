"""Kiểm tra tính nhất quán giữa prompt và code: tài liệu tool khớp chữ ký thật, ví dụ ICL chỉ gọi tool có thật
với tham số hợp lệ, alias loại biểu đồ, và prompt dựng được cho mọi cấu hình. Không chạy model.

Usage:
    python -m pytest tests/test_prompts_consistency.py -q
    python tests/run_tests.py
"""

from __future__ import annotations

import ast
import inspect

from src.prompts import get_prompts
from src.prompts.agent_prompt import build_agent_user_prompt
from src.prompts.chart_types import CHART_TYPES, canonicalize_chart_type, chart_family
from src.prompts.icl_examples import ICL_EXAMPLES, retrieve_icl_example
from src.prompts.react_prompt import build_react_prompt
from src.prompts.tool_definitions import TOOL_DOCS, render_tool_definitions
from src.tools import TOOLSETS, tools_namespace


def _real_tools() -> dict:
    """Mọi tool có thể nạp vào executor (chart + basic).

    Returns:
        Dict tên -> hàm.
    """
    return tools_namespace("chart+basic")


def _doc_params(signature: str) -> list[str]:
    """Tên tham số trong chuỗi chữ ký của tài liệu tool.

    Args:
        signature: Chuỗi "def f(a: int, b=1) -> ...:".

    Returns:
        Danh sách tên tham số.
    """
    src = signature.strip().rstrip(":") + ": pass"
    src = src.replace("PIL.Image.Image", "object")
    fn = ast.parse(src).body[0]
    return [a.arg for a in fn.args.args]


def test_tool_docs_match_real_signatures() -> None:
    """Mỗi tool được mô tả trong prompt phải tồn tại và có đúng danh sách tham số."""
    real = _real_tools()
    for doc in TOOL_DOCS:
        assert doc.name in real, f"Tool {doc.name} có trong prompt nhưng không có trong code"
        sig = inspect.signature(real[doc.name])
        real_params = list(sig.parameters)
        documented = _doc_params(doc.signature)
        # Prompt (theo paper) phải là tiền tố của chữ ký thật; tham số thêm trong code phải có giá trị mặc
        # định
        assert real_params[: len(documented)] == documented, f"{doc.name}: prompt {documented} != code {real_params}"
        for extra in real_params[len(documented):]:
            assert sig.parameters[extra].default is not inspect.Parameter.empty, f"{doc.name}.{extra} thiếu mặc định"


def test_all_chart_tools_documented() -> None:
    """Mọi tool trong namespace chart đều có tài liệu trong prompt."""
    documented = {d.name for d in TOOL_DOCS}
    missing = set(tools_namespace("chart")) - documented
    assert not missing, f"Thiếu tài liệu: {missing}"


def test_icl_examples_call_valid_tools() -> None:
    """Code trong ví dụ ICL chỉ gọi tool có thật với keyword hợp lệ và số tham số vị trí hợp lệ."""
    real = _real_tools()
    for key, ex in ICL_EXAMPLES.items():
        for step in ex.steps:
            tree = ast.parse(step.code)
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in real:
                    sig = inspect.signature(real[node.func.id])
                    params = list(sig.parameters)
                    for kw in node.keywords:
                        assert kw.arg in params, f"ICL {key}: {node.func.id}() không có tham số {kw.arg}"
                    assert len(node.args) <= len(params), f"ICL {key}: {node.func.id}() thừa tham số vị trí"


def test_chart_type_aliases() -> None:
    """Tên loại biểu đồ của ChartX/ChartBench/ViChart được chuẩn hóa đúng."""
    cases = {
        "bar_chart": "bar_vertical", "bar_chart_num": "bar_vertical", "3D-Bar": "bar_3d", "line_chart": "line",
        "pie_chart": "pie", "rings": "ring", "rose": "rose", "radar": "radar", "treemap": "treemap",
        "box": "box", "candlestick": "candlestick", "heatmap": "heatmap", "funnel": "funnel",
        "histogram": "histogram", "bubble": "bubble", "multi-axes": "combination",
    }
    for raw, expected in cases.items():
        assert canonicalize_chart_type(raw) == expected, f"{raw} -> {canonicalize_chart_type(raw)} (mong đợi {expected})"
    for key in CHART_TYPES:
        assert chart_family(key)


def test_prompts_build_for_all_configs() -> None:
    """Prompt dựng được cho mọi ngôn ngữ / toolset / chế độ tool, không còn placeholder chưa thay."""
    for lang in ("en", "vi"):
        p = get_prompts(lang)
        for style in ("zeroshot", "cot"):
            assert "{query}" in p.baseline(style)
        for toolset in ("none", "basic"):
            text = build_react_prompt("What is X?", toolset, lang)
            assert "What is X?" in text and "{query}" not in text
        for mode in ("full", "relevant"):
            for ct in ("bar chart", "pie chart", "line chart", "box plot", "radar chart", "unknown"):
                text = build_agent_user_prompt(lang, "Q?", "{}", chart_type=ct, toolset="chart", tool_definitions=mode,
                                               use_icl=True, include_chart_type_guide=True)
                assert "Q?" in text and "{query}" not in text and "{metadata" not in text
        assert retrieve_icl_example("stacked bar chart", lang)


def test_tool_definitions_relevant_is_shorter() -> None:
    """Chế độ 'relevant' cho prompt ngắn hơn 'full'."""
    full = render_tool_definitions("en", "chart", "bar", "full")
    rel = render_tool_definitions("en", "chart", "bar", "relevant")
    assert len(rel) < len(full) and "get_bar" in rel and "get_radial" not in rel


def test_toolsets() -> None:
    """Các toolset của ablation có đúng thành phần."""
    assert set(TOOLSETS) >= {"none", "basic", "chart", "chart+basic"}
    assert not tools_namespace("none")
    assert set(tools_namespace("basic")) == {"crop", "zoom"}
    assert len(tools_namespace("chart")) == 18  # 16 tool của paper + get_heatmap_cells, get_ring_sectors
    assert "get_heatmap_cells" not in render_tool_definitions("vi", "chart", "bar", "full")  # prompt loại khác giữ nguyên
    assert "get_heatmap_cells" not in render_tool_definitions("vi", "chart", None, "full")
    assert "get_heatmap_cells" in render_tool_definitions("vi", "chart", "heatmap", "full")


def test_vi_chart_type_labels_are_canonical_and_shared() -> None:
    """Nhãn trong prompt VI chính là khóa chuẩn; prompt metadata và prompt gọi lại chart_type dùng cùng nhãn."""
    from src.prompts.chart_types import CHART_TYPES, canonicalize_chart_type, chart_family
    from src.prompts.metadata_prompt import (CHART_TYPE_LABELS_VI, CHART_TYPE_OTHER_LABEL_VI, METADATA_DEFAULTS,
                                             build_chart_type_prompt, build_metadata_prompt, build_metadata_read_prompt)

    keys = [key for key, _cue in CHART_TYPE_LABELS_VI]
    assert len(set(keys)) == len(keys)
    for key in keys:
        assert key in CHART_TYPES, key  # nhãn model ghi = khóa chuẩn, không qua bước đổi tên
        assert canonicalize_chart_type(key) == key, key
        # lưới an toàn: model đôi khi bỏ gạch dưới, thêm chữ "biểu đồ" hoặc viết hoa
        assert canonicalize_chart_type(key.replace("_", " ")) == key, key
        assert canonicalize_chart_type(f"biểu đồ {key}") == key, key
        assert canonicalize_chart_type(key.upper()) == key, key
    assert canonicalize_chart_type(CHART_TYPE_OTHER_LABEL_VI) == "other"

    # nhãn trong prompt = lớp routing: loại cùng nhóm tool và cùng ICL đã gộp, loại có ICL riêng thì tách
    assert {"bar_horizontal", "bar_stacked", "scatter", "combination"} <= set(keys)
    assert not set(keys) & {"histogram", "ring", "bar_3d", "radial_bar", "bar_percent_stacked"}
    # model vẫn có thể tự ghi tên loại đã gộp: phải ra cùng họ (cùng tool) với nhãn gộp
    assert chart_family("ring") == chart_family("pie") and chart_family("3D bar") == chart_family("bar_vertical")

    p1, retry = build_metadata_prompt("vi"), build_chart_type_prompt("vi")
    for key, cue in CHART_TYPE_LABELS_VI:
        line = f"- {key}: {cue}"
        assert line in p1 and line in retry, key
    assert "ưu tiên dùng một trong các tên" not in p1  # danh sách tên cũ không còn song song với nhãn mới
    bbox_keys = ("title_bbox", "legend_bbox")  # chỉ lượt đọc của chế độ hai lượt hỏi hộp bao
    for key in METADATA_DEFAULTS:  # đổi dòng chart_type/legend không được làm mất khóa nào của N.1.3
        if key not in bbox_keys:
            assert f'"{key}"' in p1, key
    for lang in ("vi", "en"):
        read = build_metadata_read_prompt(lang)
        assert all(f'"{key}"' in read for key in bbox_keys) and "0-1000" in read, lang
    assert p1.rstrip().endswith("Chỉ xuất đối tượng JSON.")
    # thứ tự mô tả khóa giống bản EN; quy trình phân loại vẫn đọc trục trước
    def key_order(text: str) -> list[str]:
        return [line.split('"')[1] for line in text.split("Cách đọc các trục")[0].splitlines() if line.startswith('- "')]

    assert key_order(p1) == key_order(build_metadata_prompt("en", with_vocabulary=False))
    for text in (p1, retry):
        assert text.index("Bước 0. ĐỌC TRỤC") < text.index("Bước 1.")
    given = get_prompts("vi").metadata_given_class("line", "unannotated")
    for text in (p1, given):  # mô tả khóa JSON trước, rồi mới đến hướng dẫn đọc trục
        assert text.index('- "visual_description"') < text.index("Cách đọc các trục")
    assert p1.index("Cách đọc các trục") < p1.index("Các loại biểu đồ và cách phân loại")


def test_en_metadata_prompt_unchanged_by_vi_labels() -> None:
    """Prompt tiếng Anh (bám paper) vẫn dùng danh sách tên cũ, không lẫn nhãn của bản VI."""
    from src.prompts.metadata_prompt import build_metadata_prompt

    p = build_metadata_prompt("en")
    assert "prefer one of" in p and "Các loại biểu đồ" not in p
