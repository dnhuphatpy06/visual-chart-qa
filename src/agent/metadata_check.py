"""Luật kiểm tra thông tin TRỤC trong Chart Metadata và gộp kết quả của lượt hỏi lại (bổ sung của đồ án).

Chỉ dùng Python thuần (không gọi model). `ChartOrchestrator.repair_axes` dùng module này để quyết định CÓ hỏi lại
MLLM không, hỏi về điều gì, và nhận hay bỏ giá trị mới.

Luật (theo `chart_type_canonical`):
- Biểu đồ có hệ trục phải có mốc trục x và trục y.
- Trục giá trị phải có ít nhất 2 mốc, đều là số, tăng hoặc giảm dần. Trục giá trị là x với thanh ngang, là y với
  cột đứng/đường/miền...; `bar_stacked`, `bar_percent_stacked`, `box` không phân biệt được đứng hay ngang nên chỉ
  cần MỘT trong hai trục là trục số.
- Trục tung phải: biểu đồ không phải combination mà có thì hỏi để xác nhận (line vẫn có thể có hai trục tung);
  combination được phép chỉ có một trục tung, nhưng đã ghi tên trục phải thì phải có mốc số.
- Biểu đồ không có hệ trục x/y (tròn, radar, treemap, phễu, heatmap...) không kiểm tra.

`is_misread_combination` (đang tắt bằng `orchestrator.USE_POSTPROCESS_RULES`, không gọi model): model đọc ra trục phải nhưng vẫn ghi loại cột thì đổi thành
combination. Chỉ áp cho loại CỘT: với đường/miền, model hay chép nhãn số liệu thành "trục phải" nên dễ đổi nhầm.

Xét lại loại biểu đồ: cột/đường/miền mà có trục tung phải thì rất có thể là combination bị đọc nhầm, nên lượt hỏi lại
hỏi thêm `has_bars`, `has_lines`. Đổi thành combination khi có cả cột lẫn đường/điểm, hoặc hai trục tung khác thang;
đổi cột thành line khi chỉ có đường và không có trục phải. Thiếu câu trả lời thì giữ nguyên loại.

Usage:
    from src.agent.metadata_check import find_axis_issues, merge_axis_repair
    issues = find_axis_issues(metadata, lang="en")
    if issues:
        metadata, changed, right_confirmed = merge_axis_repair(metadata, reply_json, issues, lang="en")
"""

from __future__ import annotations

import re
from typing import Any

from src.prompts.chart_types import chart_family
from src.tools.text_utils import parse_tick_value

_XY_TYPES = {
    "bar_vertical", "bar_horizontal", "bar_stacked", "bar_percent_stacked", "bar_3d", "histogram",
    "line", "area", "box", "candlestick", "scatter", "bubble", "combination",
}
_BAR_TYPES = {"bar_vertical", "bar_horizontal", "bar_stacked", "bar_percent_stacked", "bar_3d", "histogram"}
_TYPE_CHECK_TYPES = _BAR_TYPES | {"line", "area"}
_UNKNOWN_ORIENTATION = {"bar_stacked", "bar_percent_stacked", "box"}
_HORIZONTAL_HINT = re.compile(r"horizontal|ngang|box_h", re.IGNORECASE)
# Chú giải ghi rõ chuỗi thuộc trục nào: "(RHS)", "LHS", "(Trái)", "(Phải)", "trục phải"
_AXIS_SIDE = re.compile(r"\b(?:rhs|lhs)\b|\(\s*(?:trái|phải)\s*\)|\btrục\s+(?:trái|phải)\b", re.IGNORECASE)

_TICKS_KEY = {"x": "x_axis_tickers", "y": "y_axis_tickers", "right_y": "right_y_axis_tickers"}
_LABEL_KEY = {"x": "x_axis_label", "y": "y_axis_label", "right_y": "right_y_axis_label"}


def _value_axes(metadata: dict[str, Any]) -> tuple[str, ...]:
    """Trục nào (x/y) bắt buộc là trục số.

    Args:
        metadata: Metadata đã chuẩn hóa.

    Returns:
        ("x",), ("y",), ("x", "y") (cả hai) hoặc () khi không biết hướng biểu đồ.
    """
    kind = metadata.get("chart_type_canonical")
    if kind in ("scatter", "bubble"):
        return ("x", "y")
    if kind == "bar_horizontal":
        return ("x",)
    if kind in _UNKNOWN_ORIENTATION:
        return ("x",) if _HORIZONTAL_HINT.search(str(metadata.get("chart_type", ""))) else ()
    return ("y",)


def _quality(ticks: list[str] | None, lang: str) -> int:
    """Chất lượng một danh sách mốc trục.

    Args:
        ticks: Danh sách mốc (chuỗi).
        lang: "vi" đọc số theo quy ước Việt Nam.

    Returns:
        0 = rỗng; 1 = có mốc nhưng không phải thang số; 2 = thang số (>= 2 mốc, tăng hoặc giảm dần).
    """
    if not ticks:
        return 0
    values = [parse_tick_value(t, "vi" if lang == "vi" else None) for t in ticks]
    if len(values) < 2 or any(v is None for v in values):
        return 1
    pairs = list(zip(values, values[1:]))
    return 2 if all(a < b for a, b in pairs) or all(a > b for a, b in pairs) else 1


def find_axis_issues(metadata: dict[str, Any], lang: str = "en", right_confirmed: bool = False) -> list[dict[str, str]]:
    """Tìm dấu hiệu sai/thiếu của thông tin trục.

    Args:
        metadata: Metadata đã chuẩn hóa (`normalize_metadata`).
        lang: Ngôn ngữ dữ liệu (cách đọc số trên mốc).
        right_confirmed: True = model đã xác nhận có trục tung phải, không hỏi xác nhận nữa.

    Returns:
        Danh sách {"code", "axis"}; code: missing | not_numeric | no_value_axis | confirm_right. Rỗng = không cần hỏi lại.
    """
    kind = metadata.get("chart_type_canonical")
    if kind not in _XY_TYPES:
        return []
    issues: list[dict[str, str]] = []
    quality = {axis: _quality(metadata.get(key), lang) for axis, key in _TICKS_KEY.items()}
    value_axes = _value_axes(metadata)
    for axis in ("x", "y"):
        if quality[axis] == 0:
            issues.append({"code": "missing", "axis": axis})
        elif axis in value_axes and quality[axis] < 2:
            issues.append({"code": "not_numeric", "axis": axis})
    if not value_axes and quality["x"] < 2 and quality["y"] < 2:
        issues.append({"code": "no_value_axis", "axis": "xy"})

    has_right = bool(metadata.get("right_y_axis_tickers") or metadata.get("right_y_axis_label"))
    if has_right:
        if kind != "combination" and not right_confirmed:
            issues.append({"code": "confirm_right", "axis": "right_y"})
        elif quality["right_y"] < 2:
            issues.append({"code": "missing" if quality["right_y"] == 0 else "not_numeric", "axis": "right_y"})
    return issues


def is_misread_combination(metadata: dict[str, Any], lang: str = "en") -> bool:
    """True nếu biểu đồ được ghi là cột nhưng thông tin đã đọc cho thấy có hai trục tung.

    Điều kiện: loại cột; trục phải có ít nhất 3 mốc số CÁCH ĐỀU (loại danh sách nhãn số liệu bị chép nhầm); và
    (chú giải ghi chuỗi thuộc trục trái/phải) hoặc (trục trái cũng là thang số nhưng khác khoảng giá trị). Hai trục
    cùng khoảng giá trị là trục lặp lại, giữ nguyên loại.

    Args:
        metadata: Metadata đã chuẩn hóa.
        lang: Ngôn ngữ dữ liệu (cách đọc số trên mốc).

    Returns:
        bool.
    """
    if metadata.get("chart_type_canonical") not in _BAR_TYPES:
        return False
    hint = "vi" if lang == "vi" else None
    right_ticks = metadata.get("right_y_axis_tickers")
    if _quality(right_ticks, lang) < 2 or len(right_ticks) < 3:
        return False
    right = [parse_tick_value(t, hint) for t in right_ticks]
    steps = [b - a for a, b in zip(right, right[1:])]
    if max(steps) - min(steps) > 0.05 * abs(sum(steps) / len(steps)):
        return False
    if any(_AXIS_SIDE.search(str(name)) for name in metadata.get("legend") or []):
        return True
    left_ticks = metadata.get("y_axis_tickers")
    if _quality(left_ticks, lang) < 2:
        return False
    left = [parse_tick_value(t, hint) for t in left_ticks]
    return (min(left), max(left)) != (min(right), max(right))


def needs_type_check(metadata: dict[str, Any], issues: list[dict[str, str]]) -> bool:
    """True nếu lượt hỏi lại phải xét lại cả loại biểu đồ (cột/đường/miền có trục tung phải).

    Args:
        metadata: Metadata đã chuẩn hóa.
        issues: Kết quả `find_axis_issues`.

    Returns:
        bool.
    """
    return (metadata.get("chart_type_canonical") in _TYPE_CHECK_TYPES
            and any(i["code"] == "confirm_right" for i in issues))


def _says_yes(value: Any) -> bool:
    """True nếu model trả lời rõ là có (true / "true" / "có")."""
    return value is True or str(value).strip().lower() in ("true", "yes", "có")


def _rechecked_type(before: dict[str, Any], after: dict[str, Any], reply: dict[str, Any], lang: str) -> str | None:
    """Loại biểu đồ mới suy từ câu trả lời quan sát, None = giữ nguyên.

    Args:
        before: Metadata trước khi gộp.
        after: Metadata sau khi gộp trục.
        reply: JSON của lượt hỏi lại.
        lang: Ngôn ngữ dữ liệu.

    Returns:
        "combination" | "line" | None.
    """
    bars, lines, right = reply.get("has_bars"), reply.get("has_lines"), reply.get("has_right_y_axis")
    if _says_yes(bars) and _says_yes(lines):
        return "combination"
    if _says_yes(right):
        scales = []
        for key in ("y_axis_tickers", "right_y_axis_tickers"):
            if _quality(after.get(key), lang) < 2:
                return None
            values = [parse_tick_value(t, "vi" if lang == "vi" else None) for t in after[key]]
            scales.append((min(values), max(values)))
        return "combination" if scales[0] != scales[1] else None
    if before.get("chart_type_canonical") in _BAR_TYPES and says_no(bars) and _says_yes(lines) and says_no(right):
        return "line"
    return None


def says_no(value: Any) -> bool:
    """True nếu model trả lời rõ là không có (false / "false" / "không")."""
    return value is False or str(value).strip().lower() in ("false", "no", "không")


def merge_axis_repair(
    metadata: dict[str, Any], reply: dict[str, Any], issues: list[dict[str, str]], lang: str = "en"
) -> tuple[dict[str, Any], list[str], bool]:
    """Gộp câu trả lời của lượt hỏi lại vào metadata.

    Chỉ sửa các trục đang có vấn đề, và chỉ khi danh sách mốc mới TỐT HƠN bản cũ (trục giá trị phải là thang số).
    Trục tung phải chỉ bị xóa khi model trả lời rõ `has_right_y_axis: false`. Khi `needs_type_check`, loại biểu đồ
    được xét lại từ `has_bars`/`has_lines` (đổi cả `chart_type`, `chart_type_canonical`, `chart_family`).

    Args:
        metadata: Metadata hiện tại (không bị sửa tại chỗ).
        reply: JSON của lượt hỏi lại.
        issues: Kết quả `find_axis_issues` đã dùng để hỏi.
        lang: Ngôn ngữ dữ liệu.

    Returns:
        (metadata mới, danh sách khóa đã đổi, model có xác nhận trục tung phải hay không).
    """
    merged = dict(metadata)
    changed: list[str] = []

    def put(key: str, value: Any) -> None:
        if merged.get(key) != value:
            merged[key] = value
            changed.append(key)

    codes = {(i["code"], i["axis"]) for i in issues}
    bad_axes = {a for i in issues for a in (("x", "y") if i["axis"] == "xy" else (i["axis"],))}
    right_confirmed = False
    if "right_y" in bad_axes:
        flag = reply.get("has_right_y_axis")
        if says_no(flag):
            put("right_y_axis_tickers", [])
            put("right_y_axis_label", "")
            bad_axes.discard("right_y")
        elif flag is not None:
            right_confirmed = True

    value_axes = _value_axes(metadata) + ("right_y",)
    for axis in ("x", "y", "right_y"):
        if axis not in bad_axes:
            continue
        key, label_key = _TICKS_KEY[axis], _LABEL_KEY[axis]
        raw = reply.get(key)
        ticks = [str(t).strip() for t in raw if str(t).strip()] if isinstance(raw, list) else []
        new_q, old_q = _quality(ticks, lang), _quality(merged.get(key), lang)
        if new_q > old_q and new_q >= (2 if axis in value_axes else 1):
            put(key, ticks)
        label = str(reply.get(label_key) or "").strip()
        if label and not merged.get(label_key) and ("confirm_right", axis) not in codes:
            put(label_key, label)
    if needs_type_check(metadata, issues):
        new_type = _rechecked_type(metadata, merged, reply, lang)
        if new_type:
            put("chart_type", new_type)
            put("chart_type_canonical", new_type)
            put("chart_family", chart_family(new_type))
    return merged, changed, right_confirmed


__all__ = ["find_axis_issues", "is_misread_combination", "merge_axis_repair", "needs_type_check"]
