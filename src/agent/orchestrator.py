"""Orchestrator của ChartAgent (Hình 2 của paper): trích Chart Metadata (N.1.3), phân loại câu hỏi
numeric/qualitative và Smart Routing.

Luật định tuyến (paper, mục 3): biểu đồ CÓ ghi số (annotated) hoặc câu hỏi định tính -> trả lời trực tiếp
bằng MLLM gốc; biểu đồ KHÔNG ghi số và câu hỏi cần con số -> vòng ReAct với tool thị giác.

Bổ sung của đồ án:
- Chuẩn hóa metadata (điền khóa thiếu, ép kiểu danh sách mốc trục, chuẩn hóa `annotation_type`),
  thêm `chart_type_canonical` / `chart_family` (src/prompts/chart_types.py) để chọn ICL/tool.
- Bộ phân loại câu hỏi theo luật (`question_classifier: rule`) để tiết kiệm một lượt gọi MLLM; mặc định
  dùng MLLM như paper, nếu phản hồi không phân tích được thì lùi về luật.
- Lượt phân loại lại area / bar (`disambiguate_area_stacked`, opt-in): miền chồng hay bị ghi thành cột; khi lượt phân loại
  chính trả area, bar_stacked, bar_vertical hoặc bar_horizontal thì gọi thêm MỘT lượt: model đi theo cây câu hỏi nông (prompt
  văn bản, không kèm ví dụ ảnh) rồi tự ghi lại `chart_type_evidence` + `chart_type`. Code không áp luật đổi nhãn nào.
- Hai lượt metadata (`two_step_metadata`): lượt 1 đọc tiêu đề/chú giải/trục, lượt 2 phân loại biểu đồ và ký hiệu số,
  kèm kết quả lượt 1 nếu lượt 1 đọc trọn vẹn.
- JSON bị cắt (vd model lặp mốc trục đến hết token): giữ mọi khóa đã viết xong.
- Hộp bao `title_bbox` / `legend_bbox` (lượt đọc của chế độ hai lượt, thang 0-1000): `parse_bbox` loại hộp sai định dạng,
  đảo chiều hoặc chiếm hơn nửa ảnh. Tool annotate_legend / get_marker_rgb / clean_chart_image dùng ngầm qua executor.
- Hỏi lại thông tin trục (`repair_axes`, opt-in): biểu đồ có hệ trục mà thiếu mốc hoặc trục tung phải đáng ngờ
  (luật ở src/agent/metadata_check.py) thì gọi thêm lượt ngắn chỉ hỏi các trục, tối đa `repair_rounds` vòng. Cột/đường/
  miền có trục phải thì lượt đó xét lại cả loại biểu đồ (combination hay bị đọc thành cột hoặc đường).
- Mọi bước ghi vào trace (phản hồi thô, JSON đã phân tích, lý do định tuyến).

Usage:
    from src.agent.orchestrator import ChartOrchestrator
    orch = ChartOrchestrator(mllm, lang="en")
    metadata = orch.extract_metadata(img, trace=rec)
    qtype = orch.classify_question("What is the value of A in 2020?", trace=rec)
    decision = orch.route(metadata, qtype)
    print(decision.use_agent, decision.reason)
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from PIL import Image

from src.agent.llm_utils import resize_for_mllm, traced_generate
from src.agent.metadata_check import (find_axis_issues, is_misread_combination, merge_axis_repair,
                                      needs_type_check, says_no)
from src.agent.trace import TraceRecorder
from src.mllm.base import BaseMLLM, MultimodalMessage
from src.prompts import get_prompts
from src.prompts.answer_parsing import (
    parse_json_object,
    quote_bare_units,
    salvage_json_object,
    salvage_json_string_fields,
)
from src.prompts.chart_types import canonicalize_chart_type, chart_family
from src.prompts.metadata_prompt import BAR_AREA_LABELS, METADATA_DEFAULTS

_LIST_KEYS = (
    "legend", "highlevel_legend_categories", "finegrained_legend_subcategories",
    "x_axis_tickers", "y_axis_tickers", "right_y_axis_tickers", "color_bar_tickers", "radial_axis_tickers",
)

# Khóa của từng lượt trong chế độ hai lượt; lượt này không được ghi đè khóa của lượt kia
_TYPE_KEYS = ("chart_type_evidence", "chart_type", "annotation_type", "visual_description")
_READ_KEYS = tuple(k for k in METADATA_DEFAULTS if k not in _TYPE_KEYS)
# Hộp bao chỉ lượt đọc của chế độ hai lượt hỏi; prompt một lượt / tách lời gọi không có hai khóa này
_BBOX_KEYS = ("title_bbox", "legend_bbox")
_SINGLE_PASS_KEYS = tuple(k for k in METADATA_DEFAULTS if k not in _BBOX_KEYS)
# Hộp chiếm quá tỉ lệ này của ảnh thì coi là hỏng (tô/cắt theo nó sẽ mất cả biểu đồ)
_MAX_BBOX_AREA = 0.5
_AXIS_KEYS = ("x_axis_tickers", "y_axis_tickers", "right_y_axis_tickers", "x_axis_label", "y_axis_label",
              "right_y_axis_label", "has_right_y_axis", "has_bars", "has_lines", "bar_series", "line_series")

# Luật ghi đè kết quả model sau khi đọc metadata (đang TẮT: mọi quyết định lấy từ câu trả lời của model):
# xóa trục phải khi has_right_y_axis = false; đổi loại cột thành combination khi đọc được hai trục tung.
USE_POSTPROCESS_RULES = False

# Luật phân loại câu hỏi (EN + VI). Qualitative: hỏi tên/đối tượng/màu/xu hướng; numeric: hỏi số lượng/giá
# trị.
_QUALITATIVE_PATTERNS = [
    r"^\s*(which|who|what (color|colour|type|kind|is the title|is the name|category|country|year|month))\b",
    r"\b(which one|what trend|is it (higher|lower)|does .* (increase|decrease)|title of|name of|color of|colour of)\b",
    r"\b(yes or no|true or false)\b",
    r"^\s*(is|are|does|do|did|was|were)\b",
    r"\b(cái nào|nào (cao|thấp|lớn|nhỏ) nhất|màu gì|màu nào|xu hướng|tiêu đề|tên của|có phải|đúng hay sai|quốc gia nào|năm nào|tháng nào|hạng mục nào)\b",
]
_NUMERIC_PATTERNS = [
    r"\b(how (many|much)|what (is|was|are|were) the (value|number|amount|total|sum|average|mean|median|percentage|ratio|difference|rate|count|share|proportion|maximum|minimum|highest value|lowest value))\b",
    r"\b(difference|sum|total|average|mean|median|ratio|percentage|percent|times|growth|increase by|decrease by|range|iqr|quartile)\b",
    r"\b(bao nhiêu|giá trị|tổng|trung bình|chênh lệch|tỷ lệ|tỉ lệ|phần trăm|gấp|trung vị|số lượng)\b",
]


def _note(trace: TraceRecorder | None, *lines: str, parsed: dict[str, Any] | None = None) -> None:
    """Ghi cách pipeline xử lý phản hồi của lượt gọi MLLM VỪA XONG (hiện trong báo cáo HTML).

    Args:
        trace: Bộ ghi vết (None = bỏ qua).
        *lines: Các bước xử lý, mỗi bước một câu.
        parsed: Dữ liệu pipeline lấy ra từ phản hồi.
    """
    if trace is None or not trace.data["mllm_calls"]:
        return
    call = trace.data["mllm_calls"][-1]
    call.setdefault("processing", []).extend(lines)
    if parsed is not None:
        call["parsed"] = dict(parsed)


def _response_notes(trace: TraceRecorder | None, response: str, max_tokens: int) -> list[str]:
    """Các nhận xét về phản hồi thô của lượt vừa xong: chạm trần token, chặn lặp, giá trị %/° ghi trần.

    Args:
        trace: Bộ ghi vết.
        response: Phản hồi thô.
        max_tokens: Trần token của lượt gọi.

    Returns:
        Danh sách câu (rỗng nếu không có gì đáng nói).
    """
    lines: list[str] = []
    usage = (trace.data["mllm_calls"][-1].get("usage") or {}) if trace is not None and trace.data["mllm_calls"] else {}
    used = usage.get("completion_tokens")
    if isinstance(used, int) and used >= max_tokens:
        lines.append(f"Phản hồi chạm trần {max_tokens} token nên bị cắt.")
    if usage.get("loop_blocks"):
        lines.append(f"Model bị lặp: chặn lặp đã can thiệp {usage['loop_blocks']} lần trong lúc sinh.")
    outside_strings = re.sub(r'"(?:[^"\\\n]|\\.)*"', '""', response)
    if quote_bare_units(outside_strings) != outside_strings:
        lines.append("Có giá trị %/° ghi không ngoặc kép: tự thêm ngoặc kép trước khi đọc JSON.")
    return lines


def rule_classify_question(query: str) -> str:
    """Phân loại câu hỏi bằng luật từ khóa (EN + VI).

    Ưu tiên numeric khi có từ khóa số lượng (vd "Which year has the highest value, and what is it?"
    vẫn cần con số).

    Args:
        query: Câu hỏi.

    Returns:
        "numeric" hoặc "qualitative".
    """
    q = (query or "").strip().lower()
    if any(re.search(p, q) for p in _NUMERIC_PATTERNS):
        return "numeric"
    if any(re.search(p, q) for p in _QUALITATIVE_PATTERNS):
        return "qualitative"
    return "numeric"


def _as_str_list(value: Any) -> list[str]:
    """Ép giá trị metadata về danh sách chuỗi.

    Args:
        value: list | dict | str | None | số.

    Returns:
        Danh sách chuỗi (dict -> khóa + giá trị dạng chuỗi lồng nhau được làm phẳng).
    """
    if value is None or value == "":
        return []
    if isinstance(value, dict):
        out: list[str] = []
        for k, v in value.items():
            if isinstance(v, (list, tuple)):
                out.extend(str(x) for x in v)
            elif isinstance(v, str) and v and not str(k).isdigit():
                out.append(str(k))
            else:
                out.append(str(v) if str(k).isdigit() else str(k))
        return out
    if isinstance(value, (list, tuple, set)):
        flat: list[str] = []
        for x in value:
            if isinstance(x, (list, tuple)):
                flat.extend(str(y) for y in x)
            elif isinstance(x, dict):
                flat.extend(_as_str_list(x))
            else:
                flat.append(str(x))
        return flat
    if isinstance(value, str):
        return [s.strip() for s in re.split(r"[,;\n]", value) if s.strip()]
    return [str(value)]


def parse_bbox(value: Any) -> tuple[list[int] | None, str | None]:
    """Đọc hộp bao [x1, y1, x2, y2] thang tương đối 0-1000 do model trả về.

    Args:
        value: list/tuple 4 số, chuỗi "[...]", dict có khóa `bbox_2d`/`bbox`, hoặc None.

    Returns:
        (hộp số nguyên đã kẹp vào 0-1000 hoặc None, lý do loại nếu model có ghi giá trị nhưng không dùng được).
    """
    if value is None or value == "" or (isinstance(value, str) and value.strip().lower() in ("null", "none")):
        return None, None
    if isinstance(value, dict):
        value = value.get("bbox_2d", value.get("bbox"))
    if isinstance(value, str):
        value = re.findall(r"-?\d+(?:\.\d+)?", value)
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return None, f"không phải 4 số: {str(value)[:60]}"
    try:
        nums = [float(v) for v in value]
    except (TypeError, ValueError):
        return None, f"không phải số: {str(value)[:60]}"
    if any(v < -5 or v > 1005 for v in nums):
        return None, f"ngoài thang 0-1000: {nums}"
    x1, y1, x2, y2 = (int(round(min(1000.0, max(0.0, v)))) for v in nums)
    if x1 >= x2 or y1 >= y2:
        return None, f"hộp đảo chiều hoặc rỗng: {[x1, y1, x2, y2]}"
    if (x2 - x1) * (y2 - y1) > _MAX_BBOX_AREA * 1000 * 1000:
        return None, f"hộp chiếm hơn {int(_MAX_BBOX_AREA * 100)}% ảnh: {[x1, y1, x2, y2]}"
    return [x1, y1, x2, y2], None


def normalize_metadata(raw: dict[str, Any] | None, trace: TraceRecorder | None = None) -> dict[str, Any]:
    """Chuẩn hóa metadata do MLLM trả về.

    Args:
        raw: Dict thô (có thể None/thiếu khóa).
        trace: Bộ ghi vết (ghi lý do khi loại một hộp bao).

    Returns:
        Dict đầy đủ khóa của N.1.3 + `title_bbox`/`legend_bbox` + `chart_type_canonical`, `chart_family`.
    """
    meta = {**METADATA_DEFAULTS, **(raw or {})}
    for key in _BBOX_KEYS:
        meta[key], reason = parse_bbox(meta.get(key))
        if reason:
            _note(trace, f"Bỏ {key}: {reason}.")
    for key in _LIST_KEYS:
        meta[key] = _as_str_list(meta.get(key))
    for key in ("chart_type_evidence", "chart_type", "title", "x_axis_label", "y_axis_label", "right_y_axis_label", "color_bar_label", "visual_description"):
        meta[key] = "" if meta.get(key) is None else str(meta[key]).strip()
    ann = str(meta.get("annotation_type", "")).strip().lower()
    meta["annotation_type"] = "annotated" if ann.startswith("annot") or ann in ("có", "yes", "true") else "unannotated"
    emb = meta.get("legend_embedded")
    meta["legend_embedded"] = emb if isinstance(emb, bool) else str(emb).strip().lower() in ("true", "yes", "1")
    meta["chart_type_canonical"] = canonicalize_chart_type(meta["chart_type"])
    meta["chart_family"] = chart_family(meta["chart_type_canonical"])
    return meta


@dataclass
class RoutingDecision:
    """Kết quả Smart Routing.

    Attributes:
        use_agent: True = vào vòng ReAct với tool; False = trả lời trực tiếp bằng MLLM.
        reason: Lý do (ghi trace, thống kê).
    """

    use_agent: bool
    reason: str


class ChartOrchestrator:
    """Trích metadata biểu đồ, phân loại câu hỏi và quyết định luồng xử lý."""

    def __init__(
        self,
        mllm: BaseMLLM,
        lang: str = "en",
        question_classifier: str = "llm",
        image_max_side: int | None = None,
        metadata_max_tokens: int = 768,
        split_classification: bool = False,
        classify_max_tokens: int = 96,
        disambiguate_area_stacked: bool = False,
        disambiguate_max_tokens: int = 256,
        repair_rounds: int = 0,
        repair_max_tokens: int = 512,
        two_step_metadata: bool = False,
        retry_chart_type: bool = True,
    ):
        """Khởi tạo orchestrator.

        Args:
            mllm: MLLM dùng cho metadata/phân loại (paper dùng cùng model với agent).
            lang: Ngôn ngữ prompt.
            question_classifier: "llm" (paper) | "rule".
            image_max_side: Thu nhỏ ảnh trước khi gửi (None = giữ nguyên; Qwen tự giới hạn max_pixels).
            metadata_max_tokens: Số token tối đa cho JSON metadata.
            split_classification: True = tách lời gọi: lượt 1 chỉ hỏi chart_type + annotation_type (JSON rất ngắn),
                lượt 2 trích metadata còn lại với hai giá trị đã biết. Lượt 1 không dùng được thì lùi về một lượt
                metadata đầy đủ như mặc định. Tắt = hành vi gốc (một lượt metadata).
            classify_max_tokens: Số token tối đa của lượt phân loại ngắn.
            disambiguate_area_stacked: True = khi loại biểu đồ là area, bar_stacked, bar_vertical hoặc bar_horizontal, gọi
                thêm một lượt phân loại lại theo cây quyết định (xem `build_area_stacked_prompt`); nhãn và evidence model ghi
                ở lượt này thay cho kết quả cũ (nhãn nằm ngoài BAR_AREA_LABELS, lỗi hay JSON không hiểu được thì giữ nguyên).
                Tắt (mặc định) = không thêm lượt gọi nào.
            disambiguate_max_tokens: Số token tối đa của lượt phân loại lại (đủ cho một câu evidence + nhãn).
            repair_rounds: Số vòng hỏi lại thông tin trục tối đa trong `repair_axes` (0 = tắt).
            repair_max_tokens: Số token tối đa của mỗi lượt hỏi lại.
            two_step_metadata: True = hai lượt: đọc thông tin in trên ảnh, rồi phân loại (xem `_extract_two_step`).
                `split_classification` bật thì chế độ đó được ưu tiên.
            retry_chart_type: True (mặc định, hành vi gốc) = JSON metadata thiếu `chart_type` thì hỏi lại MỘT lượt riêng
                chỉ về chart_type. False = không hỏi lại: mẫu đó giữ `chart_type` rỗng (để đếm đúng lỗi của prompt chính).
        """
        self.mllm = mllm
        self.lang = lang
        self.prompts = get_prompts(lang)
        self.question_classifier = question_classifier
        self.image_max_side = image_max_side
        self.metadata_max_tokens = metadata_max_tokens
        self.split_classification = split_classification
        self.classify_max_tokens = classify_max_tokens
        self.disambiguate_area_stacked = disambiguate_area_stacked
        self.disambiguate_max_tokens = disambiguate_max_tokens
        self.repair_rounds = int(repair_rounds or 0)
        self.repair_max_tokens = repair_max_tokens
        self.two_step_metadata = two_step_metadata
        self.retry_chart_type = retry_chart_type

    def extract_metadata(self, chart_image: Image.Image, trace: TraceRecorder | None = None) -> dict[str, Any]:
        """Trích metadata biểu đồ (N.1.3).

        Args:
            chart_image: Ảnh biểu đồ.
            trace: Bộ ghi vết.

        Returns:
            Metadata đã chuẩn hóa.
        """
        img = resize_for_mllm(chart_image, self.image_max_side)
        split_info: dict[str, Any] | None = None
        known: dict[str, str] | None = None
        disamb: dict[str, Any] | None = None
        if self.split_classification:
            known, split_info = self._classify(img, trace)
            if known is not None:  # sửa nhãn TRƯỚC lượt 2 để prompt metadata nhận đúng loại
                known["chart_type"], disamb = self._disambiguate_area_stacked(img, known["chart_type"], trace)
                if disamb and disamb.get("evidence"):
                    known["chart_type_evidence"] = disamb["evidence"]
        steps: dict[str, Any] = {}
        if self.two_step_metadata and not self.split_classification:
            parsed, json_ok, salvaged, steps = self._extract_two_step(img, trace)
        else:
            prompt_text = self.prompts.metadata_extraction
            if known is not None:  # lượt 2: đã biết loại và ký hiệu số, không bắt model ghi lại
                prompt_text = self.prompts.metadata_given_class(known["chart_type"], known["annotation_type"])
            parsed, json_ok, salvaged = self._metadata_call(img, prompt_text, "metadata", _SINGLE_PASS_KEYS, trace)
            if known is not None:  # hai giá trị của lượt 1 là nguồn chính; JSON lượt 2 chỉ bổ sung phần còn lại
                parsed = {**parsed, **known}
                _note(trace, "chart_type và annotation_type lấy từ lượt phân loại ngắn, ghi đè JSON này.")
        # Vẫn thiếu chart_type: hỏi lại MỘT lần chỉ riêng chart_type rồi gộp vào thông tin đã có
        retry = None
        if self.retry_chart_type and not str((parsed or {}).get("chart_type") or "").strip():
            retry = self._ask_chart_type(img, trace)
            if retry["chart_type"]:
                parsed = {**(parsed or {}), "chart_type": retry["chart_type"]}
        if disamb is None:  # đường một lượt (hoặc lượt 1 tách lời gọi không dùng được): sửa nhãn trên kết quả cuối
            fixed, disamb = self._disambiguate_area_stacked(img, str((parsed or {}).get("chart_type") or ""), trace)
            if disamb is not None:
                parsed = dict(parsed or {})
                if disamb["changed"]:
                    parsed["chart_type"] = fixed
                if disamb.get("evidence"):  # evidence và nhãn cùng đến từ lượt phân loại lại
                    parsed["chart_type_evidence"] = disamb["evidence"]
        metadata = normalize_metadata(parsed, trace)
        type_rule: dict[str, str] | None = None
        if USE_POSTPROCESS_RULES and is_misread_combination(metadata, self.lang):  # hai trục tung mà vẫn ghi loại cột
            type_rule = {"before": metadata["chart_type_canonical"], "after": "combination"}
            metadata.update(chart_type="combination", chart_type_canonical="combination",
                            chart_family=chart_family("combination"))
            _note(trace, f"Đổi chart_type {type_rule['before']} -> combination: đã đọc được trục tung phải "
                         "(thang số riêng hoặc chú giải ghi trục trái/phải).")
        if trace is not None:
            extra = {"split": True, **split_info} if split_info is not None else dict(steps)
            if type_rule is not None:
                extra["type_rule"] = type_rule
            if disamb is not None:
                extra["disambiguation"] = disamb
            trace.stage("metadata", parse_ok=json_ok, salvaged=salvaged, chart_type_retry=retry, merged=dict(parsed or {}),
                        metadata=metadata, **extra)
        return metadata

    def _metadata_call(
        self, img: Image.Image, prompt: str, purpose: str, keys: tuple[str, ...], trace: TraceRecorder | None,
        strict: bool = False,
    ) -> tuple[dict[str, Any], bool, list[str]]:
        """Một lượt trích metadata có ảnh.

        Args:
            img: Ảnh biểu đồ (đã thu nhỏ).
            prompt: Prompt.
            purpose: Tên lượt ghi vào trace.
            keys: Khóa lượt này phải trả.
            trace: Bộ ghi vết.
            strict: True = chỉ giữ các khóa trong `keys` (chế độ hai lượt: lượt này không ghi đè khóa của lượt kia).

        Returns:
            (dữ liệu, JSON có nguyên vẹn không, danh sách khóa vớt được). JSON hỏng (thường do bị cắt ở max_tokens) thì
            dữ liệu gồm các khóa đã viết xong.
        """
        resp = traced_generate(self.mllm, [MultimodalMessage(role="user", text=prompt, images=[img])],
                               purpose=purpose, trace=trace, max_tokens=self.metadata_max_tokens)
        lines = _response_notes(trace, resp, self.metadata_max_tokens)
        parsed = parse_json_object(resp)
        # JSON bị cắt vẫn có thể "phân tích được" nhờ một dict lồng bên trong (vd legend): phải có ít nhất một khóa cần
        ok = parsed is not None and any(k in parsed for k in keys)
        if ok:
            data = parsed
            lines.append("Đọc được JSON nguyên vẹn.")
        else:
            data = {k: v for k, v in salvage_json_object(resp).items() if k in keys}
            lines.append(f"JSON hỏng hoặc bị cắt: giữ {len(data)} khóa đã viết xong ({', '.join(data) or 'không có'}), "
                         "bỏ giá trị đang viết dở.")
        ignored = [k for k in data if k not in keys]
        if strict and ignored:
            lines.append(f"Bỏ khóa không thuộc lượt này: {', '.join(ignored)}.")
            data = {k: v for k, v in data.items() if k in keys}
        missing = [k for k in keys if k not in data]
        if missing:
            lines.append(f"Không có khóa (sẽ dùng giá trị mặc định): {', '.join(missing)}.")
        _note(trace, *lines, parsed=data)
        return data, ok, [] if ok else sorted(data)

    def _extract_two_step(
        self, img: Image.Image, trace: TraceRecorder | None
    ) -> tuple[dict[str, Any], bool, list[str], dict[str, Any]]:
        """Hai lượt: đọc thông tin in trên ảnh, rồi phân loại (kèm kết quả lượt 1 nếu JSON lượt 1 nguyên vẹn).

        Args:
            img: Ảnh biểu đồ (đã thu nhỏ).
            trace: Bộ ghi vết.

        Returns:
            (metadata thô đã gộp, cả hai JSON nguyên vẹn, khóa vớt được, thông tin ghi trace).
        """
        read, read_ok, read_salvaged = self._metadata_call(
            img, self.prompts.metadata_read, "metadata_read", _READ_KEYS + ("has_right_y_axis",), trace, strict=True)
        read = dict(read)
        if says_no(read.pop("has_right_y_axis", None)) and USE_POSTPROCESS_RULES:
            dropped = [k for k in ("right_y_axis_tickers", "right_y_axis_label") if read.get(k)]
            if dropped:
                read.update({k: [] if k == "right_y_axis_tickers" else "" for k in dropped})
                _note(trace, f"has_right_y_axis = false: xóa {', '.join(dropped)} model vẫn ghi.")
        _note(trace, "Chèn dữ liệu này vào prompt lượt 2 (phân loại)." if read_ok else
              "KHÔNG chèn vào prompt lượt 2 vì JSON không nguyên vẹn (các khóa giữ được vẫn vào metadata).")
        read_info = {k: v for k, v in read.items() if k not in _BBOX_KEYS}  # tọa độ không giúp phân loại, bỏ cho prompt gọn
        prompt = self.prompts.metadata_type(read_info if read_ok else None)
        kind, kind_ok, kind_salvaged = self._metadata_call(img, prompt, "metadata", _TYPE_KEYS, trace, strict=True)
        info = {"two_step": True, "read_parse_ok": read_ok, "type_parse_ok": kind_ok}
        return {**read, **kind}, read_ok and kind_ok, sorted({*read_salvaged, *kind_salvaged}), info

    def repair_axes(self, chart_image: Image.Image, metadata: dict[str, Any], trace: TraceRecorder | None = None) -> dict[str, Any]:
        """Hỏi lại MLLM thông tin trục khi metadata thiếu hoặc mâu thuẫn.

        Mỗi vòng: tìm vấn đề -> hỏi riêng các trục -> chỉ nhận giá trị tốt hơn. Dừng khi hết vấn đề, hết
        `repair_rounds`, vòng vừa rồi không đổi được gì (hỏi lại cùng prompt cũng vô ích) hoặc phản hồi hỏng.

        Args:
            chart_image: Ảnh biểu đồ.
            metadata: Metadata đã chuẩn hóa.
            trace: Bộ ghi vết (stage "metadata_repair", chỉ ghi khi có hỏi lại).

        Returns:
            Metadata sau khi sửa (bản gốc nếu tắt, không có vấn đề hoặc không sửa được).
        """
        if self.repair_rounds <= 0 or self.prompts.axis_repair is None:
            return metadata
        current = metadata
        right_confirmed = False
        rounds: list[dict[str, Any]] = []
        img: Image.Image | None = None
        for _ in range(self.repair_rounds):
            issues = find_axis_issues(current, self.lang, right_confirmed)
            if not issues:
                break
            img = img or resize_for_mllm(chart_image, self.image_max_side)
            prompt = self.prompts.axis_repair(current.get("chart_type") or current["chart_type_canonical"], issues,
                                              needs_type_check(current, issues))
            record: dict[str, Any] = {"issues": issues, "changed": [], "raw": ""}
            rounds.append(record)
            try:
                resp = traced_generate(self.mllm, [MultimodalMessage(role="user", text=prompt, images=[img])],
                                       purpose="metadata_repair", trace=trace, max_tokens=self.repair_max_tokens)
            except Exception as exc:  # noqa: BLE001 - lượt phụ không được làm hỏng cả mẫu
                record["error"] = f"{type(exc).__name__}: {exc}"[:200]
                break
            record["raw"] = resp[:600]
            asked = ", ".join(f"{i['code']} ({i['axis']})" for i in issues)
            lines = [f"Hỏi lại vì: {asked}.", *_response_notes(trace, resp, self.repair_max_tokens)]
            reply = parse_json_object(resp)
            if reply is None or not any(k in reply for k in _AXIS_KEYS):  # JSON bị cắt: giữ các khóa đã viết xong
                reply = {k: v for k, v in salvage_json_object(resp).items() if k in _AXIS_KEYS}
            if not reply:
                _note(trace, *lines, "Không đọc được khóa trục nào: giữ metadata cũ.")
                break
            previous = current
            current, record["changed"], confirmed = merge_axis_repair(current, reply, issues, self.lang)
            lines += [f"Nhận {k}: {previous.get(k)!r} -> {current[k]!r}." for k in record["changed"]]
            rejected = [k for k, v in reply.items() if k in current and v not in ("", [], None) and k not in record["changed"]]
            if rejected:
                lines.append(f"Không dùng {', '.join(rejected)} (trục không có vấn đề, hoặc không tốt hơn bản cũ).")
            if not record["changed"]:
                lines.append("Không thay đổi gì trong metadata.")
            _note(trace, *lines, parsed=reply)
            newly_confirmed = confirmed and not right_confirmed
            right_confirmed = right_confirmed or confirmed
            if not record["changed"] and not newly_confirmed:
                break
        if rounds and trace is not None:
            keys = [k for k in current if current[k] != metadata.get(k)]
            trace.stage("metadata_repair", rounds=rounds, before={k: metadata.get(k) for k in keys},
                        after={k: current[k] for k in keys},
                        remaining=find_axis_issues(current, self.lang, right_confirmed))
        return current

    def _classify(self, img: Image.Image, trace: TraceRecorder | None) -> tuple[dict[str, str] | None, dict[str, Any]]:
        """Lượt phân loại ngắn (chế độ tách lời gọi): chỉ hỏi `chart_type` và `annotation_type`.

        Args:
            img: Ảnh biểu đồ (đã thu nhỏ).
            trace: Bộ ghi vết.

        Returns:
            (known, info). `known` = {"chart_type", "annotation_type"} nếu lấy được CẢ HAI (từ JSON hoặc vớt từ JSON
            hỏng), ngược lại None để `extract_metadata` lùi về một lượt metadata đầy đủ. `info` ghi vào trace:
            classify_raw, classify_parse_ok, classify_fallback.
        """
        prompt = self.prompts.classify
        info: dict[str, Any] = {"classify_raw": "", "classify_parse_ok": False, "classify_fallback": False}
        if not prompt or self.prompts.metadata_given_class is None:
            info["classify_fallback"] = True
            return None, info
        try:
            resp = traced_generate(self.mllm, [MultimodalMessage(role="user", text=prompt, images=[img])],
                                   purpose="classify", trace=trace, max_tokens=self.classify_max_tokens)
        except Exception as exc:  # noqa: BLE001 - lượt phụ không được làm hỏng cả mẫu
            info.update(classify_fallback=True, classify_error=f"{type(exc).__name__}: {exc}"[:200])
            return None, info
        info["classify_raw"] = resp[:300]
        obj = parse_json_object(resp)
        info["classify_parse_ok"] = obj is not None
        fields = {k: str(v).strip() for k, v in (obj or salvage_json_string_fields(resp)).items()
                  if k in ("chart_type", "annotation_type") and isinstance(v, str) and str(v).strip()}
        if "chart_type" in fields and "annotation_type" in fields:
            _note(trace, "Lấy được cả chart_type và annotation_type: dùng cho lượt metadata.", parsed=fields)
            return fields, info
        _note(trace, "Thiếu chart_type hoặc annotation_type: lùi về một lượt metadata đầy đủ.", parsed=fields)
        info["classify_fallback"] = True
        return None, info

    def _disambiguate_area_stacked(
        self, img: Image.Image, chart_type: str, trace: TraceRecorder | None
    ) -> tuple[str, dict[str, Any] | None]:
        """Lượt phân loại lại area / bar bằng cây quyết định (tên hàm giữ cho tương thích với cờ cấu hình).

        Chỉ chạy khi cờ bật và nhãn hiện tại thuộc `BAR_AREA_LABELS`. Model tự ghi `chart_type_evidence` + `chart_type`;
        code chỉ kiểm nhãn trả về có thuộc `BAR_AREA_LABELS` không, không áp luật đổi nhãn nào.

        Args:
            img: Ảnh biểu đồ (đã thu nhỏ).
            chart_type: Nhãn loại biểu đồ từ lượt phân loại chính (chuỗi model ghi).
            trace: Bộ ghi vết.

        Returns:
            (nhãn, info). Nhãn là khóa chuẩn mới nếu model đổi nhãn, ngược lại giữ nguyên `chart_type`.
            `info` = None nếu không chạy lượt này; ngược lại {"from", "to", "changed", "raw", "evidence", "error"?}.
            `evidence` chỉ có khi nhãn trả về hợp lệ (evidence đi kèm một nhãn không dùng được thì bỏ).
            Lỗi gọi model hay phản hồi không hiểu được thì giữ nguyên nhãn (lượt phụ không được làm hỏng cả mẫu).
        """
        current = canonicalize_chart_type(chart_type)
        prompt = self.prompts.area_vs_stacked
        if not self.disambiguate_area_stacked or not prompt or current not in BAR_AREA_LABELS:
            return chart_type, None
        info: dict[str, Any] = {"from": current, "to": current, "changed": False, "raw": "", "evidence": ""}
        try:
            resp = traced_generate(self.mllm, [MultimodalMessage(role="user", text=prompt, images=[img])],
                                   purpose="disambiguate", trace=trace, max_tokens=self.disambiguate_max_tokens)
        except Exception as exc:  # noqa: BLE001 - lượt phụ không được làm hỏng cả mẫu
            info["error"] = f"{type(exc).__name__}: {exc}"[:200]
            return chart_type, info
        info["raw"] = resp[:600]
        obj = parse_json_object(resp)
        if not obj or not obj.get("chart_type"):  # JSON bị cắt: giữ các khóa đã viết xong
            obj = {**salvage_json_object(resp), **(obj or {})}
        picked = canonicalize_chart_type(obj.get("chart_type")) if obj.get("chart_type") else ""
        if picked not in BAR_AREA_LABELS:
            _note(trace, f"Không dùng kết quả lượt phân loại lại (nhãn {obj.get('chart_type')!r} không hợp lệ): giữ {current}.", parsed=obj)
            return chart_type, info
        info["evidence"] = str(obj.get("chart_type_evidence") or "").strip()
        if picked != current:
            info.update(to=picked, changed=True)
            _note(trace, f"Đổi loại biểu đồ: {current} -> {picked}.", parsed=obj)
            return picked, info
        _note(trace, f"Giữ nguyên loại biểu đồ: {current}.", parsed=obj)
        return chart_type, info

    def _ask_chart_type(self, img: Image.Image, trace: TraceRecorder | None) -> dict[str, Any]:
        """Gọi lại MLLM một lần, chỉ hỏi `chart_type` (không thử lại nếu vẫn thất bại).

        Args:
            img: Ảnh biểu đồ (đã thu nhỏ như lượt metadata).
            trace: Bộ ghi vết.

        Returns:
            Dict {"chart_type": chuỗi ("" nếu không lấy được), "error": thông báo lỗi hoặc None}.
        """
        prompt = self.prompts.chart_type_only
        if not prompt:
            return {"chart_type": "", "error": "no_prompt"}
        try:
            resp = traced_generate(self.mllm, [MultimodalMessage(role="user", text=prompt, images=[img])],
                                   purpose="metadata_chart_type", trace=trace, max_tokens=48)
        except Exception as exc:  # noqa: BLE001 - lượt phụ không được làm hỏng cả mẫu
            return {"chart_type": "", "error": f"{type(exc).__name__}: {exc}"[:200]}
        obj = parse_json_object(resp)
        value = obj.get("chart_type") if obj else None
        if not value:  # model trả chữ thường thay vì JSON: lấy dòng đầu, bỏ dấu nháy/dấu chấm
            first = next((ln.strip() for ln in resp.splitlines() if ln.strip() and not ln.strip().startswith("```")), "")
            value = first.strip(" \t\"'`.") if len(first) <= 80 else ""
        value = str(value or "").strip()
        _note(trace, f"Lấy chart_type = {value!r} và gộp vào metadata." if value else "Không lấy được chart_type.")
        return {"chart_type": value, "error": None}

    def classify_question(self, query: str, trace: TraceRecorder | None = None) -> str:
        """Phân loại câu hỏi numeric/qualitative.

        Args:
            query: Câu hỏi.
            trace: Bộ ghi vết.

        Returns:
            "numeric" | "qualitative".
        """
        method = self.question_classifier
        qtype = None
        if method == "llm":
            resp = traced_generate(
                self.mllm,
                [MultimodalMessage(role="user", text=self.prompts.question_type.format(query=query))],
                purpose="question_type",
                trace=trace,
                max_tokens=64,
            )
            parsed = parse_json_object(resp) or {}
            raw = str(parsed.get("question_type", "")).lower()
            if raw in ("numeric", "qualitative"):
                qtype = raw
            elif "qualitative" in resp.lower():
                qtype = "qualitative"
            elif "numeric" in resp.lower():
                qtype = "numeric"
            else:
                method = "rule_fallback"
        if self.question_classifier == "llm":
            _note(trace, f"Đọc được question_type = {qtype}." if qtype else
                  f"Không đọc được câu trả lời: dùng luật từ khóa -> {rule_classify_question(query)}.")
        if qtype is None:
            qtype = rule_classify_question(query)
        if trace is not None:
            trace.stage("question_type", question_type=qtype, method=method, rule_based=rule_classify_question(query))
        return qtype

    @staticmethod
    def route(metadata: dict[str, Any], question_type: str, enable_smart_routing: bool = True,
              heatmap_always_agent: bool = False) -> RoutingDecision:
        """Smart Routing.

        Args:
            metadata: Metadata đã chuẩn hóa.
            question_type: "numeric" | "qualitative".
            enable_smart_routing: False = luôn vào vòng agent (ablation).
            heatmap_always_agent: True = heatmap không chú thích vào agent cả khi câu hỏi định tính (khác paper).

        Returns:
            RoutingDecision.
        """
        if not enable_smart_routing:
            return RoutingDecision(True, "smart_routing_disabled")
        if metadata.get("annotation_type") == "annotated":
            return RoutingDecision(False, "annotated_chart")
        if heatmap_always_agent and metadata.get("chart_family") == "heatmap":
            return RoutingDecision(True, "unannotated_heatmap")
        if question_type != "numeric":
            return RoutingDecision(False, "qualitative_question")
        return RoutingDecision(True, "unannotated_numeric")

    def should_use_agent_loop(self, metadata: dict[str, Any], question_type: str) -> bool:
        """Tương thích ngược: True nếu cần vòng agent.

        Args:
            metadata: Metadata.
            question_type: Loại câu hỏi.

        Returns:
            bool.
        """
        return self.route(metadata, question_type).use_agent
