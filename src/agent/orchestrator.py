"""Orchestrator của ChartAgent (Hình 2 của paper): trích Chart Metadata (N.1.3), phân loại câu hỏi
numeric/qualitative và Smart Routing.

Luật định tuyến (paper, mục 3): biểu đồ CÓ ghi số (annotated) hoặc câu hỏi định tính -> trả lời trực tiếp
bằng MLLM gốc; biểu đồ KHÔNG ghi số và câu hỏi cần con số -> vòng ReAct với tool thị giác.

Bổ sung của đồ án:
- Chuẩn hóa metadata (điền khóa thiếu, ép kiểu danh sách mốc trục, chuẩn hóa `annotation_type`),
  thêm `chart_type_canonical` / `chart_family` (src/prompts/chart_types.py) để chọn ICL/tool.
- Bộ phân loại câu hỏi theo luật (`question_classifier: rule`) để tiết kiệm một lượt gọi MLLM; mặc định
  dùng MLLM như paper, nếu phản hồi không phân tích được thì lùi về luật.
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
from src.agent.trace import TraceRecorder
from src.mllm.base import BaseMLLM, MultimodalMessage
from src.prompts import get_prompts
from src.prompts.answer_parsing import parse_json_object, salvage_json_string_fields
from src.prompts.chart_types import canonicalize_chart_type, chart_family
from src.prompts.metadata_prompt import METADATA_DEFAULTS

_LIST_KEYS = (
    "legend", "highlevel_legend_categories", "finegrained_legend_subcategories",
    "x_axis_tickers", "y_axis_tickers", "right_y_axis_tickers", "color_bar_tickers", "radial_axis_tickers",
)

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


def normalize_metadata(raw: dict[str, Any] | None) -> dict[str, Any]:
    """Chuẩn hóa metadata do MLLM trả về.

    Args:
        raw: Dict thô (có thể None/thiếu khóa).

    Returns:
        Dict đầy đủ khóa của N.1.3 + `chart_type_canonical`, `chart_family`.
    """
    meta = {**METADATA_DEFAULTS, **(raw or {})}
    for key in _LIST_KEYS:
        meta[key] = _as_str_list(meta.get(key))
    for key in ("chart_type", "title", "x_axis_label", "y_axis_label", "right_y_axis_label", "color_bar_label", "visual_description"):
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
    ):
        """Khởi tạo orchestrator.

        Args:
            mllm: MLLM dùng cho metadata/phân loại (paper dùng cùng model với agent).
            lang: Ngôn ngữ prompt.
            question_classifier: "llm" (paper) | "rule".
            image_max_side: Thu nhỏ ảnh trước khi gửi (None = giữ nguyên; Qwen tự giới hạn max_pixels).
            metadata_max_tokens: Số token tối đa cho JSON metadata.
        """
        self.mllm = mllm
        self.lang = lang
        self.prompts = get_prompts(lang)
        self.question_classifier = question_classifier
        self.image_max_side = image_max_side
        self.metadata_max_tokens = metadata_max_tokens

    def extract_metadata(self, chart_image: Image.Image, trace: TraceRecorder | None = None) -> dict[str, Any]:
        """Trích metadata biểu đồ (N.1.3).

        Args:
            chart_image: Ảnh biểu đồ.
            trace: Bộ ghi vết.

        Returns:
            Metadata đã chuẩn hóa.
        """
        img = resize_for_mllm(chart_image, self.image_max_side)
        resp = traced_generate(
            self.mllm,
            [MultimodalMessage(role="user", text=self.prompts.metadata_extraction, images=[img])],
            purpose="metadata",
            trace=trace,
            max_tokens=self.metadata_max_tokens,
        )
        parsed = parse_json_object(resp)
        json_ok = parsed is not None  # ghi theo JSON gốc, không đổi sau khi vớt/gộp chart_type
        # JSON hỏng (thường do bị cắt ở max_tokens): vớt chart_type/annotation_type đã viết xong ở đầu phản hồi,
        # tránh vừa gọi lại tốn thời gian vừa để annotation_type rơi về mặc định "unannotated"
        salvaged: dict[str, str] = {}
        if not json_ok:
            salvaged = salvage_json_string_fields(resp)
            parsed = dict(salvaged) or None
        # Vẫn thiếu chart_type: hỏi lại MỘT lần chỉ riêng chart_type rồi gộp vào thông tin đã có
        retry = None
        if not str((parsed or {}).get("chart_type") or "").strip():
            retry = self._ask_chart_type(img, trace)
            if retry["chart_type"]:
                parsed = {**(parsed or {}), "chart_type": retry["chart_type"]}
        metadata = normalize_metadata(parsed)
        if trace is not None:
            trace.stage("metadata", parse_ok=json_ok, salvaged=sorted(salvaged), chart_type_retry=retry, metadata=metadata)
        return metadata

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
        return {"chart_type": str(value or "").strip(), "error": None}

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
        if qtype is None:
            qtype = rule_classify_question(query)
        if trace is not None:
            trace.stage("question_type", question_type=qtype, method=method, rule_based=rule_classify_question(query))
        return qtype

    @staticmethod
    def route(metadata: dict[str, Any], question_type: str, enable_smart_routing: bool = True) -> RoutingDecision:
        """Smart Routing.

        Args:
            metadata: Metadata đã chuẩn hóa.
            question_type: "numeric" | "qualitative".
            enable_smart_routing: False = luôn vào vòng agent (ablation).

        Returns:
            RoutingDecision.
        """
        if not enable_smart_routing:
            return RoutingDecision(True, "smart_routing_disabled")
        if metadata.get("annotation_type") == "annotated":
            return RoutingDecision(False, "annotated_chart")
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
