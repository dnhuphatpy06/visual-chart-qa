"""Orchestrator của ChartAgent (Hình 2 của paper): trích Chart Metadata (N.1.3), phân loại câu hỏi
numeric/qualitative và Smart Routing.

Luật định tuyến (paper, mục 3): biểu đồ CÓ ghi số (annotated) hoặc câu hỏi định tính -> trả lời trực tiếp
bằng MLLM gốc; biểu đồ KHÔNG ghi số và câu hỏi cần con số -> vòng ReAct với tool thị giác.

Bổ sung của đồ án:
- Chuẩn hóa metadata (điền khóa thiếu, ép kiểu danh sách mốc trục, chuẩn hóa `annotation_type`),
  thêm `chart_type_canonical` / `chart_family` (src/prompts/chart_types.py) để chọn ICL/tool.
- Bộ phân loại câu hỏi theo luật (`question_classifier: rule`) để tiết kiệm một lượt gọi MLLM; mặc định
  dùng MLLM như paper, nếu phản hồi không phân tích được thì lùi về luật.
- Lượt phân biệt area <-> bar_stacked (`disambiguate_area_stacked`, opt-in): miền chồng 100% ít mốc hay bị phân loại
  thành cột chồng; khi lượt phân loại chính trả một trong hai nhãn này thì gọi thêm MỘT lượt ngắn chỉ chọn giữa hai nhãn.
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
from src.agent.metadata_check import find_axis_issues, merge_axis_repair, needs_type_check
from src.agent.trace import TraceRecorder
from src.mllm.base import BaseMLLM, MultimodalMessage
from src.prompts import get_prompts
from src.prompts.answer_parsing import parse_json_object, salvage_json_string_fields
from src.prompts.chart_types import canonicalize_chart_type, chart_family
from src.prompts.metadata_prompt import AREA_STACKED_LABELS, METADATA_DEFAULTS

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


def _salvage_bool(text: str, key: str) -> bool | None:
    """Vớt giá trị true/false của một khóa từ JSON bị cắt giữa chừng.

    Args:
        text: Phản hồi thô.
        key: Tên khóa.

    Returns:
        True/False nếu tìm thấy `"key": true|false`, ngược lại None.
    """
    m = re.search(rf'"{re.escape(key)}"\s*:\s*(true|false)', text or "", re.IGNORECASE)
    return None if m is None else m.group(1).lower() == "true"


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
        metadata_max_tokens: int = 1024,
        split_classification: bool = False,
        classify_max_tokens: int = 96,
        disambiguate_area_stacked: bool = False,
        disambiguate_max_tokens: int = 96,
        repair_rounds: int = 0,
        repair_max_tokens: int = 512,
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
            disambiguate_area_stacked: True = khi loại biểu đồ là area hoặc bar_stacked, gọi thêm một lượt ngắn chỉ chọn
                giữa hai nhãn này (xem `build_area_stacked_prompt`) và dùng kết quả đó. Lượt lỗi/không phân tích được thì
                giữ nguyên nhãn cũ. Tắt (mặc định) = không thêm lượt gọi nào.
            disambiguate_max_tokens: Số token tối đa của lượt phân biệt.
            repair_rounds: Số vòng hỏi lại thông tin trục tối đa trong `repair_axes` (0 = tắt).
            repair_max_tokens: Số token tối đa của mỗi lượt hỏi lại.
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
        prompt_text = self.prompts.metadata_extraction
        if known is not None:  # lượt 2: đã biết loại và ký hiệu số, không bắt model ghi lại
            prompt_text = self.prompts.metadata_given_class(known["chart_type"], known["annotation_type"])
        resp = traced_generate(
            self.mllm,
            [MultimodalMessage(role="user", text=prompt_text, images=[img])],
            purpose="metadata",
            trace=trace,
            max_tokens=self.metadata_max_tokens,
        )
        parsed = parse_json_object(resp)
        json_ok = parsed is not None  # ghi theo JSON gốc, không đổi sau khi vớt/gộp chart_type
        if known is not None:  # hai giá trị của lượt 1 là nguồn chính; JSON lượt 2 chỉ bổ sung phần còn lại
            parsed = {**(parsed or {}), **known}
        # JSON hỏng (thường do bị cắt ở max_tokens): vớt chart_type/annotation_type đã viết xong ở đầu phản hồi,
        # tránh vừa gọi lại tốn thời gian vừa để annotation_type rơi về mặc định "unannotated"
        salvaged: dict[str, str] = {}
        if not json_ok:
            salvaged = salvage_json_string_fields(resp)
            parsed = ({**salvaged, **known} if known is not None else dict(salvaged)) or None  # lượt 1 ưu tiên hơn
        # Vẫn thiếu chart_type: hỏi lại MỘT lần chỉ riêng chart_type rồi gộp vào thông tin đã có
        retry = None
        if not str((parsed or {}).get("chart_type") or "").strip():
            retry = self._ask_chart_type(img, trace)
            if retry["chart_type"]:
                parsed = {**(parsed or {}), "chart_type": retry["chart_type"]}
        if disamb is None:  # đường một lượt (hoặc lượt 1 tách lời gọi không dùng được): sửa nhãn trên kết quả cuối
            fixed, disamb = self._disambiguate_area_stacked(img, str((parsed or {}).get("chart_type") or ""), trace)
            if disamb is not None and disamb["changed"]:
                parsed = {**(parsed or {}), "chart_type": fixed}
        metadata = normalize_metadata(parsed)
        if trace is not None:
            extra = {"split": True, **split_info} if split_info is not None else {}
            if disamb is not None:
                extra["disambiguation"] = disamb
            trace.stage("metadata", parse_ok=json_ok, salvaged=sorted(salvaged), chart_type_retry=retry, metadata=metadata, **extra)
        return metadata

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
            reply = parse_json_object(resp)
            if reply is None:
                break
            current, record["changed"], confirmed = merge_axis_repair(current, reply, issues, self.lang)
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
            return fields, info
        info["classify_fallback"] = True
        return None, info

    def _disambiguate_area_stacked(
        self, img: Image.Image, chart_type: str, trace: TraceRecorder | None
    ) -> tuple[str, dict[str, Any] | None]:
        """Lượt phân biệt area <-> bar_stacked: chỉ chạy khi cờ bật và nhãn hiện tại là một trong hai loại này.

        Args:
            img: Ảnh biểu đồ (đã thu nhỏ).
            chart_type: Nhãn loại biểu đồ từ lượt phân loại chính (chuỗi model ghi).
            trace: Bộ ghi vết.

        Returns:
            (nhãn, info). Nhãn là khóa chuẩn mới nếu lượt phân biệt đổi nhãn, ngược lại giữ nguyên `chart_type`.
            `info` = None nếu không chạy lượt này; ngược lại {"from", "to", "changed", "raw", "error"?} để ghi trace.
            Lỗi gọi model hay phản hồi không hiểu được thì giữ nguyên nhãn (lượt phụ không được làm hỏng cả mẫu).
        """
        current = canonicalize_chart_type(chart_type)
        prompt = self.prompts.area_vs_stacked
        if not self.disambiguate_area_stacked or not prompt or current not in AREA_STACKED_LABELS:
            return chart_type, None
        info: dict[str, Any] = {"from": current, "to": current, "changed": False, "raw": ""}
        try:
            resp = traced_generate(self.mllm, [MultimodalMessage(role="user", text=prompt, images=[img])],
                                   purpose="disambiguate", trace=trace, max_tokens=self.disambiguate_max_tokens)
        except Exception as exc:  # noqa: BLE001 - lượt phụ không được làm hỏng cả mẫu
            info["error"] = f"{type(exc).__name__}: {exc}"[:200]
            return chart_type, info
        info["raw"] = resp[:300]
        obj = parse_json_object(resp) or {}
        picked = canonicalize_chart_type(obj.get("chart_type")) if obj.get("chart_type") else ""
        if picked not in AREA_STACKED_LABELS:  # thiếu nhãn (JSON bị cắt): suy từ hai câu trả lời đã ghi
            cont = obj.get("continuous") if isinstance(obj.get("continuous"), bool) else _salvage_bool(resp, "continuous")
            slant = obj.get("slanted") if isinstance(obj.get("slanted"), bool) else _salvage_bool(resp, "slanted")
            if cont is not None and slant is not None:
                picked = "area" if (cont or slant) else "bar_stacked"
        if picked in AREA_STACKED_LABELS and picked != current:
            info.update(to=picked, changed=True)
            return picked, info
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
