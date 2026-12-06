"""Orchestrator: trích xuất Chart Metadata và thực hiện Smart Routing theo Hình 2 của ChartAgent."""

from __future__ import annotations

import json
import re
from typing import Any

from PIL import Image

from src.mllm.base import BaseMLLM, MultimodalMessage
from src.prompts.metadata_prompt import METADATA_EXTRACTION_PROMPT, QUESTION_TYPE_PROMPT_TEMPLATE


def _extract_json_block(raw_text: str) -> dict[str, Any]:
    text = raw_text.strip()
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        return {}
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return {}


class ChartOrchestrator:
    """Trích xuất metadata biểu đồ và quyết định luồng chạy nhanh hay vòng lặp ReAct."""

    def __init__(self, mllm: BaseMLLM):
        self.mllm = mllm

    def extract_metadata(self, chart_image: Image.Image) -> dict[str, Any]:
        resp = self.mllm.generate(
            [MultimodalMessage(role="user", text=METADATA_EXTRACTION_PROMPT, images=[chart_image])]
        )
        metadata = _extract_json_block(resp)
        metadata.setdefault("chart_type", "unknown")
        metadata.setdefault("annotation_type", "unannotated")
        metadata.setdefault("legend", [])
        metadata.setdefault("x_axis_tickers", [])
        metadata.setdefault("y_axis_tickers", [])
        return metadata

    def classify_question(self, query: str) -> str:
        prompt = QUESTION_TYPE_PROMPT_TEMPLATE.format(query=query)
        resp = self.mllm.generate([MultimodalMessage(role="user", text=prompt)])
        parsed = _extract_json_block(resp)
        qtype = str(parsed.get("question_type", "numeric")).lower()
        return "qualitative" if qtype == "qualitative" else "numeric"

    def should_use_agent_loop(self, metadata: dict[str, Any], question_type: str) -> bool:
        """Smart Routing: chỉ kích hoạt vòng lặp ReAct cho Unannotated Charts kèm Numeric QA."""
        ann = str(metadata.get("annotation_type", "unannotated")).lower()
        return ann == "unannotated" and question_type == "numeric"
