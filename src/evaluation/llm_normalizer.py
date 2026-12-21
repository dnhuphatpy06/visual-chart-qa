"""Đánh giá có LLM theo paper: chuẩn hóa đáp án bằng LLM (N.3.1) và LLM-as-a-Judge (N.3.2).

- `standardize`: LLM trả JSON {"ground_truth_filtered", "response_filtered"}, sau đó so số với sai số 5%
  hoặc so chuỗi (giống bộ chấm của paper, chặt hơn LLM-judge).
- `judge`: LLM trả "True"/"False" (GPT-Accuracy).
Kết quả được cache theo (query, label, prediction, mode) vào file JSONL để chạy lại không tốn lượt gọi.
Dùng bất kỳ MLLM nào trong configs/models.yaml (mặc định model local trên Kaggle; paper dùng GPT-4o).

Usage (trong notebook 08, trên GPU Kaggle hoặc API):
    from src.evaluation.llm_normalizer import LLMEvaluator
    ev = LLMEvaluator(mllm, cache_path="outputs/llm_eval_cache.jsonl")
    records = ev.annotate(records, mode="standardize")      # thêm trường llm_correct, llm_detail
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from src.evaluation.metrics import is_answer_correct
from src.mllm.base import BaseMLLM, MultimodalMessage, generate_with_retry
from src.prompts.answer_parsing import parse_json_object
from src.prompts.evaluation_prompt import LLM_JUDGE_PROMPT, STANDARDIZATION_PROMPT


class LLMEvaluator:
    """Chấm điểm bằng LLM có cache."""

    def __init__(self, mllm: BaseMLLM, cache_path: str | Path | None = None, tolerance: float = 0.05):
        """Khởi tạo.

        Args:
            mllm: Model dùng để chuẩn hóa/chấm.
            cache_path: File cache JSONL (None = không cache).
            tolerance: Sai số tương đối khi so số sau chuẩn hóa.
        """
        self.mllm = mllm
        self.tolerance = tolerance
        self.cache_path = Path(cache_path) if cache_path else None
        self.cache: dict[str, dict[str, Any]] = {}
        if self.cache_path and self.cache_path.exists():
            for line in self.cache_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    self.cache[row["key"]] = row

    @staticmethod
    def _key(mode: str, query: str, label: str, pred: str) -> str:
        """Khóa cache.

        Args:
            mode: "standardize" | "judge".
            query: Câu hỏi.
            label: Đáp án đúng.
            pred: Dự đoán.

        Returns:
            Chuỗi băm.
        """
        return hashlib.md5(json.dumps([mode, query, label, pred], ensure_ascii=False).encode("utf-8")).hexdigest()

    def _save(self, row: dict[str, Any]) -> None:
        """Ghi thêm một dòng cache.

        Args:
            row: Dòng cache.
        """
        self.cache[row["key"]] = row
        if self.cache_path:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            with self.cache_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def standardize(self, query: str, label: str, prediction: str) -> dict[str, Any]:
        """Chuẩn hóa bằng LLM rồi so khớp (N.3.1).

        Args:
            query: Câu hỏi.
            label: Đáp án đúng.
            prediction: Dự đoán.

        Returns:
            Dict {key, correct, gt_filtered, pred_filtered, raw}.
        """
        key = self._key("standardize", query, label, prediction)
        if key in self.cache:
            return self.cache[key]
        prompt = STANDARDIZATION_PROMPT.format(query=query, ground_truth=label, response=prediction)
        raw, _ = generate_with_retry(self.mllm, [MultimodalMessage("user", prompt)], max_tokens=200, temperature=0.0)
        parsed = parse_json_object(raw) or {}
        gt_f = str(parsed.get("ground_truth_filtered", label))
        pred_f = str(parsed.get("response_filtered", prediction))
        ok, _ = is_answer_correct(pred_f, gt_f, self.tolerance)
        row = {"key": key, "mode": "standardize", "correct": ok, "gt_filtered": gt_f, "pred_filtered": pred_f, "raw": raw}
        self._save(row)
        return row

    def judge(self, query: str, label: str, prediction: str) -> dict[str, Any]:
        """LLM-as-a-Judge (N.3.2).

        Args:
            query: Câu hỏi.
            label: Đáp án đúng.
            prediction: Dự đoán.

        Returns:
            Dict {key, correct, raw}.
        """
        key = self._key("judge", query, label, prediction)
        if key in self.cache:
            return self.cache[key]
        prompt = LLM_JUDGE_PROMPT.format(query=query, ground_truth=label, response=prediction)
        raw, _ = generate_with_retry(self.mllm, [MultimodalMessage("user", prompt)], max_tokens=8, temperature=0.0)
        row = {"key": key, "mode": "judge", "correct": raw.strip().lower().startswith("true"), "raw": raw}
        self._save(row)
        return row

    def annotate(self, records: list[dict[str, Any]], mode: str = "standardize", only_rule_wrong: bool = False) -> list[dict[str, Any]]:
        """Thêm `llm_correct` và `llm_detail` vào từng dòng dự đoán.

        Args:
            records: Dòng predictions.
            mode: "standardize" | "judge".
            only_rule_wrong: Chỉ gọi LLM cho mẫu chấm luật SAI (tiết kiệm; mẫu đúng giữ True).

        Returns:
            Danh sách dòng (đã thêm trường, sửa tại chỗ).
        """
        fn = self.standardize if mode == "standardize" else self.judge
        for rec in records:
            pred = str(rec.get("prediction") or "")
            if only_rule_wrong and is_answer_correct(pred, rec.get("label"))[0]:
                rec["llm_correct"] = True
                continue
            res = fn(str(rec.get("query", "")), str(rec.get("label", "")), pred)
            rec["llm_correct"] = bool(res["correct"])
            rec["llm_detail"] = {k: v for k, v in res.items() if k != "key"}
        return records
