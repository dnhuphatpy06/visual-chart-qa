"""Chấm điểm kết quả: một thư mục kết quả của runner hoặc một file JSONL dự đoán bất kỳ.

- `--run-dir`: tính lại eval.json, summary.md, report.html (gồm thống kê quỹ đạo từ traces/).
- `--predictions`: chấm file JSONL (cần trường prediction, label) → `<file>.eval.json`.
- `--llm-judge`: thêm chấm bằng LLM (N.3.1 chuẩn hóa / N.3.2 judge) — CẦN GPU hoặc API.

Usage:
    python scripts/evaluate_results.py --run-dir outputs/E6_chartagent__qwen25_vl_7b_local
    python scripts/evaluate_results.py --predictions outputs/old_baseline.jsonl --tolerance 0.05
    python scripts/evaluate_results.py --run-dir outputs/E6_chartagent__qwen25_vl_7b_local --llm-judge standardize
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_project_config
from src.evaluation import evaluate_predictions
from src.experiments import finalize_run


def main() -> None:
    """Điểm vào dòng lệnh."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description="Chấm điểm kết quả Chart VQA (Relaxed Accuracy, sai số tương đối).")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--run-dir", help="Thư mục kết quả của runner.")
    g.add_argument("--predictions", help="File JSONL dự đoán.")
    p.add_argument("--tolerance", type=float, default=0.0, help="Ghi đè sai số tương đối (mặc định evaluation.relative_tolerance).")
    p.add_argument("--llm-judge", choices=["", "standardize", "judge"], default="", help="Chấm thêm bằng LLM (cần GPU/API).")
    p.add_argument("--report-out", default="", help="File JSON báo cáo (chỉ với --predictions).")
    args = p.parse_args()

    cfg = load_project_config()
    if args.tolerance:
        cfg["evaluation"]["relative_tolerance"] = args.tolerance
    ev = cfg["evaluation"]

    if args.run_dir:
        if args.llm_judge:
            from src.evaluation.llm_normalizer import LLMEvaluator
            from src.experiments import get_mllm

            run = Path(args.run_dir)
            records = [json.loads(line) for line in (run / "predictions.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
            judge = LLMEvaluator(get_mllm(ev.get("normalizer_model", "qwen25_vl_7b_local"), cfg), cache_path=run / "llm_eval_cache.json",
                                 tolerance=ev["relative_tolerance"])
            records = judge.annotate(records, mode=args.llm_judge, only_rule_wrong=True)
            (run / "predictions.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False, default=str) + "\n" for r in records), encoding="utf-8")
        summary = finalize_run(args.run_dir, cfg)
        print((Path(args.run_dir) / "summary.md").read_text(encoding="utf-8"))
        return

    pred_path = Path(args.predictions)
    records = [json.loads(line) for line in pred_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    summary = evaluate_predictions(records, ev["relative_tolerance"], ev.get("multi_tolerances"))
    print(json.dumps({k: v for k, v in summary.items() if k not in ("sample_errors", "per_sample")}, ensure_ascii=False, indent=2))
    out_path = Path(args.report_out) if args.report_out else pred_path.with_suffix(".eval.json")
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Đã lưu báo cáo đánh giá tại: {out_path}")


if __name__ == "__main__":
    main()
