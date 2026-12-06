"""Chấm điểm kết quả dự đoán JSONL và xuất báo cáo định lượng + danh sách lỗi phân tích định tính."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_project_config
from src.evaluation import evaluate_predictions


def main() -> None:
    parser = argparse.ArgumentParser(description="Chấm điểm file kết quả JSONL theo chuẩn sai số 5%.")
    parser.add_argument("--predictions", required=True, help="Đường dẫn tới file JSONL kết quả.")
    parser.add_argument("--report-out", default="", help="Đường dẫn file JSON lưu báo cáo chi tiết.")
    args = parser.parse_args()

    cfg = load_project_config()
    eval_cfg = cfg["evaluation"]

    pred_path = Path(args.predictions)
    records = [json.loads(line) for line in pred_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    summary = evaluate_predictions(
        records=records,
        relative_tolerance=eval_cfg["relative_tolerance"],
        multi_tolerances=eval_cfg.get("multi_tolerances"),
        enable_vi_en_mapping=eval_cfg.get("enable_vi_en_label_mapping", True),
    )

    print(json.dumps({k: v for k, v in summary.items() if k != "sample_errors"}, ensure_ascii=False, indent=2))
    out_path = Path(args.report_out) if args.report_out else pred_path.with_suffix(".eval.json")
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Đã lưu báo cáo đánh giá và danh sách lỗi tại: {out_path}")


if __name__ == "__main__":
    main()
