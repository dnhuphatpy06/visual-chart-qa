"""So sánh nhiều lần chạy (E1–E7) trên giao các mẫu chung: accuracy + CI bootstrap 95%, McNemar
so với hệ thống mốc, phân rã theo loại biểu đồ. Ghi comparison.json + comparison.md.

Usage:
    python scripts/compare_results.py --results-root /kaggle/working/results
    python scripts/compare_results.py --runs outputs/E2_cot__qwen25_vl_7b_local outputs/E6_chartagent__qwen25_vl_7b_local \
        --baseline E2_cot__qwen25_vl_7b_local --group-field source
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_project_config
from src.evaluation.comparison import compare_systems, comparison_markdown, load_predictions


def find_runs(results_root: Path) -> list[Path]:
    """Tìm các thư mục kết quả (có predictions.jsonl) dưới một thư mục gốc.

    Args:
        results_root: Thư mục gốc.

    Returns:
        Danh sách thư mục, sắp theo tên (E1 trước E7).
    """
    return sorted(p.parent for p in results_root.glob("*/predictions.jsonl"))


def main() -> None:
    """Điểm vào dòng lệnh."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description="So sánh các lần chạy thí nghiệm.")
    p.add_argument("--results-root", default="", help="Thư mục chứa các <experiment>__<model>/.")
    p.add_argument("--runs", nargs="*", default=[], help="Danh sách thư mục kết quả cụ thể.")
    p.add_argument("--baseline", default="", help="Tên lần chạy làm mốc McNemar (mặc định lần đầu).")
    p.add_argument("--group-field", default="chart_type", help="Trường phân rã (chart_type | source | is_annotated | lang).")
    p.add_argument("--out", default="", help="Thư mục ghi comparison.* (mặc định results-root hoặc thư mục hiện tại).")
    args = p.parse_args()

    runs = [Path(r) for r in args.runs] or (find_runs(Path(args.results_root)) if args.results_root else [])
    if not runs:
        p.error("Không tìm thấy lần chạy nào (cần --results-root hoặc --runs).")
    cfg = load_project_config()
    ev = cfg["evaluation"]
    systems = {r.name: load_predictions(r / "predictions.jsonl") for r in runs}
    result = compare_systems(systems, ev.get("relative_tolerance", 0.05), args.group_field or None,
                             args.baseline or None, int(ev.get("bootstrap_samples", 1000)))
    out_dir = Path(args.out or args.results_root or ".")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "comparison.json").write_text(json.dumps(result, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    md = comparison_markdown(result)
    (out_dir / "comparison.md").write_text(md, encoding="utf-8")
    print(md)
    print(f"-> {out_dir / 'comparison.json'}")


if __name__ == "__main__":
    main()
