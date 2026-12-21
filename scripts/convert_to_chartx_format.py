"""Chuyển dataset khác sang ChartX-format (`<name>_annotation.json` + `ChartX_png/<type>/png/*.png`)
để upload lên Kaggle làm input và chạy bằng cùng pipeline.

Nguồn hỗ trợ:
- `vichart`: ViChartSynth (qa.jsonl, manifest.csv, images/) — tiếng Việt.
- `chartbench`: phần NQA (câu hỏi số) của ChartBench test — biểu đồ unannotated.

Usage:
    python scripts/convert_to_chartx_format.py --source vichart --in data/ViChart/ViChartSynth --out data/ViChart_chartx
    python scripts/convert_to_chartx_format.py --source chartbench --in data/ChartBench/test --out data/ChartBench_chartx --per-type 20
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.converters import convert_chartbench_nqa, convert_vichart


def main() -> None:
    """Điểm vào dòng lệnh."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description="Chuyển dataset sang ChartX-format.")
    p.add_argument("--source", required=True, choices=["vichart", "chartbench"])
    p.add_argument("--in", dest="inp", required=True, help="Thư mục dataset nguồn.")
    p.add_argument("--out", required=True, help="Thư mục đầu ra.")
    p.add_argument("--name", default="", help="Tiền tố file annotation (mặc định ViChart / ChartBench_NQA).")
    p.add_argument("--per-type", type=int, default=0, help="ChartBench: số ảnh mỗi loại (0 = tất cả).")
    p.add_argument("--image-mode", choices=["copy", "hardlink", "symlink"], default="copy", help="Cách đưa ảnh sang thư mục mới.")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    if args.source == "vichart":
        ann = convert_vichart(args.inp, args.out, name=args.name or "ViChart", image_mode=args.image_mode)
    else:
        ann = convert_chartbench_nqa(args.inp, args.out, name=args.name or "ChartBench_NQA", per_type=args.per_type or None,
                                     seed=args.seed, image_mode=args.image_mode)
    print(f"-> {ann}")


if __name__ == "__main__":
    main()
