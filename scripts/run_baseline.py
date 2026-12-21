"""Chạy baseline MLLM trực tiếp (E1 zero-shot, E2 CoT, E3/E3b model chuyên biểu đồ).

Script này chỉ là lối tắt cho `scripts/run_experiment.py` với thí nghiệm tương ứng; mọi logic
(prompt, parse đáp án, trace, chấm điểm, báo cáo) nằm trong `src/experiments/runner.py`.

CHỈ chạy trên máy có GPU (Kaggle) hoặc với preset API (gemini_*/gpt_*, cần key trong .env).

Usage:
    python scripts/run_baseline.py --manifest data/splits/chartx_smoke_18.json --style zeroshot --limit 10
    python scripts/run_baseline.py --manifest m.json --style cot --model gemini_2_5_flash --out-root outputs
    python scripts/run_baseline.py --manifest m.json --style chartinstruct        # E3 (ChartInstruct)
    python scripts/run_baseline.py --manifest m.json --style chartgemma           # E3b (ChartGemma)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.experiments import run_experiment

STYLE_TO_EXPERIMENT = {
    "zeroshot": "E1_zeroshot",
    "cot": "E2_cot",
    "chartinstruct": "E3_chartinstruct",
    "chartgemma": "E3b_chartgemma",
}


def main() -> None:
    """Điểm vào dòng lệnh."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description="Chạy baseline MLLM trực tiếp trên manifest JSON.")
    p.add_argument("--manifest", required=True, help="File manifest JSON.")
    p.add_argument("--style", choices=sorted(STYLE_TO_EXPERIMENT), default="cot", help="Kiểu baseline.")
    p.add_argument("--model", default="", help="Ghi đè preset MLLM (mặc định theo configs/experiments.yaml).")
    p.add_argument("--lang", choices=["", "en", "vi", "auto"], default="", help="Ngôn ngữ prompt.")
    p.add_argument("--limit", type=int, default=0, help="Chỉ chạy N mẫu đầu (0 = tất cả).")
    p.add_argument("--out-root", default="outputs", help="Thư mục gốc kết quả.")
    p.add_argument("--no-resume", action="store_true", help="Chạy lại từ đầu.")
    p.add_argument("--demo", type=int, default=1, help="Số mẫu đầu in chi tiết.")
    args = p.parse_args()

    out = run_experiment(STYLE_TO_EXPERIMENT[args.style], args.manifest, out_root=args.out_root, model=args.model or None,
                         lang=args.lang or None, limit=args.limit or None, resume=not args.no_resume, demo_samples=args.demo)
    print(f"Xong. Kết quả: {out}")


if __name__ == "__main__":
    main()
