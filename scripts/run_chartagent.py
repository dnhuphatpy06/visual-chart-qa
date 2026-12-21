"""Chạy ChartAgent đầy đủ (E6) hoặc một biến thể ablation (E7a–E7f) trên manifest JSON.

Lối tắt cho `scripts/run_experiment.py`; logic nằm trong `src/experiments/runner.py`
(orchestrator → smart routing → ReAct + 16 tool → fallback; trace đầy đủ từng bước).

CHỈ chạy trên máy có GPU (Kaggle 2×T4: MLLM ở cuda:0, SAM + OCR ở cuda:1).

Usage:
    python scripts/run_chartagent.py --manifest data/splits/chartx_smoke_18.json --limit 5
    python scripts/run_chartagent.py --manifest m.json --no-routing              # = E7a_no_routing
    python scripts/run_chartagent.py --manifest m.json --ablation E7b_no_icl
    python scripts/run_chartagent.py --manifest m.json --max-steps 8 --model gemini_2_5_flash
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.experiments import run_experiment


def main() -> None:
    """Điểm vào dòng lệnh."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description="Chạy ChartAgent trên manifest JSON.")
    p.add_argument("--manifest", required=True, help="File manifest JSON.")
    p.add_argument("--model", default="", help="Ghi đè preset MLLM.")
    p.add_argument("--no-routing", action="store_true", help="Tắt Smart Routing (= E7a_no_routing).")
    p.add_argument("--ablation", default="", help="Tên thí nghiệm ablation E7* (ghi đè --no-routing).")
    p.add_argument("--max-steps", type=int, default=0, help="Ghi đè agent.max_steps.")
    p.add_argument("--lang", choices=["", "en", "vi", "auto"], default="", help="Ngôn ngữ prompt.")
    p.add_argument("--limit", type=int, default=0, help="Chỉ chạy N mẫu đầu (0 = tất cả).")
    p.add_argument("--out-root", default="outputs", help="Thư mục gốc kết quả.")
    p.add_argument("--no-resume", action="store_true", help="Chạy lại từ đầu.")
    p.add_argument("--demo", type=int, default=1, help="Số mẫu đầu in chi tiết từng bước ReAct.")
    args = p.parse_args()

    experiment = args.ablation or ("E7a_no_routing" if args.no_routing else "E6_chartagent")
    overrides = {"agent": {"max_steps": args.max_steps}} if args.max_steps else None
    out = run_experiment(experiment, args.manifest, out_root=args.out_root, model=args.model or None, lang=args.lang or None,
                         limit=args.limit or None, resume=not args.no_resume, overrides=overrides, demo_samples=args.demo)
    print(f"Xong. Kết quả: {out}")


if __name__ == "__main__":
    main()
