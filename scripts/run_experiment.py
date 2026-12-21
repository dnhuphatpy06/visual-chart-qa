"""Chạy một thí nghiệm (E1–E6, định nghĩa trong configs/experiments.yaml) trên một manifest.

Kết quả ghi vào `<out-root>/<experiment>__<model>/` (predictions.jsonl, traces/, artifacts/, eval.json,
summary.md, report.html) — xem docstring `src/experiments/runner.py`.

CHỈ chạy trên máy có GPU (Kaggle 2×T4): model local tự báo lỗi nếu không có CUDA.

Usage:
    python scripts/run_experiment.py --list
    python scripts/run_experiment.py --experiment E6_chartagent --manifest /kaggle/working/manifests/chartx_per10_180.json \
        --out-root /kaggle/working/results --limit 20
    python scripts/run_experiment.py --experiment E6_chartagent --manifest m.json --set agent.max_steps=8 --set agent.verbose=true
    python scripts/run_experiment.py --finalize /kaggle/working/results/E6_chartagent__qwen25_vl_7b_local   # chỉ tính lại eval/report
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_project_config
from src.experiments import finalize_run, list_experiments, run_experiment


def parse_overrides(items: list[str]) -> dict[str, Any]:
    """Chuyển các cặp `a.b.c=value` thành dict lồng nhau (value đọc bằng YAML: số, bool, list...).

    Args:
        items: Danh sách chuỗi "khóa.con=giá_trị".

    Returns:
        Dict ghi đè cấu hình.
    """
    out: dict[str, Any] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"--set cần dạng khóa=giá_trị, nhận: {item!r}")
        key, raw = item.split("=", 1)
        node = out
        parts = key.strip().split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = yaml.safe_load(raw)
    return out


def main() -> None:
    """Điểm vào dòng lệnh."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description="Chạy một thí nghiệm Chart VQA.")
    p.add_argument("--experiment", default="", help="Tên thí nghiệm (xem --list).")
    p.add_argument("--manifest", default="", help="File manifest JSON (scripts/prepare_chartx_splits.py).")
    p.add_argument("--out-root", default="outputs", help="Thư mục gốc kết quả.")
    p.add_argument("--model", default="", help="Ghi đè preset MLLM (configs/models.yaml).")
    p.add_argument("--lang", default="", choices=["", "en", "vi", "auto"], help="Ngôn ngữ prompt (mặc định project.language).")
    p.add_argument("--limit", type=int, default=0, help="Chỉ chạy N mẫu đầu (0 = tất cả).")
    p.add_argument("--no-resume", action="store_true", help="Chạy lại từ đầu (xóa predictions cũ).")
    p.add_argument("--demo", type=int, default=1, help="Số mẫu đầu in chi tiết từng bước.")
    p.add_argument("--run-name", default="", help="Tên thư mục kết quả (mặc định <experiment>__<model>).")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="Ghi đè cấu hình, vd agent.max_steps=8.")
    p.add_argument("--no-report", action="store_true", help="Không ghi report.html.")
    p.add_argument("--list", action="store_true", help="Liệt kê các thí nghiệm rồi thoát.")
    p.add_argument("--finalize", default="", help="Chỉ tính lại eval.json/summary.md/report.html cho thư mục kết quả này.")
    args = p.parse_args()

    cfg = load_project_config()
    if args.list:
        for name in list_experiments(cfg):
            exp = cfg["experiments"][name]
            print(f"{name:28s} [{exp.get('system')}] {exp.get('title', '')}")
        return
    if args.finalize:
        summary = finalize_run(args.finalize, cfg, write_report=not args.no_report)
        print(f"Accuracy: {summary.get('overall_accuracy')}% trên {summary.get('total')} mẫu")
        return
    if not args.experiment or not args.manifest:
        p.error("Cần --experiment và --manifest (hoặc --list / --finalize).")

    out_dir = run_experiment(
        args.experiment,
        args.manifest,
        out_root=args.out_root,
        model=args.model or None,
        lang=args.lang or None,
        limit=args.limit or None,
        resume=not args.no_resume,
        overrides=parse_overrides(args.set),
        demo_samples=args.demo,
        cfg=cfg,
        run_name=args.run_name or None,
        write_report=not args.no_report,
    )
    print(f"Xong. Kết quả: {out_dir}")


if __name__ == "__main__":
    main()
