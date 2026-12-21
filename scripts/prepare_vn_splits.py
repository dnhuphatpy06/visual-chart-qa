"""Quét bộ ChartQA tiếng Việt, thống kê nhiễu dịch máy và xuất manifest val/test cố định seed.

Cần thư mục archive/ (xem data/README.md).

Usage:
    python scripts/prepare_vn_splits.py --val-size 100 --test-size 500
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_project_config, resolve_path
from src.data import load_chartqa_vn_split, save_manifest, stratified_sample


def main() -> None:
    """Điểm vào: đọc ChartQA-VN, lọc nhiễu, chia val/test và ghi manifest."""
    parser = argparse.ArgumentParser(description="Tạo tập manifest val/test cho ChartQA tiếng Việt.")
    parser.add_argument("--val-size", type=int, default=100, help="Số mẫu cho tập phát triển val_dev.")
    parser.add_argument("--test-size", type=int, default=300, help="Số mẫu cho tập test đại diện.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg = load_project_config()
    img_root = resolve_path(cfg["paths"]["chartqa_images_root"])
    vn_root = resolve_path(cfg["paths"]["chartqa_vn_root"])
    splits_dir = resolve_path(cfg["paths"]["splits_dir"])

    for split in ("train", "val", "test"):
        all_samples = load_chartqa_vn_split(img_root, vn_root, split=split, drop_noisy=False)
        noisy = [s for s in all_samples if s.is_noisy]
        clean = [s for s in all_samples if not s.is_noisy]
        src_counts = Counter(s.source for s in clean)
        print(f"[{split.upper()}] Tổng={len(all_samples)} | Sạch={len(clean)} | Nhiễu dịch={len(noisy)}")
        print(f"  Nguồn ảnh (sạch): {dict(src_counts)}")

        if split == "val":
            val_dev = stratified_sample(clean, max_total=args.val_size, seed=args.seed)
            out = save_manifest(val_dev, splits_dir / f"val_dev_{len(val_dev)}.json")
            print(f"  -> Đã xuất {out}")
        elif split == "test":
            test_sub = stratified_sample(clean, max_total=args.test_size, seed=args.seed)
            out = save_manifest(test_sub, splits_dir / f"test_eval_{len(test_sub)}.json")
            print(f"  -> Đã xuất {out}")

            unann_candidates = [s for s in clean if s.source in ("owid", "oecd")]
            out_u = save_manifest(unann_candidates, splits_dir / f"test_owid_oecd_{len(unann_candidates)}.json")
            print(f"  -> Đã xuất tập ứng viên Unannotated (OWID+OECD): {out_u}")


if __name__ == "__main__":
    main()
