"""Tạo manifest (tập con cố định, tái lập được) từ một dataset ChartX-format.

Mọi thí nghiệm E1–E7 nên dùng CHUNG một manifest để so sánh công bằng. Dataset có thể là ChartX gốc,
ViChart/ChartBench đã chuyển đổi (scripts/convert_to_chartx_format.py) hoặc dataset add qua Kaggle input.

Usage:
    python scripts/prepare_chartx_splits.py --per-type 1 --name smoke                 # ChartX local, mỗi loại 1 mẫu
    python scripts/prepare_chartx_splits.py --per-type 10 --name per10 --only-unannotated
    python scripts/prepare_chartx_splits.py --size 200 --name dev                      # 200 mẫu ngẫu nhiên
    python scripts/prepare_chartx_splits.py --search-root /kaggle/input --dataset chartx --per-type 10 \
        --name per10 --out-dir /kaggle/working/manifests                              # Kaggle: tự dò dataset
    python scripts/prepare_chartx_splits.py --annotation data/ChartX/my_subset.json --name my_subset

Trong notebook:
    !python scripts/prepare_chartx_splits.py --search-root /kaggle/input --per-type 5 --name per5
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_project_config, resolve_path
from src.data import discover_datasets, load_chartx, pick_dataset, save_manifest, select_subset


def parse_args(cfg: dict) -> argparse.Namespace:
    """Đọc tham số dòng lệnh.

    Args:
        cfg: Cấu hình project (đường dẫn mặc định).

    Returns:
        Namespace tham số.
    """
    p = argparse.ArgumentParser(description="Tạo manifest từ dataset ChartX-format.")
    p.add_argument("--annotation", default="", help="File annotation JSON (bỏ trống = paths.chartx_annotation hoặc dò --search-root).")
    p.add_argument("--images-root", default="", help="Thư mục chứa <chart_type>/png/*.png (mặc định đoán theo annotation).")
    p.add_argument("--search-root", default="", help="Dò dataset ChartX-format dưới thư mục này (vd /kaggle/input).")
    p.add_argument("--dataset", default="", help="Chuỗi con tên dataset khi dò thấy nhiều dataset (vd chartx, vichart).")
    p.add_argument("--chart-types", default="", help="Danh sách loại biểu đồ (phân tách bằng dấu phẩy).")
    p.add_argument("--type-field", default="source", choices=["source", "chart_type"],
                   help="Phân tầng theo tên loại gốc (source) hay khóa chuẩn (chart_type).")
    p.add_argument("--per-type", type=int, default=0, help="Số mẫu mỗi loại (0 = không phân tầng).")
    p.add_argument("--size", type=int, default=0, help="Tổng số mẫu (trần tổng nếu dùng kèm --per-type).")
    p.add_argument("--only-unannotated", action="store_true", help="Bỏ biểu đồ có in số (vd *_num của ChartX).")
    p.add_argument("--keep-noisy", action="store_true", help="Giữ mẫu unanswerable/rỗng.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--name", default="all", help="Tên tập: file ra là <prefix>_<name>_<n>.json.")
    p.add_argument("--prefix", default="chartx", help="Tiền tố tên file manifest.")
    p.add_argument("--out-dir", default="", help="Thư mục xuất (mặc định paths.splits_dir).")
    p.add_argument("--out", default="", help="Đường dẫn file manifest cụ thể (ghi đè --out-dir/--name).")
    return p.parse_args()


def main() -> None:
    """Điểm vào: đọc dataset, chọn tập con, ghi manifest và in thống kê."""
    if hasattr(sys.stdout, "reconfigure"):  # tránh lỗi in tiếng Việt trên console Windows
        sys.stdout.reconfigure(encoding="utf-8")
    cfg = load_project_config()
    args = parse_args(cfg)

    if args.search_root:
        layouts = discover_datasets(args.search_root)
        if not layouts:
            sys.exit(f"Không tìm thấy dataset ChartX-format nào dưới {args.search_root}")
        for lay in layouts:
            print(f"  tìm thấy: {lay.annotation_path} ({lay.n_items} mục, ảnh {lay.images_root})")
        lay = pick_dataset(layouts, args.dataset or None)
        ann, images_root = Path(lay.annotation_path), Path(lay.images_root)
    else:
        ann = resolve_path(args.annotation or cfg["paths"]["chartx_annotation"])
        if args.images_root:
            images_root = resolve_path(args.images_root)
        elif ann == resolve_path(cfg["paths"]["chartx_annotation"]):
            images_root = resolve_path(cfg["paths"]["chartx_images_root"])
        else:
            images_root = None

    samples, stats = load_chartx(ann, images_root=images_root, drop_noisy=not args.keep_noisy)
    print(f"Đọc {ann}: giữ {stats.get('kept', len(samples))}/{stats.get('total', '?')} mẫu "
          f"(thiếu ảnh {stats.get('missing_image', 0)}, nhiễu {stats.get('noisy', 0)})")

    types = [t.strip() for t in args.chart_types.split(",") if t.strip()] or None
    chosen = select_subset(samples, per_type=args.per_type or None, size=args.size or None, chart_types=types,
                           only_unannotated=args.only_unannotated, type_field=args.type_field, seed=args.seed)
    counts = Counter(getattr(s, args.type_field) for s in chosen)
    for t, n in sorted(counts.items()):
        print(f"  {t:24s} {n}")
    langs = Counter(s.lang for s in chosen)
    annotated = Counter(str(s.is_annotated) for s in chosen)
    print(f"  ngôn ngữ: {dict(langs)} | is_annotated: {dict(annotated)}")

    if args.out:
        out_path = Path(args.out)
    else:
        out_dir = Path(args.out_dir) if args.out_dir else resolve_path(cfg["paths"]["splits_dir"])
        out_path = out_dir / f"{args.prefix}_{args.name}_{len(chosen)}.json"
    out = save_manifest(chosen, out_path)
    print(f"-> Đã xuất {len(chosen)} mẫu, {len(counts)} loại: {out}")


if __name__ == "__main__":
    main()
