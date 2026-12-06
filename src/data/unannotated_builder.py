"""Tiện ích lấy mẫu phân tầng (val/test) và khung tạo biểu đồ Unannotated từ tables/*.csv."""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

from src.data.chartqa_vn import ChartQASample


def stratified_sample(
    samples: list[ChartQASample],
    max_total: int,
    seed: int = 42,
    prioritize_sources: tuple[str, ...] = ("owid", "oecd"),
) -> list[ChartQASample]:
    """Lấy mẫu cố định seed, ưu tiên giữ đủ các nguồn giàu ảnh Unannotated như OWID và OECD."""
    rng = random.Random(seed)
    by_source: dict[str, list[ChartQASample]] = defaultdict(list)
    for s in samples:
        by_source[s.source].append(s)
    for items in by_source.values():
        rng.shuffle(items)

    selected: list[ChartQASample] = []
    used_ids: set[str] = set()

    # Bước 1: Ưu tiên trích một phần đều từ các nguồn giàu Unannotated
    for src in prioritize_sources:
        bucket = by_source.get(src, [])
        quota = min(len(bucket), max(1, max_total // max(2, len(by_source))))
        for item in bucket[:quota]:
            selected.append(item)
            used_ids.add(item.sample_id)

    # Bước 2: Phân bổ đều phần còn lại trên tất cả nguồn
    remaining_sources = [k for k in sorted(by_source.keys()) if len(by_source[k]) > 0]
    idx_map = {k: 0 for k in remaining_sources}
    while len(selected) < max_total and remaining_sources:
        progressed = False
        for src in list(remaining_sources):
            bucket = by_source[src]
            while idx_map[src] < len(bucket) and bucket[idx_map[src]].sample_id in used_ids:
                idx_map[src] += 1
            if idx_map[src] < len(bucket) and len(selected) < max_total:
                item = bucket[idx_map[src]]
                selected.append(item)
                used_ids.add(item.sample_id)
                idx_map[src] += 1
                progressed = True
        if not progressed:
            break

    return selected


def save_manifest(samples: list[ChartQASample], output_path: str | Path) -> Path:
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps([s.to_dict() for s in samples], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return out


def render_unannotated_from_csv(csv_path: str | Path, out_png_path: str | Path, chart_type: str = "bar") -> Path:
    """Khung vẽ lại biểu đồ không in nhãn số từ bảng CSV gốc để xây tập ChartQA-VN-Unannotated."""
    raise NotImplementedError(
        "TODO: Cài đặt vẽ lại biểu đồ Bar/Line/Pie bằng matplotlib (tắt data labels) từ file tables/*.csv."
    )
