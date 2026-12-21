"""Chọn tập con mẫu để chạy thí nghiệm (cùng một tập con cho mọi hệ thống, theo README 5.7).

- `select_subset`: lọc theo loại biểu đồ / có-không in số, lấy `per_type` mẫu mỗi loại (phân tầng)
  hoặc `size` mẫu ngẫu nhiên, seed cố định để tái lập.
- `save_manifest` / `load_manifest`: đọc/ghi manifest JSON (danh sách `ChartQASample.to_dict()`).

Usage:
    from src.data.sampling import select_subset, save_manifest, load_manifest
    subset = select_subset(samples, per_type=10, seed=42)
    save_manifest(subset, "data/splits/chartx_per10.json")
    samples = load_manifest("data/splits/chartx_per10.json")
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Iterable

from src.data.chartqa_vn import ChartQASample


def select_subset(
    samples: list[ChartQASample],
    per_type: int | None = None,
    size: int | None = None,
    chart_types: Iterable[str] | None = None,
    only_unannotated: bool = False,
    type_field: str = "source",
    seed: int = 42,
) -> list[ChartQASample]:
    """Chọn tập con mẫu có thể tái lập.

    Args:
        samples: Danh sách mẫu.
        per_type: Số mẫu mỗi loại biểu đồ (phân tầng). Ưu tiên hơn `size` nếu cả hai được đặt
            (khi đó `size` là trần tổng).
        size: Tổng số mẫu (ngẫu nhiên) nếu không phân tầng.
        chart_types: Chỉ giữ các loại này (so với `type_field`).
        only_unannotated: Bỏ mẫu biết chắc là biểu đồ có in số.
        type_field: Trường dùng để phân tầng ("source" = tên loại gốc của dataset, "chart_type" = khóa chuẩn).
        seed: Seed.

    Returns:
        Danh sách mẫu đã chọn (thứ tự theo loại rồi theo sample_id để ổn định).
    """
    rng = random.Random(seed)
    pool = list(samples)
    if chart_types:
        wanted = set(chart_types)
        pool = [s for s in pool if getattr(s, type_field) in wanted]
    if only_unannotated:
        pool = [s for s in pool if s.is_annotated is not True]
    if per_type:
        groups: dict[str, list[ChartQASample]] = defaultdict(list)
        for s in pool:
            groups[getattr(s, type_field)].append(s)
        chosen: list[ChartQASample] = []
        for key in sorted(groups):
            grp = sorted(groups[key], key=lambda s: s.sample_id)
            rng.shuffle(grp)
            chosen.extend(sorted(grp[:per_type], key=lambda s: s.sample_id))
        if size and len(chosen) > size:
            chosen = sorted(rng.sample(chosen, size), key=lambda s: (getattr(s, type_field), s.sample_id))
        return chosen
    if size and size < len(pool):
        pool = rng.sample(sorted(pool, key=lambda s: s.sample_id), size)
    return sorted(pool, key=lambda s: (getattr(s, type_field), s.sample_id))


def save_manifest(samples: list[ChartQASample], path: str | Path) -> Path:
    """Ghi manifest JSON.

    Args:
        samples: Danh sách mẫu.
        path: File đích.

    Returns:
        Đường dẫn đã ghi.
    """
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps([s.to_dict() for s in samples], ensure_ascii=False, indent=1), encoding="utf-8")
    return out


def load_manifest(path: str | Path) -> list[ChartQASample]:
    """Đọc manifest JSON (danh sách dict) thành mẫu.

    Args:
        path: File manifest.

    Returns:
        Danh sách mẫu.
    """
    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    return [ChartQASample.from_dict(r) for r in rows]
