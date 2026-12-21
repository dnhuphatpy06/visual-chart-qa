"""Lấy mẫu phân tầng ChartQA-VN và vẽ lại biểu đồ KHÔNG in số (unannotated) từ bảng CSV.

`render_unannotated_from_csv` dùng matplotlib (không phải model) để vẽ bar/line/pie/barh từ bảng
dữ liệu gốc, tắt nhãn giá trị — dùng để xây tập ChartQA-VN-Unannotated (đáp án giữ nguyên vì cùng
bảng dữ liệu), phục vụ đánh giá đúng trọng tâm của ChartAgent (biểu đồ không ghi số).

Usage:
    from src.data.unannotated_builder import stratified_sample, render_unannotated_from_csv
    picked = stratified_sample(samples, max_total=200)
    render_unannotated_from_csv("archive/.../tables/123.csv", "data/unannotated/123.png", chart_type="bar")
"""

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
    """Lấy mẫu cố định seed, ưu tiên giữ đủ các nguồn giàu ảnh Unannotated như OWID và OECD.

    Args:
        samples: Danh sách mẫu.
        max_total: Tổng số mẫu tối đa.
        seed: Seed.
        prioritize_sources: Nguồn được ưu tiên lấy trước.

    Returns:
        Danh sách mẫu đã chọn.
    """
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
    """Ghi manifest JSON.

    Args:
        samples: Danh sách mẫu.
        output_path: File đích.

    Returns:
        Đường dẫn đã ghi.
    """
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps([s.to_dict() for s in samples], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return out


def render_unannotated_from_csv(
    csv_path: str | Path,
    out_png_path: str | Path,
    chart_type: str = "bar",
    title: str | None = None,
    dpi: int = 120,
) -> Path:
    """Vẽ lại biểu đồ không in nhãn số từ bảng CSV (cột đầu = hạng mục, các cột sau = chuỗi số).

    Args:
        csv_path: File CSV (ChartQA tables/*.csv; dấu phân cách tự nhận diện).
        out_png_path: File PNG đầu ra.
        chart_type: "bar" | "barh" | "line" | "pie" (pie chỉ dùng chuỗi đầu tiên).
        title: Tiêu đề (None = không có).
        dpi: Độ phân giải.

    Returns:
        Đường dẫn ảnh đã ghi.

    Raises:
        ValueError: Bảng không có cột số hoặc chart_type không hỗ trợ.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    df = pd.read_csv(csv_path, sep=None, engine="python")
    df = df.dropna(how="all")
    cats = df.iloc[:, 0].astype(str).tolist()
    values = df.iloc[:, 1:].apply(lambda col: pd.to_numeric(col.astype(str).str.replace(r"[,%$€£]", "", regex=True), errors="coerce"))
    values = values.loc[:, values.notna().any()]
    if values.empty:
        raise ValueError(f"Bảng {csv_path} không có cột số.")
    fig, ax = plt.subplots(figsize=(8, 5))
    n = values.shape[1]
    if chart_type in ("bar", "barh"):
        width = 0.8 / n
        for i, col in enumerate(values.columns):
            pos = [k + (i - (n - 1) / 2) * width for k in range(len(cats))]
            (ax.barh if chart_type == "barh" else ax.bar)(pos, values[col].fillna(0), width, label=str(col))
        if chart_type == "barh":
            ax.set_yticks(range(len(cats)), cats)
        else:
            ax.set_xticks(range(len(cats)), cats, rotation=45 if max(map(len, cats)) > 6 else 0, ha="right")
    elif chart_type == "line":
        for col in values.columns:
            ax.plot(cats, values[col], marker="o", label=str(col))
        ax.tick_params(axis="x", rotation=45)
    elif chart_type == "pie":
        ax.pie(values.iloc[:, 0].fillna(0).clip(lower=0), labels=None, startangle=90, counterclock=False)
        ax.legend(cats, loc="center left", bbox_to_anchor=(1, 0.5))
        ax.axis("equal")
    else:
        raise ValueError(f"chart_type không hỗ trợ: {chart_type}")
    if n > 1 and chart_type != "pie":
        ax.legend()
    if title:
        ax.set_title(title)
    fig.tight_layout()
    out = Path(out_png_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=dpi)
    plt.close(fig)
    return out
