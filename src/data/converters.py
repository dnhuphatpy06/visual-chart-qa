"""Chuyển các bộ dữ liệu khác về định dạng ChartX-format để dùng chung một pipeline.

- `convert_vichart`: ViChartSynth (thư mục `../vichart/data`: qa.jsonl + manifest.csv + images/<type>/<id>.png)
  -> annotation ChartX-format tiếng Việt, mỗi câu hỏi một phần tử (trường `id` giữ mã câu hỏi gốc),
  kèm `lang="vi"`, `is_annotated`, `qa_type`, `unit`, `answer_vi`.
- `convert_chartbench_nqa`: ChartBench (data/test/<chart>/<image_type>/chart_<n>/{image.png, QA.json,
  table.json, meta.json}) -> annotation ChartX-format từ phần NQA (câu hỏi số), `is_annotated` theo
  tên loại (`*_wi_anno`).

Đầu ra:
    <out_dir>/<name>_annotation.json
    <out_dir>/ChartX_png/<chart_type>/png/<imgname>.png
Sau đó đóng gói `<out_dir>` thành Kaggle dataset và Add Input như ChartX.

Usage:
    from src.data.converters import convert_vichart, convert_chartbench_nqa
    convert_vichart("../vichart/data", "data/ViChart_chartx")
    convert_chartbench_nqa("data/ChartBench/data/test", "data/ChartBench_chartx", per_type=20)
"""

from __future__ import annotations

import csv
import json
import os
import random
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any


def _place_image(src: Path, dst: Path, mode: str = "copy") -> None:
    """Đặt ảnh vào thư mục đích bằng copy / hardlink / symlink.

    Args:
        src: Ảnh nguồn.
        dst: Đường dẫn đích.
        mode: "copy" | "hardlink" | "symlink".
    """
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    if mode == "hardlink":
        try:
            os.link(src, dst)
            return
        except OSError:
            pass
    if mode == "symlink":
        try:
            dst.symlink_to(src.resolve())
            return
        except OSError:
            pass
    shutil.copy2(src, dst)


def _fmt_number(value: Any) -> str:
    """Định dạng đáp án số thành chuỗi gọn (70.0 -> "70").

    Args:
        value: Giá trị.

    Returns:
        Chuỗi.
    """
    if isinstance(value, float):
        return str(int(value)) if value.is_integer() else repr(round(value, 6))
    return str(value)


def convert_vichart(vichart_dir: str | Path, out_dir: str | Path, name: str = "ViChart", image_mode: str = "copy") -> Path:
    """Chuyển ViChartSynth sang ChartX-format.

    Args:
        vichart_dir: Thư mục chứa qa.jsonl, manifest.csv, images/.
        out_dir: Thư mục đầu ra.
        name: Tiền tố tên file annotation.
        image_mode: "copy" | "hardlink" | "symlink".

    Returns:
        Đường dẫn file annotation đã ghi.

    Raises:
        FileNotFoundError: Thiếu qa.jsonl.
    """
    src = Path(vichart_dir)
    out = Path(out_dir)
    qa_path = src / "qa.jsonl"
    if not qa_path.exists():
        raise FileNotFoundError(f"Không thấy {qa_path}")
    titles: dict[str, str] = {}
    man = src / "manifest.csv"
    if man.exists():
        with man.open(encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                titles[row["id"]] = row.get("title", "")
    items = []
    for line in qa_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        ctype = r["chart_type"]
        image_id = r["image_id"]
        _place_image(src / r["image_path"], out / "ChartX_png" / ctype / "png" / f"{image_id}.png", image_mode)
        items.append({
            "id": r["id"],
            "chart_type": ctype,
            "imgname": image_id,
            "img": f"./{ctype}/png/{image_id}.png",
            "title": titles.get(image_id, ""),
            "topic": r.get("topic", ""),
            "lang": "vi",
            "is_annotated": bool(r.get("is_annotated")),
            "qa_type": r.get("qa_type"),
            "unit": r.get("unit"),
            "answer_vi": r.get("answer_vi"),
            "QA": {"input": r["question"], "output": _fmt_number(r["answer"])},
        })
    ann = out / f"{name}_annotation.json"
    ann.parent.mkdir(parents=True, exist_ok=True)
    ann.write_text(json.dumps(items, ensure_ascii=False, indent=1), encoding="utf-8")
    return ann


def convert_chartbench_nqa(
    chartbench_test_dir: str | Path,
    out_dir: str | Path,
    name: str = "ChartBench_NQA",
    per_type: int | None = None,
    seed: int = 42,
    image_mode: str = "copy",
) -> Path:
    """Chuyển phần NQA (câu hỏi số) của ChartBench sang ChartX-format.

    Args:
        chartbench_test_dir: Thư mục data/test của ChartBench.
        out_dir: Thư mục đầu ra.
        name: Tiền tố tên file annotation.
        per_type: Số biểu đồ tối đa mỗi image_type (None = tất cả).
        seed: Seed chọn mẫu.
        image_mode: "copy" | "hardlink" | "symlink".

    Returns:
        Đường dẫn file annotation đã ghi.
    """
    root = Path(chartbench_test_dir)
    out = Path(out_dir)
    groups: dict[str, list[Path]] = defaultdict(list)
    for qa_file in sorted(root.glob("*/*/chart_*/QA.json")):
        groups[qa_file.parent.parent.name].append(qa_file.parent)
    rng = random.Random(seed)
    items = []
    for image_type, dirs in sorted(groups.items()):
        if per_type and len(dirs) > per_type:
            dirs = sorted(rng.sample(dirs, per_type))
        for d in dirs:
            qa = json.loads((d / "QA.json").read_text(encoding="utf-8"))
            nqa = qa.get("NQA") or {}
            if not nqa.get("query") or not (d / "image.png").exists():
                continue
            table = {}
            if (d / "table.json").exists():
                table = json.loads((d / "table.json").read_text(encoding="utf-8"))
            imgname = f"{image_type}_{d.name}"
            _place_image(d / "image.png", out / "ChartX_png" / image_type / "png" / f"{imgname}.png", image_mode)
            items.append({
                "chart_type": image_type,
                "chart_group": d.parent.parent.name,
                "imgname": imgname,
                "img": f"./{image_type}/png/{imgname}.png",
                "title": table.get("title", ""),
                "lang": "en",
                "is_annotated": "wi_anno" in image_type,
                "QA": {"input": nqa["query"], "output": str(nqa.get("label", ""))},
            })
    ann = out / f"{name}_annotation.json"
    ann.parent.mkdir(parents=True, exist_ok=True)
    ann.write_text(json.dumps(items, ensure_ascii=False, indent=1), encoding="utf-8")
    return ann
