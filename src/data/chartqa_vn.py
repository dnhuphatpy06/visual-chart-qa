"""Trình nạp, kiểm tra chất lượng và lọc tập dữ liệu ChartQA-VietnameseTranslate."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass
class ChartQASample:
    sample_id: str
    split: str          # "train" | "val" | "test"
    subset: str         # "human" | "aug"
    imgname: str
    image_path: str
    table_path: str | None
    source: str         # "statista_two_col" | "statista_multi_col" | "owid" | "oecd" | "pew" | "other"
    query: str
    label: str
    is_noisy: bool = False
    noise_reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def detect_chart_source(imgname: str) -> str:
    if imgname.startswith("two_col_"):
        return "statista_two_col"
    if imgname.startswith("multi_col_"):
        return "statista_multi_col"
    if imgname.startswith("OECD_"):
        return "oecd"
    if re.match(r"^\d{1,6}\.png$", imgname):
        return "pew"
    if re.match(r"^\d{7,}\.png$", imgname):
        return "owid"
    return "other"


def check_translation_noise(query: str, label: str) -> tuple[bool, str]:
    """Phát hiện các mẫu lỗi dịch máy rõ ràng trong ChartQA-VietnameseTranslate."""
    q = (query or "").strip()
    l = (label or "").strip()
    if len(q) < 4:
        return True, "query_too_short"
    if q.lower() == l.lower():
        return True, "query_equals_label"
    if not l:
        return True, "empty_label"
    return False, ""


def _resolve_vn_json_name(split: str, subset: str) -> str:
    if split == "val" and subset == "aug":
        return "val_augment_vietnamese.json"
    return f"{split}_{subset}_vietnamese.json"


def load_chartqa_vn_split(
    images_root: str | Path,
    vn_root: str | Path,
    split: str = "test",
    subsets: tuple[str, ...] = ("human", "aug"),
    drop_noisy: bool = True,
) -> list[ChartQASample]:
    """Đọc tập train/val/test tiếng Việt kèm đường dẫn ảnh và bảng CSV tương ứng."""
    images_root = Path(images_root)
    vn_root = Path(vn_root)
    png_dir = images_root / split / "png"
    tbl_dir = images_root / split / "tables"

    samples: list[ChartQASample] = []
    for subset in subsets:
        json_path = vn_root / split / _resolve_vn_json_name(split, subset)
        if not json_path.exists():
            raise FileNotFoundError(f"Không tìm thấy file dữ liệu tiếng Việt: {json_path}")

        raw_items = json.loads(json_path.read_text(encoding="utf-8"))
        for idx, item in enumerate(raw_items):
            imgname = item["imgname"]
            img_path = png_dir / imgname
            tbl_candidate = tbl_dir / (Path(imgname).stem + ".csv")
            query = str(item.get("query", "")).strip()
            label = str(item.get("label", "")).strip()
            noisy, reason = check_translation_noise(query, label)

            if drop_noisy and noisy:
                continue
            if not img_path.exists():
                continue

            samples.append(
                ChartQASample(
                    sample_id=f"{split}_{subset}_{idx}",
                    split=split,
                    subset=subset,
                    imgname=imgname,
                    image_path=str(img_path),
                    table_path=str(tbl_candidate) if tbl_candidate.exists() else None,
                    source=detect_chart_source(imgname),
                    query=query,
                    label=label,
                    is_noisy=noisy,
                    noise_reason=reason,
                )
            )
    return samples
