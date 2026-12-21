"""Kiểu mẫu hỏi-đáp chung (`ChartQASample`) và trình nạp ChartQA-VietnameseTranslate.

`ChartQASample` là định dạng manifest dùng chung cho MỌI nguồn dữ liệu (ChartX, ChartBench, ViChart,
ChartQA-VN): runner thí nghiệm đọc manifest JSON (danh sách `to_dict()`), chạy hệ thống và ghi kèm
các trường này vào predictions.jsonl để phân rã kết quả (theo `source`, `chart_type`, `is_annotated`).

Usage:
    from src.data.chartqa_vn import ChartQASample, load_chartqa_vn_split
    s = ChartQASample.from_dict({"sample_id": "x", "image_path": "a.png", "query": "Q?", "label": "1"})
    samples = load_chartqa_vn_split("archive/ChartQA-Dataset", "archive/ChartQA-VietnameseTranslate", "test")
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any


@dataclass
class ChartQASample:
    """Một mẫu hỏi-đáp trên biểu đồ.

    Attributes:
        sample_id: Mã duy nhất (dùng làm tên file trace).
        split: "train" | "val" | "test".
        subset: Tên tập con / file annotation gốc.
        imgname: Tên ảnh gốc.
        image_path: Đường dẫn ảnh (tương đối gốc project hoặc tuyệt đối).
        table_path: Đường dẫn bảng dữ liệu CSV (nếu có).
        source: Nguồn/loại biểu đồ gốc của dataset (ChartX: chart_type; ChartQA: statista/owid...).
        query: Câu hỏi.
        label: Đáp án đúng.
        is_noisy: Mẫu bị đánh dấu nhiễu.
        noise_reason: Lý do nhiễu.
        chart_type: Khóa loại biểu đồ chuẩn (src/prompts/chart_types.py), "" nếu chưa rõ.
        chart_family: Họ biểu đồ.
        is_annotated: True/False nếu biết biểu đồ có in số; None nếu không rõ.
        lang: Ngôn ngữ câu hỏi ("en" | "vi").
        extra: Trường bổ sung tùy nguồn (title, qa_type, unit...).
    """

    sample_id: str
    split: str = "test"
    subset: str = ""
    imgname: str = ""
    image_path: str = ""
    table_path: str | None = None
    source: str = ""
    query: str = ""
    label: str = ""
    is_noisy: bool = False
    noise_reason: str = ""
    chart_type: str = ""
    chart_family: str = ""
    is_annotated: bool | None = None
    lang: str = "en"
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Chuyển sang dict (ghi manifest JSON).

        Returns:
            Dict các trường.
        """
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ChartQASample":
        """Tạo mẫu từ dict (bỏ qua khóa lạ, đưa vào `extra`).

        Args:
            d: Dict một dòng manifest.

        Returns:
            ChartQASample.
        """
        names = {f.name for f in fields(cls)}
        known = {k: v for k, v in d.items() if k in names}
        extra = {**d.get("extra", {}), **{k: v for k, v in d.items() if k not in names}}
        known["extra"] = extra
        return cls(**known)


def detect_chart_source(imgname: str) -> str:
    """Đoán nguồn biểu đồ ChartQA từ tên ảnh.

    Args:
        imgname: Tên file ảnh.

    Returns:
        "statista_two_col" | "statista_multi_col" | "oecd" | "pew" | "owid" | "other".
    """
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
    """Phát hiện các mẫu lỗi dịch máy rõ ràng trong ChartQA-VietnameseTranslate.

    Args:
        query: Câu hỏi.
        label: Đáp án.

    Returns:
        (có nhiễu không, lý do).
    """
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
    """Tên file JSON của ChartQA-VN theo split/subset.

    Args:
        split: "train" | "val" | "test".
        subset: "human" | "aug".

    Returns:
        Tên file.
    """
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
    """Đọc tập train/val/test tiếng Việt kèm đường dẫn ảnh và bảng CSV tương ứng.

    Args:
        images_root: Thư mục ChartQA gốc (chứa <split>/png, <split>/tables).
        vn_root: Thư mục bản dịch tiếng Việt.
        split: Split cần đọc.
        subsets: Các tập con.
        drop_noisy: Bỏ mẫu nhiễu.

    Returns:
        Danh sách mẫu.

    Raises:
        FileNotFoundError: Thiếu file JSON tiếng Việt.
    """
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
                    lang="vi",
                )
            )
    return samples
