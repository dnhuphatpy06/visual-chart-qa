"""Trình nạp tập ChartX và MỌI tập dữ liệu có cùng cấu trúc annotation (ChartX-format).

Định dạng ChartX-format (file JSON là MỘT MẢNG, mỗi phần tử một biểu đồ + một cặp hỏi-đáp):
    {
      "chart_type": "bar_chart",                 # loại biểu đồ (tên thư mục ảnh)
      "imgname": "bar_87",
      "img": "./bar_chart/png/bar_87.png",       # đường dẫn tương đối tới thư mục ảnh gốc
      "title": "...", "topic": "...", "csv": "...",      # (tùy chọn)
      "QA": {"input": "<câu hỏi>", "output": "<đáp án>"}
    }
Ảnh nằm ở `<images_root>/<chart_type>/png/<imgname>.png` (ChartX gốc: images_root = ChartX_png).
Tập ViChart / ChartBench sau khi chuyển bằng scripts/convert_to_chartx_format.py có cùng định dạng,
có thể thêm các trường tùy chọn `lang`, `is_annotated`, `qa_type`, `unit`, `id`.

Bổ sung so với bản cũ:
- `sample_id` duy nhất: `chartx_<chart_type>_<imgname>` (thêm hậu tố `_q<k>` nếu một ảnh có nhiều câu hỏi).
- Điền `chart_type` chuẩn, `chart_family`, `is_annotated` (ChartX: loại `*_num` = có in số), `lang`
  (tự đoán theo dấu tiếng Việt trong câu hỏi nếu annotation không ghi).

Usage:
    from src.data.chartx import load_chartx
    samples, stats = load_chartx("data/ChartX/ChartX_annotation_test.json", "data/ChartX/ChartX_png")
    print(len(samples), stats, samples[0].to_dict())
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from src.config import PROJECT_ROOT
from src.data.chartqa_vn import ChartQASample
from src.prompts.chart_types import canonicalize_chart_type, chart_family

_UNANSWERABLE_RE = re.compile(r"unanswerable|does not provide|not provided|cannot be (?:determined|answered)|không thể xác định", re.I)
_VI_CHARS_RE = re.compile(r"[ăâđêôơưàảãạáằẳẵặắầẩẫậấèẻẽẹéềểễệếìỉĩịíòỏõọóồổỗộốờởỡợớùủũụúừửữựứỳỷỹỵý]", re.I)
# Loại biểu đồ ChartX mà giá trị luôn được in trên hình
_ANNOTATED_CHARTX_TYPES = {"bar_chart_num", "line_chart_num"}


def detect_language(text: str) -> str:
    """Đoán ngôn ngữ câu hỏi (vi nếu có ký tự tiếng Việt có dấu).

    Args:
        text: Câu hỏi.

    Returns:
        "vi" | "en".
    """
    return "vi" if len(_VI_CHARS_RE.findall(text or "")) >= 2 else "en"


def check_chartx_noise(query: str, label: str) -> tuple[bool, str]:
    """Phát hiện mẫu không dùng được để chấm điểm: rỗng hoặc đáp án là lời từ chối.

    Args:
        query: Câu hỏi.
        label: Đáp án.

    Returns:
        (có nhiễu không, lý do).
    """
    if not (query or "").strip():
        return True, "empty_query"
    if not (label or "").strip():
        return True, "empty_label"
    if _UNANSWERABLE_RE.search(label):
        return True, "unanswerable_label"
    return False, ""


def _to_manifest_path(path: Path) -> str:
    """Đường dẫn tương đối gốc project (posix) nếu có thể, ngược lại tuyệt đối.

    Args:
        path: Đường dẫn.

    Returns:
        Chuỗi đường dẫn.
    """
    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def _find_image(img_field: str, chart_type: str, imgname: str, ann_dir: Path, images_root: Path) -> Path | None:
    """Tìm ảnh theo trường `img` (./<chart_type>/png/<imgname>.png) hoặc dựng lại từ chart_type/imgname.

    Args:
        img_field: Giá trị trường `img`.
        chart_type: Loại biểu đồ.
        imgname: Tên ảnh.
        ann_dir: Thư mục chứa file annotation.
        images_root: Thư mục gốc ảnh.

    Returns:
        Đường dẫn ảnh hoặc None.
    """
    rels = []
    if img_field:
        rels.append(img_field.replace("\\", "/").removeprefix("./").lstrip("/"))
    if chart_type and imgname:
        stem = Path(imgname).stem
        rels += [f"{chart_type}/png/{stem}.png", f"{chart_type}/{stem}.png", f"{stem}.png"]
    for base in (images_root, ann_dir, ann_dir / "ChartX_png"):
        for rel in rels:
            cand = base / rel
            if cand.exists():
                return cand
    return None


def load_chartx(
    annotation_path: str | Path,
    images_root: str | Path | None = None,
    chart_types: tuple[str, ...] | list[str] | None = None,
    drop_noisy: bool = True,
    verbose: bool = True,
) -> tuple[list[ChartQASample], dict[str, Any]]:
    """Đọc file annotation ChartX-format thành danh sách mẫu hỏi-đáp.

    Args:
        annotation_path: File JSON annotation.
        images_root: Thư mục gốc ảnh (None = `<thư mục annotation>/ChartX_png`).
        chart_types: Chỉ giữ các loại này (tên gốc trong dataset); None = tất cả.
        drop_noisy: Bỏ mẫu nhiễu (đáp án rỗng/từ chối).
        verbose: In cảnh báo thiếu ảnh.

    Returns:
        (samples, stats) với stats gồm số mẫu bị bỏ (`missing_image`, `noisy`, `filtered_type`),
        `total`, `kept` và `by_type`.

    Raises:
        ValueError: File annotation không phải mảng JSON.
    """
    ann_path = Path(annotation_path)
    ann_dir = ann_path.parent
    root = Path(images_root) if images_root else ann_dir / "ChartX_png"
    wanted = set(chart_types) if chart_types else None

    items = json.loads(ann_path.read_text(encoding="utf-8"))
    if not isinstance(items, list):
        raise ValueError(f"File annotation phải là một mảng JSON: {ann_path}")

    stats: dict[str, Any] = {"total": len(items), "missing_image": 0, "noisy": 0, "filtered_type": 0}
    samples: list[ChartQASample] = []
    seen: Counter[str] = Counter()
    for item in items:
        ds_type = str(item.get("chart_type", "")).strip()
        if wanted is not None and ds_type not in wanted:
            stats["filtered_type"] += 1
            continue
        imgname = str(item.get("imgname", "")).strip()
        qa = item.get("QA") or {}
        query = str(qa.get("input", "")).strip()
        label = str(qa.get("output", "")).strip()
        noisy, reason = check_chartx_noise(query, label)
        if drop_noisy and noisy:
            stats["noisy"] += 1
            continue
        img_path = _find_image(str(item.get("img", "")), ds_type, imgname, ann_dir, root)
        if img_path is None:
            stats["missing_image"] += 1
            continue

        base_id = str(item.get("id") or f"chartx_{ds_type}_{Path(imgname).stem}")
        seen[base_id] += 1
        sample_id = base_id if seen[base_id] == 1 else f"{base_id}_q{seen[base_id]}"
        tbl = img_path.parent.parent / "csv" / f"{Path(imgname).stem}.csv"
        key = canonicalize_chart_type(ds_type)
        is_ann = item.get("is_annotated")
        if is_ann is None and ds_type in _ANNOTATED_CHARTX_TYPES:
            is_ann = True
        extra = {k: item[k] for k in ("title", "topic", "qa_type", "unit", "answer_vi") if k in item}
        samples.append(
            ChartQASample(
                sample_id=sample_id,
                split=str(item.get("split", "test")),
                subset=ann_path.stem,
                imgname=imgname,
                image_path=_to_manifest_path(img_path),
                table_path=_to_manifest_path(tbl) if tbl.exists() else None,
                source=ds_type,
                query=query,
                label=label,
                is_noisy=noisy,
                noise_reason=reason,
                chart_type=key,
                chart_family=chart_family(key),
                is_annotated=is_ann,
                lang=str(item.get("lang") or detect_language(query)),
                extra=extra,
            )
        )

    stats["kept"] = len(samples)
    stats["by_type"] = dict(Counter(s.source for s in samples))
    if stats["missing_image"] and verbose:
        print(f"[CẢNH BÁO] Bỏ qua {stats['missing_image']} mẫu vì không tìm thấy ảnh (images_root={root}).")
    return samples, stats
