"""Dò tìm dataset ChartX-format trong thư mục input (vd `/kaggle/input/<tên-dataset>`).

Trên Kaggle, người dùng tự "Add Input" một dataset có cấu trúc giống ChartX (file annotation JSON là
mảng các phần tử có "QA" + "img", và thư mục ảnh `<chart_type>/png/<imgname>.png`). Tên thư mục có thể
khác nhau (ChartX, ChartX-mini, ViChart-ChartX...), nên module này:
1. Quét các file *.json, giữ file là mảng phần tử có khóa "QA" (annotation ChartX-format).
2. Với mỗi file, tìm thư mục gốc ảnh sao cho `<root>/<img>` tồn tại cho phần tử đầu tiên.
3. Trả về `DatasetLayout` (đường dẫn, số mẫu, loại biểu đồ, ngôn ngữ đoán được).

Usage:
    from src.data.dataset_layout import discover_datasets
    layouts = discover_datasets("/kaggle/input")
    for lay in layouts: print(lay)
    lay = layouts[0]; print(lay.annotation_path, lay.images_root)
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from src.data.chartx import detect_language

_MAX_JSON_BYTES = 300 * 1024 * 1024


@dataclass
class DatasetLayout:
    """Mô tả một dataset ChartX-format tìm được.

    Attributes:
        annotation_path: File annotation JSON.
        images_root: Thư mục gốc ảnh.
        n_items: Số phần tử annotation.
        chart_types: Đếm theo loại biểu đồ.
        lang: Ngôn ngữ đoán từ câu hỏi ("en" | "vi").
        n_images_checked / n_images_found: Kiểm tra tồn tại ảnh trên một mẫu nhỏ.
    """

    annotation_path: Path
    images_root: Path
    n_items: int
    chart_types: dict[str, int] = field(default_factory=dict)
    lang: str = "en"
    n_images_checked: int = 0
    n_images_found: int = 0

    def __str__(self) -> str:
        """Mô tả ngắn để in."""
        return (
            f"DatasetLayout(annotation={self.annotation_path}, images_root={self.images_root}, "
            f"items={self.n_items}, lang={self.lang}, types={len(self.chart_types)}, "
            f"images_ok={self.n_images_found}/{self.n_images_checked})"
        )


def _is_chartx_annotation(path: Path) -> list[dict] | None:
    """Đọc file JSON và kiểm tra có phải annotation ChartX-format không.

    Args:
        path: File JSON.

    Returns:
        Danh sách phần tử nếu đúng định dạng, ngược lại None.
    """
    try:
        if path.stat().st_size > _MAX_JSON_BYTES:
            return None
        with path.open("r", encoding="utf-8") as f:
            head = f.read(4096)
        if '"QA"' not in head:
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    if isinstance(data, list) and data and isinstance(data[0], dict) and "QA" in data[0]:
        return data
    return None


def _image_rel(item: dict) -> list[str]:
    """Các đường dẫn tương đối có thể của ảnh một phần tử.

    Args:
        item: Phần tử annotation.

    Returns:
        Danh sách đường dẫn tương đối.
    """
    rels = []
    img = str(item.get("img", "")).replace("\\", "/").removeprefix("./").lstrip("/")
    if img:
        rels.append(img)
    ct, name = str(item.get("chart_type", "")), Path(str(item.get("imgname", ""))).stem
    if ct and name:
        rels += [f"{ct}/png/{name}.png", f"{ct}/{name}.png"]
    return rels


def _find_images_root(ann_path: Path, items: list[dict], search_root: Path) -> Path | None:
    """Tìm thư mục gốc ảnh cho một file annotation.

    Args:
        ann_path: File annotation.
        items: Phần tử annotation.
        search_root: Thư mục gốc để tìm kiếm rộng.

    Returns:
        Thư mục gốc ảnh hoặc None.
    """
    rels = _image_rel(items[0])
    candidates = [ann_path.parent, ann_path.parent / "ChartX_png", ann_path.parent / "images", ann_path.parent.parent]
    candidates += [p for p in ann_path.parent.iterdir() if p.is_dir()] if ann_path.parent.exists() else []
    for cand in candidates:
        if any((cand / r).exists() for r in rels):
            return cand
    # Tìm rộng: file ảnh đầu tiên ở bất kỳ đâu dưới search_root
    if rels:
        tail = rels[0]
        for hit in search_root.rglob(Path(tail).name):
            hit_posix = hit.as_posix()
            if hit_posix.endswith(tail):
                return Path(hit_posix[: -len(tail)].rstrip("/"))
    return None


def discover_datasets(search_root: str | Path = "/kaggle/input", max_depth: int = 4) -> list[DatasetLayout]:
    """Tìm mọi dataset ChartX-format dưới một thư mục.

    Args:
        search_root: Thư mục gốc (Kaggle: /kaggle/input).
        max_depth: Độ sâu tối đa khi tìm file JSON.

    Returns:
        Danh sách DatasetLayout (sắp theo số mẫu giảm dần).
    """
    root = Path(search_root)
    if not root.exists():
        return []
    layouts: list[DatasetLayout] = []
    for path in root.rglob("*.json"):
        if len(path.relative_to(root).parts) > max_depth + 1:
            continue
        items = _is_chartx_annotation(path)
        if not items:
            continue
        img_root = _find_images_root(path, items, root)
        if img_root is None:
            continue
        checked = items[:: max(1, len(items) // 20)][:20]
        found = sum(1 for it in checked if any((img_root / r).exists() for r in _image_rel(it)))
        langs = Counter(detect_language(str((it.get("QA") or {}).get("input", ""))) for it in items[:200])
        layouts.append(
            DatasetLayout(
                annotation_path=path,
                images_root=img_root,
                n_items=len(items),
                chart_types=dict(Counter(str(it.get("chart_type", "")) for it in items)),
                lang=langs.most_common(1)[0][0] if langs else "en",
                n_images_checked=len(checked),
                n_images_found=found,
            )
        )
    return sorted(layouts, key=lambda lay: -lay.n_items)


def pick_dataset(layouts: list[DatasetLayout], name_hint: str | None = None) -> DatasetLayout:
    """Chọn một dataset trong danh sách (theo gợi ý tên nếu có).

    Args:
        layouts: Kết quả `discover_datasets`.
        name_hint: Chuỗi con của đường dẫn annotation (vd "ChartX", "vichart").

    Returns:
        DatasetLayout được chọn.

    Raises:
        FileNotFoundError: Không có dataset phù hợp.
    """
    if name_hint:
        hits = [lay for lay in layouts if name_hint.lower() in lay.annotation_path.as_posix().lower()]
        if hits:
            return hits[0]
    if not layouts:
        raise FileNotFoundError(
            "Không tìm thấy dataset ChartX-format. Hãy Add Input một dataset có file annotation JSON "
            "(mảng phần tử có 'QA' và 'img') và thư mục ảnh <chart_type>/png/<imgname>.png."
        )
    return layouts[0]
