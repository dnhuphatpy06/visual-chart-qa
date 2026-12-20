"""Phát hiện và cắt vùng Figure từ file PDF bằng DocLayout-YOLO.

Luồng: PDF -> render từng trang (PyMuPDF) -> DocLayout-YOLO -> bbox nhãn ``figure``
-> cắt ảnh (kèm caption gần nhất nếu có). Bước này chỉ lấy *ứng viên*; việc xác nhận
ảnh có phải biểu đồ hay không (heuristic / MLLM) thuộc bước sau.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
from pathlib import Path

from PIL import Image

from src.data.pdf_context import PdfTextLayer, build_context, nearest_caption, page_blocks

DEFAULT_REPO = "juliozhao/DocLayout-YOLO-DocStructBench"
DEFAULT_WEIGHT = "doclayout_yolo_docstructbench_imgsz1024.pt"


@dataclass
class Detection:
    """Một vùng bố cục trên trang (tọa độ pixel của ảnh trang đã render)."""

    label: str
    score: float
    bbox: tuple[int, int, int, int]  # x1, y1, x2, y2


class ChartType(str, Enum):
    """Loại biểu đồ (khớp danh sách ở ``prompts/metadata_prompt.py``)."""

    BAR = "bar chart"
    STACKED_BAR = "stacked bar chart"
    LINE = "line chart"
    PIE = "pie chart"
    BOX = "box plot"
    AREA = "area chart"
    SCATTER = "scatter plot"
    RADIAL_BAR = "radial bar chart"
    COMBINATION = "combination chart"
    OTHER = "other"  # là biểu đồ nhưng không thuộc các loại trên

    @classmethod
    def parse(cls, value: str | None) -> "ChartType | None":
        """Chuẩn hóa chuỗi (đầu ra LLM) về ``ChartType``; không nhận ra -> ``OTHER``."""
        if not value:
            return None
        v = value.strip().lower().replace("_", " ")
        for member in cls:
            if member.value == v:
                return member
        return cls.OTHER


@dataclass
class FigureCrop:
    """Một ảnh Figure đã cắt từ PDF."""

    pdf: str
    page: int  # đánh số từ 1
    index: int  # thứ tự figure trong trang
    bbox: tuple[int, int, int, int]
    score: float
    image_path: str
    caption_bbox: tuple[int, int, int, int] | None = None
    caption: str = ""
    context_before: str = ""
    context_after: str = ""
    text_source: str = ""  # "text_layer" | "ocr" | "" (không lấy context)
    # Do LLM nhỏ điền ở bước sau; None = chưa xử lý.
    condensed_context: str = ""  # context thu gọn: chỉ giữ thông tin liên quan tới ảnh
    context_relevant: bool | None = None  # context (caption/trước/sau) có liên quan tới ảnh không
    is_chart: bool | None = None  # ảnh có phải biểu đồ không
    chart_type: ChartType | None = None  # loại biểu đồ (chỉ có nghĩa khi is_chart=True)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["chart_type"] = self.chart_type.value if self.chart_type else None
        return d


class DocLayoutDetector:
    """Bọc DocLayout-YOLO: nhận ảnh trang PIL, trả về danh sách ``Detection``."""

    def __init__(
        self,
        weights: str | Path | None = None,
        device: str = "cpu",
        imgsz: int = 1024,
        conf: float = 0.25,
    ) -> None:
        from doclayout_yolo import YOLOv10  # import trễ để repo chạy được khi chưa cài

        if weights is None:
            from huggingface_hub import hf_hub_download

            weights = hf_hub_download(repo_id=DEFAULT_REPO, filename=DEFAULT_WEIGHT)
        self.model = YOLOv10(str(weights))
        self.device, self.imgsz, self.conf = device, imgsz, conf

    def detect(self, image: Image.Image) -> list[Detection]:
        res = self.model.predict(
            image, imgsz=self.imgsz, conf=self.conf, device=self.device, verbose=False
        )[0]
        names = res.names
        out: list[Detection] = []
        for box in res.boxes:
            x1, y1, x2, y2 = (int(v) for v in box.xyxy[0].tolist())
            out.append(Detection(names[int(box.cls[0])], float(box.conf[0]), (x1, y1, x2, y2)))
        return out


class PdfPages:
    """Mở PDF một lần, render từng trang theo yêu cầu (không lưu ảnh trang ra đĩa)."""

    def __init__(self, pdf_path: str | Path, dpi: int = 200) -> None:
        import fitz  # PyMuPDF

        self.doc = fitz.open(str(pdf_path))
        self.dpi = dpi

    def __len__(self) -> int:
        return len(self.doc)

    def render(self, page_no: int) -> Image.Image:
        """Ảnh RGB của trang ``page_no`` (đánh số từ 1)."""
        pix = self.doc[page_no - 1].get_pixmap(dpi=self.dpi)
        return Image.frombytes("RGB", (pix.width, pix.height), pix.samples)

    def close(self) -> None:
        self.doc.close()


def render_pages(pdf_path: str | Path, dpi: int = 200):
    """Sinh (số trang từ 1, ảnh PIL RGB) cho từng trang của PDF."""
    import fitz  # PyMuPDF

    with fitz.open(str(pdf_path)) as doc:
        for i, page in enumerate(doc, start=1):
            pix = page.get_pixmap(dpi=dpi)
            yield i, Image.frombytes("RGB", (pix.width, pix.height), pix.samples)


def extract_figures(
    pdf_path: str | Path,
    out_dir: str | Path,
    detector: DocLayoutDetector | None = None,
    dpi: int = 200,
    min_score: float = 0.3,
    min_side: int = 150,
    padding: int = 8,
    with_context: bool = True,
    context_words: int = 150,
) -> list[FigureCrop]:
    """Cắt mọi vùng ``figure`` của PDF, lưu PNG vào ``out_dir`` và trả về metadata.

    ``min_side`` (pixel) loại bỏ vùng quá nhỏ (logo, icon); ``padding`` nới bbox để
    không cắt mất mép trục/chú giải. ``with_context`` lưu thêm caption và đoạn văn
    trước/sau figure (text layer, hoặc OCR nếu trang scan).
    """
    pdf_path, out_dir = Path(pdf_path), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    detector = detector or DocLayoutDetector()

    layer = PdfTextLayer(pdf_path) if with_context else None
    crops: list[FigureCrop] = []
    for page_no, page_img in render_pages(pdf_path, dpi=dpi):
        dets = detector.detect(page_img)
        figs = [d for d in dets if d.label == "figure" and d.score >= min_score]
        caps = [d for d in dets if d.label == "figure_caption"]
        w, h = page_img.size
        blocks, source = page_blocks(page_no, page_img, dets, layer) if with_context and figs else ([], "")
        for idx, fig in enumerate(sorted(figs, key=lambda d: (d.bbox[1], d.bbox[0])), start=1):
            x1, y1, x2, y2 = fig.bbox
            if min(x2 - x1, y2 - y1) < min_side:
                continue
            box = (max(0, x1 - padding), max(0, y1 - padding), min(w, x2 + padding), min(h, y2 + padding))
            path = out_dir / f"{pdf_path.stem}_p{page_no:03d}_f{idx:02d}.png"
            page_img.crop(box).save(path)
            cap = nearest_caption(fig, caps)
            ctx = build_context(fig, dets, blocks, context_words) if with_context else {}
            crops.append(
                FigureCrop(
                    pdf=pdf_path.name,
                    page=page_no,
                    index=idx,
                    bbox=box,
                    score=fig.score,
                    image_path=str(path),
                    caption_bbox=cap.bbox if cap else None,
                    text_source=source,
                    **ctx,
                )
            )
    return crops
