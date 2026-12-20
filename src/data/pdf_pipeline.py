"""Pipeline PDF -> layout -> figure + context, dùng chung cho CLI và giao diện.

Đầu ra nằm ngang hàng file PDF, trong thư mục cùng tên PDF:

    <thư mục chứa PDF>/<tên_pdf>/
        images/     ảnh từng trang, đánh số 001, 002, ...
        figures/    các figure đã cắt (p001_f01.png, ...)
        vis/        ảnh trang vẽ bbox + nhãn layout để kiểm tra bằng mắt
        layout.json kết quả nhận dạng layout theo từng trang
        context.json metadata từng figure: bbox, caption, đoạn văn trước/sau

Ảnh trang được lưu vào images/ và dùng lại ở các bước sau. Context lấy tối đa ``context_words`` từ mỗi
phía theo thứ tự đọc, gồm tiêu đề, đoạn văn, tiêu đề bảng, ghi chú; trang hiện tại không đủ thì lấy
tiếp từ trang trước/sau.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Callable

from PIL import Image, ImageDraw

from src.data.pdf_context import PdfTextLayer, build_context, nearest_caption, page_blocks, reading_order
from src.data.pdf_layout import DocLayoutDetector, PdfPages

COLORS = {"figure": "red", "figure_caption": "orange", "table": "blue", "title": "green"}
TOTAL_STEPS = 5

# progress(bước 1..TOTAL_STEPS hoặc None, thông điệp, tỉ lệ hoàn thành 0..1 hoặc None)
ProgressFn = Callable[[int | None, str, float | None], None]


def draw(img: Image.Image, dets, order: dict[int, int]) -> Image.Image:
    """Vẽ bbox, nhãn và số thứ tự đọc (#n) của từng vùng."""
    vis = img.copy()
    d = ImageDraw.Draw(vis)
    for det in dets:
        color = COLORS.get(det.label, "gray")
        n = order.get(id(det))
        tag = f"#{n} " if n else ""
        d.rectangle(det.bbox, outline=color, width=3)
        d.text((det.bbox[0] + 4, det.bbox[1] + 4), f"{tag}{det.label} {det.score:.2f}", fill=color)
    return vis


def process_pdf(
    pdf: str | Path,
    *,
    weights: str | None = None,
    device: str = "cpu",
    dpi: int = 200,
    conf: float = 0.25,
    min_score: float = 0.3,
    min_side: int = 150,
    padding: int = 8,
    context_words: int = 1000,
    progress: ProgressFn | None = None,
    detector: DocLayoutDetector | None = None,
) -> list[dict]:
    """Chạy toàn bộ pipeline cho một PDF, ghi kết quả cạnh PDF và trả về danh sách context.

    ``detector`` cho phép truyền model đã nạp sẵn (giao diện cache nó). Ném ``ValueError`` nếu
    ``pdf`` không phải file PDF.
    """

    def log(step: int | None, msg: str, frac: float | None = None) -> None:
        if progress is not None:
            progress(step, msg, frac)

    pdf = Path(pdf).resolve()
    if not pdf.is_file() or pdf.suffix.lower() != ".pdf":
        raise ValueError(f"Không phải file PDF: {pdf}")

    root = pdf.parent / pdf.stem
    dirs = {name: root / name for name in ("images", "figures", "vis")}
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    # xóa figure cũ để chạy lại với tham số khác không để sót ảnh thừa
    for old in dirs["figures"].glob("*.png"):
        old.unlink()
    t0 = time.time()
    log(None, f"PDF: {pdf}\n       Output: {root}")

    # 1. Mở PDF, nạp text layer
    log(1, f"Mở PDF và nạp text layer (dpi={dpi})...", 0.0)
    pages = PdfPages(pdf, dpi=dpi)
    try:
        layer = PdfTextLayer(pdf)
        n_pages = len(pages)
        log(1, f"Xong: {n_pages} trang.", 0.05)

        def get_image(n: int) -> Image.Image:
            return Image.open(dirs["images"] / f"{n:03d}.png").convert("RGB")

        # 2. Render từng trang, lưu vào images/ và nhận dạng layout
        log(2, f"Nạp DocLayout-YOLO (device={device}) và nhận dạng layout từng trang...", 0.05)
        if detector is None:
            detector = DocLayoutDetector(weights, device=device, conf=conf)
        layout, page_dets, page_width = [], {}, {}
        for page_no in range(1, n_pages + 1):
            img = pages.render(page_no)
            img.save(dirs["images"] / f"{page_no:03d}.png")
            dets = detector.detect(img)
            page_dets[page_no], page_width[page_no] = dets, img.width
            ordered = reading_order(dets)
            order = {id(d): i for i, d in enumerate(ordered, start=1)}
            draw(img, dets, order).save(dirs["vis"] / f"{page_no:03d}.png")
            n_fig = sum(d.label == "figure" for d in dets)
            layout.append(
                {
                    "page": page_no,
                    "image": f"images/{page_no:03d}.png",
                    # theo thứ tự đọc; vùng bị bỏ khỏi dòng đọc (header/footer) xếp cuối, order = null
                    "detections": [
                        {"order": order.get(id(d)), "label": d.label, "score": round(d.score, 4), "bbox": list(d.bbox)}
                        for d in sorted(dets, key=lambda d: order.get(id(d), len(dets) + 1))
                    ],
                }
            )
            log(None, f"trang {page_no:03d}: {len(dets)} vùng, {n_fig} figure", 0.05 + 0.55 * page_no / n_pages)
        (root / "layout.json").write_text(json.dumps(layout, ensure_ascii=False, indent=2), encoding="utf-8")
        log(2, "Xong -> images/, layout.json, vis/", 0.6)

        # 3. Cắt figure (đọc lại ảnh trang từ images/)
        log(3, f"Cắt figure (min_side={min_side}, padding={padding})...", 0.6)
        figures = []
        for page_no in range(1, n_pages + 1):
            figs = sorted(
                (d for d in page_dets[page_no] if d.label == "figure" and d.score >= min_score),
                key=lambda d: (d.bbox[1], d.bbox[0]),
            )
            if not figs:
                continue
            img = get_image(page_no)
            w, h = img.size
            for idx, fig in enumerate(figs, start=1):
                x1, y1, x2, y2 = fig.bbox
                if min(x2 - x1, y2 - y1) < min_side:
                    log(None, f"trang {page_no:03d}: bỏ figure {idx} (quá nhỏ {x2 - x1}x{y2 - y1})")
                    continue
                box = (max(0, x1 - padding), max(0, y1 - padding), min(w, x2 + padding), min(h, y2 + padding))
                fig_path = dirs["figures"] / f"p{page_no:03d}_f{idx:02d}.png"
                img.crop(box).save(fig_path)
                figures.append({"page": page_no, "index": idx, "det": fig, "box": box, "path": fig_path})
                log(None, f"trang {page_no:03d}: figure {idx} -> {fig_path.name}")
        log(3, f"Xong: {len(figures)} figure.", 0.7)

        # 4. Trích xuất chữ (text layer, trang scan thì OCR); thiếu từ thì lấy sang trang kề
        log(4, f"Trích xuất caption và đoạn văn trước/sau (tối đa {context_words} từ mỗi phía, theo thứ tự đọc)...", 0.7)
        blocks_cache: dict[int, tuple[list, str]] = {}

        def get_blocks(n: int) -> tuple[list, str]:
            if n not in blocks_cache:
                blocks = layer.blocks(n, page_width[n])
                source = "text_layer"
                if not blocks:
                    log(None, f"trang {n:03d}: không có text layer, OCR...")
                    blocks, source = page_blocks(n, get_image(n), page_dets[n], None)
                blocks_cache[n] = (blocks, source)
                log(None, f"trang {n:03d}: {len(blocks)} khối chữ từ {source}")
            return blocks_cache[n]

        def get_page(n: int):
            if n not in page_dets:
                return None
            return page_dets[n], get_blocks(n)[0]

        contexts = []
        for i, f in enumerate(figures, start=1):
            page_no = f["page"]
            blocks, source = get_blocks(page_no)
            dets = page_dets[page_no]
            cap = nearest_caption(f["det"], [d for d in dets if d.label == "figure_caption"])
            ctx = build_context(f["det"], dets, blocks, context_words, get_page=get_page, page_no=page_no)
            contexts.append(
                {
                    "figure": f"figures/{f['path'].name}",
                    "pdf": pdf.name,
                    "page": page_no,
                    "index": f["index"],
                    "bbox": list(f["box"]),
                    "score": round(f["det"].score, 4),
                    "caption_bbox": list(cap.bbox) if cap else None,
                    "text_source": source,
                    **ctx,
                }
            )
            log(None, f"{f['path'].name}: caption={'có' if ctx['caption'] else 'không'}, "
                      f"trước={len(ctx['context_before'].split())} từ, sau={len(ctx['context_after'].split())} từ",
                0.7 + 0.28 * i / len(figures))
        log(4, "Xong.", 0.98)

        # 5. Ghi kết quả
        log(5, "Ghi context.json...", 0.98)
        (root / "context.json").write_text(json.dumps(contexts, ensure_ascii=False, indent=2), encoding="utf-8")
    finally:
        pages.close()
    log(5, f"Hoàn tất sau {time.time() - t0:.1f}s: {n_pages} trang, {len(figures)} figure -> {root}", 1.0)
    return contexts


# --------------------------------------------------------------------------- #
# Đọc kết quả đã xử lý (cho giao diện)
# --------------------------------------------------------------------------- #
def safe_pdf_name(name: str) -> str:
    """Làm sạch tên file upload: bỏ đường dẫn, ký tự cấm trên Windows; ép đuôi ``.pdf``."""
    stem = Path(Path(name.replace("\\", "/")).name).stem
    stem = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", stem).strip(" .") or "document"
    return f"{stem}.pdf"


def list_documents(root: str | Path) -> list[dict]:
    """Liệt kê các PDF trong ``root``: ``{name, stem, pdf, dir, processed}``, sắp theo tên."""
    root = Path(root)
    if not root.is_dir():
        return []
    return [
        {"name": p.name, "stem": p.stem, "pdf": p, "dir": root / p.stem, "processed": (root / p.stem / "context.json").is_file()}
        for p in sorted(root.glob("*.pdf"), key=lambda p: p.name.lower())
    ]


def load_result(doc_dir: str | Path) -> tuple[list[dict], list[dict]]:
    """Đọc ``(context.json, layout.json)`` của một văn bản đã xử lý (thiếu file thì trả danh sách rỗng)."""
    doc_dir = Path(doc_dir)

    def _read(name: str) -> list[dict]:
        p = doc_dir / name
        return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else []

    return _read("context.json"), _read("layout.json")
