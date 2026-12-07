"""Cắt biểu đồ (figure) từ một file PDF kèm context chữ, trong một lần chạy.

Đầu ra nằm ngang hàng file PDF, trong thư mục cùng tên PDF:

    <thư mục chứa PDF>/<tên_pdf>/
        images/     ảnh từng trang, đánh số 001, 002, ...
        figures/    các figure đã cắt (p001_f01.png, ...)
        vis/        ảnh trang vẽ bbox + nhãn layout để kiểm tra bằng mắt
        layout.json kết quả nhận dạng layout theo từng trang
        context.json metadata từng figure: bbox, caption, đoạn văn trước/sau

Ảnh trang được lưu vào images/ và dùng lại ở các bước sau. Context lấy tối đa ``--context-words`` từ mỗi
phía theo thứ tự đọc, gồm tiêu đề, đoạn văn, tiêu đề bảng, ghi chú; trang hiện tại không đủ thì lấy
tiếp từ trang trước/sau.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.pdf_context import PdfTextLayer, build_context, nearest_caption, page_blocks, reading_order
from src.data.pdf_layout import DocLayoutDetector, PdfPages

COLORS = {"figure": "red", "figure_caption": "orange", "table": "blue", "title": "green"}
TOTAL_STEPS = 5


def log(step: int | None, msg: str) -> None:
    prefix = f"[{step}/{TOTAL_STEPS}]" if step else "     "
    print(f"{prefix} {msg}", flush=True)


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


def run(args: argparse.Namespace) -> None:
    pdf = Path(args.pdf).resolve()
    if not pdf.is_file() or pdf.suffix.lower() != ".pdf":
        sys.exit(f"Không phải file PDF: {pdf}")

    root = pdf.parent / pdf.stem
    dirs = {name: root / name for name in ("images", "figures", "vis")}
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    log(None, f"PDF: {pdf}\n       Output: {root}")

    # 1. Mở PDF, nạp text layer
    log(1, f"Mở PDF và nạp text layer (dpi={args.dpi})...")
    pages = PdfPages(pdf, dpi=args.dpi)
    layer = PdfTextLayer(pdf)
    n_pages = len(pages)
    log(1, f"Xong: {n_pages} trang.")

    def get_image(n: int) -> Image.Image:
        return Image.open(dirs["images"] / f"{n:03d}.png").convert("RGB")

    # 2. Render từng trang, lưu vào images/ và nhận dạng layout
    log(2, f"Nạp DocLayout-YOLO (device={args.device}) và nhận dạng layout từng trang...")
    detector = DocLayoutDetector(args.weights, device=args.device, conf=args.conf)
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
        log(None, f"trang {page_no:03d}: {len(dets)} vùng, {n_fig} figure")
    (root / "layout.json").write_text(json.dumps(layout, ensure_ascii=False, indent=2), encoding="utf-8")
    log(2, "Xong -> images/, layout.json, vis/")

    # 3. Cắt figure (đọc lại ảnh trang từ images/)
    log(3, f"Cắt figure (min_side={args.min_side}, padding={args.padding})...")
    figures = []
    for page_no in range(1, n_pages + 1):
        figs = sorted(
            (d for d in page_dets[page_no] if d.label == "figure" and d.score >= args.min_score),
            key=lambda d: (d.bbox[1], d.bbox[0]),
        )
        if not figs:
            continue
        img = get_image(page_no)
        w, h = img.size
        for idx, fig in enumerate(figs, start=1):
            x1, y1, x2, y2 = fig.bbox
            if min(x2 - x1, y2 - y1) < args.min_side:
                log(None, f"trang {page_no:03d}: bỏ figure {idx} (quá nhỏ {x2 - x1}x{y2 - y1})")
                continue
            box = (max(0, x1 - args.padding), max(0, y1 - args.padding), min(w, x2 + args.padding), min(h, y2 + args.padding))
            fig_path = dirs["figures"] / f"p{page_no:03d}_f{idx:02d}.png"
            img.crop(box).save(fig_path)
            figures.append({"page": page_no, "index": idx, "det": fig, "box": box, "path": fig_path})
            log(None, f"trang {page_no:03d}: figure {idx} -> {fig_path.name}")
    log(3, f"Xong: {len(figures)} figure.")

    # 4. Trích xuất chữ (text layer, trang scan thì OCR); thiếu từ thì lấy sang trang kề
    log(4, f"Trích xuất caption và đoạn văn trước/sau (tối đa {args.context_words} từ mỗi phía, theo thứ tự đọc)...")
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
    for f in figures:
        page_no = f["page"]
        blocks, source = get_blocks(page_no)
        dets = page_dets[page_no]
        cap = nearest_caption(f["det"], [d for d in dets if d.label == "figure_caption"])
        ctx = build_context(f["det"], dets, blocks, args.context_words, get_page=get_page, page_no=page_no)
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
                  f"trước={len(ctx['context_before'].split())} từ, sau={len(ctx['context_after'].split())} từ")
    log(4, "Xong.")

    # 5. Ghi kết quả
    log(5, "Ghi context.json...")
    (root / "context.json").write_text(json.dumps(contexts, ensure_ascii=False, indent=2), encoding="utf-8")
    pages.close()
    log(5, f"Hoàn tất sau {time.time() - t0:.1f}s: {n_pages} trang, {len(figures)} figure -> {root}")


def main() -> None:
    parser = argparse.ArgumentParser(description="PDF -> layout -> figure + context.")
    parser.add_argument("--pdf", required=True, help="Đường dẫn một file PDF.")
    parser.add_argument("--weights", default=None, help="File .pt cục bộ (mặc định tải từ HF Hub).")
    parser.add_argument("--device", default="cpu", help="cpu | cuda:0")
    parser.add_argument("--dpi", type=int, default=200)
    parser.add_argument("--conf", type=float, default=0.25, help="Ngưỡng confidence của detector.")
    parser.add_argument("--min-score", type=float, default=0.3, help="Điểm tối thiểu để giữ figure.")
    parser.add_argument("--min-side", type=int, default=150, help="Bỏ figure có cạnh ngắn hơn (pixel).")
    parser.add_argument("--padding", type=int, default=8)
    parser.add_argument("--context-words", type=int, default=1000, help="Số từ tối đa mỗi phía (trước/sau figure).")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
