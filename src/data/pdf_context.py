"""Lấy context chữ (caption, đoạn văn trước/sau) quanh mỗi figure trên trang PDF.

Nguồn chữ: ưu tiên text layer của PDF (PyMuPDF); trang không có chữ (bản scan)
thì OCR Tesseract (vie+eng) trên các vùng văn bản do layout detector tìm ra.

"Trước/sau" được hiểu theo **thứ tự đọc** của trang (xem ``reading_order``), không
phải theo tọa độ y thuần túy, nên đúng cả với bố cục nhiều cột. Nếu trang
hiện tại không đủ số từ thì lấy tiếp từ trang kề. Module chỉ dùng
duck-typing cho detection (có ``label``, ``bbox``) nên không phụ thuộc ``pdf_layout``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

BBox = tuple[int, int, int, int]

# Vùng văn bản được dùng làm context: nội dung, tiêu đề, tiêu đề bảng, ghi chú (footnote)...
CONTEXT_LABELS = {"plain text", "title", "table_caption", "table_footnote"}
OCR_LABELS = CONTEXT_LABELS | {"figure_caption", "formula_caption"}
SKIP_ORDER_LABELS = {"abandon"}  # header/footer/số trang: không nằm trong dòng đọc
MIN_TEXT_CHARS = 30  # dưới ngưỡng này coi trang là không có text layer
GAP_X, GAP_Y = 10, 1  # khoảng trống tối thiểu (pixel) để cắt cột / cắt hàng
CAPTION_RE = re.compile(r"^\s*(Hình|Biểu đồ|Sơ đồ|Đồ thị|Figure|Fig\.|Chart)\s*\d+", re.IGNORECASE)
SENTENCE_END_RE = re.compile(r"[.!?…]+[\"”’)\]]*\s+")


@dataclass
class TextBlock:
    """Một khối chữ trên trang, tọa độ pixel theo ảnh trang đã render."""

    text: str
    bbox: BBox


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


# --------------------------------------------------------------------------- #
# Thứ tự đọc (XY-cut)
# --------------------------------------------------------------------------- #
def _split(items: list, axis: int, min_gap: int) -> list[list] | None:
    """Chia ``items`` thành các nhóm theo khoảng trống trên trục ``axis`` (0=x, 1=y).

    Trả ``None`` nếu không có khoảng trống nào đủ rộng. Nhóm trả về theo thứ tự tăng dần.
    """
    ordered = sorted(items, key=lambda it: it[0][axis])
    groups, cur, reach = [], [ordered[0]], ordered[0][0][axis + 2]
    for it in ordered[1:]:
        if it[0][axis] - reach >= min_gap:
            groups.append(cur)
            cur = []
        cur.append(it)
        reach = max(reach, it[0][axis + 2])
    groups.append(cur)
    return groups if len(groups) > 1 else None


def _has_columns(items: list) -> bool:
    return _split(items, 0, GAP_X) is not None


def _xy_cut(items: list) -> list:
    """Sắp ``items`` ((bbox, payload)) theo thứ tự đọc bằng XY-cut đệ quy.

    Thử cắt **cột trước** (trái -> phải, đọc hết cột này mới sang cột kia). Nếu có phần
    tử vắt ngang các cột (tiêu đề, figure rộng) thì cắt **hàng** (trên -> dưới), nhưng
    các hàng nằm trong cùng một vùng nhiều cột được gộp lại để đọc theo cột, tránh việc
    xen kẽ đoạn của cột trái với cột phải. Không cắt được nữa thì sắp theo (y, x).
    """
    if len(items) <= 1:
        return list(items)
    groups = _split(items, 0, GAP_X)
    if groups is not None:
        return [it for g in groups for it in _xy_cut(g)]
    rows = _split(items, 1, GAP_Y)
    if rows is None:
        return sorted(items, key=lambda it: (it[0][1], it[0][0]))
    bands, cur = [], rows[0]
    for row in rows[1:]:
        if _has_columns(cur) and _has_columns(cur + row):
            cur = cur + row  # cùng một vùng nhiều cột
        else:
            bands.append(cur)
            cur = row
    bands.append(cur)
    return [it for band in bands for it in _xy_cut(band)]


def reading_order(dets: list) -> list:
    """Các detection của một trang theo thứ tự đọc (bỏ ``abandon``: header/footer)."""
    items = [(tuple(d.bbox), d) for d in dets if d.label not in SKIP_ORDER_LABELS]
    return [d for _bb, d in _xy_cut(items)]


# --------------------------------------------------------------------------- #
# Nguồn chữ
# --------------------------------------------------------------------------- #
class PdfTextLayer:
    """Đọc text layer của cả PDF một lần; tọa độ được quy về pixel của ảnh trang bất kỳ."""

    def __init__(self, pdf_path: str | Path) -> None:
        import fitz  # PyMuPDF

        self.pages: dict[int, tuple[float, list[tuple[float, float, float, float, str]]]] = {}
        with fitz.open(str(pdf_path)) as doc:
            for i, page in enumerate(doc, start=1):
                blocks = [
                    (x0, y0, x1, y1, _clean(text))
                    for x0, y0, x1, y1, text, _no, kind in page.get_text("blocks")
                    if kind == 0 and _clean(text)
                ]
                self.pages[i] = (page.rect.width, blocks)

    def blocks(self, page_no: int, image_width: int) -> list[TextBlock]:
        """Khối chữ của trang, nhân tỉ lệ ``image_width / bề rộng trang (pt)`` để khớp ảnh."""
        if page_no not in self.pages:
            return []
        width_pt, raw = self.pages[page_no]
        s = image_width / width_pt
        blocks = [TextBlock(t, (int(x0 * s), int(y0 * s), int(x1 * s), int(y1 * s))) for x0, y0, x1, y1, t in raw]
        if sum(len(b.text) for b in blocks) < MIN_TEXT_CHARS:
            return []  # trang scan: để nhánh OCR xử lý
        return blocks


def blocks_from_ocr(page_img: Image.Image, dets, lang: str = "vie+eng") -> list[TextBlock]:
    """OCR từng vùng văn bản đã phát hiện; mỗi vùng là một khối chữ."""
    import pytesseract

    blocks: list[TextBlock] = []
    for d in dets:
        if d.label not in OCR_LABELS:
            continue
        text = _clean(pytesseract.image_to_string(page_img.crop(d.bbox), lang=lang))
        if text:
            blocks.append(TextBlock(text, tuple(d.bbox)))
    return blocks


def page_blocks(
    page_no: int, page_img: Image.Image, dets: list, layer: PdfTextLayer | None
) -> tuple[list[TextBlock], str]:
    """Khối chữ của trang và nguồn của nó: ``"text_layer"`` hoặc ``"ocr"`` (rỗng nếu OCR lỗi)."""
    if layer is not None:
        blocks = layer.blocks(page_no, page_img.width)
        if blocks:
            return blocks, "text_layer"
    try:
        return blocks_from_ocr(page_img, dets), "ocr"
    except Exception as exc:  # thiếu Tesseract binary, v.v.
        print(f"[cảnh báo] OCR trang {page_no} lỗi: {exc}")
        return [], "ocr"


# --------------------------------------------------------------------------- #
# Context quanh figure
# --------------------------------------------------------------------------- #
def _center_in(inner: BBox, outer: BBox) -> bool:
    cx, cy = (inner[0] + inner[2]) / 2, (inner[1] + inner[3]) / 2
    return outer[0] <= cx <= outer[2] and outer[1] <= cy <= outer[3]


def text_in_region(blocks: list[TextBlock], region: BBox) -> str:
    """Ghép chữ của các khối có tâm nằm trong ``region``, theo thứ tự đọc."""
    inside = [(tuple(b.bbox), b) for b in blocks if _center_in(b.bbox, region)]
    return " ".join(b.text for _bb, b in _xy_cut(inside))


def _h_overlap(a: BBox, b: BBox) -> int:
    return min(a[2], b[2]) - max(a[0], b[0])


def nearest_caption(fig, captions: list):
    """Vùng ``figure_caption`` gần nhất nằm ngay dưới/trên figure và chồng lấn theo chiều ngang."""
    best, best_gap = None, float("inf")
    fy1, fy2 = fig.bbox[1], fig.bbox[3]
    for cap in captions:
        if _h_overlap(fig.bbox, cap.bbox) <= 0:
            continue
        gap = min(abs(cap.bbox[1] - fy2), abs(fy1 - cap.bbox[3]))
        if gap < best_gap:
            best, best_gap = cap, gap
    return best


def trim_words(text: str, max_words: int, keep_end: bool) -> str:
    """Giới hạn ``max_words`` từ (tách theo khoảng trắng), ưu tiên cắt ở ranh giới câu.

    ``keep_end=True`` giữ phần cuối (đoạn *trước* figure, sát figure nhất),
    ``False`` giữ phần đầu (đoạn *sau* figure). Chỉ cắt về ranh giới câu khi phần
    còn lại vẫn đủ ít nhất nửa ``max_words``.
    """
    words = text.split()
    if len(words) <= max_words:
        return text.strip()
    half = max_words // 2
    if keep_end:
        s = " ".join(words[-max_words:])
        m = SENTENCE_END_RE.search(s)  # bỏ nửa câu bị cắt dở ở đầu
        if m and len(s[m.end():].split()) >= half:
            s = s[m.end():]
    else:
        s = " ".join(words[:max_words])
        ends = list(SENTENCE_END_RE.finditer(s + " "))  # bỏ nửa câu bị cắt dở ở cuối
        if ends and len(s[: ends[-1].end()].split()) >= half:
            s = s[: ends[-1].end()]
    return s.strip()


def _is_context(label: str) -> bool:
    return label in CONTEXT_LABELS or "footnote" in label or label.endswith("_note")


def _gather(seq: list, blocks: list[TextBlock], skip: set[int], budget: int) -> tuple[list[str], int]:
    """Đi dọc ``seq`` (đã theo hướng đọc ra xa figure), gom chữ tới khi đủ ``budget`` từ.

    Trả (danh sách đoạn chữ theo đúng thứ tự duyệt, tổng số từ). Bỏ qua figure và caption
    của mọi figure, chỉ lấy tiêu đề, đoạn văn, tiêu đề bảng và ghi chú.
    """
    texts, total = [], 0
    for d in seq:
        if id(d) in skip or not _is_context(d.label):
            continue
        text = text_in_region(blocks, d.bbox)
        if not text:
            continue
        texts.append(text)
        total += len(text.split())
        if total >= budget:
            break
    return texts, total


def _gather_pages(first: list, blocks: list[TextBlock], skip: set[int], max_words: int,
                  get_page, page_no: int | None, step: int, max_hops: int) -> list[str]:
    """Gom chữ từ trang hiện tại; chưa đủ ``max_words`` thì sang trang kề (``step`` = -1 trước, +1 sau).

    ``first`` là các detection của trang hiện tại, đã theo hướng đọc ra xa figure. Với trang kề,
    hướng đọc là từ cuối trang lên (trang trước) hoặc từ đầu trang xuống (trang sau).
    """
    texts, total = _gather(first, blocks, skip, max_words)
    hop = 1
    while total < max_words and get_page is not None and page_no is not None and hop <= max_hops:
        page = get_page(page_no + step * hop)
        if page is None:  # hết tài liệu
            break
        dets, page_blks = page
        seq = reading_order(dets)
        more, w = _gather(seq[::-1] if step < 0 else seq, page_blks, set(), max_words - total)
        texts += more
        total += w
        hop += 1
    return texts


def build_context(
    fig,
    dets: list,
    blocks: list[TextBlock],
    max_words: int = 150,
    get_page=None,
    page_no: int | None = None,
    max_hops: int = 3,
) -> dict:
    """Trả ``{caption, context_before, context_after}`` cho một figure.

    ``context_before``/``context_after`` là các đoạn chữ (tiêu đề, đoạn văn, tiêu đề bảng, ghi
    chú) liền trước/sau figure **theo thứ tự đọc**, mỗi phía tối đa ``max_words`` từ. Nếu trang
    hiện tại không đủ, lấy tiếp từ trang trước/sau (tối đa ``max_hops`` trang) qua
    ``get_page(số_trang) -> (dets, blocks) | None``. ``fig`` và các phần tử ``dets`` cần có
    ``label`` và ``bbox`` (pixel ảnh trang).
    """
    skip: set[int] = set()
    caption = ""
    cap_det = nearest_caption(fig, [d for d in dets if d.label == "figure_caption"])
    if cap_det is not None:
        caption = text_in_region(blocks, cap_det.bbox)
        skip.add(id(cap_det))
    if not caption:  # dự phòng: khối chữ có dạng "Hình N ..." gần figure
        near = [b for b in blocks if CAPTION_RE.match(b.text) and _h_overlap(fig.bbox, b.bbox) > 0]
        if near:
            fy1, fy2 = fig.bbox[1], fig.bbox[3]
            caption = min(near, key=lambda b: min(abs(b.bbox[1] - fy2), abs(b.bbox[3] - fy1))).text

    order = reading_order(dets)
    idx = next((i for i, d in enumerate(order) if d is fig), None)
    if idx is None:
        return {"caption": caption, "context_before": "", "context_after": ""}

    before = _gather_pages(order[:idx][::-1], blocks, skip, max_words, get_page, page_no, -1, max_hops)[::-1]
    after = _gather_pages(order[idx + 1:], blocks, skip, max_words, get_page, page_no, +1, max_hops)
    return {
        "caption": caption,
        "context_before": trim_words(" ".join(before), max_words, keep_end=True),
        "context_after": trim_words(" ".join(after), max_words, keep_end=False),
    }
