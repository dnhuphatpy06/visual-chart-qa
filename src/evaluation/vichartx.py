"""Bộ chấm ViChartX (tiếng Việt): dấu phân cách kiểu Việt, nhãn kèm đơn vị (tỷ đồng, điểm %, lần...).

Quy tắc chấm theo ý định câu hỏi (suy ra từ hậu tố `sample_id`, vd `..._co_so_lieu_count`):
- `count`, `extremum_rank` (đếm, đối tượng nào / xếp hạng): phải CHÍNH XÁC. Nhãn số: bằng nhau tuyệt đối
  (sau khi quy đổi đơn vị); nhãn chữ / năm / kỳ / ngày: khớp chuỗi (không phân biệt hoa-thường, dấu tiếng Việt,
  dấu câu, khoảng trắng: nhãn trên biểu đồ có thể không dấu, vd "Vietnam" ≡ "Việt Nam").
- `lookup`, `compare_diff`, `proportion`, `aggregate` (giá trị, chênh lệch, tỉ trọng, tổng hợp): sai số tương
  đối trong ngưỡng `tol` (mặc định 5%) so với đáp án. Nhãn dạng chữ (vd tên đối tượng) vẫn khớp chính xác.
- Khác đơn vị thì QUY VỀ CÙNG MỘT ĐƠN VỊ rồi mới so: thang đo (nghìn tỷ/tỷ/triệu/nghìn/k/m/b), `%` ≡ `điểm %`
  ≡ `điểm phần trăm`, `lần` ≡ `x`, `VND` ≡ `đồng`, phần trăm ↔ tỉ lệ (0,449 ≡ 44,9%; không áp cho câu đòi chính
  xác). Hai đơn vị khác loại (VND vs USD, % vs kg) thì sai; đơn vị lạ ("thí sinh", "năm", "nước") bị bỏ qua;
  dự đoán không ghi đơn vị thì so thẳng số.
- Dự đoán là cả câu: lấy số CUỐI CÙNG (đánh dấu `numeric_extracted`).
- Dấu phân cách: nhãn theo kiểu Việt ("1.234,5", "21.312" = 21312); dự đoán đọc theo cả hai cách khi mơ hồ
  ("1.250" có thể là 1250 hoặc 1,25).

Không chạy model.
"""

import re
import unicodedata
from typing import NamedTuple

from .normalizer import _words_to_number, normalize_text, strip_accents

EXACT_INTENTS = frozenset({"count", "extremum_rank"})
_INTENT_RE = re.compile(r"_(count|compare_diff|lookup|proportion|aggregate|extremum_rank)$")


def question_intent(sample_id):
    """Ý định câu hỏi suy ra từ hậu tố `sample_id`; None nếu không có."""
    m = _INTENT_RE.search(str(sample_id or ""))
    return m.group(1) if m else None


class Quantity(NamedTuple):
    """Đại lượng đã phân tích.

    Attributes:
        bases: Các cách đọc phần số (dấu `.`/`,` có thể mơ hồ), chưa nhân thang đo.
        scale: Hệ số thang đo (1, 1e3, 1e6, 1e9, 1e12).
        unit: Khóa đơn vị chuẩn ("pct", "pp", "vnd"...), "" nếu không có / lạ.
        extra: Không có đơn vị chuẩn nhưng còn chữ lạ sau số ("thí sinh", "cửa hàng", "năm"): không quy đổi được
            nhưng không được đi cùng một đơn vị chuẩn của bên kia.
    """

    bases: tuple
    scale: float
    unit: str
    extra: bool = False

    @property
    def bare(self):
        """Không có thang đo lẫn đơn vị."""
        return self.scale == 1 and not self.unit


_NUM_RE = re.compile(r"(?<![\w.,])([-+]?)(\d[\d.,]*\d|\d)")
_SCALES = [
    (r"nghin\s*ty|ngan\s*ty", 1e12),
    (r"nghin|ngan|thousand", 1e3),
    (r"trieu|million|mn", 1e6),
    (r"ty|ti|billion|bn", 1e9),
    (r"k", 1e3), (r"m", 1e6), (r"b", 1e9),
]
_UNITS = [  # thứ tự quan trọng: dạng dài trước dạng ngắn
    (r"diem\s*phan\s*tram|phan\s*tram\s*diem|diem\s*%|ppt?|percentage\s*points?", "pp"),
    (r"%|phan\s*tram|percent(?:age)?", "pct"),
    (r"diem|points?", "point"),
    (r"lan|x|×|times", "times"),
    (r"usd/ngay|usd/day", "usd/ngay"),
    (r"usd/m2/thang|usd/m2/month", "usd/m2/thang"),
    (r"usd|us\$|\$|do\s*la(?:\s*my)?|dollars?", "usd"),
    (r"vnd|dong|₫|d", "vnd"),
    (r"kg", "kg"), (r"mmol/l", "mmol/l"), (r"mm", "mm"), (r"°\s*[cf]?|do\s*c", "deg"),
]
_SCALE_RES = [(re.compile(p + r"(?![a-z0-9/])"), f) for p, f in _SCALES]
_UNIT_RES = [(re.compile(p + r"(?![a-z0-9])"), u) for p, u in _UNITS]
_COMPAT = {frozenset(("pct", "pp")), frozenset(("pp", "point"))}
_YEAR = re.compile(r"(?:19|20)\d\d")
_POSITION_WORDS = re.compile(r"(?<!\w)(?:đầu|giữa|cuối)(?!\w)")
_END_OF_PERIOD = re.compile(r"(?<!\w)cuối\s+(?=(?:tháng|quý|th|t\s*\d|q\s*\d)(?!\w)|(?:t|q)\d)")
# Mã kỳ kèm năm chép từ nhãn trục: "J-21", "Jan-21", "T1.21", "Q1/2021", "01/21" (số thuần không nhận dấu chấm)
_PERIOD_CODE = re.compile(
    r"(?:(?:[a-z]{1,3}|t\d{1,2}|q[1-4])\s*[-./']\s*|\d{1,2}\s*[-/]\s*)(?P<year>(?:19|20)\d\d|\d\d)", re.I)
_FILLER = re.compile(r"(khoảng|xấp xỉ|tầm|about|around|đáp án|answer|là|is|usd|us\$|\$|vnd|vnđ|₫|[~≈:*()])", re.I)


def _readings(token, strict):
    """Các giá trị có thể của một chuỗi số có dấu `.`/`,`.

    Args:
        token: Chuỗi số không dấu +/-.
        strict: True (nhãn): theo kiểu Việt, một cách đọc duy nhất; False (dự đoán): mơ hồ thì trả cả hai.
    """
    t = token
    try:
        if "," in t and "." in t:
            t = t.replace(".", "").replace(",", ".") if t.rfind(",") > t.rfind(".") else t.replace(",", "")
            return (float(t),)
        for sep, dec in ((",", "."), (".", ",")):
            if sep not in t:
                continue
            parts = t.split(sep)
            if len(parts) > 2:  # 1.234.567 hoặc 1,234,567: hàng nghìn
                return (float("".join(parts)),)
            head, tail = parts
            thousands = float(head + tail) if len(tail) == 3 and head not in ("0", "") and len(head) <= 3 else None
            decimal = float(head + "." + tail)
            if thousands is None:
                return (decimal,)
            if strict:  # nhãn: "21.312" = 21312 nhưng "4,957" = 4,957 (kiểu Việt)
                return (thousands,) if sep == "." else (decimal,)
            return (thousands, decimal)
        return (float(t),)
    except ValueError:
        return ()


def _parse_tail(tail):
    """Tách thang đo và đơn vị ở ngay sau số. Trả (thang đo, đơn vị, phần còn lại)."""
    t = strip_accents(tail.lower()).lstrip()
    scale, unit = 1.0, ""
    for pat, factor in _SCALE_RES:
        m = pat.match(t)
        if m:
            scale, t = factor, t[m.end():].lstrip()
            break
    for pat, key in _UNIT_RES:
        m = pat.match(t)
        if m:
            unit, t = key, t[m.end():].lstrip()
            break
    return scale, unit, t


def _extract(text, strict):
    """Số CUỐI CÙNG trong `text`. Trả (Quantity, toàn chuỗi chỉ là một đại lượng?) hoặc (None, False)."""
    s = unicodedata.normalize("NFKC", str(text or "")).replace("−", "-").replace("–", "-")
    matches = list(_NUM_RE.finditer(s))
    if not matches:
        return None, False
    m = matches[-1]
    bases = tuple((-1 if m.group(1) == "-" else 1) * v for v in _readings(m.group(2), strict))
    if not bases:
        return None, False
    before, tail = s[: m.start()], s[m.end():]
    scale, unit, rest = _parse_tail(tail)
    cur = re.search(r"(usd|us\$|\$|vnd|vnđ|₫)\s*$", before.lower())
    if not unit and cur:
        unit = "usd" if cur.group(1) in ("usd", "us$", "$") else "vnd"
    stray = _FILLER.sub("", before).strip(" .,;")
    # "3. Cơ sở hạ tầng": dấu chấm theo sau là chữ → số thứ tự đầu câu, không phải đại lượng
    whole = (len(matches) == 1 and not stray and not re.search(r"\d", rest) and len(rest.split()) <= 4
             and not re.match(r"[.,;]\s*\S", rest.strip()))
    return Quantity(bases, scale, unit, not unit and bool(re.search(r"[a-z]", rest))), whole


def _close(a, b, tol):
    """So hai số: tol=0 là bằng nhau (cho sai số làm tròn), ngược lại sai số tương đối so với `b`."""
    if tol <= 0:
        return abs(a - b) <= 1e-9 * max(abs(a), abs(b), 1.0)
    if b == 0:
        return abs(a) <= 1e-9
    return abs(a - b) <= tol * abs(b) + 1e-12


def _compatible(a, b):
    """Hai đơn vị chuẩn cùng loại? "usd" ≡ "usd/ngay" (bỏ mẫu số), "%" ≡ "điểm %"."""
    if a == b or frozenset((a, b)) in _COMPAT:
        return True
    return a.split("/")[0] == b.split("/")[0] and ("/" in a) != ("/" in b)


def _numeric_match(p, g, tol, allow_ratio):
    """So hai đại lượng sau khi quy về cùng đơn vị."""
    if p.unit and g.unit and not _compatible(p.unit, g.unit):
        return False
    if (g.extra and p.unit) or (p.extra and g.unit):  # "5 tỷ đồng" ≠ "5 cửa hàng"; "10 người" ≠ "10%"
        return False
    pct_like = {"pct", "pp"}
    for pb in p.bases:
        for gb in g.bases:
            pv, gv = pb * p.scale, gb * g.scale
            pairs = [(pv, gv)]
            if p.bare or g.bare:  # một bên không ghi thang/đơn vị: so thẳng phần số gốc
                pairs.append((pb, gb))
            if allow_ratio:  # phần trăm ↔ tỉ lệ
                if g.unit in pct_like and p.bare:
                    pairs.append((pv * 100, gv))
                if p.unit in pct_like and g.bare:
                    pairs.append((pv / 100, gv))
            if any(_close(a, b, tol) for a, b in pairs):
                return True
    return False


def _canon(text):
    """Dạng chuẩn để so chữ: chữ thường, bỏ dấu tiếng Việt/dấu câu/khoảng trắng, số thứ tự đầu câu ("3. "),
    "Th3"/"Tháng 3" → "t3", "Quý 1" → "q1", bỏ "năm" đứng trước năm bốn chữ số ("Quý 1 năm 2023" ≡ "Quý 1/2023"),
    năm 20xx → 2 số cuối khi đi kèm chữ/số khác ("Q1 2024" ≡ "Q1 24")."""
    s = unicodedata.normalize("NFKC", str(text or "")).lower()
    s = re.sub(r"(?<!\w)(?:ở|tại)(?!\w)", " ", s)  # từ đệm: "Non mall ở Q4.2025" ≡ "Non mall Q4.2025"
    s = re.sub(r"(?<!\w)năm\s+(?=(?:19|20)\d\d(?!\d))", "", s)  # có dấu: không đụng tới "Nam" (Việt Nam 2023)
    s = strip_accents(s).strip()
    s = re.sub(r"^\d+[.)]\s+", "", s)
    s = re.sub(r"\b(?:thang|th|t)\s*(\d{1,2})\b", r"t\1", s)
    s = re.sub(r"\bquy\s*([1-4])\b", r"q\1", s)
    toks = re.findall(r"[^\W_]+", s)
    if len(toks) > 1:
        toks = [t[2:] if re.fullmatch(r"20\d\d", t) else t for t in toks]
    return "".join(toks)


def _variants(text):
    """Cách viết chấp nhận được của một đáp án chữ: nguyên văn, bỏ phần trong ngoặc, hoặc chỉ phần trong ngoặc
    ("Đông Đông Nam (ESE)" ↔ "ESE")."""
    raw = str(text if text is not None else "")
    out = {normalize_text(raw)}
    inner = re.findall(r"\(([^()]+)\)", raw)
    outer = re.sub(r"\s*\([^()]*\)", "", raw).strip()
    if inner and outer:
        out.update(normalize_text(v) for v in (outer, *inner))
    return out


def _text_match(pred, label):
    """So nhãn chữ chính xác (không phân biệt hoa-thường, dấu tiếng Việt, dấu câu, khoảng trắng)."""
    labels = {_canon(v) for v in _variants(label)} - {""}
    # "cuối tháng 10/2024" trả lời cho mốc "Tháng 10/2024"; đáp án có nói đầu/giữa/cuối thì phải khớp đúng từ đó
    if not _POSITION_WORDS.search(unicodedata.normalize("NFC", str(label)).lower()):
        pred = _END_OF_PERIOD.sub("", unicodedata.normalize("NFC", str(pred)).lower())
    return any(_canon(v) in labels for v in _variants(pred))


def _label_quantity(label):
    """Nhãn là MỘT đại lượng (số + thang + đơn vị)? Trả Quantity hoặc None (nhãn chữ / ngày / khoảng)."""
    q, whole = _extract(label, strict=True)
    if q is None or not whole:
        return None
    return q


def score_vi(prediction, label, tol, extract=True, intent=None):
    """Chấm một dự đoán tiếng Việt.

    Args:
        prediction: Dự đoán.
        label: Đáp án đúng.
        tol: Sai số tương đối cho câu hỏi giá trị (bị bỏ qua với `count`/`extremum_rank`).
        extract: Cho phép lấy số cuối trong câu dự đoán dài.
        intent: Ý định câu hỏi (xem `question_intent`); None thì chấm theo `tol`.

    Returns:
        (đúng?, loại so sánh: "numeric" | "numeric_extracted" | "text").
    """
    exact = intent in EXACT_INTENTS
    tol = 0.0 if exact else tol
    lab, pred = str(label if label is not None else "").strip(), str(prediction if prediction is not None else "").strip()
    gq = _label_quantity(lab)
    if gq is None:
        return _text_match(pred, lab), "text"
    if _YEAR.fullmatch(lab):
        tol = 0.0
        code = _PERIOD_CODE.fullmatch(pred.strip(" ."))
        if code:  # hỏi năm nào mà đáp mã kỳ của trục: "J-21" là năm 2021
            year = code.group("year")
            return (year if len(year) == 4 else "20" + year) == lab, "text"
    pq, whole = _extract(pred, strict=False)
    if pq is None:
        words = _words_to_number(normalize_text(pred))
        if words is None:
            return False, "numeric"
        pq, whole = Quantity((words,), 1.0, ""), True
    kind = "numeric" if whole else "numeric_extracted"
    if not whole and not extract:
        return False, "numeric"
    return _numeric_match(pq, gq, tol, allow_ratio=not exact), kind
