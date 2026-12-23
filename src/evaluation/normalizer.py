"""Chuẩn hóa đáp án (tiếng Việt + tiếng Anh) cho chấm điểm theo luật, bám mục 4.3, Appendix H và
quy tắc chuẩn hóa N.3.1 của paper (bản không cần LLM).

Số:
- Hỗ trợ "1,234.5" (EN), "1.234,5" và "51,4" (VI), dấu trừ unicode, "(5)" = -5, tiền tệ, "%".
- Hậu tố thang đo: K/M/B, thousand/million/billion, nghìn/ngàn/triệu/tỷ/tỉ -> trả về CẢ phần số gốc
  và hệ số (để áp quy tắc N.3.1: cùng đơn vị thì so phần gốc; một bên đã nhân sẵn thì quy đổi).
- Số viết bằng chữ (EN: zero..ninety-nine, "hundred"; VI: không..mười, "mươi").
- `extract_numbers` trích mọi số trong câu (dùng khi dự đoán là cả câu, vd "The value is 4.2").

Chữ:
- Hạ chữ thường, bỏ "answer:", dấu câu bao quanh, khoảng trắng thừa; ánh xạ tương đương Việt -> Anh
  (có/không, màu sắc, tăng/giảm...).

Usage:
    from src.evaluation.normalizer import parse_number, parse_numeric, normalize_text
    parse_number("1.234,5")       # ParsedNumber(base=1234.5, scale=1.0, percent=False)
    parse_numeric("21K")          # 21000.0
    normalize_text("Màu đỏ")      # "red"
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

VI_TO_EN_CANONICAL: dict[str, str] = {
    "có": "yes", "đúng": "yes", "phải": "yes", "đúng vậy": "yes",
    "không": "no", "sai": "no", "không phải": "no",
    "xanh dương": "blue", "xanh lam": "blue", "màu xanh dương": "blue", "xanh nước biển": "blue",
    "xanh lá": "green", "xanh lục": "green", "màu xanh lá": "green", "xanh lá cây": "green",
    "đỏ": "red", "màu đỏ": "red", "vàng": "yellow", "màu vàng": "yellow",
    "cam": "orange", "màu cam": "orange", "tím": "purple", "màu tím": "purple",
    "xám": "gray", "màu xám": "gray", "ghi": "gray", "đen": "black", "màu đen": "black",
    "trắng": "white", "màu trắng": "white", "nâu": "brown", "màu nâu": "brown", "hồng": "pink", "màu hồng": "pink",
    "tăng": "increase", "tăng lên": "increase", "giảm": "decrease", "giảm xuống": "decrease",
    "grey": "gray", "increasing": "increase", "decreasing": "decrease",
}

_SCALE_WORDS_ANY: list[tuple[str, float]] = [
    (r"(tỷ|tỉ|billions?|bn)", 1e9),
    (r"(triệu|millions?|mn|mil|tr)", 1e6),
    (r"(nghìn|ngàn|thousands?)", 1e3),
]
_SCALE_WORDS_END: list[tuple[str, float]] = [
    (r"b", 1e9),
    (r"m", 1e6),
    (r"k", 1e3),
]
_SCALE_WORDS: list[tuple[str, float]] = [
    (r"(tỷ|tỉ|billions?|bn|b)", 1e9),
    (r"(triệu|millions?|mn|mil|tr|m)", 1e6),
    (r"(nghìn|ngàn|thousands?|k)", 1e3),
]
_CURRENCY_RE = re.compile(r"[$€£¥₫₹]|\b(usd|vnd|vnđ|eur|đồng|dollars?|đ)\b", re.I)
_APPROX_PREFIX_RE = re.compile(
    r"^(?:khoảng|xấp xỉ|tầm|gần|hơn|trên|dưới|about|around|approximately|approx\.?|[~≈])\s*",
    re.I,
)
_UNIT_TAIL_RE = re.compile(
    r"([-+]?\s*[\d.,\s]*\d)\s*"
    r"(?:[\(\[]?\s*[a-zà-ỹđµμ°²³%][a-zà-ỹđµμ°²³%/\.\-_]*(?:\d+(?:\.\d+)?)?\s*[\)\]]?\s*)*$"
)
_NUM_TOKEN_RE = re.compile(r"[-+−–]?\(?\d[\d.,\s]*\d\)?%?|[-+−–]?\(?\d\)?%?")

_EN_UNITS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
    "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
    "seventeen": 17, "eighteen": 18, "nineteen": 19,
}
_EN_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}
_VI_UNITS = {"không": 0, "một": 1, "mốt": 1, "hai": 2, "ba": 3, "bốn": 4, "tư": 4, "năm": 5, "lăm": 5, "sáu": 6, "bảy": 7, "tám": 8, "chín": 9}


@dataclass(frozen=True)
class ParsedNumber:
    """Số đã phân tích.

    Attributes:
        base: Phần số như viết (chưa nhân hệ số thang đo).
        scale: Hệ số thang đo (1, 1e3, 1e6, 1e9).
        percent: Có ký hiệu % không.
    """

    base: float
    scale: float = 1.0
    percent: bool = False

    @property
    def value(self) -> float:
        """Giá trị đã quy đổi thang đo."""
        return self.base * self.scale


def _normalize_separators(token: str) -> str:
    """Chuẩn hóa dấu phân cách hàng nghìn/thập phân về dạng "1234.5".

    Quy tắc: có cả '.' và ',' -> dấu xuất hiện sau cùng là thập phân. Chỉ ',' -> thập phân nếu
    phần sau có 1-2 chữ số hoặc khác 3 chữ số (kiểu VI "51,4"), ngược lại là hàng nghìn ("1,234").
    Chỉ '.' nhiều lần -> hàng nghìn ("1.234.567"); một lần với đúng 3 chữ số sau và phần trước khác 0
    vẫn coi là thập phân (EN phổ biến hơn, vd "1.250" hiếm gặp trong đáp án).

    Args:
        token: Chuỗi số.

    Returns:
        Chuỗi số chuẩn.
    """
    t = token.replace(" ", "")
    if "," in t and "." in t:
        if t.rfind(",") > t.rfind("."):
            t = t.replace(".", "").replace(",", ".")
        else:
            t = t.replace(",", "")
    elif "," in t:
        parts = t.split(",")
        if len(parts) == 2 and len(parts[1]) != 3:
            t = parts[0] + "." + parts[1]
        else:
            t = t.replace(",", "")
    elif t.count(".") > 1:
        t = t.replace(".", "")
    return t


def _words_to_number(text: str) -> float | None:
    """Đổi số viết bằng chữ (EN/VI, 0-999) sang số.

    Args:
        text: Chuỗi (đã hạ chữ thường).

    Returns:
        Số hoặc None.
    """
    words = re.findall(r"[a-zà-ỹđ]+", text)
    if not words:
        return None
    total = 0
    current = 0
    seen = False
    for w in words:
        if w in _EN_UNITS:
            current += _EN_UNITS[w]
        elif w in _EN_TENS:
            current += _EN_TENS[w]
        elif w in ("hundred", "trăm"):
            current = max(current, 1) * 100
        elif w == "mười":
            current += 10
        elif w in ("mươi",):
            current = max(current, 1) * 10
        elif w in _VI_UNITS:
            current += _VI_UNITS[w]
        elif w in ("and", "lẻ", "linh"):
            continue
        else:
            return None
        seen = True
    total += current
    return float(total) if seen else None


def parse_number(text: str | None) -> ParsedNumber | None:
    """Phân tích chuỗi đáp án thành số (toàn chuỗi phải là MỘT số, có thể kèm đơn vị/thang đo).

    Args:
        text: Đáp án.

    Returns:
        ParsedNumber hoặc None nếu không phải số.
    """
    if text is None:
        return None
    s = unicodedata.normalize("NFC", str(text)).strip().lower()
    s = re.sub(r"^(the\s+)?(final\s+)?answer\s*(is)?\s*[:：]?\s*", "", s)
    s = _APPROX_PREFIX_RE.sub("", s)
    s = s.strip(" .;:'\"`*")
    if not s:
        return None
    percent = "%" in s or bool(re.search(r"\b(percent|phần trăm)\b", s))
    s = re.sub(r"%|\bpercent(age)?\b|phần trăm", " ", s)
    s = _CURRENCY_RE.sub(" ", s).strip()
    s = _APPROX_PREFIX_RE.sub("", s)
    s = s.replace("−", "-").replace("–", "-")
    neg = False
    if re.fullmatch(r"\(\s*[\d.,\s]+\)", s):
        neg, s = True, s.strip("() ")
    scale = 1.0
    matched_scale = False
    for pattern, mult in _SCALE_WORDS_ANY:
        m = re.search(rf"(?<=[\d\s])(?:\(?\s*)?{pattern}(?:\.|\b)", s)
        if m:
            tail = s[m.end():].strip(" .)]")
            # Chỉ khớp nếu phần sau là rỗng hoặc chỉ chứa đơn vị (không có số thứ hai)
            if not tail or not re.search(r"(?:^|\s)\d", tail):
                s, scale, matched_scale = s[: m.start()].strip(), mult, True
                break
    if not matched_scale:
        for pattern, mult in _SCALE_WORDS_END:
            m = re.search(rf"(?<=[\d\s]){pattern}\b\.?$", s)
            if m:
                s, scale = s[: m.start()].strip(), mult
                break
    # Bỏ đơn vị dạng chữ/khoa học ở cuối (vd "70 người", "120 km2", "25 µg/m3", "37,5 °C", "50 tấn/ha")
    m = _UNIT_TAIL_RE.fullmatch(s)
    if m:
        num = _normalize_separators(m.group(1).replace(" ", ""))
        try:
            val = float(num)
        except ValueError:
            return None
        return ParsedNumber(-val if neg else val, scale, percent)
    words_val = _words_to_number(s)
    if words_val is not None:
        return ParsedNumber(words_val, scale, percent)
    return None


def parse_numeric(text: str | None) -> float | None:
    """Giá trị số đã quy đổi thang đo (tương thích ngược).

    Args:
        text: Đáp án.

    Returns:
        Số hoặc None.
    """
    p = parse_number(text)
    return p.value if p else None


def extract_numbers(text: str | None) -> list[ParsedNumber]:
    """Trích mọi số xuất hiện trong một câu (kèm hậu tố thang đo / % ngay sau số).

    Args:
        text: Câu bất kỳ.

    Returns:
        Danh sách ParsedNumber theo thứ tự xuất hiện.
    """
    s = unicodedata.normalize("NFC", str(text or "")).lower().replace("−", "-")
    out: list[ParsedNumber] = []
    for m in re.finditer(r"(?<![\w.])([-+]?\(?\d[\d.,]*\d?\)?)\s*(%|percent|phần trăm)?\s*(tỷ|tỉ|billion|bn|b|triệu|million|mn|m|nghìn|ngàn|thousand|k)?(?!\w)", s):
        token = m.group(1).rstrip(".,")
        if not re.search(r"\d", token):
            continue
        p = parse_number(token + (m.group(2) or "") + (" " + m.group(3) if m.group(3) else ""))
        if p is not None:
            out.append(p)
    return out


def strip_accents(text: str) -> str:
    """Bỏ dấu tiếng Việt (đ -> d).

    Args:
        text: Chuỗi.

    Returns:
        Chuỗi không dấu.
    """
    nfkd = unicodedata.normalize("NFKD", text)
    return "".join(c for c in nfkd if not unicodedata.combining(c)).replace("đ", "d").replace("Đ", "D")


def normalize_text(text: str | None, enable_vi_en_mapping: bool = True) -> str:
    """Chuẩn hóa chuỗi để so khớp chính xác.

    Args:
        text: Chuỗi.
        enable_vi_en_mapping: Ánh xạ tương đương Việt -> Anh.

    Returns:
        Chuỗi đã chuẩn hóa.
    """
    s = unicodedata.normalize("NFC", str(text or "")).strip().lower()
    s = re.sub(r"^(the\s+)?(final\s+)?answer\s*(is)?\s*[:：]?\s*", "", s)
    s = re.sub(r"\s*terminate.*$", "", s)
    s = s.replace("“", '"').replace("”", '"').replace("‘", "'").replace("’", "'")
    s = s.strip(" .;:!?\"'`*()[]")
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"^(the|a|an)\s+", "", s)
    if enable_vi_en_mapping and s in VI_TO_EN_CANONICAL:
        return VI_TO_EN_CANONICAL[s]
    return s
