"""Tiện ích xử lý chuỗi cho các công cụ biểu đồ: chuẩn hóa nhãn, so khớp mờ và đọc số trên trục.

Các hàm ở đây KHÔNG gọi mô hình nào (không OCR, không SAM), chỉ xử lý văn bản thuần,
nên có thể dùng an toàn ở mọi nơi (công cụ, bộ chấm điểm, kiểm thử).

Điểm đáng chú ý:
- `parse_tick_value` đọc được cả định dạng số kiểu Anh (`1,234.5`) lẫn kiểu Việt (`1.234,5`),
  hậu tố thang đo (`K`, `M`, `B`, `nghìn`, `triệu`, `tỷ`), ký hiệu tiền tệ/phần trăm và dấu trừ Unicode.
- `best_fuzzy_match` dùng rapidfuzz nếu có, nếu không thì lùi về difflib của thư viện chuẩn.

Usage:
    from src.tools.text_utils import parse_tick_value, best_fuzzy_match
    parse_tick_value("1.234,5")          # 1234.5
    parse_tick_value("$2.5K")            # 2500.0
    best_fuzzy_match("Ohio", ["Texas", "Ohio state"])   # (1, 90.0)
"""

from __future__ import annotations

import re
import unicodedata
from difflib import SequenceMatcher

try:  # rapidfuzz nhanh và chính xác hơn; không bắt buộc
    from rapidfuzz import fuzz as _rf_fuzz
except ImportError:  # pragma: no cover - chỉ xảy ra khi thiếu thư viện
    _rf_fuzz = None

# Hậu tố thang đo: (regex, hệ số nhân). Thứ tự quan trọng: tỷ > triệu > nghìn.
_SCALE_SUFFIXES: list[tuple[re.Pattern[str], float]] = [
    (re.compile(r"(tỷ|tỉ|billion|bn|b)$", re.IGNORECASE), 1e9),
    (re.compile(r"(triệu|million|mn|m)$", re.IGNORECASE), 1e6),
    (re.compile(r"(nghìn|ngàn|thousand|k)$", re.IGNORECASE), 1e3),
]

# Ký tự cần bỏ trước khi đọc số (tiền tệ, phần trăm, khoảng trắng đặc biệt).
_STRIP_CHARS = "$€£¥₫%‰ \u00a0\u2009\u202f"

# Các biến thể dấu trừ thường gặp khi OCR.
_MINUS_CHARS = "\u2212\u2013\u2014\u2010\u2011"


def normalize_label(text: str | None) -> str:
    """Chuẩn hóa một nhãn văn bản để so khớp (chữ thường, NFC, gộp khoảng trắng, bỏ dấu câu biên).

    Args:
        text: Chuỗi gốc (có thể None).

    Returns:
        Chuỗi đã chuẩn hóa; chuỗi rỗng nếu đầu vào rỗng/None.
    """
    if not text:
        return ""
    s = unicodedata.normalize("NFC", str(text)).lower().strip()
    s = re.sub(r"\s+", " ", s)
    return s.strip(" .,:;!?\"'`()[]{}")


def strip_accents(text: str) -> str:
    """Bỏ dấu tiếng Việt (và các dấu Latin khác) để so khớp khi OCR đọc thiếu dấu.

    Args:
        text: Chuỗi đầu vào.

    Returns:
        Chuỗi không dấu (đ/Đ được đổi thành d/D).
    """
    s = unicodedata.normalize("NFD", text)
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    return s.replace("đ", "d").replace("Đ", "D")


def fuzzy_score(a: str, b: str) -> float:
    """Tính độ giống nhau mờ (0-100) giữa hai chuỗi sau khi chuẩn hóa.

    Lấy giá trị lớn nhất giữa so khớp toàn chuỗi và so khớp một phần (partial), có xét cả
    bản bỏ dấu để chịu được lỗi OCR mất dấu tiếng Việt. Với chuỗi rất ngắn (<= 3 ký tự),
    chỉ dùng so khớp toàn chuỗi để tránh khớp nhầm (ví dụ "A" khớp mọi chuỗi chứa "a").

    Args:
        a: Chuỗi thứ nhất.
        b: Chuỗi thứ hai.

    Returns:
        Điểm từ 0 đến 100.
    """
    na, nb = normalize_label(a), normalize_label(b)
    if not na or not nb:
        return 0.0
    if na == nb:
        return 100.0
    pairs = [(na, nb), (strip_accents(na), strip_accents(nb))]
    best = 0.0
    short = min(len(na), len(nb)) <= 3
    for x, y in pairs:
        if _rf_fuzz is not None:
            score = _rf_fuzz.ratio(x, y)
            if not short:
                # partial_ratio bị phạt nhẹ để ưu tiên khớp toàn chuỗi khi có nhiều ứng viên.
                score = max(score, 0.95 * _rf_fuzz.partial_ratio(x, y))
        else:
            score = 100.0 * SequenceMatcher(None, x, y).ratio()
            if not short and (x in y or y in x):
                score = max(score, 95.0 * min(len(x), len(y)) / max(len(x), len(y)) + 5.0)
        best = max(best, float(score))
    return best


def best_fuzzy_match(
    query: str,
    candidates: list[str],
    threshold: float = 70.0,
) -> tuple[int | None, float]:
    """Tìm ứng viên giống `query` nhất theo `fuzzy_score`.

    Args:
        query: Chuỗi cần tìm.
        candidates: Danh sách chuỗi ứng viên.
        threshold: Ngưỡng điểm tối thiểu để chấp nhận (0-100).

    Returns:
        Cặp (chỉ số ứng viên tốt nhất hoặc None nếu dưới ngưỡng, điểm tốt nhất).
    """
    best_idx: int | None = None
    best_score = 0.0
    for idx, cand in enumerate(candidates):
        score = fuzzy_score(query, cand)
        if score > best_score:
            best_idx, best_score = idx, score
    if best_score < threshold:
        return None, best_score
    return best_idx, best_score


def compact_label(text: str) -> str:
    """Dạng gọn để so khớp chính xác: chữ thường, bỏ dấu, bỏ khoảng trắng và dấu câu.

    Args:
        text: Chuỗi gốc.

    Returns:
        Chuỗi gọn (vd "Nông - lâm" -> "nonglam").
    """
    return re.sub(r"[\W_]+", "", strip_accents(normalize_label(text)))


def digits_compatible(query: str, text: str) -> bool:
    """Hai nhãn có khớp nhau về các dãy chữ số không.

    Dãy số của `query` phải nằm liền mạch trong dãy số của `text` hoặc ngược lại, nên "NT2" hợp với dòng OCR
    "NT2, -14%" nhưng "Ứng viên 3" không hợp "Ứng viên 1" và "Q1-2025" không hợp "Q1-2024".

    Args:
        query: Nhãn cần tìm.
        text: Nhãn ứng viên (tên mục hoặc dòng OCR).

    Returns:
        True nếu không mâu thuẫn về số.
    """
    a, b = re.findall(r"\d+", query or ""), re.findall(r"\d+", text or "")

    def contains(big: list[str], small: list[str]) -> bool:
        return any(big[i:i + len(small)] == small for i in range(len(big) - len(small) + 1))

    return contains(b, a) or contains(a, b)


def match_legend_label(
    query: str,
    names: list[str],
    min_score: float = 80.0,
    min_gap: float = 10.0,
) -> tuple[int | None, list[tuple[int, float]]]:
    """Chọn tên mục chú giải ứng với `query`: khớp chính xác trước, chỉ nhận sai lệch nhỏ kiểu lỗi OCR.

    0. Trùng nhau khi chỉ bỏ hoa/thường và khoảng trắng (còn ký hiệu): chọn luôn, nên "USDVND" ≠ "USDVND %".
    1. Trùng nhau sau khi bỏ hoa/thường, dấu, khoảng trắng và dấu câu: chọn luôn.
    2. Không có thì xét các tên có `fuzzy_score >= min_score` và không mâu thuẫn về số (`digits_compatible`); chỉ chọn
       khi có đúng một tên đạt, hoặc tên cao nhất hơn tên nhì ít nhất `min_gap` điểm.
    3. Còn lại không chọn: người gọi báo lỗi kèm các tên gần nhất.

    Args:
        query: Tên cần tìm.
        names: Các tên ứng viên.
        min_score: Điểm khớp mờ tối thiểu ở bước 2.
        min_gap: Khoảng cách điểm tối thiểu giữa tên cao nhất và tên nhì.

    Returns:
        (chỉ số tên được chọn hoặc None, danh sách (chỉ số, điểm) sắp theo điểm giảm dần).
    """
    ranked = sorted(((i, fuzzy_score(query, n)) for i, n in enumerate(names)), key=lambda t: -t[1])
    raw = normalize_label(query).replace(" ", "")
    literal = [i for i, n in enumerate(names) if raw and normalize_label(n).replace(" ", "") == raw]
    if len(literal) == 1:
        return literal[0], ranked
    key = compact_label(query)
    exact = [i for i, n in enumerate(names) if key and compact_label(n) == key]
    if len(exact) == 1:
        return exact[0], ranked
    ok = [(i, s) for i, s in ranked if s >= min_score and digits_compatible(query, names[i])]
    if len(ok) == 1 or (len(ok) > 1 and ok[0][1] - ok[1][1] >= min_gap):
        return ok[0][0], ranked
    return None, ranked


def _normalize_number_separators(token: str, lang_hint: str | None = None) -> str:
    """Đưa chuỗi số có dấu phân cách hàng nghìn/thập phân về dạng chuẩn Python (`1234.5`).

    Quy tắc:
    - Có cả `.` và `,`: dấu xuất hiện SAU CÙNG là dấu thập phân (1,234.5 hoặc 1.234,5).
    - Chỉ có `,`: nếu mọi nhóm sau dấu phẩy dài đúng 3 chữ số thì là phân cách nghìn (1,234),
      ngược lại là dấu thập phân kiểu Việt (51,4).
    - Chỉ có `.`: nếu có từ 2 dấu chấm trở lên thì là phân cách nghìn (1.234.567); nếu có
      một dấu chấm và đúng 3 chữ số phía sau thì chỉ coi là phân cách nghìn khi `lang_hint`
      là "vi" (trừ "0.250": phần nguyên 0 thì là số thập phân); ngược lại là dấu thập phân.

    Args:
        token: Chuỗi chỉ gồm chữ số, dấu chấm, dấu phẩy (đã bỏ dấu âm/dương).
        lang_hint: "vi" để ưu tiên quy ước số Việt Nam; None hoặc "en" theo quy ước Anh.

    Returns:
        Chuỗi số chuẩn để `float()` đọc được.
    """
    has_dot, has_comma = "." in token, "," in token
    if has_dot and has_comma:
        if token.rfind(",") > token.rfind("."):
            return token.replace(".", "").replace(",", ".")
        return token.replace(",", "")
    if has_comma:
        groups = token.split(",")
        if all(len(g) == 3 for g in groups[1:]) and groups[0]:
            return token.replace(",", "")
        return token.replace(",", ".", 1).replace(",", "")
    if has_dot:
        groups = token.split(".")
        if len(groups) > 2 and all(len(g) == 3 for g in groups[1:]):
            return token.replace(".", "")
        if len(groups) == 2 and len(groups[1]) == 3 and lang_hint == "vi" and groups[0] != "0":
            return token.replace(".", "")
    return token


def parse_tick_value(text: str | None, lang_hint: str | None = None) -> float | None:
    """Đọc một nhãn số trên trục (hoặc một đáp án ngắn) thành số thực.

    Hỗ trợ: tiền tệ ($, €, ₫...), phần trăm, hậu tố "x"/"lần", hậu tố thang đo (K/M/B, nghìn/triệu/tỷ),
    dấu trừ Unicode, số âm kiểu kế toán `(5)`, định dạng số Anh và Việt.
    Không đọc các chuỗi có chữ cái khác ngoài hậu tố thang đo (ví dụ "Q1", "2016-2017").

    Args:
        text: Chuỗi cần đọc.
        lang_hint: "vi" để ưu tiên quy ước dấu phân cách Việt Nam.

    Returns:
        Giá trị số đã nhân hệ số thang đo, hoặc None nếu không đọc được.
    """
    if text is None:
        return None
    s = unicodedata.normalize("NFKC", str(text)).strip()
    for ch in _MINUS_CHARS:
        s = s.replace(ch, "-")
    negative = False
    if s.startswith("(") and s.endswith(")"):
        negative, s = True, s[1:-1]
    s = s.strip(_STRIP_CHARS).strip()
    s = s.replace(" ", "")
    if not s:
        return None

    # hậu tố "lần" của tỉ số định giá ("9.0x", "-1.5×", "3 lần") không đổi giá trị
    s = re.sub(r"(?<=\d)(?:x|×|lần)$", "", s, flags=re.IGNORECASE)
    multiplier = 1.0
    for pattern, mult in _SCALE_SUFFIXES:
        match = pattern.search(s)
        if match and match.start() > 0 and re.search(r"\d", s[: match.start()]):
            s = s[: match.start()]
            multiplier = mult
            break
    s = s.strip(_STRIP_CHARS)

    match = re.fullmatch(r"([+-]?)(\d[\d.,]*)", s)
    if not match:
        return None
    sign, body = match.groups()
    body = body.rstrip(".,")
    if "%" in str(text) and body.count(".") == 1 and "," not in body:
        lang_hint = None  # "2.500%" là 2,5% (lợi suất ghi kiểu Anh), không phải 2500%
    try:
        value = float(_normalize_number_separators(body, lang_hint))
    except ValueError:
        return None
    if sign == "-" or negative:
        value = -value
    return value * multiplier


def split_numeric_tokens(text: str) -> list[str]:
    """Tách một chuỗi OCR thành các token có thể là số (ví dụ "2016 2017 2018" -> 3 token).

    Args:
        text: Chuỗi OCR có thể chứa nhiều số cách nhau bởi khoảng trắng.

    Returns:
        Danh sách token (giữ nguyên thứ tự), bỏ token rỗng.
    """
    return [tok for tok in re.split(r"\s+", text.strip()) if tok]


def looks_like_year(value: float) -> bool:
    """Kiểm tra một số có giống năm (1800-2100, số nguyên) hay không.

    Args:
        value: Giá trị số.

    Returns:
        True nếu là số nguyên trong khoảng 1800..2100.
    """
    return float(value).is_integer() and 1800 <= value <= 2100
