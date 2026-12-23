"""ViChartX uses Vietnamese separators and labels with embedded units."""
import re
import unicodedata
from typing import NamedTuple

from .normalizer import strip_accents


class Quantity(NamedTuple):
    number: float
    scale: float
    unit: str


_SCALES = {"nghin ty": 1e12, "nghin ti": 1e12, "ngan ty": 1e12, "trillion": 1e12,
           "ty": 1e9, "ti": 1e9, "billion": 1e9, "bn": 1e9, "b": 1e9,
           "trieu": 1e6, "million": 1e6, "m": 1e6,
           "nghin": 1e3, "ngan": 1e3, "thousand": 1e3, "k": 1e3}
_UNITS = {
    "%": ["phan tram", "percent", "percentage"],
    "pp": ["diem %", "diem%", "diem phan tram", "percentage point", "percentage points", "ppt"],
    "diem": ["point", "points"], "lan": ["x", "×", "times"],
    "vnd": ["dong", "₫", "d", "vnd", "vnđ"], "usd": ["$", "us$", "do la my"],
    "usd/ngay": ["usd/day"], "usd/m2/thang": ["usd/m2/month"],
    "thi sinh": [], "bai thi": [], "luot nguoi": [], "cua hang": [],
    "kg": [], "mmol/l": [], "mm": [], "°": ["do"],
}
_ALIASES = {alias: key for key, names in _UNITS.items() for alias in [key, *names]}
_NUMBER = re.compile(r"([+-]?\s*\d+(?:[.,]\d+)*)(.*)")


def parse_vi(text):
    s = strip_accents(unicodedata.normalize("NFKC", str(text if text is not None else "")).lower()).replace("đ", "d")
    s = " ".join(s.replace("−", "-").replace("–", "-").split()).strip(" .;:*")
    s = re.sub(r"\s*/\s*", "/", s)
    s = re.sub(r"^(?:khoang|xap xi|~|≈)\s*", "", s)
    prefix = re.match(r"^(usd|vnd|\$|₫)\s*", s)
    if prefix:
        s = s[prefix.end():]
    match = _NUMBER.fullmatch(s)
    if not match:
        return None
    num, tail = match.groups()
    num = num.replace(" ", "")
    tail = tail.strip()
    scale = 1
    for word, factor in _SCALES.items():
        if tail == word or tail.startswith(word + " "):
            tail, scale = tail[len(word):].strip(), factor
            break
    if prefix:
        if tail:
            return None
        tail = prefix[1]
    if tail and tail not in _ALIASES:
        return None
    if "," in num and "." in num:
        group, decimal = (".", ",") if num.rfind(",") > num.rfind(".") else (",", ".")
        num = num.replace(group, "").replace(decimal, ".")
    elif re.fullmatch(r"[+-]?[1-9]\d{0,2}(?:\.\d{3})+", num):
        num = num.replace(".", "")
    elif re.fullmatch(r"[+-]?\d{1,3}(?:,\d{3}){2,}", num):
        num = num.replace(",", "")
    else:
        num = num.replace(",", ".")
    try:
        return Quantity(float(num), scale, _ALIASES.get(tail, ""))
    except ValueError:
        return None


def score_vi(prediction, label, tol, extract):
    """Return None for categorical labels so the caller uses text matching."""
    gt = parse_vi(label)
    if gt is None or re.fullmatch(r"(?:19|20)\d\d|0\d", str(label).strip()):
        return None
    pred = parse_vi(prediction)
    kind = "numeric"
    if pred is None and extract:
        matches = list(re.finditer(r"(?<![\w/.,])(?:USD|VND|\$)?\s*[+−–-]?\d+(?:[.,]\d+)*", prediction or "", re.I))
        if matches:
            pred = parse_vi(prediction[matches[-1].start():])
            kind = "numeric_extracted"
    if pred is None or (pred.unit and gt.unit and pred.unit != gt.unit):
        return False, kind
    a, b = pred.number * pred.scale, gt.number * gt.scale
    candidates = [a]
    if (not pred.unit and pred.scale == 1) or (not gt.unit and gt.scale == 1):
        candidates.append(pred.number * gt.scale)
    if gt.unit == "%" and not pred.unit:
        candidates.append(a * 100)
    if pred.unit == "%" and not gt.unit:
        candidates.append(a / 100)
    return any(abs(x - b) <= tol * (abs(b) or 1) for x in candidates), kind
