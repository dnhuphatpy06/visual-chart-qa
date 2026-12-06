"""Chuẩn hóa câu trả lời tiếng Việt và tiếng Anh theo Mục 4.3 và Phụ lục H của ChartAgent."""

from __future__ import annotations

import re

# Ánh xạ tương đương Việt -> Anh cho các nhãn phổ biến xuất hiện trong ChartQA-VietnameseTranslate
VI_TO_EN_CANONICAL: dict[str, str] = {
    "có": "yes",
    "đúng": "yes",
    "phải": "yes",
    "không": "no",
    "sai": "no",
    "xanh dương": "blue",
    "xanh lam": "blue",
    "màu xanh dương": "blue",
    "xanh lá": "green",
    "xanh lục": "green",
    "màu xanh lá": "green",
    "đỏ": "red",
    "màu đỏ": "red",
    "vàng": "yellow",
    "màu vàng": "yellow",
    "cam": "orange",
    "màu cam": "orange",
    "tím": "purple",
    "màu tím": "purple",
    "xám": "gray",
    "màu xám": "gray",
    "đen": "black",
    "màu đen": "black",
    "trắng": "white",
    "màu trắng": "white",
    "nâu": "brown",
    "hồng": "pink",
}

SCALE_SUFFIXES: list[tuple[str, float]] = [
    (r"\s*(tỷ|tỉ|billion|bn|b)\b", 1e9),
    (r"\s*(triệu|million|mn|m)\b", 1e6),
    (r"\s*(nghìn|ngàn|thousand|k)\b", 1e3),
]


def parse_numeric(text: str) -> float | None:
    """Thử trích xuất giá trị số đã quy đổi thang đo (K/M/B/nghìn/triệu/tỷ)."""
    cleaned = text.strip().lower()
    cleaned = re.sub(r"^answer\s*:\s*", "", cleaned)
    cleaned = cleaned.replace("$", "").replace("%", "").replace("€", "").replace("₫", "").strip()

    multiplier = 1.0
    for pattern, mult in SCALE_SUFFIXES:
        if re.search(pattern, cleaned):
            cleaned = re.sub(pattern, "", cleaned).strip()
            multiplier = mult
            break

    # Xóa dấu phẩy ngăn cách hàng nghìn kiểu 1,250.5
    cleaned = re.sub(r"(?<=\d),(?=\d{3}\b)", "", cleaned)
    match = re.fullmatch(r"[-+]?\d+(?:\.\d+)?", cleaned)
    if not match:
        return None
    return float(match.group(0)) * multiplier


def normalize_text(text: str, enable_vi_en_mapping: bool = True) -> str:
    """Chuẩn hóa chuỗi để so khớp chính xác, có ánh xạ tương đương nhãn Việt–Anh."""
    s = (text or "").strip().lower()
    s = re.sub(r"^answer\s*:\s*", "", s)
    s = re.sub(r"\s*terminate.*$", "", s)
    s = s.strip(" .\"'`")
    s = re.sub(r"\s+", " ", s)
    if enable_vi_en_mapping and s in VI_TO_EN_CANONICAL:
        return VI_TO_EN_CANONICAL[s]
    return s
