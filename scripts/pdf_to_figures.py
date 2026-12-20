"""Cắt biểu đồ (figure) từ một file PDF kèm context chữ, trong một lần chạy.

Đầu ra nằm ngang hàng file PDF, trong thư mục cùng tên PDF (images/, figures/, vis/, layout.json,
context.json); chi tiết xem ``src/data/pdf_pipeline.py``. Giao diện tương ứng: ``app/vichart_ui.py``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.pdf_pipeline import TOTAL_STEPS, process_pdf


def log(step: int | None, msg: str, _frac: float | None = None) -> None:
    prefix = f"[{step}/{TOTAL_STEPS}]" if step else "     "
    print(f"{prefix} {msg}", flush=True)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")  # console Windows mặc định cp1252 không in được tiếng Việt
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
    a = parser.parse_args()
    try:
        process_pdf(
            a.pdf, weights=a.weights, device=a.device, dpi=a.dpi, conf=a.conf, min_score=a.min_score,
            min_side=a.min_side, padding=a.padding, context_words=a.context_words, progress=log,
        )
    except ValueError as exc:
        sys.exit(str(exc))


if __name__ == "__main__":
    main()
