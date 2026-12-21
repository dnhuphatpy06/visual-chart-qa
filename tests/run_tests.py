"""Chạy toàn bộ test offline mà không cần pytest (tự tìm hàm `test_*` trong `tests/test_*.py`).

Các test KHÔNG nạp model nào (MLLM / SAM / OCR); chạy được trên máy không có GPU.

Usage:
    python tests/run_tests.py            # chạy tất cả
    python tests/run_tests.py parsing    # chỉ file có chứa "parsing" trong tên
    python -m pytest tests -q            # nếu đã cài pytest
"""

from __future__ import annotations

import importlib
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def main() -> int:
    """Chạy test và in kết quả.

    Returns:
        Mã thoát (0 = tất cả qua).
    """
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    pattern = sys.argv[1] if len(sys.argv) > 1 else ""
    passed = failed = 0
    for path in sorted((ROOT / "tests").glob("test_*.py")):
        if pattern not in path.stem:
            continue
        mod = importlib.import_module(f"tests.{path.stem}")
        for name in sorted(n for n in dir(mod) if n.startswith("test_")):
            try:
                getattr(mod, name)()
                passed += 1
                print(f"PASS {path.stem}::{name}")
            except Exception:  # noqa: BLE001
                failed += 1
                print(f"FAIL {path.stem}::{name}\n{traceback.format_exc()}")
    print(f"\n{passed} passed, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
