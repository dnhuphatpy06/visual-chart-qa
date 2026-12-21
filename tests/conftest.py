"""Cấu hình pytest: thêm gốc project vào sys.path để `import src...` và `import tests...` hoạt động.

Usage:
    python -m pytest tests -q
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
