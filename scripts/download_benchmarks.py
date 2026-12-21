"""Tải hai benchmark dùng trong bài báo ChartAgent: ChartBench và ChartX (chỉ phần test).

Chỉ dùng thư viện chuẩn của Python (tqdm là tùy chọn để hiện thanh tiến trình).

Cấu trúc sau khi chạy:
    data/ChartBench/test.jsonl
    data/ChartBench/data/test/...            (giải nén từ data/test.zip)
    data/ChartX/ChartX_annotation_test.json
    data/ChartX/...                          (giải nén từ ChartX_png.zip)

Usage:
    python scripts/download_benchmarks.py
    python scripts/download_benchmarks.py --only chartx --out data
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

HF = "https://huggingface.co/datasets/{repo}/resolve/main/{path}"

# (repo, file trong repo, đường dẫn đích tương đối trong thư mục bộ dữ liệu, có giải nén không)
BENCHMARKS: dict[str, dict] = {
    "chartbench": {
        "dir": "ChartBench",
        "repo": "SincereX/ChartBench",
        "files": [
            ("test.jsonl", "test.jsonl", False),
            ("data/test.zip", "data/test.zip", True),
        ],
    },
    "chartx": {
        "dir": "ChartX",
        "repo": "U4R/ChartX",
        "files": [
            ("ChartX_annotation_test.json", "ChartX_annotation_test.json", False),
            ("ChartX_png.zip", "ChartX_png.zip", True),
        ],
    },
}


def _progress(total: int, desc: str):
    """Tạo thanh tiến trình tqdm nếu có, ngược lại trả về đối tượng giả.

    Args:
        total: Tổng số byte.
        desc: Mô tả.

    Returns:
        Đối tượng có update()/close().
    """
    try:
        from tqdm import tqdm

        return tqdm(total=total, unit="B", unit_scale=True, desc=desc)
    except ImportError:
        return None


def download(url: str, dest: Path, token: str | None = None) -> None:
    """Tải file về `dest` (ghi ra file .part rồi đổi tên để không để lại file dở)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    headers = {"User-Agent": "visual-chart-qa-downloader"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req) as resp, open(part, "wb") as fout:
        total = int(resp.headers.get("Content-Length") or 0)
        bar = _progress(total, dest.name)
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            fout.write(chunk)
            if bar:
                bar.update(len(chunk))
        if bar:
            bar.close()
    os.replace(part, dest)


def safe_extract(zip_path: Path, target: Path) -> None:
    """Giải nén zip, chặn đường dẫn thoát khỏi thư mục đích (zip-slip)."""
    target.mkdir(parents=True, exist_ok=True)
    root = target.resolve()
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.infolist():
            out = (target / member.filename).resolve()
            if root != out and root not in out.parents:
                raise RuntimeError(f"Đường dẫn không an toàn trong zip: {member.filename}")
        zf.extractall(target)


def verify_chartbench(base: Path) -> None:
    """Kiểm tra ảnh đầu tiên trong test.jsonl có tồn tại (đường dẫn trong file là ./data/test/...)."""
    jsonl = base / "test.jsonl"
    with open(jsonl, encoding="utf-8") as f:
        first = json.loads(f.readline())
    n = sum(1 for _ in open(jsonl, encoding="utf-8"))
    img = base / first["image"]
    ok = img.exists()
    print(f"  [ChartBench] {n} dòng câu hỏi; ảnh mẫu {'OK' if ok else 'KHÔNG THẤY'}: {img}")
    if not ok:
        print("  Cảnh báo: cấu trúc thư mục sau giải nén khác dự kiến, hãy kiểm tra thư mục data/.")


def verify_chartx(base: Path) -> None:
    """Kiểm tra nhanh ChartX sau giải nén (đọc annotation, tìm thử một ảnh).

    Args:
        base: Thư mục data/ChartX.
    """
    ann = base / "ChartX_annotation_test.json"
    data = json.loads(ann.read_text(encoding="utf-8"))
    rel = data[0]["img"].lstrip("./")
    candidates = [base / rel, *base.glob(f"**/{Path(rel).name}")]
    found = next((c for c in candidates if c.exists()), None)
    print(f"  [ChartX] {len(data)} mẫu; ảnh mẫu {'OK: ' + str(found) if found else 'KHÔNG THẤY: ' + rel}")
    if not found:
        print("  Cảnh báo: không tìm thấy ảnh, hãy kiểm tra cấu trúc sau giải nén.")


def main() -> None:
    """Điểm vào: tải và giải nén các benchmark được chọn."""
    if hasattr(sys.stdout, "reconfigure"):  # tránh lỗi in tiếng Việt trên console Windows
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Tải ChartBench và ChartX (phần test).")
    parser.add_argument("--out", default="data", help="Thư mục gốc chứa dữ liệu (mặc định: data).")
    parser.add_argument("--only", choices=["chartbench", "chartx"], help="Chỉ tải một bộ.")
    parser.add_argument("--keep-zip", action="store_true", help="Giữ lại file .zip sau khi giải nén.")
    parser.add_argument("--force", action="store_true", help="Tải lại dù file đã tồn tại.")
    args = parser.parse_args()

    token = os.getenv("HF_TOKEN")
    out_root = Path(args.out)
    names = [args.only] if args.only else list(BENCHMARKS)

    for name in names:
        spec = BENCHMARKS[name]
        base = out_root / spec["dir"]
        print(f"== {name} -> {base}")
        for repo_path, rel_dest, extract in spec["files"]:
            dest = base / rel_dest
            marker = base / f".extracted_{dest.name}"

            if extract and marker.exists() and not args.force:
                print(f"  Bỏ qua (đã tải và giải nén): {dest.name}")
                continue
            if dest.exists() and not args.force:
                print(f"  Bỏ qua tải (đã có): {dest}")
            else:
                url = HF.format(repo=spec["repo"], path=repo_path)
                print(f"  Tải {url}")
                download(url, dest, token)

            if extract:
                print(f"  Giải nén {dest.name} ...")
                # ChartBench: test.jsonl trỏ tới ./data/test/..., nên giải nén vào thư mục chứa zip.
                safe_extract(dest, dest.parent if name == "chartbench" else base)
                marker.touch()
                if not args.keep_zip:
                    dest.unlink(missing_ok=True)

        (verify_chartbench if name == "chartbench" else verify_chartx)(base)

    print("Hoàn tất.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
