"""Cache metadata biểu đồ theo ảnh (lượt trích N.1.3 của orchestrator), ghi ra đĩa dạng JSONL.

Vì sao cần: một ảnh ViChartX có nhiều câu hỏi, nhưng metadata (loại biểu đồ, chú giải, trục, annotation_type) chỉ phụ
thuộc ẢNH, không phụ thuộc câu hỏi. Trích lại cho mỗi câu tốn một lượt gọi MLLM có ảnh (~60–100 s trên T4). Cache này
chỉ giữ kết quả trích metadata (và kết quả hỏi lại trục nếu bật); phân loại câu hỏi, trả lời trực tiếp và các bước ReAct
KHÔNG được cache.

Khóa = sha1(namespace | dấu vân tay nội dung ảnh). `namespace` băm từ mô tả model, ngôn ngữ, prompt metadata và các cờ
metadata (xem `metadata_namespace`), nên đổi model/prompt/cấu hình thì tự trượt cache, không lẫn kết quả cũ.

File JSONL mỗi dòng một mục; ghi nối sau mỗi lần trích nên phiên Kaggle bị ngắt vẫn giữ được phần đã làm. Mang file này
theo dataset kết quả để dùng lại ở phiên sau.

Usage:
    from src.agent.metadata_cache import MetadataCache, metadata_namespace
    cache = MetadataCache("/kaggle/working/cache/metadata.jsonl", metadata_namespace({"model": "qwen"}))
    entry = cache.get(img)                      # None nếu chưa có
    cache.put(img, {"metadata": {...}, "stage": {...}, "calls": [...], "sample_id": "x", "latency_sec": 80.0})
    print(cache.stats)
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

from PIL import Image

from src.tools.image_utils import image_fingerprint


def metadata_namespace(parts: dict[str, Any]) -> str:
    """Băm các yếu tố quyết định kết quả trích metadata thành một chuỗi ngắn.

    Args:
        parts: Dict ghi được JSON (mô tả model, lang, prompt, cờ metadata...).

    Returns:
        Chuỗi sha1 16 ký tự.
    """
    text = json.dumps(parts, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


class MetadataCache:
    """Cache metadata theo ảnh, trong RAM và (tùy chọn) trên đĩa.

    Attributes:
        path: File JSONL (None = chỉ trong RAM).
        namespace: Chuỗi băm cấu hình (xem `metadata_namespace`).
        stats: hits / misses / stores / loaded / saved_sec (tổng thời gian trích của các lần hit).
    """

    def __init__(self, path: str | Path | None, namespace: str):
        """Khởi tạo và nạp các mục cùng namespace từ file (nếu có).

        Args:
            path: File JSONL.
            namespace: Chuỗi băm cấu hình.
        """
        self.path = Path(path) if path else None
        self.namespace = namespace
        self._data: dict[str, dict[str, Any]] = {}
        self.stats: dict[str, Any] = {"hits": 0, "misses": 0, "stores": 0, "loaded": 0, "saved_sec": 0.0,
                                      "path": str(self.path) if self.path else None, "namespace": namespace}
        if self.path and self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue  # dòng cuối bị cắt khi phiên bị ngắt: bỏ qua
                if row.get("namespace") == namespace and "key" in row:
                    self._data[row["key"]] = row
            self.stats["loaded"] = len(self._data)

    def key(self, image: Image.Image, kind: str = "metadata") -> str:
        """Khóa cache của một ảnh.

        Args:
            image: Ảnh biểu đồ gốc.
            kind: "metadata" | "repair".

        Returns:
            Chuỗi sha1.
        """
        return hashlib.sha1(f"{self.namespace}|{kind}|{image_fingerprint(image)}".encode()).hexdigest()

    def get(self, image: Image.Image, kind: str = "metadata") -> dict[str, Any] | None:
        """Tra cache.

        Args:
            image: Ảnh biểu đồ gốc.
            kind: "metadata" | "repair".

        Returns:
            Mục đã lưu (dict) hoặc None.
        """
        row = self._data.get(self.key(image, kind))
        if row is None:
            self.stats["misses"] += 1
            return None
        self.stats["hits"] += 1
        self.stats["saved_sec"] = round(self.stats["saved_sec"] + float(row.get("latency_sec") or 0.0), 3)
        return row

    def put(self, image: Image.Image, entry: dict[str, Any], kind: str = "metadata") -> dict[str, Any]:
        """Lưu một mục và ghi nối ra file.

        Args:
            image: Ảnh biểu đồ gốc.
            entry: Nội dung (metadata, stage, calls, sample_id, latency_sec...); phải ghi được JSON.
            kind: "metadata" | "repair".

        Returns:
            Mục đã lưu (kèm key, namespace, kind, created_at).
        """
        row = {**json.loads(json.dumps(entry, ensure_ascii=False, default=str)), "key": self.key(image, kind),
               "namespace": self.namespace, "kind": kind, "created_at": time.strftime("%Y-%m-%d %H:%M:%S")}
        self._data[row["key"]] = row
        self.stats["stores"] += 1
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        return row

    def __len__(self) -> int:
        """Số mục cùng namespace đang có."""
        return len(self._data)
