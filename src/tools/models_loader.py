"""Quản lý nạp lười (lazy-loading) và cache cho các mô hình thị giác dùng bởi công cụ: SAM + OCR.

- Segment Anything (SAM ViT-H/L/B, theo paper là ViT-H) sinh mặt nạ phân đoạn. Ảnh lớn được thu nhỏ
  về `sam_max_side` trước khi chạy SAM rồi phóng mặt nạ về kích thước gốc (ảnh ChartX tới 13,5 MP
  sẽ tràn bộ nhớ nếu chạy nguyên ảnh).
- OCR: Tesseract (mặc định, nhanh) và EasyOCR (dự phòng khi Tesseract lỗi hoặc đọc quá ít chữ),
  giống Appendix F.1 của paper. Kết quả có hai mức: `word` (từng từ) và `line` (gộp các từ cùng
  dòng, gần nhau thành một cụm, ví dụ "United States").
- Cache theo dấu vân tay ảnh: cùng một ảnh được OCR/phân đoạn nhiều lần trong một quỹ đạo
  (annotate_legend, clean_chart_image, axis_localizer, get_bar...), cache giúp tiết kiệm rất nhiều
  thời gian GPU (paper nêu caching là hướng phát triển; ở đây cài sẵn).

QUAN TRỌNG: module chỉ nạp mô hình khi có lời gọi thực sự (lazy). Import module không chạy mô hình.

Usage:
    from src.tools.models_loader import configure_vision_models, get_vision_registry
    configure_vision_models(device="cuda:1", sam_checkpoint="weights/sam_vit_h_4b8939.pth")
    reg = get_vision_registry()
    lines = reg.run_ocr(img, level="line")      # list[OCRDetection]
    masks = reg.generate_sam_masks(img)          # list[dict] kiểu SAM
"""

from __future__ import annotations

import logging
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from src.tools.image_utils import image_fingerprint, resize_max_side, upscale_min_side

logger = logging.getLogger(__name__)

SAM_CHECKPOINT_URLS: dict[str, str] = {
    "vit_h": "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth",
    "vit_l": "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_l_0b3195.pth",
    "vit_b": "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth",
}


@dataclass
class OCRDetection:
    """Một vùng chữ do OCR phát hiện.

    Attributes:
        text: Nội dung chữ.
        bbox: Hộp (x_min, y_min, x_max, y_max) theo pixel của ảnh đầu vào.
        confidence: Độ tin cậy trong [0, 1].
        engine: Tên engine OCR đã dùng ("tesseract" | "easyocr").
    """

    text: str
    bbox: tuple[int, int, int, int]
    confidence: float
    engine: str = ""

    @property
    def center(self) -> tuple[float, float]:
        """Tâm hộp chữ.

        Returns:
            Cặp (cx, cy).
        """
        x1, y1, x2, y2 = self.bbox
        return (x1 + x2) / 2.0, (y1 + y2) / 2.0

    @property
    def height(self) -> int:
        """Chiều cao hộp chữ.

        Returns:
            Chiều cao (pixel), tối thiểu 1.
        """
        return max(1, self.bbox[3] - self.bbox[1])


class _LRUCache:
    """Cache LRU đơn giản dựa trên OrderedDict."""

    def __init__(self, capacity: int = 64):
        """Khởi tạo cache.

        Args:
            capacity: Số phần tử tối đa.
        """
        self.capacity = capacity
        self._data: OrderedDict[str, Any] = OrderedDict()

    def get(self, key: str) -> Any:
        """Lấy giá trị theo khóa (đưa khóa lên đầu nếu có).

        Args:
            key: Khóa.

        Returns:
            Giá trị hoặc None nếu chưa có.
        """
        if key not in self._data:
            return None
        self._data.move_to_end(key)
        return self._data[key]

    def put(self, key: str, value: Any) -> None:
        """Lưu giá trị, xóa phần tử cũ nhất nếu vượt dung lượng.

        Args:
            key: Khóa.
            value: Giá trị.
        """
        self._data[key] = value
        self._data.move_to_end(key)
        while len(self._data) > self.capacity:
            self._data.popitem(last=False)

    def clear(self) -> None:
        """Xóa toàn bộ cache."""
        self._data.clear()


def group_words_into_lines(words: list[OCRDetection], gap_factor: float = 0.9) -> list[OCRDetection]:
    """Gộp các từ OCR nằm cùng hàng và sát nhau thành cụm (dòng/cụm từ).

    Hai từ được gộp khi chồng lấn theo chiều dọc >= 50% chiều cao nhỏ hơn và khoảng cách ngang
    <= `gap_factor` x chiều cao chữ. Khoảng trống lớn (ví dụ giữa các mục chú giải nằm ngang có
    marker xen giữa) sẽ tách thành các cụm khác nhau.

    Args:
        words: Danh sách từ OCR.
        gap_factor: Hệ số khoảng cách ngang tối đa so với chiều cao chữ.

    Returns:
        Danh sách cụm chữ (OCRDetection), độ tin cậy là trung bình các từ.
    """
    # Bước 1: gom từ thành HÀNG theo độ chồng lấn dọc với dải y trung bình của hàng. Không được dựa vào thứ tự
    # tâm y để ghép: từ có dấu tiếng Việt (ệ, ộ, ụ) có tâm lệch vài pixel so với từ bên cạnh.
    rows: list[list[OCRDetection]] = []
    bands: list[tuple[float, float]] = []
    for word in sorted(words, key=lambda d: (d.center[1], d.bbox[0])):
        best, best_ov = None, 0.0
        for i, (top, bottom) in enumerate(bands):
            overlap = min(word.bbox[3], bottom) - max(word.bbox[1], top)
            if overlap >= 0.5 * min(word.height, bottom - top) and overlap > best_ov:
                best, best_ov = i, overlap
        if best is None:
            rows.append([word])
            bands.append((word.bbox[1], word.bbox[3]))
        else:
            rows[best].append(word)
            n = len(rows[best])
            top, bottom = bands[best]
            bands[best] = (top + (word.bbox[1] - top) / n, bottom + (word.bbox[3] - bottom) / n)

    # Bước 2: trong mỗi hàng đi từ trái sang phải, tách cụm ở khoảng trống lớn
    lines: list[list[OCRDetection]] = []
    for row in rows:
        row.sort(key=lambda d: d.bbox[0])
        line = [row[0]]
        for word in row[1:]:
            last = line[-1]
            h = min(word.height, last.height)
            gap = word.bbox[0] - last.bbox[2]
            if -h <= gap <= gap_factor * max(word.height, last.height):
                line.append(word)
            else:
                lines.append(line)
                line = [word]
        lines.append(line)

    merged: list[OCRDetection] = []
    for line in lines:
        line.sort(key=lambda d: d.bbox[0])
        x1 = min(d.bbox[0] for d in line)
        y1 = min(d.bbox[1] for d in line)
        x2 = max(d.bbox[2] for d in line)
        y2 = max(d.bbox[3] for d in line)
        merged.append(
            OCRDetection(
                text=" ".join(d.text for d in line),
                bbox=(x1, y1, x2, y2),
                confidence=float(np.mean([d.confidence for d in line])),
                engine=line[0].engine,
            )
        )
    return merged


class VisionModelsRegistry:
    """Giữ một thực thể duy nhất cho SAM và EasyOCR, kèm cache kết quả theo ảnh.

    Attributes:
        device: Thiết bị mong muốn cho SAM/EasyOCR ("cuda:0", "cuda:1", ...).
        segmentation_backend: "sam" (mặc định, theo paper) hoặc "color" (không cần trọng số).
    """

    def __init__(
        self,
        device: str = "cuda:0",
        sam_checkpoint: str | Path = "weights/sam_vit_h_4b8939.pth",
        sam_model_type: str = "vit_h",
        sam_points_per_side: int = 32,
        sam_max_side: int = 1024,
        segmentation_backend: str = "sam",
        tesseract_lang: str = "eng",
        easyocr_langs: list[str] | None = None,
        ocr_primary: str = "tesseract",
        ocr_fallback: str = "easyocr",
        ocr_min_side: int = 900,
        tesseract_psm: int = 11,
        cache_size: int = 64,
    ):
        """Khởi tạo registry (chưa nạp mô hình nào).

        Args:
            device: Thiết bị cho SAM/EasyOCR.
            sam_checkpoint: Đường dẫn file trọng số SAM.
            sam_model_type: "vit_h" | "vit_l" | "vit_b".
            sam_points_per_side: Mật độ điểm prompt của SamAutomaticMaskGenerator.
            sam_max_side: Cạnh dài tối đa của ảnh đưa vào SAM.
            segmentation_backend: "sam" hoặc "color".
            tesseract_lang: Ngôn ngữ Tesseract, ví dụ "eng" hoặc "vie+eng".
            easyocr_langs: Ngôn ngữ EasyOCR, ví dụ ["en"] hoặc ["vi", "en"].
            ocr_primary: Engine OCR chính.
            ocr_fallback: Engine OCR dự phòng ("" để tắt).
            ocr_min_side: Ảnh có cạnh ngắn nhỏ hơn giá trị này được phóng to trước khi OCR.
            tesseract_psm: Chế độ phân trang của Tesseract (11 = chữ rải rác, hợp với biểu đồ).
            cache_size: Số kết quả OCR/SAM giữ trong cache.
        """
        self.device = device
        self.sam_checkpoint = Path(sam_checkpoint)
        self.sam_model_type = sam_model_type
        self.sam_points_per_side = sam_points_per_side
        self.sam_max_side = sam_max_side
        self.segmentation_backend = segmentation_backend.lower()
        self.tesseract_lang = tesseract_lang
        self.easyocr_langs = easyocr_langs or ["en"]
        self.ocr_primary = ocr_primary
        self.ocr_fallback = ocr_fallback
        self.ocr_min_side = ocr_min_side
        self.tesseract_psm = tesseract_psm
        self._sam_mask_generator: Any = None
        self._easyocr_reader: Any = None
        self._tesseract_ok: bool | None = None
        self._ocr_cache = _LRUCache(cache_size)
        self._sam_cache = _LRUCache(max(4, cache_size // 8))
        self.stats: dict[str, int] = {"ocr_calls": 0, "ocr_cache_hits": 0, "sam_calls": 0, "sam_cache_hits": 0, "ocr_errors": 0}

    # ------------------------------------------------------------------ thiết bị
    def effective_device(self) -> str:
        """Trả về thiết bị thực sự dùng được (GPU nếu khả dụng, ngược lại "cpu").

        Returns:
            Chuỗi thiết bị.
        """
        try:
            import torch

            if self.device.startswith("cuda") and torch.cuda.is_available():
                idx = int(self.device.split(":")[1]) if ":" in self.device else 0
                if idx < torch.cuda.device_count():
                    return self.device
                return "cuda:0"
        except ImportError:
            pass
        return "cpu"

    # ------------------------------------------------------------------ SAM
    def sam_available(self) -> bool:
        """Kiểm tra có thể dùng SAM không (đúng backend, có thư viện và có file trọng số).

        Returns:
            True nếu dùng được SAM.
        """
        if self.segmentation_backend != "sam":
            return False
        if not self.sam_checkpoint.exists():
            return False
        try:
            import segment_anything  # noqa: F401
        except ImportError:
            return False
        return True

    def get_sam_mask_generator(self) -> Any:
        """Nạp (một lần) SamAutomaticMaskGenerator.

        Returns:
            Đối tượng SamAutomaticMaskGenerator.

        Raises:
            FileNotFoundError: Nếu thiếu trọng số SAM.
        """
        if self._sam_mask_generator is None:
            from segment_anything import SamAutomaticMaskGenerator, sam_model_registry

            if not self.sam_checkpoint.exists():
                raise FileNotFoundError(
                    f"Không tìm thấy trọng số SAM tại '{self.sam_checkpoint}'. Tải bằng "
                    "src.experiments.environment.ensure_sam_weights() hoặc đặt segmentation_backend='color'."
                )
            sam = sam_model_registry[self.sam_model_type](checkpoint=str(self.sam_checkpoint))
            sam.to(device=self.effective_device())
            self._sam_mask_generator = SamAutomaticMaskGenerator(
                sam, points_per_side=self.sam_points_per_side
            )
            logger.info("Đã nạp SAM %s trên %s", self.sam_model_type, self.effective_device())
        return self._sam_mask_generator

    def generate_sam_masks(self, image: Image.Image, min_area: int = 0) -> list[dict[str, Any]]:
        """Chạy SAM trên ảnh (có cache), trả mặt nạ ở kích thước ảnh gốc.

        Ảnh được thu nhỏ về `sam_max_side` trước khi chạy để tiết kiệm bộ nhớ; mặt nạ thô được giữ
        ở độ phân giải nhỏ, mặt nạ quá nhỏ (theo `min_area` quy về ảnh gốc) bị bỏ TRƯỚC khi phóng
        về kích thước gốc để tránh tốn RAM với ảnh rất lớn.

        Args:
            image: Ảnh PIL.
            min_area: Diện tích tối thiểu (pixel ảnh gốc) để giữ mặt nạ; 0 = giữ tất cả.

        Returns:
            Danh sách dict kiểu SAM: segmentation (bool HxW), area, bbox [x,y,w,h], predicted_iou,
            stability_score.
        """
        key = f"{image_fingerprint(image)}|{min_area}"
        cached = self._sam_cache.get(key)
        if cached is not None:
            self.stats["sam_cache_hits"] += 1
            return [dict(m) for m in cached]
        self.stats["sam_calls"] += 1

        import cv2

        small, scale = resize_max_side(image.convert("RGB"), self.sam_max_side)
        raw = self.get_sam_mask_generator().generate(np.array(small))
        w, h = image.size
        masks: list[dict[str, Any]] = []
        for m in raw:
            if min_area and m.get("area", 0) / max(scale * scale, 1e-9) < min_area:
                continue
            seg = m["segmentation"]
            if scale != 1.0:
                seg = cv2.resize(seg.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
            ys, xs = np.nonzero(seg)
            if len(xs) == 0:
                continue
            masks.append(
                {
                    "segmentation": seg,
                    "area": int(seg.sum()),
                    "bbox": [int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)],
                    "predicted_iou": float(m.get("predicted_iou", 0.0)),
                    "stability_score": float(m.get("stability_score", 0.0)),
                }
            )
        self._sam_cache.put(key, masks)
        return [dict(m) for m in masks]

    # ------------------------------------------------------------------ OCR
    def get_easyocr_reader(self) -> Any:
        """Nạp (một lần) EasyOCR Reader trên đúng thiết bị của tool (GPU nếu có).

        EasyOCR bọc model trong `DataParallel` trên MỌI GPU và đòi tham số nằm ở GPU đầu tiên, nên khi tool đặt ở
        "cuda:1" (Kaggle 2×T4) mọi lần đọc đều lỗi "parameters and buffers on device cuda:0". Gỡ lớp bọc đó.

        Returns:
            Đối tượng easyocr.Reader.
        """
        if self._easyocr_reader is None:
            import easyocr

            device = self.effective_device()
            use_gpu = device.startswith("cuda")
            reader = easyocr.Reader(self.easyocr_langs, gpu=device if use_gpu else False, verbose=False)
            if use_gpu:
                for name in ("detector", "recognizer"):
                    model = getattr(reader, name, None)
                    inner = getattr(model, "module", None)  # chỉ DataParallel có `.module`
                    if inner is not None:
                        setattr(reader, name, inner.to(device))
            self._easyocr_reader = reader
        return self._easyocr_reader

    def run_ocr(
        self,
        image: Image.Image,
        engine: str = "auto",
        level: str = "line",
        min_confidence: float = 0.3,
    ) -> list[OCRDetection]:
        """Chạy OCR (có cache) và trả về danh sách vùng chữ trong hệ tọa độ của `image`.

        Với engine="auto": chạy engine chính; nếu lỗi hoặc đọc được ít hơn 2 vùng chữ thì chạy
        engine dự phòng và lấy kết quả nhiều hơn.

        Args:
            image: Ảnh PIL (có thể là ảnh cắt).
            engine: "auto" | "tesseract" | "easyocr".
            level: "word" (từng từ) hoặc "line" (cụm từ cùng dòng).
            min_confidence: Bỏ vùng chữ có độ tin cậy thấp hơn.

        Returns:
            Danh sách OCRDetection.
        """
        key = f"{image_fingerprint(image)}|{engine}|{level}|{min_confidence}"
        cached = self._ocr_cache.get(key)
        if cached is not None:
            self.stats["ocr_cache_hits"] += 1
            return list(cached)
        self.stats["ocr_calls"] += 1

        if engine == "auto":
            words = self._run_engine_safe(self.ocr_primary, image, min_confidence)
            if len(words) < 2 and self.ocr_fallback:
                alt = self._run_engine_safe(self.ocr_fallback, image, min_confidence)
                if len(alt) > len(words):
                    words = alt
        else:
            words = self._run_engine(engine, image, min_confidence)

        result = group_words_into_lines(words) if level == "line" else words
        self._ocr_cache.put(key, result)
        return list(result)

    def _run_engine_safe(self, engine: str, image: Image.Image, min_confidence: float) -> list[OCRDetection]:
        """Chạy một engine OCR, nuốt lỗi (trả danh sách rỗng) để engine dự phòng có cơ hội chạy.

        Args:
            engine: Tên engine.
            image: Ảnh PIL.
            min_confidence: Ngưỡng tin cậy.

        Returns:
            Danh sách từ OCR (rỗng nếu lỗi).
        """
        try:
            return self._run_engine(engine, image, min_confidence)
        except Exception as exc:  # noqa: BLE001 - thiếu binary Tesseract, lỗi CUDA...
            self.stats["ocr_errors"] += 1
            if self.stats["ocr_errors"] == 1:  # lỗi lặp lại ở mọi ảnh: in ra một lần để không bị bỏ qua
                logger.error("OCR engine %s lỗi (các lần sau chỉ ghi cảnh báo): %s", engine, exc)
            else:
                logger.warning("OCR engine %s lỗi: %s", engine, exc)
            return []

    def _run_engine(self, engine: str, image: Image.Image, min_confidence: float) -> list[OCRDetection]:
        """Chạy một engine OCR cụ thể, có phóng to ảnh nhỏ và quy đổi tọa độ về ảnh gốc.

        Args:
            engine: "tesseract" hoặc "easyocr".
            image: Ảnh PIL.
            min_confidence: Ngưỡng tin cậy.

        Returns:
            Danh sách từ OCR ở tọa độ ảnh gốc.

        Raises:
            ValueError: Nếu tên engine không hợp lệ.
        """
        big, scale = upscale_min_side(image.convert("RGB"), self.ocr_min_side)
        if engine == "tesseract":
            dets = self._run_tesseract(big)
        elif engine == "easyocr":
            dets = self._run_easyocr(big)
        else:
            raise ValueError(f"OCR engine không hỗ trợ: {engine!r}")
        out: list[OCRDetection] = []
        for d in dets:
            if d.confidence < min_confidence or not d.text.strip():
                continue
            x1, y1, x2, y2 = d.bbox
            out.append(
                OCRDetection(
                    text=d.text.strip(),
                    bbox=(int(x1 / scale), int(y1 / scale), int(np.ceil(x2 / scale)), int(np.ceil(y2 / scale))),
                    confidence=d.confidence,
                    engine=d.engine,
                )
            )
        return out

    def _run_tesseract(self, image: Image.Image) -> list[OCRDetection]:
        """OCR mức từ bằng Tesseract.

        Args:
            image: Ảnh PIL.

        Returns:
            Danh sách từ OCR.
        """
        import pytesseract

        data = pytesseract.image_to_data(
            image,
            lang=self.tesseract_lang,
            config=f"--psm {self.tesseract_psm}",
            output_type=pytesseract.Output.DICT,
        )
        results: list[OCRDetection] = []
        for i in range(len(data["text"])):
            txt = (data["text"][i] or "").strip()
            try:
                conf = float(data["conf"][i])
            except (TypeError, ValueError):
                conf = -1.0
            if not txt or conf < 0:
                continue
            x, y, w, h = data["left"][i], data["top"][i], data["width"][i], data["height"][i]
            results.append(OCRDetection(text=txt, bbox=(x, y, x + w, y + h), confidence=conf / 100.0, engine="tesseract"))
        return results

    def _run_easyocr(self, image: Image.Image) -> list[OCRDetection]:
        """OCR mức cụm từ bằng EasyOCR.

        Args:
            image: Ảnh PIL.

        Returns:
            Danh sách cụm chữ OCR.
        """
        reader = self.get_easyocr_reader()
        raw = reader.readtext(np.array(image.convert("RGB")), paragraph=False)
        results: list[OCRDetection] = []
        for quad, txt, conf in raw:
            xs = [int(p[0]) for p in quad]
            ys = [int(p[1]) for p in quad]
            results.append(
                OCRDetection(
                    text=str(txt).strip(),
                    bbox=(min(xs), min(ys), max(xs), max(ys)),
                    confidence=float(conf),
                    engine="easyocr",
                )
            )
        return results

    def clear_cache(self) -> None:
        """Xóa cache OCR và SAM (gọi giữa các mẫu nếu muốn giải phóng RAM)."""
        self._ocr_cache.clear()
        self._sam_cache.clear()


_GLOBAL_REGISTRY: VisionModelsRegistry | None = None


def configure_vision_models(**kwargs: Any) -> VisionModelsRegistry:
    """Tạo registry toàn cục mới với tham số cho trước (gọi một lần trước khi dùng công cụ).

    Args:
        **kwargs: Tham số của `VisionModelsRegistry`.

    Returns:
        Registry vừa tạo.
    """
    global _GLOBAL_REGISTRY
    _GLOBAL_REGISTRY = VisionModelsRegistry(**kwargs)
    return _GLOBAL_REGISTRY


def configure_from_config(cfg: dict[str, Any], lang: str = "en") -> VisionModelsRegistry:
    """Tạo registry từ cấu hình dự án (`cfg["tools"]`, `cfg["paths"]`).

    Ngôn ngữ OCR tự thêm tiếng Việt khi `lang == "vi"`. Gọi lại với cùng tham số thì trả registry đang có
    (giữ mô hình đã nạp và cache OCR/SAM).

    Args:
        cfg: Cấu hình đã nạp bởi `load_project_config`.
        lang: Ngôn ngữ dữ liệu ("en" | "vi").

    Returns:
        Registry vừa tạo.
    """
    from src.config import resolve_path

    tools = cfg.get("tools", {})
    model_type = tools.get("sam_model_type", "vit_h")
    ckpt = cfg.get("paths", {}).get("sam_checkpoint") or f"weights/{Path(SAM_CHECKPOINT_URLS[model_type]).name}"
    kwargs = dict(
        device=tools.get("device", "cuda:0"),
        sam_checkpoint=resolve_path(ckpt),
        sam_model_type=model_type,
        sam_points_per_side=int(tools.get("sam_points_per_side", 32)),
        sam_max_side=int(tools.get("sam_max_side", 1024)),
        segmentation_backend=tools.get("segmentation_backend", "sam"),
        tesseract_lang=tools.get("tesseract_lang_vi", "vie+eng") if lang == "vi" else tools.get("tesseract_lang", "eng"),
        easyocr_langs=list(tools.get("easyocr_langs_vi", ["vi", "en"])) if lang == "vi" else list(tools.get("easyocr_langs", ["en"])),
        ocr_primary=tools.get("ocr_primary", "tesseract"),
        ocr_fallback=tools.get("ocr_fallback", "easyocr"),
        ocr_min_side=int(tools.get("ocr_min_side", 900)),
        tesseract_psm=int(tools.get("tesseract_psm", 11)),
        cache_size=int(tools.get("cache_size", 64)),
    )
    # Cùng tham số với registry đang có: giữ nguyên (không nạp lại SAM/EasyOCR, không mất cache OCR/SAM giữa các lần
    # gọi run_experiment trong cùng notebook, vd lượt demo rồi lượt chạy chính)
    global _GLOBAL_REGISTRY
    if _GLOBAL_REGISTRY is not None and getattr(_GLOBAL_REGISTRY, "_config_kwargs", None) == kwargs:
        return _GLOBAL_REGISTRY
    reg = configure_vision_models(**kwargs)
    reg._config_kwargs = kwargs
    return reg


def get_vision_registry() -> VisionModelsRegistry:
    """Lấy registry toàn cục (tạo mặc định nếu chưa cấu hình).

    Returns:
        Registry toàn cục.
    """
    global _GLOBAL_REGISTRY
    if _GLOBAL_REGISTRY is None:
        _GLOBAL_REGISTRY = VisionModelsRegistry()
    return _GLOBAL_REGISTRY
