"""Quản lý nạp lười (lazy-loading) cho SAM ViT-H, EasyOCR (vi+en) và Tesseract OCR (vie+eng)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image


@dataclass
class OCRDetection:
    text: str
    bbox: tuple[int, int, int, int]  # (x_min, y_min, x_max, y_max)
    confidence: float


class VisionModelsRegistry:
    """Giữ một thực thể duy nhất (singleton) cho SAM và EasyOCR trên thiết bị GPU cấu hình."""

    def __init__(
        self,
        device: str = "cuda:0",
        sam_checkpoint: str | Path = "weights/sam_vit_h_4b8939.pth",
        sam_model_type: str = "vit_h",
        tesseract_lang: str = "vie+eng",
        easyocr_langs: list[str] | None = None,
    ):
        self.device = device
        self.sam_checkpoint = Path(sam_checkpoint)
        self.sam_model_type = sam_model_type
        self.tesseract_lang = tesseract_lang
        self.easyocr_langs = easyocr_langs or ["vi", "en"]
        self._sam_mask_generator: Any = None
        self._easyocr_reader: Any = None

    def _effective_device(self) -> str:
        try:
            import torch

            if self.device.startswith("cuda") and torch.cuda.is_available():
                return self.device
        except ImportError:
            pass
        return "cpu"

    def get_sam_mask_generator(self) -> Any:
        if self._sam_mask_generator is None:
            from segment_anything import SamAutomaticMaskGenerator, sam_model_registry

            if not self.sam_checkpoint.exists():
                raise FileNotFoundError(
                    f"Không tìm thấy trọng số SAM tại '{self.sam_checkpoint}'. "
                    "Hãy tải sam_vit_h_4b8939.pth đặt vào thư mục weights/."
                )
            sam = sam_model_registry[self.sam_model_type](checkpoint=str(self.sam_checkpoint))
            sam.to(device=self._effective_device())
            self._sam_mask_generator = SamAutomaticMaskGenerator(sam)
        return self._sam_mask_generator

    def get_easyocr_reader(self) -> Any:
        if self._easyocr_reader is None:
            import easyocr

            use_gpu = self._effective_device().startswith("cuda")
            self._easyocr_reader = easyocr.Reader(self.easyocr_langs, gpu=use_gpu)
        return self._easyocr_reader

    def run_ocr(self, image: Image.Image, engine: str = "auto") -> list[OCRDetection]:
        """Chạy OCR với Tesseract làm mặc định và tự động chuyển sang EasyOCR nếu cần."""
        if engine in ("auto", "tesseract"):
            try:
                detections = self._run_tesseract(image)
                if detections or engine == "tesseract":
                    return detections
            except Exception:
                if engine == "tesseract":
                    raise
        return self._run_easyocr(image)

    def _run_tesseract(self, image: Image.Image) -> list[OCRDetection]:
        import pytesseract

        data = pytesseract.image_to_data(
            image, lang=self.tesseract_lang, output_type=pytesseract.Output.DICT
        )
        results: list[OCRDetection] = []
        n = len(data["text"])
        for i in range(n):
            txt = (data["text"][i] or "").strip()
            conf = float(data["conf"][i])
            if not txt or conf < 0:
                continue
            x, y, w, h = data["left"][i], data["top"][i], data["width"][i], data["height"][i]
            results.append(OCRDetection(text=txt, bbox=(x, y, x + w, y + h), confidence=conf / 100.0))
        return results

    def _run_easyocr(self, image: Image.Image) -> list[OCRDetection]:
        import numpy as np

        reader = self.get_easyocr_reader()
        raw = reader.readtext(np.array(image.convert("RGB")))
        results: list[OCRDetection] = []
        for quad, txt, conf in raw:
            xs = [int(p[0]) for p in quad]
            ys = [int(p[1]) for p in quad]
            results.append(
                OCRDetection(
                    text=str(txt).strip(),
                    bbox=(min(xs), min(ys), max(xs), max(ys)),
                    confidence=float(conf),
                )
            )
        return results


_GLOBAL_REGISTRY: VisionModelsRegistry | None = None


def configure_vision_models(**kwargs: Any) -> VisionModelsRegistry:
    global _GLOBAL_REGISTRY
    _GLOBAL_REGISTRY = VisionModelsRegistry(**kwargs)
    return _GLOBAL_REGISTRY


def get_vision_registry() -> VisionModelsRegistry:
    global _GLOBAL_REGISTRY
    if _GLOBAL_REGISTRY is None:
        _GLOBAL_REGISTRY = VisionModelsRegistry()
    return _GLOBAL_REGISTRY
