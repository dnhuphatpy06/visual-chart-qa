"""Adapter chạy MLLM mã nguồn mở trực tiếp trên GPU (Kaggle 2xT4 / Colab) qua HuggingFace transformers.

Các họ model được hỗ trợ (khóa `family` trong configs/models.yaml):
- `qwen2_5_vl`: Qwen2.5-VL-3B/7B-Instruct (model chính của đồ án, hội thoại nhiều lượt nhiều ảnh).
- `qwen3_5`: Qwen3.5-9B (đa phương thức gốc, nạp bằng `AutoModelForMultimodalLM`; cần transformers mới nhất). Mặc định
  TẮT chế độ thinking (`enable_thinking=False`); hỗ trợ lượng tử hóa 8-bit (`load_in_8bit`) và cơ chế chống lặp token.
- `internvl`: InternVL3 / Vintern (tiling ảnh động 448px theo model card, `model.chat` với history).
- `llava_chartinstruct`: ChartInstruct-LLaMA2-7B (baseline chart-specific E3, 1 lượt, 1 ảnh).
- `paligemma`: ChartGemma (baseline chart-specific nhẹ, 1 lượt, 1 ảnh).

Đặc điểm chung:
- Nạp lười (lần gọi `generate` đầu tiên), lượng tử hóa 4-bit NF4 tùy chọn, `attn_implementation="sdpa"`
  (T4 không hỗ trợ FlashAttention2).
- `device` có thể là "cuda:0", "cuda:1" hoặc "auto" (chia model qua nhiều GPU theo `max_memory`).
- Hỗ trợ chuỗi dừng (stop_strings của transformers + cắt hậu kỳ).
- Khi tràn VRAM (OOM): giải phóng cache, thu nhỏ ảnh 0.7 lần rồi thử lại (tối đa 2 lần).

LƯU Ý: chỉ chạy trên GPU Kaggle/Colab; KHÔNG chạy model trên máy cá nhân.

Usage (trong notebook Kaggle):
    from src.mllm.local_vlm import LocalHFVLMClient
    from src.mllm.base import MultimodalMessage
    mllm = LocalHFVLMClient("Qwen/Qwen2.5-VL-7B-Instruct", family="qwen2_5_vl", device="cuda:0")
    print(mllm.generate([MultimodalMessage("user", "Describe this chart.", [img])], max_tokens=128))
"""

from __future__ import annotations

import contextlib
import re
import time
from typing import Any

from PIL import Image

from src.mllm.anti_loop import BreakRepetition
from src.mllm.base import BaseMLLM, MultimodalMessage, apply_stop_sequences

SINGLE_TURN_FAMILIES = ("llava_chartinstruct", "paligemma")
SUPPORTED_FAMILIES = ("qwen2_5_vl", "qwen3_5", "internvl", *SINGLE_TURN_FAMILIES)
_QWEN_CHAT_FAMILIES = ("qwen2_5_vl", "qwen3_5")  # cùng cách dựng hội thoại: ảnh đặt trước văn bản trong mỗi lượt

# Chuẩn hóa ảnh ImageNet dùng cho InternVL (theo model card)
_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


def _torch_dtype(name: str | None) -> Any:
    """Đổi tên kiểu dữ liệu sang `torch.dtype` (T4 không hỗ trợ bfloat16 hiệu quả -> mặc định float16).

    Args:
        name: "float16" | "bfloat16" | "float32" | None.

    Returns:
        torch.dtype tương ứng.
    """
    import torch

    return {"bfloat16": torch.bfloat16, "float32": torch.float32}.get(str(name or "float16"), torch.float16)


def _dtype_kwarg(dtype: Any) -> dict[str, Any]:
    """Tạo tham số dtype tương thích nhiều phiên bản transformers.

    transformers >= 4.56 dùng `dtype=`, bản cũ hơn dùng `torch_dtype=`.

    Args:
        dtype: torch.dtype.

    Returns:
        Dict tham số cho `from_pretrained`.
    """
    import transformers

    try:
        major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
    except ValueError:
        major, minor = 4, 0
    return {"dtype": dtype} if (major, minor) >= (4, 56) else {"torch_dtype": dtype}


def _downscale(images: list[Image.Image], factor: float) -> list[Image.Image]:
    """Thu nhỏ danh sách ảnh (dùng khi OOM).

    Args:
        images: Danh sách ảnh.
        factor: Hệ số (< 1).

    Returns:
        Danh sách ảnh đã thu nhỏ.
    """
    out = []
    for img in images:
        w, h = img.size
        out.append(img.resize((max(28, int(w * factor)), max(28, int(h * factor))), Image.LANCZOS))
    return out


def _cap_pixels(images: list[Image.Image], max_pixels: int) -> list[Image.Image]:
    """Thu nhỏ ảnh có số pixel vượt `max_pixels` (giữ tỉ lệ); ảnh nhỏ hơn giữ nguyên.

    Dùng cho họ model mà processor không có tham số `max_pixels` đã biết (Qwen3.5).

    Args:
        images: Danh sách ảnh.
        max_pixels: Số pixel tối đa mỗi ảnh.

    Returns:
        Danh sách ảnh đã giới hạn kích thước.
    """
    out = []
    for img in images:
        w, h = img.size
        if w * h > max_pixels:
            scale = (max_pixels / (w * h)) ** 0.5
            img = img.resize((max(28, int(w * scale)), max(28, int(h * scale))), Image.LANCZOS)
        out.append(img)
    return out


@contextlib.contextmanager
def _expanded_gqa():
    """Trong khối này, `scaled_dot_product_attention` nhận key/value đã nhân đủ số đầu của query.

    Qwen3.5 dùng grouped-query attention (16 đầu query, 4 đầu key/value) và transformers đưa thẳng cho SDPA với
    `enable_gqa=True`. Backend tiết kiệm bộ nhớ không nhận dạng này ("require query, key and value to have the same
    num_heads") và T4 không có FlashAttention, nên chỉ còn "MATH". Nhân key/value tốn thêm vài chục MB.
    """
    import torch

    functional = torch.nn.functional
    original = functional.scaled_dot_product_attention

    def attention(query: Any, key: Any, value: Any, *args: Any, **kwargs: Any) -> Any:
        kwargs.pop("enable_gqa", None)
        if key.shape[-3] != query.shape[-3]:
            key = key.repeat_interleave(query.shape[-3] // key.shape[-3], dim=-3)
            value = value.repeat_interleave(query.shape[-3] // value.shape[-3], dim=-3)
        return original(query, key, value, *args, **kwargs)

    functional.scaled_dot_product_attention = attention
    try:
        yield
    finally:
        functional.scaled_dot_product_attention = original


# ---------------------------------------------------------------------------
# Tiền xử lý ảnh InternVL (dynamic tiling, theo model card OpenGVLab/InternVL3)
# ---------------------------------------------------------------------------
def _find_closest_aspect_ratio(aspect_ratio: float, target_ratios: list[tuple[int, int]], width: int, height: int, image_size: int) -> tuple[int, int]:
    """Chọn lưới ô (cột, hàng) có tỉ lệ gần nhất với ảnh.

    Args:
        aspect_ratio: Tỉ lệ rộng/cao của ảnh.
        target_ratios: Các lưới ứng viên.
        width: Chiều rộng ảnh.
        height: Chiều cao ảnh.
        image_size: Cạnh một ô (448).

    Returns:
        Lưới (cột, hàng) tốt nhất.
    """
    best_diff = float("inf")
    best = (1, 1)
    area = width * height
    for ratio in target_ratios:
        target = ratio[0] / ratio[1]
        diff = abs(aspect_ratio - target)
        if diff < best_diff:
            best_diff, best = diff, ratio
        elif diff == best_diff and area > 0.5 * image_size * image_size * ratio[0] * ratio[1]:
            best = ratio
    return best


def internvl_dynamic_preprocess(image: Image.Image, min_num: int = 1, max_num: int = 6, image_size: int = 448, use_thumbnail: bool = True) -> list[Image.Image]:
    """Chia ảnh thành các ô 448x448 theo tỉ lệ gần nhất (+ 1 ảnh thu nhỏ toàn cục).

    Args:
        image: Ảnh RGB.
        min_num: Số ô tối thiểu.
        max_num: Số ô tối đa (6 vừa với T4).
        image_size: Cạnh ô.
        use_thumbnail: Thêm ảnh thu nhỏ toàn cục khi có > 1 ô.

    Returns:
        Danh sách ô ảnh.
    """
    w, h = image.size
    ratios = sorted(
        {(i, j) for n in range(min_num, max_num + 1) for i in range(1, n + 1) for j in range(1, n + 1) if min_num <= i * j <= max_num},
        key=lambda x: x[0] * x[1],
    )
    cols, rows = _find_closest_aspect_ratio(w / h, ratios, w, h, image_size)
    resized = image.resize((image_size * cols, image_size * rows))
    tiles = []
    for i in range(cols * rows):
        x = (i % cols) * image_size
        y = (i // cols) * image_size
        tiles.append(resized.crop((x, y, x + image_size, y + image_size)))
    if use_thumbnail and len(tiles) != 1:
        tiles.append(image.resize((image_size, image_size)))
    return tiles


# Khối ```python đã đóng: cả dấu mở và dấu đóng đều phải ở đầu dòng (bỏ qua ```...``` viết giữa câu)
_CLOSED_CODE_BLOCK_RE = re.compile(r"(?:^|\n)[ \t]*```(?:python|py)?[ \t]*\n.*?\n[ \t]*```", re.DOTALL | re.IGNORECASE)


class CodeBlockStop:
    """Tiêu chí dừng: ngừng sinh ngay khi khối code đầu tiên được đóng.

    Vòng ReAct chỉ dùng phần tới hết khối code đầu tiên, nên mọi token sinh sau đó đều bị bỏ (tốn thời gian).
    """

    def __init__(self, tokenizer: Any, prompt_len: int):
        """Khởi tạo.

        Args:
            tokenizer: Tokenizer để giải mã phần đã sinh.
            prompt_len: Số token của prompt.
        """
        self.tokenizer = tokenizer
        self.prompt_len = prompt_len

    def __call__(self, input_ids: Any, scores: Any, **kwargs: Any) -> Any:
        """Kiểm tra sau mỗi token.

        Args:
            input_ids: Token (batch, độ dài).
            scores: Không dùng.

        Returns:
            Tensor bool theo batch.
        """
        import torch

        done = [
            # Chỉ giải mã cả đoạn khi token mới nhất có dấu ` (rẻ hơn nhiều so với giải mã mỗi bước)
            "`" in self.tokenizer.decode(row[-1:])
            and bool(_CLOSED_CODE_BLOCK_RE.search(self.tokenizer.decode(row[self.prompt_len:])))
            for row in input_ids
        ]
        return torch.tensor(done, dtype=torch.bool, device=input_ids.device)


class LocalHFVLMClient(BaseMLLM):
    """Chạy VLM mã nguồn mở trên GPU local với tùy chọn lượng tử hóa 4-bit."""

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-VL-7B-Instruct",
        family: str = "qwen2_5_vl",
        device: str = "cuda:0",
        load_in_4bit: bool = True,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        max_pixels: int | None = None,
        dtype: str = "float16",
        max_memory: dict | None = None,
        prompt_template: str | None = None,
        num_beams: int = 1,
        max_tiles: int = 6,
        loop_repeats: int = 10,
        load_in_8bit: bool = False,
        enable_thinking: bool = False,
    ):
        """Khởi tạo cấu hình (chưa nạp trọng số).

        Args:
            model_name: HF hub id.
            family: Họ model (xem SUPPORTED_FAMILIES).
            device: "cuda:0" | "cuda:1" | "auto".
            load_in_4bit: Lượng tử hóa NF4 bằng bitsandbytes.
            temperature: Nhiệt độ mặc định (0 = greedy).
            max_tokens: Số token sinh tối đa mặc định.
            max_pixels: Giới hạn pixel mỗi ảnh cho Qwen2.5-VL (~784 pixel = 1 token ảnh).
            dtype: Kiểu tính toán ("float16" cho T4).
            max_memory: Giới hạn VRAM mỗi GPU khi device="auto", vd {0: "13GiB", 1: "10GiB"}.
            prompt_template: Mẫu prompt cho model 1 lượt (chứa "{question}").
            num_beams: Số beam (model chart-specific).
            max_tiles: Số ô tối đa khi tiling ảnh InternVL.
            loop_repeats: Một đoạn lặp liên tiếp từ chừng này lần thì chặn lặp tiếp (src/mllm/anti_loop.py);
                0 = tắt. Không áp dụng cho InternVL (sinh qua `model.chat`).
            load_in_8bit: Lượng tử hóa 8-bit (bitsandbytes LLM.int8); ưu tiên hơn `load_in_4bit` khi cả hai bật.
            enable_thinking: Chỉ cho họ `qwen3_5`: False = tắt chế độ suy nghĩ `<think>` (mặc định của model là bật).

        Raises:
            ValueError: Họ model không được hỗ trợ.
        """
        super().__init__(model_name=model_name, temperature=temperature, max_tokens=max_tokens)
        if family not in SUPPORTED_FAMILIES:
            raise ValueError(f"Chưa hỗ trợ họ model local '{family}' (hỗ trợ: {SUPPORTED_FAMILIES}).")
        self.family = family
        self.device = device
        self.load_in_4bit = load_in_4bit
        self.load_in_8bit = load_in_8bit
        self.enable_thinking = enable_thinking
        self.max_pixels = max_pixels
        self.dtype_name = dtype
        self.max_memory = max_memory
        self.prompt_template = prompt_template or "{question}"
        self.num_beams = num_beams
        self.max_tiles = max_tiles
        self.loop_repeats = int(loop_repeats or 0)
        self._efficient_sdpa = family == "qwen3_5"     # xem `_run_generate`
        self._model: Any = None
        self._processor: Any = None

    # ------------------------------------------------------------------
    # Thuộc tính / mô tả
    # ------------------------------------------------------------------
    @property
    def supports_multiturn(self) -> bool:
        """ChartInstruct/ChartGemma chỉ nhận 1 câu hỏi + 1 ảnh."""
        return self.family not in SINGLE_TURN_FAMILIES

    @property
    def is_loaded(self) -> bool:
        """Trọng số đã được nạp hay chưa."""
        return self._model is not None

    def describe(self) -> dict[str, Any]:
        """Mô tả cấu hình (ghi vào run_config.json).

        Returns:
            Dict thông tin model.
        """
        info = super().describe()
        info.update(
            family=self.family,
            device=self.device,
            load_in_4bit=self.load_in_4bit,
            load_in_8bit=self.load_in_8bit,
            enable_thinking=self.enable_thinking if self.family == "qwen3_5" else None,
            max_pixels=self.max_pixels,
            dtype=self.dtype_name,
            num_beams=self.num_beams,
            loop_repeats=self.loop_repeats,
        )
        return info

    # ------------------------------------------------------------------
    # Nạp model
    # ------------------------------------------------------------------
    def _common_load_kwargs(self) -> dict[str, Any]:
        """Tham số `from_pretrained` dùng chung (quantization, dtype, device_map).

        Returns:
            Dict tham số.

        Raises:
            RuntimeError: Nếu không có GPU (dự án cấm chạy model trên CPU).
        """
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError(
                "Không tìm thấy GPU CUDA. Model local chỉ được chạy trên GPU (Kaggle/Colab); "
                "hãy bật Accelerator GPU T4 x2 hoặc dùng preset API."
            )
        dtype = _torch_dtype(self.dtype_name)
        kwargs: dict[str, Any] = {**_dtype_kwarg(dtype)}
        if self.load_in_8bit:
            from transformers import BitsAndBytesConfig

            kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
        elif self.load_in_4bit:
            from transformers import BitsAndBytesConfig

            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=dtype,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )
        if self.device in ("auto", "balanced"):
            # "auto" lấp đầy GPU 0 trước; "balanced" chia đều trọng số để mỗi GPU còn chỗ cho activation/KV cache
            kwargs["device_map"] = self.device
            if self.max_memory:
                kwargs["max_memory"] = {int(k) if str(k).isdigit() else k: v for k, v in self.max_memory.items()}
        else:
            kwargs["device_map"] = {"": self.device}
        return kwargs

    def load(self) -> None:
        """Nạp processor + model (gọi tự động ở lần `generate` đầu; gọi tay để đo thời gian nạp)."""
        if self._model is not None:
            return
        kwargs = self._common_load_kwargs()

        if self.family == "qwen2_5_vl":
            from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

            proc_kwargs = {"max_pixels": self.max_pixels} if self.max_pixels else {}
            self._processor = AutoProcessor.from_pretrained(self.model_name, **proc_kwargs)
            self._model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                self.model_name, attn_implementation="sdpa", **kwargs
            ).eval()
        elif self.family == "qwen3_5":
            import transformers
            from transformers import AutoProcessor

            auto_cls = getattr(transformers, "AutoModelForMultimodalLM", None)
            if auto_cls is None:
                raise RuntimeError(
                    f"transformers {transformers.__version__} chưa có AutoModelForMultimodalLM (cần cho Qwen3.5): "
                    "chạy `pip install -U transformers accelerate` (hoặc cài từ nhánh main của GitHub) rồi khởi động lại kernel."
                )
            self._processor = AutoProcessor.from_pretrained(self.model_name)
            self._model = auto_cls.from_pretrained(self.model_name, attn_implementation="sdpa", **kwargs).eval()
        elif self.family == "internvl":
            from transformers import AutoModel, AutoTokenizer

            self._processor = AutoTokenizer.from_pretrained(self.model_name, trust_remote_code=True, use_fast=False)
            self._model = AutoModel.from_pretrained(
                self.model_name, trust_remote_code=True, low_cpu_mem_usage=True, use_flash_attn=False, **kwargs
            ).eval()
        elif self.family == "llava_chartinstruct":
            from transformers import AutoProcessor, LlavaForConditionalGeneration

            self._processor = AutoProcessor.from_pretrained(self.model_name)
            self._model = LlavaForConditionalGeneration.from_pretrained(self.model_name, **kwargs).eval()
            vcfg = getattr(self._model.config, "vision_config", None)
            if getattr(self._processor, "patch_size", None) is None:
                ps = getattr(vcfg, "patch_size", 14)
                depths = getattr(vcfg, "depths", None)
                if depths:
                    # Donut-Swin / Swin (ChartInstruct): mỗi stage sau giảm 2x độ phân giải -> stride = patch_size * 2^(len(depths)-1)
                    ps = ps * (2 ** (len(depths) - 1))
                self._processor.patch_size = ps
            if getattr(self._processor, "vision_feature_select_strategy", None) is None:
                self._processor.vision_feature_select_strategy = getattr(
                    self._model.config, "vision_feature_select_strategy", "default"
                )
        elif self.family == "paligemma":
            from transformers import AutoProcessor, PaliGemmaForConditionalGeneration

            self._processor = AutoProcessor.from_pretrained(self.model_name)
            self._model = PaliGemmaForConditionalGeneration.from_pretrained(self.model_name, **kwargs).eval()

    def unload(self) -> None:
        """Giải phóng model khỏi GPU (dùng giữa các thí nghiệm trong cùng notebook)."""
        import gc

        self._model = None
        self._processor = None
        gc.collect()
        try:
            import torch

            torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass

    @property
    def _input_device(self) -> Any:
        """Thiết bị đặt tensor đầu vào (GPU của lớp embedding khi chia nhiều GPU)."""
        return getattr(self._model, "device", None) or self.device

    # ------------------------------------------------------------------
    # Sinh văn bản
    # ------------------------------------------------------------------
    def _gen_kwargs(
        self, temperature: float, max_new_tokens: int, stop: list[str] | None, tokenizer: Any, prompt_len: int = 0
    ) -> dict[str, Any]:
        """Tham số `model.generate` chung (greedy khi temperature = 0, stop_strings nếu có).

        Args:
            temperature: Nhiệt độ.
            max_new_tokens: Số token sinh tối đa.
            stop: Chuỗi dừng.
            tokenizer: Tokenizer (cần cho stop_strings).
            prompt_len: Số token của prompt (cần khi `stop_at_code_end`).

        Returns:
            Dict tham số.
        """
        kw: dict[str, Any] = {"max_new_tokens": max_new_tokens}
        if temperature > 0:
            kw.update(do_sample=True, temperature=temperature)
        else:
            kw.update(do_sample=False, num_beams=self.num_beams)
        if stop and tokenizer is not None:
            kw.update(stop_strings=[s for s in stop if s.strip()], tokenizer=tokenizer)
        if self.stop_at_code_end and tokenizer is not None:
            from transformers import StoppingCriteriaList

            kw["stopping_criteria"] = StoppingCriteriaList([CodeBlockStop(tokenizer, prompt_len)])
        if self.loop_repeats:
            from transformers import LogitsProcessorList

            kw["logits_processor"] = LogitsProcessorList([BreakRepetition(self.loop_repeats)])
        return kw

    def generate(
        self,
        messages: list[MultimodalMessage],
        temperature: float | None = None,
        max_tokens: int | None = None,
        stop: list[str] | None = None,
    ) -> str:
        """Sinh phản hồi; tự thu nhỏ ảnh và thử lại khi tràn VRAM.

        Args:
            messages: Hội thoại.
            temperature: Nhiệt độ.
            max_tokens: Số token sinh tối đa.
            stop: Chuỗi dừng.

        Returns:
            Văn bản phản hồi (đã cắt tại chuỗi dừng).

        Raises:
            torch.cuda.OutOfMemoryError: Nếu vẫn OOM sau 2 lần thu nhỏ ảnh.
        """
        import torch

        start = time.perf_counter()
        self.load()
        temp = self.temperature if temperature is None else temperature
        max_new = self.max_tokens if max_tokens is None else max_tokens
        msgs = list(messages)
        for attempt in range(3):
            try:
                if self.family in _QWEN_CHAT_FAMILIES:
                    text, usage = self._generate_qwen25_vl(msgs, temp, max_new, stop)
                elif self.family == "internvl":
                    text, usage = self._generate_internvl(msgs, temp, max_new, stop)
                else:
                    text, usage = self._generate_single_turn(msgs, temp, max_new)
                break
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if attempt == 2:
                    raise
                msgs = [MultimodalMessage(m.role, m.text, _downscale(m.images, 0.7)) for m in msgs]
        usage.update(latency_sec=round(time.perf_counter() - start, 3), oom_retries=attempt)
        self.last_usage = usage
        return apply_stop_sequences(text, stop).strip()

    def _generate_qwen25_vl(
        self, messages: list[MultimodalMessage], temperature: float, max_new_tokens: int, stop: list[str] | None
    ) -> tuple[str, dict[str, Any]]:
        """Suy luận Qwen2.5-VL / Qwen3.5: dựng chat template với ảnh đặt trước văn bản trong mỗi lượt.

        Qwen3.5: tắt thinking qua `enable_thinking` của chat template, giới hạn pixel ảnh bằng `max_pixels` (tự thu nhỏ),
        và xóa khối `<think>...</think>` còn sót trong phản hồi.

        Args:
            messages: Hội thoại.
            temperature: Nhiệt độ.
            max_new_tokens: Số token sinh tối đa.
            stop: Chuỗi dừng.

        Returns:
            (văn bản, usage).
        """
        import torch

        chat: list[dict[str, Any]] = []
        images: list[Image.Image] = []
        for msg in messages:
            content: list[dict[str, Any]] = []
            for img in msg.images:
                content.append({"type": "image"})
                images.append(img.convert("RGB"))
            content.append({"type": "text", "text": msg.text})
            chat.append({"role": msg.role, "content": content})

        template_kw: dict[str, Any] = {}
        if self.family == "qwen3_5":
            template_kw["enable_thinking"] = self.enable_thinking
            if self.max_pixels:
                images = _cap_pixels(images, self.max_pixels)
        prompt = self._processor.apply_chat_template(chat, tokenize=False, add_generation_prompt=True, **template_kw)
        inputs = self._processor(text=[prompt], images=images or None, padding=True, return_tensors="pt").to(self._input_device)
        kw = self._gen_kwargs(temperature, max_new_tokens, stop, self._processor.tokenizer, int(inputs.input_ids.shape[1]))
        with torch.inference_mode():
            out = self._run_generate(inputs, kw)
        trimmed = out[:, inputs.input_ids.shape[1]:]
        text = self._processor.batch_decode(trimmed, skip_special_tokens=True)[0]
        if self.family == "qwen3_5":
            text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
        usage = {"prompt_tokens": int(inputs.input_ids.shape[1]), "completion_tokens": int(trimmed.shape[1]), "n_images": len(images)}
        if "logits_processor" in kw:
            usage["loop_blocks"] = kw["logits_processor"][0].blocked
        return text, usage

    def _run_generate(self, inputs: Any, kw: dict[str, Any]) -> Any:
        """Gọi `model.generate`; với Qwen3.5 thì nhân đủ đầu key/value và cấm backend SDPA "MATH".

        Đo trên Kaggle T4 (torch 2.11): dù `attn_implementation="sdpa"`, lớp full-attention của Qwen3.5 vẫn chạy
        bằng "MATH" (dựng ma trận N×N float32, VRAM tăng theo bình phương độ dài prompt nên agent bị tràn) vì số đầu
        key/value khác số đầu query (xem `_expanded_gqa`). Nếu PyTorch vẫn báo không có backend nào chạy được thì
        quay về mặc định cho các lượt sau.

        Args:
            inputs: Đầu vào đã qua processor.
            kw: Tham số sinh.

        Returns:
            Tensor token đầu ra.
        """
        if self._efficient_sdpa:
            import torch
            from torch.nn.attention import SDPBackend, sdpa_kernel

            try:
                with _expanded_gqa(), sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
                    return self._model.generate(**inputs, **kw)
            except torch.cuda.OutOfMemoryError:
                raise
            except RuntimeError as exc:
                if "No available kernel" not in str(exc):
                    raise
                print(f"[local_vlm] Không dùng được SDPA tiết kiệm bộ nhớ, quay về mặc định: {exc}")
                self._efficient_sdpa = False
        return self._model.generate(**inputs, **kw)

    def _internvl_pixels(self, images: list[Image.Image]) -> tuple[Any, list[int]]:
        """Tiền xử lý danh sách ảnh cho InternVL (tiling + chuẩn hóa).

        Args:
            images: Danh sách ảnh.

        Returns:
            (tensor pixel_values ghép, số ô của từng ảnh).
        """
        import numpy as np
        import torch

        all_tiles = []
        counts = []
        dtype = _torch_dtype(self.dtype_name)
        mean = np.array(_IMAGENET_MEAN, dtype=np.float32)
        std = np.array(_IMAGENET_STD, dtype=np.float32)
        for img in images:
            tiles = internvl_dynamic_preprocess(img.convert("RGB"), max_num=self.max_tiles)
            counts.append(len(tiles))
            for t in tiles:
                arr = (np.asarray(t, dtype=np.float32) / 255.0 - mean) / std
                all_tiles.append(torch.from_numpy(arr.transpose(2, 0, 1)))
        pixel_values = torch.stack(all_tiles).to(dtype).to(self._input_device)
        return pixel_values, counts

    def _generate_internvl(
        self, messages: list[MultimodalMessage], temperature: float, max_new_tokens: int, stop: list[str] | None
    ) -> tuple[str, dict[str, Any]]:
        """Suy luận InternVL3/Vintern qua `model.chat` với history (q, a) và thẻ <image> cho từng ảnh.

        System message được đặt vào `model.system_message`; các lượt user liên tiếp được gộp.

        Args:
            messages: Hội thoại.
            temperature: Nhiệt độ.
            max_new_tokens: Số token sinh tối đa.
            stop: Chuỗi dừng (cắt hậu kỳ).

        Returns:
            (văn bản, usage).
        """
        system = "\n\n".join(m.text for m in messages if m.role == "system")
        turns: list[list[str]] = []  # [[user_text, assistant_text]]
        images: list[Image.Image] = []
        for m in messages:
            if m.role == "system":
                continue
            if m.role == "user":
                text = "<image>\n" * len(m.images) + m.text
                images.extend(m.images)
                if turns and turns[-1][1] is None:
                    turns[-1][0] += "\n\n" + text
                else:
                    turns.append([text, None])
            else:
                if not turns:
                    turns.append(["", None])
                turns[-1][1] = m.text
        if not turns or turns[-1][1] is not None:
            turns.append(["Continue.", None])
        history = [(q, a) for q, a in turns[:-1]]
        question = turns[-1][0]
        pixel_values, counts = self._internvl_pixels(images) if images else (None, None)
        gen_cfg = {"max_new_tokens": max_new_tokens, "do_sample": temperature > 0}
        if temperature > 0:
            gen_cfg["temperature"] = temperature
        old_system = getattr(self._model, "system_message", None)
        if system:
            self._model.system_message = system
        try:
            text = self._model.chat(
                self._processor, pixel_values, question, gen_cfg,
                history=history or None, return_history=False, num_patches_list=counts,
            )
        finally:
            if system and old_system is not None:
                self._model.system_message = old_system
        return text, {"n_images": len(images), "n_tiles": sum(counts or [])}

    def _generate_single_turn(self, messages: list[MultimodalMessage], temperature: float, max_new_tokens: int) -> tuple[str, dict[str, Any]]:
        """Suy luận model chart-specific 1 lượt (ChartInstruct / ChartGemma).

        Lấy văn bản của lượt user cuối cùng làm câu hỏi (đặt vào `prompt_template`) và ảnh đầu tiên.

        Args:
            messages: Hội thoại (chỉ dùng lượt user cuối + ảnh đầu).
            temperature: Nhiệt độ.
            max_new_tokens: Số token sinh tối đa.

        Returns:
            (văn bản, usage).

        Raises:
            ValueError: Nếu không có ảnh.
        """
        import torch

        user_msgs = [m for m in messages if m.role == "user"]
        question = user_msgs[-1].text if user_msgs else ""
        image = next((img for m in messages for img in m.images), None)
        if image is None:
            raise ValueError("Model chart-specific cần đúng 1 ảnh biểu đồ.")
        prompt = self.prompt_template.format(question=question.strip())
        inputs = self._processor(text=prompt, images=image.convert("RGB"), return_tensors="pt")
        dtype = _torch_dtype(self.dtype_name)
        inputs = {k: (v.to(self._input_device, dtype=dtype) if k == "pixel_values" else v.to(self._input_device)) for k, v in inputs.items()}
        kw = self._gen_kwargs(temperature, max_new_tokens, None, None)
        with torch.inference_mode():
            out = self._model.generate(**inputs, **kw)
        plen = inputs["input_ids"].shape[1]
        text = self._processor.batch_decode(out[:, plen:], skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
        return text, {"prompt_tokens": int(plen), "completion_tokens": int(out.shape[1] - plen), "n_images": 1}
