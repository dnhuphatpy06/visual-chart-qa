"""Adapter chạy Open-source MLLM trực tiếp trên GPU Kaggle/Colab (Qwen2.5-VL, InternVL3, Vintern)."""

from __future__ import annotations

from typing import Any

from src.mllm.base import BaseMLLM, MultimodalMessage


class LocalHFVLMClient(BaseMLLM):
    """Chạy các VLM mã nguồn mở mạnh tiếng Việt trên GPU local với tùy chọn lượng tử hóa 4-bit."""

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-VL-7B-Instruct",
        family: str = "qwen2_5_vl",
        device: str = "cuda:0",
        load_in_4bit: bool = True,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ):
        super().__init__(model_name=model_name, temperature=temperature, max_tokens=max_tokens)
        self.family = family
        self.device = device
        self.load_in_4bit = load_in_4bit
        self._model: Any = None
        self._processor: Any = None

    def _lazy_load(self) -> None:
        if self._model is not None:
            return

        import torch
        from transformers import AutoProcessor, BitsAndBytesConfig

        quant_cfg = None
        if self.load_in_4bit and torch.cuda.is_available():
            quant_cfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )

        if self.family == "qwen2_5_vl":
            from transformers import Qwen2_5_VLForConditionalGeneration

            self._processor = AutoProcessor.from_pretrained(self.model_name)
            self._model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                self.model_name,
                quantization_config=quant_cfg,
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                device_map={"": self.device} if torch.cuda.is_available() else "cpu",
            )
            return

        if self.family == "internvl":
            from transformers import AutoModel, AutoTokenizer

            self._processor = AutoTokenizer.from_pretrained(self.model_name, trust_remote_code=True)
            self._model = AutoModel.from_pretrained(
                self.model_name,
                quantization_config=quant_cfg,
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                device_map={"": self.device} if torch.cuda.is_available() else "cpu",
                trust_remote_code=True,
            ).eval()
            return

        raise ValueError(f"Chưa hỗ trợ họ model local '{self.family}'.")

    def generate(
        self,
        messages: list[MultimodalMessage],
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str:
        self._lazy_load()
        temp = self.temperature if temperature is None else temperature
        max_new = self.max_tokens if max_tokens is None else max_tokens

        if self.family == "qwen2_5_vl":
            return self._generate_qwen25_vl(messages, temp, max_new)
        if self.family == "internvl":
            return self._generate_internvl(messages, temp, max_new)
        raise ValueError(f"Chưa hỗ trợ họ model local '{self.family}'.")

    def _generate_qwen25_vl(
        self,
        messages: list[MultimodalMessage],
        temperature: float,
        max_new_tokens: int,
    ) -> str:
        import torch

        chat_messages: list[dict[str, Any]] = []
        all_images = []
        for msg in messages:
            if not msg.images:
                chat_messages.append({"role": msg.role, "content": [{"type": "text", "text": msg.text}]})
            else:
                content: list[dict[str, Any]] = []
                for img in msg.images:
                    content.append({"type": "image"})
                    all_images.append(img.convert("RGB"))
                content.append({"type": "text", "text": msg.text})
                chat_messages.append({"role": msg.role, "content": content})

        prompt_text = self._processor.apply_chat_template(
            chat_messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self._processor(
            text=[prompt_text],
            images=all_images if all_images else None,
            padding=True,
            return_tensors="pt",
        ).to(self._model.device)

        gen_kwargs: dict[str, Any] = {"max_new_tokens": max_new_tokens}
        if temperature > 0:
            gen_kwargs.update({"do_sample": True, "temperature": temperature})
        else:
            gen_kwargs.update({"do_sample": False})

        with torch.inference_mode():
            output_ids = self._model.generate(**inputs, **gen_kwargs)

        trimmed = [out[len(inp):] for inp, out in zip(inputs.input_ids, output_ids)]
        return self._processor.batch_decode(trimmed, skip_special_tokens=True)[0].strip()

    def _generate_internvl(
        self,
        messages: list[MultimodalMessage],
        temperature: float,
        max_new_tokens: int,
    ) -> str:
        """Khung gọi suy luận cho InternVL3 / Vintern-3B (cần bổ sung dynamic_preprocess khi chạy)."""
        raise NotImplementedError(
            "TODO: Bổ sung hàm dynamic_preprocess tiling ảnh của InternVL3/Vintern-3B trước khi chạy "
            "(hoặc dùng preset qwen25_vl_7b_local đã cài sẵn đầy đủ ở trên)."
        )
