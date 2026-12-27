"""Kiểm tra offline (không nạp model) phần Qwen3.5-9B 8-bit: preset, family, giới hạn pixel, prompt metadata ViChartX."""

from PIL import Image

from src.config import load_project_config
from src.mllm.base import build_mllm
from src.mllm.local_vlm import SUPPORTED_FAMILIES, LocalHFVLMClient, _cap_pixels
from src.prompts.metadata_prompt import (
    CHART_TYPE_LINE_VICHARTX_VI,
    METADATA_EXTRACTION_PROMPT_VI,
    build_metadata_prompt,
)

VICHARTX_LABELS = ("bar_vertical", "bar_horizontal", "bar_stacked", "line", "area", "combination",
                   "pie", "radar", "rose", "treemap", "box", "heatmap")


def test_qwen35_preset_builds_without_loading():
    cfg = load_project_config()
    mllm = build_mllm("qwen35_9b_8bit_local", cfg)
    assert isinstance(mllm, LocalHFVLMClient) and "qwen3_5" in SUPPORTED_FAMILIES
    info = mllm.describe()
    assert info["load_in_8bit"] is True and info["enable_thinking"] is False
    assert info["loop_repeats"] == 10          # giữ cơ chế chặn lặp token
    assert not mllm.is_loaded


def test_qwen35_4bit_preset_builds_without_loading():
    cfg = load_project_config()
    mllm = build_mllm("qwen35_9b_4bit_local", cfg)
    assert isinstance(mllm, LocalHFVLMClient)
    info = mllm.describe()
    assert info["load_in_4bit"] is True and info["load_in_8bit"] is False
    assert info["enable_thinking"] is False and info["loop_repeats"] == 10
    assert not mllm.is_loaded


def test_cap_pixels_keeps_ratio_and_small_images():
    big, small = Image.new("RGB", (4000, 2000)), Image.new("RGB", (100, 100))
    out_big, out_small = _cap_pixels([big, small], 1_000_000)
    assert out_big.size[0] * out_big.size[1] <= 1_000_000
    assert abs(out_big.size[0] / out_big.size[1] - 2.0) < 0.02
    assert out_small.size == (100, 100)


def test_vichartx_labels_in_base_prompt_and_one_line():
    assert "\n" not in CHART_TYPE_LINE_VICHARTX_VI        # `_key_line` của chế độ hai lượt chỉ lấy một dòng
    for label in VICHARTX_LABELS:
        assert f'"{label}"' in METADATA_EXTRACTION_PROMPT_VI
    assert '"candlestick"' not in METADATA_EXTRACTION_PROMPT_VI    # không thuộc ViChartX


def test_vocabulary_path_still_replaces_chart_type_line():
    prompt = build_metadata_prompt("vi", with_vocabulary=True)
    assert CHART_TYPE_LINE_VICHARTX_VI not in prompt and "Bước 0. ĐỌC TRỤC" in prompt


def test_orchestrator_can_skip_chart_type_retry():
    from src.agent.orchestrator import ChartOrchestrator
    from tests.fakes import ScriptedMLLM

    img = Image.new("RGB", (64, 64), "white")
    no_type = '{"title": "T", "annotation_type": "unannotated"}'      # JSON thiếu chart_type

    def run(retry):
        mllm = ScriptedMLLM([no_type, '{"chart_type": "line"}'])
        o = ChartOrchestrator(mllm, lang="vi", retry_chart_type=retry)
        return o.extract_metadata(img, None), len(mllm.calls)

    meta, n = run(True)
    assert n == 2 and meta["chart_type_canonical"] == "line"          # hành vi gốc: hỏi lại chart_type
    meta, n = run(False)
    assert n == 1 and meta["chart_type"] == "" and meta["chart_type_canonical"] == "other"                # tắt: chỉ một lượt metadata


def test_qwen35_generate_forbids_math_sdpa_and_falls_back():
    """Qwen3.5 sinh trong `sdpa_kernel` không có MATH; không có backend thì quay về mặc định; lỗi khác vẫn ném."""
    import contextlib
    import sys
    import types

    active: list = []

    @contextlib.contextmanager
    def fake_sdpa_kernel(backends):
        active.append(backends)
        try:
            yield
        finally:
            active.pop()

    class FakeOOM(RuntimeError):
        pass

    torch = types.ModuleType("torch")
    torch.cuda = types.SimpleNamespace(OutOfMemoryError=FakeOOM)
    attention = types.ModuleType("torch.nn.attention")
    attention.sdpa_kernel = fake_sdpa_kernel
    attention.SDPBackend = types.SimpleNamespace(FLASH_ATTENTION="flash", EFFICIENT_ATTENTION="efficient", MATH="math")
    def sdpa(query, key, value, **kwargs):
        return key.shape, value.shape, kwargs

    class FakeTensor:
        def __init__(self, *shape):
            self.shape = shape

        def repeat_interleave(self, n, dim):
            shape = list(self.shape)
            shape[dim] *= n
            return FakeTensor(*shape)

    torch.nn = types.ModuleType("torch.nn")
    torch.nn.functional = types.SimpleNamespace(scaled_dot_product_attention=sdpa)
    fakes = {"torch": torch, "torch.nn": torch.nn, "torch.nn.attention": attention}

    class FakeModel:
        def __init__(self, error: Exception | None = None):
            self.error, self.seen = error, []

        def generate(self, **kwargs):
            self.seen.append(list(active))
            q, kv = FakeTensor(1, 16, 5, 8), FakeTensor(1, 4, 5, 8)
            self.attention = torch.nn.functional.scaled_dot_product_attention(q, kv, kv, enable_gqa=True)
            if active and self.error is not None:
                raise self.error
            return "ok"

    cfg = load_project_config()
    saved = {name: sys.modules.get(name) for name in fakes}
    sys.modules.update(fakes)
    try:
        def run(error=None):
            mllm = build_mllm("qwen35_9b_4bit_local", cfg)
            mllm._model = FakeModel(error)
            return mllm, mllm._run_generate({}, {})

        mllm, out = run()
        assert out == "ok" and mllm._model.seen == [[["flash", "efficient"]]]
        assert mllm._model.attention == ((1, 16, 5, 8), (1, 16, 5, 8), {})     # đủ 16 đầu, bỏ enable_gqa
        assert torch.nn.functional.scaled_dot_product_attention is sdpa        # trả lại hàm gốc

        mllm, out = run(RuntimeError("No available kernel. Aborting execution."))
        assert out == "ok" and mllm._model.seen[-1] == [] and not mllm._efficient_sdpa

        for error in (FakeOOM("CUDA out of memory"), RuntimeError("lỗi khác")):
            try:
                run(error)
                raise AssertionError("phải ném lỗi")
            except type(error) as exc:
                assert exc is error
    finally:
        for name, module in saved.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


def test_expanded_gqa_matches_native_gqa_on_cpu():
    """Với torch thật (CPU, tensor nhỏ, không model): nhân key/value cho kết quả y như `enable_gqa` gốc."""
    try:
        import torch
    except ImportError:
        return
    from src.mllm.local_vlm import _expanded_gqa

    gen = torch.Generator().manual_seed(0)
    query = torch.randn(1, 16, 7, 8, generator=gen)
    key, value = torch.randn(1, 4, 7, 8, generator=gen), torch.randn(1, 4, 7, 8, generator=gen)
    original = torch.nn.functional.scaled_dot_product_attention
    native = original(query, key, value, is_causal=True, enable_gqa=True)
    with _expanded_gqa():
        expanded = torch.nn.functional.scaled_dot_product_attention(query, key, value, is_causal=True, enable_gqa=True)
    assert torch.allclose(native, expanded, atol=1e-5)
    assert torch.nn.functional.scaled_dot_product_attention is original


def test_generation_stops_when_first_code_block_closes():
    """Tiêu chí dừng chỉ bật khi khối code đã đóng; câu trả lời không có code thì không bị cắt."""
    import sys
    import types

    from src.mllm.local_vlm import CodeBlockStop

    torch = types.ModuleType("torch")
    torch.bool = bool
    torch.tensor = lambda data, dtype=None, device=None: data

    class Row(list):
        device = "cpu"

    class Ids(list):
        device = "cpu"

    class CharTokenizer:                 # mỗi "token" là một đoạn chữ
        def decode(self, ids):
            return "".join(ids)

    def done(*tokens):
        ids = Ids([Row(["PROMPT ```python\nx\n```", *tokens])])      # prompt có sẵn khối code đóng
        return CodeBlockStop(CharTokenizer(), prompt_len=1)(ids, None)[0]

    saved = sys.modules.get("torch")
    sys.modules["torch"] = torch
    try:
        assert not done("THOUGHT: a\n", "```", "python\n", "print(1)\n")     # mới mở
        assert done("THOUGHT: a\n", "```", "python\n", "print(1)\n", "```")    # vừa đóng
        assert not done("Trả lời ```42``` nhé", "`")                             # ``` giữa câu
        assert not done("ANSWER: 3\n", "TERMINATE")
    finally:
        if saved is None:
            sys.modules.pop("torch", None)
        else:
            sys.modules["torch"] = saved
