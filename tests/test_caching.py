"""Kiểm tra cache metadata theo ảnh, cache kết quả tool và log chi tiết (MLLM giả, không nạp model nào).

Usage:
    python tests/run_tests.py caching
    python -m pytest tests/test_caching.py -q
"""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
from pathlib import Path

from PIL import Image

from src.agent import ChartAgent, ChartAgentConfig
from src.data.chartqa_vn import ChartQASample
from src.tools.tracing import (TOOL_REGISTRY, capture_tool_calls, chart_tool, configure_tool_cache, emit_visual,
                               tool_cache_stats)
from tests.fakes import ScriptedMLLM

IMG = Image.new("RGB", (300, 200), "white")
META_ANNOTATED = '{"chart_type": "bar_vertical", "annotation_type": "annotated", "title": "T"}'
META_UNANNOTATED = '{"chart_type": "bar_vertical", "annotation_type": "unannotated"}'


def _purposes(out) -> list[str]:
    """Mục đích các lượt gọi MLLM của một mẫu."""
    return [c["purpose"] for c in out.trace["mllm_calls"]]


def _metadata_stage(out) -> dict:
    """Stage "metadata" trong trace."""
    return next(s for s in out.trace["stages"] if s["name"] == "metadata")


def test_metadata_cached_per_image_and_persisted() -> None:
    """Câu thứ hai cùng ảnh không gọi lại metadata; cache đọc lại từ đĩa; đổi prompt hoặc đổi ảnh thì trượt."""
    with tempfile.TemporaryDirectory() as tmp:
        cfg = ChartAgentConfig(lang="vi", question_classifier="rule", metadata_cache_path=f"{tmp}/meta.jsonl")
        mllm = ScriptedMLLM([META_ANNOTATED, "My final answer is 12", "My final answer is 13"])
        agent = ChartAgent(mllm, config=cfg)
        first = agent.run(IMG, "A?", sample_id="q1")
        second = agent.run(IMG, "B?", sample_id="q2")
        assert _purposes(first) == ["metadata", "direct_answer"] and _purposes(second) == ["direct_answer"]
        assert _metadata_stage(first)["cache_hit"] is False
        stage = _metadata_stage(second)
        assert stage["cache_hit"] is True and stage["cached_from"] == "q1" and stage["cached_calls"]
        assert second.metadata == first.metadata and second.answer == "13"
        assert agent.cache_stats["hits"] == 1 and agent.cache_stats["stores"] == 1

        # Phiên khác (agent mới) đọc lại từ JSONL
        again = ChartAgent(ScriptedMLLM(["My final answer is 14"]), config=cfg).run(IMG, "C?", sample_id="q3")
        assert _purposes(again) == ["direct_answer"] and again.metadata == first.metadata

        # Ảnh khác -> trích lại
        other = Image.new("RGB", (300, 200), "black")
        out = ChartAgent(ScriptedMLLM([META_ANNOTATED, "My final answer is 1"]), config=cfg).run(other, "D?", sample_id="q4")
        assert _purposes(out) == ["metadata", "direct_answer"]

        # Đổi prompt metadata -> namespace khác -> trích lại
        changed = ChartAgentConfig(lang="vi", question_classifier="rule", metadata_cache_path=cfg.metadata_cache_path,
                                   metadata_prompt="PROMPT MỚI")
        out = ChartAgent(ScriptedMLLM([META_ANNOTATED, "My final answer is 2"]), config=changed).run(IMG, "E?", sample_id="q5")
        assert _purposes(out) == ["metadata", "direct_answer"]


def test_metadata_prompt_override_and_no_retry() -> None:
    """Prompt ghi đè tới đúng MLLM; retry_chart_type=False không hỏi lại chart_type."""
    mllm = ScriptedMLLM(['{"annotation_type": "annotated"}', "My final answer is 5"])
    cfg = ChartAgentConfig(lang="vi", question_classifier="rule", metadata_prompt="PROMPT 00B", retry_chart_type=False)
    out = ChartAgent(mllm, config=cfg).run(IMG, "A?", sample_id="p1")
    assert mllm.calls[0][-1].text == "PROMPT 00B"
    assert _purposes(out) == ["metadata", "direct_answer"] and out.metadata["chart_type"] == ""


def test_tool_results_cached_per_image() -> None:
    """Gọi lại cùng tool/ảnh/tham số: lấy từ cache, phát lại ảnh kiểm chứng; LRU theo ảnh; tool rẻ không cache."""
    runs: list[int] = []

    @chart_tool("universal")
    def _fake_detect(image: Image.Image, factor: int = 1) -> dict:
        runs.append(factor)
        emit_visual(image.copy(), "kiểm chứng")
        return {"boxes": [factor, image.width]}

    try:
        from src.tools import arithmetic

        configure_tool_cache(False)
        configure_tool_cache(True, max_images=2)
        with capture_tool_calls() as log:
            a = _fake_detect(IMG, 2)
            a["boxes"].append(999)          # sửa kết quả trả về không được làm hỏng cache
            b = _fake_detect(IMG, 2)
            _fake_detect(IMG, 3)            # tham số khác -> chạy lại
            arithmetic(1, 2, "sum")
            arithmetic(1, 2, "sum")
        assert runs == [2, 3] and b == {"boxes": [2, 300]}
        assert [c.cache_hit for c in log.calls] == [False, True, False, False, False]
        assert len(log.emitted) == 3 and log.calls[1].visuals[0][0] == "kiểm chứng"
        assert log.calls[1].to_dict()["cache_hit"] is True
        stats = tool_cache_stats()
        assert stats["hits"] == 1 and stats["stores"] == 2

        with capture_tool_calls() as log:   # hai ảnh mới đẩy ảnh đầu ra khỏi cache (max_images=2)
            _fake_detect(Image.new("RGB", (10, 10), "red"), 2)
            _fake_detect(Image.new("RGB", (10, 10), "blue"), 2)
            _fake_detect(IMG, 2)
        assert not any(c.cache_hit for c in log.calls) and tool_cache_stats()["evicted_images"] >= 1
    finally:
        configure_tool_cache(False)
        TOOL_REGISTRY.pop("_fake_detect", None)


def test_runner_full_log_and_cache_stats() -> None:
    """run_experiment(log_detail="full"): in đủ đầu ảnh / câu hỏi / bước / tool, ghi run.log và cache_stats.json."""
    import src.experiments.runner as runner
    import src.tools.models_loader as loader

    step = 'THOUGHT 0: tính.\nACTION 0:\n```python\nprint(arithmetic(30, 120, "percentage"))\n```'
    replies = [META_UNANNOTATED, step, "THOUGHT 1: xong.\nANSWER: 25\nTERMINATE",
               step, "THOUGHT 1: xong.\nANSWER: 25\nTERMINATE"]
    original, registry = runner.get_mllm, loader._GLOBAL_REGISTRY
    with tempfile.TemporaryDirectory() as tmp:
        img_path = Path(tmp) / "c.png"
        IMG.save(img_path)
        samples = [ChartQASample(sample_id=f"s{i}", image_path=str(img_path), query="Bao nhiêu phần trăm?", label="25",
                                 source="bar_chart", lang="vi") for i in range(2)]
        mllm = ScriptedMLLM(list(replies))
        runner.get_mllm = lambda key, cfg, **kw: mllm
        screen = io.StringIO()
        try:
            with contextlib.redirect_stdout(screen):
                out_dir = runner.run_experiment(
                    "E6_chartagent", samples, out_root=tmp, model="fake", lang="vi", log_detail="full", demo_samples=0,
                    overrides={"agent": {"two_step_metadata": False, "question_classifier": "rule", "tool_cache": True,
                                         "metadata_cache_path": f"{tmp}/meta.jsonl"}})
        finally:
            runner.get_mllm = original
            loader._GLOBAL_REGISTRY = registry
            configure_tool_cache(False)
        log = (out_dir / "run.log").read_text(encoding="utf-8")
        for text in ("### Ảnh 1/1: c.png", "[2/2] s1 (câu 2/2 của ảnh)", "CACHE MISS", "CACHE HIT", "METADATA:",
                     "arithmetic(", "OBSERVATION gửi model:", "cache metadata:"):
            assert text in log, text
        assert "CACHE HIT" in screen.getvalue()
        stats = json.loads((out_dir / "cache_stats.json").read_text(encoding="utf-8"))
        assert stats["metadata_cache"]["hits"] == 1 and stats["tool_cache"]["enabled"] is True
        preds = (out_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
        assert [json.loads(p)["correct"] for p in preds] == [True, True]


def test_failed_llm_call_logs_error_and_split_device_kept() -> None:
    """Lượt gọi lỗi in ra lỗi (không in "Nones"); `assign_devices` giữ nguyên model chia nhiều GPU."""
    from src.agent.trace import TraceRecorder
    from src.experiments import environment

    screen = io.StringIO()
    with contextlib.redirect_stdout(screen):
        rec = TraceRecorder("s", None, echo="full")
        rec.log_mllm_call("react_step_2", "", {"error": "OutOfMemoryError: hết VRAM"}, n_images=3)
    text = screen.getvalue()
    assert "LỖI (3 ảnh): OutOfMemoryError" in text and "None" not in text

    original = environment.gpu_report
    environment.gpu_report = lambda: ["cuda:0", "cuda:1"]
    try:
        cfg = {"models": {"m": {"device": "balanced"}, "n": {"device": "cuda:1"}}}
        assert environment.assign_devices(cfg, "m")["models"]["m"]["device"] == "balanced"
        assert environment.assign_devices(cfg, "n")["models"]["n"]["device"] == "cuda:0"
    finally:
        environment.gpu_report = original
