"""Kiểm tra luồng ChartAgent / ReAct / baseline / runner bằng MLLM giả (ScriptedMLLM).

Chỉ dùng tool thuần Python (arithmetic, crop, zoom): KHÔNG gọi OCR/SAM hay model nào.

Usage:
    python -m pytest tests/test_agent_offline.py -q
    python tests/run_tests.py
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from PIL import Image

from src.agent import ChartAgent, ChartAgentConfig, ReActAgent
from src.baselines import DirectBaseline
from src.data.chartqa_vn import ChartQASample
from tests.fakes import ScriptedMLLM

IMG = Image.new("RGB", (300, 200), "white")
META_UNANNOTATED = '```json\n{"chart_type": "stacked bar chart", "legend": ["A", "B"], "annotation_type": "unannotated"}\n```'


def test_agent_loop_with_error_recovery() -> None:
    """Vòng agent: bước 1 chạy tool, bước 2 lỗi code (tự sửa), bước 3 trả lời; câu trả lời bịa sau ACTION bị bỏ."""
    mllm = ScriptedMLLM([
        META_UNANNOTATED,
        '{"question_type": "numeric"}',
        'THOUGHT 0: compute.\nACTION 0:\n```python\nprint(arithmetic(30, 120, "percentage"))\n```\nOBSERVATION: 99\nANSWER: 99 TERMINATE',
        "THOUGHT 1: bad\nACTION 1:\n```python\ny = undefined_var + 1\n```",
        "THOUGHT 2: done.\nANSWER: 25.0\nTERMINATE",
    ])
    with tempfile.TemporaryDirectory() as tmp:
        out = ChartAgent(mllm, config=ChartAgentConfig(lang="en", max_steps=5)).run(IMG, "What % is A?", sample_id="t1", artifacts_dir=tmp)
    assert out.answer == "25.0" and out.route == "agent_loop"
    steps = out.trace["steps"]
    # OBSERVATION/ANSWER bịa sau ACTION đã bị cắt (bởi stop sequence hoặc truncate_after_first_action)
    assert steps[0]["stdout"].strip() == "25.0" and "ANSWER" not in steps[0]["reply_used"]
    assert steps[1]["event"] == "exec_error" and "undefined_var" in steps[1]["error"]
    names = [s["name"] for s in out.trace["stages"]]
    assert {"metadata", "question_type", "routing", "icl"} <= set(names)


def test_fallback_and_direct_routes() -> None:
    """FALLBACK -> trả lời bằng MLLM gốc; biểu đồ có in số -> định tuyến trả lời trực tiếp."""
    mllm = ScriptedMLLM(['{"chart_type": "pie chart", "annotation_type": "unannotated"}', '{"question_type": "numeric"}',
                         "THOUGHT 0: unreliable.\nFALLBACK: cannot find slice", "Step... My final answer is 40%"])
    out = ChartAgent(mllm, config=ChartAgentConfig(question_classifier="llm")).run(IMG, "What % is PC?", sample_id="t2")
    assert out.route == "fallback_mllm" and out.answer == "40%" and out.fallback_reason
    mllm = ScriptedMLLM(['{"chart_type": "bar chart", "annotation_type": "annotated"}', "My final answer is 12"])
    out = ChartAgent(mllm, config=ChartAgentConfig(question_classifier="rule")).run(IMG, "What is the value of A?", sample_id="t3")
    assert out.route == "direct_mllm" and out.answer == "12" and out.routing_reason == "annotated_chart"


def test_react_ablations() -> None:
    """E4 (không tool) chạy Python thuần; E5 (crop/zoom) gửi ảnh display() lại cho model."""
    mllm = ScriptedMLLM(["Thought: 30-12\nAction:\n```python\nprint(30-12)\n```", "Thought: ok\nFinal Answer: 18"])
    out = ReActAgent(mllm, toolset="none").run(IMG, "Diff?", sample_id="t4")
    assert out.answer == "18" and out.trace["steps"][0]["stdout"].strip() == "18"
    mllm = ScriptedMLLM(["Thought: zoom\nAction:\n```python\nz = zoom(chart_image, 2, (0, 0, 100, 100))\ndisplay(z)\n```",
                         "Final Answer: 7"])
    out = ReActAgent(mllm, toolset="basic").run(IMG, "Q?", sample_id="t5")
    assert out.answer == "7" and out.trace["steps"][0]["n_images_sent"] == 1
    assert len(mllm.calls[1][-1].images) == 1


def test_baselines() -> None:
    """Baseline zero-shot / CoT / chart-specific parse đúng đáp án."""
    for style, reply, expected in [("zeroshot", "Answer: 2016.", "2016"), ("cot", "Step 1...\nMy final answer is {42}.", "42"),
                                   ("chart_specific", " 3.5 ", "3.5")]:
        out = DirectBaseline(ScriptedMLLM([reply]), style=style).run(IMG, "Q?", sample_id="b")
        assert out.answer == expected, (style, out.answer)


def test_runner_writes_all_outputs() -> None:
    """Runner ghi predictions, trace, eval, summary, report.html và hỗ trợ resume."""
    import src.experiments.runner as runner

    with tempfile.TemporaryDirectory() as tmp:
        img_path = Path(tmp) / "c.png"
        IMG.save(img_path)
        samples = [ChartQASample(sample_id=f"s{i}", image_path=str(img_path), query="Q?", label="12", source="bar_chart")
                   for i in range(2)]
        original = runner.get_mllm
        runner.get_mllm = lambda key, cfg, **kw: ScriptedMLLM(["My final answer is 12"] * 4)
        try:
            out_dir = runner.run_experiment("E2_cot", samples, out_root=tmp, model="fake", demo_samples=0)
            again = runner.run_experiment("E2_cot", samples, out_root=tmp, model="fake", demo_samples=0)
        finally:
            runner.get_mllm = original
        assert again == out_dir
        for name in ("predictions.jsonl", "eval.json", "summary.md", "report.html", "run_config.json", "traces/s0.json"):
            assert (out_dir / name).exists(), name
        lines = (out_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
        assert len(lines) == 2, "resume không được chạy lại mẫu đã xong"
        ev = json.loads((out_dir / "eval.json").read_text(encoding="utf-8"))
        assert ev["overall_accuracy"] == 100.0


def _orch(replies: list[str]):
    """Orchestrator + MLLM giả cho các test metadata."""
    from src.agent.orchestrator import ChartOrchestrator

    mllm = ScriptedMLLM(replies)
    return ChartOrchestrator(mllm, lang="vi"), mllm


def test_metadata_retry_chart_type_when_json_broken() -> None:
    """JSON hỏng và không vớt được chart_type: hỏi lại đúng một lần chỉ chart_type, rồi gộp vào metadata."""
    broken = '```json\n{"title": "X", "legend": {"A": "16%", "B", "C"}, "annotation_type": "annotated"}\n```'
    orch, mllm = _orch([broken, '{"chart_type": "treemap"}'])
    meta = orch.extract_metadata(IMG)
    assert len(mllm.calls) == 2
    assert meta["chart_type"] == "treemap" and meta["chart_type_canonical"] == "treemap"
    assert meta["annotation_type"] == "annotated"  # vớt từ JSON hỏng, không rơi về mặc định
    # lượt gọi lại chỉ có prompt chart_type, kèm ảnh
    assert "chart_type" in mllm.calls[1][0].text and len(mllm.calls[1][0].images) == 1
    assert "legend" not in mllm.calls[1][0].text


def test_metadata_salvage_truncated_json_without_retry() -> None:
    """JSON bị cắt giữa legend nhưng chart_type/annotation_type đã viết xong: vớt được, không gọi lại."""
    from src.agent.trace import TraceRecorder

    truncated = '{"chart_type": "area", "annotation_type": "annotated", "title": "Doanh thu", "legend": ["Hà Nội", "Đà Nẵ'
    orch, mllm = _orch([truncated])
    trace = TraceRecorder("t", None, echo=False)
    meta = orch.extract_metadata(IMG, trace)
    assert len(mllm.calls) == 1
    assert meta["chart_type_canonical"] == "area" and meta["annotation_type"] == "annotated"
    stage = next(s for s in trace.data["stages"] if s["name"] == "metadata")
    assert stage["parse_ok"] is False and stage["salvaged"] == ["annotation_type", "chart_type"]
    assert stage["chart_type_retry"] is None


def test_metadata_salvage_ignores_unclosed_value() -> None:
    """Giá trị chart_type bị cắt dở (chưa đóng nháy) thì không vớt, mà hỏi lại."""
    orch, mllm = _orch(['{"chart_type": "stack', '{"chart_type": "stacked bar"}'])
    meta = orch.extract_metadata(IMG)
    assert len(mllm.calls) == 2 and meta["chart_type_canonical"] == "bar_stacked"


def test_metadata_retry_merges_existing_fields() -> None:
    """JSON hợp lệ nhưng thiếu chart_type: giữ nguyên các trường đã có, chỉ bổ sung chart_type."""
    orch, mllm = _orch(['{"title": "Doanh số", "legend": ["A", "B"], "annotation_type": "annotated"}', "area chart"])
    meta = orch.extract_metadata(IMG)
    assert len(mllm.calls) == 2
    assert meta["chart_type"] == "area chart" and meta["chart_type_canonical"] == "area"
    assert meta["title"] == "Doanh số" and meta["legend"] == ["A", "B"] and meta["annotation_type"] == "annotated"


def test_metadata_no_retry_when_chart_type_present() -> None:
    """Có chart_type thì chỉ một lượt gọi."""
    orch, mllm = _orch(['{"chart_type": "biểu đồ tròn", "annotation_type": "unannotated"}'])
    meta = orch.extract_metadata(IMG)
    assert len(mllm.calls) == 1 and meta["chart_type_canonical"] == "pie"


def test_metadata_retry_failure_is_not_fatal() -> None:
    """Lượt hỏi lại cũng thất bại: không thử lần nữa, không ném lỗi, chart_type rỗng -> other."""
    from src.agent.trace import TraceRecorder

    orch, mllm = _orch(["không phải json", "???" * 40])
    trace = TraceRecorder("t", None, echo=False)
    meta = orch.extract_metadata(IMG, trace)
    assert len(mllm.calls) == 2 and meta["chart_type"] == "" and meta["chart_type_canonical"] == "other"
    stage = next(s for s in trace.data["stages"] if s["name"] == "metadata")
    assert stage["chart_type_retry"]["chart_type"] == ""


def test_stall_watch_warns_repeatedly_then_stops() -> None:
    """Mẫu chạy quá lâu: in cảnh báo kèm sample_id, lặp lại; stop() thì im lặng; after=0 thì tắt."""
    import contextlib
    import io
    import time

    from src.experiments.runner import _StallWatch

    out, err = io.StringIO(), io.StringIO()  # stderr giả không có fileno, như notebook: stack vẫn phải in được
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        w = _StallWatch("mau_cham", 0.05)
        time.sleep(0.4)
        w.stop()
        n_stop = out.getvalue().count("[stall] mau_cham")
        time.sleep(0.2)
        n_after = out.getvalue().count("[stall] mau_cham")
        off = _StallWatch("mau_tat", 0)
        time.sleep(0.15)
        off.stop()
    assert n_stop >= 2 and n_after == n_stop
    assert "test_stall_watch_warns_repeatedly_then_stops" in out.getvalue()  # stack của luồng chính (đang ngủ trong test)
    assert "mau_tat" not in out.getvalue()


def _split_orch(replies: list[str]):
    """Orchestrator bật tách lời gọi + MLLM giả."""
    from src.agent.orchestrator import ChartOrchestrator

    mllm = ScriptedMLLM(replies)
    return ChartOrchestrator(mllm, lang="vi", split_classification=True), mllm


def test_split_classification_two_calls_and_merge() -> None:
    """Bật tách lời gọi: lượt 1 chỉ phân loại, lượt 2 biết sẵn loại/ký hiệu số; metadata gộp đủ."""
    from src.agent.trace import TraceRecorder

    orch, mllm = _split_orch([
        '{"chart_type": "radar", "annotation_type": "unannotated"}',
        '{"title": "Điểm PII", "legend": ["A", "B"], "x_axis_tickers": ["1", "2"], "visual_description": "Mạng nhện"}',
    ])
    trace = TraceRecorder("t", None, echo=False)
    meta = orch.extract_metadata(IMG, trace)
    assert len(mllm.calls) == 2
    first, second = mllm.calls[0][0].text, mllm.calls[1][0].text
    assert "legend" not in first and "annotation_type" in first and len(mllm.calls[0][0].images) == 1
    assert "radar" in second and "unannotated" in second and "KHÔNG ghi lại" in second
    assert meta["chart_type_canonical"] == "radar" and meta["annotation_type"] == "unannotated"
    assert meta["title"] == "Điểm PII" and meta["legend"] == ["A", "B"]
    stage = next(s for s in trace.data["stages"] if s["name"] == "metadata")
    assert stage["split"] is True and stage["classify_parse_ok"] is True and stage["classify_fallback"] is False
    assert [c["purpose"] for c in trace.data["mllm_calls"]] == ["classify", "metadata"]


def test_split_classification_known_values_win_and_broken_second_json() -> None:
    """Lượt 2 hỏng (bị cắt) hoặc ghi lại khóa khác: loại/ký hiệu số của lượt 1 vẫn được giữ, không hỏi lại."""
    orch, mllm = _split_orch(['{"chart_type": "pie", "annotation_type": "annotated"}',
                              '{"chart_type": "bar_vertical", "annotation_type": "unannotated", "title": "X", "legend": ["A", "B'])
    meta = orch.extract_metadata(IMG)
    assert len(mllm.calls) == 2
    assert meta["chart_type_canonical"] == "pie" and meta["annotation_type"] == "annotated"
    orch, mllm = _split_orch(['```json\n{"chart_type": "box", "annotation_type": "annotated", "annotated": [1, 2, 3, 4',
                              '{"title": "T"}'])
    meta = orch.extract_metadata(IMG)
    assert len(mllm.calls) == 2 and meta["chart_type_canonical"] == "box" and meta["annotation_type"] == "annotated"


def test_split_classification_falls_back_when_classify_unusable() -> None:
    """Lượt 1 thiếu annotation_type: lùi về đường cũ (một lượt metadata đầy đủ), không mất mẫu."""
    from src.agent.trace import TraceRecorder

    orch, mllm = _split_orch([
        '{"chart_type": "line"}',
        '{"chart_type": "line chart", "annotation_type": "annotated", "title": "Doanh thu"}',
    ])
    trace = TraceRecorder("t", None, echo=False)
    meta = orch.extract_metadata(IMG, trace)
    assert len(mllm.calls) == 2
    assert "legend" in mllm.calls[1][0].text and "KHÔNG ghi lại" not in mllm.calls[1][0].text  # prompt đầy đủ
    assert meta["chart_type_canonical"] == "line" and meta["annotation_type"] == "annotated" and meta["title"] == "Doanh thu"
    stage = next(s for s in trace.data["stages"] if s["name"] == "metadata")
    assert stage["split"] is True and stage["classify_fallback"] is True


def test_split_classification_off_keeps_single_call() -> None:
    """Cờ tắt (mặc định): một lượt metadata, không có khóa split trong trace."""
    from src.agent.trace import TraceRecorder

    orch, mllm = _orch(['{"chart_type": "pie", "annotation_type": "annotated"}'])
    assert orch.split_classification is False
    trace = TraceRecorder("t", None, echo=False)
    orch.extract_metadata(IMG, trace)
    assert len(mllm.calls) == 1
    assert "split" not in next(s for s in trace.data["stages"] if s["name"] == "metadata")


def test_split_classification_config_reaches_orchestrator() -> None:
    """`agent.split_classification` đi từ cấu hình vào ChartOrchestrator của ChartAgent."""
    from src.agent.chart_agent import ChartAgent, ChartAgentConfig

    cfg = ChartAgentConfig.from_dict({"split_classification": True, "lang": "vi"})
    assert ChartAgent(ScriptedMLLM([]), config=cfg).orchestrator.split_classification is True
    assert ChartAgent(ScriptedMLLM([]), config=ChartAgentConfig()).orchestrator.split_classification is False


# ----------------------------------------------------------------------------------------------
# Lượt phân biệt area <-> bar_stacked
# ----------------------------------------------------------------------------------------------
def _disamb_orch(replies: list[str], split: bool = False, enabled: bool = True):
    """Orchestrator bật lượt phân biệt area/bar_stacked + MLLM giả."""
    from src.agent.orchestrator import ChartOrchestrator

    mllm = ScriptedMLLM(replies)
    return ChartOrchestrator(mllm, lang="vi", split_classification=split, disambiguate_area_stacked=enabled), mllm


def test_disambiguate_flips_stacked_to_area_single_call_mode() -> None:
    """Đường một lượt: metadata ghi bar_stacked, lượt phân biệt thấy vùng liền + biên xiên -> đổi thành area."""
    from src.agent.trace import TraceRecorder

    orch, mllm = _disamb_orch([
        '{"chart_type": "bar_stacked", "annotation_type": "unannotated", "title": "GDP"}',
        '{"continuous": true, "slanted": true, "chart_type": "area"}',
    ])
    trace = TraceRecorder("t", None, echo=False)
    meta = orch.extract_metadata(IMG, trace)
    assert len(mllm.calls) == 2
    prompt = mllm.calls[1][0].text
    assert "area" in prompt and "bar_stacked" in prompt and "continuous" in prompt and len(mllm.calls[1][0].images) == 1
    assert meta["chart_type_canonical"] == "area" and meta["chart_family"] == "area" and meta["title"] == "GDP"
    assert [c["purpose"] for c in trace.data["mllm_calls"]] == ["metadata", "disambiguate"]
    stage = next(s for s in trace.data["stages"] if s["name"] == "metadata")
    assert stage["disambiguation"]["from"] == "bar_stacked" and stage["disambiguation"]["to"] == "area"
    assert stage["disambiguation"]["changed"] is True


def test_disambiguate_keeps_label_when_second_look_agrees() -> None:
    """Lượt phân biệt đồng ý với nhãn cũ: nhãn giữ nguyên chuỗi model ghi, trace ghi changed=False."""
    from src.agent.trace import TraceRecorder

    orch, mllm = _disamb_orch(['{"chart_type": "area", "annotation_type": "annotated"}',
                               '{"continuous": true, "slanted": true, "chart_type": "area"}'])
    trace = TraceRecorder("t", None, echo=False)
    meta = orch.extract_metadata(IMG, trace)
    assert len(mllm.calls) == 2 and meta["chart_type"] == "area" and meta["chart_type_canonical"] == "area"
    stage = next(s for s in trace.data["stages"] if s["name"] == "metadata")
    assert stage["disambiguation"]["changed"] is False


def test_disambiguate_split_mode_fixes_label_before_metadata_prompt() -> None:
    """Tách lời gọi: classify -> phân biệt -> metadata; prompt metadata lượt 3 đã nhận nhãn đã sửa."""
    orch, mllm = _disamb_orch([
        '{"chart_type": "bar_stacked", "annotation_type": "annotated"}',
        '{"continuous": true, "slanted": false, "chart_type": "area"}',
        '{"title": "Cơ cấu GDP", "legend": ["A", "B", "C"]}',
    ], split=True)
    meta = orch.extract_metadata(IMG)
    assert len(mllm.calls) == 3
    third = mllm.calls[2][0].text
    assert "area" in third and "bar_stacked" not in third and "KHÔNG ghi lại" in third
    assert meta["chart_type_canonical"] == "area" and meta["annotation_type"] == "annotated" and meta["title"] == "Cơ cấu GDP"


def test_disambiguate_only_runs_for_area_or_stacked_and_when_enabled() -> None:
    """Loại khác không tốn thêm lượt gọi; cờ tắt thì cả area lẫn bar_stacked cũng không."""
    orch, mllm = _disamb_orch(['{"chart_type": "pie", "annotation_type": "annotated"}'])
    orch.extract_metadata(IMG)
    assert len(mllm.calls) == 1
    for ct in ("area", "stacked bar chart"):
        orch, mllm = _disamb_orch([f'{{"chart_type": "{ct}", "annotation_type": "annotated"}}'], enabled=False)
        meta = orch.extract_metadata(IMG)
        assert len(mllm.calls) == 1 and orch.disambiguate_area_stacked is False
        assert "disambiguation" not in meta  # không rò khóa lạ vào metadata


def test_disambiguate_unusable_reply_or_error_keeps_label() -> None:
    """Phản hồi không hiểu được, hoặc lỗi gọi model: giữ nhãn cũ, mẫu không bị mất."""
    from src.agent.trace import TraceRecorder

    orch, _ = _disamb_orch(['{"chart_type": "bar_stacked", "annotation_type": "annotated"}', "Tôi không chắc."])
    assert orch.extract_metadata(IMG)["chart_type_canonical"] == "bar_stacked"
    orch, _ = _disamb_orch(['{"chart_type": "bar_stacked", "annotation_type": "annotated"}', '{"chart_type": "pie"}'])
    assert orch.extract_metadata(IMG)["chart_type_canonical"] == "bar_stacked"  # nhãn ngoài cặp bị bỏ qua
    orch, mllm = _disamb_orch(['{"chart_type": "bar_stacked", "annotation_type": "annotated"}'])  # hết kịch bản -> lỗi
    trace = TraceRecorder("t", None, echo=False)
    meta = orch.extract_metadata(IMG, trace)
    assert meta["chart_type_canonical"] == "bar_stacked"
    stage = next(s for s in trace.data["stages"] if s["name"] == "metadata")
    assert "error" in stage["disambiguation"] and stage["disambiguation"]["changed"] is False


def test_disambiguate_derives_label_from_answers_when_json_truncated() -> None:
    """JSON bị cắt trước khóa chart_type nhưng hai câu trả lời đã có: suy ra nhãn (liền mạch hoặc xiên -> area)."""
    orch, _ = _disamb_orch(['{"chart_type": "bar_stacked", "annotation_type": "annotated"}',
                            '{"continuous": true, "slanted": false, "chart_ty'])
    assert orch.extract_metadata(IMG)["chart_type_canonical"] == "area"
    orch, _ = _disamb_orch(['{"chart_type": "area", "annotation_type": "annotated"}',
                            '{"continuous": false, "slanted": false, "chart_ty'])
    assert orch.extract_metadata(IMG)["chart_type_canonical"] == "bar_stacked"


def test_disambiguate_config_reaches_orchestrator() -> None:
    """`agent.disambiguate_area_stacked` đi từ cấu hình vào ChartOrchestrator của ChartAgent (mặc định tắt)."""
    from src.agent.chart_agent import ChartAgent, ChartAgentConfig

    cfg = ChartAgentConfig.from_dict({"disambiguate_area_stacked": True, "lang": "vi"})
    assert ChartAgent(ScriptedMLLM([]), config=cfg).orchestrator.disambiguate_area_stacked is True
    assert ChartAgent(ScriptedMLLM([]), config=ChartAgentConfig()).orchestrator.disambiguate_area_stacked is False
