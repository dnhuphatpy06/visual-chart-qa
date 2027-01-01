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
from unittest import mock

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
    assert stage["parse_ok"] is False and stage["salvaged"] == ["annotation_type", "chart_type", "title"]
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

    first, captured = io.StringIO(), io.StringIO()  # executor chuyển hướng stdout SAU khi đã đếm giờ
    with contextlib.redirect_stdout(first):
        w = _StallWatch("mau_trong_exec", 0.05)
    with contextlib.redirect_stdout(captured):
        time.sleep(0.2)
        w.stop()
    assert "[stall] mau_trong_exec" in first.getvalue() and "[stall]" not in captured.getvalue()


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
# Lượt phân loại lại area / bar bằng cây quyết định (tên cờ: disambiguate_area_stacked)
# ----------------------------------------------------------------------------------------------
def _disamb_orch(replies: list[str], split: bool = False, enabled: bool = True):
    """Orchestrator bật lượt phân loại lại area/bar + MLLM giả."""
    from src.agent.orchestrator import ChartOrchestrator

    mllm = ScriptedMLLM(replies)
    return ChartOrchestrator(mllm, lang="vi", split_classification=split, disambiguate_area_stacked=enabled), mllm


def _recheck(label: str, evidence: str = "Quan sát.") -> str:
    """Phản hồi giả của lượt phân loại lại."""
    return f'{{"chart_type_evidence": "{evidence}", "chart_type": "{label}"}}'


def test_recheck_prompt_is_a_text_only_decision_tree() -> None:
    """Prompt là văn bản thuần (không ảnh trong ví dụ), có đủ 3 nút và 4 nhãn của cây."""
    from src.prompts.metadata_prompt import BAR_AREA_LABELS, build_area_stacked_prompt

    for lang in ("vi", "en"):
        prompt = build_area_stacked_prompt(lang)
        assert all(f"N{i}." in prompt for i in (1, 2, 3))
        assert all(f'"{label}"' in prompt for label in BAR_AREA_LABELS)
        assert "chart_type_evidence" in prompt


def test_recheck_flips_stacked_to_area_and_replaces_evidence_single_call_mode() -> None:
    """Đường một lượt: lượt chính ghi bar_stacked, lượt phân loại lại ghi area + evidence mới -> metadata dùng cả hai."""
    from src.agent.trace import TraceRecorder

    orch, mllm = _disamb_orch([
        '{"chart_type_evidence": "Cột chồng.", "chart_type": "bar_stacked", "annotation_type": "unannotated", "title": "GDP"}',
        _recheck("area", "Các lớp liền sát nhau, không có khe nền."),
    ])
    trace = TraceRecorder("t", None, echo=False)
    meta = orch.extract_metadata(IMG, trace)
    assert len(mllm.calls) == 2
    prompt = mllm.calls[1][0].text
    assert "N1." in prompt and "bar_stacked" in prompt and len(mllm.calls[1][0].images) == 1
    assert meta["chart_type_canonical"] == "area" and meta["chart_family"] == "area" and meta["title"] == "GDP"
    assert meta["chart_type_evidence"] == "Các lớp liền sát nhau, không có khe nền."
    assert [c["purpose"] for c in trace.data["mllm_calls"]] == ["metadata", "disambiguate"]
    stage = next(s for s in trace.data["stages"] if s["name"] == "metadata")
    assert stage["disambiguation"]["from"] == "bar_stacked" and stage["disambiguation"]["to"] == "area"
    assert stage["disambiguation"]["changed"] is True


def test_recheck_keeps_label_but_takes_new_evidence_when_it_agrees() -> None:
    """Đồng ý với nhãn cũ: giữ nguyên chuỗi nhãn model ghi, evidence lấy từ lượt phân loại lại, changed=False."""
    from src.agent.trace import TraceRecorder

    orch, mllm = _disamb_orch(['{"chart_type_evidence": "Cũ.", "chart_type": "area", "annotation_type": "annotated"}',
                               _recheck("area", "Mới.")])
    trace = TraceRecorder("t", None, echo=False)
    meta = orch.extract_metadata(IMG, trace)
    assert len(mllm.calls) == 2 and meta["chart_type"] == "area" and meta["chart_type_canonical"] == "area"
    assert meta["chart_type_evidence"] == "Mới."
    stage = next(s for s in trace.data["stages"] if s["name"] == "metadata")
    assert stage["disambiguation"]["changed"] is False


def test_recheck_has_no_code_rule_model_may_change_any_bar_area_label() -> None:
    """Không có luật một chiều trong code: model đổi area -> bar_stacked, bar_vertical -> area, bar_horizontal -> bar_vertical."""
    for first, second in (("area", "bar_stacked"), ("bar_vertical", "area"), ("bar_horizontal", "bar_vertical")):
        orch, mllm = _disamb_orch([f'{{"chart_type": "{first}", "annotation_type": "annotated"}}', _recheck(second)])
        assert orch.extract_metadata(IMG)["chart_type_canonical"] == second and len(mllm.calls) == 2, (first, second)


def test_recheck_split_mode_fixes_label_before_metadata_prompt() -> None:
    """Tách lời gọi: classify -> phân loại lại -> metadata; prompt metadata lượt 3 đã nhận nhãn đã sửa, evidence vào metadata."""
    orch, mllm = _disamb_orch([
        '{"chart_type": "bar_stacked", "annotation_type": "annotated"}',
        _recheck("area", "Liền mạch."),
        '{"title": "Cơ cấu GDP", "legend": ["A", "B", "C"]}',
    ], split=True)
    meta = orch.extract_metadata(IMG)
    assert len(mllm.calls) == 3
    third = mllm.calls[2][0].text
    assert "area" in third and "bar_stacked" not in third and "KHÔNG ghi lại" in third
    assert meta["chart_type_canonical"] == "area" and meta["annotation_type"] == "annotated" and meta["title"] == "Cơ cấu GDP"
    assert meta["chart_type_evidence"] == "Liền mạch."


def test_recheck_only_runs_for_area_or_bar_labels_and_when_enabled() -> None:
    """Loại khác không tốn thêm lượt gọi; cờ tắt thì cả area lẫn bar cũng không."""
    orch, mllm = _disamb_orch(['{"chart_type": "pie", "annotation_type": "annotated"}'])
    orch.extract_metadata(IMG)
    assert len(mllm.calls) == 1
    for ct in ("area", "stacked bar chart", "bar_vertical", "bar_horizontal"):
        orch, mllm = _disamb_orch([f'{{"chart_type": "{ct}", "annotation_type": "annotated"}}'], enabled=False)
        meta = orch.extract_metadata(IMG)
        assert len(mllm.calls) == 1 and orch.disambiguate_area_stacked is False
        assert "disambiguation" not in meta  # không rò khóa lạ vào metadata


def test_recheck_unusable_reply_or_error_keeps_label_and_evidence() -> None:
    """Phản hồi không hiểu được, nhãn ngoài tập, hoặc lỗi gọi model: giữ nhãn và evidence cũ, mẫu không bị mất."""
    from src.agent.trace import TraceRecorder

    first = '{"chart_type_evidence": "Cũ.", "chart_type": "bar_stacked", "annotation_type": "annotated"}'
    orch, _ = _disamb_orch([first, "Tôi không chắc."])
    meta = orch.extract_metadata(IMG)
    assert meta["chart_type_canonical"] == "bar_stacked" and meta["chart_type_evidence"] == "Cũ."
    orch, _ = _disamb_orch([first, _recheck("pie", "Tròn.")])  # nhãn ngoài tập: bỏ cả evidence đi kèm
    meta = orch.extract_metadata(IMG)
    assert meta["chart_type_canonical"] == "bar_stacked" and meta["chart_type_evidence"] == "Cũ."
    orch, mllm = _disamb_orch([first])  # hết kịch bản -> lỗi
    trace = TraceRecorder("t", None, echo=False)
    meta = orch.extract_metadata(IMG, trace)
    assert meta["chart_type_canonical"] == "bar_stacked"
    stage = next(s for s in trace.data["stages"] if s["name"] == "metadata")
    assert "error" in stage["disambiguation"] and stage["disambiguation"]["changed"] is False


def test_recheck_salvages_label_from_truncated_json() -> None:
    """JSON bị cắt sau khóa chart_type (thiếu dấu đóng): vẫn lấy được nhãn và evidence đã viết xong."""
    orch, _ = _disamb_orch(['{"chart_type": "bar_stacked", "annotation_type": "annotated"}',
                            '{"chart_type_evidence": "Liền mạch.", "chart_type": "area"'])
    meta = orch.extract_metadata(IMG)
    assert meta["chart_type_canonical"] == "area" and meta["chart_type_evidence"] == "Liền mạch."


def test_disambiguate_config_reaches_orchestrator() -> None:
    """`agent.disambiguate_area_stacked` đi từ cấu hình vào ChartOrchestrator của ChartAgent (mặc định tắt)."""
    from src.agent.chart_agent import ChartAgent, ChartAgentConfig

    cfg = ChartAgentConfig.from_dict({"disambiguate_area_stacked": True, "lang": "vi"})
    assert ChartAgent(ScriptedMLLM([]), config=cfg).orchestrator.disambiguate_area_stacked is True
    assert ChartAgent(ScriptedMLLM([]), config=ChartAgentConfig()).orchestrator.disambiguate_area_stacked is False


# ----------------------------------------------------------------------------------------------
# Hỏi lại thông tin trục
# ----------------------------------------------------------------------------------------------
def _axis_meta(chart_type: str, **fields) -> dict:
    """Metadata đã chuẩn hóa cho test luật trục."""
    from src.agent.orchestrator import normalize_metadata

    return normalize_metadata({"chart_type": chart_type, **fields})


def _repair_orch(replies: list[str], rounds: int = 1):
    """Orchestrator bật hỏi lại trục + MLLM giả."""
    from src.agent.orchestrator import ChartOrchestrator

    mllm = ScriptedMLLM(replies)
    return ChartOrchestrator(mllm, lang="en", repair_rounds=rounds), mllm


def test_axis_issue_rules() -> None:
    """Luật phát hiện: thiếu mốc, trục giá trị không phải số, trục phải; loại không có trục x/y thì bỏ qua."""
    from src.agent.metadata_check import find_axis_issues

    def codes(meta):
        return {(i["code"], i["axis"]) for i in find_axis_issues(meta)}

    years, nums = ["2020", "2021"], ["0", "10", "20"]
    assert codes(_axis_meta("bar chart", x_axis_tickers=["A", "B"], y_axis_tickers=nums)) == set()
    assert codes(_axis_meta("line chart", x_axis_tickers=years)) == {("missing", "y")}
    assert codes(_axis_meta("horizontal bar chart", x_axis_tickers=nums, y_axis_tickers=["A", "B"])) == set()
    assert codes(_axis_meta("horizontal bar chart", x_axis_tickers=["A", "B"], y_axis_tickers=nums)) == {("not_numeric", "x")}
    # cột chồng không rõ hướng: trục số ở x hay y đều được, cả hai không phải số mới báo
    assert codes(_axis_meta("stacked bar chart", x_axis_tickers=nums, y_axis_tickers=["A", "B"])) == set()
    assert codes(_axis_meta("stacked bar chart", x_axis_tickers=["A"], y_axis_tickers=["B"])) == {("no_value_axis", "xy")}
    two_y = _axis_meta("line chart", x_axis_tickers=years, y_axis_tickers=nums, right_y_axis_tickers=nums)
    assert codes(two_y) == {("confirm_right", "right_y")} and find_axis_issues(two_y, right_confirmed=True) == []
    combo = {"x_axis_tickers": years, "y_axis_tickers": nums}
    assert codes(_axis_meta("combination chart", **combo)) == set()  # combination được phép chỉ một trục tung
    assert codes(_axis_meta("combination chart", right_y_axis_label="Rate (%)", **combo)) == {("missing", "right_y")}
    for no_axes in ("pie chart", "radar chart", "treemap", "funnel chart", "heatmap"):
        assert codes(_axis_meta(no_axes)) == set()


def test_axis_repair_moves_wrong_right_axis_to_left() -> None:
    """Model gán nhầm trục trái sang phải: trả lời has_right_y_axis=false thì xóa trục phải và điền trục trái."""
    from src.agent.trace import TraceRecorder

    orch, mllm = _repair_orch([
        '{"y_axis_label": "Users", "has_right_y_axis": false, "y_axis_tickers": [0, 1, 2], '
        '"x_axis_tickers": ["sai"], "right_y_axis_tickers": []}',
    ], rounds=3)
    meta = _axis_meta("bar chart", x_axis_tickers=["A", "B"], right_y_axis_tickers=["0", "1", "2"],
                      right_y_axis_label="Users")
    trace = TraceRecorder("t", None, echo=False)
    fixed = orch.repair_axes(IMG, meta, trace)
    assert len(mllm.calls) == 1  # hết vấn đề thì dừng dù còn vòng
    assert fixed["y_axis_tickers"] == ["0", "1", "2"] and fixed["y_axis_label"] == "Users"
    assert fixed["right_y_axis_tickers"] == [] and fixed["right_y_axis_label"] == ""
    assert fixed["x_axis_tickers"] == ["A", "B"]  # trục không có vấn đề thì không bị ghi đè
    assert meta["y_axis_tickers"] == []  # không sửa tại chỗ
    stage = next(s for s in trace.data["stages"] if s["name"] == "metadata_repair")
    assert stage["before"]["y_axis_tickers"] == [] and stage["remaining"] == []
    assert [c["purpose"] for c in trace.data["mllm_calls"]] == ["metadata_repair"]


def test_axis_repair_keeps_old_values_when_reply_is_not_better() -> None:
    """Trả lời rỗng, không phải số, JSON hỏng hoặc lỗi gọi model: giữ metadata cũ, không hỏi lặp."""
    meta = _axis_meta("line chart", x_axis_tickers=["2020", "2021"], y_axis_tickers=["High", "Low"])
    for reply in ('{"y_axis_tickers": []}', '{"y_axis_tickers": ["a", "b"]}', "không biết"):
        orch, mllm = _repair_orch([reply], rounds=3)
        assert orch.repair_axes(IMG, meta) == meta and len(mllm.calls) == 1, reply
    orch, _ = _repair_orch([])  # ScriptedMLLM hết phản hồi -> ném lỗi
    assert orch.repair_axes(IMG, meta) == meta


def test_axis_repair_rounds_and_confirmed_right_axis() -> None:
    """Xác nhận trục phải thì không hỏi xác nhận nữa; vòng sau chỉ hỏi phần còn thiếu, không quá số vòng."""
    orch, mllm = _repair_orch([
        '{"has_right_y_axis": true, "y_axis_tickers": []}',
        '{"y_axis_tickers": ["0", "5"]}',
        '{"y_axis_tickers": ["9", "99"]}',
    ], rounds=2)
    meta = _axis_meta("line chart", x_axis_tickers=["2020", "2021"], right_y_axis_tickers=["0", "1"])
    fixed = orch.repair_axes(IMG, meta)
    assert len(mllm.calls) == 2 and "right vertical axis" in mllm.calls[0][0].text
    assert "right vertical axis. Check" not in mllm.calls[1][0].text
    assert fixed["y_axis_tickers"] == ["0", "5"] and fixed["right_y_axis_tickers"] == ["0", "1"]


def test_axis_repair_off_by_default_and_skips_good_metadata() -> None:
    """Mặc định tắt (không gọi thêm); bật mà metadata đủ trục cũng không gọi; cấu hình đi tới orchestrator."""
    from src.agent.chart_agent import ChartAgent, ChartAgentConfig

    bad = _axis_meta("line chart")
    orch, mllm = _repair_orch([], rounds=0)
    assert orch.repair_axes(IMG, bad) is bad and not mllm.calls
    orch, mllm = _repair_orch([])
    orch.repair_axes(IMG, _axis_meta("line chart", x_axis_tickers=["a"], y_axis_tickers=["0", "1"]))
    assert not mllm.calls
    cfg = ChartAgentConfig.from_dict({"metadata_repair_rounds": 2})
    assert ChartAgent(ScriptedMLLM([]), config=cfg).orchestrator.repair_rounds == 2
    assert ChartAgent(ScriptedMLLM([]), config=ChartAgentConfig()).orchestrator.repair_rounds == 0


def test_axis_repair_runs_only_on_agent_route() -> None:
    """Trong ChartAgent: biểu đồ có ký hiệu số không hỏi lại; mẫu vào agent thì hỏi lại trước vòng ReAct."""
    from src.agent.chart_agent import ChartAgent, ChartAgentConfig

    cfg = ChartAgentConfig(metadata_repair_rounds=1, question_classifier="rule")
    annotated = ScriptedMLLM(['{"chart_type": "line chart", "annotation_type": "annotated"}', "ANSWER: 3"])
    out = ChartAgent(annotated, config=cfg).run(IMG, "What is the value of A?")
    assert out.route == "direct_mllm" and len(annotated.calls) == 2

    unannotated = ScriptedMLLM([
        '{"chart_type": "line chart", "annotation_type": "unannotated", "x_axis_tickers": ["2020"]}',
        '{"y_axis_tickers": ["0", "10"]}',
        "ANSWER: 7 TERMINATE",
    ])
    out = ChartAgent(unannotated, config=cfg).run(IMG, "What is the value of A?")
    assert out.route == "agent_loop" and out.metadata["y_axis_tickers"] == ["0", "10"]
    names = [s["name"] for s in out.trace["stages"]]
    assert names.index("routing") < names.index("metadata_repair") < names.index("icl")


def test_type_recheck_line_with_right_axis_becomes_combination() -> None:
    """Đường có trục phải + thiếu trục trái: một lượt vừa đọc trục vừa xét loại, ra combination."""
    from src.agent.orchestrator import ChartOrchestrator

    mllm = ScriptedMLLM(['{"has_bars": true, "has_lines": true, "has_right_y_axis": true, "y_axis_tickers": ["0", "40"]}'])
    orch = ChartOrchestrator(mllm, lang="vi", repair_rounds=1)
    meta = _axis_meta("line", x_axis_tickers=["2019", "2020"], right_y_axis_tickers=["0%", "50%"])
    fixed = orch.repair_axes(IMG, meta)
    prompt = mllm.calls[0][0].text
    assert "has_bars" in prompt and "has_lines" in prompt and "có thể SAI" in prompt
    assert fixed["chart_type"] == fixed["chart_type_canonical"] == fixed["chart_family"] == "combination"
    assert fixed["y_axis_tickers"] == ["0", "40"] and fixed["right_y_axis_tickers"] == ["0%", "50%"]


def test_type_recheck_rules() -> None:
    """Hai đường khác thang -> combination; cột thật có trục phải hay thiếu câu trả lời -> giữ; chỉ có đường -> line."""
    from src.agent.metadata_check import find_axis_issues, merge_axis_repair

    def recheck(chart_type: str, reply: dict) -> str:
        meta = _axis_meta(chart_type, x_axis_tickers=["a"], y_axis_tickers=["0", "10"], right_y_axis_tickers=["0", "500"])
        return merge_axis_repair(meta, reply, find_axis_issues(meta))[0]["chart_type_canonical"]

    two_lines = {"has_bars": False, "has_lines": True, "has_right_y_axis": True}
    assert recheck("line chart", two_lines) == "combination"
    assert recheck("bar chart", {"has_bars": "true", "has_lines": "true", "has_right_y_axis": False}) == "combination"
    assert recheck("bar chart", {"has_bars": True, "has_lines": False, "has_right_y_axis": False}) == "bar_vertical"
    assert recheck("bar chart", {"has_bars": False, "has_lines": True, "has_right_y_axis": False}) == "line"
    assert recheck("line chart", {}) == "line"
    assert recheck("scatter plot", {"has_bars": True, "has_lines": True}) == "scatter"  # loại ngoài phạm vi xét lại
    # hai trục CÙNG thang và chỉ một kiểu phần tử: không đổi
    same = _axis_meta("line chart", x_axis_tickers=["a"], y_axis_tickers=["0", "10"], right_y_axis_tickers=["0.0", "10"])
    assert merge_axis_repair(same, two_lines, find_axis_issues(same))[0]["chart_type_canonical"] == "line"


def test_type_recheck_not_asked_when_only_left_axis_missing() -> None:
    """Chỉ thiếu trục trái (không có trục phải): không hỏi loại và không đổi loại dù model tự trả thêm."""
    orch, mllm = _repair_orch(['{"has_bars": true, "has_lines": true, "y_axis_tickers": ["0", "1"]}'])
    fixed = orch.repair_axes(IMG, _axis_meta("bar chart", x_axis_tickers=["A"]))
    assert "has_bars" not in mllm.calls[0][0].text
    assert fixed["chart_type_canonical"] == "bar_vertical" and fixed["y_axis_tickers"] == ["0", "1"]


def test_type_recheck_reaches_agent_icl() -> None:
    """Loại đã sửa được dùng cho bước chọn ICL của ChartAgent."""
    from src.agent.chart_agent import ChartAgent, ChartAgentConfig

    mllm = ScriptedMLLM([
        '{"chart_type": "bar chart", "annotation_type": "unannotated", "x_axis_tickers": ["2020"], '
        '"y_axis_tickers": ["0", "10"], "right_y_axis_tickers": ["0", "99"]}',
        '{"has_bars": true, "has_lines": true, "has_right_y_axis": true}',
        "ANSWER: 7 TERMINATE",
    ])
    cfg = ChartAgentConfig(metadata_repair_rounds=1, question_classifier="rule")
    out = ChartAgent(mllm, config=cfg).run(IMG, "What is the value of A?")
    icl = next(s for s in out.trace["stages"] if s["name"] == "icl")
    assert out.metadata["chart_type_canonical"] == "combination" and icl["chart_type_canonical"] == "combination"


def test_metadata_token_limits_from_config() -> None:
    """Trần token của metadata và lượt hỏi lại đi từ cấu hình vào ChartOrchestrator."""
    from src.agent.chart_agent import ChartAgent, ChartAgentConfig

    orch = ChartAgent(ScriptedMLLM([]), config=ChartAgentConfig()).orchestrator
    assert (orch.metadata_max_tokens, orch.repair_max_tokens) == (768, 512)
    cfg = ChartAgentConfig.from_dict({"metadata_max_tokens": 900, "repair_max_tokens": 600})
    orch = ChartAgent(ScriptedMLLM([]), config=cfg).orchestrator
    assert (orch.metadata_max_tokens, orch.repair_max_tokens) == (900, 600)


def test_metadata_report_shows_labels_prompts_and_responses() -> None:
    """Báo cáo HTML có nhãn gốc, metadata trước/sau, prompt và phản hồi (đã escape)."""
    from src.agent.trace import TraceRecorder
    from src.visualization.metadata_report import render_metadata_report

    orch, _ = _repair_orch(['{"y_axis_tickers": ["0", "7"]} <b>x</b>'])
    first = _axis_meta("bar chart", x_axis_tickers=["A"])
    trace = TraceRecorder("t", None, echo=False)
    final = orch.repair_axes(IMG, first, trace)
    item = {"sample_id": "m1", "image": IMG, "lang": "en", "gt_type": "line", "gt_annot": "unannotated",
            "metadata_first": first, "metadata_final": final, "calls": trace.data["mllm_calls"], "stages": trace.data["stages"],
            "questions": [{"query": "Gia tri cua A?", "label": "7", "question_type": "numeric", "route": "unannotated_numeric"}]}
    with tempfile.TemporaryDirectory() as tmp:
        page = render_metadata_report([item], Path(tmp) / "r.html").read_text(encoding="utf-8")
    assert "data:image/jpeg;base64," in page and "Gia tri cua A?" in page and 'class="chg"' in page
    assert "No tick was read" in page and "&lt;b&gt;x&lt;/b&gt;" in page and "<b>x</b>" not in page
    assert 'data-wrong="1"' in page and 'data-repaired="1"' in page


# ----------------------------------------------------------------------------------------------
# Metadata hai lượt + JSON bị cắt + chặn lặp
# ----------------------------------------------------------------------------------------------
def _two_step_orch(replies: list[str]):
    """Orchestrator hai lượt + MLLM giả."""
    from src.agent.orchestrator import ChartOrchestrator

    mllm = ScriptedMLLM(replies)
    return ChartOrchestrator(mllm, lang="vi", two_step_metadata=True), mllm


def test_two_step_passes_read_info_to_type_prompt() -> None:
    """Lượt 1 đọc trọn vẹn: kết quả được chèn vào prompt lượt 2; mỗi lượt chỉ giữ khóa của mình."""
    from src.agent.trace import TraceRecorder

    orch, mllm = _two_step_orch([
        '{"title": "Doanh thu", "y_axis_tickers": [0%, 20%], "x_axis_tickers": ["2020"], "chart_type": "pie"}',
        '{"chart_type_evidence": "Hai trục tung.", "chart_type": "combination", "annotation_type": "annotated", "title": "sai"}',
    ])
    trace = TraceRecorder("t", None, echo=False)
    meta = orch.extract_metadata(IMG, trace)
    first, second = mllm.calls[0][0].text, mllm.calls[1][0].text
    assert "legend" in first and "chart_type_evidence" not in first and "annotation_type" not in first
    assert "chart_type_evidence" in second and '"title": "Doanh thu"' in second and len(mllm.calls[1][0].images) == 1
    assert meta["title"] == "Doanh thu" and meta["y_axis_tickers"] == ["0%", "20%"]
    assert meta["chart_type_canonical"] == "combination" and meta["annotation_type"] == "annotated"
    stage = next(s for s in trace.data["stages"] if s["name"] == "metadata")
    assert stage["two_step"] is True and stage["parse_ok"] is True
    assert [c["purpose"] for c in trace.data["mllm_calls"]] == ["metadata_read", "metadata"]


def test_two_step_truncated_read_keeps_finished_keys_and_is_not_forwarded() -> None:
    """Lượt 1 bị lặp đến hết token: giữ khóa đã viết xong, bỏ danh sách dở, không đưa vào prompt lượt 2."""
    looped = '{"title": "Bơm ròng", "legend": {"A": "x"}, "y_axis_tickers": ["0", "5"], "x_axis_tickers": ["9/24", "9/24", "9/'
    orch, mllm = _two_step_orch([looped, '{"chart_type": "combination", "annotation_type": "unannotated"}'])
    meta = orch.extract_metadata(IMG)
    assert len(mllm.calls) == 2 and "Bơm ròng" not in mllm.calls[1][0].text
    assert meta["title"] == "Bơm ròng" and meta["y_axis_tickers"] == ["0", "5"] and meta["x_axis_tickers"] == []
    assert meta["chart_type_canonical"] == "combination"


def test_two_step_config_and_default_yaml() -> None:
    """`agent.two_step_metadata` đi từ cấu hình vào orchestrator; default.yaml bật và giới hạn 1024 token
    (lượt đọc hỏi thêm title_bbox / legend_bbox)."""
    from src.config import load_project_config

    agent = load_project_config()["agent"]
    assert agent["two_step_metadata"] is True and agent["metadata_max_tokens"] == 1024
    orch = ChartAgent(ScriptedMLLM([]), config=ChartAgentConfig.from_dict(agent)).orchestrator
    assert orch.two_step_metadata is True and orch.metadata_max_tokens == 1024


def test_dual_axis_bar_becomes_combination() -> None:
    from src.agent.metadata_check import is_misread_combination
    from src.agent import orchestrator
    from src.agent.orchestrator import ChartOrchestrator
    from src.agent.trace import TraceRecorder

    def meta(kind: str, left: list[str], right: list[str], legend: list[str] | None = None) -> dict:
        return {"chart_type_canonical": kind, "y_axis_tickers": left, "right_y_axis_tickers": right,
                "legend": legend or []}

    left, right = ["0", "2", "4"], ["-10%", "10%", "30%"]
    assert is_misread_combination(meta("bar_vertical", left, right), "vi")
    assert is_misread_combination(meta("bar_vertical", [], right, ["2025", "% KH (RHS)"]), "vi")
    assert not is_misread_combination(meta("bar_vertical", [], right, ["2025"]), "vi")  # chỉ có một trục
    assert not is_misread_combination(meta("bar_vertical", left, left), "vi")  # trục phải lặp lại trục trái
    assert not is_misread_combination(meta("line", left, right), "vi")
    assert not is_misread_combination(meta("bar_vertical", left, ["11", "23", "61"]), "vi")  # nhãn số liệu, không phải mốc

    reply = json.dumps({"chart_type": "bar_vertical", "y_axis_tickers": left, "right_y_axis_tickers": right})
    trace = TraceRecorder("s", "t", "q")
    off = ChartOrchestrator(ScriptedMLLM([reply]), lang="vi").extract_metadata(Image.new("RGB", (64, 64)))
    assert off["chart_type_canonical"] == "bar_vertical"  # mặc định tắt: giữ quyết định của model
    with mock.patch.object(orchestrator, "USE_POSTPROCESS_RULES", True):
        result = ChartOrchestrator(ScriptedMLLM([reply]), lang="vi").extract_metadata(Image.new("RGB", (64, 64)), trace)
    assert result["chart_type_canonical"] == "combination" and result["chart_family"] == "combination"
    stage = next(s for s in trace.data["stages"] if s["name"] == "metadata")
    assert stage["type_rule"] == {"before": "bar_vertical", "after": "combination"}


def test_two_step_drops_right_axis_when_model_says_none() -> None:
    from src.agent import orchestrator
    from src.agent.orchestrator import ChartOrchestrator
    from src.prompts.prompt_sets import get_prompts

    for lang in ("vi", "en"):
        assert "has_right_y_axis" in get_prompts(lang).metadata_read
    read = json.dumps({"title": "t", "has_right_y_axis": False, "right_y_axis_tickers": ["7", "4"],
                       "right_y_axis_label": "x"})
    for enabled, ticks in ((False, ["7", "4"]), (True, [])):
        mllm = ScriptedMLLM([read, json.dumps({"chart_type": "line"})])
        with mock.patch.object(orchestrator, "USE_POSTPROCESS_RULES", enabled):
            meta = ChartOrchestrator(mllm, lang="vi", two_step_metadata=True).extract_metadata(Image.new("RGB", (64, 64)))
        assert meta["right_y_axis_tickers"] == ticks
        assert "has_right_y_axis" not in meta


def test_break_repetition() -> None:
    """Chỉ chặn khi đoạn cuối lặp đủ nhiều; nhãn lặp vài lần và dãy chữ số 0 của số lớn không bị chặn."""
    from src.mllm.anti_loop import next_in_loop

    label = [9, 11, 2, 4, 8]
    assert next_in_loop([1] + label * 4) is None
    assert next_in_loop([1] + label * 10) == 9
    assert next_in_loop([1] + label * 10 + label[:2]) == 2
    assert next_in_loop([1] + [0] * 12) is None and next_in_loop([1] + [0] * 30) == 0
    assert next_in_loop(list(range(500))) is None


def test_metadata_report_shows_raw_and_processing() -> None:
    """Mỗi lượt gọi trong báo cáo có phản hồi thô và các bước pipeline xử lý; bảng có cột model viết thô."""
    from src.agent.trace import TraceRecorder
    from src.visualization.metadata_report import render_metadata_report

    looped = '{"title": "Bơm ròng", "y_axis_tickers": [0%, 5%], "x_axis_tickers": ["9/24", "9/24", "9/'
    orch, _ = _two_step_orch([looped, '{"chart_type": "Combination Chart", "annotation_type": "unannotated", "title": "khác"}'])
    trace = TraceRecorder("t", None, echo=False)
    meta = orch.extract_metadata(IMG, trace)
    read, kind = trace.data["mllm_calls"]
    notes = " ".join(read["processing"])
    assert "giữ 2 khóa" in notes and "KHÔNG chèn" in notes and "ngoặc kép" in notes
    assert read["parsed"] == {"title": "Bơm ròng", "y_axis_tickers": ["0%", "5%"]} and read["response"] == looped
    assert "Bỏ khóa không thuộc lượt này: title." in kind["processing"]
    item = {"sample_id": "m1", "image": IMG, "lang": "vi", "gt_type": "combination", "gt_annot": "unannotated",
            "metadata_first": meta, "metadata_final": meta, "calls": trace.data["mllm_calls"], "stages": trace.data["stages"]}
    with tempfile.TemporaryDirectory() as tmp:
        page = render_metadata_report([item], Path(tmp) / "r.html").read_text(encoding="utf-8")
    assert "Phản hồi thô của model" in page and "Pipeline xử lý" in page and "Model viết (gộp các lượt)" in page
    assert "&quot;9/24&quot;, &quot;9/" in page and "Combination Chart" in page



class _CutMLLM(ScriptedMLLM):
    """Phản hồi bắt đầu bằng "CUT|" được coi là đã chạm giới hạn token."""

    def generate(self, messages, temperature=None, max_tokens=None, stop=None) -> str:
        """Bỏ tiền tố "CUT|" và báo số token sinh bằng trần."""
        text = super().generate(messages, temperature, max_tokens, stop)
        if text.startswith("CUT|"):
            self.last_usage["completion_tokens"] = 10 ** 6
            return text[4:]
        return text


META_AND_TYPE = [META_UNANNOTATED, '{"question_type": "numeric"}']
SAME_CODE = 'THOUGHT: again.\nACTION:\n```python\nprint(arithmetic(1, 2, "add"))\n```'


def _run(mllm, **config):
    """Chạy ChartAgent tiếng Anh trên ảnh trắng."""
    return ChartAgent(mllm, config=ChartAgentConfig(lang="en", **config)).run(IMG, "What % is A?", sample_id="r")


def test_cut_code_block_runs_complete_part() -> None:
    """Code bị cắt: chạy phần đã viết xong, báo cho model, không giữ phần đuôi bị cắt trong hội thoại."""
    cut = 'CUT|THOUGHT 0: x\nACTION 0:\n```python\nprint(arithmetic(1, 2, "add"))\nv = 12\n# very long comm'
    mllm = _CutMLLM(META_AND_TYPE + [cut, "ANSWER: 3\nTERMINATE"])
    out = _run(mllm)
    step = out.trace["steps"][0]
    assert step["event"] == "executed" and step["stdout"].strip() == "3.0" and step["cut_by_length"]
    assert "cut off" in step["observation"]
    history = [m.text for m in mllm.calls[3] if m.role == "assistant"][-1]
    assert "very long comm" not in history and history.count("```") == 2


def test_cut_reply_without_runnable_code() -> None:
    """Không còn câu lệnh nào chạy được: quan sát nói rõ là bị cắt."""
    mllm = _CutMLLM(META_AND_TYPE + ["CUT|THOUGHT 0: x\nACTION 0:\n```python\nfoo(", "ANSWER: 3\nTERMINATE"])
    out = _run(mllm)
    assert out.trace["steps"][0]["event"] == "no_code" and out.answer == "3"
    assert "cut off" in mllm.calls[3][-1].text


def test_repeated_code_forces_answer() -> None:
    """Lặp đúng code cũ hai lần liên tiếp: dừng sớm và bắt model chốt đáp án thay vì bỏ kết quả."""
    mllm = ScriptedMLLM(META_AND_TYPE + [SAME_CODE] * 3 + ["ANSWER: 3\nTERMINATE"])
    out = _run(mllm, max_steps=10)
    assert out.answer == "3" and out.route == "agent_loop" and out.termination == "forced_answer"
    assert len(out.trace["steps"]) == 3 and len(mllm.calls) == 6

    mllm = ScriptedMLLM(META_AND_TYPE + ["THOUGHT: hmm", "THOUGHT: hmm", "ANSWER: 4\nTERMINATE"])
    out = _run(mllm, max_steps=10)
    assert out.answer == "4" and len(out.trace["steps"]) == 2


def test_stalled_with_fallback_policy() -> None:
    """on_max_steps="fallback": dừng sớm rồi gọi MLLM gốc; max_stalls=0 thì chạy đủ max_steps."""
    mllm = ScriptedMLLM(META_AND_TYPE + [SAME_CODE] * 3 + ["My final answer is 5"])
    out = _run(mllm, max_steps=10, on_max_steps="fallback")
    assert out.route == "fallback_mllm" and out.answer == "5" and out.termination == "stalled"

    mllm = ScriptedMLLM(META_AND_TYPE + [SAME_CODE] * 4 + ["My final answer is 5"])
    out = _run(mllm, max_steps=4, on_max_steps="fallback", max_stalls=0)
    assert out.termination == "max_steps" and len(out.trace["steps"]) == 4


class _FlagMLLM(ScriptedMLLM):
    """Ghi lại (cờ dừng ở cuối khối code, trần token) của từng lượt gọi."""

    def __init__(self, replies):
        super().__init__(replies)
        self.flags = []

    def generate(self, messages, temperature=None, max_tokens=None, stop=None) -> str:
        """Ghi cờ rồi trả lời theo kịch bản."""
        self.flags.append((self.stop_at_code_end, max_tokens))
        return super().generate(messages, temperature, max_tokens, stop)


def test_code_stop_only_on_react_steps_and_short_force_answer() -> None:
    """Chỉ bước ReAct dừng ở cuối khối code; lượt chốt đáp án bị giới hạn 256 token."""
    mllm = _FlagMLLM(META_AND_TYPE + [SAME_CODE, "THOUGHT: x\nANSWER: Than\nTERMINATE"])
    out = _run(mllm, max_steps=1)
    assert out.answer == "Than" and out.termination == "forced_answer"
    assert mllm.flags[-2:] == [(True, 1024), (False, 256)]
    assert not any(flag for flag, _ in mllm.flags[:-2]) and not mllm.stop_at_code_end
    assert "THOUGHT:" in mllm.calls[-1][-1].text and "ANSWER:" in mllm.calls[-1][-1].text


def test_repeated_code_note_and_reading_rules_follow_language() -> None:
    """Lặp code: quan sát có lời nhắc đúng ngôn ngữ; system prompt có quy tắc chung, công thức dải chồng chỉ ở biểu đồ miền."""
    from src.prompts.chart_types import render_chart_type_guide

    for lang, note, rule in (("vi", "bạn vừa chạy lại đúng code của một bước trước đó", "Đọc kết quả tool"),
                             ("en", "you just ran exactly the same code", "Reading tool outputs")):
        mllm = ScriptedMLLM(META_AND_TYPE + [SAME_CODE] * 2 + ["ANSWER: 3\nTERMINATE"])
        out = ChartAgent(mllm, config=ChartAgentConfig(lang=lang)).run(IMG, "What % is A?", sample_id="r")
        assert out.answer == "3"
        assert note in out.trace["steps"][1]["observation"] and note not in out.trace["steps"][0]["observation"]
        system = next(m.text for m in mllm.calls[2] if m.role == "system")
        assert rule in system and "get_edgepoints" not in system       # không kéo chuyện biểu đồ miền vào mọi loại
        mark = "dải cao nhất" if lang == "vi" else "highest band"
        assert mark in render_chart_type_guide("area", lang)
        assert all(mark not in render_chart_type_guide(kind, lang) for kind in ("pie", "line", "bar_stacked"))


def _code(body: str) -> str:
    """Một lượt ACTION chỉ có khối code."""
    return f"THOUGHT: x\nACTION:\n```python\n{body}\n```"


def test_code_cycle_is_detected() -> None:
    """Vòng A-B-C-A-B không có hai bước liền nhau giống nhau nhưng vẫn phải dừng."""
    a, b, c = (_code(f'print(arithmetic({n}, 2, "add"))') for n in (1, 2, 3))
    mllm = ScriptedMLLM(META_AND_TYPE + [a, b, c, a, b, "ANSWER: 3\nTERMINATE"])
    out = _run(mllm, max_steps=10)
    assert out.answer == "3" and out.termination == "forced_answer" and len(out.trace["steps"]) == 5
    assert "earlier step" in out.trace["steps"][3]["observation"]


def test_rerun_after_fixing_error_is_not_a_repeat() -> None:
    """Code từng lỗi được chạy lại sau khi đã định nghĩa biến còn thiếu."""
    use, define = _code("print(arithmetic(value, 2, 'add'))"), _code("value = 1\nprint(value)")
    mllm = ScriptedMLLM(META_AND_TYPE + [use, define, use, "ANSWER: 3\nTERMINATE"])
    out = _run(mllm, max_steps=10)
    steps = out.trace["steps"]
    assert out.answer == "3" and steps[2]["stdout"].strip() == "3.0"
    assert "earlier step" not in steps[2]["observation"]


def test_forced_answer_fallback_goes_to_direct_model() -> None:
    """Lượt chốt đáp án viết "ANSWER: FALLBACK: ..." thì phải gọi model gốc, không lấy chuỗi đó làm đáp án."""
    mllm = ScriptedMLLM(META_AND_TYPE + [SAME_CODE, "THOUGHT: x\nANSWER: FALLBACK: wrong band\nTERMINATE",
                                         "My final answer is 33%"])
    out = _run(mllm, max_steps=1)
    assert out.route == "fallback_mllm" and out.answer == "33%" and out.fallback_reason == "wrong band"
