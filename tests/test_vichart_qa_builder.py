"""Kiểm thử offline (MLLM giả, không GPU) cho pipeline dựng tập hỏi–đáp ViChart kiểu ChartX.

Chạy: ``python tests/test_vichart_qa_builder.py``
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PIL import Image

from src.data.vichart_qa_builder import (
    ANNOTATION_NAME,
    assemble_chartx,
    collect_figures,
    discover_docs,
    load_done_keys,
    qa_worker,
    slugify,
)
from src.prompts.question_gen_prompt import QUESTION_INTENTS


class FakeMLLM:
    """Giả lập MLLM: ảnh đỏ -> biểu đồ cột, ảnh xanh -> bảng (không phải biểu đồ), ảnh vàng -> trả rác."""

    def __init__(self, **_):
        self.calls = 0

    def generate(self, messages, temperature=None, max_tokens=None):
        self.calls += 1
        msg = messages[0]
        color = msg.images[0].getpixel((0, 0))
        text = msg.text
        if "Chỉ trả về DUY NHẤT một đối tượng JSON" in text:  # prompt phân loại
            if color == (255, 0, 0):
                return '{"chart_type": "bar_chart", "non_chart_kind": "", "reason": "cột"}'
            if color == (0, 0, 255):
                return '{"chart_type": "not_chart", "non_chart_kind": "table", "reason": "bảng"}'
            return "không phải json"
        intent = next(i for i in QUESTION_INTENTS if f"Ý ĐỊNH: {i}" in text)
        ev = [{"item": "Q1", "value": "5", "source": "image"}]
        items = [
            {"question": f"Câu {intent} số 1?", "answer": "5", "answer_kind": "numeric", "steps": "single", "evidence": ev, "calculation": ""},
            {"question": f"Câu {intent} số 1?", "answer": "5", "answer_kind": "numeric", "steps": "single", "evidence": ev, "calculation": ""},  # trùng
            {"question": f"Câu {intent} không bằng chứng?", "answer": "7", "answer_kind": "numeric"},  # phải bị loại
        ]
        return "```json\n" + json.dumps(items, ensure_ascii=False) + "\n```"


def make_input(root: Path) -> None:
    for stem, colors in {"Báo cáo A": [(255, 0, 0), (0, 0, 255)], "Báo cáo B": [(255, 255, 0)]}.items():
        (root / f"{stem}.pdf").write_bytes(b"%PDF-1.4 fake")
        d = root / stem
        (d / "figures").mkdir(parents=True)
        ctx = []
        for i, color in enumerate(colors, start=1):
            name = f"p001_f{i:02d}.png"
            Image.new("RGB", (200, 200), color).save(d / "figures" / name)
            ctx.append({"figure": f"figures/{name}", "pdf": f"{stem}.pdf", "page": 1, "index": i,
                        "caption": f"Hình {i}", "context_before": "a " * 400, "context_after": "b " * 400})
        (d / "context.json").write_text(json.dumps(ctx, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    assert slugify("Báo cáo Đầu tư 2025") == "Bao_cao_Dau_tu_2025"
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        inp, work, out = tmp / "in", tmp / "work", tmp / "out"
        inp.mkdir()
        work.mkdir()
        make_input(inp)

        docs = discover_docs(inp)
        assert [d["processed"] for d in docs] == [True, True], docs
        items = collect_figures(docs, work, ctx_words=100)
        assert len(items) == 3
        assert len(items[0]["context_before"].split()) == 100

        options = {"n_questions": 2, "max_image_side": 128}
        qa_worker(0, items[:2], work, "cpu", "fake", False, options, mllm_factory=FakeMLLM)
        assert load_done_keys(work) == {items[0]["key"], items[1]["key"]}
        qa_worker(1, items[2:], work, "cpu", "fake", False, options, mllm_factory=FakeMLLM)
        assert len(load_done_keys(work)) == 3

        report = assemble_chartx(work, out)
        ann = json.loads((out / ANNOTATION_NAME).read_text(encoding="utf-8"))
        print(json.dumps(report, ensure_ascii=False, indent=2))
        assert report["figures_processed"] == 3 and report["charts_kept"] == 1
        assert report["qa_pairs"] == len(ann) == len(QUESTION_INTENTS)  # trùng và thiếu bằng chứng bị loại
        assert report["skipped"] == {
            "không phải biểu đồ: table": 1,
            "phân loại thất bại (unknown)": 1,
        }, report["skipped"]
        a0 = ann[0]
        assert a0["chart_type"] == "bar_chart" and a0["img"] == f"./bar_chart/png/{a0['imgname']}.png"
        assert (out / "ChartX_png" / "bar_chart" / "png" / f"{a0['imgname']}.png").is_file()
        assert {"input", "output"} <= set(a0["QA"]) and a0["evidence"] and a0["sample_id"]
        assert len({a["sample_id"] for a in ann}) == len(ann)
        assert not list(out.rglob("*.zip"))
    print("OK: test_vichart_qa_builder")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
