import json
from pathlib import Path
import tempfile
from unittest.mock import patch

from PIL import Image

from src.data.chartqa_vn import ChartQASample
from src.evaluation.metrics import is_answer_correct, evaluate_predictions
from src.experiments.runner import run_experiment
from tests.fakes import ScriptedMLLM


def test_vi_units():
    for pred, label, expected in [
        ("8160 tỷ VND", "8.160 tỷ đồng", True),
        ("1.000 tỷ đồng", "1 nghìn tỷ đồng", True),
        ("1 tỷ đồng", "1 nghìn tỷ đồng", False),
        ("2 triệu USD", "2 tỷ USD", False),
        ("2 tỷ VND", "2 tỷ USD", False),
        ("5%", "5 điểm %", False),
        ("5 điểm phần trăm", "4,957 điểm %", True),
        ("4957", "4,957 điểm %", False),
        ("0.449", "44,9%", True),
        ("2.06 lần", "2,06x", True),
        ("-5550", "-5.550", True),
        ("1346.07", "1.346,07 điểm", True),
        ("2023", "2024", False),
        ("27/03/2024", "26/03/2024", False),
        ("Kết quả là 20 tỷ đồng.", "20 triệu đồng", False),
        ("Kết quả là 20 tỷ đồng.", "20 tỷ đồng", True),
    ]:
        assert is_answer_correct(pred, label, lang="vi")[0] == expected, (pred, label)
    assert evaluate_predictions([dict(sample_id="a", lang="vi", prediction="5%", label="5 điểm %")])["overall_accuracy"] == 0


def test_kaggle_resume():
    for exp in ["E3_chartinstruct", "E4_react_no_tools", "E5_react_basic_tools"]:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            image = root / "c.png"
            Image.new("RGB", (80, 80)).save(image)
            samples = [ChartQASample(sample_id=f"s{i}", image_path=str(image), query="Bao nhiêu?",
                                     label="44,9%", source="bar_chart", lang="vi") for i in range(2)]
            fake = ScriptedMLLM(["44,9%" if exp.startswith("E3") else "Final Answer: 44,9%"] * 3)
            with patch("src.experiments.runner.get_mllm", return_value=fake):
                old = run_experiment(exp, samples[:1], out_root=root / "old", demo_samples=0)
                path = old / "predictions.jsonl"
                with path.open("ab") as f:
                    f.write(b'{"sample_id":"s1","prediction":"\xe1')
                args = dict(out_root=root / "new", resume_root=str(root / "old"), demo_samples=0)
                new = run_experiment(exp, samples, **args)
                run_experiment(exp, samples, **args)
            rows = [json.loads(line) for line in (new / path.name).read_text(encoding="utf-8").splitlines()]
            assert [r["sample_id"] for r in rows] == ["s0", "s1"]
            assert all(r["correct"] for r in rows), rows
            assert len(fake.calls) == 2
            assert path.read_bytes().endswith(b"\xe1")
            assert (new / "traces/s0.json").exists()
