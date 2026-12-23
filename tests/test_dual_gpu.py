"""Exercise actual child processes with scripted responses instead of CUDA."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
from unittest.mock import patch

from PIL import Image

from src.config import load_project_config
from src.data.chartqa_vn import ChartQASample
from src.experiments.dual_gpu import run_dual_gpu

_CHILD = """
import os, sys, time, types
from pathlib import Path
from tests.fakes import ScriptedMLLM
import src.experiments.runner as runner
import src.experiments.environment as environment
from src.experiments.dual_gpu import _worker
environment.environment_snapshot = lambda: {}
sys.modules["torch"] = types.SimpleNamespace(cuda=types.SimpleNamespace(
    device_count=lambda: 1, get_device_name=lambda i: 'mock'))
rank = os.environ["CUDA_VISIBLE_DEVICES"]
root = Path(os.environ["TEST_RUN"])
(root / rank).touch()
for i in range(200):
    if (root / "2").exists() and (root / "3").exists():
        break
    time.sleep(.05)
else:
    raise RuntimeError("Workers did not overlap")

def load(key, cfg):
    assert cfg["models"][key]["device"] == "cuda:0"
    fake = ScriptedMLLM(["44,9%" if key.startswith("chartinstruct") else "Final Answer: 44,9%"] * 5)
    original = fake.generate
    def generate(*args, **kwargs):
        with (root / rank).open("a") as log:
            log.write("x")
        return original(*args, **kwargs)
    fake.generate = generate
    return fake

runner.get_mllm = load
_worker()
"""


def test_parallel_resume_merge():
    popen = subprocess.Popen

    def launch(cmd, **kwargs):
        assert cmd[-1] == "src.experiments.dual_gpu"
        return popen([cmd[0], "-u", "-c", _CHILD], **kwargs)

    for exp in ["E3_chartinstruct", "E4_react_no_tools", "E5_react_basic_tools"]:
        with tempfile.TemporaryDirectory() as temp, patch("subprocess.Popen", launch), patch.dict(
            os.environ, TEST_RUN=temp, CUDA_VISIBLE_DEVICES="2,3"
        ):
            root = Path(temp)
            img = root / "chart.png"
            Image.new("RGB", (60, 60)).save(img)
            samples = [ChartQASample(sample_id=f"s{i}", image_path=str(img), query="Bao nhiêu?",
                                     label="44,9%", source="bar_chart", lang="vi") for i in range(5)]
            # One missing image on GPU 1, then a new session with the missing file restored.
            extra = root / "missing.png"
            samples[3].image_path = str(extra)
            cfg = load_project_config()
            old = root / "old"
            assert run_dual_gpu(exp, samples, cfg=cfg, out_root=old, resume_root=None) is None
            assert not list(old.rglob("predictions.jsonl"))
            journal = next(old.glob("*/gpu1/checkpoint.jsonl"))
            with journal.open("ab") as f:
                f.write(b'{"sample_id":')
            Image.new("RGB", (60, 60)).save(extra)
            out = run_dual_gpu(exp, samples, cfg=cfg, out_root=root / "new", resume_root=old)
            rows = [json.loads(line) for line in (out / "predictions.jsonl").read_text(encoding="utf-8").splitlines()]
            assert [r["sample_id"] for r in rows] == [s.sample_id for s in samples]
            assert all(r["correct"] for r in rows)
            assert len(list(out.rglob("predictions.jsonl"))) == 1
            assert len(list((out / "traces").glob("*.json"))) == 5
            for i, count in enumerate([3, 2]):
                assert (root / str(i + 2)).read_text() == "x" * count
                log = (out / f"gpu{i}/progress.log").read_text(encoding="utf-8")
                assert f"[GPU {i}]" in log and f"CUDA_VISIBLE_DEVICES={i+2}" in log
                assert "ETA" in log
            assert (out / "report.html").exists()
            assert journal.read_bytes().endswith(b":")
