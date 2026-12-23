"""Two independent CUDA processes for ViChartX, one ordered output for notebook 08."""
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

from src.config import PROJECT_ROOT, deep_update
from src.data.sampling import save_manifest
from .checkpoint import recover_rows, restore_checkpoint, run_signature
from .registry import exp_model_key, experiment_config, get_experiment
from .runner import _safe, finalize_run, run_experiment


def _worker():
    # CUDA_VISIBLE_DEVICES is set before this interpreter starts.
    import torch

    job = json.load(sys.stdin)
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Mỗi tiến trình phải thấy đúng 1 GPU.")
    print(f"CUDA_VISIBLE_DEVICES={os.environ['CUDA_VISIBLE_DEVICES']} | {torch.cuda.get_device_name(0)}")
    run_experiment(**job, demo_samples=0, write_report=False)


def _stream(proc, rank, path):
    with path.open("a", encoding="utf-8") as log, proc.stdout:
        for line in proc.stdout:
            message = f"[GPU {rank}] {line.rstrip()}"
            print(message, flush=True)
            log.write(time.strftime("%Y-%m-%d %H:%M:%S ") + message + "\n")
            log.flush()


def _launch(jobs):
    devices = os.environ.get("CUDA_VISIBLE_DEVICES", "0,1").split(",")
    if len(devices) < 2 or devices[0].strip() == devices[1].strip():
        raise RuntimeError("Cần hai GPU khác nhau. Chọn T4 x2.")
    processes, readers = {}, []
    try:
        for rank, job in jobs.items():
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=devices[rank].strip(),
                       PYTHONIOENCODING="utf-8", TOKENIZERS_PARALLELISM="false",
                       HF_HUB_DISABLE_PROGRESS_BARS="1")
            proc = subprocess.Popen(
                [sys.executable, "-u", "-m", "src.experiments.dual_gpu"],
                cwd=PROJECT_ROOT, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
            )
            processes[rank] = proc
            log = Path(job["manifest"]).with_name("progress.log")
            reader = threading.Thread(target=_stream, args=(proc, rank, log), daemon=True)
            reader.start()
            readers.append(reader)
        for rank, proc in processes.items():
            with proc.stdin:
                json.dump(jobs[rank], proc.stdin, ensure_ascii=False)
        while any(p.poll() is None for p in processes.values()):
            time.sleep(0.5)
        failed = {rank: p.returncode for rank, p in processes.items() if p.returncode}
        if failed:
            raise RuntimeError(f"GPU lỗi (GPU: exit code) {failed}. Xem progress.log rồi chạy tiếp.")
    finally:
        for proc in processes.values():
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
        for reader in readers:
            reader.join()


def _write_rows(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(path)


def run_dual_gpu(name, samples, *, cfg, out_root, resume_root, model=None, lang="vi",
                 overrides=None, log_every=1, max_hours=11, shard_tag=""):
    """Split once by manifest parity. Return None while any sample needs a retry."""
    if not samples or max_hours <= 0:
        raise ValueError("Cần ít nhất một mẫu và MAX_HOURS > 0.")
    ids = [s.sample_id for s in samples]
    if len({_safe(sid) for sid in ids}) != len(ids):
        raise ValueError("Trùng sample_id hoặc đường dẫn trace.")
    exp = get_experiment(cfg, name)
    settings = experiment_config(cfg, exp, overrides)
    key = exp_model_key(exp, settings, model)
    signature = run_signature(samples, [name, key, lang, overrides or {}, cfg["models"].get(key)])
    out = Path(out_root).resolve() / f"{name}__{key}__vi_{signature}{shard_tag}"
    restore_checkpoint(out, resume_root)
    out.mkdir(parents=True, exist_ok=True)
    merged = out / "predictions.jsonl"
    parts = {rank: samples[rank::2] for rank in range(min(2, len(samples)))}
    # Resume a previous single-GPU run, including an interrupted migration.
    if merged.exists() and not (out / "gpu0/checkpoint.jsonl").exists():
        previous = recover_rows(merged, samples, name, key)
        lookup = {r["sample_id"]: r for r in previous}
        for rank in reversed(parts):
            folder = out / f"gpu{rank}"
            folder.mkdir(exist_ok=True)
            _write_rows(folder / "checkpoint.jsonl",
                        (lookup[s.sample_id] for s in parts[rank] if s.sample_id in lookup))
        merged.replace(out / "previous.jsonl")

    # Each process sees its assigned physical GPU as logical cuda:0.
    worker_overrides = {"models": {key: {"device": "cuda:0"}},
                        "tools": {"device": "cuda:0"}, "runtime": {"max_runtime_hours": max_hours}}
    jobs = {}
    for rank, part in parts.items():
        folder = out / f"gpu{rank}"
        manifest = save_manifest(part, folder / "manifest.json")
        jobs[rank] = dict(experiment=name, manifest=str(manifest), out_root=str(out.parent),
                          run_name=out.name, model=key, lang=lang, cfg=cfg,
                          overrides=deep_update(overrides or {}, worker_overrides), worker_id=rank, log_every=log_every)
        print(f"[GPU {rank}] {len(part)} mẫu | {folder}", flush=True)
    _launch(jobs)

    rows = {}
    for rank, part in parts.items():
        folder = out / f"gpu{rank}"
        valid = recover_rows(folder / "checkpoint.jsonl", part, name, key)
        print(f"[GPU {rank}] thành công {len(valid)}/{len(part)}", flush=True)
        for row in valid:
            rows[row["sample_id"]] = row
    missing = [sid for sid in ids if sid not in rows]
    if missing:
        print(f"Còn {len(missing)} mẫu. Lưu Output và chạy tiếp. Checkpoint: {out}", flush=True)
        return None
    configs = [out / f"gpu{i}/run_config.json" for i in parts] + [out / "run_config.json"]
    config = json.loads(next(p for p in configs if p.exists()).read_text(encoding="utf-8"))
    config.update(n_samples=len(samples), manifest=[f"gpu{i}/manifest.json" for i in parts],
                  samples_per_gpu=[len(part) for part in parts.values()])
    (out / "run_config.json").write_text(json.dumps(config, ensure_ascii=False, indent=1), encoding="utf-8")
    _write_rows(merged, (rows[sid] for sid in ids))
    summary = finalize_run(out, settings)
    print(f"Đã gộp {len(rows)}/{len(samples)} mẫu | acc {summary['overall_accuracy']}% | {out}", flush=True)
    return out


if __name__ == "__main__":
    _worker()
