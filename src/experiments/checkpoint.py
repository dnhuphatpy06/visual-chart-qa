"""Restore a ViChartX run from a mounted Kaggle output."""
import hashlib
import json
from pathlib import Path
import shutil
import tempfile


def run_signature(samples, settings):
    keys = [(s.sample_id, s.query, s.label, s.imgname) for s in samples]
    data = json.dumps([keys, settings], sort_keys=True, default=str).encode()
    return hashlib.sha256(data).hexdigest()[:16]


def restore_checkpoint(target, root):
    target = Path(target)
    if target.exists() or not root:
        return
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(root)
    matches = [p for p in [root, *root.rglob(target.name)]
               if p.name == target.name and ((p / "predictions.jsonl").is_file()
               or any(p.glob("gpu[01]/checkpoint.jsonl")))]
    if len(matches) > 1:
        raise ValueError(f"Chọn RESUME_ROOT cụ thể hơn: {matches}")
    if not matches:
        print(f"Không tìm thấy checkpoint {target.name} trong {root}. Chạy mới.", flush=True)
        return
    print(f"Khôi phục {matches[0]} -> {target}", flush=True)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        stage = Path(temp) / "run"
        shutil.copytree(matches[0], stage, copy_function=shutil.copyfile)
        stage.rename(target)


def recover_rows(path, samples, experiment, model):
    """Drop a torn final append and retry failed samples. Reject mixed runs."""
    if not path.exists():
        return []
    expected = {s.sample_id: s for s in samples}
    rows = {}
    lines = path.read_bytes().splitlines()
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except (UnicodeDecodeError, json.JSONDecodeError):
            if index != len(lines) - 1:
                raise
            print("Bỏ dòng cuối bị ngắt, chạy lại mẫu đó.", flush=True)
            break
        sid = row["sample_id"]
        sample = expected.get(sid)
        if (sample is None or row["experiment"] != experiment or row["model_key"] != model
                or row["query"] != sample.query or row["label"] != sample.label):
            raise ValueError(f"Checkpoint không cùng cấu hình hoặc dữ liệu: {sid}")
        if row.get("termination") != "error" and not row.get("error"):
            row["image_path"] = sample.image_path
            rows[sid] = row
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for row in rows.values():
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(path)
    return list(rows.values())
