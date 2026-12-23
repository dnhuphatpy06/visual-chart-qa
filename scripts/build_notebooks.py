"""Sinh các notebook thí nghiệm Kaggle (notebooks/00_*.ipynb ... 06_*.ipynb) từ một nguồn duy nhất.

Các notebook dùng chung khối ô (clone repo, cài thư viện, kiểm tra GPU, dò dataset + manifest, in prompt, demo,
chạy toàn bộ, kết quả, lưu zip); sửa nội dung ở đây rồi chạy lại script thay vì sửa tay từng notebook.
Script chỉ ghi file JSON, không chạy model.

Usage:
    python scripts/build_notebooks.py                 # ghi vào notebooks/
    python scripts/build_notebooks.py --out /tmp/nb   # ghi vào thư mục khác
"""

from __future__ import annotations

import argparse
import json
import textwrap
from pathlib import Path
from typing import Any


def md(text: str) -> dict[str, Any]:
    """Tạo ô markdown.

    Args:
        text: Nội dung (được dedent).

    Returns:
        Dict ô nbformat.
    """
    return {"cell_type": "markdown", "metadata": {}, "source": _lines(text)}


def code(text: str) -> dict[str, Any]:
    """Tạo ô code.

    Args:
        text: Mã Python (được dedent).

    Returns:
        Dict ô nbformat.
    """
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": _lines(text)}


def _lines(text: str) -> list[str]:
    """Dedent và tách thành danh sách dòng theo định dạng nbformat.

    Args:
        text: Văn bản.

    Returns:
        Danh sách dòng (giữ ký tự xuống dòng, trừ dòng cuối).
    """
    text = textwrap.dedent(text).strip("\n")
    parts = text.split("\n")
    return [p + "\n" for p in parts[:-1]] + [parts[-1]]


def notebook(cells: list[dict[str, Any]]) -> dict[str, Any]:
    """Bọc danh sách ô thành notebook (metadata Kaggle: GPU T4, bật Internet).

    Args:
        cells: Các ô.

    Returns:
        Dict notebook nbformat 4.
    """
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
            "kaggle": {"accelerator": "nvidiaTeslaT4", "isGpuEnabled": True, "isInternetEnabled": True, "dataSources": []},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


# ----------------------------------------------------------------------------------------------
# Khối dùng chung
# ----------------------------------------------------------------------------------------------
def config_cell(experiments: list[str], extra: str = "") -> dict[str, Any]:
    """Ô cấu hình đầu notebook (người dùng chỉ cần sửa ô này).

    Args:
        experiments: Danh sách thí nghiệm mặc định.
        extra: Dòng cấu hình bổ sung.

    Returns:
        Ô code.
    """
    exps = ", ".join(repr(e) for e in experiments)
    return code(f'''
        # ==================== CẤU HÌNH (chỉ cần sửa ô này) ====================
        REPO_URL = "https://github.com/dnhuphatpy06/visual-chart-qa.git"
        BRANCH = "main"
        DATA_ROOT = "/kaggle/input"        # nơi Kaggle mount dataset (Add Input); dataset phải có cấu trúc ChartX
        DATASET_HINT = None                # chuỗi con tên dataset khi có nhiều input (vd "chartx", "vichart"); None = lớn nhất
        SUBSET_NAME = "per10"              # tên manifest; CÙNG tên + cùng tham số => cùng tập mẫu ở mọi notebook
        PER_TYPE = 10                      # số mẫu mỗi loại biểu đồ (0 = không phân tầng)
        SIZE = 0                           # tổng số mẫu (0 = không giới hạn / trần tổng khi dùng PER_TYPE)
        ONLY_UNANNOTATED = False           # True = bỏ biểu đồ có in số (ChartX *_num)
        SEED = 42
        LIMIT = None                       # chạy thử N mẫu đầu (None = toàn bộ manifest)
        START_IDX = 0                      # chia lô chạy song song nhiều acc Kaggle (vd Acc1: 0..575, Acc2: 575..None)
        END_IDX = None                     # None = chạy tới hết danh sách
        LANG = "auto"                      # "en" | "vi" | "auto" (đoán theo câu hỏi)
        MODEL = None                       # None = model trong configs/experiments.yaml (vd "qwen25_vl_7b_local")
        EXPERIMENTS = [{exps}]
        OVERRIDES = {{}}                   # ghi đè cấu hình, vd {{"agent": {{"max_steps": 8}}}}
        DEMO_SAMPLES = 1                   # số mẫu chạy demo in chi tiết từng bước
        WORK = "/kaggle/working"
        OUT_ROOT = f"{{WORK}}/results"       # kết quả chính
        DEMO_ROOT = f"{{WORK}}/demo"         # kết quả demo (tách riêng để không lẫn vào so sánh)
        MANIFEST_DIR = f"{{WORK}}/manifests"
        {extra}
    ''')


SETUP_MD = md('''
    ## 1. Chuẩn bị môi trường
    Clone (hoặc pull) code từ GitHub, cài thư viện, kiểm tra GPU. Repo private: thêm Kaggle Secret `GITHUB_TOKEN`.
    Các Secret tùy chọn: `HF_TOKEN` (tải model gated), `GEMINI_API_KEY` / `OPENAI_API_KEY` (nếu dùng preset API).
''')

SETUP_CODE = code('''
    import os, sys, subprocess
    REPO_DIR = f"{WORK}/visual-chart-qa"
    url = REPO_URL
    try:  # repo private: dùng token trong Kaggle Secrets
        from kaggle_secrets import UserSecretsClient
        _tok = UserSecretsClient().get_secret("GITHUB_TOKEN")
        url = REPO_URL.replace("https://", f"https://{_tok}@")
    except Exception:
        pass
    if not os.path.exists(REPO_DIR):
        subprocess.run(["git", "clone", "--depth", "1", "-b", BRANCH, url, REPO_DIR], check=True)
    else:
        subprocess.run(["git", "-C", REPO_DIR, "pull", "--ff-only"], check=False)
    os.chdir(REPO_DIR)
    sys.path.insert(0, REPO_DIR)
    print("Code tại:", REPO_DIR)
''')

PIP_CODE = code('''
    !pip install -q -r requirements.txt 2>&1 | tail -n 3
''')

ENV_CODE = code('''
    import json
    from src.config import load_project_config
    from src.experiments.environment import (assign_devices, code_version, environment_snapshot, is_kaggle,
                                             load_kaggle_secrets, require_gpu)

    gpus = require_gpu(1)              # dừng ngay nếu không có GPU (KHÔNG chạy model trên CPU)
    for g in gpus:
        print(g)
    print("Secrets đã nạp:", load_kaggle_secrets())
    cfg = load_project_config()
    cfg = assign_devices(cfg)          # 2 GPU: MLLM ở cuda:0, SAM + OCR ở cuda:1
    print("tools.device =", cfg["tools"]["device"], "| code version:", code_version())
''')

VISION_SETUP_CODE = code('''
    # Công cụ thị giác của ChartAgent: Tesseract (apt) + EasyOCR + SAM
    from src.experiments.environment import ensure_sam_weights, install_ocr_packages
    print("Tesseract:", install_ocr_packages("vi" if LANG in ("vi", "auto") else "en"))
    print("SAM weights:", ensure_sam_weights(cfg, search_root=DATA_ROOT))   # tìm trong input trước, không có thì tải
''')

DATA_MD = md('''
    ## 2. Dữ liệu và manifest
    Tự dò dataset ChartX-format trong `/kaggle/input` (file annotation JSON có `chart_type`, `imgname`, `img`, `QA`;
    ảnh ở `<chart_type>/png/<imgname>.png`). Tập con được chọn có seed cố định và lưu thành manifest JSON — mọi
    notebook dùng cùng `SUBSET_NAME`/`PER_TYPE`/`SEED` sẽ chạy trên **đúng cùng các mẫu**.
''')

DATA_CODE = code('''
    from pathlib import Path
    import pandas as pd
    from src.data import discover_datasets, load_chartx, load_manifest, pick_dataset, save_manifest, select_subset

    layouts = discover_datasets(DATA_ROOT)
    for lay in layouts:
        print(lay)
    assert layouts, f"Không tìm thấy dataset ChartX-format nào trong {DATA_ROOT} (Add Input trên Kaggle)"
    lay = pick_dataset(layouts, DATASET_HINT)
    manifest_path = Path(MANIFEST_DIR) / f"{Path(lay.annotation_path).stem}_{SUBSET_NAME}.json"
    if manifest_path.exists():
        samples = load_manifest(manifest_path)
        print("Dùng lại manifest:", manifest_path)
    else:
        all_samples, stats = load_chartx(lay.annotation_path, lay.images_root, verbose=False)
        print("Thống kê dataset:", {k: v for k, v in stats.items() if k != "by_type"})
        samples = select_subset(all_samples, per_type=PER_TYPE or None, size=SIZE or None,
                                only_unannotated=ONLY_UNANNOTATED, seed=SEED)
        save_manifest(samples, manifest_path)
        print("Đã tạo manifest:", manifest_path)
    print(f"{len(samples)} mẫu")
    df_samples = pd.DataFrame([s.to_dict() for s in samples])
    display(df_samples.groupby(["source"]).size().rename("n").to_frame().T)
    display(df_samples[["sample_id", "source", "chart_type", "is_annotated", "lang", "query", "label"]].head(8))
''')

PREVIEW_CODE = code('''
    # Xem nhanh vài biểu đồ trong manifest
    import matplotlib.pyplot as plt
    from src.experiments.runner import open_image
    fig, axes = plt.subplots(1, 4, figsize=(20, 4.5))
    for ax, s in zip(axes, samples[:: max(1, len(samples) // 4)][:4]):
        ax.imshow(open_image(s.image_path)); ax.axis("off")
        ax.set_title(f"[{s.source}] {s.query[:60]}\\nGT: {s.label}", fontsize=9)
    plt.tight_layout(); plt.show()
''')

PROMPTS_MD = md('''
    ## 3. Prompt được sử dụng
    In nguyên văn các prompt của thí nghiệm (cũng được lưu trong `run_config.json` của mỗi lần chạy).
''')

PROMPTS_CODE = code('''
    from src.experiments.registry import experiment_config, get_experiment
    from src.experiments.runner import prompts_used, resolve_lang

    for name in EXPERIMENTS:
        exp = get_experiment(cfg, name)
        ecfg = experiment_config(cfg, exp, OVERRIDES)
        lang = resolve_lang(LANG, samples, ecfg)
        print("#" * 100, f"\\n# {name}: {exp.get('title')}  (lang={lang})\\n" + "#" * 100)
        for key, text in prompts_used(exp, ecfg, lang).items():
            print(f"\\n===== {key} ({len(text)} ký tự) =====\\n{text}")
''')

DEMO_MD = md('''
    ## 4. Demo một mẫu (in chi tiết từng bước)
    Chạy trên `DEMO_SAMPLES` mẫu đầu với chế độ echo: in metadata, định tuyến, từng lượt gọi model và phản hồi,
    code / kết quả tool / ảnh trung gian. Sau đó hiển thị trace HTML đầy đủ.
''')

DEMO_CODE = code('''
    from src.experiments import run_experiment
    from src.visualization import show_trace

    demo_dirs = {}
    for name in EXPERIMENTS:
        demo_dirs[name] = run_experiment(name, samples[:DEMO_SAMPLES], out_root=DEMO_ROOT, model=MODEL, lang=LANG,
                                         overrides=OVERRIDES, demo_samples=DEMO_SAMPLES, cfg=cfg, resume=False,
                                         write_report=False)
''')

DEMO_SHOW_CODE = code('''
    for name, d in demo_dirs.items():
        print("=" * 30, name)
        show_trace(d, samples[0].sample_id)
''')

RUN_MD = md('''
    ## 5. Chạy toàn bộ manifest
    Có `resume`: nếu phiên Kaggle bị ngắt, chạy lại ô này sẽ bỏ qua mẫu đã xong (khi giữ `/kaggle/working`).
    Mỗi lần chạy ghi `<OUT_ROOT>/<experiment>__<model>/`: `predictions.jsonl`, `traces/*.json`, `artifacts/`,
    `eval.json`, `summary.md`, `report.html`, `run_config.json`.
''')

RUN_CODE = code('''
    from src.experiments import release_mllm
    from src.experiments.registry import exp_model_key, get_experiment

    batch_samples = samples[START_IDX:END_IDX]
    shard_tag = f"__{START_IDX}_{END_IDX or 'end'}" if (START_IDX or END_IDX is not None) else ""
    if shard_tag:
        print(f"Chạy lô [{START_IDX}:{END_IDX}] -> {len(batch_samples)}/{len(samples)} mẫu")
    run_dirs = {}
    for name in EXPERIMENTS:
        mkey = exp_model_key(get_experiment(cfg, name), cfg, MODEL)
        rname = f"{name}__{mkey}{shard_tag}"
        run_dirs[name] = run_experiment(name, batch_samples, out_root=OUT_ROOT, model=MODEL, lang=LANG,
                                        limit=LIMIT, overrides=OVERRIDES, demo_samples=0, cfg=cfg, resume=True,
                                        run_name=rname)
    run_dirs
''')

RESULT_MD = md('''
    ## 6. Kết quả
    Độ chính xác (sai số tương đối 5%), phân rã theo loại biểu đồ / route / kiểu đáp án, bảng dự đoán.
''')

RESULT_CODE = code('''
    from IPython.display import Markdown
    COLS = ["sample_id", "source", "query", "label", "prediction", "correct", "route", "termination", "steps",
            "mllm_calls", "tool_calls", "latency_sec", "error"]
    preds_by_exp = {}
    for name, d in run_dirs.items():
        display(Markdown((d / "summary.md").read_text(encoding="utf-8")))
        preds = pd.read_json(d / "predictions.jsonl", lines=True)
        preds_by_exp[name] = preds
        display(preds[[c for c in COLS if c in preds.columns]].head(20))
''')

INSPECT_CODE = code('''
    # Xem trace đầy đủ của 1 mẫu ĐÚNG và 1 mẫu SAI cho mỗi thí nghiệm
    for name, d in run_dirs.items():
        preds = preds_by_exp[name]
        for flag in (True, False):
            rows = preds[preds["correct"] == flag]
            if len(rows):
                print("=" * 30, name, "CORRECT" if flag else "WRONG", rows.iloc[0]["sample_id"])
                show_trace(d, rows.iloc[0]["sample_id"])
''')

SAVE_MD = md('''
    ## 7. Lưu kết quả
    Nén thư mục kết quả để tải về (Output của Kaggle). `report.html` mở được offline (ảnh nhúng sẵn).
''')

SAVE_CODE = code('''
    import shutil
    for name, d in run_dirs.items():
        z = shutil.make_archive(str(Path(WORK) / d.name), "zip", d)
        print("Đã nén:", z, "| report:", d / "report.html")
''')


def header(title: str, body: str) -> dict[str, Any]:
    """Ô tiêu đề + mô tả thí nghiệm.

    Args:
        title: Tiêu đề.
        body: Mô tả (markdown).

    Returns:
        Ô markdown.
    """
    return md(f"# {title}\n\n{textwrap.dedent(body).strip()}")


STANDARD = [SETUP_MD, SETUP_CODE, PIP_CODE, ENV_CODE, DATA_MD, DATA_CODE, PREVIEW_CODE, PROMPTS_MD, PROMPTS_CODE,
            DEMO_MD, DEMO_CODE, DEMO_SHOW_CODE, RUN_MD, RUN_CODE, RESULT_MD, RESULT_CODE, INSPECT_CODE, SAVE_MD, SAVE_CODE]

SAVED_INFO = '''
    **Thông tin được lưu cho mỗi mẫu** (`traces/<sample_id>.json`, xem bằng `show_trace` hoặc `report.html`):
    câu hỏi, đáp án đúng, prompt đầy đủ, phản hồi thô của model, độ trễ và số token mỗi lượt gọi, đáp án sau khi
    parse, cách kết thúc{extra}.
'''

# ----------------------------------------------------------------------------------------------
# Từng notebook
# ----------------------------------------------------------------------------------------------
NOTEBOOKS = {}

NOTEBOOKS["01_baseline_zeroshot.ipynb"] = [
    header("E1 — Baseline zero-shot MLLM", '''
        MLLM gốc (mặc định Qwen2.5-VL-7B 4-bit trên Kaggle 2×T4) trả lời trực tiếp từ ảnh với prompt zero-shot
        của paper (Appendix N.2.1), không suy luận trung gian, không tool. Đây là mốc thấp nhất để so với ChartAgent.
    ''' + SAVED_INFO.format(extra="")),
    config_cell(["E1_zeroshot"]),
] + STANDARD

NOTEBOOKS["02_baseline_cot.ipynb"] = [
    header("E2 — Baseline Chain-of-Thought MLLM", '''
        Cùng MLLM gốc, prompt CoT (Appendix N.2.2): yêu cầu suy luận từng bước rồi kết thúc bằng
        `My final answer is ...`. Đây là **base MLLM** của ChartAgent (cũng là đường direct/fallback trong E6),
        nên chênh lệch E6 − E2 là phần đóng góp của tác tử + tool.
    ''' + SAVED_INFO.format(extra=", toàn bộ chuỗi suy luận CoT")),
    config_cell(["E2_cot"]),
] + STANDARD

NOTEBOOKS["03_baseline_chart_specific.ipynb"] = [
    header("E3 — Baseline mô hình chuyên biểu đồ (ChartInstruct / ChartGemma)", '''
        Mô hình được tinh chỉnh riêng cho biểu đồ, trả lời trực tiếp với prompt gốc của model
        (`"<image>\\n Question: {question} Answer: "` cho ChartInstruct). Mặc định chỉ chạy E3 (ChartInstruct-LLaMA2-7B,
        4-bit); thêm `"E3b_chartgemma"` vào `EXPERIMENTS` để chạy ChartGemma. Giữa hai model, model trước được giải
        phóng khỏi GPU.
    ''' + SAVED_INFO.format(extra="")),
    config_cell(["E3_chartinstruct"]),
] + STANDARD[:12] + [RUN_MD, code('''
    from src.experiments import release_mllm
    from src.experiments.registry import exp_model_key, get_experiment

    batch_samples = samples[START_IDX:END_IDX]
    shard_tag = f"__{START_IDX}_{END_IDX or 'end'}" if (START_IDX or END_IDX is not None) else ""
    if shard_tag:
        print(f"Chạy lô [{START_IDX}:{END_IDX}] -> {len(batch_samples)}/{len(samples)} mẫu")
    run_dirs = {}
    for name in EXPERIMENTS:
        mkey = exp_model_key(get_experiment(cfg, name), cfg, MODEL)
        rname = f"{name}__{mkey}{shard_tag}"
        run_dirs[name] = run_experiment(name, batch_samples, out_root=OUT_ROOT, model=MODEL, lang=LANG,
                                        limit=LIMIT, overrides=OVERRIDES, demo_samples=0, cfg=cfg, resume=True,
                                        run_name=rname)
        release_mllm()   # giải phóng VRAM trước khi nạp model chuyên biểu đồ tiếp theo
    run_dirs
''')] + STANDARD[14:]

NOTEBOOKS["04_ablation_react_no_tools.ipynb"] = [
    header("E4 — Ablation: ReAct không tool thị giác", '''
        MLLM gốc chạy vòng ReAct (Appendix N.2.3) nhưng **không có tool thị giác**: chỉ được viết Python thuần
        (tính toán số học trên các giá trị tự ước lượng từ ảnh), không được truy cập ảnh trong code.
        So với E2 cho thấy lợi ích của việc "suy luận nhiều bước + tính toán"; so với E6 cho thấy lợi ích của tool.
    ''' + SAVED_INFO.format(extra=", và với mỗi bước ReAct: Thought, code, stdout/lỗi, Observation gửi lại model")),
    config_cell(["E4_react_no_tools"]),
] + STANDARD

NOTEBOOKS["05_ablation_react_basic_tools.ipynb"] = [
    header("E5 — Ablation: ReAct + tool ảnh cơ bản (crop / zoom)", '''
        Vòng ReAct với hai tool ảnh tổng quát `crop(image, box)` và `zoom(image, factor, box)`; ảnh tạo ra bằng
        `display()` được gửi lại model làm quan sát. Kiểm tra giả thuyết: chỉ "nhìn kỹ hơn" có đủ không, hay cần các
        tool chuyên biệt cho biểu đồ (E6).
    ''' + SAVED_INFO.format(extra=", và với mỗi bước: Thought, code, lời gọi tool (tham số, kết quả), ảnh crop/zoom")),
    config_cell(["E5_react_basic_tools"]),
] + STANDARD

AGENT_EXTRA = ''', và với mỗi bước ReAct: Thought, code, lời gọi tool (tham số, kết quả, lỗi, thời gian),
    stdout, ảnh trung gian (tool tự phát + `display()`), Observation gửi lại model; cùng các giai đoạn pipeline
    (metadata trích xuất, phân loại câu hỏi, quyết định định tuyến + lý do, ví dụ ICL được chọn, fallback)'''

AGENT_ANALYSIS_MD = md('''
    ## 6b. Phân tích quỹ đạo tác tử
    - Metadata do orchestrator trích xuất (loại biểu đồ, có in số hay không) so với nhãn dataset.
    - Phân phối route (direct / agent_loop / fallback) và accuracy theo route.
    - Thống kê tool: số lần gọi, tỉ lệ lỗi, thời gian; tự sửa lỗi (lỗi thực thi rồi vẫn trả lời đúng).
    - Bảng mọi bước ReAct của mọi mẫu (`steps.csv`) để phân tích lỗi định tính.
''')

AGENT_ANALYSIS_CODE = code('''
    from src.agent.trace import safe_name
    from src.evaluation.trajectory_stats import load_traces

    for name, d in run_dirs.items():
        ev = json.loads((d / "eval.json").read_text(encoding="utf-8"))
        traj = ev.get("trajectory", {})
        print("=" * 30, name)
        for key in ("route_distribution", "termination_distribution", "fallback_rate", "self_recovery", "steps",
                    "metadata", "question_type", "icl_examples"):
            if key in traj:
                print(f"{key}: {json.dumps(traj[key], ensure_ascii=False)}")
        if traj.get("tool_usage"):
            display(pd.DataFrame(traj["tool_usage"]).T.sort_values("calls", ascending=False))

        # Bảng metadata + định tuyến của từng mẫu
        rows, step_rows = [], []
        for tr in load_traces(d / "traces"):
            st = {s["name"]: s for s in tr.get("stages", [])}
            meta = st.get("metadata", {}).get("metadata", {}) or {}
            rows.append({"sample_id": tr["sample_id"], "gt_type": tr.get("source"),
                         "pred_chart_type": meta.get("chart_type"), "annotation_type": meta.get("annotation_type"),
                         "question_type": st.get("question_type", {}).get("question_type"),
                         "routing": st.get("routing", {}).get("reason"), "icl": st.get("icl", {}).get("icl_example"),
                         "route": tr["final"].get("route"), "termination": tr["final"].get("termination"),
                         "correct": tr.get("evaluation", {}).get("correct")})
            for s in tr.get("steps", []):
                calls = [c for c in s.get("tool_calls", []) if c.get("depth", 1) == 1]
                step_rows.append({"sample_id": tr["sample_id"], "step": s.get("step"), "event": s.get("event"),
                                  "thought": (s.get("thought") or "")[:200],
                                  "tools": ", ".join(c["name"] for c in calls),
                                  "tool_errors": sum(1 for c in calls if c.get("error")),
                                  "stdout": (s.get("stdout") or "")[:200], "error": (s.get("error") or "")[:200],
                                  "n_images": len(s.get("images", []))})
        df_meta, df_steps = pd.DataFrame(rows), pd.DataFrame(step_rows)
        df_meta.to_csv(d / "metadata_routing.csv", index=False)
        df_steps.to_csv(d / "steps.csv", index=False)
        display(df_meta.head(20))
        if len(df_meta):
            display(pd.crosstab(df_meta["route"], df_meta["correct"], margins=True))
        display(df_steps.head(30))
''')

GALLERY_CODE = code('''
    # Ảnh trung gian của một mẫu đi qua vòng agent (đánh dấu SAM, legend, cột được chọn, ...)
    import matplotlib.pyplot as plt
    from PIL import Image
    for name, d in run_dirs.items():
        agent_rows = preds_by_exp[name][preds_by_exp[name]["route"] == "agent_loop"]
        if not len(agent_rows):
            continue
        sid = agent_rows.iloc[0]["sample_id"]
        imgs = sorted((d / "artifacts" / safe_name(sid)).glob("*.png"))[:12]
        if not imgs:
            continue
        cols = 4
        fig, axes = plt.subplots((len(imgs) + cols - 1) // cols, cols, figsize=(20, 4.5 * ((len(imgs) + cols - 1) // cols)))
        for ax in axes.flat:
            ax.axis("off")
        for ax, p in zip(axes.flat, imgs):
            ax.imshow(Image.open(p)); ax.set_title(p.name, fontsize=8)
        plt.suptitle(f"{name} — {sid}"); plt.tight_layout(); plt.show()
''')

VISION_STATS_CODE = code('''
    for name, d in run_dirs.items():
        p = d / "vision_stats.json"
        if p.exists():
            print(name, "vision stats (OCR/SAM calls, cache hits):", p.read_text(encoding="utf-8"))
''')

AGENT_STANDARD = ([SETUP_MD, SETUP_CODE, PIP_CODE, ENV_CODE, VISION_SETUP_CODE] + STANDARD[4:17]
                  + [AGENT_ANALYSIS_MD, AGENT_ANALYSIS_CODE, GALLERY_CODE, VISION_STATS_CODE] + STANDARD[17:])

NOTEBOOKS["06_chartagent.ipynb"] = [
    header("E6 — ChartAgent đầy đủ", '''
        Tái cài đặt ChartAgent (ACL 2026):
        1. **Orchestrator** trích xuất metadata biểu đồ (prompt N.1.3: loại biểu đồ, tiêu đề, legend, trục, có in số hay không).
        2. **Phân loại câu hỏi** numeric / qualitative và **Smart Routing**: biểu đồ có in số hoặc câu hỏi định tính →
           trả lời trực tiếp bằng MLLM (CoT); biểu đồ không in số + câu hỏi số → vòng tác tử.
        3. **Vòng ReAct đa phương thức** với 16 tool (7 tổng quát + 9 chuyên biệt: SAM, OCR, định vị trục, nội suy
           pixel→giá trị, cột, box plot, đường, radial, ...), **ICL theo loại biểu đồ** (N.1.4), **tự kiểm chứng
           bằng ảnh trung gian** gửi lại model.
        4. **Fallback** về MLLM gốc khi tool không đáng tin hoặc hết số bước.

        Phần cứng: Kaggle 2×T4 — MLLM ở `cuda:0`, SAM + OCR ở `cuda:1`.
    ''' + SAVED_INFO.format(extra=AGENT_EXTRA)),
    config_cell(["E6_chartagent"]),
] + AGENT_STANDARD

# ----------------------------------------------------------------------------------------------
# 00: kiểm tra môi trường + tool (không cần MLLM)
# ----------------------------------------------------------------------------------------------
NOTEBOOKS["00_setup_and_tools_check.ipynb"] = [
    header("00 — Kiểm tra môi trường, dữ liệu và các tool thị giác", '''
        Chạy notebook này đầu tiên trên Kaggle (GPU T4 x2, bật Internet, Add Input dataset ChartX-format) để kiểm tra:
        GPU, OCR (Tesseract / EasyOCR), SAM, đọc dataset + tạo manifest, và chạy thử từng tool của ChartAgent trên một
        biểu đồ thật (có ghi vết lời gọi tool + ảnh trung gian). Ô cuối (tùy chọn) nạp MLLM và gọi thử một lần.
    '''),
    config_cell(["E6_chartagent"], extra='CHECK_MLLM = False             # True = nạp MLLM và gọi thử một lần'),
    SETUP_MD, SETUP_CODE, PIP_CODE, ENV_CODE, VISION_SETUP_CODE, DATA_MD, DATA_CODE, PREVIEW_CODE,
    md('''
        ## 3. Kiểm tra OCR và SAM
        Cấu hình registry công cụ thị giác theo `configs/default.yaml`, chạy OCR và SAM trên một biểu đồ.
    '''),
    code('''
        from src.tools import configure_from_config
        from src.tools.models_loader import get_vision_registry
        from src.experiments.runner import open_image

        reg = configure_from_config(cfg, lang="vi" if LANG == "vi" else "en")
        print("device:", reg.effective_device(), "| SAM available:", reg.sam_available())
        bar_samples = [s for s in samples if "bar" in s.source] or samples
        s0 = bar_samples[0]
        img = open_image(s0.image_path)
        print(s0.sample_id, "|", s0.query, "| GT:", s0.label)
        display(img)
        dets = reg.run_ocr(img)
        print(f"OCR: {len(dets)} vùng chữ")
        for d in dets[:15]:
            print("  ", d)
        masks = reg.generate_sam_masks(img) if reg.sam_available() else []
        print(f"SAM: {len(masks)} mask")
    '''),
    md('''
        ## 4. Chạy thử các tool (ghi vết như trong agent)
        Mỗi lời gọi được ghi lại (tham số, kết quả, lỗi, thời gian); ảnh minh họa do tool phát ra được hiển thị.
    '''),
    code('''
        from src.tools import (annotate_legend, axis_localizer, compute_bar_height, get_bar, interpolate_pixel_to_value,
                               segment_and_mark, capture_tool_calls)

        def try_call(label, fn, *a, **kw):
            """Gọi tool, in kết quả hoặc lỗi (không dừng notebook)."""
            try:
                out = fn(*a, **kw)
                print(f"[OK] {label}: {str(out)[:300]}")
                return out
            except Exception as exc:
                print(f"[ERR] {label}: {type(exc).__name__}: {exc}")
                return None

        with capture_tool_calls() as log:
            leg = try_call("annotate_legend", annotate_legend, img, None)
            yv = try_call("axis_localizer y", axis_localizer, img, "y")
            xv = try_call("axis_localizer x", axis_localizer, img, "x")
            seg = try_call("segment_and_mark", segment_and_mark, img)
            bar = try_call("get_bar", get_bar, img, None, None)
            if bar is not None:
                try_call("compute_bar_height", compute_bar_height, img, bar)
            if yv and len(yv[0]) >= 2:
                try_call("interpolate_pixel_to_value(mid)", interpolate_pixel_to_value, img.height / 2, yv[0], yv[1])

        print("\\nNhật ký tool:")
        for c in log.calls:
            print(f"  {c.name}  {c.duration_sec}s  error={c.error}")
        for cap, im in log.emitted:
            print("ảnh từ tool:", cap); display(im)
    '''),
    md('## 5. (Tùy chọn) Nạp MLLM và gọi thử'),
    code('''
        if CHECK_MLLM:
            from src.experiments import get_mllm
            from src.experiments.registry import exp_model_key, get_experiment
            from src.mllm.base import MultimodalMessage, generate_with_retry
            key = MODEL or exp_model_key(get_experiment(cfg, EXPERIMENTS[0]), cfg, None)
            mllm = get_mllm(key, cfg)
            print(mllm.describe())
            text, info = generate_with_retry(mllm, [MultimodalMessage(role="user", text=s0.query, images=[img])],
                                             temperature=0.0, max_tokens=128)
            print("Trả lời:", text, "\\n", info)
    '''),
]


def vichartx_cells(cells):
    """Apply ViChartX defaults to E3–E5 without changing other experiments."""
    cells = cells.copy()
    cells[0] = md("".join(cells[0]["source"]) + "\n\n**Kaggle** · Chọn GPU T4 x2 và bật Internet trước khi Run All.")
    config = "".join(cells[1]["source"])
    defaults = {
        "SUBSET_NAME": '"vichartx_all"', "PER_TYPE": "0", "LANG": '"vi"',
        "DEMO_SAMPLES": "0", "DATASET_HINT": '"ViChartX_annotation_test.json"',
    }
    lines = []
    for line in config.splitlines():
        key = line.partition(" = ")[0]
        if key in defaults:
            line = f"{key} = {defaults[key]}"
        lines.append(line)
    cells[1] = code("\n".join(lines) + """
RESUME_ROOT = "/kaggle/input"  # tự tìm Output cũ, có thể chỉ rõ thư mục
LOG_EVERY = 1                 # in mỗi N mẫu, luôn ghi từng dự đoán
MAX_HOURS = 11.0               # chừa thời gian tạo báo cáo và lưu Output
""")
    cells[4] = code("subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-r', 'requirements.txt'], check=True)")
    cells[6] = md("""
        ## 2. ViChartX
        Add Input → `phtinhnh/vichartx`. Mặc định lấy cả 1.100 câu. Đặt PER_TYPE = 10 để lấy
        10 câu mỗi loại. Tạo lại manifest theo đường dẫn của phiên hiện tại.
        Khi chấm, dấu phẩy là dấu thập phân, dấu chấm nhóm ba chữ số là hàng nghìn.
        Phân biệt % với điểm phần trăm, quy đổi cùng đơn vị và giữ sai số tương đối 5% cho số.
    """)
    preview = "".join(cells[7]["source"])
    cells[7] = code("""
        from pathlib import Path
        import pandas as pd
        from src.data import load_chartx, save_manifest, select_subset
        from src.evaluation.metrics import is_answer_correct

        paths = list(Path(DATA_ROOT).rglob(DATASET_HINT))
        if len(paths) != 1:
            raise ValueError(f"Cần đúng một {DATASET_HINT}. Kiểm tra DATA_ROOT và Add Input: {paths}")
        annotation = paths[0]
        all_samples, stats = load_chartx(annotation, annotation.parent / "ViChartX_png", verbose=False)
        print(annotation, stats, flush=True)
        if not all_samples or stats["missing_image"] or stats["noisy"]:
            raise ValueError("Kiểm tra nhãn và thư mục ViChartX_png trước khi chạy.")
        samples = select_subset(all_samples, per_type=PER_TYPE or None, size=SIZE or None,
                                only_unannotated=ONLY_UNANNOTATED, seed=SEED)
        manifest_path = Path(MANIFEST_DIR) / f"{annotation.stem}_{SUBSET_NAME}.json"
        save_manifest(samples, manifest_path)
        print(f"{len(samples)} câu trên {len({s.image_path for s in samples})} ảnh | {manifest_path}")
        for pred, label in [("0.449", "44,9%"), ("4957", "4,957 điểm %"), ("8160 tỷ VND", "8.160 tỷ đồng"),
                            ("1000 tỷ đồng", "1 nghìn tỷ đồng"), ("5%", "5 điểm %")]:
            print(pred, "↔", label, is_answer_correct(pred, label, lang=LANG))
    """)
    cells[7]["source"] += ["\n"] + _lines(preview[preview.index("df_samples ="):])
    cells[11] = md("## 4. Demo tùy chọn\nĐặt DEMO_SAMPLES = 1 để xem trace. Mặc định bỏ qua để tránh chạy lại khi resume.")
    cells[12] = code("".join(cells[12]["source"]).replace("in EXPERIMENTS:", "in EXPERIMENTS if DEMO_SAMPLES else []:"))
    cells[5] = code("""
        import json
        from src.config import load_project_config
        from src.experiments.environment import load_kaggle_secrets, require_gpu

        for gpu in require_gpu(2):
            print(gpu)
        print("Secrets đã nạp:", load_kaggle_secrets())
        cfg = load_project_config()
    """)
    cells[14] = md("""
        ## 5. Chạy song song trên hai GPU T4
        Chọn **Settings → Accelerator → GPU T4 x2**. Mỗi tiến trình nạp một model 4-bit.
        GPU 0 nhận các vị trí chẵn, GPU 1 nhận vị trí lẻ sau khi cắt lô và áp dụng LIMIT.
        Trong `/kaggle/working/results/<run>/`, mỗi thư mục `gpu0/`, `gpu1/` có manifest,
        `checkpoint.jsonl` và `progress.log`. Trace và ảnh được lưu theo sample_id.

        Chạy lại ô này để tiếp tục. Sang phiên mới, lưu Output và Add Input → Notebook Output
        của phiên cũ (giữ cả thư mục results), giữ nguyên cấu hình và tập mẫu.
        Nếu có nhiều bản, đặt RESUME_ROOT trỏ tới Output mới nhất. Mẫu lỗi sẽ được thử lại.
        Khi đủ mẫu, tự gộp theo thứ tự manifest thành một predictions.jsonl cho notebook 08.
        Nếu phiên bị xóa trước khi lưu Output, phần chưa lưu có thể mất.
    """)
    cells[15] = code("""
        from src.experiments import release_mllm
        from src.experiments.dual_gpu import run_dual_gpu

        release_mllm()  # giải phóng model demo trước khi khởi động hai tiến trình
        batch_samples = samples[START_IDX:END_IDX][:LIMIT]
        if not batch_samples or (LIMIT is not None and LIMIT <= 0):
            raise ValueError("Kiểm tra START_IDX, END_IDX và LIMIT")
        shard_tag = f"__{START_IDX}_{END_IDX or 'end'}" if (START_IDX or END_IDX is not None) else ""
        run_dirs = {}
        for name in EXPERIMENTS:
            result = run_dual_gpu(name, batch_samples, cfg=cfg, out_root=OUT_ROOT, resume_root=RESUME_ROOT,
                                  model=MODEL, lang=LANG, overrides=OVERRIDES, log_every=LOG_EVERY,
                                  max_hours=MAX_HOURS, shard_tag=shard_tag)
            if result is None:
                break
            run_dirs[name] = result
        run_dirs
    """)
    cells[18] = code("".join(cells[18]["source"]).replace('preds[preds["correct"] == flag]', 'preds[(preds["correct"] == flag) & preds["error"].isna()]'))
    return cells


for filename in list(NOTEBOOKS):
    if filename.startswith(("03_", "04_", "05_")):
        NOTEBOOKS[filename] = vichartx_cells(NOTEBOOKS[filename])


def main() -> None:
    """Điểm vào: ghi mọi notebook ra thư mục đích."""
    p = argparse.ArgumentParser(description="Sinh notebook thí nghiệm.")
    p.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "notebooks"), help="Thư mục đích.")
    out = Path(p.parse_args().out)
    out.mkdir(parents=True, exist_ok=True)
    for fname, cells in NOTEBOOKS.items():
        (out / fname).write_text(json.dumps(notebook(cells), ensure_ascii=False, indent=1), encoding="utf-8")
        print("wrote", out / fname, f"({len(cells)} cells)")


if __name__ == "__main__":
    main()
