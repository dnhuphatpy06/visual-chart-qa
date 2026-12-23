"""Sinh các notebook thí nghiệm Kaggle (notebooks/00_*.ipynb ... 08_*.ipynb) từ một nguồn duy nhất.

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
        OUT_ROOT = f"{{WORK}}/results"       # kết quả chính (dùng cho notebook 08)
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

NOTEBOOKS["07_ablation_chartagent_components.ipynb"] = [
    header("E7 — Ablation các thành phần của ChartAgent", '''
        Mỗi biến thể tắt / thay một thành phần, chạy trên **cùng manifest và cùng model** với E6:

        | Thí nghiệm | Thay đổi |
        |---|---|
        | E7a_no_routing | Tắt Smart Routing: mọi câu hỏi vào vòng tác tử |
        | E7b_no_icl | Bỏ ví dụ ICL theo loại biểu đồ |
        | E7c_no_visual_verification | Không gửi ảnh trung gian lại cho model |
        | E7d_no_fallback | Không fallback về MLLM gốc |
        | E7e_color_segmentation | Phân đoạn theo màu thay cho SAM |
        | E7f_relevant_tools | Chỉ mô tả các tool liên quan loại biểu đồ (prompt ngắn) |

        Mỗi biến thể tốn thời gian gần bằng E6: nếu không đủ 12h/phiên, chia `EXPERIMENTS` thành nhiều phiên
        (kết quả có `resume`). Kết quả E6 (notebook 06) dùng làm mốc so sánh trong notebook 08.
    ''' + SAVED_INFO.format(extra=AGENT_EXTRA)),
    config_cell(["E7a_no_routing", "E7b_no_icl", "E7c_no_visual_verification", "E7d_no_fallback",
                 "E7e_color_segmentation", "E7f_relevant_tools"]),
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

# ----------------------------------------------------------------------------------------------
# 08: tổng hợp + so sánh
# ----------------------------------------------------------------------------------------------
NOTEBOOKS["08_evaluation_and_analysis.ipynb"] = [
    header("08 — Tổng hợp, so sánh và phân tích lỗi", '''
        Đọc mọi thư mục kết quả `<experiment>__<model>/` (từ `OUT_ROOT` của phiên này, hoặc từ output của các notebook
        trước được Add Input vào phiên này) và:
        - bảng so sánh accuracy + khoảng tin cậy bootstrap 95% + kiểm định McNemar so với mốc (trên giao các mẫu chung);
        - accuracy theo loại biểu đồ, theo có/không in số; biểu đồ cột so sánh;
        - phân tích tác tử: route, tool, tự sửa lỗi;
        - bảng lỗi để phân tích định tính; (tùy chọn) chấm lại bằng LLM judge (N.3.1/N.3.2, cần GPU).
        Notebook này không cần GPU trừ khi bật `USE_LLM_JUDGE`.
    '''),
    code('''
        # ==================== CẤU HÌNH ====================
        REPO_URL = "https://github.com/dnhuphatpy06/visual-chart-qa.git"
        BRANCH = "main"
        WORK = "/kaggle/working"
        RESULT_ROOTS = [f"{WORK}/results", "/kaggle/input"]   # nơi tìm các thư mục kết quả (có predictions.jsonl)
        BASELINE = None            # tên lần chạy làm mốc McNemar (None = tự chọn E2_cot nếu có)
        GROUP_FIELD = "chart_type" # chart_type | source | is_annotated | lang
        USE_LLM_JUDGE = False      # True = chấm lại các mẫu rule-based chấm sai bằng LLM (cần GPU)
        JUDGE_MODE = "standardize" # standardize (N.3.1) | judge (N.3.2)
        OUT_DIR = f"{WORK}/analysis"
    '''),
    SETUP_CODE,
    PIP_CODE,
    code('''
        import json
        from pathlib import Path
        import pandas as pd
        import matplotlib.pyplot as plt
        from IPython.display import Markdown
        from src.config import load_project_config
        from src.evaluation.comparison import compare_systems, comparison_markdown, load_predictions

        cfg = load_project_config()
        runs = {}
        for root in RESULT_ROOTS:
            for p in sorted(Path(root).rglob("predictions.jsonl")) if Path(root).exists() else []:
                if "__demo" in str(p) or "/demo/" in str(p):
                    continue
                runs.setdefault(p.parent.name, p.parent)
        print(f"{len(runs)} lần chạy:")
        for k, v in runs.items():
            print(" ", k, "->", v)
        Path(OUT_DIR).mkdir(parents=True, exist_ok=True)
    '''),
    md('## Tính lại độ đo (và tùy chọn chấm bằng LLM)'),
    code('''
        from src.experiments import finalize_run
        if USE_LLM_JUDGE:
            from src.experiments.environment import assign_devices, require_gpu
            from src.experiments import get_mllm
            from src.evaluation.llm_normalizer import LLMEvaluator
            require_gpu(1)
            cfg = assign_devices(cfg)
            judge_mllm = get_mllm(cfg["evaluation"].get("normalizer_model", "qwen25_vl_7b_local"), cfg)
        summaries = {}
        for name, d in runs.items():
            work_dir = Path(OUT_DIR) / "runs" / name
            if str(d).startswith("/kaggle/input"):
                # input là read-only: sao chép sang working để ghi eval
                import shutil
                if not work_dir.exists():
                    shutil.copytree(d, work_dir)
                d = runs[name] = work_dir
            if USE_LLM_JUDGE:
                recs = load_predictions(d / "predictions.jsonl")
                recs = LLMEvaluator(judge_mllm, cache_path=d / "llm_eval_cache.json").annotate(recs, mode=JUDGE_MODE, only_rule_wrong=True)
                (d / "predictions.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False, default=str) + "\\n" for r in recs), encoding="utf-8")
            summaries[name] = finalize_run(d, cfg, write_report=False)
        overview = pd.DataFrame({n: {"n": s["total"], "acc": s["overall_accuracy"], "contains_acc": s["contains_accuracy"],
                                     "llm_acc": (s.get("llm_accuracy") or {}).get("acc"), "sys_errors": s["n_errors_system"]}
                                 for n, s in summaries.items()}).T
        display(overview)
    '''),
    md('## So sánh trên giao các mẫu chung (CI 95%, McNemar)'),
    code('''
        systems = {n: load_predictions(d / "predictions.jsonl") for n, d in runs.items()}
        baseline = BASELINE or next((n for n in systems if n.startswith("E2_cot")), None)
        result = compare_systems(systems, cfg["evaluation"]["relative_tolerance"], GROUP_FIELD, baseline,
                                 int(cfg["evaluation"].get("bootstrap_samples", 1000)))
        md_text = comparison_markdown(result)
        (Path(OUT_DIR) / "comparison.md").write_text(md_text, encoding="utf-8")
        (Path(OUT_DIR) / "comparison.json").write_text(json.dumps(result, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
        display(Markdown(md_text))
    '''),
    code('''
        # Biểu đồ: accuracy tổng và theo nhóm
        ov = pd.DataFrame(result["overall"]).set_index("system")
        ax = ov["acc"].plot.barh(figsize=(9, 0.5 * len(ov) + 1.5), xlabel="Accuracy (%)", title=f"Accuracy (n={result['common_n']})")
        ax.invert_yaxis(); plt.tight_layout(); plt.savefig(Path(OUT_DIR) / "accuracy_overall.png", dpi=150); plt.show()
        if result.get("by_group"):
            bg = pd.DataFrame({g: {sys_: v["acc"] for sys_, v in d.items()} for g, d in result["by_group"].items()}).T
            bg.plot.bar(figsize=(max(10, 0.6 * len(bg)), 5), ylabel="Accuracy (%)", title=f"Accuracy theo {GROUP_FIELD}")
            plt.tight_layout(); plt.savefig(Path(OUT_DIR) / f"accuracy_by_{GROUP_FIELD}.png", dpi=150); plt.show()
    '''),
    md('## Phân tích tác tử (route, tool, tự sửa lỗi)'),
    code('''
        rows = []
        for name, s in summaries.items():
            t = s.get("trajectory", {})
            rows.append({"run": name, "routes": t.get("route_distribution"), "terminations": t.get("termination_distribution"),
                         "fallback_rate": t.get("fallback_rate"), "self_recovery": t.get("self_recovery"),
                         "avg_steps": (t.get("steps") or {}).get("mean"), "avg_latency": (t.get("latency_sec") or {}).get("mean")})
        display(pd.DataFrame(rows).set_index("run"))
        for name, s in summaries.items():
            tu = s.get("trajectory", {}).get("tool_usage")
            if tu:
                print("Tool usage —", name)
                display(pd.DataFrame(tu).T.sort_values("calls", ascending=False))
    '''),
    md('## Phân tích lỗi định tính'),
    code('''
        # Mẫu mà ChartAgent sai nhưng baseline đúng (và ngược lại)
        agent = next((n for n in systems if n.startswith("E6_")), None)
        ref = baseline or next((n for n in systems if n != agent), None)
        df_diff = pd.DataFrame()
        if agent and ref:
            a = {r["sample_id"]: r for r in systems[agent]}
            b = {r["sample_id"]: r for r in systems[ref]}
            common = sorted(set(a) & set(b))
            diff = [{"sample_id": i, "type": a[i].get("source"), "query": a[i].get("query"), "label": a[i].get("label"),
                     agent: a[i].get("prediction"), ref: b[i].get("prediction"), "route": a[i].get("route"),
                     "agent_correct": a[i].get("correct"), "baseline_correct": b[i].get("correct")}
                    for i in common if a[i].get("correct") != b[i].get("correct")]
            df_diff = pd.DataFrame(diff)
            print(f"{agent} vs {ref}: {len(df_diff)} mẫu khác kết quả")
            df_diff.to_csv(Path(OUT_DIR) / "agent_vs_baseline_diff.csv", index=False)
            display(df_diff.head(40))
        for name, s in summaries.items():
            errs = pd.DataFrame(s.get("sample_errors", []))
            if len(errs):
                errs.to_csv(Path(OUT_DIR) / f"errors_{name}.csv", index=False)
        print("Đã lưu bảng lỗi vào", OUT_DIR)
    '''),
    code('''
        # Xem trace của một mẫu bất kỳ
        from src.visualization import show_trace
        if agent and len(df_diff):
            show_trace(runs[agent], df_diff.iloc[0]["sample_id"])
    '''),
    code('''
        import shutil
        print(shutil.make_archive(f"{WORK}/analysis", "zip", OUT_DIR))
    '''),
]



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
