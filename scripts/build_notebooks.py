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
def config_cell(experiments: list[str], extra: str = "", subset_name: str = "per10", per_type: int = 10,
                only_unannotated: bool = False) -> dict[str, Any]:
    """Ô cấu hình đầu notebook (người dùng chỉ cần sửa ô này).

    Args:
        experiments: Danh sách thí nghiệm mặc định.
        extra: Dòng cấu hình bổ sung.
        subset_name: Tên manifest mặc định (`SUBSET_NAME`).
        per_type: Số mẫu mỗi loại mặc định (`PER_TYPE`, 0 = không phân tầng).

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
        SUBSET_NAME = "{subset_name}"              # tên manifest; CÙNG tên + cùng tham số => cùng tập mẫu ở mọi notebook
        PER_TYPE = {per_type}                      # số mẫu mỗi loại biểu đồ (0 = không phân tầng)
        SIZE = 0                           # tổng số mẫu (0 = không giới hạn / trần tổng khi dùng PER_TYPE)
        ONLY_UNANNOTATED = {str(only_unannotated):<16}# True = bỏ biểu đồ có in số (ChartX *_num)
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
    else:  # thư mục đã có từ phiên trước: lấy đúng nhánh BRANCH (pull thường không đổi nhánh)
        subprocess.run(["git", "-C", REPO_DIR, "remote", "set-url", "origin", url], check=False)
        subprocess.run(["git", "-C", REPO_DIR, "fetch", "--depth", "1", "origin", BRANCH], check=True)
        subprocess.run(["git", "-C", REPO_DIR, "checkout", "-B", BRANCH, "FETCH_HEAD"], check=True)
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

# Prompt P1 (metadata) cho Qwen3.5-9B trên ViChartX, đã thử ở notebook 00b; notebook 06 dùng lại nguyên văn
METADATA_PROMPT_QWEN35_VI = """Hướng dẫn:
Bạn là mô hình ngôn ngữ thị giác có nhiệm vụ phân tích ảnh biểu đồ dữ liệu.
Hãy trích xuất và trả về các thông tin sau dưới dạng MỘT đối tượng JSON với đúng các khóa dưới đây. Trả lời thẳng, không giải thích ngoài JSON.

Các khóa cần trả về:
- "chart_type_evidence": MỘT câu (tối đa 40 từ) giải thích loại biểu đồ bằng đặc điểm của chính loại đó NHÌN THẤY trên ảnh này (hình dạng phần tử dữ liệu, hệ trục, cách sắp xếp). Không chỉ lặp lại tên loại, tiêu đề hay chủ đề. Viết khóa này TRƯỚC "chart_type".
- "chart_type": chỉ ghi MỘT nhãn hợp lệ sau, chép đúng nguyên văn (kể cả dấu gạch dưới), không dịch:
  "bar_vertical" (cột đứng mọc từ trục hoành, gồm cả cột nhóm và histogram),
  "bar_horizontal" (thanh nằm ngang, hạng mục ở trục tung),
  "bar_stacked" (các cột RỜI NHAU, giữa hai cột có khoảng trống; mỗi cột chia thành nhiều đoạn màu nối tiếp),
  "line" (một hay nhiều đường, không tô vùng bên dưới),
  "area" (vùng màu tô kín liền mạch, kể cả miền chồng),
  "combination" (kết hợp nhiều dạng như cột và đường, thường có hai trục tung trái và phải),
  "pie" (hình tròn hoặc vành khuyên, một hay nhiều vòng, chia miếng theo góc),
  "radar" (các trục tỏa từ tâm, điểm giá trị nối thành đa giác khép kín),
  "rose" (các múi quạt cùng góc, bán kính khác nhau),
  "treemap" (các hình chữ nhật ghép sát lát kín khung),
  "box" (hộp có vạch trung vị và râu),
  "heatmap" (lưới ô, màu đậm nhạt thể hiện giá trị).
- "title": tiêu đề chính xác như hiển thị (giữ nguyên ngôn ngữ trên ảnh).
- "legend": danh sách hoặc dict mọi mục chú giải (giữ nguyên chữ trên ảnh).
- "highlevel_legend_categories" và "finegrained_legend_subcategories": nếu chú giải có phân cấp, liệt kê cả hai cấp.
- "legend_embedded": true nếu chú giải nằm trong vùng đồ thị; false nếu nằm ngoài.
- "x_axis_label", "y_axis_label", "right_y_axis_label", "color_bar_label": tên các trục (chuỗi, có thể rỗng).
- "x_axis_tickers", "y_axis_tickers", "right_y_axis_tickers", "color_bar_tickers", "radial_axis_tickers": các mốc trên trục (danh sách, có thể rỗng), tối đa 20 mốc mỗi danh sách. Chỉ ghi "right_y_axis_tickers" khi thật sự có trục tung phải.
- "annotation_type": "annotated" hoặc "unannotated". Chỉ xét GIÁ TRỊ DỮ LIỆU của từng phần tử (cột, điểm, miếng, múi, ô...).
  - "annotated": phần lớn hoặc tất cả phần tử dữ liệu có giá trị số của chính nó in ngay trên hoặc cạnh phần tử đó (nhãn trên cột, trên miếng, trên ô, trên điểm...).
  - "unannotated": các phần tử dữ liệu không có giá trị số riêng hoặc chỉ một hai phần tử được ghi số; muốn biết giá trị phải đọc ước lượng theo trục, lưới, độ lớn hình học hoặc màu.
  KHÔNG tính các số sau (đây không phải giá trị dữ liệu của phần tử):
    số mốc trên các trục (trục hoành, trục tung, trục bán kính) hoặc trên đường lưới/vòng lưới đồng tâm;
     số trong chú giải hoặc thang màu;
     số trong tiêu đề, chú thích, nguồn;
     số tổng đặt riêng;
     số là tên của hạng mục.
- "visual_description": tóm tắt ngắn gọn cấu trúc trực quan của biểu đồ.

Quy tắc định dạng đầu ra:
- Chỉ xuất MỘT đối tượng JSON hợp lệ, không bọc trong ```, không thêm chữ nào trước hoặc sau.
- Mỗi mốc trục là MỘT chuỗi trong ngoặc kép: ["0%", "20%"], KHÔNG viết [0%, 20%]. Chép đúng như in trên ảnh.
- Nhiều nhãn GIỐNG NHAU liền nhau thì chỉ ghi MỘT lần. Không có thông tin thì để "" hoặc [].
- Ghi các khóa theo đúng thứ tự trên."""

# Qwen3.5: cài transformers mới + bitsandbytes (dùng cho 00b và 06)
QWEN35_PIP_CODE = code('''
    # Qwen3.5 cần transformers mới nhất (AutoModelForMultimodalLM) + bitsandbytes cho 4/8-bit; chạy TRƯỚC khi import transformers
    !pip install -q -U transformers accelerate bitsandbytes 2>&1 | tail -n 3
    import transformers
    if not hasattr(transformers, "AutoModelForMultimodalLM"):   # bản PyPI chưa có thì cài từ nhánh main
        !pip install -q "transformers @ git+https://github.com/huggingface/transformers.git@main" 2>&1 | tail -n 3
        raise SystemExit("Đã cài transformers từ nhánh main: KHỞI ĐỘNG LẠI kernel rồi chạy lại từ ô đầu.")
    print("transformers", transformers.__version__, "| AutoModelForMultimodalLM:", hasattr(transformers, "AutoModelForMultimodalLM"))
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

RESTORE_MD = md('''
    ## 2b. Khôi phục kết quả cũ để chạy tiếp (tùy chọn)
    Dùng khi phiên trước bị ngắt hoặc treo giữa chừng. `predictions.jsonl` được ghi từng mẫu, nên chỉ cần đưa nó
    về lại `<OUT_ROOT>/<experiment>__<model>/` rồi chạy ô "5. Chạy toàn bộ manifest": runner (`resume=True`) tự bỏ
    qua các mẫu đã có kết quả.

    1. Tạo Kaggle Dataset chứa thư mục `results/` (có `E2_cot__<model>/predictions.jsonl`) và `manifests/` của lần chạy
       trước, rồi **Add Input** dataset đó (cùng với dataset ảnh như lần trước, vì manifest lưu đường dẫn ảnh tuyệt đối).
    2. Ô cấu hình: `RESTORE_FROM = "auto"` (hoặc đường dẫn gốc của dataset kết quả), **`SUBSET_NAME` đúng tên manifest cũ**
       (vd `ViChartX_annotation_test_all.json` → `"all"`), `START_IDX = 0`, `END_IDX = None` (chia lô sẽ tạo thư mục
       kết quả mới, không dùng lại kết quả cũ).
    3. Ô chạy chính phải in `done=<số mẫu đã xong> todo=<số còn lại>`; nếu `done=0` là khôi phục sai, dừng lại.

    Ô demo (mục 4) không cần chạy khi chỉ tiếp tục một lượt chạy dở.
''')

RESTORE_CODE = code('''
    import glob, shutil
    from pathlib import Path

    def find_restore_root():
        # RESTORE_FROM = đường dẫn gốc dataset kết quả, hoặc "auto" = dò <input>/*/results/*/predictions.jsonl
        if RESTORE_FROM != "auto":
            return Path(RESTORE_FROM)
        hits = (glob.glob(f"{DATA_ROOT}/*/results/*/predictions.jsonl")
                + glob.glob(f"{DATA_ROOT}/*/*/*/results/*/predictions.jsonl"))
        roots = sorted({Path(h).parents[2] for h in hits})
        if len(roots) != 1:
            raise RuntimeError(f"RESTORE_FROM='auto' cần đúng 1 dataset kết quả trong {DATA_ROOT}, thấy {len(roots)}: {roots}. "
                               "Đặt RESTORE_FROM thành đường dẫn cụ thể.")
        return roots[0]

    if RESTORE_FROM:
        root = find_restore_root()
        if not (root / "results").is_dir():
            raise FileNotFoundError(f"Không có thư mục results/ trong {root}")
        Path(MANIFEST_DIR).mkdir(parents=True, exist_ok=True)
        for m in sorted((root / "manifests").glob("*.json")):
            dst = Path(MANIFEST_DIR) / m.name
            if not dst.exists():
                shutil.copy(m, dst)
                print("Khôi phục manifest:", m.name)
        wanted = tuple(f"{e}__" for e in EXPERIMENTS)
        found = 0
        for run in sorted(p for p in (root / "results").iterdir() if p.is_dir() and p.name.startswith(wanted)):
            pred = run / "predictions.jsonl"
            dst = Path(OUT_ROOT) / run.name
            if not pred.exists():
                continue
            found += 1
            if (dst / "predictions.jsonl").exists():
                print(f"Bỏ qua {run.name}: đã có kết quả trong {OUT_ROOT} (giữ nguyên, không ghi đè)")
                continue
            shutil.copytree(run, dst)
            n = sum(1 for ln in open(pred, encoding="utf-8") if ln.strip())
            print(f"Khôi phục {run.name}: {n} mẫu đã xong -> {dst}")
        if not found:
            raise RuntimeError(f"Không khôi phục được kết quả nào của {EXPERIMENTS} từ {root}/results")
    else:
        print("RESTORE_FROM = None: chạy mới (không khôi phục kết quả cũ).")
''')

_STANDARD_02 = list(STANDARD)
_STANDARD_02[_STANDARD_02.index(DATA_MD):_STANDARD_02.index(DATA_MD)] = [RESTORE_MD, RESTORE_CODE]  # trước khi dựng manifest

NOTEBOOKS["02_baseline_cot.ipynb"] = [
    header("E2 — Baseline Chain-of-Thought MLLM", '''
        Cùng MLLM gốc, prompt CoT (Appendix N.2.2): yêu cầu suy luận từng bước rồi kết thúc bằng
        `My final answer is ...`. Đây là **base MLLM** của ChartAgent (cũng là đường direct/fallback trong E6),
        nên chênh lệch E6 − E2 là phần đóng góp của tác tử + tool.
    ''' + SAVED_INFO.format(extra=", toàn bộ chuỗi suy luận CoT")),
    config_cell(["E2_cot"], extra='''
        RESTORE_FROM = None                # chạy tiếp lượt dở: "auto" hoặc đường dẫn dataset kết quả cũ (xem mục 2b)
    '''),
] + _STANDARD_02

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

# ---- Riêng notebook 06: cấu hình metadata của 00b, cache theo ảnh, log chi tiết ----
AGENT_CACHE_MD = md('''
    ## 1b. Cấu hình metadata, cache theo ảnh và log
    - **Metadata** trích đúng như đã thử ở notebook `00b`: một prompt duy nhất (`METADATA_PROMPT_OVERRIDE`), không chia
      hai lượt, không phân biệt area/bar, không hỏi lại trục / `chart_type`, tối đa 1024 token.
    - **Cache theo ảnh** (một ảnh có nhiều câu hỏi):
      - metadata ghi ra `CACHE_DIR/metadata_<model>.jsonl` (giữ được khi chạy tiếp; muốn dùng ở phiên sau thì đưa file
        vào một Kaggle Dataset rồi đặt `CACHE_SEED` là đường dẫn file đó). Đổi model hoặc prompt thì cache tự bỏ qua;
      - kết quả tool (SAM, OCR, định vị trục...) giữ trong RAM cho `TOOL_CACHE_IMAGES` ảnh gần nhất.
      - **Không cache suy luận**: phân loại câu hỏi, trả lời trực tiếp và mọi bước ReAct luôn chạy lại.
    - **Log** (`LOG_DETAIL = "full"`): in mọi ảnh / câu hỏi / bước ReAct / lời gọi tool và ghi `run.log` trong thư mục
      kết quả (output notebook dài bị cắt thì đọc file này). Dòng `[cache]` / `CACHE HIT` là kết quả lấy lại.
''')

AGENT_CACHE_CODE = code('''
    import shutil
    from pathlib import Path
    from src.config import deep_update

    METADATA_CACHE_PATH = Path(CACHE_DIR) / f"metadata_{MODEL or 'default'}.jsonl"
    if CACHE_SEED and not METADATA_CACHE_PATH.exists():     # dùng lại cache metadata của phiên trước
        METADATA_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(CACHE_SEED, METADATA_CACHE_PATH)
        print("Đã nạp cache metadata từ", CACHE_SEED)

    AGENT_OVERRIDES = {"agent": {
        "metadata_prompt": METADATA_PROMPT_OVERRIDE,
        "question_prompt": QUESTION_PROMPT_OVERRIDE,
        "question_classifier": QUESTION_CLASSIFIER,
        "two_step_metadata": TWO_STEP_METADATA and not (METADATA_PROMPT_OVERRIDE or SPLIT_CLASSIFICATION),
        "split_classification": SPLIT_CLASSIFICATION,
        "disambiguate_area_stacked": DISAMBIGUATE_AREA_STACKED,
        "metadata_repair_rounds": REPAIR_ROUNDS,
        "metadata_max_tokens": METADATA_MAX_TOKENS,
        "retry_chart_type": RETRY_CHART_TYPE,
        "metadata_image_max_side": cfg["agent"].get("tool_image_max_side"),   # cùng cỡ ảnh như 00b
        "metadata_cache_path": str(METADATA_CACHE_PATH) if USE_METADATA_CACHE else None,
        "tool_cache": USE_TOOL_CACHE,
        "tool_cache_images": TOOL_CACHE_IMAGES,
    }}
    OVERRIDES = deep_update(AGENT_OVERRIDES, OVERRIDES)     # giá trị bạn đặt trong OVERRIDES được ưu tiên
    print({k: v for k, v in OVERRIDES["agent"].items() if k not in ("metadata_prompt", "question_prompt")})

    # Chia trọng số MLLM ra 2 GPU: để nguyên ở cuda:0 thì prompt dài + ảnh trung gian của agent gây tràn VRAM
    if SPLIT_MLLM_GPUS and MODEL and len(gpus) >= 2:
        cfg["models"][MODEL].update(device="balanced", max_memory=MLLM_MAX_MEMORY)
        print(f"{MODEL}: chia trên 2 GPU (trần trọng số {MLLM_MAX_MEMORY}); SAM + OCR vẫn ở cuda:1")
''')

AGENT_GROUP_CODE = code('''
    # Xếp các câu hỏi cùng một ảnh liền nhau (giữ thứ tự ảnh xuất hiện đầu) để cache tool trong RAM dùng lại được
    if GROUP_BY_IMAGE:
        first_pos = {}
        for i, s in enumerate(samples):
            first_pos.setdefault(s.image_path, i)
        samples = sorted(samples, key=lambda s: first_pos[s.image_path])     # sorted() ổn định
    n_images = len({s.image_path for s in samples})
    print(f"{len(samples)} câu hỏi trên {n_images} ảnh (trung bình {len(samples) / max(1, n_images):.1f} câu/ảnh)")
''')

AGENT_DEMO_CODE = code('''
    from src.experiments import run_experiment
    from src.visualization import show_trace

    demo_dirs = {}
    for name in EXPERIMENTS:
        demo_dirs[name] = run_experiment(name, samples[:DEMO_SAMPLES], out_root=DEMO_ROOT, model=MODEL, lang=LANG,
                                         overrides=OVERRIDES, demo_samples=DEMO_SAMPLES, cfg=cfg, resume=False,
                                         write_report=False, log_detail=LOG_DETAIL)
''')

AGENT_RUN_CODE = code('''
    from src.experiments import release_mllm
    from src.experiments.registry import exp_model_key, get_experiment

    def image_boundary(i):
        # Dời mốc chia lô tới đầu ảnh kế tiếp để các câu của một ảnh không bị tách sang hai lô
        while GROUP_BY_IMAGE and 0 < i < len(samples) and samples[i].image_path == samples[i - 1].image_path:
            i += 1
        return i

    lo = image_boundary(START_IDX)
    hi = len(samples) if END_IDX is None else image_boundary(END_IDX)
    batch_samples = samples[lo:hi]
    shard_tag = f"__{START_IDX}_{END_IDX or 'end'}" if (START_IDX or END_IDX is not None) else ""
    if shard_tag:
        print(f"Chạy lô [{lo}:{hi}] -> {len(batch_samples)}/{len(samples)} mẫu")
    subset_tag = "__unannotated" if ONLY_UNANNOTATED else ""     # không lẫn với kết quả của tập đủ cả hai loại
    run_dirs = {}
    for name in EXPERIMENTS:
        mkey = exp_model_key(get_experiment(cfg, name), cfg, MODEL)
        rname = f"{name}__{mkey}{subset_tag}{shard_tag}"
        run_dirs[name] = run_experiment(name, batch_samples, out_root=OUT_ROOT, model=MODEL, lang=LANG,
                                        limit=LIMIT, overrides=OVERRIDES, demo_samples=0, cfg=cfg, resume=True,
                                        run_name=rname, log_detail=LOG_DETAIL)
    run_dirs
''')

AGENT_STATS_CODE = code('''
    # Thống kê cache: metadata (hit/miss, giây tiết kiệm), tool và OCR/SAM (cộng dồn cả lượt demo trong phiên này)
    for name, d in run_dirs.items():
        for fname in ("vision_stats.json", "cache_stats.json"):
            p = d / fname
            if p.exists():
                print(name, fname, ":", p.read_text(encoding="utf-8"))
        print("Log chi tiết:", d / "run.log")
''')

_AGENT_06 = list(AGENT_STANDARD)
_AGENT_06[_AGENT_06.index(DEMO_CODE)] = AGENT_DEMO_CODE
_AGENT_06[_AGENT_06.index(RUN_CODE)] = AGENT_RUN_CODE
_AGENT_06[_AGENT_06.index(VISION_STATS_CODE)] = AGENT_STATS_CODE
_AGENT_06.insert(_AGENT_06.index(DATA_CODE) + 1, AGENT_GROUP_CODE)
_AGENT_06[_AGENT_06.index(ENV_CODE) + 1:_AGENT_06.index(ENV_CODE) + 1] = [AGENT_CACHE_MD, AGENT_CACHE_CODE]
_AGENT_06.insert(_AGENT_06.index(PIP_CODE) + 1, QWEN35_PIP_CODE)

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

        Phần cứng: Kaggle 2×T4 — MLLM chia trên `cuda:0` + `cuda:1` (`SPLIT_MLLM_GPUS`), SAM + OCR ở `cuda:1`.

        **Lần chạy này:** nhánh `vichartx/test-qwen-35-9b`, Qwen3.5-9B (4-bit), trích metadata như đã thử ở notebook
        `00b`, cache metadata + kết quả tool theo ảnh (không cache suy luận), log chi tiết từng ảnh (mục 1b).
        Chỉ chạy biểu đồ **không in số** (`ONLY_UNANNOTATED = True`, manifest `per10_unannotated`).
    ''' + SAVED_INFO.format(extra=AGENT_EXTRA)),
    config_cell(["E6_chartagent"], subset_name="per10_unannotated", only_unannotated=True, extra='''
        BRANCH = "vichartx/test-qwen-35-9b"  # code cache + log nằm ở nhánh này (PHẢI đã push lên GitHub)
        MODEL = "qwen35_9b_4bit_local"     # Qwen3.5-9B 4-bit NF4 (configs/models.yaml; bản 8-bit: "qwen35_9b_8bit_local")
        # ---- VRAM ----
        SPLIT_MLLM_GPUS = True             # chia trọng số MLLM đều ra 2 GPU (False = toàn bộ ở cuda:0)
        MLLM_MAX_MEMORY = {0: "13GiB", 1: "7GiB"}    # trần trọng số mỗi GPU; cuda:1 còn phải chứa SAM + OCR
        import os
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")   # giảm phân mảnh VRAM
        # ---- Trích metadata: giữ đúng cấu hình đã thử ở notebook 00b ----
        QUESTION_CLASSIFIER = "llm"        # "llm" | "rule"
        TWO_STEP_METADATA = False          # False = một prompt duy nhất
        SPLIT_CLASSIFICATION = False
        DISAMBIGUATE_AREA_STACKED = False
        REPAIR_ROUNDS = 0                  # 0 = không hỏi lại trục
        METADATA_MAX_TOKENS = 1024
        RETRY_CHART_TYPE = False
        METADATA_PROMPT_OVERRIDE = """@@PROMPT@@"""
        QUESTION_PROMPT_OVERRIDE = None    # chuỗi prompt thay cho P2, phải chứa {query}
        # ---- Cache theo ảnh và log ----
        # Cache chỉ có ích khi một ảnh có nhiều câu hỏi trong tập chạy; PER_TYPE = 0 lấy MỌI câu hỏi của dataset
        USE_METADATA_CACHE = True          # metadata của mỗi ảnh chỉ trích một lần
        USE_TOOL_CACHE = True              # tool gọi lại trên cùng ảnh với cùng tham số lấy từ cache
        TOOL_CACHE_IMAGES = 4              # số ảnh gần nhất giữ kết quả tool trong RAM
        GROUP_BY_IMAGE = True              # chạy các câu cùng ảnh liền nhau
        CACHE_DIR = f"{WORK}/cache"
        CACHE_SEED = None                  # đường dẫn file metadata_*.jsonl của phiên trước (tùy chọn)
        LOG_DETAIL = "full"                # "full" | "short" | None (chỉ in mỗi 10 mẫu)
    '''.replace("@@PROMPT@@", METADATA_PROMPT_QWEN35_VI.replace("\n", "\n        "))),
] + _AGENT_06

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
# 00b: kiểm tra riêng P1 (metadata) và P2 (phân loại câu hỏi) của orchestrator
# ----------------------------------------------------------------------------------------------
NOTEBOOKS["00b_test_orchestrator.ipynb"] = [
    header("00b — Kiểm tra prompt điều phối: P1 (metadata) và P2 (phân loại câu hỏi)", '''
        Chỉ nạp MLLM (không cần SAM/OCR) để đo riêng hai lượt gọi đầu của ChartAgent:

        - **P1 – Metadata (N.1.3):** loại biểu đồ, legend, tiêu đề, `annotation_type`... So với nhãn của dataset:
          đúng/sai loại biểu đồ (khóa chuẩn và họ), đúng/sai `annotation_type`, JSON có parse được không.
        - **P2 – Phân loại câu hỏi:** `numeric` / `qualitative` bằng LLM so với luật từ khóa và với nhãn suy ra từ đáp án.
        - **Routing:** quyết định direct / agent từ P1 + P2, để thấy lỗi nào làm đổi đường đi.

        Ô cấu hình có `METADATA_PROMPT_OVERRIDE` / `QUESTION_PROMPT_OVERRIDE` để thử sửa prompt ngay trong notebook
        (không cần commit). Mỗi ảnh P1 tốn một lượt gọi có ảnh; P2 chỉ gọi văn bản nên rất nhanh.

        **Cấu hình lần chạy Qwen3.5-9B (4-bit NF4):** nhánh `vichartx/test-qwen-35-9b`, preset `qwen35_9b_4bit_local`
        (đổi `MODEL` sang `qwen35_9b_8bit_local` để chạy lại bản 8-bit), mỗi loại
        ViChartX 10 ảnh, trích metadata bằng MỘT prompt duy nhất (`METADATA_PROMPT_OVERRIDE`, có kèm mô tả 12 nhãn hợp lệ),
        tắt chế độ hai lượt, tắt lượt phân biệt area/bar, tắt hỏi lại trục và tắt lượt hỏi lại riêng `chart_type`;
        phản hồi metadata tối đa 1024 token.

        Mục 7b xuất `p1_metadata_report.html` (mở offline): mỗi mẫu có ảnh, nhãn gốc, metadata, routing và nguyên văn mọi
        prompt / phản hồi, kể cả lượt hỏi lại trục (`REPAIR_ROUNDS`).
    '''),
    config_cell(["E6_chartagent"], subset_name="p1_all", per_type=0, extra='''
        # ViChartX có 224 ảnh (12 loại, ít nhất 10 ảnh/loại, mỗi ảnh có cả bản co_so_lieu và khong_so_lieu). PER_TYPE = 0 giữ
        # MỌI câu hỏi để chọn ảnh theo loại không bị thiếu; chọn mẫu P1/P2 do N_PER_TYPE_P1 / MAX_P2 bên dưới quyết định.
        BRANCH = "vichartx/test-qwen-35-9b"  # notebook này chạy code của nhánh này (PHẢI đã push lên GitHub; các notebook khác dùng main)
        MODEL = "qwen35_9b_4bit_local"     # Qwen3.5-9B, 4-bit NF4 (configs/models.yaml; bản 8-bit: "qwen35_9b_8bit_local"); tắt thinking, giữ cơ chế chặn lặp token
        # Chỉ chạy các loại này (tên `source` trong manifest ViChartX; multi-axes = combination). None = mọi loại.
        P1_TYPES = None                    # None = cả 12 loại của ViChartX
        N_PER_TYPE_P1 = 10                 # số ảnh mỗi loại để thử P1 (xen kẽ có/không in số); 10 = hết ảnh của loại ít nhất
        MAX_P1 = 120                       # trần tổng số ảnh P1 = 12 loại x 10 (8-bit đo được ~100s/ảnh trên T4; 4-bit kỳ vọng nhanh hơn, chưa đo)
        MAX_P2 = 200                       # trần số câu hỏi P2, lấy NGẪU NHIÊN (SEED) trên toàn bộ manifest; gọi văn bản, nhanh
        WITH_VOCABULARY = True             # chỉ có tác dụng khi KHÔNG dùng METADATA_PROMPT_OVERRIDE (prompt dưới đã kèm nhãn hợp lệ)
        QUESTION_CLASSIFIER = "llm"        # "llm" | "rule" (P2)
        TWO_STEP_METADATA = False          # False = trích metadata bằng MỘT prompt duy nhất (True = lượt 1 đọc trục, lượt 2 phân loại)
        SPLIT_CLASSIFICATION = False       # True = tách lời gọi: lượt ngắn (chart_type + annotation_type) rồi lượt metadata
        DISAMBIGUATE_AREA_STACKED = False  # False = TẮT lượt phân biệt area/bar sau khi trích metadata
        REPAIR_ROUNDS = 0                  # số vòng hỏi lại trục (mục 7b); 0 = TẮT bước kiểm tra trục sau khi trích metadata
        METADATA_MAX_TOKENS = 1024         # trần số token phản hồi của lượt trích metadata (mặc định repo: 768)
        RETRY_CHART_TYPE = False           # False = TẮT lượt hỏi lại riêng chart_type khi JSON thiếu khóa này (mẫu đó tính là sai)
        # P1 một prompt duy nhất cho Qwen3.5: danh sách nhãn hợp lệ của ViChartX + quy tắc định dạng JSON
        METADATA_PROMPT_OVERRIDE = """@@PROMPT@@"""
        QUESTION_PROMPT_OVERRIDE = None    # chuỗi prompt thay cho P2, phải chứa {query}
        # Chạy lại CHỈ các ảnh P1 còn sai loại biểu đồ sau lần retest trước, để thử prompt hiện tại.
        # Khóa = số thứ tự [i/120] trong log lần chạy đầy đủ, giá trị = loại gốc (dùng để kiểm tra khớp thứ tự).
        # Thứ tự chỉ ổn định khi giữ nguyên SEED, SUBSET_NAME, N_PER_TYPE_P1, MAX_P1 và dataset. None = chạy toàn bộ.
        # Lọc theo P1_TYPES làm đổi thứ tự so với lần chạy đủ 12 loại, nên khóa [i/120] không còn khớp: PHẢI để None.
        RETEST_WRONG = None
    '''.replace("@@PROMPT@@", METADATA_PROMPT_QWEN35_VI.replace("\n", "\n        "))),
    SETUP_MD, SETUP_CODE, PIP_CODE,
    QWEN35_PIP_CODE, ENV_CODE, DATA_MD, DATA_CODE,
    md('''
        ## 3. Nạp MLLM và dựng orchestrator
        Dùng `agent.orchestrator_model` trong `configs/default.yaml` (hoặc `MODEL`). `lang` lấy theo từng mẫu khi `LANG="auto"`.
    '''),
    code('''
        import time
        from dataclasses import replace
        import torch
        if P1_TYPES:                                            # chỉ giữ các loại cần thử; P1, P2 và routing cùng dùng `samples`
            samples = [s for s in samples if s.source in P1_TYPES]
            missing = sorted(set(P1_TYPES) - {s.source for s in samples})
            assert not missing, f"P1_TYPES không có trong manifest: {missing}"
            print(f"Lọc theo P1_TYPES: {len(samples)} câu hỏi thuộc {sorted({s.source for s in samples})}")
        from src.agent.orchestrator import ChartOrchestrator, rule_classify_question
        from src.agent.trace import TraceRecorder
        from src.experiments import get_mllm
        from src.evaluation.chart_type_eval import (annotation_errors_by_type, annotation_summary, routing_ok,
                                                    tier_counts, type_error_tier)
        from src.experiments.runner import open_image
        from src.prompts import get_prompts
        from src.prompts.chart_types import canonicalize_chart_type, chart_family
        from src.prompts.metadata_prompt import build_metadata_prompt

        mkey = MODEL or cfg["agent"]["orchestrator_model"]
        mllm = get_mllm(mkey, cfg)
        print("MLLM:", mkey, "|", mllm.describe())

        _orch = {}
        def sample_lang(s):
            return s.lang if LANG == "auto" else LANG

        two_step = TWO_STEP_METADATA and not (METADATA_PROMPT_OVERRIDE or SPLIT_CLASSIFICATION)

        def get_orch(lang):
            # Orchestrator theo ngôn ngữ, có áp dụng các prompt ghi đè
            if lang not in _orch:
                o = ChartOrchestrator(mllm, lang=lang, question_classifier=QUESTION_CLASSIFIER,
                                      image_max_side=cfg["agent"].get("tool_image_max_side"),
                                      split_classification=SPLIT_CLASSIFICATION,
                                      two_step_metadata=two_step,
                                      retry_chart_type=RETRY_CHART_TYPE,
                                      disambiguate_area_stacked=DISAMBIGUATE_AREA_STACKED,
                                      repair_rounds=REPAIR_ROUNDS,
                                      metadata_max_tokens=METADATA_MAX_TOKENS,
                                      repair_max_tokens=cfg["agent"].get("repair_max_tokens", 512))
                base = get_prompts(lang)
                meta_prompt = METADATA_PROMPT_OVERRIDE or build_metadata_prompt(lang, with_vocabulary=WITH_VOCABULARY)
                o.prompts = replace(base, metadata_extraction=meta_prompt,
                                    question_type=QUESTION_PROMPT_OVERRIDE or base.question_type)
                _orch[lang] = o
            return _orch[lang]

        def vram():
            return {f"cuda:{i}": f"{torch.cuda.max_memory_allocated(i) / 2**30:.2f} GiB" for i in range(torch.cuda.device_count())}
    '''),
    md('## 4. Prompt P1 và P2 đang dùng (nguyên văn)'),
    code('''
        for lg in sorted({sample_lang(s) for s in samples}):
            o = get_orch(lg)
            print("#" * 90, f"\\n# lang={lg}\\n" + "#" * 90)
            if two_step:
                print("===== P1 lượt 1: đọc thông tin =====\\n" + o.prompts.metadata_read)
                print("\\n===== P1 lượt 2: phân loại (chưa kèm kết quả lượt 1) =====\\n" + o.prompts.metadata_type(None))
            else:
                print("===== P1 metadata =====\\n" + o.prompts.metadata_extraction)
            if SPLIT_CLASSIFICATION:
                print("\\n===== P1a classify (lượt ngắn) =====\\n" + o.prompts.classify)
            if DISAMBIGUATE_AREA_STACKED:
                print("\\n===== P1b phân biệt area / bar_stacked =====\\n" + o.prompts.area_vs_stacked)
            print("\\n===== P2 question_type =====\\n" + o.prompts.question_type)
    '''),
    md('''
        ## 5. Thử P1 — metadata
        Chọn `N_PER_TYPE_P1` ảnh mỗi loại, gọi P1, so với nhãn dataset. Phản hồi thô được giữ lại để xem model viết gì
        trước khi chuẩn hóa (`canonicalize_chart_type`).
    '''),
    code('''
        import random
        import pandas as pd
        from collections import defaultdict

        rng = random.Random(SEED)
        by_type = defaultdict(list)
        for s in samples:
            by_type[s.source].append(s)
        p1_samples = []
        for t in sorted(by_type):
            pool = by_type[t][:]
            rng.shuffle(pool)
            uniq, seen_img = [], set()
            for s in pool:                          # mỗi ảnh chỉ thử một lần dù có nhiều câu hỏi
                if s.image_path not in seen_img:
                    uniq.append(s)
                    seen_img.add(s.image_path)
            ann = [s for s in uniq if s.is_annotated]            # xen kẽ có/không in số để annotation_type cân bằng
            unann = [s for s in uniq if not s.is_annotated]
            order = [x for pair in zip(ann, unann) for x in pair]
            order += ann[len(unann):] + unann[len(ann):]
            p1_samples += order[:N_PER_TYPE_P1]
        p1_samples = p1_samples[:MAX_P1]
        n_p1_full = len(p1_samples)
        p1_idx = list(range(1, n_p1_full + 1))                 # số thứ tự gốc (1-based), khớp log lần chạy đầy đủ
        if RETEST_WRONG:                                       # chỉ chạy lại các ảnh sai ở lần trước
            for k, t in RETEST_WRONG.items():                  # thứ tự lệch (đổi seed/dataset/tham số) thì dừng ngay
                assert k <= n_p1_full and canonicalize_chart_type(p1_samples[k - 1].chart_type or p1_samples[k - 1].source) == t, \\
                    f"RETEST_WRONG[{k}]={t!r} không khớp mẫu thứ {k} ({p1_samples[k - 1].source}); thứ tự P1 đã thay đổi"
            p1_idx = sorted(RETEST_WRONG)
            p1_samples = [p1_samples[k - 1] for k in p1_idx]
        print(f"P1: {len(p1_samples)}/{n_p1_full} ảnh thuộc {len({s.source for s in p1_samples})} loại"
              + (" (chỉ các mẫu sai lần trước)" if RETEST_WRONG else ""))

        p1_rows, p1_meta = [], {}
        for i, s in zip(p1_idx, p1_samples):
            img = open_image(s.image_path)
            trace = TraceRecorder(s.sample_id, None, echo=False)
            t0 = time.perf_counter()
            try:
                meta = get_orch(sample_lang(s)).extract_metadata(img, trace)
                err = None
            except Exception as exc:
                meta, err = None, f"{type(exc).__name__}: {exc}"[:200]
            dt = time.perf_counter() - t0
            calls = trace.data["mllm_calls"]
            by_purpose = {c.get("purpose"): c for c in calls}      # classify / metadata / metadata_chart_type
            raw = (by_purpose.get("metadata") or (calls[-1] if calls else {})).get("response", "")
            raw_cls = (by_purpose.get("classify") or {}).get("response", "")
            lat_cls = (by_purpose.get("classify") or {}).get("latency_sec")
            lat_dis = (by_purpose.get("disambiguate") or {}).get("latency_sec")
            st = next((x for x in trace.data["stages"] if x["name"] == "metadata"), {})
            gt_key = canonicalize_chart_type(s.chart_type or s.source)
            gt_annot = "annotated" if s.is_annotated else ("unannotated" if s.is_annotated is False else "?")
            row = {"sample_id": s.sample_id[-60:], "gt_source": s.source, "gt_type": gt_key, "gt_family": chart_family(gt_key),
                   "gt_annot": gt_annot,
                   "pred_type_raw": (meta or {}).get("chart_type"), "pred_type": (meta or {}).get("chart_type_canonical"),
                   "pred_family": (meta or {}).get("chart_family"), "pred_annot": (meta or {}).get("annotation_type"),
                   "parse_ok": st.get("parse_ok"), "retried": bool(st.get("chart_type_retry")), "n_legend": len((meta or {}).get("legend") or []),
                   "classify_parse_ok": st.get("classify_parse_ok"), "classify_fallback": st.get("classify_fallback"),
                   "classify_s": round(lat_cls, 1) if isinstance(lat_cls, (int, float)) else None,
                   "disamb": (st.get("disambiguation") or {}).get("from") and
                             f"{st['disambiguation']['from']}->{st['disambiguation']['to']}",
                   "disamb_s": round(lat_dis, 1) if isinstance(lat_dis, (int, float)) else None,
                   "latency_s": round(dt, 1), "error": err}
            row["type_tier"] = type_error_tier(row["gt_type"], row["pred_type"])
            row["routing_ok"] = routing_ok(row["gt_type"], row["pred_type"])
            row["type_ok"] = row["pred_type"] == row["gt_type"]
            row["family_ok"] = row["pred_family"] == row["gt_family"]
            row["annot_ok"] = row["pred_annot"] == row["gt_annot"]
            p1_rows.append(row)
            p1_meta[s.sample_id] = {"meta": meta, "raw": raw, "raw_cls": raw_cls, "sample": s, "trace": trace, "error": err}
            print(f"[{i}/{n_p1_full}] {row['gt_type']:<22} -> {str(row['pred_type_raw'])[:34]:<34} "
                  f"type={'OK' if row['type_ok'] else 'X '} route={'OK' if row['routing_ok'] else 'X '} fam={'OK' if row['family_ok'] else 'X '} "
                  f"annot={'OK' if row['annot_ok'] else 'X '} {row['latency_s']}s"
                  + (f"  [phân biệt {row['disamb']}]" if row["disamb"] else ""))
        df_p1 = pd.DataFrame(p1_rows)
        print("VRAM đỉnh:", vram())
    '''),
    code('''
        print(f"parse JSON OK : {df_p1['parse_ok'].fillna(False).mean():.0%}   (JSON gốc, trước khi hỏi lại chart_type)")
        print(f"hỏi lại chart_type: {int(df_p1['retried'].sum())}/{len(df_p1)} ảnh")
        print(f"đúng loại     : {df_p1['type_ok'].mean():.0%}   (khóa chuẩn)")
        print(f"đúng họ       : {df_p1['family_ok'].mean():.0%}   (họ quyết định ICL / nhóm tool)")
        print(f"đúng lớp routing: {df_p1['routing_ok'].mean():.0%}   (cùng nhóm tool + ICL; histogram≡bar_vertical, ring≡pie)")
        print(f"đúng annot    : {df_p1['annot_ok'].mean():.0%}   (quyết định routing)")
        print(f"thời gian TB  : {df_p1['latency_s'].mean():.1f}s/ảnh")
        if DISAMBIGUATE_AREA_STACKED:
            dis = df_p1[df_p1["disamb"].notna() & (df_p1["disamb"] != "")]
            changed = dis[dis["disamb"].str.split("->").str[0] != dis["disamb"].str.split("->").str[1]]
            print(f"lượt phân biệt area/bar_stacked: chạy {len(dis)}/{len(df_p1)} ảnh | đổi nhãn {len(changed)} | "
                  f"{dis['disamb_s'].mean():.1f}s/lượt" if len(dis) else "lượt phân biệt area/bar_stacked: không ảnh nào chạy")
        if SPLIT_CLASSIFICATION:
            print(f"lượt phân loại: parse OK {df_p1['classify_parse_ok'].fillna(False).mean():.0%} | "
                  f"lùi về một lượt {int(df_p1['classify_fallback'].fillna(False).sum())}/{len(df_p1)} | "
                  f"{df_p1['classify_s'].mean():.1f}s/ảnh")
        display(df_p1.drop(columns=["sample_id"]))
        print(f"\\nSai họ biểu đồ: {int((~df_p1['family_ok']).sum())}")
        display(pd.crosstab(df_p1["gt_type"], df_p1["pred_type"].fillna("None")))
    '''),
    md('''
        ### Phân tích lỗi P1 (confusion matrix)
        - **Tầng lỗi loại biểu đồ** theo hậu quả với agent: `exact` / `equivalent` (cùng nhóm tool + ICL) / `light` (cùng nhóm tool,
          khác ICL) / `medium` (nhóm tool giao nhau) / `heavy` (nhóm tool rời nhau).
        - **annotation_type**: ma trận nhầm lẫn, precision/recall/F1 từng lớp và baseline "luôn đoán lớp đông nhất" để biết 77% hơn
          ngẫu nhiên bao nhiêu và model lệch về hướng nào (đoán thừa "annotated" làm agent bỏ qua tool cho biểu đồ unannotated).
    '''),
    code('''
        print("Tầng lỗi loại biểu đồ:", tier_counts(zip(df_p1["gt_type"], df_p1["pred_type"])))
        display(df_p1[df_p1["type_tier"] != "exact"].groupby(["type_tier", "gt_type", "pred_type"]).size().rename("n").to_frame())

        rows = df_p1.to_dict("records")
        summ = annotation_summary(rows)
        print(f"\\nannotation_type: n={summ['n']} | accuracy={summ['accuracy']:.0%} | macro-F1={summ['macro_f1']:.2f} | "
              f"baseline lớp đông nhất={summ['majority_baseline']:.0%}")
        for c in ("annotated", "unannotated"):
            v = summ[c]
            print(f"  {c:<12} precision={v['precision']:.2f} recall={v['recall']:.2f} F1={v['f1']:.2f} (n gốc={v['support']})")
        display(pd.crosstab(df_p1["gt_annot"], df_p1["pred_annot"].fillna("None"), margins=True))

        err = pd.DataFrame(annotation_errors_by_type(rows)).T
        print("\\nLỗi annotation theo loại biểu đồ gốc (false_annotated = gốc unannotated nhưng đoán annotated):")
        display(err)
        print("annot_ok theo parse_ok của JSON gốc (lỗi có dồn vào phản hồi hỏng không?):")
        display(pd.crosstab(df_p1["parse_ok"].fillna(False), df_p1["annot_ok"]))
    '''),
    code('''
        # Ảnh + phản hồi thô của các mẫu SAI loại biểu đồ hoặc SAI annotation_type
        import matplotlib.pyplot as plt
        bad_ids = [sid for sid, r in zip(p1_meta, p1_rows) if not (r["routing_ok"] and r["annot_ok"])][:6]
        for sid in bad_ids:
            d = p1_meta[sid]
            s = d["sample"]
            fig, ax = plt.subplots(figsize=(9, 4))
            ax.imshow(open_image(s.image_path))
            ax.axis("off")
            ax.set_title(f"GT: {s.source} / annot={s.is_annotated}", fontsize=10)
            plt.show()
            if d.get("raw_cls"):
                print("PHẢN HỒI LƯỢT PHÂN LOẠI:\\n", d["raw_cls"][:400])
            print("PHẢN HỒI THÔ:\\n", d["raw"][:1200], "\\n", "-" * 80)
    '''),
    md('''
        ## 6. Thử P2 — phân loại câu hỏi
        Không có nhãn numeric/qualitative gốc, nên dùng **nhãn suy ra từ đáp án**: đáp án là một con số → `numeric`,
        ngược lại → `qualitative`. Đây chỉ là xấp xỉ; các ca bất đồng cần đọc tay.
    '''),
    code('''
        import re

        def label_qtype(label):
            # numeric nếu đáp án bắt đầu bằng số và không phải dạng tháng/năm (vd 02/24)
            lab = str(label).strip()
            if re.match(r"^[\\-+]?\\d[\\d.,]*\\s*(%|[^\\d/]{0,15})?$", lab):
                return "numeric"
            return "qualitative"

        p2_samples = random.Random(SEED).sample(samples, min(MAX_P2, len(samples)))   # ngẫu nhiên: samples xếp theo loại nên cắt đầu sẽ lệch
        p2_rows = []
        t0 = time.perf_counter()
        for s in p2_samples:
            o = get_orch(sample_lang(s))
            tr = TraceRecorder(s.sample_id, None, echo=False)
            q_llm = o.classify_question(s.query, tr)
            p2_rows.append({"sample_id": s.sample_id[-50:], "qa_type": (s.extra or {}).get("qa_type"), "query": s.query[:90],
                            "label": str(s.label)[:25], "label_based": label_qtype(s.label),
                            "p2_used": q_llm, "rule": rule_classify_question(s.query)})
        df_p2 = pd.DataFrame(p2_rows)
        print(f"{len(df_p2)} câu hỏi trong {time.perf_counter() - t0:.0f}s | classifier={QUESTION_CLASSIFIER}")
        print(f"P2 (đang dùng) khớp nhãn suy ra: {(df_p2['p2_used'] == df_p2['label_based']).mean():.0%}")
        print(f"Luật từ khóa   khớp nhãn suy ra: {(df_p2['rule'] == df_p2['label_based']).mean():.0%}")
        print(f"P2 và luật bất đồng nhau       : {(df_p2['p2_used'] != df_p2['rule']).mean():.0%}")
        display(pd.crosstab(df_p2["label_based"], df_p2["p2_used"], margins=True))
        if df_p2["qa_type"].notna().any():
            display(pd.crosstab(df_p2["qa_type"].fillna("?"), df_p2["p2_used"]))
    '''),
    code('''
        # Các câu P2 phân loại khác nhãn suy ra: đọc tay để quyết định sửa prompt hay sửa luật
        pd.set_option("display.max_colwidth", 100)
        display(df_p2[df_p2["p2_used"] != df_p2["label_based"]][["qa_type", "query", "label", "label_based", "p2_used", "rule"]].head(30))
    '''),
    md('''
        ## 7. Ghép P1 + P2 → quyết định routing
        Dùng đúng hàm `ChartOrchestrator.route`. Cột `route_if_gt_meta` là đường đi nếu metadata đúng; khác `route`
        nghĩa là lỗi P1/P2 làm mẫu đi sai nhánh (direct ↔ agent).
    '''),
    code('''
        route_rows = []
        for sid, d in p1_meta.items():
            if d["meta"] is None:
                continue
            s = d["sample"]
            o = get_orch(sample_lang(s))
            for s2 in [x for x in samples if x.image_path == s.image_path][:3]:
                q = o.classify_question(s2.query, None)
                gt_meta = {"annotation_type": "annotated" if s2.is_annotated else "unannotated"}
                r_pred = o.route(d["meta"], q, True)
                r_gt = o.route(gt_meta, label_qtype(s2.label), True)
                route_rows.append({"gt_type": s2.source, "query": s2.query[:70], "p2": q, "route": r_pred.reason,
                                   "route_if_gt_meta": r_gt.reason, "same": r_pred.use_agent == r_gt.use_agent})
        df_route = pd.DataFrame(route_rows)
        if len(df_route):
            print(f"routing giống phương án lý tưởng: {df_route['same'].mean():.0%} ({len(df_route)} câu)")
            display(df_route.groupby(["route", "route_if_gt_meta"]).size().rename("n").to_frame())
            display(df_route[~df_route["same"]].head(20))
    '''),
    md('''
        ## 7b. Báo cáo HTML chi tiết từng mẫu
        Với mỗi ảnh P1: phân loại **mọi** câu hỏi của ảnh, routing, rồi hỏi lại trục (`REPAIR_ROUNDS`) khi luật thấy trục có
        vấn đề. Khác ChartAgent: ở đây hỏi lại **không phụ thuộc** routing (ảnh annotated hay câu định tính vẫn hỏi). Các bảng P1 ở trên vẫn là kết quả **lượt đầu**; báo cáo hiện cả trước và sau.
    '''),
    code('''
        from src.visualization.metadata_report import render_metadata_report

        report_items = []
        for sid, d in p1_meta.items():
            s, trace, first = d["sample"], d["trace"], d["meta"]
            o = get_orch(sample_lang(s))
            img = open_image(s.image_path)
            gt_key = canonicalize_chart_type(s.chart_type or s.source)
            item = {"sample_id": s.sample_id, "image": img, "lang": sample_lang(s), "gt_type": gt_key,
                    "gt_annot": "annotated" if s.is_annotated else ("unannotated" if s.is_annotated is False else "?"),
                    "metadata_first": first, "metadata_final": first, "questions": [], "error": d["error"]}
            try:
                for s2 in [x for x in samples if x.image_path == s.image_path]:
                    q = {"query": s2.query, "label": s2.label, "qa_type": (s2.extra or {}).get("qa_type")}
                    if first is not None:
                        q["question_type"] = o.classify_question(s2.query, trace)
                        q["route"] = o.route(first, q["question_type"], True).reason
                    item["questions"].append(q)
                if REPAIR_ROUNDS <= 0:
                    item["note"] = "Không hỏi lại trục: REPAIR_ROUNDS = 0."
                elif first is not None:
                    item["metadata_final"] = o.repair_axes(img, first, trace)
                    if not any(c.get("purpose") == "metadata_repair" for c in trace.data["mllm_calls"]):
                        item["note"] = "Không hỏi lại trục: luật không thấy vấn đề về trục."
            except Exception as exc:
                item["error"] = f"{type(exc).__name__}: {exc}"[:500]
            item["stages"], item["calls"] = trace.data["stages"], trace.data["mllm_calls"]
            report_items.append(item)

        d_sum = df_p1.assign(parse_ok=df_p1["parse_ok"].fillna(False).astype(float))
        by_t = d_sum.groupby("gt_type").agg(n=("type_ok", "size"), loai_dung=("type_ok", "mean"), lop_routing_dung=("routing_ok", "mean"),
                                            annot_dung=("annot_ok", "mean"), json_ok=("parse_ok", "mean"), giay_moi_anh=("latency_s", "mean"))
        tong = pd.DataFrame([{"n": len(d_sum), "loai_dung": d_sum["type_ok"].mean(), "lop_routing_dung": d_sum["routing_ok"].mean(),
                              "annot_dung": d_sum["annot_ok"].mean(), "json_ok": d_sum["parse_ok"].mean(),
                              "giay_moi_anh": d_sum["latency_s"].mean()}], index=["TỔNG"])
        summary_html = (f"<h2>Tổng hợp</h2><p>Model: <b>{mkey}</b> | một prompt duy nhất (two_step={two_step}, split={SPLIT_CLASSIFICATION}, "
                        f"phân biệt area/bar={DISAMBIGUATE_AREA_STACKED}, hỏi lại trục={REPAIR_ROUNDS}) | seed={SEED} | "
                        f"{N_PER_TYPE_P1} ảnh mỗi loại</p>"
                        + pd.concat([by_t, tong]).to_html(float_format=lambda v: f"{v:.2f}", border=0, classes="summary"))
        html_path = render_metadata_report(report_items, f"{OUT_ROOT}/p1_metadata_report.html", summary_html=summary_html)
        print(f"Đã ghi {html_path} ({html_path.stat().st_size / 1e6:.1f} MB, {len(report_items)} mẫu)")
    '''),
    md('''
        ## 8. Thử một ảnh / câu hỏi bất kỳ
        Đặt `CUSTOM_IMAGE` (đường dẫn ảnh) và `CUSTOM_QUERY` để xem P1 và P2 trả gì trên ảnh của bạn.
    '''),
    code('''
        CUSTOM_IMAGE = None      # vd "/kaggle/input/<dataset>/ViChartX_png/area_chart/xxx.png"
        CUSTOM_QUERY = "Trong giai đoạn 01/22 - 10/24, tháng nào thủy điện chiếm tỷ trọng thấp nhất?"
        CUSTOM_LANG = "vi"
        if CUSTOM_IMAGE:
            o = get_orch(CUSTOM_LANG)
            tr = TraceRecorder("custom", None, echo=False)
            meta = o.extract_metadata(open_image(CUSTOM_IMAGE), tr)
            print("RAW P1:\\n", tr.data["mllm_calls"][-1]["response"])
            print("\\nMETADATA:", json.dumps(meta, ensure_ascii=False, indent=1))
            q = o.classify_question(CUSTOM_QUERY, tr)
            print("\\nP2:", q, "| luật:", rule_classify_question(CUSTOM_QUERY))
            print("ROUTING:", o.route(meta, q, True))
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
