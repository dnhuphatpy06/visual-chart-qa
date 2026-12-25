# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Bối cảnh

Đồ án cuối kỳ môn NLP (đề tài LM): tái cài đặt **ChartAgent** (ACL 2026, `../2026.acl-long.843.pdf`; paper chưa có code nên tự cài theo Appendix F/G/N.1) cho Chart VQA tiếng Việt trên biểu đồ *unannotated*. Yêu cầu chung của đồ án nằm ở `../LM-code_requirements.pdf`: báo cáo ACL Short Paper (≤4 trang, tiếng Anh), phải có baseline, độ đo tự động, phân tích định lượng + định tính (ablation, error analysis), hướng phát triển. Tài liệu thiết kế/giải thích viết bằng tiếng Việt (README, docstring, comment) — giữ nguyên ngôn ngữ này. Repo git nằm ở thư mục `visual-chart-qa/`; các file seminar `.md` và PDF nằm ở thư mục cha, ngoài git.

## Mục tiêu của branch `build-vi-chart`

Branch này xây dựng **pipeline build dataset biểu đồ tiếng Việt (VI chart)** từ các **file văn bản** (file PDF văn bản nguồn → phát hiện và **cắt biểu đồ có sẵn** ra thành ảnh → sinh cặp câu hỏi–đáp tiếng Việt cho từng ảnh; không tự vẽ/sinh biểu đồ), đầu ra là manifest cùng định dạng `ChartQASample.to_dict()` để dùng trực tiếp với `run_baseline.py` / `run_chartagent.py` / `evaluate_results.py`. Metadata mỗi figure lưu kèm **caption và đoạn văn trước/sau** (`src/data/pdf_context.py`: text layer, trang scan thì OCR) để làm ngữ cảnh khi sinh hỏi–đáp. Mọi code, tài liệu và comment của pipeline này viết bằng tiếng Việt như quy ước chung của repo.

## Lệnh thường dùng

**Không chạy model (MLLM, SAM, EasyOCR, Tesseract) trên máy local** — chỉ chạy trên Kaggle 2×T4 qua `notebooks/`. Không dùng lệnh git trên máy local. Trên máy local chỉ chạy được kiểm tra không cần model:

```powershell
python tests/run_tests.py                  # test offline (parser, chấm điểm, prompt<->tool, agent/runner với MLLM giả)
python -m compileall -q src scripts tests
python scripts/prepare_chartx_splits.py --per-type 1 --name smoke   # tạo manifest (không cần model)
python scripts/run_experiment.py --list    # các thí nghiệm E1–E6 (configs/experiments.yaml)
python scripts/build_notebooks.py          # sinh lại notebooks/00–06 sau khi sửa template
python scripts/evaluate_results.py --run-dir <thư mục kết quả>   # tính lại eval/summary/report (không gọi model)
python scripts/compare_results.py --results-root <thư mục chứa các lần chạy>
```

Trên GPU: `python scripts/run_experiment.py --experiment E6_chartagent --manifest <m.json> --out-root outputs [--limit N] [--set agent.max_steps=8]` (`run_baseline.py` / `run_chartagent.py` là lối tắt).

## Kiến trúc

Luồng: **dataset ChartX-format** (`src/data/dataset_layout.py` dò trong `/kaggle/input`, `chartx.py` đọc) → `select_subset` → **manifest JSON** (`ChartQASample.to_dict()`) → `src/experiments/runner.py:run_experiment` (thí nghiệm định nghĩa trong `configs/experiments.yaml`, `registry.build_system` dựng hệ thống) → thư mục `<exp>__<model>/` gồm `predictions.jsonl`, `traces/<id>.json`, `artifacts/`, `eval.json`, `summary.md`, `report.html` (`src/visualization/trace_viewer.py`).

- Cấu hình: `configs/default.yaml` + `models.yaml` + `experiments.yaml` gộp bởi `src/config.py:load_project_config`; ghi đè theo thí nghiệm bằng `deep_update`. `build_mllm(key, cfg)` chọn adapter theo `backend` (`gemini` / `openai_compatible` / `local_hf` với family `qwen2_5_vl` / `internvl` / `llava_chartinstruct` / `paligemma`); model local bắt buộc CUDA.
- Hệ thống: `DirectBaseline` (`src/baselines/`), `ReActAgent` (E4/E5, toolset `none`/`basic`), `ChartAgent` (E6). ChartAgent: `ChartOrchestrator` (metadata N.1.3 + phân loại câu hỏi → routing) → `ReActLoop` (`src/agent/react_loop.py`: sinh → cắt sau ACTION đầu → `_decide` FALLBACK/ANSWER/code → `PythonToolExecutor` → observation kèm ảnh) → fallback về trả lời trực tiếp (CoT). Mọi bước ghi vào `TraceRecorder` (`src/agent/trace.py`).
- Giao thức prompt ↔ parser: đổi prompt trong `src/prompts/` phải đổi `src/prompts/answer_parsing.py`. Mô tả tool trong `tool_definitions.py` phải khớp chữ ký thật (được kiểm bởi `tests/test_prompts_consistency.py`); ví dụ ICL chỉ được gọi tool/tham số có thật.
- `src/tools/`: `TOOLSETS` (`none`/`basic`/`chart`/`chart+basic`); mỗi tool bọc `@chart_tool` để ghi log (tham số, kết quả, lỗi, ảnh qua `emit_visual`). `models_loader.configure_from_config(cfg, lang)` cấu hình SAM/OCR (runner tự gọi); `segmentation_backend: color` thay SAM.
- Đánh giá: `src/evaluation/metrics.py` (Relaxed Accuracy 5%, song ngữ), `comparison.py` (CI bootstrap, McNemar), `trajectory_stats.py`, `llm_normalizer.py` (N.3.1/N.3.2, tùy chọn).

## Trạng thái hiện tại (lưu ý khi làm việc)

Code đã đủ cho E1–E6 và đã kiểm offline bằng MLLM giả (`tests/`), nhưng **chưa chạy với model thật**: độ chính xác của tool trên ảnh thật (OCR/SAM), mức tuân thủ giao thức ReAct của Qwen2.5-VL-7B và thời gian thực tế cần kiểm bằng `notebooks/00_setup_and_tools_check.ipynb` và `06_chartagent.ipynb` với `LIMIT` nhỏ. Kế hoạch chạy và ngân sách thời gian: `doc/implementation_plan.md`. Notebook `kaggle_runner.ipynb` là bản cũ.

Pipeline PDF → figure của branch (`src/data/pdf_pipeline.py`, `pdf_layout.py`, `pdf_context.py`, `scripts/pdf_to_figures.py`) **không có trong bản làm việc hiện tại** dù `app/vichart_ui.py` import chúng; dữ liệu tiếng Việt hiện đi qua `scripts/convert_to_chartx_format.py --source vichart`.
