# visual-chart-qa

Hệ thống hỏi đáp biểu đồ đa phương thức hướng tiếng Việt dựa trên kiến trúc **ChartAgent** (ACL 2026), hỗ trợ plug-and-play cho cả **API MLLMs** và **Open-source MLLMs chạy local trên GPU Kaggle/Colab**.

## 1. Cấu trúc thư mục

```text
visual-chart-qa/
├── configs/
│   ├── default.yaml          # cấu hình chung: agent (max_steps, routing, ICL, ...), tools (SAM/OCR), evaluation, runtime
│   ├── models.yaml           # preset MLLM: API (Gemini/OpenAI/OpenRouter) và local HF (Qwen2.5-VL, ChartInstruct, ChartGemma, InternVL)
│   └── experiments.yaml      # định nghĩa thí nghiệm E1–E7 (hệ thống, toolset, model, ghi đè cấu hình, notebook)
├── src/
│   ├── config.py             # nạp + gộp YAML, .env, Kaggle Secrets
│   ├── mllm/                 # giao diện MLLM thống nhất + adapter (api_client.py, local_vlm.py)
│   ├── prompts/              # prompt EN (bám Appendix N) / VI, mô tả tool, loại biểu đồ, ví dụ ICL, parser giao thức
│   ├── tools/                # 16 tool ChartAgent + crop/zoom, registry SAM/OCR, ghi vết lời gọi tool
│   ├── agent/                # orchestrator (metadata, phân loại câu hỏi, routing), vòng ReAct, executor, ChartAgent, ReActAgent, trace
│   ├── baselines/            # baseline MLLM trực tiếp (zero-shot, CoT, model chuyên biểu đồ)
│   ├── data/                 # loader ChartX-format, dò dataset Kaggle, chọn tập con/manifest, chuyển đổi ViChart/ChartBench
│   ├── evaluation/           # chuẩn hóa đáp án, Relaxed Accuracy, so sánh hệ thống (CI, McNemar), thống kê quỹ đạo, LLM judge
│   ├── experiments/          # registry thí nghiệm, runner (chạy + lưu toàn bộ trace), môi trường Kaggle
│   └── visualization/        # trace → HTML (từng mẫu + report.html cả lần chạy)
├── scripts/                  # CLI: prepare_chartx_splits, run_experiment, run_baseline, run_chartagent,
│                             #      evaluate_results, compare_results, convert_to_chartx_format, build_notebooks, ...
├── notebooks/                # 00–08: một notebook cho mỗi thí nghiệm (sinh bởi scripts/build_notebooks.py)
├── tests/                    # test offline, không nạp model (python tests/run_tests.py)
├── doc/                      # tóm tắt paper, kế hoạch triển khai
└── requirements.txt
```

## 2. Các MLLM mạnh tiếng Việt được cấu hình sẵn (`configs/models.yaml`)

- **Nhánh API (không tốn VRAM cho MLLM, GPU chỉ chạy SAM + EasyOCR):**
  - `gemini_2_5_flash`, `gemini_2_0_flash` (Google Gemini SDK)
  - `gpt_4o_mini`, `gpt_4o` (OpenAI API)
  - `openrouter_qwen25_vl_72b` (Qwen2.5-VL-72B qua OpenRouter)
- **Nhánh Open-source local (Kaggle `2×T4`: đặt MLLM ở `cuda:0`, SAM/OCR ở `cuda:1`):**
  - `qwen25_vl_7b_local` (`Qwen/Qwen2.5-VL-7B-Instruct`, 4-bit) — model mặc định của E1, E2, E4–E7
  - `qwen25_vl_3b_local` (fp16, nhanh hơn để thử) và `qwen25_vl_7b_fp16_2gpu` (fp16 chia 2 GPU, không còn GPU cho SAM)
  - `chartinstruct_llama2_7b_local` (`ahmed-masry/ChartInstruct-LLama2`, 4-bit) — E3; `chartgemma_local` (`ahmed-masry/chartgemma`) — E3b
  - `internvl3_8b_local` (`OpenGVLab/InternVL3-8B`, 4-bit)
  - `vintern_3b_local` (`5CD-AI/Vintern-3B-beta`, chuyên biệt tiếng Việt)

## 3. Bắt đầu nhanh

### 3.1. Trên Kaggle (khuyến nghị — 2×T4)

1. Tạo notebook Kaggle, bật **GPU T4 ×2** và **Internet**; upload/import notebook trong `notebooks/`.
2. **Add Input** dataset có cấu trúc ChartX (file annotation JSON + `ChartX_png/<chart_type>/png/*.png`).
   Có thể là ChartX gốc, hoặc ViChart/ChartBench đã chuyển bằng `scripts/convert_to_chartx_format.py`.
   (Tùy chọn) thêm dataset chứa `sam_vit_h_4b8939.pth` để khỏi tải 2.4GB mỗi phiên.
3. Sửa ô **CẤU HÌNH** đầu notebook (`DATASET_HINT`, `PER_TYPE`, `LIMIT`, `MODEL`...) rồi *Run All*.
   Notebook tự clone repo, cài thư viện, kiểm tra GPU, dò dataset, tạo manifest, in prompt, chạy demo 1 mẫu
   (in từng bước), chạy toàn bộ (có resume), hiển thị kết quả + trace, nén kết quả.

| Notebook | Thí nghiệm |
|---|---|
| `00_setup_and_tools_check.ipynb` | Kiểm tra GPU, OCR, SAM, dataset; chạy thử từng tool trên biểu đồ thật |
| `01_baseline_zeroshot.ipynb` | E1 — MLLM zero-shot (N.2.1) |
| `02_baseline_cot.ipynb` | E2 — MLLM Chain-of-Thought (N.2.2) |
| `03_baseline_chart_specific.ipynb` | E3 — ChartInstruct-LLaMA2-7B (E3b ChartGemma tùy chọn) |
| `04_ablation_react_no_tools.ipynb` | E4 — ReAct không tool thị giác |
| `05_ablation_react_basic_tools.ipynb` | E5 — ReAct + crop/zoom |
| `06_chartagent.ipynb` | E6 — ChartAgent đầy đủ |
| `07_ablation_chartagent_components.ipynb` | E7a–f — tắt từng thành phần của ChartAgent |
| `08_evaluation_and_analysis.ipynb` | So sánh tất cả (CI 95%, McNemar), theo loại biểu đồ, phân tích lỗi |

Mọi notebook dùng cùng `SUBSET_NAME`/`PER_TYPE`/`SEED` sẽ chạy trên **đúng cùng các mẫu** (chọn tập con có seed).
`notebooks/kaggle_runner.ipynb` và `chartx_zeroshot_baseline.ipynb` là bản cũ, được thay bởi các notebook trên.

### 3.2. Dòng lệnh (máy có GPU hoặc dùng preset API)

```bash
pip install -r requirements.txt
python scripts/download_benchmarks.py --only chartx
python scripts/prepare_chartx_splits.py --per-type 10 --name per10                # manifest dùng chung
python scripts/run_experiment.py --list                                            # các thí nghiệm
python scripts/run_experiment.py --experiment E6_chartagent --manifest data/splits/chartx_per10_180.json --limit 5
python scripts/run_baseline.py --manifest data/splits/chartx_per10_180.json --style cot
python scripts/evaluate_results.py --run-dir outputs/E6_chartagent__qwen25_vl_7b_local
python scripts/compare_results.py --results-root outputs
python tests/run_tests.py                                                          # test offline, không cần GPU
```

Model local (`*_local`) báo lỗi ngay nếu không có CUDA — không bao giờ chạy MLLM trên CPU.

## 4. Ghi chú vai trò tập `train / val / test`

- `train`: Trích ví dụ mẫu Few-shot ICL tiếng Việt theo loại biểu đồ (`src/prompts/icl_examples.py`).
- `val`: Tinh chỉnh prompt tiếng Việt, ngưỡng lọc SAM/OCR và kiểm thử luồng công cụ.
- `test`: Khóa kín trong quá trình phát triển, chỉ dùng để đánh giá cuối cùng cho báo cáo ACL Short Paper.

## 5. Mô hình / phương pháp

Đề tài: **Chart VQA trên biểu đồ không chú thích số liệu (unannotated)** — tái cài đặt **ChartAgent** (Kaur et al., ACL 2026) với MLLM mã nguồn mở trên GPU Kaggle 2×T4.

### 5.1. Ý tưởng chính

- MLLM thường sai nặng trên biểu đồ unannotated vì phải *ước lượng giá trị từ hình* (chiều cao cột, diện tích miếng pie, vị trí điểm trên trục) thay vì đọc chữ có sẵn.
- **ChartAgent** là agent đa phương thức tăng cường công cụ thị giác: MLLM là "bộ não" (suy luận, chọn tool); SAM/OCR/hàm Python là "bàn tay + thước đo" (phân đoạn, đọc trục, tính toán).
- Agent chạy vòng lặp **ReAct** trên ảnh biểu đồ và **tự kiểm chứng bằng thị giác** các ảnh trung gian do tool sinh ra.

### 5.2. Pipeline

```text
 Ảnh chart + Câu hỏi
          │
          ▼
 Orchestrator (MLLM): trích metadata (loại chart, title, legend, trục/tick, annotated hay không)
          │ routing
   ┌──────┴───────────────────────────┐
   │ annotated / định tính            │ unannotated + câu hỏi số liệu
   ▼                                  ▼
 MLLM trả lời trực tiếp     Vòng lặp ReAct (tối đa 8–10 vòng)
                            Thought → Action(tool) → Observation
                            + Visual self-verify + ví dụ ICL theo loại chart
                                      │ tool không đáng tin
                                      ▼
                            Fallback về MLLM gốc → Đáp án
```

Điều kiện dừng: có đáp án tự tin hoặc hết giới hạn vòng lặp (paper: 15 vòng; đồ án: 8–10).

### 5.3. Thành phần chính

| Thành phần | Vai trò |
|---|---|
| **Orchestrator** | Trích metadata và routing để tiết kiệm tính toán |
| **Thư viện công cụ thị giác** | 16 tool (7 universal + 9 chart-specific), trả về giá trị số + ảnh trung gian |
| **Few-shot ICL retrieval** | Lấy 1–2 trajectory ReAct đúng loại chart |
| **Visual self-verification** | Agent tự xem ảnh trung gian (mask, bbox, legend đánh số) để phát hiện lỗi và thử lại; không dùng luật cố định |
| **Fallback** | Quay về MLLM gốc khi tool không đáng tin sau nhiều vòng |

### 5.4. Thư viện công cụ (16 tool)

**Universal (7):** `annotate_legend`, `get_marker_rgb`, `clean_chart_image`, `segment_and_mark` (SAM), `axis_localizer` (Tesseract + EasyOCR dự phòng), `interpolate_pixel_to_value`, `arithmetic`.

**Chart-specific (9):**

| Loại chart | Tool |
|---|---|
| Pie, Treemap | `compute_segment_area` |
| Bar (và Combination) | `get_bar`, `compute_bar_height` |
| Box | `get_boxplot`, `compute_boxplot_entity` |
| Line, Area, Scatter | `get_edgepoints` |
| Radial Bar | `get_radial`, `analyze_radial_geometry`, `estimate_radial_value` |

Biểu đồ kết hợp (bar + line, bar + pie...) được xử lý bằng cách ghép các tool của từng thành phần.

### 5.5. Lựa chọn mô hình

| Vai trò | Lựa chọn |
|---|---|
| Backbone + orchestrator | **Qwen2.5-VL-7B-Instruct** (bản Instruct cho phản hồi ngắn, đúng định dạng Thought/Action; nạp 4-bit để vừa 1 GPU T4) |
| Baseline chuyên chart | **ChartInstruct-LLaMA2-7B** |
| Phân đoạn | **SAM ViT-H** (dự phòng: MobileSAM / FastSAM) |
| OCR | **Tesseract** (mặc định) + **EasyOCR** (dự phòng) |
| Khung ReAct | Tự viết bằng Python |
| Chạy model | Hugging Face Transformers, 4-bit (bitsandbytes), `attn_implementation="sdpa"` (T4 không có bf16/FlashAttention-2; 7B fp16 ~15GB không vừa 1 T4) |

Phần cứng: Kaggle 2×T4 — GPU 0 chạy MLLM, GPU 1 chạy SAM + OCR.

### 5.6. Khác biệt so với paper

| Thành phần | Paper | Đồ án |
|---|---|---|
| Backbone | GPT-4o (API) | Qwen2.5-VL-7B-Instruct (4-bit) |
| Phân đoạn | SAM ViT-H | SAM ViT-H (hoặc MobileSAM) |
| Khung agent | AutoGen 0.2.26 | Vòng lặp ReAct tự viết |
| Số vòng tối đa | 15 | 8–10 |
| Ảnh trung gian trong context | Không hạn chế rõ | Giữ 2–3 ảnh gần nhất, giới hạn `max_pixels` |
| Chuẩn hóa đáp án | GPT-4o | Rule-based song ngữ (bỏ đơn vị, K/M/B, %, số bằng chữ, sai số 5%); tùy chọn chấm lại bằng MLLM local theo N.3.1/N.3.2 |
| Dữ liệu | ChartBench (3.800) + ChartX (1.152) | Tập con và Dataset Vietnamese Chart|
| Tập tool | 16 tool | Giữ đủ 16 tool, cài lại theo Appendix F |

Paper chưa công bố mã nguồn nên đồ án tự cài đặt lại dựa trên Appendix F (tool), G (cài đặt) và N.1 (prompt).

### 5.7. Baseline và Ablation

| # | Hệ thống | Nhóm | Ghi chú | Notebook |
|---|---|---|---|---|
| E1 | Zero-shot | Baseline | Ảnh + câu hỏi, trả lời ngay (N.2.1) | 01 |
| E2 | CoT | Baseline | "Think step by step", một lượt gọi (N.2.2) — base MLLM của ChartAgent | 02 |
| E3 | ChartInstruct-LLaMA2-7B (E3b: ChartGemma) | Baseline (MLLM chuyên chart) | Prompt gốc của model, không CoT | 03 |
| E4 | ReAct không tool | Ablation | Thought/Action/Observation, chỉ Python thuần (N.2.3) | 04 |
| E5 | ReAct + tool ảnh thông thường | Ablation | `crop`, `zoom`, ảnh `display()` gửi lại model | 05 |
| E6 | **ChartAgent** | Phương pháp đề xuất | Routing + 16 tool (SAM ViT-H + OCR) + ICL + self-verification + fallback | 06 |
| E7a–f | ChartAgent bỏ từng thành phần | Ablation | không routing / không ICL / không ảnh trung gian / không fallback / màu thay SAM / chỉ tool liên quan | 07 |

Quy ước công bằng: cả 6 hệ thống dùng chung tập mẫu, chuẩn hóa đáp án và dung sai 5%; temperature 0, cùng độ phân giải ảnh tối đa. Độ đo: accuracy với sai số tương đối 5% cho đáp án số, so khớp chuỗi cho đáp án còn lại.

## 6. Kết quả được lưu cho mỗi lần chạy

`<OUT_ROOT>/<experiment>__<model>/`:

| File | Nội dung |
|---|---|
| `run_config.json` | Định nghĩa thí nghiệm, cấu hình hiệu lực, mô tả model, **nguyên văn các prompt**, môi trường (GPU, phiên bản thư viện, commit) |
| `predictions.jsonl` | Mỗi mẫu: câu hỏi, đáp án đúng, dự đoán, đúng/sai, route, cách kết thúc, số bước, số lượt gọi MLLM/tool, độ trễ, metadata |
| `traces/<id>.json` | Trace đầy đủ: metadata trích xuất, phân loại câu hỏi, quyết định định tuyến + lý do, ví dụ ICL, toàn bộ hội thoại, mọi lượt gọi MLLM (phản hồi thô, độ trễ, token), mọi bước ReAct (Thought, code, lời gọi tool với tham số/kết quả/lỗi/thời gian, stdout, lỗi, ảnh trung gian, Observation) |
| `artifacts/<id>/*.png` | Ảnh đầu vào và ảnh trung gian (legend đánh số, mask SAM, cột được chọn, crop/zoom, ...) |
| `eval.json`, `summary.md` | Accuracy, phân rã theo loại biểu đồ / route / kiểu đáp án, quét ngưỡng sai số, thống kê quỹ đạo và tool |
| `report.html` | Báo cáo xem offline: bảng dự đoán + trace chi tiết từng mẫu (ảnh nhúng sẵn) |
| `steps.csv`, `metadata_routing.csv` | (notebook 06/07) bảng phẳng mọi bước ReAct và metadata/định tuyến để phân tích lỗi |

Trong notebook: `from src.visualization import show_trace; show_trace(out_dir, sample_id)`.
