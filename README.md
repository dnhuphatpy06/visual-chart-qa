# visual-chart-qa

Hệ thống hỏi đáp biểu đồ đa phương thức hướng tiếng Việt dựa trên kiến trúc **ChartAgent** (ACL 2026), hỗ trợ plug-and-play cho cả **API MLLMs** và **Open-source MLLMs chạy local trên GPU Kaggle/Colab**.

## 1. Cấu trúc thư mục

```text
visual-chart-qa/
├── configs/
│   ├── default.yaml                  # Cấu hình chung (seed, SAM, OCR vi+en, Smart Routing, ngưỡng 5%)
│   └── models.yaml                   # Preset các MLLM mạnh tiếng Việt (API & Open-source local)
├── doc/
│   └── chartagent_paper_summary.md   # Knowledge Base tóm lược toàn bộ bài báo ChartAgent
├── data/
│   ├── README.md                     # Hướng dẫn cấu trúc thư mục dữ liệu archive/
│   └── splits/                       # Manifest nhỏ cố định seed (val_dev, test_eval, test_owid_oecd)
├── src/
│   ├── config.py                     # Nạp cấu hình YAML và biến môi trường .env
│   ├── mllm/                         # Lớp MLLM thống nhất (Gemini, OpenAI/OpenRouter, Qwen2.5-VL/InternVL local)
│   ├── prompts/                      # Prompt tiếng Việt: Metadata, ReAct, Few-shot ICL, Baseline Zero-shot/CoT
│   ├── tools/                        # 16 công cụ thị giác & số học (7 Universal + 9 Chart-specific) + SAM/OCR loader
│   ├── agent/                        # Orchestrator (Smart Routing), Python Sandbox Executor, ChartAgent loop + Fallback
│   ├── data/                         # Trình nạp ChartQA-VietnameseTranslate, lọc nhiễu dịch máy, lấy mẫu phân tầng
│   └── evaluation/                   # Chuẩn hóa đáp án song ngữ Việt–Anh và Relaxed Accuracy (ngưỡng 5%)
├── scripts/
│   ├── prepare_vn_splits.py          # Quét dữ liệu, lọc nhiễu và xuất manifest vào data/splits/
│   ├── run_baseline.py               # Chạy Baseline Zero-shot / CoT
│   ├── run_chartagent.py             # Chạy ChartAgent đầy đủ (lưu trajectory và độ trễ)
│   └── evaluate_results.py           # Chấm điểm, phân tích theo nhóm và xuất lỗi cho Error Analysis
├── notebooks/
│   └── kaggle_runner.ipynb           # Notebook mẫu chạy trên Kaggle GPU (1xT4 hoặc 2xT4)
├── .env.example                      # Mẫu khai báo API key
└── requirements.txt                  # Thư viện Python cần thiết
```

## 2. Các MLLM mạnh tiếng Việt được cấu hình sẵn (`configs/models.yaml`)

- **Nhánh API (không tốn VRAM cho MLLM, GPU chỉ chạy SAM + EasyOCR):**
  - `gemini_2_5_flash`, `gemini_2_0_flash` (Google Gemini SDK)
  - `gpt_4o_mini`, `gpt_4o` (OpenAI API)
  - `openrouter_qwen25_vl_72b` (Qwen2.5-VL-72B qua OpenRouter)
- **Nhánh Open-source local (Kaggle `2×T4`: đặt MLLM ở `cuda:0`, SAM/OCR ở `cuda:1`):**
  - `qwen25_vl_7b_local` (`Qwen/Qwen2.5-VL-7B-Instruct`, 4-bit)
  - `internvl3_8b_local` (`OpenGVLab/InternVL3-8B`, 4-bit)
  - `vintern_3b_local` (`5CD-AI/Vintern-3B-beta`, chuyên biệt tiếng Việt)

## 3. Bắt đầu nhanh

```powershell
# 1. Cài đặt thư viện và cấu hình API key
pip install -r requirements.txt
copy .env.example .env

# 2. Quét bộ dữ liệu tiếng Việt trong archive/ và tạo manifest cố định seed=42
python scripts/prepare_vn_splits.py

# 3. Chạy thử Baseline CoT (ví dụ 10 mẫu trên tập val)
python scripts/run_baseline.py --manifest data/splits/val_dev_100.json --model gemini_2_5_flash --style cot --limit 10

# 4. Chạy thử ChartAgent (cần trọng số SAM tại weights/sam_vit_h_4b8939.pth cho nhánh Unannotated)
python scripts/run_chartagent.py --manifest data/splits/val_dev_100.json --model gemini_2_5_flash --limit 10

# 5. Chấm điểm kết quả (Relaxed Accuracy 5% + khảo sát đa ngưỡng + danh sách lỗi)
python scripts/evaluate_results.py --predictions outputs/baseline_gemini_2_5_flash_cot.jsonl
```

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
| Chuẩn hóa đáp án | GPT-4o | Regex / rule-based (bỏ đơn vị, đổi M/B, sai số 5%) |
| Dữ liệu | ChartBench (3.800) + ChartX (1.152) | Tập con và Dataset Vietnamese Chart|
| Tập tool | 16 tool | Giữ đủ 16 tool, cài lại theo Appendix F |

Paper chưa công bố mã nguồn nên đồ án tự cài đặt lại dựa trên Appendix F (tool), G (cài đặt) và N.1 (prompt).

### 5.7. Baseline và Ablation

| # | Hệ thống | Nhóm | Ghi chú |
|---|---|---|---|
| 1 | Zero-shot | Baseline | Ảnh + câu hỏi, trả lời ngay |
| 2 | CoT | Baseline | "Think step by step", một lượt gọi |
| 3 | ChartInstruct-LLaMA2-7B| Baseline (MLLM chuyên chart) | Hướng fine-tune, không CoT |
| 4 | ReAct không tool | Ablation | Chỉ khung Thought/Action/Observation |
| 5 | ReAct + tool ảnh thông thường | Ablation | `crop`, `zoom` |
| 6 | **ChartAgent** | Phương pháp đề xuất | SAM ViT-B + OCR + nội suy/tính toán |

Quy ước công bằng: cả 6 hệ thống dùng chung tập mẫu, chuẩn hóa đáp án và dung sai 5%; temperature 0, cùng độ phân giải ảnh tối đa. Độ đo: accuracy với sai số tương đối 5% cho đáp án số, so khớp chuỗi cho đáp án còn lại.

