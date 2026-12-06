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
