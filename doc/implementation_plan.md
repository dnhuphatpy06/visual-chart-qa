# Kế hoạch triển khai và chạy thí nghiệm

Tài liệu này mô tả phần đã cài đặt, phần bám paper / phần bổ sung, thứ tự chạy trên Kaggle và ngân sách thời gian.

## 1. Thành phần đã cài đặt

| Thành phần | File chính | Nguồn |
|---|---|---|
| Prompt orchestrator: metadata (N.1.3), phân loại câu hỏi | `src/prompts/metadata_prompt.py` | Paper (EN nguyên văn) + bản VI |
| System prompt + hướng dẫn ReAct ChartAgent (N.1.1/N.1.2) | `src/prompts/agent_prompt.py` | Paper + quy tắc FALLBACK/TERMINATE rõ hơn |
| Mô tả 16 tool (+ crop/zoom), khớp chữ ký code | `src/prompts/tool_definitions.py` | Paper Appendix F; test `tests/test_prompts_consistency.py` |
| Ví dụ ICL theo loại biểu đồ (N.1.4) | `src/prompts/icl_examples.py` | Bar từ paper; 12 loại khác tự dựng |
| Mô tả/chiến lược theo loại biểu đồ (22 loại, alias ChartX/ChartBench/ViChart) | `src/prompts/chart_types.py` | Bổ sung |
| Baseline zero-shot/CoT (N.2.1/N.2.2), ReAct (N.2.3) | `baseline_prompt.py`, `react_prompt.py` | Paper |
| Chuẩn hóa/judge bằng LLM (N.3.1/N.3.2) | `src/prompts/evaluation_prompt.py`, `src/evaluation/llm_normalizer.py` | Paper (tùy chọn) |
| 16 tool + crop/zoom, ghi vết lời gọi | `src/tools/` | Paper Appendix F |
| Orchestrator, routing, vòng ReAct, executor, fallback | `src/agent/` | Paper Appendix G |
| Trace toàn bộ suy luận + HTML | `src/agent/trace.py`, `src/visualization/` | Bổ sung (yêu cầu đồ án) |
| Runner thí nghiệm, resume, giới hạn thời gian | `src/experiments/` | Bổ sung |
| Đánh giá: Relaxed Accuracy, CI bootstrap, McNemar, thống kê quỹ đạo | `src/evaluation/` | Paper (độ đo) + bổ sung (thống kê) |

## 2. Thứ tự chạy trên Kaggle (2×T4, phiên tối đa 12h)

1. `00_setup_and_tools_check` — kiểm tra GPU/OCR/SAM/dataset và tool trên biểu đồ thật. Sửa cấu hình nếu tool lỗi.
2. `01`, `02` — baseline nhanh (1 lượt gọi/mẫu).
3. `06_chartagent` — chạy `LIMIT=10` trước, xem `report.html` để kiểm tra trace, rồi chạy toàn bộ.
4. `04`, `05` — ablation ReAct.
5. `03` — model chuyên biểu đồ.
6. `07` — ablation thành phần (chia nhiều phiên nếu cần).
7. `08` — Add Input các output của notebook trước (hoặc chạy cùng phiên), tổng hợp và vẽ biểu đồ.

Mọi notebook phải dùng cùng `SUBSET_NAME`, `PER_TYPE`, `SEED`, `ONLY_UNANNOTATED` để cùng tập mẫu.

## 3. Ước lượng thời gian (Qwen2.5-VL-7B 4-bit, T4)

Ước lượng thô, cần đo lại bằng notebook 00/06 với `LIMIT` nhỏ:

| Hệ thống | Lượt gọi MLLM / mẫu | Thời gian / mẫu | 180 mẫu (`PER_TYPE=10`) |
|---|---|---|---|
| E1 zero-shot | 1 (ngắn) | ~3–6 s | ~15 phút |
| E2 CoT | 1 (dài) | ~10–25 s | ~45–75 phút |
| E3 ChartInstruct | 1 | ~3–8 s | ~20 phút |
| E4/E5 ReAct | 2–6 | ~30–90 s | ~2–4 giờ |
| E6 ChartAgent | 2 (orchestrator) + 0–10 bước | ~40–150 s | ~3–7 giờ |
| E7x (mỗi biến thể) | như E6 | như E6 | ~3–7 giờ |

Nếu vượt 12h: giảm `PER_TYPE` (vd 5), dùng `LIMIT`, hoặc chạy tiếp ở phiên sau (resume đọc `predictions.jsonl`
khi output phiên trước được Add Input và chép về `OUT_ROOT`). `runtime.max_runtime_hours` (mặc định 11h) dừng
vòng chạy an toàn trước khi phiên hết hạn.

## 4. Kiểm thử

- `python tests/run_tests.py`: test offline (parser, chấm điểm, nhất quán prompt ↔ tool, luồng agent/runner với MLLM giả).
  Không nạp model nào nên chạy được trên máy không GPU.
- Chưa kiểm chứng trên model thật: độ chính xác của tool trên ảnh thật (OCR/SAM), khả năng Qwen2.5-VL-7B tuân thủ
  giao thức ReAct, thời gian thực tế. Notebook 00 và lần chạy `LIMIT=10` của notebook 06 là bước kiểm chứng đầu tiên.
