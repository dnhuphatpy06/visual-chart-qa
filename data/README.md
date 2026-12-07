# Hướng dẫn dữ liệu

Thư mục này gồm hai nhóm dữ liệu: ChartQA tiếng Việt (đặt ở `archive/`, dùng để tạo manifest) và hai benchmark của bài báo ChartAgent (ChartBench, ChartX, tải vào `data/`).

## ChartQA tiếng Việt

Thư mục `archive/` chứa dữ liệu ảnh và JSON kích thước lớn nên được đưa vào `.gitignore` (không đẩy lên GitHub). Các thành viên tải về và đặt đúng cấu trúc:

```text
archive/
├── ChartQA-Dataset/ChartQA-Dataset/
│   ├── train/{png,tables}
│   ├── val/{png,tables}
│   └── test/{png,tables}
├── ChartQA-VietnameseTranslate/ChartQA-VietnameseTranslate/
│   ├── train/{train_aug_vietnamese.json,train_human_vietnamese.json}
│   ├── val/{val_augment_vietnamese.json,val_human_vietnamese.json}
│   └── test/{test_aug_vietnamese.json,test_human_vietnamese.json}
└── ChartQA-5CD-AIViet-ShareGPT-4o-Text-VQA.json
```

Chạy lệnh sau để tạo các file manifest nhỏ trong `data/splits/` (có thể commit lên Git để cả nhóm chạy chung đúng một tập mẫu cố định `seed=42`):

```bash
python scripts/prepare_vn_splits.py --size 300 --num-splits 3 --seed 42
```

Sinh `data/splits/split1.json`, `split2.json`, `split3.json`.

## Benchmark của bài báo: ChartBench và ChartX

Hai benchmark dùng trong bài báo ChartAgent, chỉ tải phần test (khoảng 670 MB, cần Internet):

```bash
python scripts/download_benchmarks.py            # tải cả hai vào data/ (chạy từ thư mục gốc dự án)
python scripts/download_benchmarks.py --only chartx   # chỉ một bộ
```

Script chỉ dùng thư viện chuẩn, tự giải nén, bỏ qua file đã có (chạy lại an toàn), và kiểm tra ảnh mẫu sau khi giải nén. Có thể đặt `HF_TOKEN` nếu cần. Tùy chọn: `--keep-zip`, `--force`, `--out <thư mục>`.

```text
data/
├── ChartBench/
│   ├── test.jsonl                              # 10.500 dòng câu hỏi
│   └── data/test/<chart>/<subtype>/chart_N/image.png    # 2.100 ảnh (50 ảnh mỗi subtype)
└── ChartX/
    ├── ChartX_annotation_test.json             # 1.152 mẫu (một mảng JSON)
    └── ChartX_png/<chart_type>/png/<imgname>.png        # 1.152 ảnh
```

Số liệu dưới đây đo trực tiếp từ các file test đã tải về.

### ChartBench (`test.jsonl`)

Mỗi dòng là một JSON, ứng với **một task trên một ảnh**. Mỗi ảnh có đúng 5 dòng (5 task), nên 2.100 ảnh × 5 = 10.500 dòng.

```json
{"id": 4,
 "image": "./data/test/area/area/chart_0/image.png",
 "type": {"chart": "area", "image": "area", "task": "NQA", "QA": "GPT-acc"},
 "conversation": [{"label": "78.0", "query": "According to this chart, what is the Revenue of Retailer D at Month 6?"}]}
```

| Trường | Ý nghĩa |
|---|---|
| `id` | Số thứ tự dòng (0 đến 10499) |
| `image` | Đường dẫn ảnh, tính từ thư mục `data/ChartBench/` |
| `type.chart` | Nhóm biểu đồ (9 nhóm, bảng bên dưới) |
| `type.image` | Dạng biểu đồ cụ thể (42 dạng) |
| `type.task` | Loại task: `CR`, `VE`, `VC`, `GC`, `NQA` |
| `type.QA` | Cách chấm: `Acc+` hoặc `GPT-acc` |
| `conversation` | Danh sách cặp `query` và `label` |

**5 task trên mỗi ảnh** (mỗi loại 2.100 dòng):

| `task` | `QA` | Số cặp trong `conversation` | Nội dung | `label` |
|---|---|---|---|---|
| `CR` | `Acc+` | 2 | Nhận diện loại biểu đồ (theo ví dụ trong file) | `Yes` / `No` |
| `VE` | `Acc+` | 2 | Trích xuất giá trị | `Yes` / `No` |
| `VC` | `Acc+` | 2 | So sánh giá trị | `Yes` / `No` |
| `GC` | `Acc+` | 2 | Nhận định toàn cục (cực trị...) | `Yes` / `No` |
| `NQA` | `GPT-acc` | 1 | Câu hỏi số liệu mở | Giá trị số, ví dụ `78.0`, `10.0%` |

`Acc+` nghĩa là mỗi dòng có hai câu hỏi đối nghĩa (một câu đúng `Yes`, một câu sai `No`), chỉ tính đúng khi trả lời đúng cả hai. Chỉ dòng `NQA` mới có đáp án số dùng được với Relaxed Accuracy 5% của dự án. Các dòng còn lại là Yes/No.

**9 nhóm và 42 dạng biểu đồ** (mỗi dạng 50 ảnh; hậu tố `wi_anno` có thể là các dạng có ghi chú giá trị, suy từ tên thư mục):

| `chart` | Số dạng | Các dạng (`type.image`) |
|---|---|---|
| `bar` | 13 | `horizontal_single`, `horizontal_single_wi_anno`, `horizontal_multi`, `horizontal_stacked`, `horizontal_percent_stacked`, `vertical_single`, `vertical_single_wi_anno`, `vertical_multi`, `vertical_stacked`, `vertical_percent_stacked`, `threeD_bar_multi`, `threeD_stacked`, `threeD_percent_stacked` |
| `line` | 5 | `line_single`, `line_single_wi_anno`, `line_multi`, `line_multi_wi_anno`, `line_err` |
| `pie` | 5 | `pie`, `sector`, `ring`, `ring_wi_anno`, `InteSun` |
| `combination` | 4 | `bar_line`, `line_line`, `pie_bar`, `pie_pie` |
| `radar` | 4 | `radar_single`, `radar_single_wi_anno`, `radar_multi`, `radar_multi_fill` |
| `area` | 3 | `area`, `area_stack`, `area_percent` |
| `box` | 3 | `box_h`, `box_v`, `stock` |
| `scatter` | 3 | `scatter_2d`, `scatter_2d_smooth`, `scatter_3d` |
| `node_link` | 2 | `node_link_dir`, `node_link_undir` |

Đối chiếu bài báo: bài dùng 38 dạng (loại 4 dạng lỗi nhãn) × 50 ảnh = 1.900 ảnh, khớp với 42 dạng × 50 ảnh = 2.100 ảnh ở đây. Con số 3.800 cặp QA là 2 cặp trên mỗi ảnh, nhưng bài không nêu rõ là task nào và 4 dạng bị loại là dạng nào, nên phần lọc này cần xác nhận lại với tác giả hoặc mã nguồn bài báo.

### ChartX (`ChartX_annotation_test.json`)

Một mảng JSON gồm 1.152 phần tử, mỗi phần tử ứng với **một ảnh và một cặp hỏi đáp**.

```json
{"chart_type": "bar_chart",
 "imgname": "bar_87",
 "img": "./bar_chart/png/bar_87.png",
 "topic": "Human Resources and Employee Management",
 "title": " Employee salaries and benefits in 2021",
 "csv": "Employee \t Salary(USD) \t Benefits(USD) \n John \t 5000 \t 1400 \n ...",
 "description": {"input": "Generate a descriptive text ...", "output": "The bar chart illustrates ..."},
 "redrawing":   {"input": "Redraw the chart image using Python code.", "output": "import matplotlib.pyplot as plt ..."},
 "QA":          {"input": "How much more is John's salary compared to Jane's?", "output": "$800"}}
```

| Trường | Ý nghĩa |
|---|---|
| `chart_type` | Một trong 18 loại biểu đồ (bảng bên dưới) |
| `imgname` | Tên ảnh, không có đuôi |
| `img` | Đường dẫn ảnh dạng `./<chart_type>/png/<imgname>.png`, **cần nối thêm tiền tố `ChartX_png/`** để ra đường dẫn thật |
| `topic`, `title` | Chủ đề và tiêu đề biểu đồ |
| `csv` | Bảng dữ liệu gốc, các ô cách nhau bằng `	` và dòng bằng `
` (dạng chuỗi ký tự) |
| `description` | Cặp `input`/`output`: mô tả biểu đồ |
| `redrawing` | Cặp `input`/`output`: mã Python vẽ lại biểu đồ |
| `QA` | Cặp `input` (câu hỏi) / `output` (đáp án, dạng chuỗi có thể kèm đơn vị như `$800`, `45%`, `10 million`) |
| `summarization` | Chỉ có ở 2 mẫu (không dùng cho QA) |

Dự án chỉ cần `QA.input` làm câu hỏi và `QA.output` làm đáp án, cộng với ảnh. Đáp án có thể là số kèm đơn vị hoặc văn bản (ví dụ `Thermal`, `User Engagement`), nên bước chuẩn hóa trong `src/evaluation/normalizer.py` phải xử lý cả hai.

**18 loại biểu đồ** (`chart_type`, thư mục ảnh trùng tên):

| Số mẫu | Loại |
|---|---|
| 100 | `bar_chart`, `bar_chart_num`, `line_chart`, `line_chart_num`, `pie_chart` |
| 52 | `heatmap` |
| 50 | `3D-Bar`, `area_chart`, `box`, `bubble`, `candlestick`, `funnel`, `histogram`, `multi-axes`, `radar`, `rings`, `rose`, `treemap` |

Hậu tố `_num` trong `bar_chart_num` và `line_chart_num` có thể là loại có in số lên biểu đồ (suy từ tên, chưa kiểm tra ảnh).
