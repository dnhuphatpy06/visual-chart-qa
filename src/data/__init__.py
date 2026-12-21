"""Tầng dữ liệu: kiểu mẫu chung, trình nạp ChartX-format, chọn tập con, dò dataset trên Kaggle, chuyển đổi dataset.

| File                  | Vai trò                                                                 |
|-----------------------|--------------------------------------------------------------------------|
| chartqa_vn.py         | `ChartQASample` (manifest chung) + loader ChartQA-VN                     |
| chartx.py             | Loader ChartX-format (ChartX, ViChart, ChartBench sau chuyển đổi)        |
| sampling.py           | Chọn tập con phân tầng, đọc/ghi manifest                                 |
| dataset_layout.py     | Dò dataset ChartX-format trong /kaggle/input                             |
| converters.py         | ViChart / ChartBench NQA -> ChartX-format                                |
| unannotated_builder.py| Lấy mẫu ChartQA-VN, vẽ lại biểu đồ không in số từ CSV                    |

Usage:
    from src.data import load_chartx, select_subset, save_manifest, load_manifest, discover_datasets
"""

from src.data.chartqa_vn import ChartQASample, check_translation_noise, detect_chart_source, load_chartqa_vn_split
from src.data.chartx import check_chartx_noise, detect_language, load_chartx
from src.data.dataset_layout import DatasetLayout, discover_datasets, pick_dataset
from src.data.sampling import load_manifest, save_manifest, select_subset
from src.data.unannotated_builder import render_unannotated_from_csv, stratified_sample

__all__ = [
    "ChartQASample",
    "DatasetLayout",
    "check_chartx_noise",
    "check_translation_noise",
    "detect_chart_source",
    "detect_language",
    "discover_datasets",
    "load_chartqa_vn_split",
    "load_chartx",
    "load_manifest",
    "pick_dataset",
    "render_unannotated_from_csv",
    "save_manifest",
    "select_subset",
    "stratified_sample",
]
