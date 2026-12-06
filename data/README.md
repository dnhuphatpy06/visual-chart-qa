# Hướng dẫn dữ liệu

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

```powershell
python scripts/prepare_vn_splits.py
```
