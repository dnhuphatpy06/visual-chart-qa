"""Dựng tập hỏi–đáp biểu đồ tiếng Việt (cấu trúc ChartX) từ thư mục PDF kiểu ViChart, dùng nhiều GPU.

Chỉ chạy trên GPU (Kaggle 2×T4), không chạy model trên máy local. Mỗi GPU một tiến trình (spawn), mỗi tiến trình nạp
riêng DocLayout-YOLO (bước cắt figure) rồi Qwen2.5-VL (bước phân loại + đặt câu hỏi); việc được chia vòng tròn theo GPU.
Chạy lại cùng lệnh sẽ tiếp tục từ chỗ dừng (bỏ qua figure đã có trong qa_gpu*.jsonl).

Ví dụ:
    python scripts/build_vichart_qa.py --input-root /kaggle/input/vichart --out-dir /kaggle/working/ViChartX
    python scripts/build_vichart_qa.py --assemble-only      # chỉ gom lại kết quả đã có
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.vichart_qa_builder import (  # noqa: E402
    assemble_chartx,
    collect_figures,
    detect_worker,
    discover_docs,
    find_input_root,
    load_done_keys,
    qa_worker,
)


def shard(seq: list, n: int) -> list[list]:
    """Chia vòng tròn để các GPU nhận khối lượng gần bằng nhau."""
    return [seq[i::n] for i in range(n)]


def run_parallel(target, jobs: list[tuple]) -> None:
    ctx = mp.get_context("spawn")  # CUDA không dùng được sau fork
    procs = [ctx.Process(target=target, args=args) for args in jobs if args[1]]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
    bad = [p.exitcode for p in procs if p.exitcode]
    if bad:
        raise SystemExit(f"Có tiến trình con thoát lỗi (exit code {bad}). Xem log ở trên.")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input-root", default=None, help="Thư mục chứa PDF (kiểu ViChart). Mặc định tự dò trong /kaggle/input.")
    ap.add_argument("--out-dir", default="/kaggle/working/ViChartX", help="Thư mục kết quả kiểu ChartX.")
    ap.add_argument("--work-dir", default="/kaggle/working/vichart_work", help="Thư mục trung gian (PDF sao chép, figure mới cắt, jsonl).")
    ap.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct")
    ap.add_argument("--no-4bit", action="store_true", help="Không lượng tử hóa 4-bit (T4 16GB nên giữ 4-bit).")
    ap.add_argument("--gpus", type=int, default=0, help="Số GPU dùng; 0 = tất cả GPU thấy được.")
    ap.add_argument("--n-questions", type=int, default=2, help="Số câu hỏi tối đa cho mỗi ý định trên mỗi biểu đồ.")
    ap.add_argument("--ctx-words", type=int, default=250, help="Số từ tối đa của đoạn văn trước/sau đưa vào prompt.")
    ap.add_argument("--max-image-side", type=int, default=1344, help="Cạnh dài tối đa của ảnh đưa vào MLLM (pixel).")
    ap.add_argument("--dpi", type=int, default=200)
    ap.add_argument("--min-side", type=int, default=150, help="Bỏ figure có cạnh ngắn hơn (pixel) khi cắt.")
    ap.add_argument("--limit-docs", type=int, default=0, help="Chỉ xử lý N PDF đầu (chạy thử).")
    ap.add_argument("--limit-figures", type=int, default=0, help="Chỉ xử lý N figure đầu (chạy thử).")
    ap.add_argument("--assemble-only", action="store_true", help="Bỏ qua cắt/hỏi đáp, chỉ gom kết quả hiện có.")
    a = ap.parse_args()

    work_dir, out_dir = Path(a.work_dir), Path(a.out_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    if not a.assemble_only:
        import torch

        n_gpu = torch.cuda.device_count()
        if n_gpu == 0:
            raise SystemExit("Không thấy GPU. Bật GPU T4 x2 trong Kaggle (Settings > Accelerator).")
        n_gpu = min(n_gpu, a.gpus) if a.gpus else n_gpu
        print(f"Dùng {n_gpu} GPU: {[torch.cuda.get_device_name(i) for i in range(n_gpu)]}", flush=True)
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

        input_root = find_input_root([a.input_root]) if a.input_root else find_input_root()
        docs = discover_docs(input_root)
        if a.limit_docs:
            docs = docs[: a.limit_docs]
        todo = [d for d in docs if not d["processed"] and not (work_dir / d["stem"] / "context.json").is_file()]
        print(f"Input: {input_root} | {len(docs)} PDF, {len(docs) - len(todo)} đã có figure, {len(todo)} cần cắt.", flush=True)

        # Bước 1: cắt figure cho PDF chưa xử lý, chia đều cho các GPU
        if todo:
            kwargs = {"dpi": a.dpi, "min_side": a.min_side}
            run_parallel(detect_worker, [(g, s, str(work_dir), f"cuda:{g}", kwargs) for g, s in enumerate(shard(todo, n_gpu))])

        # Bước 2: phân loại + đặt câu hỏi, chia đều figure chưa làm cho các GPU
        items = collect_figures(docs, work_dir, ctx_words=a.ctx_words)
        if a.limit_figures:
            items = items[: a.limit_figures]
        done = load_done_keys(work_dir)
        pending = [it for it in items if it["key"] not in done]
        print(f"{len(items)} figure, {len(items) - len(pending)} đã xong, {len(pending)} cần xử lý.", flush=True)
        if pending:
            options = {"n_questions": a.n_questions, "max_image_side": a.max_image_side}
            run_parallel(
                qa_worker,
                [(g, s, str(work_dir), f"cuda:{g}", a.model, not a.no_4bit, options) for g, s in enumerate(shard(pending, n_gpu))],
            )

    # Bước 3: gom kết quả
    report = assemble_chartx(work_dir, out_dir)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Đã ghi {out_dir}", flush=True)


if __name__ == "__main__":
    main()
