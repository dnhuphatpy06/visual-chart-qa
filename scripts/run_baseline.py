"""Chạy mô hình đối chứng Baseline (Zero-shot hoặc CoT tiếng Việt) trên một file manifest JSON."""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

from PIL import Image
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_project_config, resolve_path
from src.mllm import MultimodalMessage, build_mllm
from src.prompts import BASELINE_COT_VI, BASELINE_ZEROSHOT_VI


def extract_answer(text: str) -> str:
    m = re.search(r"ANSWER\s*:\s*(.+)", text, flags=re.IGNORECASE)
    return m.group(1).strip() if m else text.strip()


def main() -> None:
    parser = argparse.ArgumentParser(description="Chạy Baseline Zero-shot/CoT cho ChartQA tiếng Việt.")
    parser.add_argument("--manifest", required=True, help="Đường dẫn tới file JSON trong data/splits/.")
    parser.add_argument("--model", default="gemini_2_5_flash", help="Khóa preset trong configs/models.yaml.")
    parser.add_argument("--style", choices=["zeroshot", "cot"], default="cot")
    parser.add_argument("--limit", type=int, default=0, help="Giới hạn số mẫu chạy thử (0 = chạy hết).")
    parser.add_argument("--output", default="", help="File JSONL lưu kết quả dự đoán.")
    args = parser.parse_args()

    cfg = load_project_config()
    mllm = build_mllm(args.model, cfg)
    samples = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    if args.limit > 0:
        samples = samples[: args.limit]

    prompt_tpl = BASELINE_COT_VI if args.style == "cot" else BASELINE_ZEROSHOT_VI
    out_path = (
        Path(args.output)
        if args.output
        else resolve_path(cfg["project"]["output_dir"]) / f"baseline_{args.model}_{args.style}.jsonl"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with open(out_path, "w", encoding="utf-8") as fout:
        for item in tqdm(samples, desc=f"Baseline[{args.model}/{args.style}]"):
            img = Image.open(item["image_path"]).convert("RGB")
            t0 = time.perf_counter()
            raw_resp = mllm.generate(
                [MultimodalMessage(role="user", text=prompt_tpl.format(query=item["query"]), images=[img])]
            )
            record = {
                **item,
                "model": args.model,
                "route": f"baseline_{args.style}",
                "prediction": extract_answer(raw_resp),
                "raw_response": raw_resp,
                "latency_sec": round(time.perf_counter() - t0, 3),
            }
            fout.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"Đã lưu kết quả baseline tại: {out_path}")


if __name__ == "__main__":
    main()
