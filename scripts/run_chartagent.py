"""Chạy hệ thống ChartAgent tiếng Việt (Smart Routing + ReAct + Tools + Fallback) trên manifest JSON."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from PIL import Image
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.agent import ChartAgent
from src.config import load_project_config, resolve_path
from src.mllm import build_mllm
from src.tools import configure_vision_models


def main() -> None:
    parser = argparse.ArgumentParser(description="Chạy ChartAgent tiếng Việt trên manifest JSON.")
    parser.add_argument("--manifest", required=True, help="Đường dẫn file manifest JSON.")
    parser.add_argument("--model", default="", help="Ghi đè preset Base MLLM trong configs/models.yaml.")
    parser.add_argument("--no-routing", action="store_true", help="Tắt Smart Routing để ép chạy ReAct mọi mẫu.")
    parser.add_argument("--limit", type=int, default=0, help="Giới hạn số mẫu chạy thử (0 = chạy hết).")
    parser.add_argument("--output", default="", help="File JSONL lưu dự đoán và trajectory.")
    args = parser.parse_args()

    cfg = load_project_config()
    agent_cfg = cfg["agent"]
    tools_cfg = cfg["tools"]

    configure_vision_models(
        device=tools_cfg["device"],
        sam_checkpoint=resolve_path(cfg["paths"]["sam_checkpoint"]),
        sam_model_type=tools_cfg["sam_model_type"],
        tesseract_lang=tools_cfg["tesseract_lang"],
        easyocr_langs=tools_cfg["easyocr_langs"],
    )

    model_key = args.model or agent_cfg["reasoning_model"]
    reasoning_mllm = build_mllm(model_key, cfg)
    orch_key = args.model or agent_cfg["orchestrator_model"]
    orchestrator_mllm = reasoning_mllm if orch_key == model_key else build_mllm(orch_key, cfg)

    agent = ChartAgent(
        reasoning_mllm=reasoning_mllm,
        orchestrator_mllm=orchestrator_mllm,
        max_steps=agent_cfg["max_steps"],
        enable_smart_routing=not args.no_routing and agent_cfg["enable_smart_routing"],
        enable_fallback=agent_cfg["enable_fallback"],
        use_few_shot_icl=agent_cfg["use_few_shot_icl"],
    )

    samples = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    if args.limit > 0:
        samples = samples[: args.limit]

    out_path = (
        Path(args.output)
        if args.output
        else resolve_path(cfg["project"]["output_dir"]) / f"chartagent_{model_key}.jsonl"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with open(out_path, "w", encoding="utf-8") as fout:
        for item in tqdm(samples, desc=f"ChartAgent[{model_key}]"):
            img = Image.open(item["image_path"]).convert("RGB")
            res = agent.run(chart_image=img, query=item["query"])
            record = {
                **item,
                "model": model_key,
                "route": res.route,
                "steps": res.steps,
                "latency_sec": res.latency_sec,
                "prediction": res.answer,
                "metadata": res.metadata,
                "trajectory": res.trajectory,
            }
            fout.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"Đã lưu kết quả ChartAgent tại: {out_path}")


if __name__ == "__main__":
    main()
