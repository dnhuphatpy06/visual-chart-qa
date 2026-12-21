"""Dựng tập hỏi–đáp biểu đồ tiếng Việt từ các PDF báo cáo, đầu ra cùng cấu trúc ChartX (không có ChartX_png.zip).

Luồng (mỗi bước chia đều cho tất cả GPU, mỗi GPU một tiến trình riêng):

1. Cắt figure: PDF nào chưa có ``<stem>/context.json`` thì chạy ``process_pdf`` (DocLayout-YOLO) vào thư mục làm việc.
2. Với mỗi figure: phân loại ảnh có phải biểu đồ không và thuộc loại nào (``chart_type_prompt``); nếu là một trong
   15 loại biểu đồ thì đặt câu hỏi cho từng trong 6 ý định (``question_gen_prompt``), mỗi ý định một prompt.
   Kết quả ghi từng dòng vào ``qa_gpu<i>.jsonl`` nên chạy lại sẽ bỏ qua figure đã xong (Kaggle có thể ngắt phiên).
3. Gom thành thư mục kiểu ChartX::

       <out_dir>/ChartX_annotation_test.json       mỗi phần tử = một cặp hỏi–đáp (ảnh có thể lặp nhiều phần tử)
       <out_dir>/ChartX_png/<chart_type>/png/<imgname>.png
       <out_dir>/build_report.json                 thống kê và lý do loại ảnh

Module này không import torch/transformers ở mức module để kiểm thử được offline bằng MLLM giả.
"""

from __future__ import annotations

import json
import re
import shutil
import time
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, Callable

from PIL import Image

from src.mllm.base import MultimodalMessage
from src.prompts.chart_type_prompt import (
    CHART_TYPE_PROMPT,
    CHART_TYPE_USER_PROMPT,
    CHART_TYPES,
    parse_chart_type_response,
)
from src.prompts.question_gen_prompt import (
    QUESTION_INTENTS,
    build_question_gen_prompt,
    parse_question_gen_response,
)

ANNOTATION_NAME = "ChartX_annotation_test.json"
IMAGE_ROOT_NAME = "ChartX_png"
QA_FILE_TEMPLATE = "qa_gpu{gpu}.jsonl"


# --------------------------------------------------------------------------- #
# Tiện ích nhỏ
# --------------------------------------------------------------------------- #
def slugify(text: str) -> str:
    """Tên an toàn ASCII cho file/thư mục (bỏ dấu tiếng Việt)."""
    text = text.replace("đ", "d").replace("Đ", "D")
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    text = re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_")
    return text[:60] or "doc"


def trim_words(text: str, max_words: int, keep_end: bool) -> str:
    """Giữ tối đa ``max_words`` từ: ``keep_end`` giữ phần cuối (đoạn liền trước figure), ngược lại giữ phần đầu."""
    words = (text or "").split()
    if len(words) <= max_words:
        return " ".join(words)
    return " ".join(words[-max_words:] if keep_end else words[:max_words])


def resize_for_vlm(image: Image.Image, max_side: int) -> Image.Image:
    """Thu nhỏ ảnh để giới hạn số token thị giác (và bộ nhớ T4); không phóng to."""
    image = image.convert("RGB")
    longest = max(image.size)
    if longest <= max_side:
        return image
    scale = max_side / longest
    return image.resize((max(1, round(image.width * scale)), max(1, round(image.height * scale))), Image.LANCZOS)


# --------------------------------------------------------------------------- #
# Bước 1: tìm tài liệu và cắt figure
# --------------------------------------------------------------------------- #
def find_input_root(candidates: list[str | Path] | None = None, search_in: str | Path = "/kaggle/input") -> Path:
    """Tìm thư mục chứa các PDF (cấu trúc ViChart: ``<tên>.pdf`` cạnh thư mục ``<tên>/``)."""
    for c in candidates or []:
        if c and Path(c).is_dir():
            return Path(c)
    base = Path(search_in)
    if base.is_dir():
        best: tuple[int, Path] | None = None
        for d in [base, *[p for p in base.rglob("*") if p.is_dir() and len(p.relative_to(base).parts) <= 3]]:
            n = len(list(d.glob("*.pdf")))
            if n and (best is None or n > best[0]):
                best = (n, d)
        if best:
            return best[1]
    raise FileNotFoundError("Không tìm thấy thư mục chứa PDF. Đặt INPUT_ROOT trỏ tới thư mục kiểu ViChart.")


def discover_docs(input_root: str | Path) -> list[dict]:
    """Liệt kê PDF trong ``input_root``; ``processed`` = đã có context.json và figures/ cạnh PDF."""
    root = Path(input_root)
    docs = []
    for pdf in sorted(root.glob("*.pdf"), key=lambda p: p.name.lower()):
        d = root / pdf.stem
        processed = (d / "context.json").is_file() and (d / "figures").is_dir()
        docs.append({"stem": pdf.stem, "pdf": str(pdf), "dir": str(d), "processed": processed})
    return docs


def detect_worker(gpu: int, docs: list[dict], work_dir: str | Path, device: str, kwargs: dict[str, Any]) -> None:
    """Cắt figure cho các PDF được giao (chạy trong tiến trình gắn với một GPU). PDF được sao vào ``work_dir``
    vì thư mục input trên Kaggle là chỉ đọc."""
    from src.data.pdf_layout import DocLayoutDetector
    from src.data.pdf_pipeline import process_pdf

    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    detector = DocLayoutDetector(None, device=device, conf=kwargs.get("conf", 0.25)) if docs else None
    for doc in docs:
        dst = work_dir / Path(doc["pdf"]).name
        if not dst.exists():
            shutil.copy2(doc["pdf"], dst)
        t0 = time.time()
        try:
            process_pdf(dst, device=device, detector=detector, **{k: v for k, v in kwargs.items() if k != "conf"})
            print(f"[gpu{gpu}] cắt figure xong {doc['stem']} sau {time.time() - t0:.0f}s", flush=True)
        except Exception as exc:  # một PDF hỏng không làm dừng cả lô
            print(f"[gpu{gpu}] LỖI khi cắt {doc['stem']}: {exc!r}", flush=True)


def resolve_doc_dir(doc: dict, work_dir: str | Path) -> Path | None:
    """Thư mục kết quả (có context.json) của một tài liệu: ở input nếu đã có, ngược lại ở work_dir."""
    if doc["processed"]:
        return Path(doc["dir"])
    d = Path(work_dir) / doc["stem"]
    return d if (d / "context.json").is_file() else None


def collect_figures(docs: list[dict], work_dir: str | Path, ctx_words: int = 250) -> list[dict]:
    """Gom mọi figure từ context.json của các tài liệu thành danh sách việc cần làm, thứ tự ổn định."""
    items: list[dict] = []
    for doc in docs:
        d = resolve_doc_dir(doc, work_dir)
        if d is None:
            continue
        for e in json.loads((d / "context.json").read_text(encoding="utf-8")):
            fig_path = d / e["figure"]
            if not fig_path.is_file():
                continue
            items.append(
                {
                    "key": f"{doc['stem']}/{Path(e['figure']).name}",
                    "doc": doc["stem"],
                    "pdf": doc["pdf"],
                    "page": e.get("page"),
                    "index": e.get("index"),
                    "figure_path": str(fig_path),
                    "caption": e.get("caption", ""),
                    "context_before": trim_words(e.get("context_before", ""), ctx_words, keep_end=True),
                    "context_after": trim_words(e.get("context_after", ""), ctx_words, keep_end=False),
                }
            )
    return items


# --------------------------------------------------------------------------- #
# Bước 2: phân loại + sinh câu hỏi cho một figure
# --------------------------------------------------------------------------- #
def _ask(mllm, prompt: str, image: Image.Image, max_tokens: int) -> str:
    msg = MultimodalMessage(role="user", text=prompt, images=[image])
    return mllm.generate([msg], temperature=0.0, max_tokens=max_tokens)


def process_figure(
    mllm,
    item: dict,
    *,
    n_questions: int = 2,
    max_image_side: int = 1344,
    classify_tokens: int = 200,
    qa_tokens: int = 1100,
) -> dict:
    """Phân loại một figure và (nếu là biểu đồ thuộc 15 loại) đặt câu hỏi cho đủ 6 ý định.

    Trả về bản ghi JSON-serializable. Lỗi ở một ý định không làm mất các ý định khác; lỗi được ghi vào ``errors``.
    """
    rec: dict[str, Any] = {k: item[k] for k in ("key", "doc", "pdf", "page", "index", "figure_path", "caption")}
    image = resize_for_vlm(Image.open(item["figure_path"]), max_image_side)
    cls = parse_chart_type_response(_ask(mllm, CHART_TYPE_PROMPT + "\n" + CHART_TYPE_USER_PROMPT, image, classify_tokens))
    rec.update({k: cls[k] for k in ("chart_type", "is_chart", "non_chart_kind", "reason")})
    rec["qa"], rec["errors"] = [], []
    if cls["chart_type"] not in CHART_TYPES:
        return rec
    for intent in QUESTION_INTENTS:
        prompt = build_question_gen_prompt(
            intent,
            caption=item["caption"],
            context_before=item["context_before"],
            context_after=item["context_after"],
            chart_type=cls["chart_type"],
            n_questions=n_questions,
        )
        try:
            rec["qa"].extend(parse_question_gen_response(_ask(mllm, prompt, image, qa_tokens), intent))
        except Exception as exc:
            rec["errors"].append(f"{intent}: {exc!r}")
    return rec


def load_done_keys(out_work_dir: str | Path) -> set[str]:
    """Các figure đã xử lý xong (mọi shard jsonl); bản ghi có lỗi toàn phần được thử lại ở lần chạy sau."""
    done = set()
    for p in Path(out_work_dir).glob("qa_gpu*.jsonl"):
        for line in p.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "fatal" not in r:
                done.add(r["key"])
    return done


def qa_worker(
    gpu: int,
    items: list[dict],
    work_dir: str | Path,
    device: str,
    model_name: str,
    load_in_4bit: bool,
    options: dict[str, Any],
    mllm_factory: Callable[..., Any] | None = None,
) -> None:
    """Nạp MLLM trên một GPU và xử lý lần lượt các figure được giao, ghi từng dòng vào ``qa_gpu<gpu>.jsonl``."""
    if mllm_factory is None:
        from src.mllm.local_vlm import LocalHFVLMClient

        def mllm_factory(**kw):  # noqa: E306
            return LocalHFVLMClient(family="qwen2_5_vl", temperature=0.0, max_tokens=1100, **kw)

    out = Path(work_dir) / QA_FILE_TEMPLATE.format(gpu=gpu)
    mllm = mllm_factory(model_name=model_name, device=device, load_in_4bit=load_in_4bit)
    t_start = time.time()
    with out.open("a", encoding="utf-8") as f:
        for i, item in enumerate(items, start=1):
            t0 = time.time()
            try:
                rec = process_figure(mllm, item, **options)
            except Exception as exc:  # gồm cả CUDA OOM: ghi nhận rồi đi tiếp, lần chạy sau sẽ thử lại
                rec = {"key": item["key"], "fatal": repr(exc)}
                try:
                    import torch

                    torch.cuda.empty_cache()
                except Exception:
                    pass
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            label = rec.get("chart_type", rec.get("fatal", "?"))
            print(
                f"[gpu{gpu}] {i}/{len(items)} {item['key']} -> {label}, {len(rec.get('qa', []))} câu, "
                f"{time.time() - t0:.0f}s (tổng {time.time() - t_start:.0f}s)",
                flush=True,
            )


# --------------------------------------------------------------------------- #
# Bước 3: gom thành cấu trúc ChartX
# --------------------------------------------------------------------------- #
def read_records(work_dir: str | Path) -> dict[str, dict]:
    """Đọc mọi shard; với cùng một ``key`` lấy bản ghi hợp lệ cuối cùng."""
    recs: dict[str, dict] = {}
    for p in sorted(Path(work_dir).glob("qa_gpu*.jsonl")):
        for line in p.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "fatal" in r and r["key"] in recs:
                continue
            recs[r["key"]] = r
    return recs


def assemble_chartx(work_dir: str | Path, out_dir: str | Path) -> dict:
    """Ghi ``ChartX_annotation_test.json`` + ``ChartX_png/<chart_type>/png/*.png`` + ``build_report.json``."""
    out_dir = Path(out_dir)
    img_root = out_dir / IMAGE_ROOT_NAME
    out_dir.mkdir(parents=True, exist_ok=True)
    recs = read_records(work_dir)
    annotations: list[dict] = []
    skipped: Counter = Counter()
    by_type: Counter = Counter()
    by_intent: Counter = Counter()
    by_kind: Counter = Counter()
    used_names: set[str] = set()
    for key in sorted(recs):
        r = recs[key]
        if "fatal" in r:
            skipped["lỗi khi xử lý"] += 1
            continue
        if r.get("chart_type") == "not_chart":
            skipped[f"không phải biểu đồ: {r.get('non_chart_kind') or 'other'}"] += 1
            continue
        if r.get("chart_type") == "other_chart":
            skipped["biểu đồ ngoài 15 loại (other_chart)"] += 1
            continue
        if r.get("chart_type") not in CHART_TYPES:
            skipped["phân loại thất bại (unknown)"] += 1
            continue
        qa = r.get("qa", [])
        if not qa:
            skipped["biểu đồ nhưng không sinh được câu hỏi hợp lệ"] += 1
            continue
        ctype = r["chart_type"]
        imgname = f"{slugify(r['doc'])}_{Path(r['figure_path']).stem}"
        if imgname in used_names:  # hai PDF có tên rút gọn trùng nhau
            imgname = f"{imgname}_{len(used_names)}"
        used_names.add(imgname)
        dst = img_root / ctype / "png" / f"{imgname}.png"
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(r["figure_path"], dst)
        seen_q: set[str] = set()
        n = 0
        for q in qa:
            norm = re.sub(r"\s+", " ", q["question"]).strip().lower()
            if norm in seen_q:
                continue
            seen_q.add(norm)
            n += 1
            annotations.append(
                {
                    "chart_type": ctype,
                    "imgname": imgname,
                    "img": f"./{ctype}/png/{imgname}.png",
                    "topic": r["doc"],
                    "title": r.get("caption", ""),
                    "csv": "",
                    "QA": {"input": q["question"], "output": q["answer"]},
                    "sample_id": f"{imgname}__{q['intent']}_{n}",
                    "intent": q["intent"],
                    "answer_kind": q["answer_kind"],
                    "steps": q["steps"],
                    "evidence": q["evidence"],
                    "calculation": q["calculation"],
                    "source": {"pdf": Path(r["pdf"]).name, "page": r.get("page"), "index": r.get("index")},
                }
            )
            by_intent[q["intent"]] += 1
            by_kind[q["answer_kind"]] += 1
        by_type[ctype] += 1
    (out_dir / ANNOTATION_NAME).write_text(json.dumps(annotations, ensure_ascii=False, indent=2), encoding="utf-8")
    report = {
        "figures_processed": len(recs),
        "charts_kept": sum(by_type.values()),
        "qa_pairs": len(annotations),
        "charts_by_type": dict(by_type.most_common()),
        "qa_by_intent": dict(by_intent),
        "qa_by_answer_kind": dict(by_kind),
        "skipped": dict(skipped.most_common()),
    }
    (out_dir / "build_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report
