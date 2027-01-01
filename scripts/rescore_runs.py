"""Chấm lại các lần chạy ViChartX bằng bộ chấm hiện tại (`src/evaluation/vichartx.py`) và GHI LOG.

Với mỗi thư mục kết quả: sao lưu bản cũ (predictions.jsonl, eval.json, summary.md, report.html) vào
`<root>/_backup_before_rescore/<run>/` (chỉ lần đầu, không ghi đè), cập nhật `correct`/`answer_type` trong
predictions.jsonl và `evaluation` trong traces/, sinh lại eval.json/summary.md/report.html, rồi ghi
`<root>/rescore_log.md` (quy tắc chấm, trước/sau, theo ý định câu hỏi, so sánh các run, độ nhạy) và
`<root>/rescore_changes/<run>.csv` (từng mẫu đổi kết quả). Không gọi model.

Usage:
    python scripts/rescore_runs.py --root data/Result_ViChartX \
        --runs E1_zeroshot__qwen25_vl_7b_local E2_cot__qwen25_vl_7b_local
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_project_config
from src.evaluation import comparison, vichartx
from src.evaluation.metrics import _score_record
from src.experiments import finalize_run

BACKUP_FILES = ("predictions.jsonl", "eval.json", "summary.md", "report.html")
INTENT_ORDER = ("count", "extremum_rank", "lookup", "compare_diff", "proportion", "aggregate")


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _pct(flags) -> float:
    flags = list(flags)
    return round(100.0 * sum(flags) / len(flags), 2) if flags else 0.0


def _by(records, flags, key) -> dict:
    groups = defaultdict(list)
    for r, f in zip(records, flags):
        groups[key(r)].append(bool(f))
    return groups


def rescore_run(root: Path, name: str, tol: float, cfg: dict) -> dict:
    """Chấm lại một run; trả thống kê phục vụ log."""
    run = root / name
    pred_path = run / "predictions.jsonl"
    backup = root / "_backup_before_rescore" / name
    if not backup.exists():
        backup.mkdir(parents=True)
        for f in BACKUP_FILES:
            if (run / f).exists():
                shutil.copy2(run / f, backup / f)
    records = _read_jsonl(backup / "predictions.jsonl")  # luôn chấm từ bản gốc đã sao lưu
    old_eval = json.loads((backup / "eval.json").read_text(encoding="utf-8")) if (backup / "eval.json").exists() else {}
    old_flags = [bool(r.get("correct")) for r in records]

    scored = [_score_record(r, tol) for r in records]
    new_flags = [s[0] for s in scored]
    changes = []
    for r, (ok, atype), old in zip(records, scored, old_flags):
        if bool(ok) != old:
            changes.append({"sample_id": r["sample_id"], "intent": vichartx.question_intent(r["sample_id"]), "label": r["label"],
                            "prediction": r["prediction"], "old_correct": old, "new_correct": bool(ok), "answer_type": atype})
        r["correct"], r["answer_type"] = bool(ok), atype
    pred_path.write_text("".join(json.dumps(r, ensure_ascii=False, default=str) + "\n" for r in records), encoding="utf-8")

    n_traces = 0
    by_id = {r["sample_id"]: r for r in records}
    for tp in (run / "traces").glob("*.json") if (run / "traces").exists() else []:
        trace = json.loads(tp.read_text(encoding="utf-8"))
        rec = by_id.get(trace.get("sample_id"))
        if rec is None:
            continue
        trace["evaluation"] = {"label": rec["label"], "prediction": rec["prediction"], "correct": rec["correct"], "answer_type": rec["answer_type"]}
        tp.write_text(json.dumps(trace, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
        n_traces += 1
    finalize_run(run, cfg)

    changes_dir = root / "rescore_changes"
    changes_dir.mkdir(exist_ok=True)
    with (changes_dir / f"{Path(name).name}.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["sample_id", "intent", "label", "prediction", "old_correct", "new_correct", "answer_type"])
        w.writeheader()
        w.writerows(sorted(changes, key=lambda c: (c["intent"] or "", c["new_correct"], c["sample_id"])))

    # Độ nhạy: dự đoán "1.250"/"1,234" chỉ đọc theo kiểu Việt (không thử cách đọc còn lại)
    orig = vichartx._readings
    vichartx._readings = lambda token, strict: orig(token, True)
    try:
        strict_flags = [_score_record(r, tol)[0] for r in records]
    finally:
        vichartx._readings = orig

    text_wrong = [r for r, (ok, at) in zip(records, scored) if not ok and at == "text"]
    contained = sum(1 for r in text_wrong if vichartx._canon(r["label"]) and vichartx._canon(r["label"]) in vichartx._canon(r["prediction"]))
    return {
        "name": name, "records": records, "n": len(records), "old_flags": old_flags, "new_flags": new_flags,
        "old_eval_acc": old_eval.get("overall_accuracy"), "changes": changes, "n_traces": n_traces,
        "strict_acc": _pct(strict_flags), "text_wrong": len(text_wrong), "contained": contained,
    }


def build_log(results: list[dict], tol: float) -> str:
    """Nội dung rescore_log.md."""
    L = [f"# Log chấm lại ViChartX — {datetime.now():%Y-%m-%d %H:%M}", "",
         "Bộ chấm: `src/evaluation/vichartx.py` (gọi qua `scripts/rescore_runs.py`). Không gọi model.", "",
         "## Quy tắc chấm", "",
         "Ý định câu hỏi lấy từ hậu tố `sample_id` (`..._count`, `..._extremum_rank`, `..._lookup`, `..._compare_diff`, `..._proportion`, `..._aggregate`).", "",
         "| Ý định | Cách chấm |", "|---|---|",
         "| `count`, `extremum_rank` | **Chính xác**. Nhãn số: bằng nhau tuyệt đối sau khi quy đổi đơn vị. Nhãn chữ/năm/kỳ/ngày: khớp chuỗi (không phân biệt hoa-thường, dấu tiếng Việt, dấu câu, khoảng trắng). Năm lệch dù 0,05% vẫn sai. |",
         f"| `lookup`, `compare_diff`, `proportion`, `aggregate` | Sai số tương đối ≤ **{tol:.0%}** so với đáp án (đúng dấu). Nhãn chữ (vd tên đối tượng) vẫn khớp chính xác. |", "",
         "Quy đổi đơn vị trước khi so:", "",
         "- Thang đo: nghìn tỷ = 1e12, tỷ = 1e9, triệu = 1e6, nghìn = 1e3, `k`/`m`/`b`.",
         "- `%` ≡ `điểm %` ≡ `điểm phần trăm`; `lần` ≡ `x`; `VND` ≡ `đồng`; `USD` ≡ `USD/ngày` (bỏ mẫu số).",
         "- Phần trăm ↔ tỉ lệ (0,449 ≡ 44,9%) chỉ áp cho câu hỏi giá trị, không áp cho `count`/`extremum_rank`.",
         "- Khác loại (VND vs USD, % vs kg, `5 tỷ đồng` vs `5 cửa hàng`) → sai. Đơn vị lạ (`thí sinh`, `năm`, `nước`) bị bỏ qua; dự đoán không ghi đơn vị thì so thẳng số.",
         "- Dự đoán là cả câu: lấy số cuối cùng. Dấu phân cách: nhãn theo kiểu Việt (`21.312` = 21312, `4,957` = 4,957); dự đoán mơ hồ (`1.250`) thử cả hai cách đọc.",
         "- Nhãn chữ chấp nhận thêm: bỏ số thứ tự đầu (`3. Cơ sở hạ tầng`), `Th3` ≡ `Tháng 3`, `Q1 2024` ≡ `Q1 24`, chú thích trong ngoặc (`Đông Đông Nam (ESE)` ≡ `ESE`).", "",
         "Đã sửa so với bộ chấm cũ: (1) nhãn năm bị coi là số nên `1991` ≈ `2002` (lệch <5%) vẫn tính đúng; (2) `5%` bị tính sai với nhãn `5 điểm %`; "
         "(3) đáp án có chữ đi kèm (`2 năm`, `3 nước`) bị tính sai cho nhãn `2`, `3`; (4) câu đếm/xếp hạng được cho sai số 5%; "
         "(5) số kiểu `8,160` (dấu phẩy hàng nghìn) bị đọc thành 8,16 so với nhãn `8.160 tỷ đồng`.", ""]

    L += ["## Kết quả từng run", "", "| Run | n | Trước (cột `correct` cũ) | `eval.json` cũ | **Sau (bộ chấm mới)** | Đổi ✓→✗ | Đổi ✗→✓ | Độ nhạy: chỉ đọc số kiểu Việt |", "|---|---|---|---|---|---|---|---|"]
    for r in results:
        up = sum(1 for c in r["changes"] if c["new_correct"])
        L.append(f"| {r['name']} | {r['n']} | {_pct(r['old_flags'])}% | {r['old_eval_acc']}% | **{_pct(r['new_flags'])}%** | {len(r['changes']) - up} | {up} | {r['strict_acc']}% |")
    L += ["", "Ghi chú: `eval.json` cũ của các run được chấm bằng các phiên bản bộ chấm khác nhau nên không so sánh trực tiếp được; cột \"Sau\" dùng một bộ chấm duy nhất cho mọi run.", ""]

    L += ["## Theo ý định câu hỏi (accuracy %, trước → sau)", "", "| Ý định | n | " + " | ".join(r["name"].split("__")[0] for r in results) + " |", "|---|---|" + "---|" * len(results)]
    ref = results[0]
    ref_groups = _by(ref["records"], ref["new_flags"], lambda x: vichartx.question_intent(x["sample_id"]))
    for it in INTENT_ORDER:
        cells = []
        for r in results:
            old = _by(r["records"], r["old_flags"], lambda x: vichartx.question_intent(x["sample_id"]))[it]
            new = _by(r["records"], r["new_flags"], lambda x: vichartx.question_intent(x["sample_id"]))[it]
            cells.append(f"{_pct(old)} → **{_pct(new)}**")
        L.append(f"| {it}{' (chính xác)' if it in vichartx.EXACT_INTENTS else ''} | {len(ref_groups[it])} | " + " | ".join(cells) + " |")
    L += ["", "## Theo có/không chú thích số liệu (sau khi chấm lại)", "", "| | n | " + " | ".join(r["name"].split("__")[0] for r in results) + " |", "|---|---|" + "---|" * len(results)]
    for annotated in (True, False):
        cells = [str(_pct(_by(r["records"], r["new_flags"], lambda x: bool(x.get("is_annotated")))[annotated])) for r in results]
        n = len(_by(ref["records"], ref["new_flags"], lambda x: bool(x.get("is_annotated")))[annotated])
        L.append(f"| {'có chú thích' if annotated else 'không chú thích'} | {n} | " + " | ".join(cells) + " |")

    if len(results) >= 2:
        a, b = results[0], results[1]
        ids_b = {r["sample_id"]: f for r, f in zip(b["records"], b["new_flags"])}
        pairs = [(f, ids_b[r["sample_id"]]) for r, f in zip(a["records"], a["new_flags"]) if r["sample_id"] in ids_b]
        fa, fb = [p[0] for p in pairs], [p[1] for p in pairs]
        mc = comparison.mcnemar_exact(fa, fb)
        L += ["", f"## So sánh cặp: {a['name'].split('__')[0]} vs {b['name'].split('__')[0]} (sau khi chấm lại)", "",
              f"- n chung = {len(pairs)}; {a['name'].split('__')[0]} = {_pct(fa)}% (CI95 {comparison.bootstrap_ci(fa)}), "
              f"{b['name'].split('__')[0]} = {_pct(fb)}% (CI95 {comparison.bootstrap_ci(fb)}); chênh = {round(_pct(fb) - _pct(fa), 2):+} điểm.",
              f"- McNemar chính xác: chỉ {a['name'].split('__')[0]} đúng = {mc['b10']}, chỉ {b['name'].split('__')[0]} đúng = {mc['b01']}, p = {mc['p_value']}."]

    L += ["", "## Lưu ý còn lại", ""]
    for r in results:
        L.append(f"- {r['name']}: {r['text_wrong']} đáp án nhãn chữ bị chấm sai, trong đó {r['contained']} câu có nhãn nằm trong câu trả lời dài "
                 "(vd \"RoBERTa đạt điểm cao hơn…\") nhưng vẫn tính sai vì yêu cầu khớp chính xác. Cột \"độ nhạy\" cho thấy mức phụ thuộc vào việc thử cả hai cách đọc dấu `.`/`,` của dự đoán.")
    L += ["- Không quy đổi giữa ngôn ngữ (vd `Hoa Kỳ` vs `United States`) nên các cặp này vẫn bị tính sai.",
          "- Chi tiết từng mẫu đổi kết quả: `rescore_changes/<run>.csv`. Bản gốc trước khi chấm lại: `_backup_before_rescore/<run>/`.",
          "- Trace trong `traces/<id>.json` chỉ được cập nhật trường `evaluation`.", ""]
    return "\n".join(L)


def main() -> None:
    """Điểm vào dòng lệnh."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description="Chấm lại các run ViChartX và ghi log.")
    p.add_argument("--root", required=True, help="Thư mục chứa các run.")
    p.add_argument("--runs", nargs="+", required=True, help="Tên thư mục run.")
    p.add_argument("--tolerance", type=float, default=0.05)
    args = p.parse_args()
    root = Path(args.root).resolve()
    if os.name == "nt":  # đường dẫn trace/sao lưu của run lồng nhau vượt 260 ký tự: dùng tiền tố đường dẫn dài
        root = Path("\\\\?\\" + str(root))
    cfg = load_project_config()
    results = [rescore_run(root, name, args.tolerance, cfg) for name in args.runs]
    (root / "rescore_log.md").write_text(build_log(results, args.tolerance), encoding="utf-8")
    print((root / "rescore_log.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
