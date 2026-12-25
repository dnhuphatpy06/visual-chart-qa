"""Đánh giá bước P1 (metadata) trên ChartX: phân loại loại biểu đồ và đọc trục. Không gọi model.

Đọc `traces/*.json` của một lần chạy ChartAgent và so với nhãn suy ra từ dataset:

- Loại biểu đồ: tên thư mục ChartX; riêng `bar_chart*` suy từ code vẽ (`bottom=`/`stacked=True` -> cột chồng,
  `barh` -> thanh ngang), `histogram` suy từ hướng thanh (danh sách `HORIZONTAL_HISTOGRAMS`, gán bằng mắt).
- Trục giá trị: có đọc được mốc không, mốc có phải thang số tăng/giảm dần không.
- Trục hạng mục: mốc đọc được so với cột đầu của CSV.
- Độ đúng của mốc số: script KHÔNG biết mốc thật; chỉ tổng hợp từ file kiểm tra bằng mắt (nếu có)
  `<out>/tick_spotcheck.csv` (cột sample_id,verdict,note; verdict = exact | partial (mốc đọc được đều có thật
nhưng thiếu mốc) | wrong (có mốc không tồn tại trên trục)).

Usage:
    python scripts/evaluate_metadata.py --run-dir data/Result_ChartX/E6_chartagent__qwen25_vl_7b_local \
        --chartx-root data/ChartX/ChartX_png --out data/Result_ChartX/p1_eval
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.agent.metadata_check import _quality  # noqa: E402
from src.prompts.chart_types import canonicalize_chart_type, chart_family  # noqa: E402

# Ảnh thư mục histogram vẽ thanh NGANG (xem bằng mắt cả 48 ảnh đã chạy; seaborn ngang không lộ ra trong code)
HORIZONTAL_HISTOGRAMS = {
    "113", "130", "143", "146", "16", "232", "236", "240", "241",
    "242", "31", "41", "42", "53", "58", "66", "96",
}
XY_TYPES = {"bar_vertical", "bar_horizontal", "bar_stacked", "bar_3d", "line", "area", "box",
            "candlestick", "scatter", "bubble", "combination"}
# Trục hạng mục đối chiếu được với cột đầu CSV
CATEGORY_TYPES = {"bar_vertical", "bar_horizontal", "bar_stacked", "bar_3d", "line", "area", "combination"}


def gold_type(source: str, stem: str, code: str) -> str:
    """Loại biểu đồ đúng theo dataset (khóa chuẩn của `chart_types`)."""
    if source.startswith("bar_chart"):
        if re.search(r"\.barh\(|kind\s*=\s*['\"]barh", code):
            return "bar_horizontal"
        return "bar_stacked" if re.search(r"bottom\s*=|stacked\s*=\s*True", code) else "bar_vertical"
    if source == "histogram":
        return "bar_horizontal" if stem in HORIZONTAL_HISTOGRAMS else "bar_vertical"
    return canonicalize_chart_type(source)


def type_correct(gold: str, pred: str, source: str) -> tuple[bool, bool]:
    """(đúng khóa, đúng họ). Trong thư mục histogram, nhãn `histogram` tính như cột đứng."""
    if source == "histogram" and pred == "histogram" and gold == "bar_vertical":
        return True, True

    def family(kind: str) -> str:
        fam = chart_family(kind)
        return "bar" if fam == "histogram" else fam

    return gold == pred, family(gold) == family(pred)


def normalize_label(text: str) -> str:
    """Chuẩn hóa một nhãn hạng mục để so khớp."""
    return re.sub(r"\.0$", "", re.sub(r"\s+", " ", str(text)).strip().lower())


def read_categories(path: Path) -> list[str]:
    """Cột đầu (bỏ dòng tiêu đề) của CSV."""
    with path.open(encoding="utf-8", errors="ignore", newline="") as handle:
        rows = [r for r in csv.reader(handle) if r and r[0].strip()]
    return [normalize_label(r[0]) for r in rows[1:]]


def evaluate_sample(trace: dict, root: Path) -> dict:
    """Chấm một trace."""
    source, stem = trace["source"], Path(trace["image_path"].replace("\\", "/")).stem
    folder = root / source
    code_path = folder / "code" / f"{stem}.py"
    code = code_path.read_text(encoding="utf-8", errors="ignore") if code_path.exists() else ""
    stage = next((s for s in trace["stages"] if s["name"] == "metadata"), {})
    meta = stage.get("metadata", {})
    gold = gold_type(source, stem, code)
    pred = meta.get("chart_type_canonical", "other")
    exact, family = type_correct(gold, pred, source)
    row = {"sample_id": trace["sample_id"], "source": source, "gold_type": gold, "pred_type": pred,
           "type_exact": exact, "type_family": family, "parse_ok": bool(stage.get("parse_ok")),
           "x_ticks": meta.get("x_axis_tickers") or [], "y_ticks": meta.get("y_axis_tickers") or [],
           "right_ticks": meta.get("right_y_axis_tickers") or [],
           "radial_ticks": meta.get("radial_axis_tickers") or [],
           "value_axis": "", "category_axis": ""}

    if gold in XY_TYPES:
        if gold == "bar_horizontal":
            candidates = [row["x_ticks"]]
        elif gold in ("bar_3d", "combination"):  # trục z của 3D / trục thứ hai được model ghi ở bên phải
            candidates = [row["y_ticks"], row["right_ticks"]]
        else:
            candidates = [row["y_ticks"]]
        best = max(_quality(ticks, "en") for ticks in candidates)
        row["value_axis"] = ("missing", "not_numeric", "numeric")[best]

    csv_path = folder / "csv" / f"{stem}.csv"
    if gold in CATEGORY_TYPES and csv_path.exists():
        wanted = read_categories(csv_path)
        got = [normalize_label(t) for t in (row["y_ticks"] if gold == "bar_horizontal" else row["x_ticks"])]
        if wanted:
            if not got:
                row["category_axis"] = "missing"
            elif set(got) == set(wanted):
                row["category_axis"] = "exact"
            else:
                row["category_axis"] = "partial" if set(got) & set(wanted) else "no_match"
    return row


def pct(part: int, total: int) -> str:
    """Tỉ lệ dạng 'a/b (c%)'."""
    return f"{part}/{total} ({100 * part / total:.1f}%)" if total else "-"


def table(header: list[str], rows: list[list]) -> str:
    """Bảng markdown."""
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def build_report(rows: list[dict], spot: list[dict], run_dir: Path) -> str:
    """Báo cáo markdown."""
    n = len(rows)
    by_source: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_source[r["source"]].append(r)
    out = [f"# Đánh giá P1 trên ChartX: loại biểu đồ và đọc trục\n\nNguồn: `{run_dir.as_posix()}` — {n} ảnh, "
           f"{len(by_source)} thư mục, JSON phân tích được {pct(sum(r['parse_ok'] for r in rows), n)}."]

    out.append("## 1. Phân loại loại biểu đồ\n")
    macro = sum(sum(r["type_exact"] for r in g) / len(g) for g in by_source.values()) / len(by_source)
    out.append(f"- Đúng khóa: {pct(sum(r['type_exact'] for r in rows), n)}; trung bình theo thư mục {100 * macro:.1f}%")
    out.append(f"- Đúng họ: {pct(sum(r['type_family'] for r in rows), n)}\n")
    body = []
    for source in sorted(by_source):
        g = by_source[source]
        wrong = Counter(f"{r['gold_type']}→{r['pred_type']}" for r in g if not r["type_exact"]).most_common(2)
        body.append([source, len(g), pct(sum(r["type_exact"] for r in g), len(g)),
                     pct(sum(r["type_family"] for r in g), len(g)), ", ".join(f"{k} ×{v}" for k, v in wrong)])
    out.append(table(["Thư mục", "N", "Đúng khóa", "Đúng họ", "Nhầm nhiều nhất"], body))
    confusions = Counter((r["gold_type"], r["pred_type"]) for r in rows if not r["type_exact"]).most_common(10)
    out.append("\n**Nhầm lẫn lớn nhất (gộp theo nhãn gốc)**\n")
    out.append(table(["Nhãn gốc", "Model đoán", "Số ảnh"], [[a, b, c] for (a, b), c in confusions]))

    out.append("\n## 2. Đọc trục giá trị (biểu đồ có hệ trục)\n")
    out.append("`numeric` = có >= 2 mốc số tăng/giảm dần (tool mới nội suy được); đây là điều kiện CẦN, chưa phải đúng.\n")
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        if r["value_axis"]:
            groups[r["gold_type"]].append(r)
    everything = [r for g in groups.values() for r in g]
    body = [[name, len(g)] + [pct(sum(r["value_axis"] == k for r in g), len(g))
                              for k in ("numeric", "not_numeric", "missing")]
            for name, g in [*sorted(groups.items()), ("**Tổng**", everything)]]
    out.append(table(["Loại (nhãn gốc)", "N", "numeric", "không phải số", "bỏ trống"], body))

    out.append("\n## 3. Đọc trục hạng mục (so với cột đầu CSV)\n")
    groups = defaultdict(list)
    for r in rows:
        if r["category_axis"]:
            groups[r["gold_type"]].append(r)
    everything = [r for g in groups.values() for r in g]
    body = [[name, len(g)] + [pct(sum(r["category_axis"] == k for r in g), len(g))
                              for k in ("exact", "partial", "no_match", "missing")]
            for name, g in [*sorted(groups.items()), ("**Tổng**", everything)]]
    out.append(table(["Loại (nhãn gốc)", "N", "khớp đủ", "khớp một phần", "không khớp", "bỏ trống"], body))
    out.append("\nKhông khớp có thể do CSV xếp chuỗi dữ liệu ở hàng thay vì cột, nên đây là cận dưới.")

    out.append("\n## 4. Trục bán kính (radar, rose)\n")
    for name in ("radar", "rose"):
        g = by_source.get(name, [])
        out.append(f"- {name}: có mốc `radial_axis_tickers` ở {pct(sum(bool(r['radial_ticks']) for r in g), len(g))}")

    if spot:
        out.append("\n## 5. Kiểm tra bằng mắt độ đúng của mốc số\n")
        out.append(f"Mẫu ngẫu nhiên {len(spot)} ảnh trong số các ảnh có trục giá trị `numeric`:\n")
        out.append(table(["Kết quả", "Số ảnh"], [
            [label, pct(sum(s["verdict"] == key for s in spot), len(spot))]
            for key, label in (("exact", "đúng đủ mốc"), ("partial", "mốc đúng nhưng thiếu"),
                               ("wrong", "có mốc không tồn tại"))]))
        out.append("")
        out.append(table(["sample_id", "kết quả", "ghi chú"],
                         [[s["sample_id"], s["verdict"], s["note"]] for s in spot if s["verdict"] != "exact"]))
    return "\n".join(out) + "\n"


def main() -> None:
    """Chấm cả lần chạy, ghi `report.md` và `per_sample.csv`."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--chartx-root", type=Path, default=Path("data/ChartX/ChartX_png"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    traces = sorted((args.run_dir / "traces").glob("*.json"))
    if not traces:
        raise SystemExit(f"Không thấy trace trong {args.run_dir}")
    rows = [evaluate_sample(json.loads(p.read_text(encoding="utf-8")), args.chartx_root) for p in traces]

    args.out.mkdir(parents=True, exist_ok=True)
    spot_path = args.out / "tick_spotcheck.csv"
    spot = []
    if spot_path.exists():
        with spot_path.open(encoding="utf-8", newline="") as handle:
            spot = list(csv.DictReader(handle))
    with (args.out / "per_sample.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        for r in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, list) else v
                             for k, v in r.items()})
    report = build_report(rows, spot, args.run_dir)
    (args.out / "report.md").write_text(report, encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
