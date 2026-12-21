"""Giao diện Streamlit: upload PDF vào data/ViChart, cắt figure + trích context, xem kết quả.

Usage (chạy từ thư mục ``visual-chart-qa/``):

    streamlit run app/vichart_ui.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data.pdf_pipeline import TOTAL_STEPS, list_documents, load_result, process_pdf, safe_pdf_name

DATA_DIR = ROOT / "data" / "ViChart"

st.set_page_config(page_title="ViChart – cắt figure từ PDF", layout="wide")


@st.cache_resource(show_spinner="Đang nạp DocLayout-YOLO...")
def get_detector(weights: str | None, device: str, conf: float):
    """Nạp (và cache) bộ phát hiện layout DocLayout-YOLO.

    Args:
        weights: Đường dẫn trọng số (None = mặc định).
        device: Thiết bị chạy.
        conf: Ngưỡng tin cậy.

    Returns:
        DocLayoutDetector.
    """
    from src.data.pdf_layout import DocLayoutDetector

    return DocLayoutDetector(weights, device=device, conf=conf)


def save_uploads(files, overwrite: bool) -> tuple[list[str], list[str]]:
    """Lưu các file upload vào DATA_DIR. Trả (đã lưu, bị bỏ qua vì trùng tên)."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    saved, skipped = [], []
    for f in files:
        name = safe_pdf_name(f.name)
        dest = DATA_DIR / name
        if dest.exists() and not overwrite:
            skipped.append(name)
            continue
        dest.write_bytes(f.getvalue())
        saved.append(name)
    return saved, skipped


def run_pipeline(doc: dict, params: dict) -> None:
    """Chạy pipeline cắt figure + trích context cho một PDF, hiển thị tiến trình trên giao diện.

    Args:
        doc: Thông tin tài liệu (tên, đường dẫn).
        params: Tham số pipeline (weights, device, conf, ...).
    """
    detector = get_detector(params["weights"], params["device"], params["conf"])
    bar = st.progress(0.0)
    with st.status(f"Đang xử lý {doc['name']}...", expanded=True) as status:

        def progress(step: int | None, msg: str, frac: float | None) -> None:
            """Callback tiến trình: in bước và cập nhật thanh tiến trình."""
            if step:
                st.write(f"**[{step}/{TOTAL_STEPS}]** {msg}")
            if frac is not None:
                bar.progress(min(max(frac, 0.0), 1.0))

        try:
            ctx = process_pdf(
                doc["pdf"], detector=detector, progress=progress,
                **{k: v for k, v in params.items() if k not in ("weights", "device", "conf")},
            )
        except Exception as exc:  # hiển thị lỗi thay vì làm sập trang
            status.update(label="Xử lý lỗi", state="error")
            st.exception(exc)
            return
        status.update(label=f"Xong: {len(ctx)} figure", state="complete", expanded=False)
    st.rerun()


# --------------------------------------------------------------------------- #
# Sidebar: upload, chọn văn bản, tham số
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.header("Văn bản")
    uploads = st.file_uploader("Upload PDF", type=["pdf"], accept_multiple_files=True)
    overwrite = st.checkbox("Cho phép ghi đè file trùng tên", value=False)
    if st.button("Lưu vào data/ViChart", disabled=not uploads):
        saved, skipped = save_uploads(uploads, overwrite)
        if saved:
            st.session_state["selected"] = saved[-1]
            st.success("Đã lưu: " + ", ".join(saved))
        if skipped:
            st.warning("Bỏ qua (đã tồn tại, hãy tick ghi đè): " + ", ".join(skipped))
        if saved:
            st.rerun()

    docs = list_documents(DATA_DIR)
    names = [d["name"] for d in docs]
    if "selected" in st.session_state and st.session_state["selected"] not in names:
        del st.session_state["selected"]
    status_of = {d["name"]: d["processed"] for d in docs}
    selected = st.selectbox(
        "Chọn văn bản",
        names,
        key="selected",
        format_func=lambda n: f"{'✓' if status_of[n] else '○'} {n}",
        placeholder="Chưa có PDF nào trong data/ViChart",
    ) if names else None
    st.caption("✓ đã xử lý · ○ chưa xử lý")

    with st.expander("Tham số cắt"):
        params = {
            "weights": None,
            "device": st.selectbox("Thiết bị", ["cpu", "cuda:0"]),
            "dpi": st.number_input("DPI render", 72, 400, 200, step=10),
            "conf": st.slider("Ngưỡng confidence (detector)", 0.05, 0.9, 0.25, 0.05),
            "min_score": st.slider("Điểm tối thiểu giữ figure", 0.05, 0.99, 0.3, 0.05),
            "min_side": st.number_input("Cạnh ngắn tối thiểu (px)", 0, 1000, 150, step=10),
            "padding": st.number_input("Padding (px)", 0, 100, 8, step=2),
            "context_words": st.number_input("Số từ context mỗi phía", 50, 5000, 1000, step=50),
        }

# --------------------------------------------------------------------------- #
# Khu vực chính
# --------------------------------------------------------------------------- #
st.title("ViChart – cắt figure và context từ PDF")

if selected is None:
    st.info("Upload một file PDF ở thanh bên rồi bấm **Lưu vào data/ViChart**.")
    st.stop()

doc = next(d for d in docs if d["name"] == selected)
label = "Chạy lại" if doc["processed"] else "Cắt & trích xuất"
if st.button(f"{label}: {doc['name']}", type="primary"):
    run_pipeline(doc, params)

if not doc["processed"]:
    st.warning("Văn bản này chưa được xử lý. Bấm nút phía trên để cắt figure và trích context.")
    st.stop()

contexts, layout = load_result(doc["dir"])
n_pages = len(layout)
sources = sorted({c.get("text_source", "") for c in contexts} - {""})
m1, m2, m3, m4 = st.columns(4)
m1.metric("Số trang", n_pages)
m2.metric("Số figure", len(contexts))
m3.metric("Có caption", sum(bool(c.get("caption")) for c in contexts))
m4.metric("Nguồn chữ", ", ".join(sources) or "–")

tab_fig, tab_page, tab_raw = st.tabs(["Figure & context", "Trang & layout", "Dữ liệu thô"])

# --- Tab 1: figure + context ------------------------------------------------
with tab_fig:
    if not contexts:
        st.info("Không phát hiện figure nào. Thử giảm ngưỡng confidence / điểm tối thiểu / cạnh ngắn tối thiểu rồi chạy lại.")
    else:
        f1, f2 = st.columns([1, 2])
        pages_with_fig = sorted({c["page"] for c in contexts})
        page_filter = f1.multiselect("Lọc theo trang", pages_with_fig, placeholder="Tất cả trang")
        query = f2.text_input("Tìm trong caption / context", placeholder="vd: độ ẩm đất")
        shown = [
            c for c in contexts
            if (not page_filter or c["page"] in page_filter)
            and (not query or query.lower() in " ".join((c["caption"], c["context_before"], c["context_after"])).lower())
        ]
        st.caption(f"Hiển thị {len(shown)}/{len(contexts)} figure")
        for c in shown:
            with st.container(border=True):
                left, right = st.columns([2, 3])
                img_path = doc["dir"] / c["figure"]
                if img_path.is_file():
                    left.image(str(img_path), width="stretch")
                left.caption(f"Trang {c['page']} · figure {c['index']} · điểm {c['score']:.2f} · bbox {c['bbox']}")
                right.markdown(f"**Caption:** {c['caption'] or '_(không có caption)_'}")
                nb, na = len(c["context_before"].split()), len(c["context_after"].split())
                with right.expander(f"Đoạn văn trước ({nb} từ)"):
                    st.write(c["context_before"] or "_(trống)_")
                with right.expander(f"Đoạn văn sau ({na} từ)"):
                    st.write(c["context_after"] or "_(trống)_")
                if not c["caption"] or (not nb and not na):
                    right.warning("Thiếu caption hoặc context quanh figure này.")

# --- Tab 2: trang + layout --------------------------------------------------
with tab_page:
    if not layout:
        st.info("Chưa có layout.json.")
    else:
        c1, c2 = st.columns([2, 1])
        page_no = c1.number_input("Trang", 1, n_pages, contexts[0]["page"] if contexts else 1)
        show_raw = c2.toggle("Hiện ảnh trang gốc (không vẽ bbox)", value=False)
        page = layout[int(page_no) - 1]
        img_path = doc["dir"] / (f"images/{int(page_no):03d}.png" if show_raw else f"vis/{int(page_no):03d}.png")
        col_img, col_list = st.columns([3, 2])
        if img_path.is_file():
            col_img.image(str(img_path), width="stretch")
        col_list.markdown("**Các vùng (theo thứ tự đọc)**")
        col_list.dataframe(
            [{"#": d["order"], "nhãn": d["label"], "điểm": d["score"], "bbox": str(d["bbox"])} for d in page["detections"]],
            hide_index=True,
            width="stretch",
        )
        for c in (c for c in contexts if c["page"] == int(page_no)):
            col_list.markdown(f"Figure {c['index']}: {c['caption'] or '_(không caption)_'}")

# --- Tab 3: dữ liệu thô -----------------------------------------------------
with tab_raw:
    raw = json.dumps(contexts, ensure_ascii=False, indent=2)
    st.download_button("Tải context.json", raw, file_name=f"{doc['stem']}_context.json", mime="application/json")
    st.json(contexts, expanded=False)
