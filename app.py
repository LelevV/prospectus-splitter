"""
prospectus-splitter · Chunk Inspector
Run: uv run streamlit run app.py
"""

import re
import time
from pathlib import Path

import streamlit as st

from src.pdf_pipeline.pipeline import PipelineConfig, run_pipeline

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Chunk Inspector",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Minimal style overrides ───────────────────────────────────────────────────
st.markdown("""
<style>
/* Tighten the default Streamlit padding */
.block-container { padding-top: 1.5rem; padding-bottom: 2rem; }

/* Chunk cards */
.chunk-card {
    background: #f8f9fb;
    border: 1px solid #e2e4e9;
    border-left: 4px solid #4f6ef7;
    border-radius: 6px;
    padding: 0.75rem 1rem;
    margin-bottom: 0.6rem;
    font-size: 0.85rem;
    line-height: 1.55;
    word-break: break-word;
}
.chunk-card.table-card {
    border-left-color: #f0922b;
    background: #fffbf4;
}
.chunk-meta {
    font-size: 0.72rem;
    color: #6b7280;
    margin-bottom: 0.35rem;
    font-family: monospace;
}
.badge {
    display: inline-block;
    padding: 1px 7px;
    border-radius: 999px;
    font-size: 0.68rem;
    font-weight: 600;
    margin-right: 4px;
    vertical-align: middle;
}
.badge-table  { background: #fff3e0; color: #b45309; }
.badge-text   { background: #eef2ff; color: #3730a3; }
.badge-idx    { background: #f3f4f6; color: #374151; }
</style>
""", unsafe_allow_html=True)


# ── Helpers ──────────────────────────────────────────────────────────────────
def clean_heading(value: str) -> str:
    """Strip bold markdown from metadata heading values."""
    return re.sub(r"\*\*(.+?)\*\*", r"\1", value).strip()


def render_chunk_card(idx: int, doc, show_full: bool = False) -> None:
    is_table = doc.metadata.get("is_table", False)
    card_class = "chunk-card table-card" if is_table else "chunk-card"
    badge_type = '<span class="badge badge-table">TABLE</span>' if is_table else '<span class="badge badge-text">TEXT</span>'
    badge_idx = f'<span class="badge badge-idx">#{idx}</span>'

    h1 = clean_heading(doc.metadata.get("H1", ""))
    h2 = clean_heading(doc.metadata.get("H2", ""))
    breadcrumb = " › ".join(filter(None, [h1, h2])) or "—"

    content = doc.page_content.strip()
    preview = content if show_full else (content[:400] + ("…" if len(content) > 400 else ""))
    # Escape HTML in content
    preview_html = preview.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace("\n", "<br>")

    st.markdown(f"""
<div class="{card_class}">
  <div class="chunk-meta">{badge_idx} {badge_type} &nbsp;{breadcrumb} &nbsp;·&nbsp; {len(content)} chars</div>
  {preview_html}
</div>
""", unsafe_allow_html=True)


# ── Session state ─────────────────────────────────────────────────────────────
if "chunks" not in st.session_state:
    st.session_state.chunks = None
    st.session_state.report = None
    st.session_state.filename = None


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("🔬 Chunk Inspector")
    st.caption("prospectus-splitter")
    st.divider()

    uploaded = st.file_uploader("Upload a PDF", type=["pdf"])

    st.subheader("Config")
    chunk_size = st.slider("Chunk size (chars)", 400, 3000, 1200, 50)
    chunk_overlap = st.slider("Overlap (chars)", 0, 400, 150, 10)
    min_table_rows = st.slider("Min table rows", 1, 5, 2)

    run_btn = st.button("▶  Run pipeline", use_container_width=True, type="primary")

    if run_btn and uploaded:
        tmp = Path("/tmp") / uploaded.name
        tmp.write_bytes(uploaded.read())
        cfg = PipelineConfig(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            min_table_rows=min_table_rows,
        )
        with st.spinner("Extracting & chunking…"):
            t0 = time.perf_counter()
            chunks, report = run_pipeline(tmp, cfg)
            elapsed = time.perf_counter() - t0
        st.session_state.chunks = chunks
        st.session_state.report = report
        st.session_state.filename = uploaded.name
        st.session_state.elapsed = elapsed
        st.success(f"Done in {elapsed:.1f}s")

    elif run_btn and not uploaded:
        st.warning("Upload a PDF first.")

    # Filters (only shown after a run)
    if st.session_state.chunks:
        st.divider()
        st.subheader("Filters")

        chunk_type = st.radio(
            "Chunk type",
            ["All", "Text only", "Tables only"],
            horizontal=True,
        )

        # Collect unique headings for search
        search = st.text_input("Search content", placeholder="e.g. interest rate")

        all_headings = sorted({
            clean_heading(c.metadata.get("H2", "") or c.metadata.get("H1", ""))
            for c in st.session_state.chunks
            if c.metadata.get("H1") or c.metadata.get("H2")
        })
        section_filter = st.selectbox("Filter by section", ["— all —"] + all_headings)

        show_full = st.checkbox("Show full content")


# ── Main area ─────────────────────────────────────────────────────────────────
if not st.session_state.chunks:
    st.markdown("### Upload a PDF and run the pipeline to inspect chunks.")
    st.stop()

chunks = st.session_state.chunks
report = st.session_state.report

# ── Metrics row ───────────────────────────────────────────────────────────────
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Total chunks", report["total_chunks"])
c2.metric("Text chunks", report["narrative_chunks"])
c3.metric("Table chunks", report["table_chunks"])
c4.metric("Warnings", len(report["warnings"]))
c5.metric("Time", f"{st.session_state.elapsed:.1f}s")

if report["warnings"]:
    with st.expander(f"⚠  {len(report['warnings'])} validation warnings"):
        for w in report["warnings"]:
            st.caption(w)

st.divider()

# ── Apply filters ─────────────────────────────────────────────────────────────
filtered = chunks

if chunk_type == "Text only":
    filtered = [c for c in filtered if not c.metadata.get("is_table")]
elif chunk_type == "Tables only":
    filtered = [c for c in filtered if c.metadata.get("is_table")]

if search.strip():
    q = search.strip().lower()
    filtered = [c for c in filtered if q in c.page_content.lower()]

if section_filter != "— all —":
    filtered = [
        c for c in filtered
        if clean_heading(c.metadata.get("H2", "") or c.metadata.get("H1", "")) == section_filter
    ]

# Map filtered chunks back to their original indices
original_indices = {id(c): i for i, c in enumerate(chunks)}

# ── Results header ────────────────────────────────────────────────────────────
st.markdown(f"**{len(filtered)}** chunk{'s' if len(filtered) != 1 else ''} "
            f"{'(filtered)' if len(filtered) < len(chunks) else ''}")

if not filtered:
    st.info("No chunks match the current filters.")
    st.stop()

# ── Pagination ────────────────────────────────────────────────────────────────
PAGE_SIZE = 25
total_pages = max(1, (len(filtered) - 1) // PAGE_SIZE + 1)
page = st.number_input("Page", min_value=1, max_value=total_pages, value=1, step=1)
start = (page - 1) * PAGE_SIZE
page_chunks = filtered[start: start + PAGE_SIZE]

st.caption(f"Showing {start + 1}–{min(start + PAGE_SIZE, len(filtered))} of {len(filtered)}")

# ── Render chunk cards ────────────────────────────────────────────────────────
for doc in page_chunks:
    idx = original_indices[id(doc)]
    render_chunk_card(idx, doc, show_full=show_full)