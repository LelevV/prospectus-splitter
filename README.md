# prospectus-splitter

Layout-aware PDF ingestion and table-preserving chunking pipeline, optimised for EU Prospectuses and other complex financial/regulatory documents.

Extracts structure using GitHub-Flavored Markdown, isolates tables as atomic semantic units, and applies a two-stage hierarchical chunking strategy ready for ingestion into any vector store.

---

## How it works

```
PDF
 └─ Phase 1 · pymupdf4llm                  →  full GFM markdown string
 └─ Stage 1 · MarkdownHeaderTextSplitter   →  one Document per section (H1/H2/H3)
 └─ Stage 2 · table isolation + RecursiveCharacterTextSplitter
       ├─ narrative text  →  token-budget chunks  (is_table: false)
       └─ table blocks    →  single atomic chunk   (is_table: true)
```

Every output chunk inherits the full header lineage of its parent section (`H1`, `H2`, `H3`) so downstream retrieval can filter by document structure.

---

## Requirements

- Python 3.12+
- [uv](https://docs.astral.sh/uv/)

---

## Installation

```bash
git clone https://github.com/your-org/prospectus-splitter
cd prospectus-splitter
uv sync
```

---

## Usage

### As a CLI

```bash
uv run pdf-pipeline prospectus.pdf
# with custom chunk size and overlap
uv run pdf-pipeline prospectus.pdf 800 80
```

### As a library

```python
from pdf_pipeline import run_pipeline, PipelineConfig

# default config (chunk_size=1200, overlap=150)
chunks, report = run_pipeline("prospectus.pdf")

# custom config
cfg = PipelineConfig(chunk_size=800, chunk_overlap=80)
chunks, report = run_pipeline("prospectus.pdf", cfg)

# inspect output
tables    = [c for c in chunks if c.metadata["is_table"]]
narrative = [c for c in chunks if not c.metadata["is_table"]]

print(f"{len(tables)} table chunks, {len(narrative)} narrative chunks")
print(chunks[0].metadata)
# {"H1": "Part III – Risk Factors", "H2": "Market Risk", "is_table": False}
```

---

## Output format

Each chunk is a LangChain `Document`:

| Field | Type | Description |
|---|---|---|
| `page_content` | `str` | Extracted markdown text or full intact markdown table |
| `metadata["H1"]` | `str` | Top-level section heading, if present |
| `metadata["H2"]` | `str` | Sub-section heading, if present |
| `metadata["H3"]` | `str` | Sub-sub-section heading, if present |
| `metadata["is_table"]` | `bool` | `True` for isolated table chunks, `False` for narrative |

---

## Configuration

```python
from pdf_pipeline import PipelineConfig

PipelineConfig(
    chunk_size    = 1200,                          # character budget per narrative chunk
    chunk_overlap = 150,                           # overlap between consecutive narrative chunks
    separators    = ["\n\n", "\n", " ", ""],       # split preference order
    header_tags   = [("#","H1"), ("##","H2"), ("###","H3")],
    strip_headers = True,    # remove header lines from chunk content (kept in metadata)
    min_table_rows = 2,      # minimum pipe-rows to recognise a block as a table
)
```

---

## Development

```bash
# run tests
uv run pytest

# run tests verbose
uv run pytest -v

# add a runtime dependency
uv add some-library

# add a dev tool
uv add --dev ruff
```

---

## Project structure

```
prospectus-splitter/
├── pyproject.toml
├── README.md
├── src/
│   └── pdf_pipeline/
│       ├── __init__.py      # public API re-exports
│       └── pipeline.py      # full pipeline implementation
└── tests/
    └── test_pipeline.py     # 33 unit tests
```

---

