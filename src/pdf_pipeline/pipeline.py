"""
Layout-Aware PDF Parsing and Table-Preserving Chunking Pipeline
Optimised for EU Prospectuses and complex financial/regulatory documents.

Dependencies:
    pip install pymupdf4llm langchain-text-splitters langchain-core
"""

from __future__ import annotations

import re
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import pymupdf4llm
from langchain_core.documents import Document
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s – %(message)s",
)
logger = logging.getLogger("pdf_pipeline")


# ---------------------------------------------------------------------------
# Configuration dataclass
# ---------------------------------------------------------------------------
@dataclass
class PipelineConfig:
    """
    Central configuration for the chunking pipeline.

    Attributes:
        chunk_size:        Target token / character budget for narrative chunks.
        chunk_overlap:     Overlap window between consecutive narrative chunks.
        separators:        Ordered list of split candidates for RecursiveCharacterTextSplitter.
        header_tags:       Markdown header levels used to segment the document in Stage 1.
        strip_headers:     Whether MarkdownHeaderTextSplitter should remove header lines
                           from chunk content (they are preserved in metadata instead).
        min_table_rows:    Minimum number of pipe-delimited rows to treat a block as a table
                           (guards against false positives on single-row pipe fragments).
    """
    chunk_size: int = 1200
    chunk_overlap: int = 150
    separators: list[str] = field(
        default_factory=lambda: ["\n\n", "\n", " ", ""]
    )
    header_tags: list[tuple[str, str]] = field(
        default_factory=lambda: [
            ("#", "H1"),
            ("##", "H2"),
            ("###", "H3"),
        ]
    )
    strip_headers: bool = True
    min_table_rows: int = 2


# ---------------------------------------------------------------------------
# Regex – compiled once at import time for performance
# ---------------------------------------------------------------------------
def _build_table_regex(min_rows: int = 2) -> re.Pattern:
    """
    Matches a Markdown GFM table block:

        | Col A | Col B |        ← header row
        |-------|-------|        ← separator row  (optional but standard)
        | val   | val   |        ← one or more data rows
        ...

    The block is defined as a contiguous run of lines where every line
    starts and ends with the pipe character `|` (after stripping whitespace).
    We require at least `min_rows` pipe-lines so isolated pipe characters in
    prose don't trigger a match.

    Design notes:
    - MULTILINE so `^` / `$` match per-line.
    - Each pipe-line may contain any characters (including nested `|`).
    - The separator row (`|---|`) is captured as part of the block; we don't
      try to validate it strictly, which keeps the regex simpler and more
      robust against hand-formatted tables with ragged separators.
    """
    # One pipe-line: optional whitespace, |, anything, |, optional whitespace
    pipe_line = r"[ \t]*\|[^\n]*\|[ \t]*"
    # Block = first pipe-line, then one-or-more additional pipe-lines
    additional = r"(?:\n" + pipe_line + r")"
    block = r"(?:" + pipe_line + additional + r"{" + str(min_rows - 1) + r",})"
    return re.compile(block, re.MULTILINE)


# ---------------------------------------------------------------------------
# Phase 1: Document extraction
# ---------------------------------------------------------------------------
def extract_markdown(pdf_path: str | Path) -> str:
    """
    Convert a PDF file to a single GitHub-Flavored Markdown string using
    pymupdf4llm.  Tables are rendered as pipe grids; headings and bold text
    are preserved from the PDF's structural metadata where available.

    Args:
        pdf_path: Absolute or relative path to the source PDF file.

    Returns:
        A clean markdown string representing the full document.

    Raises:
        FileNotFoundError: If the path does not point to an existing file.
        RuntimeError:       If pymupdf4llm fails to parse the document.
    """
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {path}")

    logger.info("Extracting markdown from: %s", path.name)
    try:
        md_text: str = pymupdf4llm.to_markdown(str(path))
    except Exception as exc:
        raise RuntimeError(f"pymupdf4llm extraction failed for '{path}': {exc}") from exc

    logger.info(
        "Extraction complete — %d characters, ~%d lines",
        len(md_text),
        md_text.count("\n"),
    )
    return md_text


# ---------------------------------------------------------------------------
# Stage 1: Structural section splitting
# ---------------------------------------------------------------------------
def split_by_headers(
    markdown_text: str,
    config: PipelineConfig,
) -> list[Document]:
    """
    Segment the full markdown document into coarse section documents using
    MarkdownHeaderTextSplitter.

    Each returned Document carries metadata populated with the header lineage
    at that point in the document, e.g.::

        {"H1": "Part III – Risk Information", "H2": "Market Risk"}

    This metadata is later inherited by every child chunk produced in Stage 2.

    Args:
        markdown_text: Full GFM string from Phase 1.
        config:        Pipeline configuration.

    Returns:
        List of Document objects, one per logical section.
    """
    splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=config.header_tags,
        strip_headers=config.strip_headers,
    )
    sections = splitter.split_text(markdown_text)
    logger.info("Stage 1 — produced %d section documents", len(sections))
    return sections


# ---------------------------------------------------------------------------
# Stage 2 helpers
# ---------------------------------------------------------------------------
def _clean(text: str) -> str:
    """
    Strip trailing spaces from every line and collapse runs of more than
    two consecutive blank lines to exactly two.  This prevents spurious
    whitespace from inflating chunk boundaries or polluting embeddings.
    """
    lines = [ln.rstrip() for ln in text.splitlines()]
    cleaned_lines: list[str] = []
    blank_run = 0
    for ln in lines:
        if ln == "":
            blank_run += 1
            if blank_run <= 1:          # allow at most one blank line between paragraphs
                cleaned_lines.append(ln)
        else:
            blank_run = 0
            cleaned_lines.append(ln)
    return "\n".join(cleaned_lines).strip()


def process_section_safely(
    section_doc: Document,
    text_splitter: RecursiveCharacterTextSplitter,
    table_regex: re.Pattern,
) -> list[Document]:
    """
    Core Stage-2 function.  Given a single section Document from Stage 1,
    this function:

    1. Scans the section content for Markdown table blocks via ``table_regex``.
    2. Splits the content into alternating *narrative* and *table* segments,
       maintaining the original reading order.
    3. Passes narrative segments through ``text_splitter`` to produce
       token-budget chunks.
    4. Wraps each table block as a **single, indivisible** Document — it is
       never passed to the text splitter.
    5. Attaches ``is_table`` boolean metadata to every output Document,
       alongside the inherited header metadata from the parent section.

    Args:
        section_doc:   A Document produced by Stage 1, with header metadata.
        text_splitter: Configured RecursiveCharacterTextSplitter instance.
        table_regex:   Compiled pattern that matches contiguous table blocks.

    Returns:
        Ordered list of sub-Documents (mix of narrative and table chunks).
    """
    content = section_doc.page_content
    parent_meta: dict = dict(section_doc.metadata)  # shallow copy
    result: list[Document] = []

    # Find all table spans in the section content
    table_matches = list(table_regex.finditer(content))

    if not table_matches:
        # Fast path: no tables — split the whole section as narrative text
        narrative_chunks = text_splitter.create_documents(
            [_clean(content)],
            metadatas=[{**parent_meta, "is_table": False}],
        )
        result.extend(narrative_chunks)
        return result

    # Interleave narrative gaps and table blocks in document order
    cursor = 0
    for match in table_matches:
        table_start, table_end = match.start(), match.end()

        # ── Narrative text BEFORE this table ──────────────────────────────
        pre_text = content[cursor:table_start]
        cleaned_pre = _clean(pre_text)
        if cleaned_pre:
            narrative_chunks = text_splitter.create_documents(
                [cleaned_pre],
                metadatas=[{**parent_meta, "is_table": False}],
            )
            result.extend(narrative_chunks)

        # ── Table block (atomic, never split) ─────────────────────────────
        table_text = _clean(content[table_start:table_end])
        if table_text:
            result.append(
                Document(
                    page_content=table_text,
                    metadata={**parent_meta, "is_table": True},
                )
            )

        cursor = table_end

    # ── Narrative text AFTER the last table ───────────────────────────────
    post_text = content[cursor:]
    cleaned_post = _clean(post_text)
    if cleaned_post:
        narrative_chunks = text_splitter.create_documents(
            [cleaned_post],
            metadatas=[{**parent_meta, "is_table": False}],
        )
        result.extend(narrative_chunks)

    return result


# ---------------------------------------------------------------------------
# Stage 2: Table-preserving sub-chunking
# ---------------------------------------------------------------------------
def chunk_sections(
    sections: list[Document],
    config: PipelineConfig,
) -> list[Document]:
    """
    Apply Stage-2 sub-chunking to every section document from Stage 1.

    Args:
        sections: List of section Documents from ``split_by_headers``.
        config:   Pipeline configuration.

    Returns:
        Flat list of all output Documents (narrative chunks + table chunks).
    """
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.chunk_size,
        chunk_overlap=config.chunk_overlap,
        separators=config.separators,
        length_function=len,
        is_separator_regex=False,
    )
    table_regex = _build_table_regex(min_rows=config.min_table_rows)

    all_chunks: list[Document] = []
    table_count = 0
    narrative_count = 0

    for i, section in enumerate(sections):
        sub_docs = process_section_safely(section, text_splitter, table_regex)
        for doc in sub_docs:
            if doc.metadata.get("is_table"):
                table_count += 1
            else:
                narrative_count += 1
        all_chunks.extend(sub_docs)

    logger.info(
        "Stage 2 — %d total chunks (%d narrative, %d tables)",
        len(all_chunks),
        narrative_count,
        table_count,
    )
    return all_chunks


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
def validate_chunks(chunks: list[Document]) -> dict:
    """
    Run post-processing assertions and return a summary report.

    Checks:
    - Every chunk has an ``is_table`` key in metadata.
    - No chunk has empty page_content.
    - Table chunks contain at least one pipe character (sanity check).
    - No table chunk is a duplicate of another (guards against regex overlap).

    Args:
        chunks: The final flat list of Documents.

    Returns:
        Dictionary with validation statistics and any warning messages.
    """
    warnings: list[str] = []
    table_contents: set[str] = set()
    empty_count = 0
    missing_meta_count = 0
    duplicate_table_count = 0

    for idx, doc in enumerate(chunks):
        if not doc.page_content.strip():
            empty_count += 1
            warnings.append(f"Chunk {idx}: empty page_content")

        if "is_table" not in doc.metadata:
            missing_meta_count += 1
            warnings.append(f"Chunk {idx}: missing 'is_table' metadata key")

        if doc.metadata.get("is_table"):
            if "|" not in doc.page_content:
                warnings.append(
                    f"Chunk {idx}: flagged as table but contains no '|' character"
                )
            sig = doc.page_content[:120]
            if sig in table_contents:
                duplicate_table_count += 1
                warnings.append(f"Chunk {idx}: possible duplicate table chunk")
            table_contents.add(sig)

    report = {
        "total_chunks": len(chunks),
        "table_chunks": sum(1 for d in chunks if d.metadata.get("is_table")),
        "narrative_chunks": sum(1 for d in chunks if not d.metadata.get("is_table")),
        "empty_chunks": empty_count,
        "missing_metadata": missing_meta_count,
        "duplicate_tables": duplicate_table_count,
        "warnings": warnings,
        "passed": not warnings,
    }

    if warnings:
        for w in warnings:
            logger.warning("Validation: %s", w)
    else:
        logger.info("Validation passed — all %d chunks are well-formed", len(chunks))

    return report


# ---------------------------------------------------------------------------
# Public API: main pipeline entry point
# ---------------------------------------------------------------------------
def run_pipeline(
    pdf_path: str | Path,
    config: Optional[PipelineConfig] = None,
) -> tuple[list[Document], dict]:
    """
    Execute the full ingestion and chunking pipeline.

    Pipeline stages
    ---------------
    Phase 1  – PDF → Markdown via pymupdf4llm
    Stage 1  – Markdown → section Documents via MarkdownHeaderTextSplitter
    Stage 2  – Section Documents → sub-chunks with table isolation
    Validate – Structural integrity checks

    Args:
        pdf_path: Path to the source PDF file.
        config:   Optional PipelineConfig; defaults are used if not provided.

    Returns:
        A 2-tuple of:
          - ``final_chunks``: flat list of LangChain Document objects
          - ``report``:       validation report dictionary
    """
    if config is None:
        config = PipelineConfig()

    logger.info("═══ Pipeline start: %s ═══", Path(pdf_path).name)

    # Phase 1
    markdown_text = extract_markdown(pdf_path)

    # Stage 1
    sections = split_by_headers(markdown_text, config)

    # Stage 2
    final_chunks = chunk_sections(sections, config)

    # Validate
    report = validate_chunks(final_chunks)

    logger.info(
        "═══ Pipeline complete — %d chunks, %d tables preserved ═══",
        report["total_chunks"],
        report["table_chunks"],
    )
    return final_chunks, report


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------
def main() -> None:
    """
    Entry point registered as the ``pdf-pipeline`` console script.

    Usage:
        pdf-pipeline <path_to_pdf> [chunk_size] [overlap]
        uv run pdf-pipeline <path_to_pdf>
    """
    import sys
    import json

    if len(sys.argv) < 2:
        print("Usage: pdf-pipeline <path_to_pdf> [chunk_size] [overlap]")
        sys.exit(1)

    cfg = PipelineConfig()
    if len(sys.argv) >= 3:
        cfg.chunk_size = int(sys.argv[2])
    if len(sys.argv) >= 4:
        cfg.chunk_overlap = int(sys.argv[3])

    chunks, report = run_pipeline(sys.argv[1], cfg)

    print("\n── Sample output (first 3 chunks) ──")
    for i, chunk in enumerate(chunks[:3]):
        print(f"\n[Chunk {i}]")
        print(f"  metadata : {json.dumps(chunk.metadata, ensure_ascii=False)}")
        preview = chunk.page_content[:200].replace("\n", "↵")
        print(f"  content  : {preview}…")

    print("\n── Validation report ──")
    print(json.dumps({k: v for k, v in report.items() if k != "warnings"}, indent=2))
    if report["warnings"]:
        print("Warnings:")
        for w in report["warnings"]:
            print(f"  ⚠ {w}")


if __name__ == "__main__":
    main()
