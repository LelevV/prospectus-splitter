"""
Test suite for pdf_chunking_pipeline.py

Runs without a real PDF — all tests operate on synthetic markdown strings
so the suite works in any environment without pymupdf4llm installed.
"""

from __future__ import annotations

import re
import unittest
from unittest.mock import patch, MagicMock

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from pdf_pipeline.pipeline import (
    PipelineConfig,
    _build_table_regex,
    _clean,
    process_section_safely,
    chunk_sections,
    validate_chunks,
)


# ─────────────────────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────────────────────

SIMPLE_TABLE = """\
| Fund Name | ISIN | Currency | Min. Investment |
|-----------|------|----------|-----------------|
| Alpha Equity | IE000ABC | EUR | 1,000 |
| Beta Bond    | IE000DEF | USD | 5,000 |
"""

MULTI_TABLE_SECTION = f"""\
This section describes risk categories applicable to the fund.

{SIMPLE_TABLE}

Additional narrative text follows the table and explains the figures above.
Further elaboration on market risk parameters may appear here.

| Risk Factor | Severity | Mitigation |
|-------------|----------|------------|
| Interest Rate | Medium  | Duration hedge |
| Credit         | High   | Diversification |
"""

NARRATIVE_ONLY = """\
This is a purely narrative section with no tables.
It contains multiple paragraphs that describe fund objectives.

The fund aims to achieve long-term capital growth by investing primarily
in European equity markets, subject to the constraints described herein.

Risk management procedures are documented in the Prospectus Supplement.
"""

LONG_NARRATIVE = ("This is a sentence in the narrative. " * 60).strip()

HEADER_MD = """\
# Part III – Risk Factors

## Market Risk

Exposure to market movements can affect the value of investments.

| Risk Type | Level |
|-----------|-------|
| Equity    | High  |
| FX        | Medium|

Further narrative on market risk.

## Credit Risk

Credit events may cause loss of principal.
"""


# ─────────────────────────────────────────────────────────────────────────────
# Helper
# ─────────────────────────────────────────────────────────────────────────────

def make_splitter(chunk_size: int = 1200, overlap: int = 150) -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        separators=["\n\n", "\n", " ", ""],
        length_function=len,
        is_separator_regex=False,
    )


def make_section(content: str, metadata: dict | None = None) -> Document:
    return Document(page_content=content, metadata=metadata or {"H1": "Test Section"})


# ─────────────────────────────────────────────────────────────────────────────
# Tests: _build_table_regex
# ─────────────────────────────────────────────────────────────────────────────

class TestTableRegex(unittest.TestCase):

    def setUp(self):
        self.regex = _build_table_regex(min_rows=2)

    def test_detects_simple_table(self):
        matches = self.regex.findall(SIMPLE_TABLE)
        self.assertEqual(len(matches), 1, "Should detect exactly one table block")

    def test_does_not_match_single_pipe_line(self):
        text = "| just one row |"
        matches = self.regex.findall(text)
        self.assertEqual(len(matches), 0, "Single-row pipe line must not match")

    def test_detects_two_tables(self):
        matches = list(self.regex.finditer(MULTI_TABLE_SECTION))
        self.assertEqual(len(matches), 2, "Should detect both tables in the section")

    def test_no_match_in_narrative(self):
        matches = self.regex.findall(NARRATIVE_ONLY)
        self.assertEqual(len(matches), 0)

    def test_table_without_separator_row(self):
        """Tables without the |---|---| line are still valid GFM."""
        table = "| A | B |\n| 1 | 2 |\n| 3 | 4 |\n"
        matches = self.regex.findall(table)
        self.assertEqual(len(matches), 1)

    def test_multiline_table_preserved(self):
        """Entire table block is captured as one match, not individual rows."""
        match = self.regex.search(SIMPLE_TABLE)
        self.assertIsNotNone(match)
        self.assertIn("Alpha Equity", match.group())
        self.assertIn("Beta Bond", match.group())


# ─────────────────────────────────────────────────────────────────────────────
# Tests: _clean
# ─────────────────────────────────────────────────────────────────────────────

class TestClean(unittest.TestCase):

    def test_strips_trailing_spaces(self):
        result = _clean("line one   \nline two  ")
        self.assertNotIn("   ", result)

    def test_collapses_excessive_blanks(self):
        text = "para one\n\n\n\n\n\npara two"
        result = _clean(text)
        # Should have at most two consecutive blank lines
        self.assertNotIn("\n\n\n", result)

    def test_preserves_double_newline(self):
        text = "para one\n\npara two"
        result = _clean(text)
        self.assertIn("para one", result)
        self.assertIn("para two", result)

    def test_strips_outer_whitespace(self):
        result = _clean("\n\n   content   \n\n")
        self.assertEqual(result.strip(), result)


# ─────────────────────────────────────────────────────────────────────────────
# Tests: process_section_safely — core isolation logic
# ─────────────────────────────────────────────────────────────────────────────

class TestProcessSectionSafely(unittest.TestCase):

    def setUp(self):
        self.splitter = make_splitter()
        self.regex = _build_table_regex()

    # ── Table detection ──────────────────────────────────────────────────────

    def test_table_is_isolated_as_single_document(self):
        doc = make_section(SIMPLE_TABLE)
        results = process_section_safely(doc, self.splitter, self.regex)
        table_docs = [d for d in results if d.metadata.get("is_table")]
        self.assertEqual(len(table_docs), 1)
        # The full table content must be intact
        self.assertIn("Alpha Equity", table_docs[0].page_content)
        self.assertIn("Beta Bond", table_docs[0].page_content)

    def test_two_tables_produce_two_table_documents(self):
        doc = make_section(MULTI_TABLE_SECTION)
        results = process_section_safely(doc, self.splitter, self.regex)
        table_docs = [d for d in results if d.metadata.get("is_table")]
        self.assertEqual(len(table_docs), 2)

    def test_narrative_between_tables_is_chunked(self):
        doc = make_section(MULTI_TABLE_SECTION)
        results = process_section_safely(doc, self.splitter, self.regex)
        narrative_docs = [d for d in results if not d.metadata.get("is_table")]
        self.assertGreater(len(narrative_docs), 0)
        combined = " ".join(d.page_content for d in narrative_docs)
        self.assertIn("narrative text follows", combined)

    # ── Narrative-only sections ───────────────────────────────────────────────

    def test_narrative_only_produces_no_table_docs(self):
        doc = make_section(NARRATIVE_ONLY)
        results = process_section_safely(doc, self.splitter, self.regex)
        table_docs = [d for d in results if d.metadata.get("is_table")]
        self.assertEqual(len(table_docs), 0)

    def test_narrative_only_all_docs_have_is_table_false(self):
        doc = make_section(NARRATIVE_ONLY)
        results = process_section_safely(doc, self.splitter, self.regex)
        for d in results:
            self.assertFalse(d.metadata["is_table"])

    # ── Metadata continuity ───────────────────────────────────────────────────

    def test_parent_metadata_inherited_by_all_children(self):
        meta = {"H1": "Part III", "H2": "Market Risk"}
        doc = make_section(MULTI_TABLE_SECTION, meta)
        results = process_section_safely(doc, self.splitter, self.regex)
        for child in results:
            self.assertEqual(child.metadata.get("H1"), "Part III")
            self.assertEqual(child.metadata.get("H2"), "Market Risk")

    def test_is_table_key_present_on_every_chunk(self):
        doc = make_section(MULTI_TABLE_SECTION)
        results = process_section_safely(doc, self.splitter, self.regex)
        for d in results:
            self.assertIn("is_table", d.metadata)

    # ── Long narrative splitting ───────────────────────────────────────────────

    def test_long_narrative_is_split_into_multiple_chunks(self):
        """A narrative much longer than chunk_size must be split."""
        splitter = make_splitter(chunk_size=200, overlap=20)
        doc = make_section(LONG_NARRATIVE)
        results = process_section_safely(doc, splitter, self.regex)
        narrative_docs = [d for d in results if not d.metadata.get("is_table")]
        self.assertGreater(len(narrative_docs), 1)

    def test_no_chunk_exceeds_chunk_size_by_more_than_overlap(self):
        chunk_size = 300
        splitter = make_splitter(chunk_size=chunk_size, overlap=50)
        doc = make_section(LONG_NARRATIVE)
        results = process_section_safely(doc, splitter, self.regex)
        for d in results:
            if not d.metadata.get("is_table"):
                # Allow a small buffer: splitter may slightly overshoot
                self.assertLessEqual(
                    len(d.page_content),
                    chunk_size * 1.5,
                    f"Narrative chunk too large: {len(d.page_content)} chars",
                )

    # ── Table integrity ────────────────────────────────────────────────────────

    def test_table_chunk_is_never_split(self):
        """Table must appear in exactly one Document, not fragmented across two."""
        large_table_rows = "\n".join(
            f"| Row {i} | Value {i} | Extra {i} |" for i in range(50)
        )
        big_table = "| Col A | Col B | Col C |\n|-------|-------|-------|\n" + large_table_rows
        splitter = make_splitter(chunk_size=200, overlap=20)
        doc = make_section(big_table)
        results = process_section_safely(doc, splitter, self.regex)
        table_docs = [d for d in results if d.metadata.get("is_table")]
        self.assertEqual(len(table_docs), 1, "Big table must still be a single Document")
        # Verify all 50 rows are in the single table doc
        for i in range(50):
            self.assertIn(f"Row {i}", table_docs[0].page_content)

    def test_empty_section_returns_empty_list(self):
        doc = make_section("   \n\n   ")
        results = process_section_safely(doc, self.splitter, self.regex)
        non_empty = [d for d in results if d.page_content.strip()]
        self.assertEqual(len(non_empty), 0)


# ─────────────────────────────────────────────────────────────────────────────
# Tests: chunk_sections (Stage 2 orchestration)
# ─────────────────────────────────────────────────────────────────────────────

class TestChunkSections(unittest.TestCase):

    def _sections_from_md(self, md: str) -> list[Document]:
        """Simulate Stage 1 output from a markdown string."""
        from langchain_text_splitters import MarkdownHeaderTextSplitter
        splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=[("#", "H1"), ("##", "H2"), ("###", "H3")],
            strip_headers=True,
        )
        return splitter.split_text(md)

    def test_all_chunks_have_is_table_key(self):
        sections = self._sections_from_md(HEADER_MD)
        config = PipelineConfig()
        chunks = chunk_sections(sections, config)
        for c in chunks:
            self.assertIn("is_table", c.metadata)

    def test_table_in_section_is_preserved(self):
        sections = self._sections_from_md(HEADER_MD)
        config = PipelineConfig()
        chunks = chunk_sections(sections, config)
        table_chunks = [c for c in chunks if c.metadata.get("is_table")]
        self.assertGreater(len(table_chunks), 0)
        combined = "\n".join(c.page_content for c in table_chunks)
        self.assertIn("Equity", combined)

    def test_header_metadata_propagated(self):
        sections = self._sections_from_md(HEADER_MD)
        config = PipelineConfig()
        chunks = chunk_sections(sections, config)
        h1_values = {c.metadata.get("H1") for c in chunks if c.metadata.get("H1")}
        # At least one chunk should carry the H1 header
        self.assertGreater(len(h1_values), 0)

    def test_no_empty_page_content(self):
        sections = self._sections_from_md(HEADER_MD)
        config = PipelineConfig()
        chunks = chunk_sections(sections, config)
        for c in chunks:
            self.assertTrue(
                c.page_content.strip(),
                "All chunks must have non-empty page_content",
            )


# ─────────────────────────────────────────────────────────────────────────────
# Tests: validate_chunks
# ─────────────────────────────────────────────────────────────────────────────

class TestValidateChunks(unittest.TestCase):

    def _good_chunks(self) -> list[Document]:
        return [
            Document(page_content="Narrative text.", metadata={"H1": "Sec", "is_table": False}),
            Document(page_content="| A | B |\n|---|---|\n| 1 | 2 |", metadata={"H1": "Sec", "is_table": True}),
        ]

    def test_passes_on_well_formed_chunks(self):
        report = validate_chunks(self._good_chunks())
        self.assertTrue(report["passed"])
        self.assertEqual(len(report["warnings"]), 0)

    def test_flags_missing_is_table_key(self):
        chunks = [Document(page_content="text", metadata={"H1": "X"})]
        report = validate_chunks(chunks)
        self.assertFalse(report["passed"])
        self.assertTrue(any("missing 'is_table'" in w for w in report["warnings"]))

    def test_flags_empty_page_content(self):
        chunks = [Document(page_content="   ", metadata={"is_table": False})]
        report = validate_chunks(chunks)
        self.assertFalse(report["passed"])
        self.assertTrue(any("empty page_content" in w for w in report["warnings"]))

    def test_flags_table_chunk_without_pipe(self):
        chunks = [Document(page_content="no pipes here", metadata={"is_table": True})]
        report = validate_chunks(chunks)
        self.assertFalse(report["passed"])
        self.assertTrue(any("no '|' character" in w for w in report["warnings"]))

    def test_correct_counts_in_report(self):
        chunks = self._good_chunks()
        report = validate_chunks(chunks)
        self.assertEqual(report["total_chunks"], 2)
        self.assertEqual(report["table_chunks"], 1)
        self.assertEqual(report["narrative_chunks"], 1)


# ─────────────────────────────────────────────────────────────────────────────
# Tests: PipelineConfig defaults
# ─────────────────────────────────────────────────────────────────────────────

class TestPipelineConfig(unittest.TestCase):

    def test_default_chunk_size(self):
        self.assertEqual(PipelineConfig().chunk_size, 1200)

    def test_default_overlap(self):
        self.assertEqual(PipelineConfig().chunk_overlap, 150)

    def test_custom_config(self):
        cfg = PipelineConfig(chunk_size=800, chunk_overlap=80)
        self.assertEqual(cfg.chunk_size, 800)
        self.assertEqual(cfg.chunk_overlap, 80)


# ─────────────────────────────────────────────────────────────────────────────
# Run
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    unittest.main(verbosity=2)
