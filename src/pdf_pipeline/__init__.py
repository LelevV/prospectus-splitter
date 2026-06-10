"""
pdf_pipeline — Layout-aware PDF ingestion and chunking for EU Prospectuses.
"""

from .pipeline import (
    PipelineConfig,
    run_pipeline,
    extract_markdown,
    split_by_headers,
    chunk_sections,
    process_section_safely,
    validate_chunks,
)

__all__ = [
    "PipelineConfig",
    "run_pipeline",
    "extract_markdown",
    "split_by_headers",
    "chunk_sections",
    "process_section_safely",
    "validate_chunks",
]
