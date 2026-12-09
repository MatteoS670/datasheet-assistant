"""Smoke tests of the two ingestion pipelines (no LLM, no vector index)."""
import shutil

import pytest

import config
from src.ingest_baseline import load_baseline_documents
from src.ingest_docling import (_compact_markdown, _is_skipped_section, _split_markdown_table,
                                cache_path, extract_table_chunks, load_cache)

ALLOWED_METADATA = (str, int, float, bool)  # what Chroma accepts


def test_compact_markdown_removes_padding_and_escaped_pipes():
    md = "| A      | B          |\n|--------|------------|\n| CDIP (J) &#124; 16 | 5   |"
    assert _compact_markdown(md) == "| A | B |\n|---|---|\n| CDIP (J) / 16 | 5 |"


def test_split_markdown_table_repeats_header_and_keeps_every_row():
    header = "| PARAM | MIN | MAX |\n|---|---|---|"
    rows = [f"| P{i} | {i} | {i + 1} |" for i in range(20)]
    pieces = _split_markdown_table("Component: X\n", header + "\n" + "\n".join(rows),
                                   max_tokens=60, count_tokens=lambda s: len(s.split()))
    assert len(pieces) > 1
    assert all(p.startswith("Component: X\n\n" + header) for p in pieces)
    kept = [line for p in pieces for line in p.splitlines() if line in rows]
    assert kept == rows


@pytest.mark.parametrize("heading, skipped", [
    ("PACKAGE OPTION ADDENDUM", True),
    ("Tape and Reel Information", True),
    ("5.1 Absolute Maximum Ratings", False),
])
def test_skipped_sections(heading, skipped):
    assert _is_skipped_section(heading) is skipped


def test_docling_cache_gives_contextualized_table_chunks():
    pdf = config.DATA_DIR / "tmp102.pdf"
    doc = load_cache(cache_path(pdf))
    chunks = extract_table_chunks(doc, "TMP102", pdf.name)
    assert chunks, "the TMP102 datasheet has tables"
    assert any("Absolute Maximum Ratings" in c.metadata["section"] for c in chunks)
    for c in chunks:
        assert c.page_content.startswith("Component: TMP102\nSection: ")
        assert c.metadata["chunk_type"] == "table"
        assert all(isinstance(v, ALLOWED_METADATA) for v in c.metadata.values())


def test_baseline_loader_metadata(tmp_path):
    shutil.copy(config.DATA_DIR / "ina219.pdf", tmp_path)
    chunks = load_baseline_documents(tmp_path)
    assert chunks
    first = chunks[0]
    assert first.metadata["component"] == "INA219"
    assert first.metadata["page"] >= 1                       # 1-indexed
    assert first.page_content.startswith("Component: INA219\n")
    assert all(isinstance(v, ALLOWED_METADATA) for c in chunks for v in c.metadata.values())
