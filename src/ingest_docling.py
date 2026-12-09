"""Docling pipeline: structured extraction of text AND tables.

This is the core of the project. Key ideas:
  * TABLES become their own chunks, in Markdown, prefixed with their context
    (component + section heading + caption). A chunk from "Absolute Maximum
    Ratings" therefore cannot be confused with one from "Recommended Operating
    Conditions", neither by the embedding model nor by the LLM.
  * TEXT is split with Docling's HybridChunker, which follows the document
    hierarchy (headings, paragraphs, lists) and respects the token limit of
    the embedding model.

Docling is slow on CPU (a few seconds per page), so the converted documents
are CACHED as JSON in cache/ (plus a Markdown copy for manual inspection).

Quick test:
    python -m src.ingest_docling --only tmp102.pdf
"""
import argparse
import gzip
import re
from functools import lru_cache
from pathlib import Path

from docling_core.types.doc import DocItemLabel, DoclingDocument, SectionHeaderItem, TableItem, TitleItem
from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer
from langchain_core.documents import Document

import config
from src.ingest_baseline import component_name


# ---------------------------------------------------------------------------
# Tokenizer shared by the table splitter and the HybridChunker
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def get_tokenizer() -> HuggingFaceTokenizer:
    """Tokenizer of the embedding model, so chunk sizes are measured in the
    same unit the embedding model uses (it truncates after 512 tokens)."""
    return HuggingFaceTokenizer.from_pretrained(
        model_name=config.EMBEDDING_MODEL,
        max_tokens=config.MAX_CHUNK_TOKENS,
    )


# ---------------------------------------------------------------------------
# 1. PDF -> DoclingDocument (with cache)
# ---------------------------------------------------------------------------
def is_scanned(pdf_path: Path) -> bool:
    """Detect scanned datasheets (pages that are images, with no text layer).

    Old datasheets (e.g. SN5476, 1983) are scans; TI appends digital packaging
    pages at the END, so only the first half of the document is checked.
    """
    import logging

    from pypdf import PdfReader

    logging.getLogger("pypdf").setLevel(logging.ERROR)
    pages = PdfReader(pdf_path).pages
    first_half = pages[: max(1, len(pages) // 2)]
    low_text = sum(len((p.extract_text() or "").strip()) < 300 for p in first_half)
    return low_text / len(first_half) >= config.SCANNED_PAGE_RATIO


@lru_cache(maxsize=2)
def build_converter(ocr: bool = False):
    """DocumentConverter tuned for manufacturer datasheets.

    Most datasheets are "digital" PDFs (selectable text), so OCR is useless and
    slow: it is only enabled (full-page, engine picked automatically, RapidOCR
    here) for scanned PDFs. Table structure recognition (TableFormer) is kept
    in ACCURATE mode, because tables are what we care about.
    """
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions, TableFormerMode
    from docling.document_converter import DocumentConverter, PdfFormatOption

    opts = PdfPipelineOptions(do_ocr=ocr, do_table_structure=True)
    if ocr:
        opts.ocr_options.force_full_page_ocr = True
    opts.table_structure_options.mode = TableFormerMode.ACCURATE
    # Map cell text back to the PDF text layer (more exact values than the model's guess).
    opts.table_structure_options.do_cell_matching = True

    return DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)}
    )


def cache_path(pdf_path: Path) -> Path:
    return config.CACHE_DIR / f"{pdf_path.stem}.json.gz"


def save_cache(doc: DoclingDocument, cache_file: Path) -> None:
    """Save the document as gzipped JSON. Docling's JSON keeps the position of
    every cell and is large (2-10 MB per datasheet); gzip makes the whole cache
    small enough to be committed, so reviewers can skip the slow conversion."""
    with gzip.open(cache_file, "wt", encoding="utf-8") as f:
        f.write(doc.model_dump_json())


def load_cache(cache_file: Path) -> DoclingDocument:
    with gzip.open(cache_file, "rt", encoding="utf-8") as f:
        return DoclingDocument.model_validate_json(f.read())


def convert_pdf(pdf_path: Path) -> DoclingDocument:
    """Return the DoclingDocument of `pdf_path`, reading it from cache if possible."""
    config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = cache_path(pdf_path)

    if cache_file.exists():
        return load_cache(cache_file)

    ocr = is_scanned(pdf_path)
    print(f"[docling] {pdf_path.name}: converting{' with OCR (scanned PDF)' if ocr else ''}, "
          "this can take a few minutes ...", flush=True)
    doc = build_converter(ocr).convert(pdf_path).document
    save_cache(doc, cache_file)
    # Human-readable copy: open it to check that the tables were parsed correctly.
    doc.save_as_markdown(config.CACHE_DIR / f"{pdf_path.stem}.md")
    return doc


# ---------------------------------------------------------------------------
# 2. Table chunks
# ---------------------------------------------------------------------------
def _compact_markdown(table_md: str) -> str:
    """Remove the alignment padding Docling adds inside Markdown cells.
    It carries no information and wastes embedding tokens."""
    lines = []
    for line in table_md.strip().splitlines():
        line = line.replace("&#124;", "/")  # escaped "|" inside a cell, e.g. "CDIP (J) | 16"
        line = re.sub(r" {2,}", " ", line)
        line = re.sub(r"-{4,}", "---", line)  # separator row |------| -> |---|
        lines.append(line)
    return "\n".join(lines)


def _split_markdown_table(prefix: str, table_md: str, max_tokens: int, count_tokens=None) -> list[str]:
    """Split a Markdown table into pieces of <= max_tokens tokens (prefix included).

    The table header (column names + |---| separator) is REPEATED at the top
    of every piece, so each piece stays understandable on its own
    (otherwise a row "| VDD | 1.4 | 3.6 | V |" loses the meaning of its columns).
    `count_tokens` defaults to the embedding model's tokenizer (tests pass a stub).
    """
    count_tokens = count_tokens or get_tokenizer().count_tokens
    lines = table_md.splitlines()
    if len(lines) <= 2:
        return [f"{prefix}\n{table_md}"]

    header, rows = lines[:2], lines[2:]
    pieces: list[str] = []
    current: list[str] = []

    def render(rows_: list[str]) -> str:
        return prefix + "\n" + "\n".join(header + rows_)

    for row in rows:
        candidate = current + [row]
        if current and count_tokens(render(candidate)) > max_tokens:
            pieces.append(render(current))
            current = [row]
        else:
            current = candidate
    if current:
        pieces.append(render(current))
    return pieces


def _is_skipped_section(heading: str) -> bool:
    heading = heading.lower()
    return any(s in heading for s in config.SKIP_SECTIONS)


def extract_table_chunks(doc: DoclingDocument, component: str, source: str) -> list[Document]:
    """One table -> one or more Markdown chunks, each prefixed with its context."""
    chunks: list[Document] = []
    current_heading = ""

    # iterate_items() walks the document in reading order, so the last section
    # heading seen before a table is the section the table belongs to.
    for item, _level in doc.iterate_items():
        if isinstance(item, (SectionHeaderItem, TitleItem)):
            current_heading = item.text.strip()
            continue
        if not isinstance(item, TableItem) or _is_skipped_section(current_heading):
            continue

        caption = item.caption_text(doc).strip()
        table_md = item.export_to_markdown(doc=doc).strip()
        if caption and table_md.startswith(caption):
            # The export starts with the caption; it is moved to the prefix instead.
            table_md = table_md[len(caption):].strip()
        table_md = _compact_markdown(table_md)
        if not table_md.strip():
            continue  # empty / unparsable table

        page = item.prov[0].page_no if item.prov else -1

        prefix = f"Component: {component}\nSection: {current_heading}\n"
        if caption:
            prefix += f"Table: {caption}\n"

        for piece in _split_markdown_table(prefix, table_md, config.MAX_CHUNK_TOKENS):
            chunks.append(Document(
                page_content=piece,
                metadata={
                    "source": source,
                    "component": component,
                    "page": page,
                    "chunk_type": "table",
                    "section": current_heading,
                    "pipeline": "docling",
                },
            ))
    return chunks


# ---------------------------------------------------------------------------
# 3. Text chunks
# ---------------------------------------------------------------------------
def extract_text_chunks(doc: DoclingDocument, component: str, source: str) -> list[Document]:
    """Split the text (tables excluded) with Docling's HybridChunker."""
    from docling.chunking import HybridChunker

    chunker = HybridChunker(tokenizer=get_tokenizer(), merge_peers=True)
    chunks: list[Document] = []

    for chunk in chunker.chunk(dl_doc=doc):
        labels = {it.label for it in chunk.meta.doc_items}
        if DocItemLabel.TABLE in labels:
            continue  # tables are already handled by extract_table_chunks()

        # contextualize() prepends the parent headings to the chunk text.
        text = chunker.contextualize(chunk=chunk).strip()
        if len(text) < 20:
            continue  # skip near-empty fragments (lone headings, page numbers...)

        page = next(
            (it.prov[0].page_no for it in chunk.meta.doc_items if it.prov),
            -1,
        )
        # Chroma metadata cannot hold lists -> join the heading path into a string.
        section = " > ".join(chunk.meta.headings or [])
        if _is_skipped_section(section):
            continue

        chunks.append(Document(
            page_content=f"Component: {component}\n{text}",
            metadata={
                "source": source,
                "component": component,
                "page": page,
                "chunk_type": "text",
                "section": section,
                "pipeline": "docling",
            },
        ))
    return chunks


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def load_docling_documents(data_dir: Path = config.DATA_DIR, only: str | None = None) -> list[Document]:
    all_chunks: list[Document] = []

    for pdf_path in sorted(data_dir.glob("*.pdf")):
        if only and pdf_path.name.lower() != only.lower():
            continue
        doc = convert_pdf(pdf_path)

        component = component_name(pdf_path)
        tables = extract_table_chunks(doc, component, pdf_path.name)
        texts = extract_text_chunks(doc, component, pdf_path.name)
        print(f"[docling] {pdf_path.name}: {len(tables)} table chunks, {len(texts)} text chunks")
        all_chunks.extend(tables + texts)

    return all_chunks


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", help="process a single file, e.g. tmp102.pdf")
    args = parser.parse_args()

    docs = load_docling_documents(only=args.only)
    print(f"\nTotal: {len(docs)} chunks")
    tables = [d for d in docs if d.metadata.get("chunk_type") == "table"]
    if tables:
        print("\n--- Sample table chunk ---")
        print(tables[0].metadata)
        print(tables[0].page_content[:1200])
