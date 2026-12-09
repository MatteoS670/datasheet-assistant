"""Baseline pipeline: naive text extraction with LangChain's PyPDFLoader.

This is the "dumb" reference point for the evaluation. PyPDF reads the text
line by line and loses the table structure (Min / Typ / Max columns end up
mixed together), which is exactly what the evaluation should demonstrate.

Quick test:
    python -m src.ingest_baseline
"""
import logging
import warnings
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

import config

# langchain-community prints a deprecation warning on import; it is harmless here.
warnings.filterwarnings("ignore", category=DeprecationWarning, module="langchain_community")
from langchain_community.document_loaders import PyPDFLoader  # noqa: E402

# pypdf logs a noisy "fontTools is required..." message for some TI fonts; text extraction still works.
logging.getLogger("pypdf").setLevel(logging.ERROR)


def component_name(pdf_path: Path) -> str:
    """Component name derived from the file name, e.g. 'tmp102.pdf' -> 'TMP102'."""
    return pdf_path.stem.upper()


def load_baseline_documents(data_dir: Path = config.DATA_DIR) -> list[Document]:
    """Load every PDF in `data_dir` and return a flat list of text chunks.

    Each chunk carries the metadata:
        source     : file name (e.g. "tmp102.pdf")
        component  : component name (e.g. "TMP102")
        page       : 1-indexed page number (human readable)
        chunk_type : always "text" (the baseline cannot tell tables apart)
        section    : always "" (the baseline has no notion of headings)
        pipeline   : "baseline"
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
    )
    chunks: list[Document] = []

    for pdf_path in sorted(data_dir.glob("*.pdf")):
        # One Document per page; metadata["page"] is 0-indexed.
        pages = PyPDFLoader(str(pdf_path)).load()
        page_chunks = splitter.split_documents(pages)

        component = component_name(pdf_path)
        for chunk in page_chunks:
            # Chroma only accepts str / int / float / bool metadata values, so we
            # rebuild a clean metadata dict instead of keeping PyPDF's extra fields.
            chunk.metadata = {
                "source": pdf_path.name,
                "component": component,
                "page": int(chunk.metadata.get("page", 0)) + 1,
                "chunk_type": "text",
                "section": "",
                "pipeline": "baseline",
            }
            # Same prefix as the Docling pipeline, so the comparison only
            # measures the effect of the parser.
            chunk.page_content = f"Component: {component}\n{chunk.page_content}"

        chunks.extend(page_chunks)
        print(f"[baseline] {pdf_path.name}: {len(pages)} pages -> {len(page_chunks)} chunks")

    return chunks


if __name__ == "__main__":
    docs = load_baseline_documents()
    print(f"\nTotal: {len(docs)} chunks")
    if docs:
        # Look at a chunk coming from a table: you will see the "text soup".
        sample = docs[min(10, len(docs) - 1)]
        print("\n--- Sample chunk ---")
        print(sample.metadata)
        print(sample.page_content[:800])
