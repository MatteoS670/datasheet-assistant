"""Indexing: chunks -> embeddings -> Chroma.

One Chroma collection per pipeline ("docling" and "baseline"), both stored in
the same chroma_db/ folder, with the same embedding model, so the evaluation
only measures the effect of the parser.

Usage:
    python -m src.index --pipeline baseline --reset
    python -m src.index --pipeline docling --reset
    python -m src.index --pipeline all --reset
"""
import argparse
from functools import lru_cache

from langchain_core.documents import Document

import config

BATCH_SIZE = 64


@lru_cache(maxsize=1)
def get_embeddings():
    """Embedding model, loaded once per process (it takes a few seconds)."""
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(
        model_name=config.EMBEDDING_MODEL,
        # Normalized vectors + cosine distance is what BGE models are trained for.
        encode_kwargs={"normalize_embeddings": True},
        # BGE expects an instruction in front of short search queries (not passages).
        query_encode_kwargs={"normalize_embeddings": True, "prompt": config.EMBEDDING_QUERY_PROMPT},
    )


@lru_cache(maxsize=2)
def get_vectorstore(pipeline: str):
    """Open (or create) the Chroma collection of the given pipeline."""
    from langchain_chroma import Chroma

    if pipeline not in config.COLLECTIONS:
        raise ValueError(f"unknown pipeline: {pipeline!r} (expected one of {list(config.COLLECTIONS)})")
    return Chroma(
        collection_name=config.COLLECTIONS[pipeline],
        embedding_function=get_embeddings(),
        persist_directory=str(config.CHROMA_DIR),
        collection_metadata={"hnsw:space": "cosine"},
    )


def build_index(pipeline: str, docs: list[Document], reset: bool = False) -> None:
    """Embed `docs` and add them to the pipeline's collection."""
    vs = get_vectorstore(pipeline)
    if reset:
        # Without a reset, re-running the script would duplicate every chunk.
        vs.reset_collection()

    for start in range(0, len(docs), BATCH_SIZE):
        batch = docs[start:start + BATCH_SIZE]
        vs.add_documents(batch)
        print(f"[index] {pipeline}: {min(start + BATCH_SIZE, len(docs))}/{len(docs)}", end="\r", flush=True)
    print()


def load_chunks(pipeline: str) -> list[Document]:
    if pipeline == "baseline":
        from src.ingest_baseline import load_baseline_documents
        return load_baseline_documents()
    if pipeline == "docling":
        from src.ingest_docling import load_docling_documents
        return load_docling_documents()
    raise ValueError(f"unknown pipeline: {pipeline}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pipeline", choices=["baseline", "docling", "all"], default="all")
    parser.add_argument("--reset", action="store_true", help="empty the collection before indexing")
    args = parser.parse_args()

    pipelines = ["baseline", "docling"] if args.pipeline == "all" else [args.pipeline]
    for p in pipelines:
        chunks = load_chunks(p)
        build_index(p, chunks, reset=args.reset)
        print(f"[index] {p}: {len(chunks)} chunks indexed in '{config.COLLECTIONS[p]}'")
