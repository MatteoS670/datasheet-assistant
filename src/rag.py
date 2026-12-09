"""Retrieval + generation (the LangChain RAG chain).

Quick test from the command line:
    python -m src.rag "What is the I2C address of the TMP102 when ADD0 is connected to GND?"
    python -m src.rag "What is the maximum input voltage of the LM317?" --pipeline baseline
"""
import argparse
import re
import sys
import time
from functools import lru_cache

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

import config
from src.index import get_vectorstore


# ---------------------------------------------------------------------------
# 1. Retrieval
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def known_components() -> tuple[str, ...]:
    """Component names available in data/ (file names in upper case)."""
    return tuple(sorted(p.stem.upper() for p in config.DATA_DIR.glob("*.pdf")))


def detect_components(question: str) -> list[str]:
    """Return the components explicitly named in the question.

    Matches the component name or one of its aliases (config.COMPONENT_ALIASES)
    as a whole token, case-insensitively: "tmp102" -> TMP102, "7805" -> UA78.
    """
    q = question.upper()
    found = []
    for comp in known_components():
        names = [comp] + config.COMPONENT_ALIASES.get(comp, [])
        if any(re.search(rf"(?<![A-Z0-9]){re.escape(n.upper())}(?![0-9])", q) for n in names):
            found.append(comp)
    return found


def retrieve(question: str, pipeline: str = "docling", k: int = config.TOP_K,
             component: str | None = None) -> list[Document]:
    """Return the k chunks closest to the question.

    `component` forces a datasheet (chosen in the UI). Otherwise, if
    config.AUTO_COMPONENT_FILTER is on, the components named in the question
    are used as a filter. Filtering avoids retrieving a similar-looking table
    from another component, a frequent cause of wrong answers.
    """
    components = [component] if component else (
        detect_components(question) if config.AUTO_COMPONENT_FILTER else []
    )
    if len(components) == 1:
        where = {"component": components[0]}
    elif len(components) > 1:
        where = {"component": {"$in": components}}
    else:
        where = None

    return get_vectorstore(pipeline).similarity_search(question, k=k, filter=where)


# ---------------------------------------------------------------------------
# 2. Prompt
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = """You are a datasheet assistant for electronic hardware engineers.
Answer the question using ONLY the datasheet excerpts given in the context.

Rules:
- If the answer is not in the context, reply exactly: "Not found in the datasheets."
  Never guess and never use outside knowledge.
- Give numerical values WITH their unit and, when relevant, whether they are
  Min, Typ or Max, plus the test conditions (supply voltage, temperature...).
- Pay attention to the table a value comes from: "Absolute Maximum Ratings"
  (stress limits, damage beyond them) are NOT "Recommended Operating
  Conditions" (normal use). Say which one you use.
- Markdown tables in the context: read the column header to know what each
  value means (e.g. MIN / TYP / MAX / UNIT).
- Several part variants may share one datasheet: say which variant the value applies to.
- Cite the excerpts you used with their number in brackets, e.g. [1] or [2][3].
- Be concise: answer first, then a short justification."""

HUMAN_PROMPT = """Context:
{context}

Question: {question}"""

PROMPT = ChatPromptTemplate.from_messages([("system", SYSTEM_PROMPT), ("human", HUMAN_PROMPT)])


def format_docs(docs: list[Document]) -> str:
    """Format the chunks for the prompt, each with a citable number.

    Example:
        [1] tmp102.pdf, page 12 (table, section: 7.5.4 Serial Bus Address)
        <content>
    """
    blocks = []
    for i, d in enumerate(docs, start=1):
        m = d.metadata
        header = f"[{i}] {m.get('source')}, page {m.get('page')} ({m.get('chunk_type')}"
        if m.get("section"):
            header += f", section: {m['section']}"
        header += ")"
        blocks.append(f"{header}\n{d.page_content}")
    return "\n\n".join(blocks)


# ---------------------------------------------------------------------------
# 3. LLM + chain
# ---------------------------------------------------------------------------
class LLMUnavailableError(RuntimeError):
    """Raised when Ollama cannot be reached or the model is not installed."""


@lru_cache(maxsize=4)
def get_llm(model: str | None = None):
    """Chat model served by Ollama. `model` defaults to config.OLLAMA_MODEL."""
    from langchain_ollama import ChatOllama

    return ChatOllama(
        model=model or config.OLLAMA_MODEL,
        base_url=config.OLLAMA_BASE_URL,
        temperature=0,   # factual and reproducible answers
        num_ctx=8192,    # Ollama's default context (2-4k tokens) is too small for 5+ chunks
    )


def _unreachable(exc: Exception) -> LLMUnavailableError:
    error = LLMUnavailableError(
        f"Cannot reach Ollama at {config.OLLAMA_BASE_URL}. Start it (Ollama app, or "
        "`ollama serve` in another terminal) and try again."
    )
    error.__cause__ = exc
    return error


def check_ollama(*models: str) -> None:
    """Fail fast, before a long run, if Ollama is down or a model is missing."""
    import httpx
    from ollama import Client

    try:
        installed = {m.model for m in Client(host=config.OLLAMA_BASE_URL).list().models}
    except (ConnectionError, httpx.HTTPError) as exc:
        raise _unreachable(exc)
    for name in models:
        if name not in installed and f"{name}:latest" not in installed:
            raise LLMUnavailableError(f"Model '{name}' is not installed in Ollama. Run `ollama pull {name}`.")


def invoke_llm(runnable, inputs, model: str | None = None):
    """Invoke an LLM chain, turning Ollama errors into one clear exception."""
    import httpx
    from ollama import ResponseError

    try:
        return runnable.invoke(inputs)
    # The ollama client raises ConnectionError for plain requests but lets
    # httpx.ConnectError through when streaming (what ChatOllama does).
    except (ConnectionError, httpx.ConnectError) as exc:
        raise _unreachable(exc)
    except ResponseError as exc:
        name = model or config.OLLAMA_MODEL
        raise LLMUnavailableError(
            f"Ollama error for model '{name}': {exc}. Is it installed? Run `ollama pull {name}`."
        ) from exc


def answer_question(question: str, pipeline: str = "docling", k: int = config.TOP_K,
                    component: str | None = None, model: str | None = None) -> dict:
    """Full pipeline: retrieve -> prompt -> LLM.

    Returns {"answer": str, "sources": list[Document],
             "timings": {"retrieval_s": float, "generation_s": float}}.
    Raises ValueError on an empty question and LLMUnavailableError when Ollama fails.
    """
    question = (question or "").strip()
    if not question:
        raise ValueError("The question is empty.")

    start = time.perf_counter()
    docs = retrieve(question, pipeline, k, component)
    retrieval_s = time.perf_counter() - start

    if not docs:
        return {"answer": "Not found in the datasheets. (No document indexed: run `python -m src.index`.)",
                "sources": [], "timings": {"retrieval_s": retrieval_s, "generation_s": 0.0}}

    start = time.perf_counter()
    chain = PROMPT | get_llm(model) | StrOutputParser()  # LCEL syntax
    answer = invoke_llm(chain, {"context": format_docs(docs), "question": question}, model)
    generation_s = time.perf_counter() - start

    return {"answer": answer, "sources": docs,
            "timings": {"retrieval_s": retrieval_s, "generation_s": generation_s}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("question")
    parser.add_argument("--pipeline", choices=["baseline", "docling"], default="docling")
    parser.add_argument("-k", type=int, default=config.TOP_K)
    parser.add_argument("--model", help=f"Ollama model (default: {config.OLLAMA_MODEL})")
    args = parser.parse_args()

    try:
        result = answer_question(args.question, args.pipeline, args.k, model=args.model)
    except (ValueError, LLMUnavailableError) as exc:
        sys.exit(f"Error: {exc}")

    print(result["answer"])
    t = result["timings"]
    print(f"\n(retrieval {t['retrieval_s']:.2f}s, generation {t['generation_s']:.1f}s)")
    print("\n--- Sources ---")
    print(format_docs(result["sources"])[:3000])
