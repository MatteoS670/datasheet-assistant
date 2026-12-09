"""Central configuration (paths, models, RAG parameters).

Everything that may change between two experiments lives here, so there are
no "magic values" scattered across the code.
"""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# Windows without Developer Mode cannot create symlinks in the Hugging Face
# cache; it still works (files are copied), so silence the warning.
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")


def _env(name: str, default: str) -> str:
    """Environment variable, or the default when it is unset OR empty
    (.env.example lists the names without values)."""
    return os.getenv(name) or default


# Use the operating system's certificate store for HTTPS (model downloads from
# Hugging Face). Needed when an antivirus or proxy inspects HTTPS traffic
# (e.g. AVG Web Shield), whose root certificate is trusted by Windows but not
# by Python's bundled certificates.
try:
    import truststore

    truststore.inject_into_ssl()
except ImportError:
    pass

# --- Paths ------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"            # the PDF datasheets
CACHE_DIR = ROOT / "cache"          # Docling outputs as JSON (avoids re-parsing)
CHROMA_DIR = ROOT / "chroma_db"     # persisted vector database
EVAL_DIR = ROOT / "eval"

# --- Models -----------------------------------------------------------------
EMBEDDING_MODEL = _env("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
# Instruction recommended by BGE for short retrieval queries (not used for passages).
EMBEDDING_QUERY_PROMPT = "Represent this sentence for searching relevant passages: "
OLLAMA_MODEL = _env("OLLAMA_MODEL", "llama3.1:8b-instruct-q4_0")
OLLAMA_BASE_URL = _env("OLLAMA_BASE_URL", "http://localhost:11434")
# The evaluation judge stays the same when the answering model changes, so
# different LLMs are graded the same way.
JUDGE_MODEL = _env("JUDGE_MODEL", "llama3.1:8b-instruct-q4_0")

# --- RAG parameters ---------------------------------------------------------
TOP_K = int(_env("TOP_K", "5"))
CHUNK_SIZE = 1000       # in characters (baseline splitter)
CHUNK_OVERLAP = 150
MAX_CHUNK_TOKENS = 450  # bge-small accepts at most 512 tokens: keep a margin

# Docling only: sections dropped from the index. TI datasheets end with several
# pages of ordering / packaging / tape-and-reel tables that never answer an
# engineering question but pollute retrieval (lots of part numbers and pins).
SKIP_SECTIONS = (
    "package option addendum",
    "packaging information",
    "tape and reel",
    "package materials information",
    "orderable",
    "revision history",
    "important notice",
    "table of contents",
    "all dimensions are nominal",
)

# A PDF is treated as scanned (-> OCR enabled) when at least this fraction of
# the pages in its first half has almost no text layer.
SCANNED_PAGE_RATIO = 0.25

# When the question names a component (e.g. "TMP102", "7805"), restrict the
# search to that datasheet. Keys are component names (PDF file name, upper case);
# values are extra names that also identify it in a question.
AUTO_COMPONENT_FILTER = True
COMPONENT_ALIASES = {
    "UA78": ["7805", "78XX", "UA7805", "7812", "7815"],
    "SN74LS00": ["74LS00", "7400"],
    "SN74HC74": ["74HC74"],
    "SN5476": ["7476", "74LS76", "54LS76"],
}

# One Chroma collection per pipeline -> baseline vs Docling comparison
COLLECTIONS = {
    "docling": "datasheets_docling",
    "baseline": "datasheets_baseline",
}
