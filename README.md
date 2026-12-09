# Datasheet Assistant

A question-answering assistant for electronic component datasheets. Ask
*"What is the absolute maximum supply voltage of the NE555?"* or *"What is the
I2C address of the INA219 when A0 and A1 are grounded?"* and get a short answer
with its value, unit and conditions, citing the datasheet excerpts it comes from.

It is a Retrieval-Augmented Generation (RAG) system built around
**[Docling](https://github.com/docling-project/docling)**, a document parser
that keeps the structure of tables. In a datasheet, most facts live in tables
(Absolute Maximum Ratings, Electrical Characteristics, address tables...); a
naive PDF text extractor turns them into "text soup" where MIN / TYP / MAX
columns lose their meaning. The project measures that effect against a naive
PyPDF baseline.

Everything runs locally and for free: Ollama for the LLM, a Hugging Face
embedding model, Chroma for the vectors. No API key is needed.

## Results in short

Test split: 34 questions on 10 Texas Instruments datasheets (32 answerable + 2
unanswerable), top-k = 5. Details, latency and failure analysis in
[EVALUATION.md](EVALUATION.md).

| Pipeline | Retrieval Hit Rate@5 (all) | Hit Rate@5 (table questions) | Hit Rate@5 (text questions) | Answer correctness (LLM judge) | Generation p50 / p95 |
|---|---|---|---|---|---|
| Baseline (PyPDF) | 62% (20/32) | 54% (14/26) | 100% (6/6) | 71% (24/34) | 122 s / 155 s |
| **Docling** | **84% (27/32)** | **81% (21/26)** | 100% (6/6) | **76% (26/34)** | 105 s / 161 s |

Docling only makes a difference where it should: on questions whose answer is
in a table (+27 points of retrieval). The gain in final answers is smaller
(+5 points): with the right table in its context, the 8B LLM still misreads
dense tables or picks the wrong device variant. Retrieval takes < 0.3 s; the
cost is CPU-only generation (~2 min per answer). Cost: 0 (all local).

## Architecture

Source of the diagram: [docs/architecture.mmd](docs/architecture.mmd) (rendered below by GitHub).

```mermaid
flowchart LR
    subgraph Ingestion["Ingestion (offline)"]
        PDF[10 PDF datasheets<br/>data/] --> DL[Docling<br/>layout + TableFormer<br/>+ OCR if scanned]
        PDF --> PY[PyPDFLoader<br/>baseline]
        DL --> TC[Table chunks: Markdown<br/>+ component / section / caption prefix]
        DL --> HC[Text chunks:<br/>HybridChunker]
        PY --> RC[Recursive text chunks]
    end
    TC & HC --> EMB[bge-small-en-v1.5<br/>embeddings]
    RC --> EMB
    EMB --> DB[(Chroma<br/>docling + baseline<br/>collections)]
    subgraph Query["Query (online)"]
        Q[Question] --> UI[Streamlit UI / CLI]
        UI --> F[Component filter<br/>from the question]
        F --> R[Top-k retrieval]
        DB --> R
        R --> P[LangChain prompt<br/>numbered sources]
        P --> LLM[Ollama<br/>llama3.1 8B]
        LLM --> A[Answer + citations]
    end
```

Main design choices (justified in [EVALUATION.md](EVALUATION.md)):

- **Tables are their own chunks**, exported by Docling as Markdown and prefixed
  with `Component / Section / Table caption`. The section heading is what lets
  the retriever and the LLM tell *Absolute Maximum Ratings* from *Recommended
  Operating Conditions*. Large tables are split by rows, repeating the header
  row in every piece.
- **Text** is chunked with Docling's `HybridChunker` (heading-aware, token
  limit of the embedding model); TI's ordering/packaging appendices are dropped.
- **Scanned PDFs are detected** (no text layer in the first half of the pages)
  and converted with OCR; other PDFs skip OCR, which is slow and useless there.
- **The component named in the question** ("TMP102", "7805"...) is used as a
  metadata filter, so a similar table from another datasheet cannot be retrieved.
- **The baseline** uses the same embeddings, collection settings, prompt and
  LLM: only the parser changes, so the comparison is a clean ablation.

## Project structure

```
app.py                    Streamlit chat UI (entry point)
config.py                 all settings; read from environment variables / .env
src/ingest_docling.py     Docling conversion (cached), table and text chunking
src/ingest_baseline.py    PyPDFLoader + RecursiveCharacterTextSplitter (baseline)
src/index.py              embeddings + Chroma indexing (CLI)
src/rag.py                retrieval, prompt, LLM chain, error handling (CLI)
eval/questions.json       5 dev + 34 test questions with reference answers
eval/evaluate.py          hit rate, MRR, LLM-judged correctness, latency
eval/agreement.py         agreement between the LLM judge and manual verdicts
eval/check_questions.py   checks that every question is answerable from the chunks
scripts/download_data.py  downloads the 10 datasheets from ti.com
tests/                    pytest smoke tests (no LLM needed)
data/                     the 10 PDF datasheets (18 MB, see DATA.md)
cache/                    Docling output (gzipped JSON + Markdown previews)
docs/                     architecture diagram (Mermaid source)
```

## Installation

Requirements: **Python 3.12**, **[Ollama](https://ollama.com)**, about 10 GB of
disk (PyTorch, models) and 8 GB of RAM. Tested on Windows 11, CPU only.

```bash
git clone <this repository>
cd datasheet-assistant
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt   # exact versions of every package: requirements-lock.txt
copy .env.example .env            # optional (Linux/macOS: cp); the defaults work
ollama pull llama3.1:8b-instruct-q4_0
```

The first run downloads the embedding model (~130 MB) from Hugging Face.
Behind an antivirus or proxy that inspects HTTPS (e.g. AVG Web Shield), the
project uses the operating system's certificate store (`truststore`), so no
extra configuration is needed.

## Usage

1. **Build the index** (about 5 minutes on CPU). The PDFs and the Docling
   conversion are committed, so the slow conversion (~40 min) is skipped:

   ```bash
   python -m src.index --pipeline all --reset
   ```

   To redo the conversion from scratch, delete `cache/` first. To download
   the PDFs again: `python scripts/download_data.py --force`.

2. **Start Ollama** (the Ollama app, or `ollama serve`), then the chat UI:

   ```bash
   streamlit run app.py
   ```

   In the sidebar you can switch between the Docling and baseline pipelines,
   change k, and force a component. Each answer has a *Sources* panel showing
   the retrieved chunks (tables are rendered as tables).

3. **Command line**:

   ```bash
   python -m src.rag "What is the I2C address of the TMP102 when ADD0 is connected to GND?"
   python -m src.rag "What is the maximum input voltage of the LM317?" --pipeline baseline
   ```

4. **Evaluation** (about 2 h on CPU for both pipelines; `--retrieval-only` takes seconds):

   ```bash
   python -m eval.evaluate --retrieval-only
   python -m eval.evaluate                  # add --resume to continue an interrupted run
   python -m eval.agreement                 # after filling eval/results/review_*.csv
   ```

5. **Tests**: `python -m pytest`

## Configuration

All settings are in [config.py](config.py) and can be overridden with
environment variables or a `.env` file (see [.env.example](.env.example)):
`OLLAMA_MODEL`, `OLLAMA_BASE_URL`, `JUDGE_MODEL`, `EMBEDDING_MODEL`, `TOP_K`.

## Error handling

- Empty question: rejected with a message (UI and CLI).
- Ollama not running or model not installed: one clear message telling what
  to start or pull; the evaluation checks this before starting.
- Index not built: the UI tells you to run `python -m src.index`.
- Interrupted evaluation: results are saved after every question (`--resume`).
- Unanswerable question: the prompt makes the LLM answer "Not found in the
  datasheets." instead of guessing (2 test questions check this).

## Documentation

- [DATA.md](DATA.md): sources, licenses, preparation
- [EVALUATION.md](EVALUATION.md): method, results, baseline, failure analysis
- [AI_USAGE.md](AI_USAGE.md): AI tools used during the project
- [VIDEO.md](VIDEO.md): demo video
