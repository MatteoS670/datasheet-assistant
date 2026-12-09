# Data

## Sources

Ten official datasheets from **Texas Instruments**, downloaded from ti.com.
They were chosen to cover different kinds of components and document styles:

- **I2C sensors and converters** (ADS1115, INA219, TMP102): address tables, register maps.
- **Analog parts** (NE555, LM317, LM358, µA78xx): many variants (A/B versions, voltage
  options) in the same tables, which makes questions harder.
- **Logic ICs** (SN74HC74, SN74LS00, SN5476): timing and switching tables.
- **One scanned datasheet** (SN5476, 1983): pages are images with no text layer.

| File | Component | TI document | Pages | Size | URL |
|---|---|---|---|---|---|
| `ads1115.pdf` | ADS1113/4/5 16-bit ADC, I2C | SBAS444E (rev. Dec 2024) | 57 | 2.5 MB | https://www.ti.com/lit/ds/symlink/ads1115.pdf |
| `ina219.pdf` | INA219 current/power monitor, I2C | SBOS448G (rev. Dec 2015) | 38 | 0.9 MB | https://www.ti.com/lit/ds/symlink/ina219.pdf |
| `lm317.pdf` | LM317 adjustable regulator | SLVS044Z (rev. Apr 2025) | 45 | 2.5 MB | https://www.ti.com/lit/ds/symlink/lm317.pdf |
| `lm358.pdf` | LMx58 / LM2904 dual op-amps | SLOS068 (rev. Oct 2024) | 68 | 4.0 MB | https://www.ti.com/lit/ds/symlink/lm358.pdf |
| `ne555.pdf` | xx555 precision timer | SLFS022K (rev. Mar 2026) | 39 | 2.2 MB | https://www.ti.com/lit/ds/symlink/ne555.pdf |
| `sn5476.pdf` | SN5476 / SN74LS76A dual J-K flip-flop (**scanned**) | SDLS121 (rev. Mar 1988) | 13 | 0.5 MB | https://www.ti.com/lit/ds/symlink/sn5476.pdf |
| `sn74hc74.pdf` | SNx4HC74 dual D flip-flop | SCLS094F (rev. Jun 2021) | 41 | 2.3 MB | https://www.ti.com/lit/ds/symlink/sn74hc74.pdf |
| `sn74ls00.pdf` | SNx400 / SNx4LS00 quad NAND | SDLS025D (rev. May 2017) | 40 | 1.7 MB | https://www.ti.com/lit/ds/symlink/sn74ls00.pdf |
| `tmp102.pdf` | TMP102 temperature sensor, I2C | SBOS397I (rev. Jun 2024) | 33 | 1.2 MB | https://www.ti.com/lit/ds/symlink/tmp102.pdf |
| `ua78.pdf` | µA78xx fixed regulators (7805...) | SLVS056P (rev. Jan 2015) | 28 | 0.7 MB | https://www.ti.com/lit/ds/symlink/ua78.pdf |
| **Total** | | | **402** | **18 MB** | |

**License.** The datasheets are copyright Texas Instruments. They are freely
downloadable from ti.com and are redistributed here unmodified, for
non-commercial educational use only (reference and evaluation), under
[TI's terms of use](https://www.ti.com/legal/terms-of-use.html). They contain
no personal or confidential data.

**Change from the specification.** The specification planned datasheets from
several manufacturers (ST, Espressif, Bosch). The final set uses Texas
Instruments only: TI provides stable direct download links (used by
`scripts/download_data.py`), and the set still mixes modern digital
datasheets, multi-variant tables and an old scanned document, which are the
difficulties the project is about.

## Getting the data

The PDFs are committed in `data/` (18 MB, below the 50 MB limit). To download
them again from the official URLs:

```bash
python scripts/download_data.py           # skips files already present
python scripts/download_data.py --force   # downloads everything again
```

## Preparation

```
data/*.pdf ──► Docling (layout model + TableFormer, OCR for scanned PDFs) ──► cache/<name>.json.gz
                                                                         └─► cache/<name>.md (preview)
cache ──► table chunks + text chunks ──► embeddings ──► Chroma "datasheets_docling"
data/*.pdf ──► PyPDFLoader ──► RecursiveCharacterTextSplitter ──► embeddings ──► Chroma "datasheets_baseline"
```

1. **Conversion** (`src/ingest_docling.py`, about 40 min on CPU for the 402
   pages). Docling is run with TableFormer in ACCURATE mode and cell matching
   to the PDF text layer. The result is cached as gzipped JSON (36 MB ->
   1.8 MB), committed so that the conversion does not have to be redone.
2. **Chunking.**
   - *Docling*: 789 chunks (279 table chunks, 510 text chunks). Each table is
     exported as Markdown, prefixed with the component, section heading and
     caption, and split by rows (header repeated) to stay under 450 tokens.
     Text goes through `HybridChunker` with the embedding model's tokenizer.
   - *Baseline*: 884 chunks of 1000 characters with 150 overlap, prefixed with
     the component name like the Docling chunks.
3. **Metadata** on every chunk: `source`, `component` (file name in upper
   case), `page`, `chunk_type` (`table` / `text`), `section`, `pipeline`.
4. **Indexing** (`src/index.py`): `BAAI/bge-small-en-v1.5` embeddings
   (normalized, cosine distance) in two Chroma collections.

## Quality issues and how they are handled

| Issue | Where | Handling |
|---|---|---|
| Scanned pages (no text layer) | SN5476 pages 2-6 and 11-12 (page 1 only has a header in text) | Detected automatically (pages with < 300 characters in the first half of the document) and converted with full-page OCR (Docling picks the installed engine, RapidOCR). PyPDF cannot read them. |
| OCR misreadings | SN5476, e.g. "5.75" read instead of "5.25" in one table | Not corrected (kept as a measured failure, see EVALUATION.md). |
| Contradictions inside a datasheet | TMP102: shutdown current "typically less than 0.15 µA" (section 6.4.3) and "less than 0.5 µA" (section 6.5.3.1) | Not corrected: the reference answer follows the *Electrical Characteristics* table (0.15 µA typ); see failure F8 in EVALUATION.md. |
| Identical table titles for different variants | SN5476: two "switching characteristics" tables, one for the '76 and one for the 'LS76A, with the same title | Not corrected: both chunks get the same context prefix and are confused (failure F7 in EVALUATION.md). |
| Ordering / packaging appendices (part numbers, tape-and-reel, package drawings) | All TI datasheets, last ~10 pages | Sections listed in `config.SKIP_SECTIONS` are dropped from the Docling index: they never answer an engineering question but pollute retrieval. |
| Table of contents parsed as a table | Most datasheets | Dropped (same mechanism). |
| Markdown padding and escaped pipes (`&#124;`) | Docling table export | Compacted before embedding (saves tokens). |
| Tables longer than the embedding model's 512-token window | Electrical Characteristics tables | Split by rows, header repeated in every piece. |
| Table structure errors (merged cells, shifted rows) | e.g. µA78 Absolute Maximum Ratings, TMP102, SN74LS00 | Not corrected by hand, so the evaluation reflects the real parser; analysed in EVALUATION.md. |
| Look-alike characters (µ / μ, – / -) | Both pipelines | Normalized in the evaluation's keyword matching. |
| `fontTools` warnings from pypdf on some fonts | Baseline | Harmless (text extraction works); silenced. |

## Evaluation data

`eval/questions.json` holds 39 questions written from these datasheets:
5 **dev** questions (used while tuning the prompt and the chunking) and 34
**test** questions (never used for tuning). Each one has a reference answer
checked in the PDF, the section where the answer is, its type (`table`,
`text`, `unanswerable`) and the keywords that identify a relevant chunk.
See [EVALUATION.md](EVALUATION.md) for how they were built.
