# Evaluation

**Question.** Does structure-aware parsing with Docling make a datasheet RAG
system better than naive text extraction, and where does it still fail?

**Ablation.** Two pipelines that differ **only in the parser**: same 10 PDFs,
same embedding model (`BAAI/bge-small-en-v1.5`), same Chroma settings, same
component filter, same k = 5, same prompt, same LLM (`llama3.1:8b-instruct-q4_0`
via Ollama, temperature 0).

| | Baseline | Docling |
|---|---|---|
| Parser | LangChain `PyPDFLoader` (pypdf) | Docling (layout model + TableFormer, OCR for scanned PDFs) |
| Chunking | `RecursiveCharacterTextSplitter`, 1000 chars / 150 overlap | One Markdown chunk per table (split by rows if > 450 tokens) + `HybridChunker` for text |
| Context in chunks | Component name | Component name + section heading + table caption |
| Chunks | 884 | 789 |

## 1. Test set

`eval/questions.json`: **34 test questions** + 5 dev questions, on the 10
datasheets described in [DATA.md](DATA.md).

| Type | Test questions | What it checks |
|---|---|---|
| `table` | 26 | Answer in a table: ratings, electrical/switching characteristics, address and register tables |
| `text` | 6 | Answer in prose or a bullet list (features, mode descriptions) |
| `unanswerable` | 2 | No answer in the corpus (LM317 has no I2C; BME280 is not in the corpus): the system must say so |

How the set was built:

- Each question has a **reference answer read in the PDF**, the section where
  it is, and **expected keywords**: short strings that only appear in the
  chunk holding the answer (e.g. `1000000` for the INA219 address,
  `"recommended operating", "4.5", "16"` for the NE555 supply range).
- Many questions are deliberately hard for a datasheet reader: **rating
  traps** (the NE555 recommended supply is 4.5–16 V but its absolute maximum
  is 18 V), **variant traps** (LM358 vs LM358B, µA7805 vs µA7824, NE555 vs
  SE555 in the same table), multi-column tables (MIN / TYP / MAX + test
  conditions), and one scanned datasheet (SN5476).
- **Dev / test split.** The 5 dev questions were used while developing the
  prompt and the chunking. The 34 test questions were written afterwards and
  were not used to tune anything: their results are the ones reported here.
  `python -m eval.check_questions` only verified that each question's keywords
  exist in the corpus, before any result was looked at.

## 2. Metrics

| Metric | Definition |
|---|---|
| **Hit Rate@5** | Share of answerable questions for which at least one of the 5 retrieved chunks is relevant: right component **and** all expected keywords (case-insensitive, whitespace and look-alike characters normalized). |
| **MRR** | Mean of 1/rank of the first relevant chunk (0 if none): rewards putting the right chunk first. |
| **Answer correctness** | An LLM judge (`llama3.1:8b-instruct-q4_0`, fixed whatever model answers) compares the answer with the reference: same values and units; giving only the typical or only the maximum of a "typ / max" pair is accepted, extra correct details too. The judge sees the answer **without its justification**, writes both values, then its verdict. "Not found" answers are graded by a fixed rule: correct only for unanswerable questions (see *Judge reliability*). |
| **Judge agreement** | Share of judge verdicts that match a manual verdict (at least 10 checked by hand, `python -m eval.agreement`). |
| **Latency** | Median (p50) and 95th percentile (p95) of retrieval time, generation time and total time per question, after a warm-up call. |
| **Cost** | 0: every model runs locally. Hardware: Intel Core (Intel64 Family 6 Model 186), Windows 11, CPU only, no GPU. |

Commands: `python -m eval.evaluate` (full run, ~2.5 h on this CPU),
`python -m eval.evaluate --rejudge` (grade the saved answers again, ~15 min),
`python -m eval.evaluate --retrieval-only` (a few seconds),
`python -m eval.agreement`.

## 3. Results

### Retrieval (test split, answerable questions, k = 5)

| Pipeline | Hit Rate@5 (all) | Hit Rate@5 (tables) | Hit Rate@5 (text) | MRR |
|---|---|---|---|---|
| Baseline (PyPDF) | 62% (20/32) | 54% (14/26) | 100% (6/6) | 0.52 |
| **Docling** | **84% (27/32)** | **81% (21/26)** | 100% (6/6) | **0.58** |

- On **text** questions both pipelines are perfect: parsing does not matter
  when the answer is in a sentence.
- On **table** questions Docling finds the right chunk for 21/26 questions
  against 14/26 for the baseline (+27 points). Question by question: Docling
  finds 8 that the baseline misses (t02, t04, t05, t08, t15, t21, t24, t26),
  the baseline finds 1 that Docling misses (t16, see F2), and 4 are missed by
  both (t06, t11, t20, t22).
- The keyword metric makes two mistakes on Docling, in opposite directions:
  **t22** is a false negative (F5) and **t26** a false positive (F7: the
  retrieved table is the one of another variant). They cancel out: 27/32 is
  also the number of questions with a truly relevant chunk.
- **t26** (SN5476, scanned page without text layer) is impossible for the
  baseline. Docling's OCR makes the page readable, but the retriever returned
  the wrong one of two identically titled tables (F7).

### Answer correctness (test split)

| Pipeline | All | Tables | Text | Unanswerable |
|---|---|---|---|---|
| Baseline (PyPDF) | 71% (24/34) | 65% (17/26) | 83% (5/6) | 100% (2/2) |
| **Docling** | **76% (26/34)** | **73% (19/26)** | 83% (5/6) | 100% (2/2) |

- The gain in **answers** (+5 points, +8 on tables) is much smaller than the
  gain in **retrieval** (+22 points, +27 on tables). Question by question,
  Docling answers 5 questions the baseline gets wrong (t04, t08, t10, t15,
  t23), the baseline answers 3 that Docling gets wrong (t09, t16, t25), and
  5 are wrong for both (t11, t13, t24, t26, t27).
- **Retrieval is no longer the bottleneck for Docling.** Of its 27 hits, 5
  end in a wrong answer (t09, t13, t24, t25, t27): the right table is in the
  context, and the 8B model misreads it or takes the row of another device
  variant (F6). Conversely, 3 Docling "misses" are answered correctly from
  prose or another table (t06, t20, t22).
- The baseline also gets answers right without a keyword hit (t02, t05, t06,
  t20, t21, t22): its 1000-character chunks often contain the value with a
  different wording than the expected keywords.
- Both pipelines refuse correctly on the 2 unanswerable questions and never
  invent an I2C address for the LM317 or a BME280 value.

**Judge reliability.** The first version of the judge (one-word reply,
full answer with its justification) graded **all 54 answers CORRECT**,
including "26 V" for a reference of 6 V. Asked about the bare value, the same
model said INCORRECT: it was convinced by the answer's own justification
("the datasheet states..."). Two changes fixed it: the judge only sees the
first paragraph of the answer (the value, without the justification) and must
write the reference value and the candidate value before its verdict; and
"Not found" answers are graded by a fixed rule, because the judge still
accepted "Not found" against references that give a value. All saved answers
were graded again (`--rejudge`); the answers themselves were not regenerated.
Each verdict and the judge's reasoning are in `eval/results/review_*.csv`.

**Manual check of the judge: 11/12 verdicts agree (92%)** (`python -m eval.agreement`).
I checked 12 verdicts by hand against the PDFs (9 Docling, 3 baseline,
chosen to include wrong answers, variant traps and borderline cases), without
looking at the judge's verdict first (`python -m eval.manual_review`). The
only disagreement is **Docling t27** (TMP102 shutdown current, see F8): the
judge graded the answer incorrect because it gives two values; I counted it
correct because both values are in the datasheet, which contradicts itself.
On the 11 other rows, including the wrong answers caused by variant confusion
(t13, t24, t25) and the "Not found" despite a retrieved table (t09), the
judge agreed with me. 12 verdicts is a small sample: the correctness numbers
above should be read with a margin of a few questions.

### Latency (seconds, CPU only)

| Pipeline | Retrieval p50 | Retrieval p95 | Generation p50 | Generation p95 | Total p50 | Total p95 |
|---|---|---|---|---|---|---|
| Baseline (PyPDF) | 0.07 | 0.26 | 121.91 | 154.87 | 122.05 | 154.97 |
| Docling | 0.06 | 0.13 | 104.55 | 160.60 | 104.61 | 160.67 |

Retrieval is negligible; the cost is the 8B LLM running on CPU. The one-off
Docling conversion of the 402 pages takes about 40 minutes on the same CPU
(about 6 s per page, 12 s per page with OCR), which is why it is cached.

## 4. Failure analysis

Every case below comes from the test run; the retrieved chunks are in
`eval/results/results_<pipeline>.json` and the parsed tables in `cache/*.md`.

### F1. A table parsing error hides the answer: µA7805 absolute maximum input voltage (t11)

*Both pipelines miss it.* The answer (35 V; 40 V only for the µA7824C) is in
the *Absolute Maximum Ratings* table, which TableFormer parsed wrongly: the
two rows "µA7824C" and "All others" were merged into one cell, and so were
their values:

```
| Vl | Input voltage | μA7824C All others | | 40 35 | V |
```

On top of that, the table never mentions "7805" (only "All others"), while
the question does: the retriever ranks the five *Electrical Characteristics -
uA7805/7808/...* tables first, whose section prefix matches the question.
**Two causes add up:** a structure error by the parser, and a vocabulary gap
between the question and the relevant table. Possible fixes: hybrid search
(BM25 on "absolute maximum"), or query rewriting that maps "uA7805" to its
family ("uA78xx").

### F2. Splitting a long table creates look-alike chunks: INA219 bus voltage range (t16)

The INA219 *Electrical Characteristics* table is too long for the embedding
model (512 tokens), so it is split into pieces that **all start with the same
prefix and header row** (by design, so each piece stays readable). The
retriever returned two pieces of this table at ranks 2 and 3, but not the one
holding the `BRNG = 1 / BRNG = 0` rows: the pieces look alike to the
embedding model, and the difference (two rows) is diluted. A text chunk from
*9.2.1 Design Requirements* mentioning "BRNG = 0 (VBUS range = 16 V)" was
retrieved at rank 5, which gives only half the answer. Possible fixes: a
reranker (cross-encoder) on the top 20, or adding the row labels of each
piece to its prefix.

### F3. Prose outranks the table: LM317 adjustment pin current (t06), ADS1115 supply current (t20)

For "What is the adjustment pin current of the LM317?", Docling retrieved five
**text** chunks (*Overview*, *Description*, *Normal Operation*, application
circuits) that talk about the ADJ pin, but not the *Electrical
Characteristics* table that holds the value (50 µA typ, 100 µA max). Same for
the ADS1115 supply current: *Features*, *Description*, *Applications* are
retrieved. Short prose chunks about the right topic are semantically closer to
a short question than a dense table with 20 parameters, and nothing in the
pipeline favours tables for numeric questions. The baseline fails these two
questions too. Possible fixes: retrieve tables and text separately (e.g. 3 + 2
chunks), or a reranker.

### F4. Parsing errors in retrieved tables can mislead the LLM (t25, SN5476)

Some tables are found but slightly wrong after parsing:

- **SN74LS00, *Absolute Maximum Ratings*** (t25, retrieved at rank 2): the
  row "Input voltage, SNx4LS00: 7 V" was merged with the next row:
  `| Junction temperature, TJ | SNx4LS00 | 7 150 | °C |`. The correct value
  (7 V) is still there, but attached to the wrong parameter.
- **SN5476** (scanned, OCR): in the *SN74LS76A recommended operating
  conditions* the OCR read "5 5.75" instead of "5 5.25" for VCC.
- **TMP102, *Absolute Maximum Ratings***: the MIN and MAX columns were merged
  (`| Voltage at SCL, SDA and ADD0 | -0.5 4 | V |`).

Docling is much better than PyPDF on tables, but not perfect: TableFormer
errors are concentrated in tables with merged cells or multi-row headers, and
OCR errors in old scans. **They do mislead the LLM:** on t25 Docling answered
5.5 V (the input voltage of the *SNx400 / SNx4S00* variants, the row next to
it) instead of 7 V, while the baseline, whose text kept the row intact,
answered correctly.

### F5. A limit of the metric: correct chunk at rank 1, counted as a miss (t22)

For "What is the default conversion rate of the TMP102?", Docling's chunk #1
says *"The default rate is 4 Hz"* and chunk #3 is the *Conversion Rate
Settings* table with `| 1 | 0 | 4 Hz (default) |`. Both answer the question,
but the expected keyword (`cr1 = 1, cr0 = 0`, copied from the *Electrical
Characteristics* table) is in neither, so the question counts as a miss.
Keyword-based hit rate **underestimates** retrieval when the answer appears in
several places. The test set was not edited after seeing results, so the
number is reported as is; with this label fixed Docling's hit rate would be
28/32 (88%). This is also why answer correctness is measured separately.

### F6. Right table, wrong reading: the LLM is the bottleneck (t09, t13, t24)

With the relevant table in its context, the 8B model still gets 5 Docling
questions wrong. Two patterns:

- **Variant confusion.** One TI datasheet often covers several devices in the
  same table. t13 (LM358 absolute maximum supply): the table has a row
  `LM358B ... | ±20 or 40 V` and a row `LM358 ... | ±16 or 32 V`; Docling's
  answer was "±32 V", a mix of the two. t24 (SN74LS00 tPLH): the
  *SNx4S00* table (rank 2, `tPLH ... 4.5 ns`) came before the *SNx4LS00* table
  (rank 3, `9 / 15 ns`), and the model answered 4.5 ns: "S00" and "LS00" are
  one letter apart.
- **Needle in a dense table.** t09 (µA7805 dropout voltage at 1 A): the table
  at **rank 1** has the row `| Dropout voltage | IO = 1 A | 25°C | | 2 | | V |`,
  yet the answer was "Not found in the datasheets." The row is near the end
  of a dense table with more than a dozen rows; the baseline, with the same
  value in a shorter text chunk, answered 2 V.

Possible fixes: put the variant name in each table row of the chunk (not only
in the section heading), ask the model to quote the row it used before
answering, or a larger model (see section 5).

### F7. Two tables with the same title: SN5476 maximum clock frequency (t26)

The scanned SN5476 datasheet has two tables titled exactly *"switching
characteristics, VCC = 5 V, TA = 25°C (see note 3)"*: one for the '76
(`fmax 15 / 20 MHz`) and one for the 'LS76A (`fmax 30 / 45 MHz`). The device
name is only in a heading two pages earlier, which OCR read as a separate
fragment (`## 'LS76A`), so both chunks get the same context prefix. The
retriever returned the 'LS76A table, which contains the keywords `fmax` and
`20` (in a tPLH row): **a false positive of the metric**, and the LLM answered
45 MHz. On old scanned datasheets, section headings do not identify the
device, so the context prefix that helps everywhere else does not help here.

### F8. The source contradicts itself: TMP102 shutdown current (t27)

Docling answered "typically less than 0.15 µA [1] or typically less than
0.5 µA [2]". Both sentences are in the datasheet: section *6.4.3 Shutdown
Mode* says 0.15 µA and section *6.5.3.1 Shutdown Mode* says 0.5 µA (the
*Electrical Characteristics* table gives 0.15 µA typical, 0.35 µA maximum).
The model faithfully reported both chunks it was given. The judge graded the
answer incorrect because it does not commit to a value; on manual check I
counted it correct, since it reports the source faithfully (the only
judge/manual disagreement). A RAG system is only as consistent as its
sources; a better answer would point out the
contradiction and prefer the characteristics table.

## 5. Ambition: LLM comparison

> Pending: same Docling pipeline, answering model changed
> (`python -m eval.evaluate --pipeline docling --model llama3.2:3b`), judge unchanged.

| Answering LLM | Size | Correctness (all) | Generation p50 | Generation p95 |
|---|---|---|---|---|
| llama3.1:8b-instruct-q4_0 | 8B, 4.7 GB | 76% (26/34) | 104.55 s | 160.60 s |
| llama3.2:3b | 3B, 2.0 GB | pending | pending | pending |

## 6. What worked and what did not

- **Worked:** table chunks with a section prefix (+27 points of hit rate on
  table questions); the component filter; automatic OCR for the scanned
  datasheet; caching the conversion.
- **Did not work / limits:** long tables split into similar pieces (F2);
  dense tables lose against prose for short questions (F3); parser errors
  on merged cells (F1, F4); the 8B LLM misreads retrieved tables and confuses
  device variants (F6, F7), which caps the end-to-end gain at +5 points;
  keyword-based relevance labels are brittle in both directions (F5, F7);
  a small LLM judge is easily fooled by the answer's justification (fixed,
  see *Judge reliability*); CPU-only generation is slow (~2 min per answer).
- **Next steps:** hybrid BM25 + vector search, a cross-encoder reranker,
  separate table/text retrieval quotas, variant names in table rows, a larger
  answering model on a GPU.
