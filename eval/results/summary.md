Test split, top-k = 5, LLM = `llama3.1:8b-instruct-q4_0`, judge = `llama3.1:8b-instruct-q4_0`, embeddings = `BAAI/bge-small-en-v1.5`.
Hardware: Intel64 Family 6 Model 186 Stepping 3, GenuineIntel (Windows), CPU only. Cost: 0 (all models run locally).

**Retrieval** (answerable questions only)

| Pipeline | Hit Rate@k (all) | Hit Rate@k (tables) | Hit Rate@k (text) | MRR |
|---|---|---|---|---|
| baseline | 62% (20/32) | 54% (14/26) | 100% (6/6) | 0.52 |
| docling | 84% (27/32) | 81% (21/26) | 100% (6/6) | 0.58 |

**Answer correctness** (LLM judge)

| Pipeline | All | Tables | Text | Unanswerable |
|---|---|---|---|---|
| baseline | 71% (24/34) | 65% (17/26) | 83% (5/6) | 100% (2/2) |
| docling | 76% (26/34) | 73% (19/26) | 83% (5/6) | 100% (2/2) |

**Latency** (seconds)

| Pipeline | Retrieval p50 | Retrieval p95 | Generation p50 | Generation p95 | Total p50 | Total p95 |
|---|---|---|---|---|---|---|
| baseline | 0.07 | 0.26 | 121.91 | 154.87 | 122.05 | 154.97 |
| docling | 0.06 | 0.13 | 104.55 | 160.60 | 104.61 | 160.67 |
