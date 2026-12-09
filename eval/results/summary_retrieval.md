Test split, top-k = 5, LLM = `llama3.1:8b-instruct-q4_0`, judge = `llama3.1:8b-instruct-q4_0`, embeddings = `BAAI/bge-small-en-v1.5`.
Hardware: Intel64 Family 6 Model 186 Stepping 3, GenuineIntel (Windows), CPU only. Cost: 0 (all models run locally).

**Retrieval** (answerable questions only)

| Pipeline | Hit Rate@k (all) | Hit Rate@k (tables) | Hit Rate@k (text) | MRR |
|---|---|---|---|---|
| baseline | 62% (20/32) | 54% (14/26) | 100% (6/6) | 0.52 |
| docling | 84% (27/32) | 81% (21/26) | 100% (6/6) | 0.58 |

**Latency** (seconds)

| Pipeline | Retrieval p50 | Retrieval p95 | Generation p50 | Generation p95 | Total p50 | Total p95 |
|---|---|---|---|---|---|---|
| baseline | 0.07 | 0.18 | n/a | n/a | 0.07 | 0.18 |
| docling | 0.07 | 0.11 | n/a | n/a | 0.07 | 0.11 |
