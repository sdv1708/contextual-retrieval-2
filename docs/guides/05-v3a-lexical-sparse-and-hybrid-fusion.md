# Stage V3a Study Guide — Lexical Sparse (`bm25s`) & Hybrid Fusion (RRF vs. Weighted Linear)

A simple, plain-English guide to **Stage V3a** (Issue #5) designed so you can understand every concept quickly and defend your engineering decisions clearly in interviews.

---

## 1. Key Terms Explained Simply (Read This First)

Before looking at code or numbers, here is what every term means in everyday language:

- **Chunk**: A small piece of a **Document** (e.g., a few paragraphs of a tutorial or a function from a source file). Search works on Chunks.
- **Dense Vector**: A fixed-size list of numbers (e.g., 1,024 decimals from `voyage-context-4`) representing the *meaning* of a Chunk. Great when two texts mean the same thing using different words ("session timeout" vs. "auth expiry").
- **Sparse Vector**: A list of mostly zeros, stored as `(word_id, weight)` pairs for only the words that actually appear in a Chunk. Great for exact keywords, error codes, and function names (`WideLife`, `zx9_err_code_4091`).
- **BM25 (`bm25s`)**: The classic, battle-tested keyword scoring formula used by search engines like Elasticsearch and Lucene. `bm25s` is a very fast Python library for BM25. It scores a word match using three common-sense ideas:
  1. **TF (Term Frequency with saturation, `k1 = 1.5`)**: Mentioning a query word twice is better than once, but mentioning it 50 times is *not* 50× better—gains flatten out.
  2. **IDF (Inverse Document Frequency)**: Rare words (`ossockopt`) matter way more than common words (`function`, `return`). We use `method="lucene"`, which guarantees every weight is strictly positive.
  3. **Length Normalization (`b = 0.75`)**: A short chunk that mentions a word twice is more focused than a huge chunk that mentions it twice.
- **Candidate Pool**: The initial shortlist of top-$N$ Chunks (we use `50`) pulled from the index before combining lists or projecting to the final top-10.
- **Fusion Strategy**: The math rule that merges the Dense shortlist and the BM25S shortlist into one combined ranked list. We implemented and compared two:
  1. **RRF (Reciprocal Rank Fusion)**: Ignores raw scores and only looks at *rank positions* (`#1`, `#2`, `#3`...). Each list gives a Chunk $\frac{1}{k + \text{rank}}$ (default `k = 60`), and we add the two numbers together.
  2. **Weighted Linear Fusion**: Rescales each list's raw scores into the same `0.0` to `1.0` range (**min-max normalization**) and takes a weighted average, e.g., $0.70 \times \text{dense} + 0.30 \times \text{sparse}$.
- **Deterministic Tie-Breaking**: When two Chunks end up with the exact same score, we always break ties alphabetically by `chunk_id` (`(-score, chunk_id)`). That way, results never randomly flicker between runs.
- **MaxP Parent-Document Deduplication**: On `BRIGHT/pony` (where answers are full **Documents**, not single Chunks), multiple Chunks from the same page might show up in the top 50. MaxP keeps only each Document's *highest-scoring Chunk* so one long page cannot hog multiple top-10 slots.
- **Retrieval Metrics**:
  - **Hit@1**: Did the very first result (`#1`) match a correct answer? (`1.0` or `0.0` per query, then averaged.)
  - **Recall@1 / @5 / @10**: What *fraction* of all correct answers for a query appeared in the top 1, 5, or 10? (If a query has 5 correct docs and `#1` is right, `Hit@1 = 1.0`, `Recall@1 = 1/5 = 0.20`.)
  - **MRR@10**: How high did the *first* correct answer land? (`1.0` for `#1`, `0.5` for `#2`, `0.33` for `#3`, `0.0` if missed in top 10.)
  - **NDCG@10**: Overall ranking quality across the top 10—rewards putting *all* correct answers as close to `#1` as possible.

---

## 2. The Story So Far: Why Stage V3a Exists

Each stage in this project changes **one thing at a time** so we can see what actually helps:

```text
V0 (Baseline)  : Raw Chunks ──▶ voyage-4 (Dense only)
V1 (Anthropic) : LLM writes summary per Chunk ──▶ voyage-4 (Dense only, pricey)
V2 (Native)    : Whole Document sent together ──▶ voyage-context-4 (Dense only, 4–6× cheaper)
V3a (Hybrid)   : Dense Vectors (from V0/V1/V2) + bm25s Sparse Vectors ──▶ Qdrant Hybrid ──▶ RRF or Linear
```

At the end of Stage V2, we noticed a super clear pattern:
- On hard reasoning queries (`BRIGHT/pony`), V2 crushed V0 (`+56.5%` NDCG@10) and beat V1 on every metric at 3.8× lower cost.
- On exact code lookups (`Direct Codebase`), V2 matched V1's top-10 recall (`94.0%`), **but slightly softened rank-1 precision (`MRR@10`)** because document-level attention blurred some exact symbol names.

**Hypothesis for Stage V3a:** Adding fast, local `bm25s` keyword matching alongside V2's semantic embeddings should recover exact-symbol precision on code lookups *and* boost top-rank precision on reasoning—for **\$0.00 extra API cost**.

---

## 3. How Stage V3a Works Under the Hood (Simply Explained)

### A. Putting Exact `bm25s` Scores Inside Local Qdrant ([sparse.py](../../src/contextual_retrieval/sparse.py), [index.py](../../src/contextual_retrieval/index.py))

Qdrant searches Sparse Vectors using a **dot product**: multiply matching `(word_id, weight)` pairs between the Document and Query, then add them up.

Instead of storing crude word counts in Qdrant (which would lose BM25's length normalization and TF saturation), we use a clean math trick:
1. Run `bm25s.BM25(method="lucene", k1=1.5, b=0.75)` over all corpus Chunks once.
2. `bm25s` already computes the exact per-term BM25 weight for every `(chunk, word)` in a sparse matrix. We store those **exact BM25 weights** as each Chunk's Qdrant Sparse Vector.
3. At query time, we tokenize the query with the same vocabulary and store each query word's **count** (`1.0`, `2.0`, ...) as the query Sparse Vector.
4. When Qdrant computes `dot(doc_sparse, query_sparse)`, the result is **mathematically identical** to calling `bm25s.BM25.retrieve()` directly (verified in unit tests to `< 1e-5` floating-point precision).

### B. RRF vs. Weighted Linear Fusion — A Tiny Worked Example ([fusion.py](../../src/contextual_retrieval/fusion.py))

Suppose for one query:
- **Dense (cosine, `0..1`)** returns: `Chunk A (0.90)`, `Chunk B (0.70)`, `Chunk C (0.50)`
- **BM25S (unbounded)** returns: `Chunk B (20.0)`, `Chunk D (10.0)`

Notice you **cannot** add `0.90 + 20.0` directly—BM25S would completely drown out Dense!

1. **Reciprocal Rank Fusion (`k = 60`)** — uses ranks only:
   - `Chunk B` is #2 in Dense and #1 in BM25S → $\frac{1}{62} + \frac{1}{61} = 0.03252$ (**#1!**)
   - `Chunk A` is #1 in Dense only → $\frac{1}{61} = 0.01639$ (#2)
   - `Chunk D` is #2 in BM25S only → $\frac{1}{62} = 0.01613$ (#3)
   - `Chunk C` is #3 in Dense only → $\frac{1}{63} = 0.01587$ (#4)

2. **Normalized Weighted Linear (`0.70` Dense / `0.30` Sparse)** — rescales each list to `[0, 1]` first:
   - Dense normalized: `A = 1.0`, `B = 0.5`, `C = 0.0`
   - BM25S normalized: `B = 1.0`, `D = 0.0`
   - Blended scores:
     - `Chunk A`: $0.70(1.0) + 0.30(0.0) = \mathbf{0.70}$ (**#1!**)
     - `Chunk B`: $0.70(0.5) + 0.30(1.0) = 0.65$ (#2)
     - `Chunk C` & `Chunk D`: `0.00` (tie broken alphabetically: `C` then `D`)

Look how intuitive the difference is:
- **RRF** treats both retrievers as equal voters and only cares about rank order.
- **Weighted Linear** respects *how confident* each retriever was and lets you trust Dense more (e.g., `70%` vs `30%`).

### C. Subtle Edge Cases We Caught & Fixed (Great Interview Material!)

1. **Empty or stopword-only corpora**: `bm25s.index()` crashes if no tokens survive stopword removal (`ValueError: max() iterable argument is empty`). We guard empty vocabularies cleanly and emit empty Sparse Vectors.
2. **Why we restricted `BM25Method` to `lucene`, `robertson`, `atire`**: `bm25l` and `bm25+` rely on a query-time non-occurrence offset that Qdrant's dot product does not apply, which would silently diverge from native `bm25s`. Restricting config methods guarantees exact parity.
3. **Single-hit normalization**: If BM25S matches only 1 Chunk (`min == max`), naive min-max division `(s - min) / (max - min)` divides by zero. A single positive match maps to `1.0` (not `0.0`), while absent chunks get `0.0`.
4. **Extreme weights (`1.0 / 0.0`)**: When a source has weight `0.0`, we exclude it from the candidate union so zero-weighted chunks never pollute `0.0` score ties.
5. **No premature truncation before MaxP dedup**: When fusing 50 Dense + 50 Sparse chunks on `BRIGHT/pony`, we keep the full fused union (up to 100 chunks) before collapsing Chunks into parent Documents so tail documents are not dropped prematurely.
6. **Avoiding 3× Qdrant storage bloat**: Instead of storing three permanent collections (`dense`, `sparse`, `hybrid`) in `qdrant_storage/`, we persist **one hybrid collection** holding both Dense and Sparse vectors per Chunk, run all four modes against it, and measure isolated standalone Dense/BM25S sizes cleanly without bloating disk or startup RAM.

---

## 4. Full Benchmark Progression (`V0 → V1 → V2 → V3a`)

All Stage V3a runs reused cached V2 embeddings (**0 API calls, \$0.00 extra spend**), and all four `BRIGHT/pony` modes match official `pytrec_eval` to `0.00e+00`.

### Slice 1 — Direct Codebase (`248 queries`, chunk-level)

| Stage | Method | NDCG@10 | R@1 | Hit@1 | R@5 | R@10 | MRR@10 | Top-10 Misses | p50 ms | Index Mem | Full Cost |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **V0** | `voyage-4` (raw) | 0.8053 | — | — | 0.8798 | 0.9179 | 0.7862 | 13 / 248 | 3.70 | 7.270 MB | \$0.0078 |
| **V1** | `gpt-6-luna` + `voyage-4` | **0.8210** | — | — | 0.8953 | 0.9413 | **0.7868** | 11 / 248 | 3.68 | 7.270 MB | \$0.0912 |
| **V2** | `voyage-context-4` | 0.8037 | 0.6210 | 0.6371 | 0.8862 | 0.9402 | 0.7575 | 10 / 248 | 3.94 | 7.270 MB | \$0.0159 |
| **V3a** | Pure BM25S | 0.5748 | 0.4059 | 0.4234 | 0.6364 | 0.7600 | 0.5296 | 49 / 248 | **2.18** | **0.754 MB** | \$0.0000 |
| **V3a** | Hybrid RRF (`k=60`) | 0.7796 | 0.6243 | 0.6532 | 0.8403 | 0.9169 | 0.7539 | 11 / 248 | 6.58 | 7.391 MB | \$0.0159 |
| **V3a** | **Hybrid Linear (`0.70/0.30`)** | 0.8196 | **0.6415** | **0.6694** | **0.9071** | **0.9486** | 0.7833 | **8 / 248** | 6.65 | 7.391 MB | \$0.0159 |

### Slice 2 — Reasoning: `BRIGHT/pony` `long_documents` (`112 queries`, document-level MaxP)

| Stage | Method | NDCG@10 | R@1 | Hit@1 | R@5 | R@10 | MRR@10 | Top-10 Misses | p50 ms | Index Mem | Full Cost |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **V0** | `voyage-4` (raw) | 0.1174 | 0.0167 | 0.1071 | 0.0764 | 0.1376 | 0.2125 | 55 / 112 | 8.61 | 18.008 MB | \$0.0471 |
| **V1** | `gpt-6-luna` + `voyage-4` | 0.1772 | 0.0160 | 0.1071 | 0.1036 | 0.2144 | 0.2964 | 23 / 112 | 9.28 | 18.008 MB | \$0.3648 |
| **V2** | `voyage-context-4` | 0.1837 | 0.0185 | 0.1161 | 0.1223 | **0.2145** | 0.3152 | **22 / 112** | 12.62 | 18.008 MB | \$0.0967 |
| **V3a** | Pure BM25S | 0.1422 | 0.0194 | 0.1161 | 0.0945 | 0.1578 | 0.2678 | 40 / 112 | 9.43 | **2.938 MB** | \$0.0000 |
| **V3a** | **Hybrid RRF (`k=60`)** | **0.1917** | **0.0257** | **0.1607** | **0.1332** | 0.1994 | **0.3645** | 28 / 112 | 20.03 | 20.500 MB | \$0.0967 |
| **V3a** | Hybrid Linear (`0.70/0.30`) | 0.1721 | 0.0203 | 0.1250 | 0.1063 | 0.1952 | 0.3109 | 26 / 112 | 19.46 | 20.500 MB | \$0.0967 |

### Why Did Linear Win One Slice While RRF Won the Other?

This is the single best insight to share in an interview:

1. **Direct Codebase → Weighted Linear (`0.70/0.30`) won:**
   - Dense (`0.8037`) is *much* stronger than BM25S (`0.5748`).
   - Unweighted RRF gives weak BM25S an equal 50/50 vote, which pulls good dense results down (`NDCG@10 -0.0240`).
   - Weighted Linear trusts Dense `70%` and uses BM25S `30%` as an exact-symbol tie-breaker—lifting NDCG@10 to `0.8196` (matching V1 at 5.7× lower cost), pushing Recall@5 (`0.9071`) and Recall@10 (`0.9486`) to all-time highs, and dropping misses to `8 / 248`.
2. **`BRIGHT/pony` Reasoning → RRF (`k=60`) won:**
   - Here Dense (`0.1837`) and BM25S (`0.1422`) are much closer in strength, and long code docs produce spiky BM25 outlier scores that distort min-max normalization.
   - RRF ignores raw score spikes and rewards documents that **both** retrievers agree on—boosting **Hit@1 from 11.61% → 16.07% (+38% relative)**, **MRR@10 from 0.3152 → 0.3645 (+15.6%)**, and **NDCG@10 to 0.1917 (+63.3% vs V0)**.
   - Meanwhile, Recall@10 dipped slightly (`0.2145 → 0.1994`) because lexical-only hits displaced a few tail dense docs—which points directly to **Stage V4 (Reranker)** scoring the full 50-chunk Candidate Pool.

---

## 5. Codebase Map (Where Everything Lives)

| Concept | File | Key Symbols |
| :--- | :--- | :--- |
| Stage V3a & `bm25s` settings | [config/registry.toml](../../config/registry.toml) | `[stages.v3a]`, `[sparse_encoders."bm25s"]` |
| Typed schemas & fusion config | [domain.py](../../src/contextual_retrieval/domain.py) | `DenseStage`, `FusionStrategy`, `RetrievalMode`, `SparseVectorData`, `FusionConfig`, `ModeEvaluation` |
| Config loading & inheritance | [registry.py](../../src/contextual_retrieval/registry.py) | `SparseEncoderSpec`, `StageSpec`, `RegistryConfig._inherit_dense_stage_embedding_model` |
| `bm25s` Sparse Vector encoder | [sparse.py](../../src/contextual_retrieval/sparse.py) | `BM25SSparseEncoder.fit_transform_corpus`, `encode_queries` |
| RRF & Weighted Linear Fusion | [fusion.py](../../src/contextual_retrieval/fusion.py) | `rrf_fuse`, `min_max_normalize_scores`, `weighted_linear_fuse`, `fuse_candidates` |
| Hybrid Qdrant local index | [index.py](../../src/contextual_retrieval/index.py) | `QdrantLocalIndex.recreate_collection`, `index_chunks`, `search_sparse`, `measure_collection_memory_mb` |
| V3a orchestration & 4-mode eval | [pipeline.py](../../src/contextual_retrieval/pipeline.py) | `validate_stage_v3a_options`, `estimate_stage_v3a_cost`, `run_stage_v3a`, `_index_and_evaluate_v3a_modes` |
| CLI options & comparison table | [cli.py](../../src/contextual_retrieval/cli.py) | `_print_v3a_mode_comparison`, `run` (`--dense-stage`, `--fusion`, `--rrf-k`, `--dense-weight`, `--sparse-weight`, `--candidate-pool-size`) |
| Unit, integration & `pytrec_eval` tests | [test_v3a_sparse_fusion.py](../../tests/test_v3a_sparse_fusion.py), [test_v3a_pipeline.py](../../tests/test_v3a_pipeline.py), [test_evaluation.py](../../tests/test_evaluation.py) | 13 new tests + automated `pytrec_eval` parity on all 4 `v3a_reasoning` modes |

---

## 6. Interview Defense Playbook (Simple, Confident Answers)

1. **Q: Why didn't you just use Qdrant's built-in `Fusion.RRF` and raw term counts?**
   - **A:** Two reasons. First, raw term counts with IDF alone lose BM25's term-frequency saturation (`k1`) and document-length normalization (`b`), whereas storing `bm25s`'s precomputed Lucene weights gives exact mathematical parity with `bm25s.retrieve()`. Second, implementing RRF (configurable `k=60`) and normalized Weighted Linear Fusion ourselves in `fusion.py` lets us compare both strategies apples-to-apples with deterministic tie-breaking and thorough unit tests.

2. **Q: Why did Weighted Linear beat RRF on Direct Codebase, while RRF beat Weighted Linear on `BRIGHT/pony`?**
   - **A:** When one retriever is much stronger than the other (Direct Codebase: Dense `0.80` vs BM25S `0.57`), unweighted RRF hurts quality by giving the weaker retriever equal voting power—Weighted Linear (`0.70/0.30`) fixes that. On `BRIGHT/pony`, BM25S is closer in quality to Dense and has spiky outlier scores on long code docs that compress min-max normalization, so rank-only RRF handles it better and lifts Hit@1 by +38% relative.

3. **Q: Why do you normalize scores before Weighted Linear Fusion, and what happens on edge cases?**
   - **A:** Dense cosine similarity lives in `[-1, 1]` while BM25 scores are unbounded (`0` to `40+`), so raw addition lets BM25 dominate. Min-max normalization maps each shortlist into `[0, 1]`. For edge cases: a single positive hit maps to `1.0` (avoiding divide-by-zero), empty sparse lists fall back cleanly to dense-only scores, and a `0.0` weight excludes that retriever completely so it can't pollute ties.

4. **Q: How much extra memory and latency did adding BM25S Sparse Vectors cost?**
   - **A:** Very little. On Direct Codebase, adding BM25S sparse vectors increased Qdrant collection size by only **+0.12 MB** (`7.27 → 7.39 MB`, `+1.7%`) and added ~2.4 ms p50 query latency (`4.2 → 6.6 ms`). On `BRIGHT/pony`, it added **+2.49 MB** (`18.01 → 20.50 MB`) with zero extra API cost.

5. **Q: Why didn't you cache `bm25s` Sparse Vectors in the SQLite Artifact Cache?**
   - **A:** The Artifact Cache is for expensive external API calls (LLM contexts, paid embeddings). Fitting `bm25s` locally on 1,827 chunks takes ~0.1–1s in-process and depends on corpus-wide IDF stats, so computing it live is deterministic, faster than JSON-serializing sparse matrices to SQLite, and avoids stale corpus-level IDF keys.

6. **Q: How do you guarantee your `BRIGHT/pony` metrics aren't subtly wrong?**
   - **A:** We follow official `xlang-ai/BRIGHT` methodology (`gold_ids_long` binary qrels, verified `excluded_ids` is empty/`['N/A']` on `pony`, MaxP parent-document deduplication) and run automated `pytrec_eval` verification inside `pytest` across all four Stage V3a modes (`NDCG@10`, `Recall@1`, `Hit@1` / `P@1`, `Recall@5`, `Recall@10`, `MRR@10`) to floating-point parity.

7. **Q: Why did Recall@10 dip slightly on `BRIGHT/pony` with RRF even though NDCG@10 and Hit@1 jumped?**
   - **A:** Unweighted RRF promotes chunks where Dense and BM25S agree into ranks 1–5 (boosting Hit@1 from `11.6% → 16.1%` and MRR@10 from `0.315 → 0.365`), while some BM25-only hits push a few tail dense docs past rank 10. That's exactly why Stage V4 adds a second-stage **Reranker** over the full 50-chunk Candidate Pool.

---

## 7. Quick Reproduction Commands

```powershell
uv sync
uv run cr2 run --stage v3a --slice all --dry-run                             # Confirm $0.00 cached replay
uv run cr2 run --stage v3a --slice all                                       # Compare all 4 modes on both slices
uv run cr2 run --stage v3a --slice direct-codebase --fusion linear --dense-weight 0.7 --sparse-weight 0.3
uv run cr2 run --stage v3a --slice reasoning --dense-stage v0                # Swap in V0 or V1 dense vectors
uv run pytest                                                                # 84 tests incl. pytrec_eval parity
uv run mypy src/ tests/                                                      # Strict static typing
uv run ruff check src/ tests/                                                # Linting
```
