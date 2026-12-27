# Stage V4a Study Guide — Hosted Second-Stage Reranker (`rerank-3` & `rerank-3-lite`)

A plain-English guide to **Stage V4a** (Issue #8) written so you can understand every term quickly and explain your design, numbers, and trade-offs confidently in interviews.

---

## 1. Key Terms Explained Simply (Start Here)

Before looking at code or benchmark tables, here is what every term means in everyday language:

- **First-Stage Retriever (Bi-Encoder / Hybrid Search)**: Searches the entire corpus fast (in milliseconds) by turning each **Query** and each **Chunk** into separate vectors *ahead of time*. Because the query and chunk never "see" each other during encoding, it is super fast and scales to millions of chunks, but it can miss subtle reasoning connections.
- **Second-Stage Reranker (Cross-Encoder)**: A smarter, slower model that takes the **Query** and one candidate **Chunk** **together** as a single input and reads them side by side. Because it runs full attention across the query words and chunk words simultaneously, it is far better at judging true relevance—so it promotes the best evidence to the top and pushes near-misses down.
- **Candidate Pool (`N`)**: The top-`N` **Chunks** returned by first-stage hybrid search (`v2` dense + `splade-pp` sparse RRF) that get passed to the **Reranker**. Think of first-stage search as narrowing a library down to `N=20` or `N=50` finalist pages, and the Reranker as carefully reading only those finalists to pick the top 10.
- **Calibrated Relevance Score**: A normalized floating-point score (typically between `0.0` and `1.0`) returned by the Reranker for each `(Query, Chunk)` pair. Unlike raw RRF ranks (which only tell you who came in 1st vs. 2nd, not whether the match is actually good), calibrated scores tell you *how confident* the model is—which also powers Stage V5's **Confidence Gate** later.
- **`rerank-3` vs. `rerank-3-lite`**: Voyage AI's hosted code- and long-document-optimized rerankers (up to `32,000` combined tokens per `(query, chunk)` pair, `8,000` query tokens, `1,000` documents per call).
  - **`rerank-3`**: Higher-capacity flagship model (`\$0.05` per 1M processed tokens).
  - **`rerank-3-lite`**: Lighter, faster sibling (`\$0.02` per 1M processed tokens — **2.5× cheaper**).
- **Reranker Token Pricing Formula**: Unlike embeddings (which embed each chunk once at index time), a reranker bills **at query time** for every `(Query, Chunk)` pair it reads:
  $$\text{Billed Tokens} = (N \times \text{Query Tokens}) + \sum_{i=1}^{N} \text{Chunk}_i \text{ Tokens}$$
  Doubling `N` roughly doubles both per-query cost and token load.
- **MaxP Parent-Document Deduplication (Slice 2 — `BRIGHT/pony`)**: On long documents, one **Document** is split into many **Chunks**. First-stage search and reranking still work on fine-grained Chunks, and then at scoring time we collapse all Chunks from the same parent Document into **one entry** using that document's **maximum (best) Reranker score**. This prevents one long document from hogging multiple top-10 slots.
- **Metrics in Plain English**:
  - **`NDCG@10`**: Overall top-10 ranking quality (rewards putting relevant items higher up in ranks 1–10).
  - **`MRR@10`**: How high the **first** relevant result appears (`1.0` if rank #1, `0.5` if rank #2, `0.33` if rank #3).
  - **`Recall@5` / `Recall@10`**: Out of *all* golden answers for a query, what fraction made it into the top 5 or top 10?
  - **`Recall@1` vs. `Hit@1`**: On `BRIGHT/pony`, a query can have **1 to 12** golden documents. If rank #1 is a golden doc on a 4-gold query, **`Hit@1` = `1.0`** ("did we get at least one right at #1?") while **`Recall@1` = `0.25`** ("we found 1 out of 4 gold docs at #1"). Recording both separately avoids hiding multi-gold behavior.
- **`pytrec_eval`**: The standard academic Information Retrieval scoring engine (used by the official `xlangai/BRIGHT` benchmark). We verify our metric code matches `pytrec_eval` to floating-point zero (`0.00e+00`).
- **Artifact Cache**: Our local SQLite store (`cache/artifact_cache.sqlite3`) keyed by a SHA-256 content hash. Every Voyage rerank call is saved once and replayed offline for **\$0.00** on future runs.
- **Dry-Run Cost Guard (`--dry-run`)**: Counts exact uncached tokens with `tiktoken` and prints projected USD spend *before* making any paid API call, blocking unapproved runs unless `--yes` is passed.

---

## 2. Why Stage V4a Exists (The Progression)

Each Stage swaps **one piece at a time** so we measure its exact isolated impact:

```text
V0  (Baseline)  : Raw Chunks ──▶ voyage-4 (Dense only)
V1  (Anthropic) : LLM context per Chunk ──▶ voyage-4 (Dense only)
V2  (Native)    : Whole-Document grouped ──▶ voyage-context-4 (Dense only)
V3a (Lexical)   : V2 Dense + bm25s keywords ──▶ Qdrant Hybrid RRF
V3b (Learned)   : V2 Dense + SPLADE++ / miniCOIL ──▶ Qdrant Hybrid RRF
V4a (Reranker)  : V3b Hybrid Candidate Pool (top-N) ──▶ Voyage rerank-3 / rerank-3-lite ──▶ Top-10
```

Even after combining contextualized dense embeddings (`V2`) with learned sparse expansion (`V3b`), first-stage retrieval still hit a ceiling:
- On **Direct Codebase**, single-stage retrievers stalled around `0.80–0.82` NDCG@10.
- On **BRIGHT/pony**, `V3b (splade-pp)` only reached `0.2323` NDCG@10 and `24.1%` Hit@1—even though many correct documents were sitting just outside the top 10 (at ranks 11–50).

**Hypothesis for Stage V4a:** Taking the top-`N` (`N=20` vs. `N=50`) Chunks from our Hybrid Candidate Pool and re-scoring them with a cross-encoder Reranker (`rerank-3` / `rerank-3-lite`) should dramatically lift top-10 precision and rank-1 accuracy—at the trade-off of added query-time latency and per-query API cost.

---

## 3. How Stage V4a Works Under the Hood (Simply Explained)

### A. End-to-End Request Flow ([reranker.py](../../src/contextual_retrieval/reranker.py) & [pipeline.py](../../src/contextual_retrieval/pipeline.py))

```text
config/registry.toml ([stages.v4a], [rerankers."rerank-3" | "rerank-3-lite"])
  └── run_stage_v4a
        ├── 1. Dry-run / cost guard  ──▶ in-memory Qdrant + Artifact Cache inspection (0 paid calls)
        ├── 2. First-stage hybrid    ──▶ Qdrant hybrid search once per query (v2 dense + splade-pp RRF)
        │       └── logs Hybrid Baseline (N=50, +0 ms, $0/query)
        ├── 3. Depth sweep (N=20, 50)
        │       ├── slice top-N Chunks from each query's Hybrid Candidate Pool
        │       ├── CachedReranker.rerank_many_with_stats
        │       │     ├── 1 batched SQLite lookup (namespace="rerank_scores")
        │       │     └── on cache miss: VoyageReranker.rerank (top_k=None, retries w/ backoff)
        │       │           └── stores full pool scores + tokens + API round-trip latency_ms
        │       └── project to Relevance Units
        │             ├── Slice 1 (Direct Codebase): top-10 Chunk IDs
        │             └── Slice 2 (BRIGHT/pony)    : MaxP parent-Document dedup -> top-10 Doc IDs
        └── 4. Score & save          ──▶ NDCG@10, R@1, Hit@1, R@5/10, MRR@10, lift, +p50/+p95, $/query
```

### B. Clean, Reusable `Reranker` Interface

Stage V4a introduces a uniform Python `Protocol` in [reranker.py](../../src/contextual_retrieval/reranker.py) that future stages (V4b LLM reasoning reranker, V4c open-weight Colab reranker, V5 Confidence Gate) can plug straight into:

```python
class Reranker(Protocol):
    @property
    def model_spec(self) -> RerankerSpec: ...

    def rerank(
        self,
        query: Query,
        candidates: Sequence[Chunk],
        *,
        top_k: int | None = None,
    ) -> RerankResponse: ...
```

### C. Subtle Engineering Decisions & Pitfalls Avoided (Interview Gold!)

1. **Always cache full Candidate Pool scores (`top_k=None`)**: Even if a caller asks for `top_k=10`, `CachedReranker` asks Voyage for scores on all `N` candidates and caches the full score list. Any later call with a different `top_k` hits the exact same cache entry for \$0.00.
2. **Deterministic tie-breaking**: Whenever two Chunks receive identical scores, we break ties lexicographically by `chunk_id` (`key=lambda item: (-item[1], item[0].chunk_id)`), so rankings never flicker across runs.
3. **Never let retry backoff pollute latency metrics**: In `VoyageReranker`, we initialize the HTTP client *before* timing and start `time.perf_counter()` *inside* the retried call—so a transient `429 RateLimitError` sleep (`1s`, `2s`, …) is never baked into the cached `latency_ms`.
4. **Separate baseline expansion latency from rerank latency**: On Slice 2, if first-stage baseline search ever expands beyond `first_stage_pool_size` to gather 10 distinct parent docs, that extra time is charged only to `hybrid_baseline`—never leaked into reranked modes that only used the unexpanded top-`N` pool.
5. **Fast, side-effect-free `--dry-run`**: Dry-run builds ephemeral hybrid pools in **in-memory Qdrant** (`QdrantClient(":memory:")`, avoiding slow SQLite disk writes), inspects uncached `v0`/`v1`/`v2` dense caches read-only (never firing accidental live embeddings), deduplicates identical queries within a slice, and checks `max_documents` and `max_tokens_per_request` up front.
6. **Batched SQLite reads + crash-safe writes**: `CachedReranker.rerank_many_with_stats` loads all cached scores for a depth in **one** SQLite `SELECT ... IN (...)` query instead of `N` separate reads, while still committing each new API miss immediately so an interrupted paid run never wastes money.
7. **Checked official BRIGHT methodology before scoring**: Verified against `xlang-ai/BRIGHT` that `long_documents` is scored with binary `gold_ids_long` via `pytrec_eval`, confirmed `excluded_ids` is `['N/A']` for all 112 `pony` queries, and asserted `0.00e+00` `pytrec_eval` parity inside `tests/test_evaluation.py`.

---

## 4. Full Benchmark Results (`V0 → V4a`)

All Stage V4a runs reused cached `voyage-context-4` dense vectors and `splade-pp` sparse vectors (zero first-stage API cost). Every `BRIGHT/pony` result in `results/v4a_reasoning*.json` is verified against official `pytrec_eval` in `pytest`.

### Slice 1 — Direct Codebase (`248 queries`, chunk-level)

| Stage | Setup | Pool N | NDCG@10 | Hit@1 | R@5 | R@10 | MRR@10 | +p50 / +p95 ms | Rerank \$/query |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **V0** | `voyage-4` (raw) | — | 0.8053 | — | 0.8798 | 0.9179 | 0.7862 | — | \$0.000000 |
| **V1** | `gpt-6-luna` + `voyage-4` | — | 0.8210 | — | 0.8953 | **0.9413** | 0.7868 | — | \$0.000000 |
| **V2** | `voyage-context-4` (Dense) | — | 0.8037 | 0.6371 | 0.8862 | 0.9402 | 0.7575 | — | \$0.000000 |
| **V3a** | `v2` + `bm25s` Hybrid RRF | 50 | 0.7796 | 0.6532 | 0.8403 | 0.9169 | 0.7539 | — | \$0.000000 |
| **V3b** | `v2` + `splade-pp` Hybrid RRF | 50 | 0.8012 | 0.6613 | 0.8781 | 0.9246 | 0.7695 | — | \$0.000000 |
| **V4a** | + **`rerank-3` (`N=20`)** | 20 | **0.8554** | **0.7621** | **0.9091** | 0.9354 | **0.8421** | +124.9 / +161.6 | \$0.000181 |
| **V4a** | + `rerank-3` (`N=50`) | 50 | 0.8536 | **0.7621** | 0.8990 | 0.9312 | 0.8409 | +144.5 / +195.0 | \$0.000465 |
| **V4a** | + **`rerank-3-lite` (`N=20`)** | 20 | 0.8528 | 0.7500 | 0.9017 | 0.9364 | 0.8391 | **+113.8 / +162.0** | **\$0.000073** |
| **V4a** | + `rerank-3-lite` (`N=50`) | 50 | 0.8518 | 0.7540 | 0.9037 | 0.9315 | 0.8398 | +127.5 / +190.3 | \$0.000186 |

### Slice 2 — Reasoning: `BRIGHT/pony` `long_documents` (`112 queries`, MaxP parent dedup)

| Stage | Setup | Pool N | NDCG@10 | Recall@1 | Hit@1 | R@5 | R@10 | MRR@10 | +p50 / +p95 ms | Rerank \$/query |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **V0** | `voyage-4` (raw) | — | 0.1174 | 0.0167 | 0.1071 | 0.0764 | 0.1376 | 0.2125 | — | \$0.000000 |
| **V1** | `gpt-6-luna` + `voyage-4` | — | 0.1772 | 0.0160 | 0.1071 | 0.1036 | 0.2144 | 0.2964 | — | \$0.000000 |
| **V2** | `voyage-context-4` (Dense) | — | 0.1837 | 0.0185 | 0.1161 | 0.1223 | 0.2145 | 0.3152 | — | \$0.000000 |
| **V3a** | `v2` + `bm25s` Hybrid RRF | 50 | 0.1917 | 0.0257 | 0.1607 | 0.1332 | 0.1994 | 0.3645 | — | \$0.000000 |
| **V3b** | `v2` + `splade-pp` Hybrid RRF | 50 | 0.2323 | 0.0425 | 0.2411 | 0.1578 | 0.2410 | 0.4294 | — | \$0.000000 |
| **V3b** | `v2` + `minicoil-v1` Hybrid RRF | 50 | 0.2630 | 0.0353 | 0.2232 | 0.1718 | 0.2865 | 0.4257 | — | \$0.000000 |
| **V4a** | + `rerank-3` (`N=20`) | 20 | 0.3122 | 0.0890 | 0.5714 | 0.2221 | 0.2616 | 0.6801 | +151.7 / +200.8 | \$0.000522 |
| **V4a** | + **`rerank-3` (`N=50`)** | 50 | **0.4203** | 0.0992 | 0.6161 | **0.2858** | **0.3994** | 0.7579 | +179.1 / +242.0 | \$0.001349 |
| **V4a** | + `rerank-3-lite` (`N=20`) | 20 | 0.3093 | 0.0998 | 0.6071 | 0.1993 | 0.2568 | 0.6930 | **+136.9 / +193.6** | **\$0.000209** |
| **V4a** | + **`rerank-3-lite` (`N=50`)** | 50 | 0.4191 | **0.1259** | **0.7500** | 0.2658 | 0.3733 | **0.8342** | +163.1 / +320.5 | \$0.000540 |

### Three Headline Insights to Share in Interviews

1. **Reranking is the biggest quality lever so far:** On `BRIGHT/pony`, `rerank-3 (N=50)` jumped NDCG@10 by **+81% relative** over the same first-stage hybrid (`0.2323 → 0.4203`) and **3.58× over V0** (`0.1174 → 0.4203`). On Direct Codebase, it broke past the `0.80–0.82` ceiling (`0.8012 → 0.8554` NDCG@10, `66.1% → 76.2%` Hit@1).
2. **Optimal Candidate Pool depth (`N`) depends on corpus structure:**
   - **Direct Codebase (`N=20` wins):** Short chunks + strong first-stage recall mean the right code chunk is almost always already in the top 20. Expanding to `N=50` costs **2.57× more** (`\$0.000465` vs `\$0.000181`) and adds ~20 ms p50 latency while slightly *lowering* NDCG@10 (`0.8554 → 0.8536`) because extra noisy chunks compete for top slots.
   - **BRIGHT/pony (`N=50` wins decisively):** Long documents produce multiple chunks per document. At `N=20`, duplicate chunks from the same few docs crowd out other relevant docs (12 of 112 queries end up with only 6–9 unique parent documents after MaxP dedup!). Expanding to `N=50` guarantees 10 unique docs for every query and unlocks **+0.1081 NDCG@10** and **+0.1378 Recall@10**.
3. **`rerank-3-lite` is an extraordinary Pareto option:** At **2.5× lower cost** (`\$0.000073` on Direct Codebase `N=20`; `\$0.000540` on `BRIGHT/pony` `N=50`), `rerank-3-lite` virtually ties `rerank-3` on NDCG@10 (`0.8528` vs `0.8554` and `0.4191` vs `0.4203`)—and actually *beats* `rerank-3` on `BRIGHT/pony` rank-1 precision (`Hit@1 75.0%` vs `61.6%`, `MRR@10 0.8342` vs `0.7579`), while `rerank-3` wins on deeper top-10 coverage (`Recall@10 0.3994` vs `0.3733`).

---

## 5. Codebase Map (Where Everything Lives)

| Concept | File | Key Symbols |
| :--- | :--- | :--- |
| V4a stage & Voyage reranker specs | [config/registry.toml](../../config/registry.toml) | `[stages.v4a]`, `[rerankers."rerank-3"]`, `[rerankers."rerank-3-lite"]` |
| Reranker config validation | [registry.py](../../src/contextual_retrieval/registry.py) | `RerankerSpec`, `RegistryConfig.get_reranker` |
| Rerank response, stats, dry-run models | [domain.py](../../src/contextual_retrieval/domain.py) | `RerankResponse`, `RerankStats`, `RerankDepthCostEstimate`, `StageV4aCostEstimate` |
| Uniform Reranker, Voyage client & cache | [reranker.py](../../src/contextual_retrieval/reranker.py) | `Reranker`, `VoyageReranker`, `CachedReranker`, `estimate_rerank_tokens`, `RERANK_NAMESPACE` |
| Shared Voyage API key & retry helper | [embeddings.py](../../src/contextual_retrieval/embeddings.py) | `resolve_voyage_api_key`, `call_with_voyage_retry` |
| In-memory Qdrant support for fast dry-run | [index.py](../../src/contextual_retrieval/index.py) | `QdrantLocalIndex(storage_dir=None)` |
| Latency percentile helper | [evaluation.py](../../src/contextual_retrieval/evaluation.py) | `compute_latency_metrics`, `project_to_relevance_units` |
| V4a dry-run estimator & depth-sweep runner | [pipeline.py](../../src/contextual_retrieval/pipeline.py) | `validate_v4a_options`, `estimate_stage_v4a_cost`, `run_stage_v4a` |
| CLI options & comparison tables | [cli.py](../../src/contextual_retrieval/cli.py) | `--reranker`, `--pool-depths`, `_print_v4a_cost_estimate`, `_print_rerank_comparison` |
| Unit, integration & `pytrec_eval` tests | [test_v4a_reranker.py](../../tests/test_v4a_reranker.py), [test_evaluation.py](../../tests/test_evaluation.py) | Cache determinism, tie-breaking, MaxP dedup, depth sweep, dry-run guard, `pytrec_eval` parity |

---

## 6. Interview Defense Playbook (Short, Confident Answers)

1. **Q: Why use a two-stage pipeline (hybrid search + reranker) instead of just embeddings or just a reranker?**
   - **A:** Embeddings and sparse indexes (first stage) encode documents once offline and search thousands of chunks in ~10 ms, but they can't compare query and chunk tokens directly. A cross-encoder reranker reads the query and chunk *together*, giving huge accuracy gains (+81% NDCG@10 on `BRIGHT/pony`), but scoring every chunk in a corpus would cost dollars per query and take seconds. Combining them—fast hybrid retrieval to narrow down to top-`N`, then reranking only those `N`—gives cross-encoder accuracy at ~150 ms and fractions of a cent per query.

2. **Q: Why did `N=20` win on Direct Codebase while `N=50` won by a landslide on `BRIGHT/pony`?**
   - **A:** Two reasons. First, Direct Codebase is an easier chunk-level lookup where first-stage hybrid already puts the right chunk in the top 20 (>93% recall), so extra candidates past 20 just add noise and 2.6× cost. Second, `BRIGHT/pony` is a **document-level** long-document benchmark where multiple chunks come from the same document—so a 20-chunk pool gets crowded by duplicate chunks from a handful of documents (leaving 12/112 queries with <10 unique parent docs after MaxP dedup). Widening to `N=50` brings many more distinct parent documents into the reranker's view.

3. **Q: How does reranking interact with parent-document deduplication on Slice 2?**
   - **A:** We rerank at the **Chunk** level (never stuffing whole 20k-token documents into one slot), and *after* the Reranker assigns calibrated scores to every Chunk in the Candidate Pool, `project_to_relevance_units(..., "document")` collapses chunks by parent `doc_id` using each document's **highest-scoring chunk (MaxP)**. That way, if a long document's relevant proof sits in chunk #2 while chunk #0 is generic boilerplate, the Reranker scores chunk #2 high and lifts the entire parent document to rank #1.

4. **Q: How did you compare `rerank-3` vs `rerank-3-lite`, and which would you ship in production?**
   - **A:** Both plug into the exact same `Reranker` interface via `config/registry.toml`. `rerank-3-lite` is **2.5× cheaper** (`\$0.02` vs `\$0.05` / 1M tokens) and ~15 ms faster at p50 while staying within 0.001–0.003 NDCG@10 of `rerank-3` on both slices—and even hitting `75.0%` Hit@1 on `BRIGHT/pony`. For a cost-sensitive production system or high-QPS code search (`N=20`), I'd default to `rerank-3-lite` (`\$0.000073`/query) and reserve `rerank-3` (`N=50`) for hard recall-critical reasoning queries (or trigger deeper/stronger retrieval only when Stage V5's Confidence Gate flags low confidence).

5. **Q: How do you guarantee reproducible reranker experiments and prevent accidental API bills?**
   - **A:** Every `(provider, model_id, truncation, query, ordered candidate texts)` request is SHA-256 hashed into our SQLite Artifact Cache (`rerank_scores`). We always cache all `N` candidate scores (`top_k=None`) so warm replays cost `\$0.00` and produce identical rankings. Before any paid run, `--dry-run` builds the hybrid pools in in-memory Qdrant, checks exact cache hits/misses (including in-batch duplicates), projects USD cost with `tiktoken`, and requires explicit confirmation unless `--yes` is passed.

6. **Q: How do you measure reranker latency fairly when you have caching and retries?**
   - **A:** On a live miss, `VoyageReranker` initializes the client first and times *only* the successful API call (excluding 429 retry backoff sleeps), then stores that observed `latency_ms` alongside the cached scores. That way, `added_latency` (`p50`/`p95`) stays truthful even on warm replays instead of falsely reporting `0.1 ms` SQLite lookup time.

7. **Q: How did you verify your `BRIGHT/pony` evaluation metrics?**
   - **A:** We checked the official `xlang-ai/BRIGHT` evaluation protocol (`long_documents` evaluated against binary `gold_ids_long` via `pytrec_eval`), confirmed `excluded_ids` is `['N/A']` across all 112 `pony` queries, recorded macro-averaged `Recall@1` and `Hit@1` separately, and verified both `v4a_reasoning.json` and `v4a_reasoning_rerank-3-lite.json` match official `pytrec_eval` inside `tests/test_evaluation.py`.

---

## 7. Quick Reproduction Commands

```powershell
# Preview exact cache hits, token volume, and USD cost without spending anything
uv run cr2 run --stage v4a --slice all --dry-run

# Run Stage V4a (rerank-3, sweeping N=20 and N=50) across both slices
uv run cr2 run --stage v4a --slice all --yes

# Run with rerank-3-lite or custom depths / first-stage sparse encoder
uv run cr2 run --stage v4a --slice all --reranker rerank-3-lite --yes
uv run cr2 run --stage v4a --slice reasoning --sparse-encoder minicoil-v1 --pool-depths 20,50 --dry-run

# Verify tests (including pytrec_eval parity), strict types, and lint
uv run pytest
uv run mypy src/ tests/
uv run ruff check src/ tests/
```
