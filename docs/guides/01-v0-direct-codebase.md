# Slice 1 Guide — Stage V0 Baseline on Direct Codebase

This guide documents everything introduced in Issue #1 (`Stage V0` on the `Direct Codebase` Benchmark Slice): prerequisites, external resources, every design change, why each decision was taken, measured results, and concise interview talking points.

---

## 1. Prerequisites & Local Prep

| Requirement | Details | Why It Is Needed |
| :--- | :--- | :--- |
| **Python 3.12+** (tested on `3.13.5`) | Installed locally | Uses modern typing (`def _lookup[T]`, `tomllib`, `datetime.UTC`). |
| **`uv`** (`0.11+`) | Package & virtualenv manager | Deterministic lockfile (`uv.lock`) and fast `uv sync` / `uv run`. |
| **Voyage AI API Key** | Set `VOYAGE_API_KEY=...` in `.env` (copied from `.env.example`, gitignored) | Generates `voyage-4` Dense Vectors on cold runs. |
| **Voyage AI Billing Tier** | Add a payment method at `https://dashboard.voyageai.com/` (200M free tokens still apply) | Accounts without a payment method are capped at `3 RPM / 10K TPM`; a 64-chunk batch (~12–16K tokens) hits `RateLimitError` immediately. Adding a payment method unlocks standard throughput while keeping the free token allowance. |
| **Disk Space (~20 MB)** | For raw files (`data/raw/`), cache (`cache/`), and local Qdrant (`qdrant_storage/`) | All three directories are gitignored and recreated automatically. |

### Quick Reproduction Commands
```powershell
uv sync
uv run cr2 run --stage v0 --slice direct-codebase   # Cold run (downloads data if missing, embeds via Voyage AI, caches, evaluates)
uv run cr2 run --stage v0 --slice direct-codebase   # Warm replay (0 API calls, $0.00 actual cost, works offline)
uv run pytest                                       # 17 unit & integration tests (offline, zero API calls)
uv run mypy src/ tests/                             # Strict static type check
uv run ruff check src/ tests/                       # Linting
```

---

## 2. External Resources & Dataset Anatomy

### Benchmark Slice Source (Anthropic Contextual Retrieval Cookbook)
- **Corpus (`codebase_chunks.json`)**: `https://raw.githubusercontent.com/anthropics/anthropic-cookbook/main/capabilities/contextual-embeddings/data/codebase_chunks.json`
  - **90 Documents** (source code files across public repositories) pre-split into **737 Chunks** (`723` unique chunk texts; `14` duplicates).
  - Schema: list of `{doc_id, original_uuid, content, chunks: [{chunk_id, original_index, content}]}`.
- **Queries (`evaluation_set.jsonl`)**: `https://raw.githubusercontent.com/anthropics/anthropic-cookbook/main/capabilities/contextual-embeddings/data/evaluation_set.jsonl`
  - **248 Queries** (`246` unique query texts; `2` duplicates).
  - Ground truth per query is `golden_chunk_uuids`: a list of `[doc_uuid, original_index]` pairs (`220` single-gold queries, `28` multi-gold queries with 2–7 Golden Chunks; `0` broken references).

### Models & Search Engine Docs
- **Voyage AI `voyage-4`**: 32K context window, 1024-d default Matryoshka vectors (supports 256/512/1024/2048), \$0.06 / 1M tokens, shared embedding space across the Voyage-4 family (`voyage-4-lite`, `voyage-4`, `voyage-4-large`, `voyage-context-4`).
- **Qdrant (`qdrant-client`)**: Local persistent mode (`QdrantClient(path=...)`) with named vectors (`"dense"`) and cosine similarity (`query_points`).

---

## 3. Change-by-Change Breakdown & Rationale

### A. Central Configuration Registry (`config/registry.toml`, `src/contextual_retrieval/registry.py`)
- **What changed**: Centralized all file paths, defaults (`stage`, `slice`, `top_k`, `candidate_pool_size`), Qdrant index settings (`distance`, `upsert_batch_size`), stage definitions (`stages.v0`), model metadata (`provider`, `model_id`, `dimensions`, `cost_per_million_tokens_usd`, `max_batch_size`, `max_retries`), and Benchmark Slice definitions (`format`, `relevance_unit`, files, URLs).
- **Why this decision was taken**:
  - Eliminates hardcoded model IDs, dimensions, or pricing across modules.
  - Adding a new Stage or swapping an embedding model is a config change rather than a code hunt.
  - Using `format` (`"anthropic_prechunked"` vs. `"raw_documents"`) and optional file/URL fields prepares cleanly for Slice 2 (`BRIGHT/pony`, Issue #2) per ADR 0001.

### B. Domain Models (`src/contextual_retrieval/domain.py`)
- **What changed**: Immutable Pydantic models (`Chunk`, `Document`, `Corpus`, `Query`, `BenchmarkSlice`, `RetrievedChunk`, `QueryRanking`, `EmbeddingStats`, `RetrievalMetrics`, `LatencyMetrics`, `QueryEvaluation`, `RunResult`).
- **Why this decision was taken**:
  - Enforces exact vocabulary from `GLOSSARY.md` at compile time (`mypy --strict`) and runtime (Pydantic validation).
  - `doc_uuid` is optional so raw-document slices without Anthropic UUIDs won't need dummy values.
  - `RunResult` persists `per_query` breakdowns alongside macro averages so future stages can diff exact rescued and regressed Queries (Issue #13).

### C. Benchmark Slice Loader (`src/contextual_retrieval/slices.py`)
- **What changed**: Downloads missing raw files atomically (`.tmp` + rename) and parses `codebase_chunks.json` + `evaluation_set.jsonl`, resolving every `[doc_uuid, original_index]` pair into a canonical `chunk_id`.
- **Why this decision was taken**:
  - Keeping Anthropic's exact pre-chunked boundaries gives a clean 1:1 baseline against Anthropic's published setup.
  - Resolving Golden Chunks at load time catches broken ground-truth references immediately rather than silently scoring zeros at eval time.
  - Atomic downloads prevent truncated files from poisoning local runs if a network call drops mid-transfer.

### D. Content-Hashed Artifact Cache (`src/contextual_retrieval/cache.py`)
- **What changed**: Local SQLite store (`cache/artifact_cache.sqlite3`) keyed by `SHA-256` of canonical JSON (`sort_keys=True`, compact separators) over `{namespace, payload}`. Supports batched reads (`get_many` chunked at 500 keys to stay below SQLite parameter limits) and batched writes (`put_many`).
- **Why this decision was taken**:
  - **SQLite over loose JSON files**: single atomic file, fast bulk lookups, zero filesystem clutter across thousands of chunks.
  - **Content hashing over positional IDs**: hashing `{provider, model_id, dimensions, input_type, text}` guarantees automatic invalidation whenever the model, dimension, prompt prefix, or chunk text changes—making stale cache bugs impossible.

### E. Voyage Dense Embedder & Caching Layer (`src/contextual_retrieval/embeddings.py`)
- **What changed**:
  - `DenseEmbedder` protocol separates the external API seam from caching logic.
  - `VoyageDenseEmbedder` initializes `VoyageClient` lazily (with `max_retries` from registry) and passes `input_type="document"` for Chunks and `input_type="query"` for Queries.
  - `CachedDenseEmbedder` deduplicates repeated texts before cache lookup, batches misses by `max_batch_size`, apportions batch `total_tokens` proportionally by text length (preserving exact integer sum), and tracks both `estimated_cost_usd` (full Stage cost) and `actual_run_cost_usd` (spend billed on this run).
- **Why this decision was taken**:
  - **Why `voyage-4` for V0**: Stage V2 uses `voyage-context-4`. Staying inside the Voyage-4 family isolates the pure impact of *contextualization* instead of confounding it with cross-vendor model differences.
  - **Why lazy client init**: Warm-cache replays work completely offline with zero API keys set (critical for CI and reproducible evaluation).
  - **Why deduplicate unique texts first**: The real Anthropic slice has 14 duplicate chunks and 2 duplicate queries. Deduplicating avoids paying twice for identical text and keeps `estimated_cost_usd == actual_run_cost_usd` on cold runs while matching identically on warm replays.
  - **Why `input_type`**: Asymmetric retrieval models encode short queries and long documents with distinct task instructions; including `input_type` in the cache key prevents cross-contamination.

### F. Local Qdrant Search Engine (`src/contextual_retrieval/index.py`)
- **What changed**: `QdrantLocalIndex` wraps `QdrantClient(path=...)`, recreates a collection with a named `"dense"` vector and configurable cosine distance, upserts Chunks with deterministic UUID5 IDs in configurable batches, runs `query_points(..., using="dense")`, and measures physical collection disk size (`index_memory_mb`) after closing/flushing SQLite.
- **Why this decision was taken**:
  - Per ADR 0002, one Qdrant engine replaces Anthropic's split NumPy + Elasticsearch stack with zero Docker/JVM overhead.
  - Using a named `"dense"` vector from day one lets Stage V3a/V3b add `"sparse"` vectors into the exact same collection schema without refactoring V0.
  - Measuring storage after closing the client guarantees SQLite flushes before reading byte size.

### G. Evaluation Harness (`src/contextual_retrieval/evaluation.py`)
- **What changed**: Pure, side-effect-free `evaluate_rankings` computing macro-averaged `NDCG@10`, `Recall@5`, `Recall@10`, `MRR@10`, plus `p50`, `p95`, and `mean` query latencies (linear interpolation). Deduplicates retrieved IDs before scoring.
- **Why this decision was taken**:
  - `Recall@5` / `Recall@10` measure whether the right evidence enters the candidate window; `MRR@10` measures how high the *first* hit ranks; `NDCG@10` is the headline quality metric because it properly rewards ranking *all* Golden Chunks high on multi-gold queries.
  - `p50` + `p95` latency establish the tail-latency baseline before rerankers (V4) and adaptive escalation (V5) trade latency for accuracy.
  - Deduplicating retrieved IDs guarantees no bug can inflate Recall or NDCG above `1.0`.

### H. Stage V0 Pipeline, CLI & TDD Seams (`pipeline.py`, `cli.py`, `tests/`)
- **What changed**:
  - Single CLI command `cr2 run --stage v0 --slice direct-codebase` (auto-loads `.env`, prints a Rich summary table, writes `results/v0_direct-codebase.json`; appends model suffix if `--model` overrides the stage default).
  - Four test seams verified via TDD (`17` tests total): Evaluation math (hand-worked literals), Artifact Cache determinism/invalidation/deduplication, Slice Loader (fixture + real 737/248 validation), and End-to-End V0 + CLI using an `OrthogonalFakeEmbedder` with real SQLite cache and real local Qdrant.
- **Why this decision was taken**:
  - Only the external HTTP seam (`DenseEmbedder`) is faked in tests; SQLite caching, Qdrant cosine retrieval, metric math, and JSON persistence all run for real—fast, free, and deterministic without mock drift.

---

## 4. Measured Stage V0 Baseline Results

Recorded in [results/v0_direct-codebase.json](../../results/v0_direct-codebase.json):

| Metric | Cold Run (Live Voyage AI) | Warm Replay (Offline Sandbox) |
| :--- | ---: | ---: |
| Model / Dimensions | `voyage-4` (1024d) | `voyage-4` (1024d) |
| Corpus / Queries | 90 docs / 737 chunks / 248 queries | 90 docs / 737 chunks / 248 queries |
| **NDCG@10** | **0.8053** | **0.8053** |
| **Recall@5** | **0.8798** | **0.8798** |
| **Recall@10** | **0.9179** | **0.9179** |
| **MRR@10** | **0.7862** | **0.7862** |
| Query Latency (`p50` / `p95`) | 3.66 ms / 3.83 ms | 3.70 ms / 3.94 ms |
| Index Memory (local Qdrant) | 7.270 MB | 7.270 MB |
| Cache (`hits` / `misses`) | 0 / 969 | **969 / 0** |
| External API Calls | 16 | **0** |
| Total Tokens | 129,832 | 129,832 |
| Estimated Full Cost | \$0.007790 | \$0.007790 |
| Actual Run Cost | \$0.007790 | **\$0.000000** |

### Failure Breakdown (Why V1–V5 Still Matter)
- **80 / 248 queries (32.3%)** do not rank a Golden Chunk at #1.
- **28 / 248 queries (11.3%)** miss at least one required Golden Chunk in top 10.
- **13 / 248 queries (5.2%)** score a complete zero in top 10.
- High V0 Recall@10 (~91.8%) on direct code lookup directly validates ADR 0001: evaluating modern 2026–2027 retrieval upgrades requires adding Slice 2 (`BRIGHT/pony` reasoning retrieval in Issue #2) so improvements aren't masked by a ceiling effect.

---

## 5. Interview Defense Talking Points

1. **Reproducibility & Cost Discipline**: Every external call passes through a SHA-256 content-hashed SQLite cache keyed on `{provider, model_id, dimensions, input_type, text}`. Re-runs make zero API calls and run offline while still reporting true full-stage token cost alongside `$0.00` run spend.
2. **Clean Apples-to-Apples Ablation**: Choosing `voyage-4` for V0 matches `voyage-context-4` in V2, isolating contextualization lift without mixing vendors.
3. **Why Local Qdrant (and Its Trade-off)**: Replaces NumPy + Elasticsearch with one named-vector search engine without Docker overhead. Because local Python mode uses SQLite persistence rather than the Rust HNSW server, swapping to a Docker/cloud Qdrant instance for production HNSW/quantization benchmarks is a one-line client switch behind `QdrantLocalIndex`.
4. **Testing Strategy**: Tests target public seams with real SQLite + real Qdrant + deterministic orthogonal unit vectors—catching real integration bugs without brittle internal mocks or flaky API calls.
