# Contextual Retrieval 2.0

**A reproducible retrieval-benchmarking suite that evolves Anthropic's Contextual Retrieval into a 2026–2027 search stack—one isolated component at a time—measured across quality, latency, index memory, and cost.**

`Python 3.12+` · `Local Qdrant` · `Voyage AI` · `OpenAI Prompt Caching` · `pytrec_eval` · `SQLite Artifact Cache`

---

## Why This Exists

Most RAG benchmarks either test a single easy dataset where modern retrieval upgrades hit a ceiling, or swap five components at once so you can never tell what actually helped.

**Contextual Retrieval 2.0** isolates **one retrieval upgrade per Stage (`V0 → V5`)** and evaluates every Stage independently across **two contrasting Benchmark Slices** (never merged into a single average):

| Benchmark Slice | Source | Corpus | Queries | Relevance Unit | What It Tests |
| :--- | :--- | :--- | ---: | :--- | :--- |
| **Direct Codebase** | Anthropic Cookbook | 90 Docs / 737 Chunks | 248 | **Chunk** (`Golden Chunk`) | 1:1 baseline comparison with Anthropic's published setup; exact code & symbol lookups. |
| **Reasoning** | `BRIGHT/pony` (`long_documents`) | 577 Docs / 1,827 Chunks | 112 | **Document** (MaxP parent dedup vs `gold_ids_long`) | Hard reasoning-intensive programming queries where surface keyword similarity fails. |

---

## Benchmark Progress (`V0 → V2`)

All runs execute against local Qdrant (`1024d` cosine) with deterministic replay via the local **Artifact Cache**. `BRIGHT/pony` metrics are verified to `0.00e+00` against official `pytrec_eval`.

### Slice 1 — Direct Codebase (248 queries)

| Stage | Architecture | NDCG@10 | Recall@5 | Recall@10 | MRR@10 | Index Mem | API Ingest | Full Cost |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **V0** | `voyage-4` (raw Chunks) | 0.8053 | 0.8798 | 0.9179 | 0.7862 | 7.27 MB | — | \$0.0078 |
| **V1** | `gpt-6-luna` (Prompt Cached) + `voyage-4` | **0.8210** | **0.8953** | **0.9413** | **0.7868** | 7.27 MB | 153.7s | \$0.0912 |
| **V2** | `voyage-context-4` (native doc-aware) | 0.8037 | 0.8862 | 0.9402 | 0.7575 | 7.27 MB | **12.0s** | **\$0.0159** |

### Slice 2 — Reasoning: `BRIGHT/pony` `long_documents` (112 queries)

| Stage | Architecture | NDCG@10 | Recall@1 | Hit@1 | Recall@5 | Recall@10 | MRR@10 | Top-10 Misses | Full Cost |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **V0** | `voyage-4` (raw Chunks) | 0.1174 | 0.0167 | 0.1071 | 0.0764 | 0.1376 | 0.2125 | 55 / 112 | \$0.0471 |
| **V1** | `gpt-6-luna` (Prompt Cached) + `voyage-4` | 0.1772 | 0.0160 | 0.1071 | 0.1036 | 0.2144 | 0.2964 | 23 / 112 | \$0.3648 |
| **V2** | `voyage-context-4` (native doc-aware) | **0.1837** | **0.0185** | **0.1161** | **0.1223** | **0.2145** | **0.3152** | **22 / 112** | **\$0.0967** |

> **Key findings so far:**
> - **Contextualization shines on reasoning:** Moving from isolated chunks (`V0`) to native document-aware embeddings (`V2`) lifts `BRIGHT/pony` **NDCG@10 by +56.5%** and cuts complete top-10 misses by **60%** (`55 → 22`).
> - **Native beats LLM-prepended on accuracy-per-dollar:** `V2` outperforms `V1` on **every metric** on `BRIGHT/pony` at **3.8× lower cost** and zero LLM calls, while matching `V1`'s top-10 recall on Direct Codebase at **5.7× lower cost** and **12.8× faster API ingestion**.
> - **Why `V3` & `V4` come next:** `V2` raises `BRIGHT/pony` top-3 hit rate to **45.5%** (`51/112`) while softening exact-symbol rank-1 precision on code lookups—pointing directly to hybrid sparse+dense search (`V3`) and second-stage reranking (`V4`).

---

## Retrieval Ladder (`V0 → V5`)

| Stage | Focus | Status |
| :--- | :--- | :--- |
| **V0** | Baseline **Dense Vector** retrieval (`voyage-4`) in local Qdrant | Complete |
| **V1** | Anthropic LLM-prepended **Contextualized Chunks** (`gpt-6-luna`, warmup-first Prompt Caching, 86–88% cached input tokens) | Complete |
| **V2** | Native document-aware **Contextualized Chunk** embeddings (`voyage-context-4`, ordered windowing, bisection fallback) | Complete |
| **V3a / b / c** | Lexical sparse (`bm25s`), learned sparse (`SPLADE` / `miniCOIL`), hybrid **Fusion Strategy** (RRF vs Linear), & **Compressed Index** (Matryoshka + `int8`/binary quantization) | Planned |
| **V4a / b / c** | Second-stage **Reranker** comparison (hosted `rerank-3`, `gpt-5.2` reasoning reranker, open-weight Colab offload) | Planned |
| **V5** | **Confidence Gate** + single-hop **Escalation Loop** with threshold Pareto sweep ([guide](docs/guides/10-v5-confidence-gated-escalation.md)) | Complete |

---

## Architecture

```text
  config/registry.toml ──▶ Slice Loader (Direct Codebase / BRIGHT pony)
                                 │
          ┌──────────────────────┼──────────────────────┐
          ▼                      ▼                      ▼
       Stage V0               Stage V1               Stage V2
     raw Chunks        LLM Context + Prompt     Ordered Doc Groups
         │                Cache (gpt-6-luna)     (voyage-context-4)
         │                       │                      │
         └──────────▶ voyage-4 ◀─┘                      │
                         │                              │
                         ▼                              ▼
              SQLite Artifact Cache (SHA-256 content-hashed, $0 offline replay)
                                 │
                                 ▼
              Local Qdrant Index (per-Stage collections, disk memory measured)
                                 │
                                 ▼
              Evaluation Harness (Chunk & MaxP Doc dedup · pytrec_eval verified)
                                 │
                                 ▼
                     results/<stage>_<slice>.json
```

**Engineering safeguards built in:**
- **Zero accidental API bills:** `--dry-run` tokenizes uncached work with `tiktoken` and prints exact USD projections; interactive confirmation guards all paid `V1`/`V2` runs unless `--yes` is passed.
- **Deterministic offline replays:** Every LLM context and embedding vector is stored in `cache/artifact_cache.sqlite3` by SHA-256 of exact inputs + model config. Re-running any completed Stage makes **0 API calls** and spends **\$0.00**.
- **Single source of truth:** All models, pricing, token ceilings, chunking parameters, and slice URLs live in [config/registry.toml](config/registry.toml).

---

## Quickstart

### 1. Install & configure

```bash
uv sync
cp .env.example .env
# Add VOYAGE_API_KEY (for V0/V1/V2) and OPENAI_API_KEY (for cold V1 runs)
```

### 2. Preview cost before spending a cent

```bash
uv run cr2 run --stage v2 --slice all --dry-run
```

### 3. Run benchmarks & inspect warm replays

```bash
# Run a Stage across both Benchmark Slices (auto-downloads raw slice files if missing)
uv run cr2 run --stage v0 --slice all
uv run cr2 run --stage v1 --slice all --yes
uv run cr2 run --stage v2 --slice all --yes

# Re-run any Stage offline from Artifact Cache (0 external calls, $0.00)
uv run cr2 run --stage v2 --slice reasoning
```

### Score an open-weight Reranker on Colab (Stage V4c)

`cr2 rerank-export` → `notebooks/v4c_colab_reranker.ipynb` → `cr2 rerank-import` →
`cr2 run --stage v4c` → `cr2 rerank-compare`. Steps and findings:
[guide 09](docs/guides/09-v4c-open-weight-reranker-offload.md).

### 4. Verify tests, types, and linting

```bash
uv run pytest                  # 71 tests including official pytrec_eval parity
uv run mypy src/ tests/        # strict static type checking
uv run ruff check src/ tests/  # linting
```

---

## Repository Layout

```text
config/registry.toml           # Central stage, model, pricing, and Benchmark Slice config
src/contextual_retrieval/
├── domain.py                  # Frozen Pydantic models (Corpus, Document, Chunk, RunResult)
├── registry.py                # Validated TOML config loader
├── slices.py                  # Anthropic pre-chunked & BRIGHT long_documents loaders
├── chunking.py                # Deterministic recursive Document chunker
├── cache.py                   # SHA-256 SQLite Artifact Cache
├── contextualize.py           # Stage V1 Prompt-Cached LLM contextualizer & warmup scheduler
├── embeddings.py              # Flat (V0/V1) & native document-grouped (V2) Voyage embedders
├── index.py                   # Local Qdrant wrapper & collection storage profiler
├── evaluation.py              # NDCG@10, Recall@1/5/10, Hit@1, MRR@10 & MaxP dedup
├── pipeline.py                # Stage runners, dry-run estimators, & baseline lift
└── cli.py                     # Typer + Rich CLI (`cr2`)
results/                       # Versioned JSON run records per Stage and Benchmark Slice
tests/                         # Offline unit, integration, & pytrec_eval parity tests
docs/
├── adr/                       # Architecture Decision Records (0001–0005)
└── guides/                    # Plain-English engineering study guides (01–04)
```

---

## Documentation

- **Domain Vocabulary:** [GLOSSARY.md](GLOSSARY.md)
- **Study Guides:**
  - [01 — Stage V0 & Direct Codebase Baseline](docs/guides/01-v0-direct-codebase.md)
  - [02 — Reasoning Slice (`BRIGHT/pony`) & Chunking Experiments](docs/guides/02-v0-reasoning-and-chunking-experiments.md)
  - [03 — Stage V1: Contextual Retrieval & Prompt Caching](docs/guides/03-v1-contextual-retrieval-and-prompt-caching.md)
  - [04 — Stage V2: Native Contextualized Embeddings (`voyage-context-4`)](docs/guides/04-v2-native-contextualized-embeddings.md)
  - [11 — Answer-Quality Sanity Check: V0 vs V5](docs/guides/11-answer-quality-sanity-check.md)
- **Architecture Decision Records:**
  - [ADR 0001 — Two-Slice Benchmark](docs/adr/0001-two-slice-benchmark.md)
  - [ADR 0002 — Local Qdrant Search Engine](docs/adr/0002-qdrant-local-search-engine.md)
  - [ADR 0003 — `BRIGHT/pony` `long_documents` Parent Context](docs/adr/0003-bright-long-documents-parent-context.md)
  - [ADR 0004 — Confidence-Gated Single-Hop Escalation](docs/adr/0004-confidence-gated-single-hop-escalation.md)
  - [ADR 0005 — Parent-Document MaxP Deduplication](docs/adr/0005-parent-dedup-scoring-for-long-docs.md)
