# Stage V1 Study Guide — Contextual Retrieval with Prompt Caching

A plain-English engineering and interview prep guide covering everything introduced in Issue #3 (**Stage V1** using `gpt-6-luna` + `voyage-4`), how it differs from Stage V0, why the metrics moved across both Benchmark Slices, and our official `pytrec_eval` verification on `BRIGHT/pony`.

---

## 1. The Core Idea: Stage V0 vs. Stage V1

When you chop a long **Document** (a source file or tutorial page) into small **Chunks**, each chunk loses its surroundings—it often lacks the file name, class name, or overall topic.

- **Stage V0 (Baseline)**: Embed each raw **Chunk** directly into a **Dense Vector** (`voyage-4`) and search Qdrant by cosine similarity.
- **Stage V1 (Anthropic Contextual Retrieval)**: *Before* embedding, give a fast LLM (`gpt-6-luna`) the **entire parent Document** plus one **Chunk** and ask for a 1–3 sentence situational summary. Prepend that summary to the chunk to create a **Contextualized Chunk**, then embed and index it in Qdrant.

```text
V0:  [Raw Chunk] ───────────────────────────────────────────▶ voyage-4 ─▶ Qdrant
V1:  [Full Document + Raw Chunk] ─▶ gpt-6-luna ─▶ [Context + Raw Chunk] ─▶ voyage-4 ─▶ Qdrant
```

Because contextualization happens **offline at ingestion time**, Stage V1 adds **zero extra query-time latency** and **zero extra vector index memory** compared to V0.

---

## 2. Engineering Changes (Technical Terms Explained + Examples)

### A. Contextualized Chunks ([contextualize.py](../../src/contextual_retrieval/contextualize.py))
- **Technical term**: A **Contextualized Chunk** is a raw **Chunk** with a short LLM-generated situational prefix (`<context>\n\n<raw chunk>`) explaining what part of the parent **Document** it belongs to.
- **Real example from our run (`direct-codebase`, `doc_2_chunk_5`)**:
  - **Raw Chunk (V0)**:
    ```rust
    // Create the executor for an in-process function with just one observer
    let mut executor = InProcessExecutor::new(
        &mut harness, tuple_list!(observer), &mut fuzzer, &mut state, &mut mgr,
    ```
  - **LLM-Prepended Context (V1)**:
    > *"This section wires the in-process executor to the fuzzing harness, coverage observer, fuzzer state, and event manager, then evaluates an initial one-byte input to seed the corpus. It precedes the setup of string mutational stages and the main fuzzing loop."*
  - **Why it helps**: The raw snippet never says *"seed the initial corpus"*. Prepending the summary bridges the vocabulary gap between how users ask questions and how code is written.

### B. Automatic Prompt Caching & Our Message-Boundary Discovery ([contextualize.py](../../src/contextual_retrieval/contextualize.py))
- **Technical term**: **Prompt Caching** lets the LLM server reuse the precomputed transformer attention state (**KV cache**) for identical prompt prefixes across consecutive calls. On `gpt-6-luna`, cached input tokens cost **\$0.01 / 1M** vs. **\$0.10 / 1M** uncached (**90% discount**) once the shared prefix is ≥ 1,024 tokens.
- **Real-world engineering lesson (great interview story)**:
  - **Attempt 1 (0% cache hits)**: We put `<document>` and `<chunk>` inside the same `user` message. On `gpt-6-luna`, modifying the end of a `user` message broke prefix matching across the entire message (`0` cached tokens; Direct Codebase cost **\$0.3056**).
  - **Attempt 2 (87.8% cache hits)**: We moved the static instructions + `<document>` into their own leading `developer` message, put *only* `<chunk>` in a separate `user` message, and passed a deterministic `prompt_cache_key` per parent Document.
  - **Impact**: Direct Codebase jumped from **0 → 574/574** projected cache-hit calls (`2.50M / 2.85M` input tokens cached) and LLM cost dropped **74%** (**\$0.3056 → \$0.0809**).
- **Disabling reasoning tokens (`reasoning_effort = "none"`)**: Configured in [registry.toml](../../config/registry.toml). Reasoning models bill internal chain-of-thought tokens at the output rate (`\$0.50 / 1M`, 5x standard input). Setting `reasoning_effort = "none"` keeps ingestion summaries fast, concise, and cheap.

### C. Warmup-First Concurrent Scheduler ([contextualize.py](../../src/contextual_retrieval/contextualize.py))
- **The problem with naive parallelism**: If a Document has 12 chunks and you fire all 12 calls concurrently at `t = 0`, *none* of them hit the Prompt Cache because chunk 0 has not finished populating the KV cache yet.
- **Our solution**: Group uncached chunks by parent Document. Inside a bounded `ThreadPoolExecutor` (`max_concurrency = 8`):
  1. Each Document submits **chunk 0** first to warm OpenAI's KV cache for its `prompt_cache_key`.
  2. The moment chunk 0 finishes, its sibling chunks (`1..N`) jump to the front of the work queue and run concurrently while the KV cache is hot.
  3. Meanwhile, up to 8 *different* Documents warm up in parallel—giving us both 8x throughput and **86–88% cached input tokens**.
- **Failure checkpointing**: All SQLite cache writes happen on the main thread as each future completes. Even if a worker hits a transient 429 TPM rate limit, every already-finished chunk is safely persisted and never paid for twice (this preserved 1,691/1,827 Reasoning chunks automatically during our live run).

### D. Pre-Run Dry-Run Cost Estimator Guard ([pipeline.py](../../src/contextual_retrieval/pipeline.py), [cli.py](../../src/contextual_retrieval/cli.py))
- **Technical term**: A **Dry-Run Cost Estimator** inspects the local cache and tokenizes all remaining work with `tiktoken` (`o200k_base`) *before* firing paid API batches.
- **How it works**:
  - Checks both the LLM context cache and Dense Vector cache (reusing V0's already-cached query vectors).
  - Models the 1,024-token cache minimum and 128-token cache block granularity to project uncached input tokens, prompt-cached input tokens, output tokens, embedding tokens, and total USD spend.
  - Requires interactive confirmation unless `--yes` / `-y` is passed; `--dry-run` prints the table and exits with zero API calls.
- **Real accuracy**: On `BRIGHT/pony`, dry-run projected **1,147** prompt-cache hit calls and **\$0.381**; actuals were **1,147** hits (exact) and **\$0.365** (within 4%).

### E. Content-Hashed Artifact Cache ([cache.py](../../src/contextual_retrieval/cache.py), [contextualize.py](../../src/contextual_retrieval/contextualize.py))
- **Technical term**: A **Content-Hashed Cache** keys entries by a cryptographic digest (`SHA-256`) of the exact inputs + model parameters (`provider`, `model_id`, `prompt_version`, `reasoning_effort`, `doc_content`, `chunk_content`) rather than positional IDs like `"doc_1_chunk_0"`.
- **Benefits**:
  - Changing the prompt template (`CONTEXT_PROMPT_VERSION = "anthropic-v2"`), model, or `reasoning_effort` automatically invalidates stale entries—no manual cache wiping.
  - Re-running Stage V1 incurs **0 LLM calls, 0 embedding calls, and \$0.00 actual spend**, working 100% offline (even `tiktoken` loads lazily so warm replays never touch it).

### F. Shared Dense Evaluation & Apples-to-Apples Lift ([pipeline.py](../../src/contextual_retrieval/pipeline.py), [domain.py](../../src/contextual_retrieval/domain.py))
- Extracted `_index_and_evaluate_dense()` so V0 and V1 run through the exact same Qdrant indexing, search, and scoring path.
- Added `ContextStats`, `IngestionStats`, and `MetricLift` to `RunResult` (backward-compatible with V0 JSON files). V1 automatically compares itself against the matching V0 baseline (checking `embedding_model` and `dimensions` match before computing lift).

---

## 3. How & Why the Metrics Improved

### Plain-English Refresher on Our Metrics
- **Recall@k (`Recall@1 / 5 / 10`)**: Out of *all* ground-truth answers for a query, what fraction appeared in the top `k` results? (Averaged across queries = **macro-averaged Recall@k**.)
- **Hit@1 (`P@1` / `Success@1`)**: On what fraction of queries was the **#1** result a ground-truth answer? (Differs sharply from `Recall@1` whenever queries have multiple ground-truth documents.)
- **MRR@10 (Mean Reciprocal Rank)**: How high did the **first** relevant answer appear? (`1/1 = 1.0` at rank 1, `1/2 = 0.5` at rank 2, `0` if missed in top 10.)
- **NDCG@10 (Normalized Discounted Cumulative Gain)**: Headline ranking metric—rewards retrieving **all** relevant answers near the very top, discounting lower positions logarithmically.

### End-to-End Stage V0 → Stage V1 Results

Recorded in [v1_direct-codebase.json](../../results/v1_direct-codebase.json) and [v1_reasoning.json](../../results/v1_reasoning.json):

| Benchmark Slice | Metric | Stage V0 (`voyage-4`) | Stage V1 (`gpt-6-luna` + `voyage-4`) | Delta (Lift) |
| :--- | :--- | ---: | ---: | ---: |
| **Direct Codebase** (90 docs / 737 chunks / 248 queries) | **NDCG@10** | 0.8053 | **0.8210** | **+0.0157** (+2.0%) |
| | **Recall@5** | 0.8798 | **0.8953** | **+0.0155** |
| | **Recall@10** | 0.9179 | **0.9413** | **+0.0234** (**-28.5% misses**) |
| | **MRR@10** | 0.7862 | **0.7868** | **+0.0006** |
| | Query Latency (`p50` / `p95`) | 3.70 / 3.94 ms | 3.68 / 3.97 ms | No regression |
| | Full Stage Cost | \$0.0078 | \$0.0912 | 87.8% input tokens cached |
| **Reasoning — `BRIGHT/pony`** (577 docs / 1,827 chunks / 112 queries) | **NDCG@10** | 0.1174 | **0.1772** | **+0.0598** (**+50.9% rel.**) |
| | **Recall@5** | 0.0764 | **0.1036** | **+0.0272** (+35.6% rel.) |
| | **Recall@10** | 0.1376 | **0.2144** | **+0.0768** (+55.8% rel.) |
| | **MRR@10** | 0.2125 | **0.2964** | **+0.0839** (+39.5% rel.) |
| | Query Latency (`p50` / `p95`) | 8.61 / 9.07 ms | 9.28 / 12.27 ms | ~Same ballpark |
| | Full Stage Cost | \$0.0471 | \$0.3648 | 86.1% input tokens cached |

### Why Direct Codebase Improved Modestly (+2.0% NDCG, -28.5% Top-10 Misses)
- **Ceiling effect**: `voyage-4` already hit `0.9179` Recall@10 in V0 because code-lookup queries often contain explicit identifier names.
- **Where V1 helped (`51` queries rescued vs. `39` shifted)**: Rescued orphaned code chunks missing architectural context.
  - **Example (`q_0007`)**: *"How is the initial corpus generated?"*
  - V0 missed `doc_2_chunk_5` completely (`NDCG@10 = 0.000`). V1's prepended summary explicitly mentioned *"evaluates an initial one-byte input to seed the corpus"*, moving it straight to **#1 (`NDCG@10 = 1.000`)**.
  - Cutting Recall@10 miss rate from `8.2% → 5.9%` (**28.5% fewer retrieval failures**) aligns closely with Anthropic's original blog findings (~35% reduction on older embeddings).

### Why Reasoning (`BRIGHT/pony`) Jumped +50.9% on NDCG@10
- **Long-doc chunking erases topic headers**: In `BRIGHT/pony`, 1,600-char chunks deep inside a tutorial page show isolated code snippets without repeating the page's concepts (*loops, conditionals, variables*).
- **Surface-word distraction in V0**:
  - **Example (`qid=45`)**: *"Write codes to print the numbers from 0 to n (include), skipping multiples of 2... template: `var n = read_from_file(env)`..."*
  - V0 latched onto `read_from_file` and `env`, returning file-I/O and readline source files (`NDCG@10 = 0.000`).
  - V1's LLM summary anchored the chunk to *"Pony control structures... `if` conditionals... `while`, `for`, and `repeat` loops, including `break` and `continue`"*, moving `Pony/4_control-structures.txt` to **#1 (`NDCG@10 = 0.000 → 0.410`)**.
- **Net effect**: **60 queries improved vs. only 18 regressed** (3.3:1 rescue ratio).

---

## 4. Official BRIGHT / `pytrec_eval` Verification (`Recall@1` & `Hit@1`)

Verified on all **112 / 112 queries** of `BRIGHT/pony` (`long_documents`) against `gold_ids_long` (`769` total gold links, average **6.87 gold docs/query**, `0` non-`N/A` `excluded_ids`) after **MaxP parent-document deduplication**, using the official `pytrec_eval.RelevanceEvaluator` implementation (`diff ≤ 5.55e-17` vs. our recorded harness across `NDCG@10`, `Recall@5`, `Recall@10`, and `MRR@10`):

| Metric (`BRIGHT/pony`, 112 queries) | Stage V0 | Stage V1 | Delta | Notes |
| :--- | ---: | ---: | ---: | :--- |
| **Macro-Averaged `Recall@1`** (`pytrec_eval: recall_1`) | **0.0167** (`0.016695`) | **0.0160** (`0.016026`) | -0.0007 | Theoretical ceiling = **0.1698** (`mean(1 / len(gold_ids_long))`) |
| **`Hit@1` / `P@1`** (`pytrec_eval: P_1`) | **0.1071** (`12 / 112`) | **0.1071** (`12 / 112`) | 0.0000 | Rank #1 is a gold doc on 12 queries in both V0 and V1 |
| **First-Hit at Rank 2–3** | `15 / 112` (13.4%) | **`28 / 112` (25.0%)** | **+13 queries** | Nearly doubled |
| **First-Hit at Rank 4–10** | `30 / 112` (26.8%) | **`49 / 112` (43.8%)** | **+19 queries** | Strong top-10 candidate recall |
| **Complete Miss in Top 10** | `55 / 112` (49.1%) | **`23 / 112` (20.5%)** | **-32 misses (-58%)** | Rescued 32 zero-hit queries into the top 10 |

### Why This Diagnostic Matters (Killer Interview Insight!)
- **Why `Recall@1` looks tiny (`~0.016`)**: Each `BRIGHT/pony` query has ~7 gold documents on average, so even a **100%-accurate** retriever can score at most `0.1698` on `Recall@1` (1 of ~7 found at rank 1). Always report `Hit@1` (`10.7%`) alongside `Recall@1` on multi-gold benchmarks so nobody misreads the scale.
- **Why `Hit@1` stayed flat (`12/112`) while `NDCG@10` jumped +50.9%**: Stage V1 dramatically fixed **Candidate Pool recall**—slashing complete top-10 misses from **55 → 23** and moving dozens of relevant documents into ranks 2–10—but first-stage bi-encoder dense search still lets boilerplate/source files sneak into rank #1.
- **Strategic takeaway for Stages V3–V5**: Once contextualization reliably brings the right documents into ranks 2–10, a second-stage **Reranker** (Stage V4, which reads query + candidate jointly) has rich evidence to promote from ranks 2–10 straight to **#1**—unlocking `Hit@1` and `Recall@1` gains that a bi-encoder alone cannot reach.

---

## 5. How Our Current Methodology Can Improve (Interview Prep)

Understanding **where V1 still falls short**—and *why*—is what turns a good project walkthrough into a senior-level systems answer. Improvements fall into two buckets: **Retrieval** (getting better results) and **Evaluation** (measuring them more rigorously under current BRIGHT standards).

### A. Improving the Retrieval Methodology

1. **Fix Rank #1 Precision with Second-Stage Reranking (Biggest Unlock for `Hit@1` & `Recall@1`)**
   - *Current gap*: V1 cut `BRIGHT/pony` top-10 misses by **58%** (`55 → 23`) and nearly doubled rank 2–3 hits (`15 → 28`), yet `Hit@1` stayed flat at `12/112` (`10.7%`). Bi-encoder **Dense Vectors** compress an entire chunk into one fixed vector independently of the query, so boilerplate source files still steal rank #1.
   - *How it improves*: Adding a **Cross-Encoder Reranker** (Stage V4a/V4c) or **Reasoning Reranker** (Stage V4b) inspects the query and each top-50 candidate *jointly* with full cross-attention, promoting the true relevant documents sitting at ranks 2–10 straight to **#1**.
2. **Add Query-Side Reasoning / Decomposition (Closing the BRIGHT Reasoning Gap)**
   - *Current gap*: Stage V1 only enriches the **document side**. On BRIGHT, queries are full coding problems (*"print numbers 0 to n skipping multiples of 2"* with a `read_from_file(env)` template) rather than clean keyword queries. Even great document summaries get drowned out by template boilerplate inside the query.
   - *How it improves*: **Query-side reasoning**—such as Stage V5's **Confidence-Gated Escalation Loop**—inspects weak initial hits and rewrites the coding problem into targeted concept sub-queries (*"Pony for/while loop syntax"*, *"Pony modulo operator and continue"*), directly addressing why BRIGHT was created.
3. **Combine Dense Vectors with Sparse Lexical/Learned Search (Hybrid Retrieval)**
   - *Current gap*: Pure Dense Vectors smooth over exact language keywords, operators, and symbol names (`continue`, `iso`, `recover`, `InProcessExecutor`).
   - *How it improves*: Fusing Dense Vectors with **BM25S** (Stage V3a) or learned sparse **SPLADE/miniCOIL** (Stage V3b) via RRF or Weighted Linear Fusion preserves exact lexical matches while keeping semantic recall.
4. **Eliminate LLM Ingestion Overhead with Native Contextual Embeddings**
   - *Current gap*: V1 requires an LLM call per chunk (~6 min and ~\$0.36 for 1,827 chunks on `BRIGHT/pony`), and short summaries can occasionally over-generalize or slightly shift already-good direct lookups (`39` minor regressions on Direct Codebase).
   - *How it improves*: **Stage V2 (`voyage-context-4`)** encodes all chunks of a Document together inside one document-aware embedding pass—zero LLM calls, lower ingestion latency/cost, and no summary-generation noise.
5. **Corpus Hygiene & Concept-Focused Context Prompts**
   - *Current gap*: `136` scraped Pony source files still start with raw HTML line-number columns (`1\n2\n...419`) that attract spurious matches, and our generic Anthropic summary prompt describes *what the chunk says* rather than *what programming concepts/problems it solves*.
   - *How it improves*: Cleaning scraper artifacts (measured cleanly as a controlled ablation) and testing concept-oriented context prompts can further sharpen retrieval without changing serving latency.

### B. Improving the Evaluation Methodology (Current BRIGHT Standards)

1. **Record Full BRIGHT Cutoffs Natively (`Recall@1`, `Hit@1`, `Recall@50/100`)**
   - Official `xlang-ai/BRIGHT` (`calculate_retrieval_metrics`, following BEIR / `trec_eval`) evaluates across `k_values = [1, 5, 10, 25, 50, 100]` for `NDCG@k`, `Recall@k`, `P@k`, `MAP@k`, and `MRR`.
   - Tracking **`Recall@1` and `Hit@1` (`P@1`)** alongside `NDCG@10` catches rank-1 bottlenecks immediately (as it just did for V1), while **`Recall@50 / Recall@100`** measures Candidate Pool ceiling before a Reranker runs.
2. **Always Verify Against `pytrec_eval` & Official `excluded_ids` Rules**
   - On `BRIGHT/pony`, `excluded_ids` is `['N/A']` for all 112 queries, so masking is a no-op today—but on other BRIGHT subsets (`leetcode`, `theoremqa`, `aops`), failing to exclude `excluded_ids` leaks invalid documents and inflates/distorts scores. Future runs should always verify against current BRIGHT repo conventions and `pytrec_eval` rather than assuming static rules.
3. **Report Multi-Gold Ceilings & Rescue/Regression Breakdowns**
   - Macro `Recall@1` has a dataset-specific ceiling (`0.1698` on `BRIGHT/pony` because queries average 6.87 gold docs). Pairing macro averages with **`Hit@1`**, **rescue vs. regression counts** (`60` rescued vs. `18` regressed), and statistical significance (e.g., paired bootstrap confidence intervals) prevents misreading small deltas on 112-query slices.

---

## 6. Quick Interview Defense Cheat Sheet

1. **Trade-off of Stage V1**: Zero query-latency or index-memory penalty (everything is precomputed at ingestion). You pay once at ingestion time (~\$0.09 for 737 chunks; ~\$0.36 for 1,827 chunks), cut ~74% by Prompt Caching and amortized to \$0.00 on cached replays.
2. **Why warmup-first scheduling matters**: Firing all chunks of a Document simultaneously yields 0% Prompt Cache hits. Warming chunk 0 per Document first while warming other Documents in parallel preserves both 8x throughput and 86–88% cache-hit rates.
3. **Why test Stage V2 next (`voyage-context-4`)**: V1 pays an LLM call per chunk at ingestion time. Stage V2 uses a natively document-aware embedding model with zero LLM calls, letting us compare **LLM-prepended context (V1) vs. native contextual embeddings (V2)** apples-to-apples on quality, latency, and cost.

---

## 7. Prerequisites & Reproduction

| Requirement | Details | Why It Is Needed |
| :--- | :--- | :--- |
| **Python 3.12+** (tested on `3.13.5`) | Installed locally | Strict typing (`mypy --strict`), `tomllib`, `ThreadPoolExecutor`. |
| **`uv`** (`0.11+`) | Package & virtualenv manager | Manages `pyproject.toml` / `uv.lock` (`openai`, `tiktoken`, `voyageai`, `qdrant-client`, `pyarrow`). |
| **OpenAI API Key** | `OPENAI_API_KEY=...` in `.env` (gitignored; see `.env.example`) | Generates `gpt-6-luna` chunk contexts on cold Stage V1 runs (not needed for warm replays or tests). |
| **Voyage AI API Key** | `VOYAGE_API_KEY=...` in `.env` | Generates `voyage-4` Dense Vectors on cold runs (not needed for warm replays or tests). |
| **Stage V0 Baseline Records** | `results/v0_direct-codebase.json` and `results/v0_reasoning.json` | Optional, but required to compute automatic `lift_vs_baseline` deltas (and reuses cached V0 query vectors). |
| **Offline `tiktoken` Cache** | `cache/tiktoken/` (auto-populated on first cold dry-run) | Allows exact `o200k_base` dry-run token counts offline; 100%-warm replays skip `tiktoken` altogether. |

### Quick Reproduction Commands
```powershell
uv sync
uv run cr2 run --stage v1 --slice all --dry-run   # Exact token & USD projection (0 API calls)
uv run cr2 run --stage v1 --slice all --yes       # Cold run (generates contexts, embeds, evaluates)
uv run cr2 run --stage v1 --slice all             # Warm replay (0 API calls, $0.00 actual cost, works offline)
uv run pytest                                     # 49 unit & integration tests (offline, zero API calls)
uv run mypy src/ tests/                           # Strict static type check
uv run ruff check src/ tests/                     # Linting
```
