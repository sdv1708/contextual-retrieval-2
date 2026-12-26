# Stage V2 Study Guide — Native Contextualized Chunk Embeddings (`voyage-context-4`)

A plain-English engineering and interview prep guide covering every concept introduced in Issue #4 (**Stage V2** using Voyage AI's `voyage-context-4`), how it replaces Stage V1's LLM summary pass, every production edge case we handled (oversized documents, UTF-8 token bounds, retries, bisection fallback, cache keying), how it compares against V0 and V1 on **accuracy-per-dollar** and **ingestion speed**, and our automated official `pytrec_eval` verification on `BRIGHT/pony`.

---

## 1. The Core Idea: Stage V0 vs. Stage V1 vs. Stage V2

When you split a long **Document** (a source code file or language tutorial) into small **Chunks**, each chunk loses sight of the rest of the page. Three stages solve this in three very different ways:

- **Stage V0 (Baseline — Isolated Chunks)**: Embed each raw **Chunk** completely alone (`voyage-4`). Fast and cheap, but orphaned chunks lose document context.
- **Stage V1 (LLM-Prepended Context)**: Before embedding, call an LLM (`gpt-6-luna`) once *per chunk* with the full parent **Document** to write a 1–3 sentence summary, prepend that text to the chunk, and embed the combined text (`voyage-4`). Strong quality lift, but requires an expensive LLM ingestion pass (even with Prompt Caching).
- **Stage V2 (Native Contextualized Chunk Embeddings)**: Skip the LLM completely. Send **all ordered Chunks of a parent Document together** in a single call to a document-aware embedding model (`voyage-context-4`). Inside one transformer forward pass, each chunk attends to its sibling chunks and directly emits a context-aware **Dense Vector**.

```text
V0:  [Raw Chunk] ───────────────────────────────────────────────────────▶ voyage-4 ────────▶ Qdrant
V1:  [Full Doc + Chunk] ─▶ gpt-6-luna ─▶ [Summary + Chunk] ─────────────▶ voyage-4 ────────▶ Qdrant
V2:  [Doc: [Chunk 0, Chunk 1, ..., Chunk N]] ──(single document pass)──▶ voyage-context-4 ─▶ Qdrant
```

### Why This Matters
- **Zero LLM calls at ingestion**: No prompt engineering, no summary hallucination, no per-chunk LLM latency, and no output-token billing.
- **Zero query-time penalty**: At search time, Qdrant still runs a normal 1024-dimensional cosine similarity lookup with the exact same index memory (`7.27 MB` / `18.01 MB`) as V0 and V1.
- **Shared Voyage-4 space & native query mode**: Queries are embedded via `contextualized_embed(..., input_type="query")` using the same `voyage-context-4` model (`1024d`).

---

## 2. Every Engineering Concept Explained Simply

### A. Native Document-Aware Chunk Embeddings ([embeddings.py](../../src/contextual_retrieval/embeddings.py))
- **Plain-English explanation**: Standard embedding models (`client.embed(texts)`) treat each string in a batch independently—chunk 3 has no idea chunk 0 exists. Voyage AI's contextualized endpoint (`client.contextualized_embed(inputs)`) takes a **nested list** `List[List[str]]`, where each inner list is one parent **Document** broken into its ordered **Chunks**:
  ```python
  inputs = [
      ["doc1_chunk0", "doc1_chunk1", "doc1_chunk2"],  # Document 1
      ["doc2_chunk0", "doc2_chunk1"],                 # Document 2
  ]
  ```
  The model encodes every chunk *while seeing the whole inner list*, returning one 1024-d **Dense Vector** per chunk.
- **Queries**: Queries have no sibling chunks, so `VoyageContextualizedEmbedder.embed_queries()` wraps each query as a 1-element inner list (`inputs=[[q] for q in queries]`, `input_type="query"`).
- **Response ordering safety**: Voyage returns `response.results` where each item carries an `index`. `_ordered_results()` sorts by `index` and verifies exact `0..N-1` coverage so out-of-order responses can never misalign vectors with documents.

### B. Grouping Chunks by Parent Document in Original Order ([embeddings.py](../../src/contextual_retrieval/embeddings.py))
- **The requirement**: Document-aware attention depends on chunks appearing in their real reading order (`original_index = 0, 1, 2, ...`), while our Qdrant indexer expects `chunk_vectors[i]` to line up 1:1 with `corpus.chunks[i]`.
- **How `group_corpus_documents()` solves it**:
  1. Walks each **Document** in the **Corpus** while tracking each chunk's flat position (`flat_idx`) in `corpus.chunks`.
  2. Sorts that document's chunks by `(chunk.original_index, local_idx)`.
  3. Emits a `DocumentChunkGroup(chunk_texts, corpus_indices)`.
  4. After embedding, `embed_corpus()` scatters each returned vector back into `final_vectors[flat_idx]`.
- **Why this is clean**: Even if an upstream loader ever provides a Document's chunks out of order, Voyage *always* sees true document order and Qdrant *always* gets vectors aligned to `corpus.chunks`.

### C. Oversized Documents & the UTF-8 Byte-Length Fast Path ([embeddings.py](../../src/contextual_retrieval/embeddings.py), [registry.toml](../../config/registry.toml))
- **Real production problem we found on `BRIGHT/pony`**:
  - `voyage-context-4` enforces a **32,000-token context window per inner list (document)** when passing pre-chunked `List[List[str]]`.
  - When we profiled `BRIGHT/pony`, 575 of 577 documents fit comfortably (≤ 18,798 tokens), **but 2 documents exceeded 32,000 tokens**:
    - `Pony/net-OSSockOpt-.txt`: **43,017 tokens** (80 chunks)
    - `Pony/src-net-ossockopt-.txt`: **34,339 tokens** (66 chunks)
  - Sending those 2 documents unsplit would crash with `InvalidRequestError`.
- **Proactive Windowing (`max_tokens_per_document = 28000`)**:
  - Configured with a 4,000-token safety buffer below Voyage's 32,000 hard limit (to absorb tokenizer differences between `o200k_base` and Voyage's tokenizer).
  - Normal documents stay as **1 group** (`90 → 90` on Direct Codebase; `575` of `577` on `BRIGHT/pony`).
  - Only the 2 oversized documents split into 2 contiguous ordered windows each (`577 docs → 579 groups`), preserving reading order with zero dropped chunks.
- **UTF-8 Byte-Length Fast Path (great interview detail!)**:
  - Initializing `tiktoken` on a 100%-warm offline replay is unnecessary if a document is obviously small.
  - **Subtle trap**: Python's `len(text)` counts Unicode *characters*, NOT bytes. Under byte-level BPE (`o200k_base`), multi-byte Unicode (emoji, CJK) can expand to **2–4 tokens per character**—so `len(text) <= max_doc_tokens` is *not* a valid upper bound!
  - **Fix**: Check `sum(len(c.encode("utf-8")) ...) <= max_doc_tokens`. Because byte-level BPE emits at most 1 token per UTF-8 byte, UTF-8 byte length is a **mathematically valid upper bound** that costs nanoseconds and skips loading `tiktoken` on normal documents and warm replays.

### D. Three-Constraint Batch Packing ([embeddings.py](../../src/contextual_retrieval/embeddings.py))
- Voyage's `/v1/contextualizedembeddings` endpoint enforces **three simultaneous limits per HTTP request**:
  1. **Max documents (`inputs` list length)**: capped via `max_batch_size = 64` (API ceiling 1,000; 64 keeps requests fast and checkpoints frequently into SQLite).
  2. **Max chunks per request**: `max_chunks_per_batch = 16000`.
  3. **Max total tokens per request**: `max_tokens_per_batch = 96000` (safety buffer below Voyage's 120,000 ceiling).
- `_pack_document_batches()` greedily packs uncached document groups into the fewest API requests without breaking *any* of those three ceilings (for example, all 90 Direct Codebase documents fit in just **2** document calls + **4** query calls = **6 total API calls**, and all 579 `BRIGHT/pony` groups + 112 queries fit in **18 total API calls**!).
- `_pack_query_batches()` similarly bounds query batches by both `max_batch_size` and `max_tokens_per_batch`.

### E. Two-Layer Fault Tolerance: Retries + Reactive Bisection + Sub-Batch Checkpointing ([embeddings.py](../../src/contextual_retrieval/embeddings.py))
Production embedding pipelines face **two totally different classes of failure**, so we handle them at two different layers:

```text
Voyage API Call
 ├── Transient failure (429 RateLimit, 503 Unavailable, 500 ServerError, Timeout, APIConnectionError)
 │     └── Layer 1 (VoyageContextualizedEmbedder._call_with_retry):
 │         Exponential backoff (1s, 2s, 4s, ..., capped at 16s) up to max_retries.
 │         Non-retryable errors (AuthenticationError, InvalidRequestError) fail immediately.
 │
 └── Size/limit failure (InvalidRequestError — e.g. Voyage's tokenizer counted >32k or >120k tokens)
       └── Layer 2 (CachedContextualizedEmbedder._embed_and_cache_doc_batch):
           1. Multi-doc batch?  ──▶ Bisect batch in half & recurse (checkpoint each succeeded half to SQLite!)
           2. Single multi-chunk doc? ──▶ Bisect chunks in half, embed both halves in order, reassemble & cache
           3. Single chunk still rejected? ──▶ Re-raise immediately (no infinite recursion)
```

- **Why we disabled SDK-internal retries (`VoyageClient(..., max_retries=1)`)**:
  - `voyageai`'s built-in retry controller only retries `RateLimitError`, `ServiceUnavailableError`, and `Timeout`—it does **not** retry `APIConnectionError` or `ServerError`.
  - Setting `max_retries=1` in the SDK avoids nested `3 × 3 = 9` retry storms and gives `_call_with_retry()` full, testable control (via an injectable `sleep_fn`) over all 5 transient error types.
- **Why sub-batch checkpointing matters**:
  - Whenever a batch (or bisected sub-batch) succeeds, `_store_doc_batch()` writes its vectors to SQLite immediately. If a later document fails mid-run, every already-paid embedding is safely saved and never billed twice.

### F. Context-Sensitive Deterministic Artifact Cache ([embeddings.py](../../src/contextual_retrieval/embeddings.py), [cache.py](../../src/contextual_retrieval/cache.py))
- **Why V2 cannot reuse V0/V1's single-chunk cache key**:
  - In V0/V1, a chunk's vector depends only on that single chunk string (`dense_embeddings` namespace).
  - In V2, chunk 0's vector changes whenever **any sibling chunk in its parent Document is edited, added, removed, or reordered**.
- **Our deterministic cache key (`contextualized_dense_embeddings` namespace)**:
  ```python
  {
      "provider": "voyage",
      "model_id": "voyage-context-4",
      "dimensions": 1024,
      "input_type": "document",
      "chunks": [chunk_0, chunk_1, ..., chunk_n],  # exact ordered list!
  }
  ```
  - Hashed with SHA-256 over canonical sorted JSON (`ArtifactCache.make_key`).
  - Stores `CachedDocumentVectors(vectors=[...], tokens=allocated_tokens)`.
  - **Batch token apportionment**: Voyage returns one `total_tokens` integer per multi-document request. `_apportion_tokens()` splits that exact integer across the documents proportionally by character length (preserving exact sum), so warm replays reproduce identical `total_tokens` and `estimated_api_cost_usd` with **`\$0.00` actual spend and 0 API calls**.
  - **Queries**: Queries have no siblings, so they reuse `dense_embeddings` keyed with `model_id="voyage-context-4"` and `input_type="query"` (zero collision with `voyage-4`).

### G. Dry-Run Cost Estimator & Fail-Fast Model Validation ([pipeline.py](../../src/contextual_retrieval/pipeline.py), [cli.py](../../src/contextual_retrieval/cli.py))
- **Dry-run accuracy**: `estimate_stage_v2_cost()` inspects both the document-group cache and query cache before touching Voyage, tokenizes only uncached work, and prints projected token counts and USD spend:
  - **Direct Codebase**: Projected `\$0.015286` vs actual `\$0.015939` (within 4.1%).
  - **Reasoning (`BRIGHT/pony`)**: Projected `\$0.086535` vs actual `\$0.096698` (within 10.5%; difference is purely `o200k_base` vs Voyage's tokenizer on Pony code).
  - **Warm replay dry-run**: `0` document misses, `0` query misses, `\$0.000000` projected spend—skips interactive confirmation automatically.
- **Fail-fast validation**: `_resolve_v2_spec()` checks `embed_spec.contextualized` *before* dry-run estimation or confirmation prompts, so `--stage v2 --model voyage-4 --dry-run` fails immediately instead of printing a bogus cost estimate.
- **Shared CLI guard**: `_STAGE_CAPABILITIES` and `_guard_paid_stage()` unify dry-run/confirmation handling cleanly across Stages V1 and V2 without duplicated `if/elif` trees.

### H. Official BRIGHT Evaluation Methodology (`Recall@1`, `Hit@1`) & Automated `pytrec_eval` Parity ([evaluation.py](../../src/contextual_retrieval/evaluation.py), [test_evaluation.py](../../tests/test_evaluation.py))
- Before scoring, we verified the current official `xlang-ai/BRIGHT` evaluation implementation (`calculate_retrieval_metrics` in `retrievers.py`):
  - Uses `pytrec_eval.RelevanceEvaluator` over binary relevance judgments (`gold_ids_long` for the `long_documents` split) and masks `excluded_ids` (confirmed `['N/A']` for all 112 `BRIGHT/pony` queries).
  - Computes **`Recall@1`** (`recall_1 = hits_in_top_1 / total_gold_docs`) and **`Hit@1`** (`P_1` / `success_1 = 1.0 if top_1 in gold_docs else 0.0`).
- **Why you MUST report `Recall@1` and `Hit@1` separately on multi-gold benchmarks**:
  - `BRIGHT/pony` queries average **6.87 Golden Documents** (`111 / 112` queries have > 1 gold doc).
  - If a query has 7 Golden Documents and rank #1 is correct:
    - `Hit@1` = **`1.0000`** (rank #1 was a hit!)
    - `Recall@1` = **`1 / 7 = 0.1429`** (even a *perfect* retriever can only score a macro-average `Recall@1` of **`0.1698`** on `BRIGHT/pony`!).
- **Permanent automated verification**: Added `pytrec-eval-terrier` to dev dependencies and added `test_evaluate_rankings_matches_official_pytrec_eval()` in [test_evaluation.py](../../tests/test_evaluation.py), which verifies both synthetic multi-gold rankings and our recorded [v2_reasoning.json](../../results/v2_reasoning.json) against official `pytrec_eval` on every test run (`max_diff = 0.00e+00`).

---

## 3. Full Three-Stage Results: Accuracy-per-Dollar & Ingestion Speed

Recorded in [v2_direct-codebase.json](../../results/v2_direct-codebase.json) and [v2_reasoning.json](../../results/v2_reasoning.json):

### Slice 1 — Direct Codebase (90 docs / 737 chunks / 248 queries, chunk-level)

| Metric | Stage V0 (`voyage-4`) | Stage V1 (`gpt-6-luna` + `voyage-4`) | Stage V2 (`voyage-context-4`) | V2 vs V0 | V2 vs V1 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **NDCG@10** | 0.8053 | **0.8210** | 0.8037 | -0.0016 | -0.0173 |
| **Recall@1** | — | — | **0.6210** | — | — |
| **Hit@1** | 0.6774 (168/248) | **0.6815 (169/248)** | 0.6371 (158/248) | -0.0403 | -0.0444 |
| **Recall@5** | 0.8798 | **0.8953** | 0.8862 | **+0.0064** | -0.0091 |
| **Recall@10** | 0.9179 | **0.9413** | **0.9402** | **+0.0223 (-27% misses)** | -0.0011 |
| **Complete Top-10 Misses** | 13 / 248 | 11 / 248 | **10 / 248** | **-3 misses** | **-1 miss** |
| **MRR@10** | 0.7862 | **0.7868** | 0.7575 | -0.0287 | -0.0293 |
| **Query Latency (`p50` / `p95`)** | 3.70 / 3.94 ms | 3.68 / 3.97 ms | 3.94 / 4.20 ms | ~Flat | ~Flat |
| **Index Memory** | 7.270 MB | 7.270 MB | 7.270 MB | Identical | Identical |
| **API Ingestion Time (ctx + emb)** | — | 153.74s (`141.16s` + `12.58s`) | **11.96s** (`0.00s` + `11.96s`) | — | **12.8× faster** |
| **Full Stage API Cost** | \$0.0078 | \$0.0912 | **\$0.0159** | +\$0.0081 | **5.7× cheaper (-82.5%)** |

### Slice 2 — Reasoning (`BRIGHT/pony` `long_documents`, 577 docs / 1,827 chunks / 112 queries, document-level)

Verified against official `pytrec_eval` (`max_diff = 0.00e+00` across every metric):

| Metric | Stage V0 (`voyage-4`) | Stage V1 (`gpt-6-luna` + `voyage-4`) | Stage V2 (`voyage-context-4`) | V2 vs V0 | V2 vs V1 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **NDCG@10** | 0.1174 | 0.1772 | **0.1837** | **+0.0663 (+56.5%)** | **+0.0065 (+3.7%)** |
| **Recall@1** (`pytrec_eval: recall_1`) | 0.0167 | 0.0160 | **0.0185** | **+0.0018 (+10.7%)** | **+0.0025 (+15.3%)** |
| **Hit@1** (`pytrec_eval: P_1 / success_1`) | 0.1071 (12/112) | 0.1071 (12/112) | **0.1161 (13/112)** | **+0.0089** | **+0.0089** |
| **First-Hit at Rank 2–3** | 15 / 112 (13.4%) | 28 / 112 (25.0%) | **38 / 112 (33.9%)** | **+23 queries (2.5×)** | **+10 queries** |
| **First-Hit at Rank 1–3 (Top-3 Hit)** | 27 / 112 (24.1%) | 40 / 112 (35.7%) | **51 / 112 (45.5%)** | **+24 queries** | **+11 queries** |
| **Complete Top-10 Misses** | 55 / 112 (49.1%) | 23 / 112 (20.5%) | **22 / 112 (19.6%)** | **-33 misses (-60%)** | **-1 miss** |
| **Recall@5** | 0.0764 | 0.1036 | **0.1223** | **+0.0459 (+60.0%)** | **+0.0186 (+18.0%)** |
| **Recall@10** | 0.1376 | 0.2144 | **0.2145** | **+0.0769 (+55.9%)** | **+0.0001** |
| **MRR@10** | 0.2125 | 0.2964 | **0.3152** | **+0.1027 (+48.3%)** | **+0.0187 (+6.3%)** |
| **Index Memory** | 18.008 MB | 18.008 MB | 18.008 MB | Identical | Identical |
| **Embedding Latency (API)** | — | 37.28s (+ ~6 min cold LLM) | **28.05s (0s LLM, 18 calls)** | — | **~10×+ faster cold** |
| **Full Stage API Cost** | \$0.0471 | \$0.3648 | **\$0.0967** | +\$0.0496 | **3.8× cheaper (-73.5%)** |

*(Note: Local Qdrant SQLite indexing takes ~123s on Direct Codebase and ~304s on Reasoning across all stages because it is local disk upsert overhead; the API ingestion comparison above isolates the actual LLM + embedding compute you pay for and wait on.)*

### Why the Two Slices Behaved Differently (Great Systems Insight!)

1. **Why V2 Swept Every Metric on `BRIGHT/pony` (`68` queries improved vs `24` regressed vs V0; `48` vs `42` vs V1)**:
   - Long Pony tutorial pages explain concepts across many sequential sections (`4_control-structures.txt`, `5_methods.txt`). Because `voyage-context-4` attends directly across all chunks of a page, every code-example chunk absorbs its surrounding prose without lossy 2-sentence LLM compression.
   - **Real rescue example (`qid=1`)**: *"Please write a program that calculates the number of leap years between 1 and given year (include)..."*
     - **V0 (`NDCG@10 = 0.0000`)**: Distracted by file-reading boilerplate (`src-files-file_path-.txt`, `src-buffered-reader-.txt`).
     - **V1 (`NDCG@10 = 0.1131`)**: Returned `itertools-Iter` and `math-is_prime`.
     - **V2 (`NDCG@10 = 0.5503`)**: Put `Pony/5_methods.txt` straight at **#1**!
   - **Candidate Pool unlock**: Top-3 hit rate jumped from **24.1% (V0) → 35.7% (V1) → 45.5% (V2)**, giving our future **Stage V4 Reranker** dramatically stronger top candidates to promote into **#1**.

2. **Why V2 Matched V1's Top-10 Recall on Direct Codebase (`0.9402` vs `0.9413`) but Was Slightly Softer on Rank-1 (`MRR@10: 0.7575` vs `0.7868`)**:
   - **Where V2 won**: Ambiguous context-dependent questions like `q_0214` (*"What execution environment is used in this example?"*) and `q_0106` (*"What company owns the copyright to this code?"*) jumped from **0.0000 → 1.0000**, and complete top-10 misses hit an all-time low (**10 / 248**).
   - **Where V2 softened**: Exact-symbol lookups like `q_0231` (*"What is the purpose of the `WideLife` template class used in the code?"*) regressed (`1.0000 → 0.0000`) because native document-level attention diffused broader file semantics across an 83-chunk C++ file (`doc_70`), crowding out the single exact symbol match (`doc_84_chunk_1`).
   - **Strategic takeaway for Stage V3 (Hybrid Sparse + Dense)**: Combining `voyage-context-4`'s rich semantic context with **BM25 / learned sparse lexical search** directly fixes exact-symbol lookups (`WideLife`, `salt`) while keeping V2's massive reasoning lift and 4–6× cost advantage over V1!

---

## 4. Codebase Map (Concept → File → Symbol)

| Concept | File | Key Symbols |
| :--- | :--- | :--- |
| Stage V2 & `voyage-context-4` config | [config/registry.toml](../../config/registry.toml) | `[stages.v2]`, `[models."voyage-context-4"]` |
| Contextualized model schema | [registry.py](../../src/contextual_retrieval/registry.py) | `ModelSpec` (`contextualized`, `max_tokens_per_document`, `max_tokens_per_batch`, `max_chunks_per_batch`) |
| V2 domain schemas & `Recall@1`/`Hit@1` | [domain.py](../../src/contextual_retrieval/domain.py) | `ContextualizedEmbeddingBatch`, `StageV2CostEstimate`, `RetrievalMetrics`, `QueryEvaluation` |
| Document grouping & UTF-8 fast path | [embeddings.py](../../src/contextual_retrieval/embeddings.py) | `DocumentChunkGroup`, `group_corpus_documents` |
| Voyage API client & transient retries | [embeddings.py](../../src/contextual_retrieval/embeddings.py) | `VoyageContextualizedEmbedder`, `_call_with_retry`, `_ordered_results` |
| Batch packing, bisection fallback & cache | [embeddings.py](../../src/contextual_retrieval/embeddings.py) | `CachedContextualizedEmbedder`, `contextualized_doc_cache_payload`, `_pack_document_batches`, `_embed_and_cache_doc_batch` |
| Dry-run estimator & Stage V2 runner | [pipeline.py](../../src/contextual_retrieval/pipeline.py) | `_resolve_v2_spec`, `estimate_stage_v2_cost`, `run_stage_v2`, `_compute_baseline_lift` |
| CLI `--stage v2` & capability dispatch | [cli.py](../../src/contextual_retrieval/cli.py) | `_STAGE_CAPABILITIES`, `_guard_paid_stage`, `_print_v2_cost_estimate`, `run` |
| `Recall@1` / `Hit@1` scoring | [evaluation.py](../../src/contextual_retrieval/evaluation.py) | `_hit_at_k`, `evaluate_rankings` |
| Unit, integration & `pytrec_eval` tests | [test_v2_embeddings.py](../../tests/test_v2_embeddings.py), [test_v2_pipeline.py](../../tests/test_v2_pipeline.py), [test_evaluation.py](../../tests/test_evaluation.py) | 22 new tests + official `pytrec_eval` parity check |

---

## 5. Interview Defense Playbook (Top 8 Questions)

1. **Q: How is Stage V2 fundamentally different from Anthropic's original Contextual Retrieval (Stage V1)?**
   - **A:** V1 runs an LLM once per chunk to *generate text* that gets prepended before standard embedding. V2 eliminates the LLM entirely—it feeds all ordered chunks of a Document into a single document-aware embedding forward pass (`voyage-context-4`), where chunks attend to their siblings natively. On `BRIGHT/pony`, V2 actually **beat V1 on every metric** (`NDCG@10: 0.1837 vs 0.1772`, `Recall@5: 0.1223 vs 0.1036`, `MRR@10: 0.3152 vs 0.2964`) at **3.8× lower cost** (`\$0.097 vs \$0.365`) and **~10× faster cold API ingestion**.

2. **Q: Why couldn't you just reuse the existing single-chunk Artifact Cache keys for V2?**
   - **A:** Because contextualized embeddings are **not** a pure function of one chunk—chunk `i`'s vector changes if sibling chunk `j` is edited or reordered. Keying by the SHA-256 of `(provider, model_id, dimensions, input_type, ordered_chunks)` guarantees deterministic hits and automatic invalidation if any sibling or chunk order changes.

3. **Q: What happens when a Document is larger than the embedding model's 32,000-token context window?**
   - **A:** We hit that exact case on 2 `BRIGHT/pony` documents (`43k` and `34k` tokens). We handle it in two layers: proactively splitting documents over `max_tokens_per_document = 28,000` into contiguous ordered windows, **and** reactively bisecting batches or single documents if Voyage's tokenizer still raises `InvalidRequestError`.

4. **Q: Why check UTF-8 byte length instead of `len(text)` for the fast-path token check?**
   - **A:** In byte-level BPE tokenizers like `o200k_base`, a single multi-byte Unicode character (like an emoji or CJK character) can encode into 2–4 tokens, so character length can *underestimate* token count and skip required windowing. UTF-8 byte length is a guaranteed upper bound on BPE tokens while still avoiding tokenizer startup on normal documents and warm replays.

5. **Q: Why disable the Voyage SDK's built-in retries (`max_retries=1`) and write your own retry loop?**
   - **A:** Inspecting the `voyageai` SDK showed its internal retry loop only catches `RateLimitError`, `ServiceUnavailableError`, and `Timeout`—it lets `APIConnectionError` and `ServerError` crash immediately. Owning the retry loop in `VoyageContextualizedEmbedder._call_with_retry` covers all 5 transient failures, avoids multiplicative retry storms, and makes retry/exhaustion behavior 100% unit-testable without sleeping.

6. **Q: How do you avoid losing paid API work if a large batch fails halfway through?**
   - **A:** Every packed batch (and every succeeded half during reactive bisection) checkpoints directly to SQLite via `_store_doc_batch()`. Re-running after a failure skips every already-embedded document with zero duplicate spend.

7. **Q: Why did `Recall@1` (`0.0185`) look tiny compared to `Hit@1` (`0.1161`) on `BRIGHT/pony`?**
   - **A:** Each `BRIGHT/pony` query has ~6.87 Golden Documents on average (`111/112` queries have multiple gold docs). `Recall@1` divides the 1 possible hit at rank #1 by all ~7 gold docs (capping the theoretical maximum at `0.1698`), whereas `Hit@1` (`P@1` / `Success@1`) asks "was the #1 result relevant?". Reporting both—verified to `0.00e+00` against official `pytrec_eval`—keeps multi-gold evaluation honest.

8. **Q: If V2 beat V1 on `BRIGHT/pony`, why did `MRR@10` dip slightly on Direct Codebase—and what fixes it next?**
   - **A:** Native document attention blurs slightly toward document-level themes, which occasionally lets a dense multi-chunk file outrank an exact identifier match (e.g., `WideLife`). That directly motivates **Stage V3 (Hybrid Dense + Sparse BM25/SPLADE)** to lock in exact-token matches and **Stage V4 (Reranker)** to convert V2's big top-3/top-10 recall gains (`45.5%` top-3 hit rate on `BRIGHT/pony`) into rank-1 precision.

---

## 6. Prerequisites & Reproduction

| Requirement | Details | Why It Is Needed |
| :--- | :--- | :--- |
| **Python 3.12+** (tested on `3.13.5`) | Local runtime | Strict typing (`mypy --strict`), PEP 695 generics, `tomllib`. |
| **`uv`** | Dependency manager | Installs runtime + dev dependencies including `voyageai` and `pytrec-eval-terrier`. |
| **Voyage AI API Key** | `VOYAGE_API_KEY=...` in `.env` | Required only for cold Stage V2 runs (not needed for warm replays, dry-runs, or tests). |
| **Stage V0 Baseline Records** | `results/v0_direct-codebase.json`, `results/v0_reasoning.json` | Used to compute automatic `lift_vs_baseline` deltas against V0. |

### Quick Reproduction Commands
```powershell
uv sync
uv run cr2 run --stage v2 --slice all --dry-run   # Exact token & USD projection (0 API calls)
uv run cr2 run --stage v2 --slice all --yes       # Cold run (groups docs, embeds via voyage-context-4, evaluates)
uv run cr2 run --stage v2 --slice all             # Warm replay (0 API calls, $0.00 actual cost, works offline)
uv run pytest                                     # 71 tests including official pytrec_eval parity
uv run mypy src/ tests/                           # Strict static type check
uv run ruff check src/ tests/                     # Linting
```
