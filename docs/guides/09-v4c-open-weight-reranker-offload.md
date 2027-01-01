# Stage V4c — Open-Weight Reranker Offload (`Qwen3-Reranker-0.6B`)

Stage V4c asks whether a free, open-weight Reranker can replace the hosted one. The model is scored
away from this repo (on a Colab GPU), and the scores are imported into the Artifact Cache. After
that, `cr2 run --stage v4c` behaves like any other rerank stage: no GPU, no API call.

## Result on `reasoning-official`

**Qwen3-Reranker-0.6B makes the ranking worse, and the damage grows with depth.** At N=50 it scores
nDCG@10 0.0928. No reranking scores 0.1390 and `rerank-3` scores 0.2795.

All rows reorder the same Candidate Pools (SPLADE + V2, RRF, 112 queries), at N=50:

| System | nDCG@10 | Recall@1 | Hit@1 | Recall@5 | Recall@10 | MRR@10 |
|---|---:|---:|---:|---:|---:|---:|
| First stage, no Reranker | 0.1390 | 0.0076 | 0.1607 | 0.0498 | 0.0742 | 0.3138 |
| `rerank-3` | 0.2795 | 0.0423 | 0.6875 | 0.0898 | 0.1218 | 0.7521 |
| `rerank-3-lite` | 0.2619 | 0.0495 | 0.7054 | 0.0812 | 0.1077 | 0.7643 |
| `gpt-5.2` (V4b) | 0.2241 | 0.0203 | 0.3393 | 0.0700 | 0.1159 | 0.4743 |
| `gpt-6-luna` (V4b) | 0.2168 | 0.0161 | 0.2946 | 0.0757 | 0.1162 | 0.4443 |
| `Qwen3-Reranker-0.6B` (V4c) | 0.0928 | 0.0057 | 0.0625 | 0.0292 | 0.0587 | 0.1839 |

Paired nDCG@10 differences for `Qwen3-Reranker-0.6B`, with 95% bootstrap intervals:

| N | nDCG@10 | minus first stage | minus `rerank-3` at the same N |
|---:|---:|---|---|
| 20 | 0.1287 | −0.0103 [−0.0326, +0.0105] | −0.1081 [−0.1266, −0.0901] |
| 50 | 0.0928 | −0.0462 [−0.0718, −0.0216] | −0.1867 [−0.2087, −0.1649] |
| 100 | 0.0604 | −0.0786 [−0.1071, −0.0517] | −0.2366 [−0.2587, −0.2149] |

Sources: `results/analysis_rerank_reasoning-official_n{20,50,100}.json` (and `.md`), built from
`results/v4c_reasoning-official.json`, `results/v4a_reasoning-official.json`,
`results/v4a_reasoning-official_rerank-3-lite.json` and the two
`results/v4b_reasoning-official*_pool100.json` records (V4b has no N=100 run). Nothing in V4c was
tuned: model, instruction and
depths were fixed before any metric was computed.

### Much of `rerank-3`'s lead is one passage

`Pony/5_methods_1.txt` is gold for 105 of 112 queries. At N=50:

| System | That passage at rank 1 | nDCG@9 without it | nDCG@10 without it (lower bound) |
|---|---:|---:|---:|
| First stage | 8.9% | 0.0811 | 0.0784 |
| `rerank-3` | 66.1% | 0.1447 | 0.1378 |
| `rerank-3-lite` | 66.1% | 0.1115 | 0.1060 |
| `gpt-5.2` | 15.2% | 0.1650 | 0.1569 |
| `gpt-6-luna` | 11.6% | 0.1585 | 0.1496 |
| `Qwen3-Reranker-0.6B` | 2.7% | 0.0597 | 0.0592 |

The passage is removed from rankings and gold sets, and one query with no other gold is skipped.
Records keep ten results per query, so removing one can leave nine: nDCG@9 is exact, nDCG@10 is a
lower bound. Without that passage the two LLM rerankers score above `rerank-3`, while
`Qwen3-Reranker-0.6B` stays below the first stage.

### Is the low score a bug?

The checks say no:

- The prompt is the model card's "Using Transformers" recipe with its default instruction:
  *"Given a web search query, retrieve relevant passages that answer the query"*.
- Each scoring run compares 16 pairs with the card's own code path in float32. The largest
  difference in P(yes) was 0.018 (`reference_check` in
  `offload/scores/reasoning-official.scores.cpu.json.gz`).

A likely reason, not tested: the gold passages are general Pony syntax pages, which do not look like
an answer to "write a prime checker". The instruction asks for passages that answer the query. A
task-specific instruction might help, but it would have to be chosen on the dev queries only.

## How the loop works

| Step | Command or file |
|---|---|
| Export | `cr2 rerank-export` writes `offload/bundles/<slice>.pools.json.gz` |
| Score | `notebooks/v4c_colab_reranker.ipynb`, which runs `src/contextual_retrieval/offload_scorer.py` |
| Import | `cr2 rerank-import` validates the file and writes the Artifact Cache |
| Evaluate | `cr2 run --stage v4c`, then `cr2 rerank-compare` |

- **The bundle** holds queries, deduplicated passages and the model configuration. It contains no
  gold labels. Passages and the whole file are content-hashed.
- **Import refuses** a corrupted file, another bundle or model revision, and missing, duplicated or
  reordered pairs. Nothing is written unless everything passes.
- **Cache keys** are built by the same function a normal run uses. They also include the model
  revision, instruction and maximum length, so changing one can never replay old scores.
- **CPU and GPU measurements are stored separately.** A GPU run writes
  `results/v4c_<slice>_gpu.json` and leaves the CPU record alone.
- **The notebook embeds a copy of the scorer.** After editing the scorer, run
  `python notebooks/build_v4c_notebook.py`; a test fails if the two differ.

## What was and was not verified

| Item | Status |
|---|---|
| Export, score, import, evaluate on `reasoning-official`, N=20/50/100 | Done with the real model on CPU. Evaluation had 336 cache hits, 0 misses, 0 API calls |
| Notebook, all cells in order with the pinned packages | Done on CPU in float16, with a 2-query, 8-pair bundle |
| Notebook on a Colab GPU | **Not run** |
| GPU latency | **Not measured**; `gpu_latency_by_depth` is null in the record |
| `direct-codebase` with the open-weight model | **Not run**; its bundle and matching `rerank-3` record are ready |
| `jina-reranker-v3` | **Not run**; the scorer supports only the Qwen3 yes/no recipe |

**CPU latency** (`cpu_latency_by_depth` in the record, p50 per query): 13.0 s at N=20, 35.3 s at N=50,
60.7 s at N=100. This was a 4-core machine shared with other jobs, in bfloat16, so it says nothing
about GPU speed. The N=100 value is the sum of its separately timed parts.

## Checklist: run it on a GPU and bring the scores back

1. Open `notebooks/v4c_colab_reranker.ipynb` in Colab.
2. Choose **Runtime → Change runtime type → GPU**.
3. In the **Files** panel, upload `offload/bundles/reasoning-official.pools.json.gz`. To score the
   second slice as well, also upload `offload/bundles/direct-codebase.pools.json.gz`.
4. Choose **Runtime → Run all**. If you skipped step 3, a cell asks for the file.
5. Keep the file the last cell downloads: `reasoning-official.scores.cuda.json.gz`.
6. Put it in `offload/scores/`. Use the checkout whose `cache/` holds the V2 and SPLADE vectors.
   On an empty cache the next steps pay for V2 embeddings again (about $0.09,
   `estimated_api_cost_usd` in `results/v2_reasoning-official.json`), and slightly
   different vectors could change the pools and cause cache misses.
7. Import the CPU scores first, so the new record shows both latencies. This is a no-op if they are
   already there:

   ```bash
   uv run cr2 rerank-import \
     --bundle offload/bundles/reasoning-official.pools.json.gz \
     --scores offload/scores/reasoning-official.scores.cpu.json.gz
   ```

8. Import the GPU scores, checked against the CPU scores:

   ```bash
   uv run cr2 rerank-import \
     --bundle offload/bundles/reasoning-official.pools.json.gz \
     --scores offload/scores/reasoning-official.scores.cuda.json.gz \
     --reference offload/scores/reasoning-official.scores.cpu.json.gz
   ```

   It must print `CONSISTENT`; otherwise nothing is imported.

9. Evaluate and compare. The run writes `results/v4c_reasoning-official_gpu.json`:

   ```bash
   uv run cr2 run --stage v4c --slice reasoning-official
   uv run cr2 rerank-compare --slice reasoning-official --depth 50 \
     --hub Pony/5_methods_1.txt --hub Pony/2_primitives_3.txt
   ```

   Repeat the second command with `--depth 20` and `--depth 100`.

10. If you scored `direct-codebase`, import it the same way without `--reference` (it has no CPU
    scores), then run step 9's commands with `--slice direct-codebase` and no `--hub`.

### What counts as consistent with the CPU run

The check uses scores only, never relevance labels. The limits were set before the precision
comparison below was run.

| Check | Required | float16 vs float32 | bfloat16 vs float32 |
|---|---:|---:|---:|
| Mean difference in P(yes) | ≤ 0.02 | 0.0007 | 0.0049 |
| Mean per-query Spearman correlation | ≥ 0.98 | 0.9999 | 0.9980 |
| Mean top-10 overlap | ≥ 0.90 | 1.0000 | 0.9750 |
| Largest difference in P(yes) | reported only | 0.0148 | 0.0866 |

The measured columns are CPU runs over the first 8 queries at N=50 (400 pairs), from
`results/analysis_rerank_agreement_{float16,bfloat16}_vs_float32.json`. The notebook uses float16 and
the committed CPU scores use bfloat16.

The conclusion should also hold: on GPU, `Qwen3-Reranker-0.6B` should still score below the first
stage at N=50 and N=100, with intervals that exclude zero. If the check prints `INCONSISTENT`, set
`DTYPE = "float32"` in the notebook and score again before trusting either run.
