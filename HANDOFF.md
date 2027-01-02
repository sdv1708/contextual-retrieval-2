# Handoff — BRIGHT official rerun and open tickets

Last updated: 2027-01-01 (UTC). Branch: `integration/bright-official-rerun`.

This file is for whoever picks the project up next (a person or a new Claude session). It says what
is true now, what was verified and how, what is still running or unstarted, and how to start each
open ticket. Every number below comes from a committed record in `results/`; the record is named.

## 1. Why this branch exists

An audit found that the project's "Reasoning" slice (`reasoning`: BRIGHT/pony `long_documents`,
self-chunked at 1,600 characters, document-level nDCG@10) follows neither of BRIGHT's two settings:

- Standard setting: official pre-split `documents` passages, passage-level `gold_ids`, nDCG@10.
- Long-document setting: whole pages embedded, `gold_ids_long`, recall@1.

The choice was made in `docs/adr/0003-bright-long-documents-parent-context.md` on day one, on the
false premise that official passages have no parent document. They do: passage id `<name>_<n>.txt`
maps to long document `<name>.txt` (verified for all 7,894 Pony passages; every passage is a
substring of its parent).

This branch adds the slice `reasoning-official` (standard setting, parents attached for V1/V2) and
reruns every stage on it. Old records (`results/*_reasoning*.json` without `official`) are kept for
comparison and are not comparable with any published number.

## 2. Branches

| Branch | Content |
|---|---|
| `main` | State before the audit (`8b5747b`). |
| `integration/bright-official-rerun` | Everything verified so far: official slice, reruns, analysis, #9, #11. **Work from here.** |
| `feat/v4b-reasoning-reranker-gpt52-dqyhye` | Earlier snapshot of the same work (official slice + reruns only). Superseded. |

Commit `405d5ac` ("WIP: uncommitted changes, moved to the cloud") is the unreviewed V4b draft that
was carried over from a desktop session. It sits under the integration history as its own commit;
ticket #9 reviewed and finished that code, so nothing in it is unreviewed any more.

## 3. Environment

- Cloud environment `contextual-retrieval-2` (personal). Allowed hosts: Hugging Face (+ CDN),
  `storage.googleapis.com`, `openaipublic.blob.core.windows.net`, `raw.githubusercontent.com`,
  `arxiv.org`, `brightbenchmark.github.io`; Voyage and OpenAI keys are saved on the environment and
  injected by the proxy. Run with `export VOYAGE_API_KEY=proxy-injected OPENAI_API_KEY=proxy-injected`.
- OpenAI models in use: `gpt-6-luna`, `gpt-5.2` (`gpt-6.2-sol` is configured and reachable but unused).
  The account ran out of credit once during this work; the org limit is 2M tokens/min, and Stage V1
  aborts on the first exhausted retry (it needed 21 restarts on Pony; lower `max_concurrency`).
- **`data/` and `cache/` are not in git and die with the container.** `data/raw` re-downloads
  automatically. The full cache is about 930 MB; 95% of it is dense embeddings.
- **Cache seed (committed):** `cache_seed/artifact_cache_seed.sqlite3.gz` (20 MB) holds every paid or
  slow artifact except dense embeddings: LLM contexts (V1), rerank scores (rerank-3, rerank-3-lite,
  LLM rerankers, imported Qwen scores), V5 sub-queries and re-searches, answer-quality generations
  and verdicts, and SPLADE / miniCOIL vectors. **First step in a new session:**
  `uv run python scripts/cache_seed.py restore`. Re-export with `… export` before a session ends.
- **Dense embeddings are not in the seed.** Re-running V0/V1/V2 re-embeds them (about $0.30 for
  BRIGHT/pony plus Direct Codebase). Voyage returns identical vectors for an identical request but
  slightly different ones (about 6e-4) when the same text is sent in a different batch. The pipeline
  batches deterministically, so the vectors should reproduce, but this is untested: if the fused
  candidate pools shift, rerank and escalation entries miss the cache and are paid again (at most
  about $8). Check by comparing a rerun's rankings with the committed records before trusting a
  "replay".
- BRIGHT files for `biology`, `robotics`, `economics`, `theoremqa_theorems` were downloaded into
  `data/raw/bright_<task>/` in this container only (nothing was run on them).

## 4. Verified results — BRIGHT/pony, official standard setting (112 queries, nDCG@10)

Full tables with intervals: `results/analysis_reasoning-official.md` (regenerate with
`uv run python -m contextual_retrieval.analysis --slice reasoning-official --compare-slice reasoning`;
regenerated after #9, #11 and #12 merged; it names V5 gated "best overall", which must be read next
to finding 6 below: rerank-3 at depth 200 ties it).

| System | nDCG@10 | Record |
|---|---|---|
| V0 dense `voyage-4` | 0.009 | `v0_reasoning-official.json` |
| V1 LLM context + `voyage-4` | 0.014 | `v1_reasoning-official.json` |
| V2 `voyage-context-4` | 0.031 | `v2_reasoning-official.json` |
| BM25, project settings | 0.021 | `v3a_reasoning-official.json` |
| BM25, k1=0.9 b=0.4, no stopwords | 0.121 | `v3a_reasoning-official_bm25-bright-params.json` |
| SPLADE++ alone / miniCOIL alone | 0.139 / 0.140 | `v3b_reasoning-official*.json` |
| SPLADE + V2, RRF | 0.128 (pool 50) / 0.139 (pool 100) | `v3b_…`, `v4a_reasoning-official.json` |
| rerank-3 over SPLADE+V2, depth 20/50/100 | 0.237 / 0.280 / 0.297 | `v4a_reasoning-official.json` |
| rerank-3, depth 200/400 | 0.331 / 0.336 | `v4a_reasoning-official_depths200_400.json` |
| rerank-3-lite, depth 100 | 0.280 | `v4a_reasoning-official_rerank-3-lite.json` |
| LLM reranker `gpt-5.2` / `gpt-6-luna`, depth 50 | 0.224 / 0.217 | `v4b_reasoning-official_*pool100.json` |
| V5 escalation, gated / escalate-all (`gpt-5.2`) | 0.342 / 0.340 | `v5_reasoning-official.json` |
| V5 escalation, gated (`gpt-6-luna`) | 0.348 | `v5_reasoning-official_gpt-6-luna-escalation.json` |

Findings that held up under paired bootstrap tests and dev/test selection:

1. Dense retrieval barely works here; V2 > V0 is a small real gain (+0.023), V1 > V0 is not clear.
2. Sparse beats dense by about 4x; RRF with the weak dense leg lowers the sparse score.
3. The project's BM25 settings (English stopwords, k1=1.5, b=0.75) cripple BM25 on this data.
4. Cross-encoder reranking is the one large gain, and it keeps growing with depth up to about 200.
5. The LLM listwise reranker beats the first stage but loses to rerank-3 at the same depth
   (−0.056 [−0.081, −0.030] for `gpt-5.2` at 50) at about 30x the cost and latency.
6. V5 escalation beats rerank-3 at depth 50 and 100 but ties rerank-3 at depth 200 on the held-out
   half (−0.007 [−0.038, +0.023]); the dev-chosen gate escalates about 92% of queries.
7. On `direct-codebase`, V5 changes nothing (0.855 with or without it).
8. Answer quality (#12, `results/answer_quality_v0-vs-v5.json`; 30 hard held-out queries, generator
   `gpt-6-luna`, blind judge `gpt-5.2`): V5 context does not give measurably more correct answers
   than V0 context (5 wins / 23 ties / 2 losses, sign test p=0.45, +0.13 [−0.07, +0.33] on a 1–5
   scale; random control sample 3/22/5). Answers are better supported by their passages with V5
   (faithfulness 17/12/1, +0.97) but plain rerank-3 gives the same (16/14/0), and V5 vs rerank-3 is
   5/20/5. On `direct-codebase` any retrieval beats none by +2.3 points. On Pony there is no
   reference answer (`gold_answer` is N/A for all 112), so correctness there is judge-assessed
   against the gold passages; gold passages add only +0.25 over no retrieval, so the check has little
   headroom. The sample can detect a difference of about 0.3 points, not less.

Published reference points (BRIGHT paper, arXiv 2407.12883v4, Pony, nDCG@10 x100): BM25 7.9;
Voyage 1.5; OpenAI 2.4; Cohere 1.9; Google 3.6; Qwen 9.9; GritLM 22.0; GPT-4 rerank of BM25 top-100
15.6; MiniLM rerank of Google top-100 17.2. Our BM25 is not the paper's implementation (they use
gensim `LuceneBM25Model` + pyserini analyzer), so 12.1 vs 7.9 is an implementation difference.

## 5. Caveats that must travel with the numbers

- **Label concentration on Pony.** 43 distinct gold passages; `Pony/5_methods_1.txt` is gold for 105
  of 112 queries; a query-independent list of the 10 most frequent gold passages scores 0.95. With
  the hub passage removed, rerank-3 at depth 50 drops to 0.143 and is indistinguishable from the LLM
  rerankers. Always report the hub check next to a Pony headline.
- **One BRIGHT task of twelve**, and the least typical one. Tickets #23–#26 address this.
- **No valid long-document numbers exist.** The old slice is neither setting.
- **The 56/56 dev/test split is ours** (seeded hash of query id, `analysis.split_dev_test`); BRIGHT has
  no official dev set, and 56 queries cannot resolve differences of about 0.03.
- **BM25 variant:** "no stopwords" was chosen after a look at all-query results; treat 0.121 as
  slightly optimistic.
- **V3c memory savings are overstated in the records:** `memory_savings_ratio` uses `index_bytes`
  only and ignores the float32 rescore file (`storage.total_bytes` has the truth). Code not fixed.
- **Latency figures are not like for like** (proxy round trips on a shared machine; V4b ran 6–8
  concurrent calls, V4a one at a time).
- **README, guides 01–07 and ADR 0003 still describe the old slice and old numbers**, including the
  documentation errors the audit listed (ADR 0003 "~217" pages vs 577; README "Planned" V3/V4 and
  "71 tests"; "+56.5%"; unsourced S1–S3 chunking results in guide 02).
- Every model is closed and hosted; each configuration was run once.

## 6. Ticket status

| # | Ticket | State |
|---|---|---|
| 9 | V4b LLM reasoning reranker | **Merged, verified.** Not done: position-bias shuffle run, exact-count prompt run, `gpt-6.2-sol` (configs exist; they hit the credit outage). Issue still open on GitHub. |
| 10 | V4c open-weight reranker offload | **Merged, verified on CPU** (negative result; see section 7). Waiting on the owner's Colab GPU run. Issue still open on GitHub. |
| 11 | V5 confidence-gated escalation | **Merged, verified.** Null result vs deeper reranking. Issue still open on GitHub. |
| 12 | Answer quality V0 vs V5 | **Merged, verified.** Null result on correctness. Not done: compiling the Pony answers, human review of verdicts, second judge pass on the control sample. Issue still open on GitHub. |
| 13 | Plotly dashboard | Not started, by the owner's instruction: wait until results are judged publishable. |
| 14 | README charts, ablation writeup, Pages | Not started, same reason. |
| 23 | Multi-task slices (Biology, Robotics, Economics, TheoremQA-theorems) | Not started (an agent was launched and stopped before it changed anything). |
| 24 | Colab GPU offload for SPLADE/miniCOIL encoding | Not started. Depends on #10's bundle design. Needs the owner's Colab GPU run. |
| 25 | Run V0–V5 on the four new tasks (V1 on Biology only) | Not started. Depends on #23, and on #24 for sparse stages. |
| 26 | Cross-task analysis and comparison with published baselines | Not started. Depends on #25. |

GitHub issues #9–#12 have not been closed or commented on; do that when the owner agrees.

## 7. Ticket #10: merged and verified on CPU; GPU run is the owner's

Qwen3-Reranker-0.6B (model card recipe and default instruction, fixed before any metric) makes
Pony worse, and more so with depth: 0.129 / 0.093 / 0.060 at depth 20 / 50 / 100 against a 0.139
first stage (`results/v4c_reasoning-official.json`; comparisons in
`results/analysis_rerank_reasoning-official_n{20,50,100}.*`). At depth 50 it is −0.046
[−0.072, −0.022] vs the first stage and −0.187 vs rerank-3.

Verified by the coordinator: metrics recomputed with `pytrec_eval`; first stage identical to the
V4a record; and an independent run of the scorer in a fresh torch environment, which scores obvious
relevant/irrelevant pairs correctly (0.999 vs 0.000) and, on Pony query 0 ("write a prime check"),
ranks `is_prime` source code first and gives the hub tutorial passage 0.046. So the result is real:
the model rewards topical match, while Pony's gold passages are syntax tutorial pages.

Owner's Colab steps: checklist at the end of `docs/guides/09-v4c-open-weight-reranker-offload.md`
(upload `offload/bundles/reasoning-official.pools.json.gz` to `notebooks/v4c_colab_reranker.ipynb`,
Run all, bring back `reasoning-official.scores.cuda.json.gz`, then `cr2 rerank-import … --reference`
and `cr2 run --stage v4c`). GPU latency is null / "not measured" until then. The notebook was
executed top to bottom only on CPU with 8 pairs; its Colab upload/download cells are untested.
Import and evaluate need a `cache/` holding the V2 and SPLADE vectors (see section 3).

Not done: `direct-codebase` with the open-weight model (bundle is committed); jina-reranker-v3.
`download.pytorch.org` is blocked in this environment (PyPI torch wheel was used).

## 8. Spend so far (USD, approximate)

Official-slice reruns V0–V4a 2.30; #9 3.85; #11 3.50; #12 5.31; #10 0.27.
Total about 15.

## 9. Starting notes for the open tickets

**#23 multi-task slices.** Generalise `load_bright_passages_slice` (`slices.py`) and add registry
slices. Facts already established from the query files: all four tasks have `excluded_ids == N/A`
for every query; StackExchange tasks carry `gold_answer` for every query; label concentration is
low (top gold passage covers at most 2% of queries on StackExchange tasks, 9% on
TheoremQA-theorems); `theoremqa_theorems` has no `long_documents` file (15-byte stub), so each
passage must be its own parent and V1/V2 are not applicable. Do not assume the Pony id convention
holds for StackExchange ids: derive and assert it on the real files. Corpus files are about 8–11 MB
of parquet each (Pony is 1.1 MB), so expect roughly 50–60k passages per StackExchange task; watch
memory (parents must be shared objects) and local Qdrant speed.

**#24 sparse offload.** SPLADE++ on this 4-core CPU took about 35 minutes for Pony's 6,207 unique
passages while other jobs were running. Reuse #10's bundle/integrity design; cache keys must match
`sparse_embedding_cache_payload` (`sparse.py`) so V3b/V4a/V5 replay as cache hits.

**#25 runs.** Fix settings in advance from Pony (or pick on the dev half). Use
`config/registry.bright-bm25.toml` for the BRIGHT-parameter BM25 record. V4a depth 200 must be
included as the matched baseline for V5. `--candidate-pool-size 100` is required for V4b to rerank
the same candidates as the V4a records. V1 on Biology only, dry-run first (rough estimate $10–15).

**#26 analysis.** The answer-quality check should be rerun on a StackExchange task, where every
query has a reference answer (`cr2 answer-quality`; see `docs/guides/11-answer-quality-sanity-check.md`). Paper baselines for the four tasks (nDCG@10 x100, Table 2): Biology BM25 18.9 /
Voyage 23.1; Robotics 13.6 / 10.8; Economics 14.9 / 19.9; TheoremQA-theorems 4.9 / 11.6.

**#13/#14.** Build only from committed records; make the old-vs-new protocol comparison and the
caveats in section 5 part of the story, not a footnote.

## 10. How work was verified (keep doing this)

Implementation was delegated to agents; nothing was merged on an agent's word. For each ticket:

1. Recompute every headline metric from the record's `per_query` lists with `pytrec_eval`.
2. Check the first-stage rankings are identical to the baseline record being compared against.
3. Rerun the stage from cache: identical rankings (or identical artifact hash), zero API calls.
4. Recompute held-out comparisons independently (own bootstrap over `split_dev_test` ids).
5. Read prompts for label leakage (no gold ids, no corpus-specific hints).
6. `uv run pytest -q`, `uv run ruff check .`, `uv run mypy` on the merged branch.

Rules given to implementers (worth reusing): every reported number names its record; any choice made
by looking at results is picked on dev and reported on test; compare against the strongest baseline,
including a matched-budget one; control arms for anything "smart" (random gate, escalate-all);
report null results plainly; dry-run before paid runs and stay under a stated cap.
