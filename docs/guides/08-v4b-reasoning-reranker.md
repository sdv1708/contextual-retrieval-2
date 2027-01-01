# Stage V4b Study Guide — Reasoning Listwise Reranker (`gpt-5.2`, `gpt-6-luna`)

Stage V4b (Issue #9) replaces the hosted cross-encoder of V4a with an LLM that reads all candidates at once, ranks them, and says why. This guide covers the `reasoning-official` slice (BRIGHT/pony, 7,894 passages, 112 queries).

**Short answer:** the LLM rerankers clearly beat the first stage but lose to `rerank-3` at the same depth, while costing more and taking about 30x longer. Most of that gap comes from one passage.

Unless noted, every number below is in [`results/analysis_v4b_reasoning-official.json`](../../results/analysis_v4b_reasoning-official.json) (readable version: [`.md`](../../results/analysis_v4b_reasoning-official.md)). Its `table[].source_file` names the run record behind each row.

---

## 1. Key Terms

- **Listwise reranker**: one LLM call sees the Query and all `N` candidates, and returns an ordered list. `rerank-3` instead scores each (Query, Chunk) pair.
- **Reasoning trace**: a 1-2 sentence `reasoning_summary` per Query and a one-sentence `rationale` per ranked Chunk. Both are stored in the Artifact Cache and in the run record (`per_query[].reasoning_summary`, `top_rationales`).
- **Fallback**: if the response is refused, truncated, not valid JSON, or has no usable index, the first-stage order is kept. Fallbacks are counted and not cached, so a rerun tries them again.
- **Repair**: out-of-range, duplicate or non-finite items are dropped and scores are clamped to [0, 1]. Counts are stored in `per_query[].rerank_diagnostics`.
- **Hub passage**: `Pony/5_methods_1.txt`, a gold passage for 105 of the 112 queries ([`analysis_reasoning-official.json`](../../results/analysis_reasoning-official.json)).

## 2. What Happens at Depth 50

All 50 candidates go into a single prompt, in first-stage order. There is no sliding window and nothing is cut. The model may return **up to** 20 of them (`max_ranked_candidates`). Every candidate it leaves out is placed below the ranked ones, in first-stage order.

In practice the models stop early. At N=50, `gpt-5.2` ranked a median of 9 items and `gpt-6-luna` 7, so 174 and 376 of the 1,120 top-10 slots were filled by the first stage (`output_quality`).

**First-stage pool.** V4a's `reasoning-official` record fuses 100 candidates per retriever. RRF order depends on that number, so V4b must be run with `--candidate-pool-size 100` to rerank the same candidates. The report only compares records whose first-stage rankings are identical.

## 3. Results

| System | nDCG@10 | Recall@1 | Hit@1 | Recall@5 | Recall@10 | MRR@10 | Added p50 / p95 ms | $/query |
| :-- | --: | --: | --: | --: | --: | --: | --: | --: |
| First stage (SPLADE + V2 RRF) | 0.1390 | 0.0076 | 0.1607 | 0.0498 | 0.0742 | 0.3138 | - | - |
| `rerank-3` N=20 | 0.2368 | 0.0361 | 0.6250 | 0.0802 | 0.0960 | 0.6917 | 183 / 241 | 0.000263 |
| `rerank-3-lite` N=20 | 0.2344 | 0.0451 | 0.6429 | 0.0713 | 0.0944 | 0.6972 | 158 / 191 | 0.000105 |
| `gpt-5.2` N=20 | 0.1960 | 0.0208 | 0.3571 | 0.0753 | 0.0936 | 0.4876 | 5292 / 6794 | 0.011631 |
| `gpt-6-luna` N=20 | 0.1862 | 0.0146 | 0.2679 | 0.0777 | 0.0917 | 0.4374 | 4632 / 6878 | 0.000671 |
| `rerank-3` N=50 | **0.2795** | 0.0423 | 0.6875 | 0.0898 | 0.1218 | 0.7521 | 207 / 252 | 0.000642 |
| `rerank-3-lite` N=50 | 0.2619 | 0.0495 | 0.7054 | 0.0812 | 0.1077 | 0.7643 | 176 / 229 | 0.000257 |
| `gpt-5.2` N=50 | 0.2241 | 0.0203 | 0.3393 | 0.0700 | 0.1159 | 0.4743 | 6237 / 8365 | 0.020899 |
| `gpt-6-luna` N=50 | 0.2168 | 0.0161 | 0.2946 | 0.0757 | 0.1162 | 0.4443 | 5677 / 8749 | 0.001216 |

Paired nDCG@10 differences with 95% bootstrap CIs (`comparisons`):

| LLM | vs `rerank-3`, same depth | vs first stage |
| :-- | :-- | :-- |
| `gpt-5.2` N=20 | -0.0408 [-0.0597, -0.0225] | +0.0570 [+0.0371, +0.0774] |
| `gpt-5.2` N=50 | -0.0555 [-0.0805, -0.0300] | +0.0850 [+0.0589, +0.1128] |
| `gpt-6-luna` N=20 | -0.0506 [-0.0683, -0.0330] | +0.0471 [+0.0299, +0.0648] |
| `gpt-6-luna` N=50 | -0.0627 [-0.0870, -0.0389] | +0.0777 [+0.0532, +0.1041] |

The best LLM setup on the dev half is `gpt-5.2` N=50. On the test half it trails `rerank-3` N=50 by 0.0583 [-0.0953, -0.0211] (`dev_selection`). On this slice, `rerank-3` gives better nDCG@10 at lower cost and latency than either LLM.

**Early stopping does not explain the gap.** If `rerank-3` is cut to the same number of ranked items per query and filled from the first stage, `gpt-5.2` N=50 still trails by 0.0512 [-0.0764, -0.0255] (`matched_length`).

## 4. Hub Check: Where the Gap Comes From

| System | Rank 1 is the hub | nDCG@10 | nDCG@10 without hub | Without hub, vs `rerank-3` |
| :-- | --: | --: | --: | :-- |
| First stage | 8.9% | 0.1390 | 0.0790 | - |
| `rerank-3` N=20 | 61.6% | 0.2368 | 0.1140 | - |
| `gpt-5.2` N=20 | 20.5% | 0.1960 | 0.1162 | +0.0022 [-0.0112, +0.0158] |
| `gpt-6-luna` N=20 | 11.6% | 0.1862 | 0.1121 | -0.0019 [-0.0140, +0.0103] |
| `rerank-3` N=50 | 66.1% | 0.2795 | 0.1430 | - |
| `gpt-5.2` N=50 | 15.2% | 0.2241 | 0.1581 | +0.0151 [-0.0052, +0.0354] |
| `gpt-6-luna` N=50 | 11.6% | 0.2168 | 0.1502 | +0.0072 [-0.0122, +0.0269] |

"Without hub" removes the passage from every ranking and gold set, which leaves 111 queries with gold (`hub_check`).

- `rerank-3` puts the hub first for about two thirds of queries; the LLMs rarely do. Without the hub, no difference between the LLMs and `rerank-3` is detectable. That is not proof that they are equal, and it does not show that the LLMs are better.
- The LLMs' gain over the first stage is broad: without the hub, `gpt-5.2` N=50 is still +0.0792 [+0.0556, +0.1041] ahead.
- The traces suggest why. For "repeat a string N times", `gpt-5.2` ranks the source of `String.repeat_str` first, which is a sensible answer, but the gold labels are tutorial pages about the language. See `samples`: five evenly spaced queries, not hand-picked.

## 5. Output Quality

All 448 responses (2 models x 2 depths x 112 queries) were valid: 0 fallbacks, 0 repairs, and no score that contradicted the listed order. The fallback path is therefore covered only by unit tests.

## 6. Caveats

- **Position bias is not measured.** Candidates are shown in first-stage order, which may influence the ranking. The `gpt-6-luna-full-shuffle1` and `-shuffle2` rerankers exist to test this, but were not run.
- **Exact-count prompt not run.** `gpt-5.2-full` and `gpt-6-luna-full` require exactly `min(N, 20)` ranked items. They were added after seeing the results above, so any choice between prompts must be made on dev and reported on test.
- `gpt-6.2-sol` was not run.
- **Latency is not like for like.** V4b calls ran concurrently (`max_concurrency` of 8 for `gpt-5.2`, 6 for `gpt-6-luna`), while V4a calls ran one at a time.
- Costs use the prices in `config/registry.toml`, which were not checked against the provider's price page. Reasoning effort differs: `low` for `gpt-5.2`, `medium` for `gpt-6-luna`.
- The prompt was fixed before any metric was seen and was not tuned.

## 7. Commands

```bash
# Recorded runs (add --dry-run to preview the spend; replays from cache cost $0)
uv run cr2 run --stage v4b --slice reasoning-official --pool-depths 20,50 --candidate-pool-size 100 --yes
uv run cr2 run --stage v4b --slice reasoning-official --reranker gpt-5.2 --pool-depths 20,50 --candidate-pool-size 100 --yes

# Tables, CIs, hub check and samples (offline)
uv run python -m contextual_retrieval.rerank_report

# Not run yet: exact-count prompt and position-bias probes
uv run cr2 run --stage v4b --slice reasoning-official --reranker gpt-6-luna-full --pool-depths 20,50 --candidate-pool-size 100 --yes
uv run cr2 run --stage v4b --slice reasoning-official --reranker gpt-5.2-full --pool-depths 20,50 --candidate-pool-size 100 --yes
uv run cr2 run --stage v4b --slice reasoning-official --reranker gpt-6-luna-full-shuffle1 --pool-depths 50 \
  --candidate-pool-size 100 --output results/probes/v4b_reasoning-official_gpt-6-luna-full-shuffle1.json --yes
```

Probe records go in `results/probes/` so that `contextual_retrieval.analysis` never treats them as candidate pipelines. The default slice of `[stages.v4b]` is `reasoning-official`, because it follows the official BRIGHT protocol.
