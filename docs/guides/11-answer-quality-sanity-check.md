# 11. Answer-Quality Sanity Check: V0 vs V5

## Result in one paragraph

Better retrieval did not produce measurably more correct answers here. On 30 hard Queries, answers written from Stage V5 contexts beat answers from Stage V0 contexts on correctness 5 times, lost 2 times and tied 23 times (sign test p = 0.453, mean difference +0.13 [-0.07, +0.33] on a 1-5 scale). A random control sample of the same size gives 3 wins, 22 ties and 5 losses. What did change is faithfulness: V5 answers are better supported by the passages they were given (17/12/1, p < 0.001, +0.97 [+0.57, +1.40]), almost all of it on `reasoning-official`. Plain `rerank-3` at greater depth gives a similar gain, and V5 is not distinguishable from it on either metric. On `reasoning-official` this check could hardly have shown a correctness gain: even the gold passages raise the score by only +0.25 over no retrieval at all.

## Setup

Code: `answer_quality.py` (sampler, prompts, blinding, statistics), `answer_quality_llm.py` (cached calls), `answer_quality_cli.py` (command), `answer_quality_posthoc.py` (judge diagnostics). Record: `results/answer_quality_v0-vs-v5.json`, which holds every answer, context id, verdict and justification, and the full prompts.

**Ground truth.** All 112 BRIGHT/pony rows have `gold_answer` = "N/A", so there is no reference answer on `reasoning-official`. All 248 `direct-codebase` rows have one. The two correctness scores are therefore different metrics:

- `direct-codebase`: correctness against the benchmark's reference answer.
- `reasoning-official`: **judge-assessed correctness without a reference answer**. The judge gets the gold passages as documentation and reasons about the rest. This is weaker evidence. Nothing was compiled or run.

Rows marked "both" pool the two and only make sense as win/tie/loss counts.

**Sampler.** Fixed before any sampled Query was answered (commit `9fd6615`).

1. Keep the held-out half of each slice (`split_dev_test`, seed 0), because V5's gate thresholds were chosen on the other half.
2. Hard means that BM25 alone scores nDCG@10 at or below its own median over the whole slice: at most 0.0818 on `reasoning-official` (BRIGHT's BM25 parameters), at most 0.5428 on `direct-codebase`. BM25 is part of none of the compared arms, so the sample is not selected on their results.
3. Rank the hard pool by SHA-256 of `42:hard:<slice>:<query_id>` and take the first 20 of 28 on `reasoning-official` and the first 10 of 66 on `direct-codebase`.
4. Control: the same sizes from the whole held-out half, ranked by `42:control:<slice>:<query_id>`. 9 and 2 Queries are in both samples.

**Arms.** Same generator (`gpt-6-luna`, no reasoning, temperature 0) and same prompt for all. k = 10, the depth of the headline nDCG@10.

| arm | `reasoning-official` | `direct-codebase` |
|---|---|---|
| no retrieval | empty context | empty context |
| V0 | `voyage-4` top 10 | `voyage-4` top 10 |
| rerank-3 deep | V4a at depth 200 | V4a at depth 150 (the recorded run; the fused list rarely exceeds 100) |
| V5 gated | gpt-5.2 sub-queries, dev-chosen gate | dev chose "never escalate", so this is V4a at depth 50 |
| gold passages | all gold passages, not cut to 10 | all gold chunks |

**Judging.** `gpt-5.2` scores one answer at a time from 1 to 5, in separate calls for the two metrics. It is never told that arms exist. The correctness judge sees the same material for every arm and never the arm's own context. Passages are shown to the judge in a seeded order, not in rank order. gpt-5.2 does not accept temperature 0 with reasoning, so every judgment of the hard sample was made twice. V5 was also compared head to head with V0 and with rerank-3, in both presentation orders; an arm wins only if it is preferred in both.

The primary comparison is V5 minus V0, correctness, hard sample, both slices, first judge pass. Everything else is descriptive and not corrected for multiple testing.

## Mean scores

| sample | slice | metric | no retrieval | V0 | rerank-3 deep | V5 gated | gold passages |
|---|---|---|---|---|---|---|---|
| hard | reasoning-official | correctness | 3.25 [2.80, 3.70] | 3.45 [3.05, 3.90] | 3.65 [3.15, 4.15] | 3.65 [3.15, 4.10] | 3.50 [3.10, 3.95] |
| hard | reasoning-official | faithfulness | - | 1.65 [1.20, 2.15] | 2.85 [2.25, 3.50] | 3.05 [2.55, 3.60] | 2.50 [2.00, 3.05] |
| hard | direct-codebase | correctness | 1.30 [1.00, 1.80] | 3.60 [2.70, 4.40] | 3.50 [2.60, 4.40] | 3.60 [2.70, 4.40] | 3.80 [3.10, 4.40] |
| hard | direct-codebase | faithfulness | - | 4.60 [4.20, 5.00] | 4.90 [4.70, 5.00] | 4.70 [4.30, 5.00] | 4.50 [3.80, 5.00] |
| control | reasoning-official | correctness | 3.05 [2.65, 3.50] | 3.40 [3.05, 3.80] | 3.40 [2.90, 3.90] | 3.30 [2.90, 3.75] | 3.50 [3.10, 3.90] |
| control | reasoning-official | faithfulness | - | 1.50 [1.25, 1.75] | 2.40 [1.95, 2.90] | 2.55 [2.25, 2.90] | 2.20 [1.85, 2.55] |
| control | direct-codebase | correctness | 1.80 [1.30, 2.40] | 4.10 [3.20, 4.90] | 4.10 [3.20, 4.90] | 4.00 [3.10, 4.70] | 4.40 [3.80, 4.90] |
| control | direct-codebase | faithfulness | - | 4.50 [3.90, 5.00] | 4.60 [4.00, 5.00] | 4.50 [3.90, 5.00] | 4.40 [3.50, 5.00] |

Mean nDCG@10 on the hard `reasoning-official` sample is 0.015 for V0, 0.363 for rerank-3 and 0.385 for V5 (`arm_ndcg_at_10`).

## Correctness

| sample | slice | metric | difference | n | win/tie/loss | sign p | mean difference [95% CI] | detectable |
|---|---|---|---|---|---|---|---|---|
| hard | both | correctness | V5 gated - V0 (primary) | 30 | 5/23/2 | 0.453 | +0.13 [-0.07, +0.33] | 0.29 |
| hard | both | correctness | rerank-3 deep - V0 | 30 | 6/19/5 | 1.000 | +0.10 [-0.17, +0.37] | 0.39 |
| hard | both | correctness | V5 gated - rerank-3 deep | 30 | 5/20/5 | 1.000 | +0.03 [-0.20, +0.27] | 0.34 |
| hard | reasoning-official | correctness | V5 gated - V0 | 20 | 4/15/1 | 0.375 | +0.20 [-0.05, +0.50] | 0.39 |
| hard | reasoning-official | correctness | rerank-3 deep - V0 | 20 | 5/12/3 | 0.727 | +0.20 [-0.15, +0.55] | 0.52 |
| hard | reasoning-official | correctness | V5 gated - rerank-3 deep | 20 | 4/11/5 | 1.000 | +0.00 [-0.35, +0.35] | 0.50 |
| hard | direct-codebase | correctness | V5 gated - V0 | 10 | 1/8/1 | 1.000 | +0.00 [-0.30, +0.30] | 0.42 |
| hard | direct-codebase | correctness | rerank-3 deep - V0 | 10 | 1/7/2 | 1.000 | -0.10 [-0.40, +0.20] | 0.50 |
| hard | direct-codebase | correctness | V5 gated - rerank-3 deep | 10 | 1/9/0 | 1.000 | +0.10 [+0.00, +0.30] | 0.28 |
| control | both | correctness | V5 gated - V0 | 30 | 3/22/5 | 0.727 | -0.10 [-0.40, +0.17] | 0.41 |
| control | both | correctness | rerank-3 deep - V0 | 30 | 5/18/7 | 0.774 | +0.00 [-0.27, +0.30] | 0.40 |
| control | both | correctness | V5 gated - rerank-3 deep | 30 | 6/18/6 | 1.000 | -0.10 [-0.47, +0.23] | 0.51 |

"Detectable" is the true mean difference this sample would find with 80% power, given the observed spread. Averaging both judge passes does not change the picture (V5 minus V0: 7/20/3, p = 0.344, +0.15 [-0.03, +0.35]). Head to head on the hard sample, V5 vs V0 is 4/22/4 and V5 vs rerank-3 is 5/23/2 (p = 0.453).

## Faithfulness

| sample | slice | metric | difference | n | win/tie/loss | sign p | mean difference [95% CI] | detectable |
|---|---|---|---|---|---|---|---|---|
| hard | both | faithfulness | V5 gated - V0 | 30 | 17/12/1 | <0.001 | +0.97 [+0.57, +1.40] | 0.62 |
| hard | both | faithfulness | rerank-3 deep - V0 | 30 | 16/14/0 | <0.001 | +0.90 [+0.50, +1.33] | 0.61 |
| hard | both | faithfulness | V5 gated - rerank-3 deep | 30 | 6/21/3 | 0.508 | +0.07 [-0.23, +0.33] | 0.40 |
| hard | reasoning-official | faithfulness | V5 gated - V0 | 20 | 16/4/0 | <0.001 | +1.40 [+0.90, +1.95] | 0.74 |
| hard | reasoning-official | faithfulness | rerank-3 deep - V0 | 20 | 14/6/0 | <0.001 | +1.20 [+0.70, +1.80] | 0.80 |
| hard | reasoning-official | faithfulness | V5 gated - rerank-3 deep | 20 | 6/12/2 | 0.289 | +0.20 [-0.15, +0.55] | 0.52 |
| hard | direct-codebase | faithfulness | V5 gated - V0 | 10 | 1/8/1 | 1.000 | +0.10 [-0.30, +0.60] | 0.65 |
| hard | direct-codebase | faithfulness | rerank-3 deep - V0 | 10 | 2/8/0 | 0.500 | +0.30 [+0.00, +0.70] | 0.60 |
| hard | direct-codebase | faithfulness | V5 gated - rerank-3 deep | 10 | 0/9/1 | 1.000 | -0.20 [-0.60, +0.00] | 0.56 |
| control | both | faithfulness | V5 gated - V0 | 30 | 15/14/1 | <0.001 | +0.70 [+0.40, +1.03] | 0.47 |
| control | both | faithfulness | rerank-3 deep - V0 | 30 | 14/15/1 | <0.001 | +0.63 [+0.33, +0.97] | 0.47 |
| control | both | faithfulness | V5 gated - rerank-3 deep | 30 | 9/16/5 | 0.424 | +0.07 [-0.30, +0.40] | 0.50 |

## How much room was there?

| sample | slice | metric | difference | n | win/tie/loss | sign p | mean difference [95% CI] | detectable |
|---|---|---|---|---|---|---|---|---|
| hard | reasoning-official | correctness | V0 - no retrieval | 20 | 6/12/2 | 0.289 | +0.20 [-0.15, +0.55] | 0.52 |
| hard | reasoning-official | correctness | V5 gated - no retrieval | 20 | 8/10/2 | 0.109 | +0.40 [+0.05, +0.75] | 0.51 |
| hard | reasoning-official | correctness | gold passages - no retrieval | 20 | 5/15/0 | 0.062 | +0.25 [+0.10, +0.45] | 0.28 |
| hard | reasoning-official | correctness | gold passages - V5 gated | 20 | 3/13/4 | 1.000 | -0.15 [-0.50, +0.15] | 0.51 |
| hard | direct-codebase | correctness | V0 - no retrieval | 10 | 8/2/0 | 0.008 | +2.30 [+1.40, +3.20] | 1.32 |
| hard | direct-codebase | correctness | V5 gated - no retrieval | 10 | 8/2/0 | 0.008 | +2.30 [+1.40, +3.20] | 1.32 |
| hard | direct-codebase | correctness | gold passages - no retrieval | 10 | 9/1/0 | 0.004 | +2.50 [+1.70, +3.20] | 1.12 |
| hard | direct-codebase | correctness | gold passages - V5 gated | 10 | 2/5/3 | 1.000 | +0.20 [-0.50, +1.20] | 1.31 |
| control | reasoning-official | correctness | V0 - no retrieval | 20 | 8/11/1 | 0.039 | +0.35 [+0.10, +0.60] | 0.37 |
| control | reasoning-official | correctness | V5 gated - no retrieval | 20 | 7/11/2 | 0.180 | +0.25 [-0.25, +0.75] | 0.70 |
| control | reasoning-official | correctness | gold passages - no retrieval | 20 | 9/8/3 | 0.146 | +0.45 [+0.05, +0.90] | 0.63 |
| control | reasoning-official | correctness | gold passages - V5 gated | 20 | 5/12/3 | 0.727 | +0.20 [-0.20, +0.65] | 0.63 |
| control | direct-codebase | correctness | V0 - no retrieval | 10 | 8/2/0 | 0.008 | +2.30 [+1.40, +3.20] | 1.39 |
| control | direct-codebase | correctness | V5 gated - no retrieval | 10 | 8/2/0 | 0.008 | +2.20 [+1.20, +3.10] | 1.43 |
| control | direct-codebase | correctness | gold passages - no retrieval | 10 | 9/1/0 | 0.004 | +2.60 [+1.70, +3.40] | 1.33 |
| control | direct-codebase | correctness | gold passages - V5 gated | 10 | 2/7/1 | 1.000 | +0.40 [-0.20, +1.30] | 1.20 |

- On `direct-codebase` retrieval matters a lot: without it the generator cannot answer. But V0 already finds the right chunk most of the time, so later stages have little to add.
- On `reasoning-official` the generator writes similar Pony code with or without passages. The distance from no retrieval to gold passages is +0.25 on the hard sample and +0.45 on the control.
- V0's nDCG@10 near zero does not mean its passages are useless. For Query 59 (lowercase a string) V0 scores 0.0, yet its top passages are the `String` pages documenting `lower()`, and the answer uses them. They are not labelled as gold.

Gold passages are also not an upper limit on faithfulness: they score below V5 on `reasoning-official`. They are mostly language-tutorial pages, and the judge often notes that the library calls in the code are not in them.

## Can the judge be trusted?

Agreement between the two passes on the hard sample:

| slice | metric | answers | same score | within one | weighted kappa |
|---|---|---|---|---|---|
| reasoning-official | correctness | 99 | 64% | 97% | 0.81 |
| reasoning-official | faithfulness | 79 | 76% | 100% | 0.93 |
| direct-codebase | correctness | 45 | 91% | 100% | 0.98 |
| direct-codebase | faithfulness | 35 | 94% | 97% | 0.87 |

In the head-to-head verdicts the first slot was chosen 33 times and the second 17 (p = 0.033, treating verdicts as independent), so there is a position bias. The winner flipped with the order in 6 of 54 pairs; those count as ties.

Repeatable is not the same as right. After reading the verdicts, three offline checks were added (`answer_quality_v0-vs-v5_posthoc.json`, `reasoning-official`, 31 Queries):

- **Same code, different score.** 62 answer pairs have identical code but different prose. 44 got the same correctness score, 18 did not, and 7 differ by two points or more. The pairs overlap, so this is an illustration and not a rate.
- **A compile error that can be found mechanically.** In Pony a partial call (`nums(0)?`) must sit in a `try` or in a partial function. 62 distinct answers break this rule. The judge scored 57 of them 3 or lower, but gave 3 of them a 5.
- **Faithfulness can rise with no change in the code.** On 6 Queries V5 and V0 produced the same code. V5's faithfulness is higher on 5 of them, by 1.83 on average. Part of the faithfulness gain is that the passages now contain what the model would have written anyway.

The same error appears in 9 of 31 V5 answers, 12 rerank-3, 14 V0, 14 without retrieval and 13 with gold passages. This was looked at after the fact and the sample is small, so it is a lead and not a result.

## Examples

Chosen to illustrate, not at random. Full texts are in the record.

- **Query 86, a V5 win (4 vs 3).** V0's code calls `arr(i)?` outside a `try` and would not compile. V5 and rerank-3 retrieved the `Array` source and used `update` inside `try`.
- **Query 59, a V5 "win" that is judge noise (5 vs 4).** Both arms wrote exactly `s.lower()`. In the second pass V0 got the 5 and V5 the 4.
- **Query q_0175, a V5 loss (4 vs 5).** Both answers are right. V0's names the test values, V5's does not.

## What this does and does not show

- It shows that retrieval helps on `direct-codebase`, that reranked contexts give better-supported answers on `reasoning-official`, and that escalation adds nothing visible over deeper reranking.
- It does not show that V5 gives more correct answers than V0. Nor does it show that they are equal: with 30 Queries a true difference below about 0.3 points would usually be missed, and below about 0.4 on `reasoning-official` alone.
- A weaker generator, or a language it knows less well, could benefit more. Only one generator was tested, with one sample per answer.
- The judge is an OpenAI model, like the generator. They are different models, but shared preferences cannot be ruled out. No human checked the scores.
- The next step that would settle correctness is compiling and testing the Pony code. That was not done: the environment has no Pony compiler, and the dataset ships no test cases.

## Cost and replay

`answer_quality_v0-vs-v5_runs.json` logs each run. The dry run projected $6.65; the first run made 1,031 calls and cost $4.95. Replays made 0 calls, cost $0, and wrote a file with the same SHA-256. The expected token counts behind the projection came from a five-Query smoke run on the dev half, which shares no Query with the samples. No prompt was changed after it.

```bash
uv run cr2 answer-quality --dry-run
uv run cr2 answer-quality --yes --max-cost 7.5
uv run python -m contextual_retrieval.answer_quality_posthoc
```
