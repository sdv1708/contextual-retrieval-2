# 10. Stage V5: Confidence-Gated Single-Hop Escalation

## Result in one paragraph

On `reasoning-official`, escalation raises nDCG@10 over plain V4a at depth 50 (test half: +0.0560 [+0.0298, +0.0834]) and at the same merged pool size of 100 (+0.0478 [+0.0153, +0.0792]). It does **not** beat simply reranking deeper: against V4a at depth 200, which costs half as much and needs one API call, the test-half difference is -0.0068 [-0.0379, +0.0227]; against depth 400 it is -0.0083 [-0.0406, +0.0225]. With gpt-6-luna V5 costs slightly less than depth 200 and ties with it. V5 is also several times slower. The gate beats a random gate, but the dev-selected operating point escalates 93% of Queries, so almost nothing is saved. On `direct-codebase` escalation has no measurable effect and the dev half selects "never escalate".

## What it does

1. First pass: V4a unchanged (V2 dense + SPLADE, RRF, `rerank-3` on the top 50).
2. Confidence Gate: confident iff top-1 Reranker score >= `top1` **and** top-1 minus top-5 >= `margin`. Confident Queries return at once.
3. Escalation, once: an LLM sees the Query and the top-3 passage texts, writes a diagnosis and 2-3 sub-queries. Each runs the same hybrid search. New Candidates are appended by RRF until the pool holds 100, and `rerank-3` reranks the pool against the original Query.

Code: `escalation.py` (gate, prompt, merge; no labels), `escalation_eval.py` (sweep, controls), `stage_v5.py` (run), `escalation_compare.py` (cross-record check). The prompt (`diagnose-v1`) was written before any V5 metric was seen and never changed. It is generic and names no corpus. The threshold grid was spaced after looking at the score distribution of `reasoning-official`, without labels.

Rescued / regressed means per-query nDCG@10 strictly above / below the un-escalated result.

## Does the gate signal carry information?

`rerank-3` scores a (Query, passage) pair the same way whatever else is in the pool, apart from small numerical jitter, so scores are cached per Candidate and are on one absolute scale. Whether that scale is *calibrated* across Queries is the question below.

| slice | signal | AUC, better half vs rest | Spearman with V4a nDCG@10 [95% CI] | Spearman with escalation gain [95% CI] |
|---|---|---|---|---|
| reasoning-official | top1_score | 0.552 | +0.138 [-0.070, +0.336] | -0.419 [-0.562, -0.244] |
| reasoning-official | score_margin | 0.671 | +0.354 [+0.157, +0.537] | -0.194 [-0.379, -0.005] |
| direct-codebase | top1_score | 0.645 | +0.233 [+0.118, +0.347] | +0.030 [-0.114, +0.161] |
| direct-codebase | score_margin | 0.747 | +0.400 [+0.274, +0.513] | -0.033 [-0.182, +0.129] |

| slice | signal | group | n | p5 | p25 | p50 | p75 | p95 |
|---|---|---|---|---|---|---|---|---|
| reasoning-official | top1_score | nDCG above median | 55 | 0.439 | 0.454 | 0.475 | 0.525 | 0.643 |
| reasoning-official | top1_score | nDCG at or below median | 57 | 0.404 | 0.446 | 0.469 | 0.498 | 0.649 |
| reasoning-official | score_margin | nDCG above median | 55 | 0.062 | 0.090 | 0.113 | 0.132 | 0.172 |
| reasoning-official | score_margin | nDCG at or below median | 57 | 0.025 | 0.059 | 0.089 | 0.108 | 0.188 |
| direct-codebase | top1_score | nDCG at median (1.0) | 179 | 0.699 | 0.804 | 0.852 | 0.895 | 0.930 |
| direct-codebase | top1_score | nDCG below median | 69 | 0.625 | 0.732 | 0.802 | 0.866 | 0.913 |
| direct-codebase | score_margin | nDCG at median (1.0) | 179 | 0.222 | 0.302 | 0.396 | 0.458 | 0.540 |
| direct-codebase | score_margin | nDCG below median | 69 | 0.027 | 0.116 | 0.251 | 0.376 | 0.495 |

- On `reasoning-official` the top-1 score does not predict V4a quality (CI spans zero); the margin does, moderately.
- What a gate needs is the gain column. There the top-1 score is the useful signal: lower score, larger gain.
- On `direct-codebase` both signals predict quality but neither predicts gain, because escalation gains nothing there.

Fields: `escalation.signals` in `v5_<slice>.json`.

## Threshold sweep

Descriptive curves over **all** Queries; do not read an operating point off them. The full 187-point grid is in `escalation.sweep`. Rows are the Pareto-optimal points on (escalation rate, nDCG@10), plus escalate-all.

`reasoning-official`, gpt-5.2 (`v5_reasoning-official.json`):

| top-1 >= | margin >= | escalated | nDCG@10 | lift vs V4a@50 | random gate, same rate | rescued / regressed | p50 / p95 ms | added $/query |
|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 0.0% | 0.2795 | +0.0000 | 0.2795 | 0 / 0 | 354 / 429 | $0.00000 |
| 0.4 | 0 | 1.8% | 0.2823 | +0.0028 | 0.2806 | 2 / 0 | 356 / 449 | $0.00008 |
| 0 | 0.05 | 7.1% | 0.2891 | +0.0095 | 0.2838 | 7 / 0 | 357 / 3960 | $0.00031 |
| 0.425 | 0.05 | 10.7% | 0.2897 | +0.0102 | 0.2860 | 9 / 1 | 359 / 4413 | $0.00049 |
| 0.45 | 0 | 22.3% | 0.3058 | +0.0263 | 0.2930 | 22 / 2 | 369 / 4738 | $0.00106 |
| 0.475 | 0 | 52.7% | 0.3263 | +0.0468 | 0.3112 | 42 / 7 | 3808 / 5067 | $0.00249 |
| 0.475 | 0.075 | 57.1% | 0.3283 | +0.0488 | 0.3139 | 43 / 7 | 3861 / 5130 | $0.00268 |
| 0.475 | 0.1 | 66.1% | 0.3317 | +0.0522 | 0.3193 | 48 / 8 | 4023 / 5186 | $0.00307 |
| 0.5 | 0 | 70.5% | 0.3374 | +0.0579 | 0.3220 | 56 / 11 | 4148 / 5130 | $0.00332 |
| 0.525 | 0 | 75.9% | 0.3377 | +0.0582 | 0.3252 | 58 / 12 | 4184 / 5130 | $0.00356 |
| 0.55 | 0 | 79.5% | 0.3382 | +0.0587 | 0.3274 | 59 / 14 | 4203 / 5186 | $0.00372 |
| 0.575 | 0 | 84.8% | 0.3402 | +0.0607 | 0.3306 | 62 / 14 | 4234 / 5186 | $0.00396 |
| 0.575 | 0.125 | 88.4% | 0.3403 | +0.0607 | 0.3327 | 63 / 14 | 4247 / 5297 | $0.00413 |
| 0.6 | 0 | 89.3% | 0.3424 | +0.0629 | 0.3333 | 64 / 14 | 4238 / 5186 | $0.00418 |
| 0.6 | 0.125 | 92.9% | 0.3424 | +0.0629 | 0.3354 | 65 / 14 | 4249 / 5297 | $0.00435 |
| 0 | 0.25 | 100.0% (escalate all, dominated) | 0.3397 | +0.0602 | 0.3397 | 65 / 21 | 4283 / 5297 | $0.00465 |

`reasoning-official`, gpt-6-luna (`v5_reasoning-official_gpt-6-luna-escalation.json`):

| top-1 >= | margin >= | escalated | nDCG@10 | lift vs V4a@50 | random gate, same rate | rescued / regressed | p50 / p95 ms | added $/query |
|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 0.0% | 0.2795 | +0.0000 | 0.2795 | 0 / 0 | 374 / 451 | $0.00000 |
| 0.4 | 0 | 1.8% | 0.2847 | +0.0052 | 0.2807 | 2 / 0 | 376 / 474 | $0.00002 |
| 0 | 0.05 | 7.1% | 0.2897 | +0.0102 | 0.2843 | 6 / 2 | 384 / 3217 | $0.00009 |
| 0.425 | 0 | 8.9% | 0.2922 | +0.0127 | 0.2855 | 8 / 1 | 385 / 3309 | $0.00013 |
| 0.45 | 0 | 22.3% | 0.3053 | +0.0258 | 0.2944 | 20 / 4 | 398 / 3990 | $0.00033 |
| 0.475 | 0 | 52.7% | 0.3295 | +0.0500 | 0.3146 | 42 / 12 | 2996 / 5044 | $0.00077 |
| 0.475 | 0.075 | 57.1% | 0.3301 | +0.0506 | 0.3175 | 43 / 12 | 3186 / 5403 | $0.00083 |
| 0.475 | 0.1 | 66.1% | 0.3327 | +0.0532 | 0.3235 | 46 / 13 | 3307 / 6232 | $0.00095 |
| 0.5 | 0 | 70.5% | 0.3422 | +0.0626 | 0.3265 | 55 / 15 | 3310 / 6684 | $0.00104 |
| 0.525 | 0 | 75.9% | 0.3427 | +0.0632 | 0.3300 | 58 / 16 | 3422 / 6684 | $0.00111 |
| 0.55 | 0 | 79.5% | 0.3445 | +0.0650 | 0.3324 | 60 / 17 | 3462 / 6684 | $0.00116 |
| 0.575 | 0 | 84.8% | 0.3458 | +0.0663 | 0.3360 | 62 / 17 | 3534 / 6684 | $0.00123 |
| 0.6 | 0 | 89.3% | 0.3485 | +0.0689 | 0.3389 | 64 / 18 | 3608 / 6809 | $0.00130 |
| 0 | 0.25 | 100.0% (escalate all, dominated) | 0.3461 | +0.0666 | 0.3461 | 65 / 25 | 3663 / 6809 | $0.00144 |

`direct-codebase`, gpt-5.2 (`v5_direct-codebase.json`):

| top-1 >= | margin >= | escalated | nDCG@10 | lift vs V4a@50 | random gate, same rate | rescued / regressed | p50 / p95 ms | added $/query |
|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 0.0% | 0.8552 | +0.0000 | 0.8552 | 0 / 0 | 219 / 291 | $0.00000 |
| 0 | 0.075 | 5.2% | 0.8565 | +0.0013 | 0.8552 | 2 / 1 | 221 / 2075 | $0.00025 |
| 1.01 | 0 | 100.0% (escalate all, dominated) | 0.8545 | -0.0008 | 0.8545 | 3 / 4 | 3648 / 5134 | $0.00426 |

`direct-codebase`, gpt-6-luna (`v5_direct-codebase_gpt-6-luna-escalation.json`):

| top-1 >= | margin >= | escalated | nDCG@10 | lift vs V4a@50 | random gate, same rate | rescued / regressed | p50 / p95 ms | added $/query |
|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 0.0% | 0.8552 | +0.0000 | 0.8552 | 0 / 0 | 223 / 292 | $0.00000 |
| 0 | 0.075 | 5.2% | 0.8563 | +0.0011 | 0.8552 | 1 / 1 | 224 / 1637 | $0.00006 |
| 1.01 | 0 | 100.0% (escalate all, dominated) | 0.8548 | -0.0004 | 0.8548 | 2 / 3 | 3028 / 4903 | $0.00113 |

## Operating point, chosen on dev and scored on test

`reasoning-official`, gpt-5.2. Chosen: top-1 >= 0.6, margin >= 0.125. Test half, 56 Queries:

| arm | escalated | nDCG@10 [95% CI] | Recall@1 | Hit@1 | Recall@5 | Recall@10 | MRR@10 | p50 / p95 ms | added $/query | gated minus arm [95% CI] |
|---|---|---|---|---|---|---|---|---|---|---|
| v4a@50 | - | 0.2895 [0.2465, 0.3332] | 0.0368 | 0.6964 | 0.0937 | 0.1279 | 0.7548 | 353 / 423 | $0.00000 | +0.0560 [+0.0298, +0.0834] |
| v4a@100 | - | 0.2977 [0.2598, 0.3367] | 0.0409 | 0.7500 | 0.0966 | 0.1278 | 0.8179 | 369 / 476 | $0.00060 | +0.0478 [+0.0153, +0.0792] |
| v4a@150 | - | 0.3201 [0.2835, 0.3580] | 0.0424 | 0.7857 | 0.1003 | 0.1370 | 0.8573 | 397 / 469 | $0.00119 | +0.0255 [-0.0061, +0.0574] |
| gated | 92.9% | 0.3455 [0.3009, 0.3901] | 0.0373 | 0.6964 | 0.1110 | 0.1534 | 0.7801 | 4283 / 4939 | $0.00435 | - |
| escalate-all | 100.0% | 0.3439 [0.2988, 0.3887] | 0.0373 | 0.6964 | 0.1110 | 0.1526 | 0.7801 | 4318 / 4963 | $0.00466 | +0.0017 [+0.0001, +0.0043] |
| random-gate (expected) | 92.9% | 0.3400 [0.2952, 0.3840] | 0.0373 | 0.6964 | 0.1098 | 0.1508 | 0.7783 | - | $0.00433 | +0.0055 [+0.0030, +0.0086] |
| oracle (uses labels) | 57.1% | 0.3573 [0.3123, 0.4015] | 0.0381 | 0.7143 | 0.1133 | 0.1601 | 0.7926 | 3899 / 4819 | $0.00268 | - |

Same record, all 112 Queries (half of them were used to choose the thresholds):

| arm | escalated | nDCG@10 [95% CI] | Recall@1 | Hit@1 | Recall@5 | Recall@10 | MRR@10 | p50 / p95 ms | added $/query | gated minus arm [95% CI] |
|---|---|---|---|---|---|---|---|---|---|---|
| v4a@50 | - | 0.2795 [0.2494, 0.3098] | 0.0423 | 0.6875 | 0.0898 | 0.1218 | 0.7521 | 354 / 429 | $0.00000 | +0.0629 [+0.0431, +0.0827] |
| v4a@100 | - | 0.2970 [0.2710, 0.3236] | 0.0456 | 0.7411 | 0.0967 | 0.1344 | 0.8108 | 369 / 458 | $0.00061 | +0.0455 [+0.0240, +0.0673] |
| v4a@150 | - | 0.3155 [0.2907, 0.3402] | 0.0471 | 0.7768 | 0.0984 | 0.1413 | 0.8498 | 396 / 467 | $0.00122 | +0.0270 [+0.0046, +0.0490] |
| gated | 92.9% | 0.3424 [0.3108, 0.3733] | 0.0422 | 0.6786 | 0.1089 | 0.1547 | 0.7704 | 4249 / 5297 | $0.00435 | - |
| escalate-all | 100.0% | 0.3397 [0.3080, 0.3710] | 0.0422 | 0.6786 | 0.1072 | 0.1534 | 0.7682 | 4283 / 5297 | $0.00465 | +0.0027 [+0.0002, +0.0068] |
| random-gate (expected) | 92.9% | 0.3354 [0.3043, 0.3661] | 0.0422 | 0.6792 | 0.1059 | 0.1511 | 0.7670 | - | $0.00432 | +0.0070 [+0.0042, +0.0110] |
| oracle (uses labels) | 58.0% | 0.3519 [0.3203, 0.3832] | 0.0426 | 0.6875 | 0.1109 | 0.1596 | 0.7781 | 3897 / 5119 | $0.00275 | - |

`reasoning-official`, gpt-6-luna. Chosen: top-1 >= 0.6, margin >= 0. Test half:

| arm | escalated | nDCG@10 [95% CI] | Recall@1 | Hit@1 | Recall@5 | Recall@10 | MRR@10 | p50 / p95 ms | added $/query | gated minus arm [95% CI] |
|---|---|---|---|---|---|---|---|---|---|---|
| v4a@50 | - | 0.2895 [0.2465, 0.3332] | 0.0368 | 0.6964 | 0.0937 | 0.1279 | 0.7548 | 370 / 436 | $0.00000 | +0.0609 [+0.0333, +0.0895] |
| v4a@100 | - | 0.2977 [0.2598, 0.3367] | 0.0409 | 0.7500 | 0.0966 | 0.1278 | 0.8179 | 389 / 514 | $0.00060 | +0.0527 [+0.0215, +0.0820] |
| v4a@150 | - | 0.3201 [0.2835, 0.3580] | 0.0424 | 0.7857 | 0.1003 | 0.1370 | 0.8573 | 427 / 510 | $0.00119 | +0.0304 [-0.0000, +0.0600] |
| gated | 91.1% | 0.3504 [0.3044, 0.3958] | 0.0367 | 0.6964 | 0.1056 | 0.1573 | 0.7815 | 3627 / 6626 | $0.00132 | - |
| escalate-all | 100.0% | 0.3478 [0.3019, 0.3930] | 0.0367 | 0.6964 | 0.1056 | 0.1565 | 0.7815 | 3715 / 6626 | $0.00144 | +0.0026 [+0.0001, +0.0061] |
| random-gate (expected) | 91.1% | 0.3426 [0.2977, 0.3871] | 0.0367 | 0.6964 | 0.1045 | 0.1539 | 0.7791 | - | $0.00131 | +0.0078 [+0.0043, +0.0115] |
| oracle (uses labels) | 55.4% | 0.3634 [0.3170, 0.4085] | 0.0382 | 0.7321 | 0.1102 | 0.1627 | 0.8011 | 2962 / 6339 | $0.00079 | - |

`direct-codebase`, gpt-5.2. Chosen: never escalate. Test half, 124 Queries:

| arm | escalated | nDCG@10 [95% CI] | Recall@1 | Hit@1 | Recall@5 | Recall@10 | MRR@10 | p50 / p95 ms | added $/query | gated minus arm [95% CI] |
|---|---|---|---|---|---|---|---|---|---|---|
| v4a@50 | - | 0.8365 [0.7858, 0.8839] | 0.7009 | 0.7339 | 0.8918 | 0.9241 | 0.8224 | 218 / 300 | $0.00000 | +0.0000 [+0.0000, +0.0000] |
| v4a@100 | - | 0.8415 [0.7929, 0.8867] | 0.7009 | 0.7339 | 0.8999 | 0.9321 | 0.8264 | 245 / 384 | $0.00047 | -0.0049 [-0.0153, +0.0005] |
| v4a@150 | - | 0.8415 [0.7929, 0.8867] | 0.7009 | 0.7339 | 0.8999 | 0.9321 | 0.8264 | 222 / 366 | $0.00093 | -0.0049 [-0.0153, +0.0005] |
| gated | 0.0% | 0.8365 [0.7858, 0.8839] | 0.7009 | 0.7339 | 0.8918 | 0.9241 | 0.8224 | 218 / 300 | $0.00000 | - |
| escalate-all | 100.0% | 0.8420 [0.7936, 0.8870] | 0.7009 | 0.7339 | 0.8999 | 0.9321 | 0.8271 | 3623 / 5079 | $0.00426 | -0.0054 [-0.0163, +0.0000] |
| random-gate (expected) | 0.0% | 0.8365 [0.7858, 0.8839] | 0.7009 | 0.7339 | 0.8918 | 0.9241 | 0.8224 | - | $0.00000 | +0.0000 [+0.0000, +0.0000] |
| oracle (uses labels) | 1.6% | 0.8420 [0.7936, 0.8870] | 0.7009 | 0.7339 | 0.8999 | 0.9321 | 0.8271 | 219 / 359 | $0.00008 | - |

How to read the controls:

- **v4a@100** matches the merged pool size; **v4a@150** matches the total number of scored pairs (50 + 100). Both read further down the same first-stage list. On `direct-codebase` the fused list is rarely longer than 100, so 100 and 150 are the same.
- **random-gate (expected)** is the exact expectation of escalating the same share at random. With 1,000 random draws of the same 52 test Queries, 5.2% reach the gate's score.
- **oracle** escalates only where it helps. It uses the labels and is not achievable.
- One split can be lucky. Repeating the choice over 1,000 random splits gives a mean held-out nDCG@10 of 0.3399 gated, 0.3322 random gate, 0.3397 escalate-all, 0.2796 V4a@50 (`escalation.repeated_split`). The gate matches escalate-all; it does not improve on it.

## Against deeper reranking at similar cost

V4a at depths 200 and 400 (`v4a_reasoning-official_depths200_400.json`) scores 0.3307 and 0.3363 nDCG@10 on all Queries, with p95 latency of 619 and 688 ms. This baseline was added after the V5 results were known. Its first stage searches deeper per leg (200 / 400 instead of 100), as a real deeper V4a would. Paired differences, from `analysis_v5_reasoning-official.json`:

| V5 arm (LLM) | total $/query | V4a depth | V4a $/query | subset | V5 minus V4a, nDCG@10 | V5 minus V4a, nDCG@9 without hub |
|---|---|---|---|---|---|---|
| escalate-all (gpt-5.2) | $0.00530 | 200 | $0.00247 | all | +0.0090 [-0.0123, +0.0302] | +0.0428 [+0.0195, +0.0662] |
| escalate-all (gpt-5.2) | $0.00530 | 200 | $0.00247 | test | -0.0085 [-0.0393, +0.0210] | +0.0148 [-0.0172, +0.0468] |
| escalate-all (gpt-5.2) | $0.00530 | 400 | $0.00478 | all | +0.0034 [-0.0184, +0.0242] | +0.0326 [+0.0105, +0.0545] |
| escalate-all (gpt-5.2) | $0.00530 | 400 | $0.00478 | test | -0.0100 [-0.0421, +0.0207] | +0.0127 [-0.0199, +0.0441] |
| gated (gpt-5.2) | $0.00499 | 200 | $0.00247 | all | +0.0117 [-0.0101, +0.0334] | +0.0451 [+0.0217, +0.0685] |
| gated (gpt-5.2) | $0.00499 | 200 | $0.00247 | test | -0.0068 [-0.0379, +0.0227] | +0.0168 [-0.0151, +0.0490] |
| gated (gpt-5.2) | $0.00499 | 400 | $0.00478 | all | +0.0061 [-0.0161, +0.0276] | +0.0349 [+0.0124, +0.0571] |
| gated (gpt-5.2) | $0.00499 | 400 | $0.00478 | test | -0.0083 [-0.0406, +0.0225] | +0.0147 [-0.0179, +0.0461] |
| escalate-all (gpt-6-luna) | $0.00209 | 200 | $0.00247 | all | +0.0153 [-0.0053, +0.0360] | +0.0486 [+0.0258, +0.0714] |
| escalate-all (gpt-6-luna) | $0.00209 | 200 | $0.00247 | test | -0.0045 [-0.0318, +0.0223] | +0.0170 [-0.0136, +0.0472] |
| escalate-all (gpt-6-luna) | $0.00209 | 400 | $0.00478 | all | +0.0097 [-0.0107, +0.0303] | +0.0385 [+0.0181, +0.0583] |
| escalate-all (gpt-6-luna) | $0.00209 | 400 | $0.00478 | test | -0.0060 [-0.0354, +0.0250] | +0.0149 [-0.0161, +0.0472] |
| gated (gpt-6-luna) | $0.00194 | 200 | $0.00247 | all | +0.0177 [-0.0035, +0.0389] | +0.0503 [+0.0270, +0.0732] |
| gated (gpt-6-luna) | $0.00194 | 200 | $0.00247 | test | -0.0019 [-0.0294, +0.0249] | +0.0196 [-0.0113, +0.0494] |
| gated (gpt-6-luna) | $0.00194 | 400 | $0.00478 | all | +0.0121 [-0.0086, +0.0333] | +0.0402 [+0.0196, +0.0604] |
| gated (gpt-6-luna) | $0.00194 | 400 | $0.00478 | test | -0.0034 [-0.0331, +0.0271] | +0.0175 [-0.0138, +0.0496] |

No nDCG@10 difference here excludes zero. Without the hub passage V5 is ahead on all Queries (escalate-all, which has no tuned threshold, vs depth 400: +0.0326 [+0.0105, +0.0545]), but not on the test half alone.

## Hub check

`Pony/5_methods_1.txt` is gold for 105 of 112 Queries. Removing it from rankings and gold sets:

| LLM | arm | rank 1 is hub | nDCG@10 | nDCG@10 without hub (111 queries) | gated minus arm, without hub [95% CI] |
|---|---|---|---|---|---|
| gpt-5.2 | v4a@50 | 66.1% | 0.2795 | 0.1430 | +0.0765 [+0.0524, +0.1011] |
| gpt-5.2 | v4a@100 | 69.6% | 0.2970 | 0.1446 | +0.0749 [+0.0504, +0.0996] |
| gpt-5.2 | v4a@150 | 74.1% | 0.3155 | 0.1532 | +0.0663 [+0.0421, +0.0908] |
| gpt-5.2 | escalate-all | 65.2% | 0.3397 | 0.2167 | +0.0027 [+0.0002, +0.0070] |
| gpt-5.2 | gated | 65.2% | 0.3424 | 0.2195 | - |
| gpt-6-luna | v4a@50 | 66.1% | 0.2795 | 0.1430 | +0.0825 [+0.0573, +0.1081] |
| gpt-6-luna | v4a@100 | 69.6% | 0.2970 | 0.1446 | +0.0809 [+0.0560, +0.1058] |
| gpt-6-luna | v4a@150 | 74.1% | 0.3155 | 0.1532 | +0.0723 [+0.0477, +0.0969] |
| gpt-6-luna | escalate-all | 65.2% | 0.3461 | 0.2239 | +0.0016 [-0.0012, +0.0054] |
| gpt-6-luna | gated | 65.2% | 0.3485 | 0.2255 | - |

V4a's gain from depth 50 to 150 mostly comes from putting this one passage first more often. Escalation leaves that share about the same and finds other gold passages instead. This is the clearest difference between the two, though it is a diagnostic and not the headline metric. Recall@1 and Hit@1 do not improve with escalation.

## Examples (gpt-5.2, verbatim from the cache)

Chosen by outcome, not typical: the two largest gains, the median change, and the two largest losses.

**Query 46** (dev; rescued: 0.0000 to 0.3785; top-1 0.468, margin 0.075)

> To solve this, we need Pony-specific details on iterating an Array[String] and comparing string lengths, plus the correct idioms/APIs for String length (e.g., size()) and safe indexing/empty-array handling. The current results don’t cover Array iteration patterns or the String APIs needed to select the first max-length element.

- `Pony Array[String] iterate values() for loop example`
- `Pony String size() length API and comparison USize`
- `Pony function return String when Array is empty idiom`

**Query 55** (test; rescued: 0.3052 to 0.6555; top-1 0.491, margin 0.133)

> The results don’t include Pony-specific array APIs and iteration syntax needed to scan an Array[I32] (e.g., size(), values()/pairs(), indexing), nor do they show Pony control-flow/variable rules (let vs var, if/while/for) used to implement a linear consecutive-count algorithm.

- `Pony Array iteration values pairs index syntax`
- `Pony Array size apply update and bounds behavior`
- `Pony var assignment and if else end while for loop syntax`

**Query 81** (test; rescued: 0.3719 to 0.3938; top-1 0.441, margin 0.091)

> To solve this in Pony, the missing pieces are how to count occurrences using Pony’s collection types (e.g., HashMap from value to count) and how to check uniqueness of counts (e.g., HashSet of counts), including required imports and basic HashMap/HashSet APIs like update/insert/contains and iteration over keys/values.

- `collections HashMap insert update get_or_else Pony`
- `collections HashSet contains add Pony`
- `iterate over HashMap values Pony for (k,v) in map.pairs()`

**Query 62** (dev; regressed: 0.6817 to 0.4666; top-1 0.459, margin 0.061)

> To implement monotonic array checking in Pony, we need details on iterating over `Array[I32]` with indices (e.g., `for i in Range(...)`), obtaining the array size/length, and element access syntax (`nums(i)?` vs `nums(i)`) plus how to handle potential out-of-bounds without exceptions.

- `Pony Array size length method and element access nums(i) question operator`
- `Pony for loop over integer range Range[USize] example indexing array`
- `Pony Array iteration with indices enumerate or pairs with index`

**Query 45** (dev; regressed: 0.3322 to 0.1447; top-1 0.657, margin 0.139)

> The results don’t cover how to read `n` from a file in Pony using `Env`/CLI args or filesystem APIs, nor do they show a complete program structure (actor Main) that iterates 0..n inclusive and conditionally skips even numbers (multiples of 2) with proper range/iteration syntax.

- `Pony read integer from file Env args FilePath File`
- `Pony Range inclusive upper bound 0..n USize iteration`
- `Pony if modulo operator skip even numbers % 2`

## Latency and cost

- Median added steps on `reasoning-official` with gpt-5.2: LLM 3040 ms, sub-query embedding 183 ms, SPLADE encoding 118 ms, local search 328 ms, final rerank 229 ms. With gpt-6-luna: LLM 2165 ms, sub-query embedding 191 ms, SPLADE encoding 105 ms, local search 349 ms, final rerank 220 ms.
- LLM and Voyage times are single API round trips through a proxy, on a 4-core machine shared with other jobs, with up to 4 LLM calls in flight. Treat them as indicative. Query encoding of the original Query is not included, as in V4a. Cached runs report the latency measured on the original call.
- Confident Queries add no calls. `fixed_gate/v5_reasoning-official_gate_top1_0.475.json` runs the gate as deployed: 59 LLM lookups for 112 Queries, and zero added latency and cost on the other 53. Its threshold is an illustration, not a recommendation.
- gpt-5.2 is not better than gpt-6-luna here and costs about 17 times as much for the LLM step.

## Replay

The committed `v5_*.json` records are second runs: `escalation.call_stats` shows zero LLM, embedding and rerank calls. The paid first runs, with the real spend, are the same files at commit `05045ac`. Rankings are identical, except for one `direct-codebase` gpt-6-luna Query: the model's first answer was unusable and, at that time, not cached, so the re-run asked again. Unusable answers are now cached.

```bash
uv run cr2 run --stage v5 --slice reasoning-official --dry-run
uv run cr2 run --stage v5 --slice reasoning-official --yes                # threshold sweep
uv run cr2 run --stage v5 --slice reasoning-official --escalation-model gpt-6-luna-escalation --yes
uv run cr2 run --stage v5 --slice reasoning-official --gate-top1 0.475 --yes   # fixed gate
uv run cr2 run --stage v4a --slice reasoning-official --pool-depths 200,400 --yes
uv run python -m contextual_retrieval.escalation_compare --slice reasoning-official
```

## Limits

- 112 Queries and 43 distinct gold passages. A test half of 56 cannot resolve differences of about 0.03 nDCG@10.
- The gpt-6-luna sweep was first run on 33 Queries, when API credit ran out. Nothing about the method was changed afterwards.
- One LLM sample per Query, so sampling variance of the LLM is not measured.
- Initial depth 50, merged pool 100 and 2-3 sub-queries were fixed in advance and not tuned.
