# Offline analysis: slice `reasoning`

- Records found (10): `v0_reasoning.json`, `v1_reasoning.json`, `v2_reasoning.json`, `v3a_reasoning.json`, `v3b_reasoning.json`, `v3b_reasoning_minicoil-v1.json`, `v3c_reasoning_voyage-context-4.json`, `v3c_reasoning_voyage-context-4_hybrid_minicoil-v1.json`, `v4a_reasoning.json`, `v4a_reasoning_rerank-3-lite.json`
- Stages found: v0, v1, v2, v3a, v3b, v3c, v4a; not yet present: none
- Queries: 112 (dev 56 / test 56, split = SHA-256 rank of query_id, split seed 0); relevance unit: document
- Uncertainty: 10,000 bootstrap resamples over queries, 95% percentile intervals, seed 42; p-values from a two-sided paired sign-flip test (10,000 draws); `p (Holm)` adjusts across every pair listed below.

## 1. Label concentration

- 17 unique gold units across 112 queries (769 query-unit labels).
- Gold units per query: mean 6.9, median 7, min 1, max 12.
- The 10 most frequent gold units account for 94.9% of all labels.

Query-independent popularity prior (same 10 units returned for every query):

| frequencies from | scored on | n | nDCG@10 | 95% CI | Recall@10 |
|---|---|---|---|---|---|
| all | all | 112 | 0.9533 | [0.9363, 0.9679] | 0.9567 |
| dev | test | 56 | 0.9487 | [0.9244, 0.9687] | 0.9448 |

Best pipeline chosen on dev (`v4a[rerank-3 over splade-pp]/rerank@50`) vs the dev-fitted prior, on the 56 test queries: 0.4181 vs 0.9487, difference -0.5306 [-0.5824, -0.4777], p=<0.001.

## 2. Systems

| system | n | nDCG@10 | 95% CI | Recall@10 | MRR@10 | Recall@1 | file |
|---|---|---|---|---|---|---|---|
| `v0` (headline) | 112 | 0.1174 | [0.0882, 0.1498] | 0.1376 | 0.2125 | 0.0167 | v0_reasoning.json |
| `v1` (headline) | 112 | 0.1772 | [0.1479, 0.2076] | 0.2144 | 0.2964 | 0.0160 | v1_reasoning.json |
| `v2` (headline) | 112 | 0.1837 | [0.1553, 0.2131] | 0.2145 | 0.3152 | 0.0185 | v2_reasoning.json |
| `v3a/dense` | 112 | 0.1837 | [0.1553, 0.2131] | 0.2145 | 0.3152 | 0.0185 | v3a_reasoning.json |
| `v3a/bm25s` | 112 | 0.1422 | [0.1147, 0.1725] | 0.1578 | 0.2678 | 0.0194 | v3a_reasoning.json |
| `v3a/rrf` (headline) | 112 | 0.1917 | [0.1609, 0.2242] | 0.1994 | 0.3645 | 0.0257 | v3a_reasoning.json |
| `v3a/linear` | 112 | 0.1721 | [0.1444, 0.2010] | 0.1952 | 0.3109 | 0.0203 | v3a_reasoning.json |
| `v3b[splade-pp]/dense` | 112 | 0.1837 | [0.1553, 0.2131] | 0.2145 | 0.3152 | 0.0185 | v3b_reasoning.json |
| `v3b[splade-pp]/bm25s` | 112 | 0.1422 | [0.1147, 0.1725] | 0.1578 | 0.2678 | 0.0194 | v3b_reasoning.json |
| `v3b[splade-pp]/bm25s_rrf` | 112 | 0.1917 | [0.1609, 0.2242] | 0.1994 | 0.3645 | 0.0257 | v3b_reasoning.json |
| `v3b[splade-pp]/bm25s_linear` | 112 | 0.1721 | [0.1444, 0.2010] | 0.1952 | 0.3109 | 0.0203 | v3b_reasoning.json |
| `v3b[splade-pp]/learned_sparse` | 112 | 0.1706 | [0.1428, 0.1997] | 0.1914 | 0.3216 | 0.0237 | v3b_reasoning.json |
| `v3b[splade-pp]/rrf` (headline) | 112 | 0.2323 | [0.1986, 0.2675] | 0.2410 | 0.4294 | 0.0425 | v3b_reasoning.json |
| `v3b[splade-pp]/linear` | 112 | 0.1882 | [0.1622, 0.2157] | 0.2236 | 0.3139 | 0.0156 | v3b_reasoning.json |
| `v3b[minicoil-v1]/dense` | 112 | 0.1837 | [0.1553, 0.2131] | 0.2145 | 0.3152 | 0.0185 | v3b_reasoning_minicoil-v1.json |
| `v3b[minicoil-v1]/bm25s` | 112 | 0.1422 | [0.1147, 0.1725] | 0.1578 | 0.2678 | 0.0194 | v3b_reasoning_minicoil-v1.json |
| `v3b[minicoil-v1]/bm25s_rrf` | 112 | 0.1917 | [0.1609, 0.2242] | 0.1994 | 0.3645 | 0.0257 | v3b_reasoning_minicoil-v1.json |
| `v3b[minicoil-v1]/bm25s_linear` | 112 | 0.1721 | [0.1444, 0.2010] | 0.1952 | 0.3109 | 0.0203 | v3b_reasoning_minicoil-v1.json |
| `v3b[minicoil-v1]/learned_sparse` | 112 | 0.2220 | [0.1911, 0.2532] | 0.2546 | 0.3635 | 0.0246 | v3b_reasoning_minicoil-v1.json |
| `v3b[minicoil-v1]/rrf` (headline) | 112 | 0.2630 | [0.2280, 0.2995] | 0.2865 | 0.4257 | 0.0353 | v3b_reasoning_minicoil-v1.json |
| `v3b[minicoil-v1]/linear` | 112 | 0.2008 | [0.1713, 0.2325] | 0.2362 | 0.3280 | 0.0207 | v3b_reasoning_minicoil-v1.json |
| `v3c[voyage-context-4]/1024d_float32` (headline) | 112 | 0.1837 | [0.1553, 0.2131] | 0.2145 | 0.3152 | 0.0185 | v3c_reasoning_voyage-context-4.json |
| `v3c[voyage-context-4]/1024d_int8_raw` | 112 | 0.1827 | [0.1541, 0.2126] | 0.2108 | 0.3190 | 0.0203 | v3c_reasoning_voyage-context-4.json |
| `v3c[voyage-context-4]/1024d_int8_rescore` | 112 | 0.1837 | [0.1553, 0.2131] | 0.2145 | 0.3152 | 0.0185 | v3c_reasoning_voyage-context-4.json |
| `v3c[voyage-context-4]/1024d_binary_raw` | 112 | 0.1549 | [0.1305, 0.1803] | 0.1843 | 0.2863 | 0.0118 | v3c_reasoning_voyage-context-4.json |
| `v3c[voyage-context-4]/1024d_binary_rescore` | 112 | 0.1873 | [0.1584, 0.2170] | 0.2205 | 0.3184 | 0.0185 | v3c_reasoning_voyage-context-4.json |
| `v3c[voyage-context-4]/512d_float32` | 112 | 0.1224 | [0.0984, 0.1470] | 0.1437 | 0.2282 | 0.0122 | v3c_reasoning_voyage-context-4.json |
| `v3c[voyage-context-4]/512d_int8_raw` | 112 | 0.1217 | [0.0976, 0.1468] | 0.1384 | 0.2368 | 0.0130 | v3c_reasoning_voyage-context-4.json |
| `v3c[voyage-context-4]/512d_int8_rescore` | 112 | 0.1224 | [0.0984, 0.1470] | 0.1437 | 0.2282 | 0.0122 | v3c_reasoning_voyage-context-4.json |
| `v3c[voyage-context-4]/512d_binary_raw` | 112 | 0.1133 | [0.0908, 0.1368] | 0.1329 | 0.2141 | 0.0103 | v3c_reasoning_voyage-context-4.json |
| `v3c[voyage-context-4]/512d_binary_rescore` | 112 | 0.1226 | [0.0989, 0.1472] | 0.1432 | 0.2304 | 0.0122 | v3c_reasoning_voyage-context-4.json |
| `v3c[voyage-context-4]/256d_float32` | 112 | 0.0729 | [0.0527, 0.0956] | 0.0752 | 0.1596 | 0.0100 | v3c_reasoning_voyage-context-4.json |
| `v3c[voyage-context-4]/256d_int8_raw` | 112 | 0.0758 | [0.0550, 0.0988] | 0.0798 | 0.1607 | 0.0100 | v3c_reasoning_voyage-context-4.json |
| `v3c[voyage-context-4]/256d_int8_rescore` | 112 | 0.0729 | [0.0527, 0.0956] | 0.0752 | 0.1596 | 0.0100 | v3c_reasoning_voyage-context-4.json |
| `v3c[voyage-context-4]/256d_binary_raw` | 112 | 0.0768 | [0.0562, 0.0986] | 0.0844 | 0.1583 | 0.0071 | v3c_reasoning_voyage-context-4.json |
| `v3c[voyage-context-4]/256d_binary_rescore` | 112 | 0.0764 | [0.0562, 0.0987] | 0.0795 | 0.1652 | 0.0100 | v3c_reasoning_voyage-context-4.json |
| `v3c[voyage-context-4+minicoil-v1]/1024d_float32` (headline) | 112 | 0.2630 | [0.2280, 0.2995] | 0.2865 | 0.4257 | 0.0353 | v3c_reasoning_voyage-context-4_hybrid_minicoil-v1.json |
| `v3c[voyage-context-4+minicoil-v1]/1024d_int8_raw` | 112 | 0.2598 | [0.2248, 0.2959] | 0.2850 | 0.4231 | 0.0353 | v3c_reasoning_voyage-context-4_hybrid_minicoil-v1.json |
| `v3c[voyage-context-4+minicoil-v1]/1024d_int8_rescore` | 112 | 0.2630 | [0.2280, 0.2995] | 0.2865 | 0.4257 | 0.0353 | v3c_reasoning_voyage-context-4_hybrid_minicoil-v1.json |
| `v3c[voyage-context-4+minicoil-v1]/1024d_binary_raw` | 112 | 0.2557 | [0.2242, 0.2883] | 0.2779 | 0.4246 | 0.0331 | v3c_reasoning_voyage-context-4_hybrid_minicoil-v1.json |
| `v3c[voyage-context-4+minicoil-v1]/1024d_binary_rescore` | 112 | 0.2598 | [0.2239, 0.2969] | 0.2795 | 0.4212 | 0.0334 | v3c_reasoning_voyage-context-4_hybrid_minicoil-v1.json |
| `v3c[voyage-context-4+minicoil-v1]/512d_float32` | 112 | 0.2200 | [0.1857, 0.2556] | 0.2418 | 0.3646 | 0.0362 | v3c_reasoning_voyage-context-4_hybrid_minicoil-v1.json |
| `v3c[voyage-context-4+minicoil-v1]/512d_int8_raw` | 112 | 0.2211 | [0.1868, 0.2567] | 0.2441 | 0.3645 | 0.0366 | v3c_reasoning_voyage-context-4_hybrid_minicoil-v1.json |
| `v3c[voyage-context-4+minicoil-v1]/512d_int8_rescore` | 112 | 0.2200 | [0.1857, 0.2556] | 0.2418 | 0.3646 | 0.0362 | v3c_reasoning_voyage-context-4_hybrid_minicoil-v1.json |
| `v3c[voyage-context-4+minicoil-v1]/512d_binary_raw` | 112 | 0.2084 | [0.1748, 0.2429] | 0.2328 | 0.3340 | 0.0340 | v3c_reasoning_voyage-context-4_hybrid_minicoil-v1.json |
| `v3c[voyage-context-4+minicoil-v1]/512d_binary_rescore` | 112 | 0.2189 | [0.1858, 0.2537] | 0.2443 | 0.3584 | 0.0331 | v3c_reasoning_voyage-context-4_hybrid_minicoil-v1.json |
| `v3c[voyage-context-4+minicoil-v1]/256d_float32` | 112 | 0.1836 | [0.1543, 0.2144] | 0.2093 | 0.3153 | 0.0221 | v3c_reasoning_voyage-context-4_hybrid_minicoil-v1.json |
| `v3c[voyage-context-4+minicoil-v1]/256d_int8_raw` | 112 | 0.1858 | [0.1561, 0.2169] | 0.2115 | 0.3193 | 0.0238 | v3c_reasoning_voyage-context-4_hybrid_minicoil-v1.json |
| `v3c[voyage-context-4+minicoil-v1]/256d_int8_rescore` | 112 | 0.1836 | [0.1543, 0.2144] | 0.2093 | 0.3153 | 0.0221 | v3c_reasoning_voyage-context-4_hybrid_minicoil-v1.json |
| `v3c[voyage-context-4+minicoil-v1]/256d_binary_raw` | 112 | 0.1791 | [0.1503, 0.2093] | 0.2003 | 0.3254 | 0.0261 | v3c_reasoning_voyage-context-4_hybrid_minicoil-v1.json |
| `v3c[voyage-context-4+minicoil-v1]/256d_binary_rescore` | 112 | 0.1770 | [0.1480, 0.2077] | 0.2094 | 0.2948 | 0.0151 | v3c_reasoning_voyage-context-4_hybrid_minicoil-v1.json |
| `v4a[rerank-3 over splade-pp]/hybrid_baseline` | 112 | 0.2323 | [0.1986, 0.2675] | 0.2410 | 0.4294 | 0.0425 | v4a_reasoning.json |
| `v4a[rerank-3 over splade-pp]/rerank@20` | 112 | 0.3122 | [0.2756, 0.3495] | 0.2616 | 0.6801 | 0.0890 | v4a_reasoning.json |
| `v4a[rerank-3 over splade-pp]/rerank@50` (headline) | 112 | 0.4203 | [0.3852, 0.4558] | 0.3994 | 0.7579 | 0.0992 | v4a_reasoning.json |
| `v4a[rerank-3-lite over splade-pp]/hybrid_baseline` | 112 | 0.2323 | [0.1986, 0.2675] | 0.2410 | 0.4294 | 0.0425 | v4a_reasoning_rerank-3-lite.json |
| `v4a[rerank-3-lite over splade-pp]/rerank@20` | 112 | 0.3093 | [0.2720, 0.3469] | 0.2568 | 0.6930 | 0.0998 | v4a_reasoning_rerank-3-lite.json |
| `v4a[rerank-3-lite over splade-pp]/rerank@50` (headline) | 112 | 0.4191 | [0.3839, 0.4537] | 0.3733 | 0.8342 | 0.1259 | v4a_reasoning_rerank-3-lite.json |

## 3. Paired comparisons (nDCG@10, A minus B)

| A | B | why | n | A | B | diff | 95% CI | p | p (Holm) | CI excl. 0 |
|---|---|---|---|---|---|---|---|---|---|---|
| `v1` | `v0` | vs V0 | 112 | 0.1772 | 0.1174 | +0.0598 | [+0.0384, +0.0815] | <0.001 | 0.009 | yes |
| `v2` | `v0` | vs V0 | 112 | 0.1837 | 0.1174 | +0.0663 | [+0.0378, +0.0951] | <0.001 | 0.009 | yes |
| `v3a/dense` | `v0` | vs V0 | 112 | 0.1837 | 0.1174 | +0.0663 | [+0.0378, +0.0951] | <0.001 | 0.009 | yes |
| `v3a/bm25s` | `v0` | vs V0 | 112 | 0.1422 | 0.1174 | +0.0248 | [-0.0116, +0.0611] | 0.176 | 1.000 | no |
| `v3a/rrf` | `v0` | vs V0 | 112 | 0.1917 | 0.1174 | +0.0743 | [+0.0444, +0.1055] | <0.001 | 0.009 | yes |
| `v3a/linear` | `v0` | vs V0 | 112 | 0.1721 | 0.1174 | +0.0547 | [+0.0245, +0.0851] | <0.001 | 0.012 | yes |
| `v3b[splade-pp]/dense` | `v0` | vs V0 | 112 | 0.1837 | 0.1174 | +0.0663 | [+0.0378, +0.0951] | <0.001 | 0.009 | yes |
| `v3b[splade-pp]/bm25s` | `v0` | vs V0 | 112 | 0.1422 | 0.1174 | +0.0248 | [-0.0116, +0.0611] | 0.176 | 1.000 | no |
| `v3b[splade-pp]/bm25s_rrf` | `v0` | vs V0 | 112 | 0.1917 | 0.1174 | +0.0743 | [+0.0444, +0.1055] | <0.001 | 0.009 | yes |
| `v3b[splade-pp]/bm25s_linear` | `v0` | vs V0 | 112 | 0.1721 | 0.1174 | +0.0547 | [+0.0245, +0.0851] | <0.001 | 0.012 | yes |
| `v3b[splade-pp]/learned_sparse` | `v0` | vs V0 | 112 | 0.1706 | 0.1174 | +0.0532 | [+0.0183, +0.0879] | 0.004 | 0.107 | yes |
| `v3b[splade-pp]/rrf` | `v0` | vs V0 | 112 | 0.2323 | 0.1174 | +0.1149 | [+0.0830, +0.1468] | <0.001 | 0.009 | yes |
| `v3b[splade-pp]/linear` | `v0` | vs V0 | 112 | 0.1882 | 0.1174 | +0.0708 | [+0.0423, +0.0990] | <0.001 | 0.009 | yes |
| `v3b[minicoil-v1]/dense` | `v0` | vs V0 | 112 | 0.1837 | 0.1174 | +0.0663 | [+0.0378, +0.0951] | <0.001 | 0.009 | yes |
| `v3b[minicoil-v1]/bm25s` | `v0` | vs V0 | 112 | 0.1422 | 0.1174 | +0.0248 | [-0.0116, +0.0611] | 0.176 | 1.000 | no |
| `v3b[minicoil-v1]/bm25s_rrf` | `v0` | vs V0 | 112 | 0.1917 | 0.1174 | +0.0743 | [+0.0444, +0.1055] | <0.001 | 0.009 | yes |
| `v3b[minicoil-v1]/bm25s_linear` | `v0` | vs V0 | 112 | 0.1721 | 0.1174 | +0.0547 | [+0.0245, +0.0851] | <0.001 | 0.012 | yes |
| `v3b[minicoil-v1]/learned_sparse` | `v0` | vs V0 | 112 | 0.2220 | 0.1174 | +0.1046 | [+0.0683, +0.1409] | <0.001 | 0.009 | yes |
| `v3b[minicoil-v1]/rrf` | `v0` | vs V0 | 112 | 0.2630 | 0.1174 | +0.1456 | [+0.1140, +0.1779] | <0.001 | 0.009 | yes |
| `v3b[minicoil-v1]/linear` | `v0` | vs V0 | 112 | 0.2008 | 0.1174 | +0.0834 | [+0.0519, +0.1154] | <0.001 | 0.009 | yes |
| `v3c[voyage-context-4]/1024d_float32` | `v0` | vs V0 | 112 | 0.1837 | 0.1174 | +0.0663 | [+0.0378, +0.0951] | <0.001 | 0.009 | yes |
| `v3c[voyage-context-4]/1024d_int8_raw` | `v0` | vs V0 | 112 | 0.1827 | 0.1174 | +0.0652 | [+0.0368, +0.0945] | <0.001 | 0.009 | yes |
| `v3c[voyage-context-4]/1024d_int8_rescore` | `v0` | vs V0 | 112 | 0.1837 | 0.1174 | +0.0663 | [+0.0378, +0.0951] | <0.001 | 0.009 | yes |
| `v3c[voyage-context-4]/1024d_binary_raw` | `v0` | vs V0 | 112 | 0.1549 | 0.1174 | +0.0375 | [+0.0042, +0.0687] | 0.021 | 0.400 | yes |
| `v3c[voyage-context-4]/1024d_binary_rescore` | `v0` | vs V0 | 112 | 0.1873 | 0.1174 | +0.0699 | [+0.0415, +0.0991] | <0.001 | 0.009 | yes |
| `v3c[voyage-context-4]/512d_float32` | `v0` | vs V0 | 112 | 0.1224 | 0.1174 | +0.0049 | [-0.0262, +0.0342] | 0.751 | 1.000 | no |
| `v3c[voyage-context-4]/512d_int8_raw` | `v0` | vs V0 | 112 | 0.1217 | 0.1174 | +0.0043 | [-0.0272, +0.0336] | 0.786 | 1.000 | no |
| `v3c[voyage-context-4]/512d_int8_rescore` | `v0` | vs V0 | 112 | 0.1224 | 0.1174 | +0.0049 | [-0.0262, +0.0342] | 0.751 | 1.000 | no |
| `v3c[voyage-context-4]/512d_binary_raw` | `v0` | vs V0 | 112 | 0.1133 | 0.1174 | -0.0041 | [-0.0388, +0.0270] | 0.807 | 1.000 | no |
| `v3c[voyage-context-4]/512d_binary_rescore` | `v0` | vs V0 | 112 | 0.1226 | 0.1174 | +0.0052 | [-0.0261, +0.0343] | 0.732 | 1.000 | no |
| `v3c[voyage-context-4]/256d_float32` | `v0` | vs V0 | 112 | 0.0729 | 0.1174 | -0.0445 | [-0.0772, -0.0133] | 0.005 | 0.132 | yes |
| `v3c[voyage-context-4]/256d_int8_raw` | `v0` | vs V0 | 112 | 0.0758 | 0.1174 | -0.0416 | [-0.0742, -0.0100] | 0.010 | 0.237 | yes |
| `v3c[voyage-context-4]/256d_int8_rescore` | `v0` | vs V0 | 112 | 0.0729 | 0.1174 | -0.0445 | [-0.0772, -0.0133] | 0.005 | 0.132 | yes |
| `v3c[voyage-context-4]/256d_binary_raw` | `v0` | vs V0 | 112 | 0.0768 | 0.1174 | -0.0407 | [-0.0758, -0.0076] | 0.020 | 0.400 | yes |
| `v3c[voyage-context-4]/256d_binary_rescore` | `v0` | vs V0 | 112 | 0.0764 | 0.1174 | -0.0411 | [-0.0743, -0.0093] | 0.012 | 0.273 | yes |
| `v3c[voyage-context-4+minicoil-v1]/1024d_float32` | `v0` | vs V0 | 112 | 0.2630 | 0.1174 | +0.1456 | [+0.1140, +0.1779] | <0.001 | 0.009 | yes |
| `v3c[voyage-context-4+minicoil-v1]/1024d_int8_raw` | `v0` | vs V0 | 112 | 0.2598 | 0.1174 | +0.1424 | [+0.1112, +0.1750] | <0.001 | 0.009 | yes |
| `v3c[voyage-context-4+minicoil-v1]/1024d_int8_rescore` | `v0` | vs V0 | 112 | 0.2630 | 0.1174 | +0.1456 | [+0.1140, +0.1779] | <0.001 | 0.009 | yes |
| `v3c[voyage-context-4+minicoil-v1]/1024d_binary_raw` | `v0` | vs V0 | 112 | 0.2557 | 0.1174 | +0.1383 | [+0.1037, +0.1722] | <0.001 | 0.009 | yes |
| `v3c[voyage-context-4+minicoil-v1]/1024d_binary_rescore` | `v0` | vs V0 | 112 | 0.2598 | 0.1174 | +0.1424 | [+0.1076, +0.1773] | <0.001 | 0.009 | yes |
| `v3c[voyage-context-4+minicoil-v1]/512d_float32` | `v0` | vs V0 | 112 | 0.2200 | 0.1174 | +0.1026 | [+0.0683, +0.1362] | <0.001 | 0.009 | yes |
| `v3c[voyage-context-4+minicoil-v1]/512d_int8_raw` | `v0` | vs V0 | 112 | 0.2211 | 0.1174 | +0.1037 | [+0.0695, +0.1366] | <0.001 | 0.009 | yes |
| `v3c[voyage-context-4+minicoil-v1]/512d_int8_rescore` | `v0` | vs V0 | 112 | 0.2200 | 0.1174 | +0.1026 | [+0.0683, +0.1362] | <0.001 | 0.009 | yes |
| `v3c[voyage-context-4+minicoil-v1]/512d_binary_raw` | `v0` | vs V0 | 112 | 0.2084 | 0.1174 | +0.0910 | [+0.0556, +0.1255] | <0.001 | 0.009 | yes |
| `v3c[voyage-context-4+minicoil-v1]/512d_binary_rescore` | `v0` | vs V0 | 112 | 0.2189 | 0.1174 | +0.1015 | [+0.0672, +0.1343] | <0.001 | 0.009 | yes |
| `v3c[voyage-context-4+minicoil-v1]/256d_float32` | `v0` | vs V0 | 112 | 0.1836 | 0.1174 | +0.0662 | [+0.0333, +0.0989] | <0.001 | 0.009 | yes |
| `v3c[voyage-context-4+minicoil-v1]/256d_int8_raw` | `v0` | vs V0 | 112 | 0.1858 | 0.1174 | +0.0683 | [+0.0357, +0.1010] | <0.001 | 0.009 | yes |
| `v3c[voyage-context-4+minicoil-v1]/256d_int8_rescore` | `v0` | vs V0 | 112 | 0.1836 | 0.1174 | +0.0662 | [+0.0333, +0.0989] | <0.001 | 0.009 | yes |
| `v3c[voyage-context-4+minicoil-v1]/256d_binary_raw` | `v0` | vs V0 | 112 | 0.1791 | 0.1174 | +0.0617 | [+0.0288, +0.0946] | <0.001 | 0.010 | yes |
| `v3c[voyage-context-4+minicoil-v1]/256d_binary_rescore` | `v0` | vs V0 | 112 | 0.1770 | 0.1174 | +0.0595 | [+0.0254, +0.0936] | <0.001 | 0.012 | yes |
| `v4a[rerank-3 over splade-pp]/hybrid_baseline` | `v0` | vs V0 | 112 | 0.2323 | 0.1174 | +0.1149 | [+0.0830, +0.1468] | <0.001 | 0.009 | yes |
| `v4a[rerank-3 over splade-pp]/rerank@20` | `v0` | vs V0 | 112 | 0.3122 | 0.1174 | +0.1948 | [+0.1564, +0.2332] | <0.001 | 0.009 | yes |
| `v4a[rerank-3 over splade-pp]/rerank@50` | `v0` | vs V0 | 112 | 0.4203 | 0.1174 | +0.3029 | [+0.2666, +0.3392] | <0.001 | 0.009 | yes |
| `v4a[rerank-3-lite over splade-pp]/hybrid_baseline` | `v0` | vs V0 | 112 | 0.2323 | 0.1174 | +0.1149 | [+0.0830, +0.1468] | <0.001 | 0.009 | yes |
| `v4a[rerank-3-lite over splade-pp]/rerank@20` | `v0` | vs V0 | 112 | 0.3093 | 0.1174 | +0.1919 | [+0.1529, +0.2309] | <0.001 | 0.009 | yes |
| `v4a[rerank-3-lite over splade-pp]/rerank@50` | `v0` | vs V0 | 112 | 0.4191 | 0.1174 | +0.3017 | [+0.2656, +0.3375] | <0.001 | 0.009 | yes |
| `v2` | `v1` | V2 vs V1 | 112 | 0.1837 | 0.1772 | +0.0065 | [-0.0181, +0.0317] | 0.616 | 1.000 | no |
| `v3a/rrf` | `v3a/dense` | hybrid vs dense-only | 112 | 0.1917 | 0.1837 | +0.0080 | [-0.0185, +0.0345] | 0.556 | 1.000 | no |
| `v3a/linear` | `v3a/dense` | hybrid vs dense-only | 112 | 0.1721 | 0.1837 | -0.0116 | [-0.0268, +0.0041] | 0.153 | 1.000 | no |
| `v3b[splade-pp]/bm25s_rrf` | `v3b[splade-pp]/dense` | hybrid vs dense-only | 112 | 0.1917 | 0.1837 | +0.0080 | [-0.0185, +0.0345] | 0.556 | 1.000 | no |
| `v3b[splade-pp]/bm25s_linear` | `v3b[splade-pp]/dense` | hybrid vs dense-only | 112 | 0.1721 | 0.1837 | -0.0116 | [-0.0268, +0.0041] | 0.153 | 1.000 | no |
| `v3b[splade-pp]/rrf` | `v3b[splade-pp]/dense` | hybrid vs dense-only | 112 | 0.2323 | 0.1837 | +0.0486 | [+0.0183, +0.0787] | 0.002 | 0.054 | yes |
| `v3b[splade-pp]/linear` | `v3b[splade-pp]/dense` | hybrid vs dense-only | 112 | 0.1882 | 0.1837 | +0.0046 | [-0.0101, +0.0185] | 0.540 | 1.000 | no |
| `v3b[minicoil-v1]/bm25s_rrf` | `v3b[minicoil-v1]/dense` | hybrid vs dense-only | 112 | 0.1917 | 0.1837 | +0.0080 | [-0.0185, +0.0345] | 0.556 | 1.000 | no |
| `v3b[minicoil-v1]/bm25s_linear` | `v3b[minicoil-v1]/dense` | hybrid vs dense-only | 112 | 0.1721 | 0.1837 | -0.0116 | [-0.0268, +0.0041] | 0.153 | 1.000 | no |
| `v3b[minicoil-v1]/rrf` | `v3b[minicoil-v1]/dense` | hybrid vs dense-only | 112 | 0.2630 | 0.1837 | +0.0793 | [+0.0517, +0.1078] | <0.001 | 0.009 | yes |
| `v3b[minicoil-v1]/linear` | `v3b[minicoil-v1]/dense` | hybrid vs dense-only | 112 | 0.2008 | 0.1837 | +0.0172 | [-0.0002, +0.0351] | 0.064 | 1.000 | no |
| `v3c[voyage-context-4+minicoil-v1]/1024d_float32` | `v3c[voyage-context-4]/1024d_float32` | hybrid vs dense-only | 112 | 0.2630 | 0.1837 | +0.0793 | [+0.0517, +0.1078] | <0.001 | 0.009 | yes |
| `v3c[voyage-context-4+minicoil-v1]/1024d_int8_raw` | `v3c[voyage-context-4]/1024d_int8_raw` | hybrid vs dense-only | 112 | 0.2598 | 0.1827 | +0.0771 | [+0.0487, +0.1058] | <0.001 | 0.009 | yes |
| `v3c[voyage-context-4+minicoil-v1]/1024d_int8_rescore` | `v3c[voyage-context-4]/1024d_int8_rescore` | hybrid vs dense-only | 112 | 0.2630 | 0.1837 | +0.0793 | [+0.0517, +0.1078] | <0.001 | 0.009 | yes |
| `v3c[voyage-context-4+minicoil-v1]/1024d_binary_raw` | `v3c[voyage-context-4]/1024d_binary_raw` | hybrid vs dense-only | 112 | 0.2557 | 0.1549 | +0.1008 | [+0.0729, +0.1294] | <0.001 | 0.009 | yes |
| `v3c[voyage-context-4+minicoil-v1]/1024d_binary_rescore` | `v3c[voyage-context-4]/1024d_binary_rescore` | hybrid vs dense-only | 112 | 0.2598 | 0.1873 | +0.0725 | [+0.0453, +0.1003] | <0.001 | 0.009 | yes |
| `v3c[voyage-context-4+minicoil-v1]/512d_float32` | `v3c[voyage-context-4]/512d_float32` | hybrid vs dense-only | 112 | 0.2200 | 0.1224 | +0.0976 | [+0.0707, +0.1266] | <0.001 | 0.009 | yes |
| `v3c[voyage-context-4+minicoil-v1]/512d_int8_raw` | `v3c[voyage-context-4]/512d_int8_raw` | hybrid vs dense-only | 112 | 0.2211 | 0.1217 | +0.0994 | [+0.0727, +0.1276] | <0.001 | 0.009 | yes |
| `v3c[voyage-context-4+minicoil-v1]/512d_int8_rescore` | `v3c[voyage-context-4]/512d_int8_rescore` | hybrid vs dense-only | 112 | 0.2200 | 0.1224 | +0.0976 | [+0.0707, +0.1266] | <0.001 | 0.009 | yes |
| `v3c[voyage-context-4+minicoil-v1]/512d_binary_raw` | `v3c[voyage-context-4]/512d_binary_raw` | hybrid vs dense-only | 112 | 0.2084 | 0.1133 | +0.0952 | [+0.0685, +0.1220] | <0.001 | 0.009 | yes |
| `v3c[voyage-context-4+minicoil-v1]/512d_binary_rescore` | `v3c[voyage-context-4]/512d_binary_rescore` | hybrid vs dense-only | 112 | 0.2189 | 0.1226 | +0.0963 | [+0.0689, +0.1248] | <0.001 | 0.009 | yes |
| `v3c[voyage-context-4+minicoil-v1]/256d_float32` | `v3c[voyage-context-4]/256d_float32` | hybrid vs dense-only | 112 | 0.1836 | 0.0729 | +0.1107 | [+0.0827, +0.1386] | <0.001 | 0.009 | yes |
| `v3c[voyage-context-4+minicoil-v1]/256d_int8_raw` | `v3c[voyage-context-4]/256d_int8_raw` | hybrid vs dense-only | 112 | 0.1858 | 0.0758 | +0.1100 | [+0.0822, +0.1376] | <0.001 | 0.009 | yes |
| `v3c[voyage-context-4+minicoil-v1]/256d_int8_rescore` | `v3c[voyage-context-4]/256d_int8_rescore` | hybrid vs dense-only | 112 | 0.1836 | 0.0729 | +0.1107 | [+0.0827, +0.1386] | <0.001 | 0.009 | yes |
| `v3c[voyage-context-4+minicoil-v1]/256d_binary_raw` | `v3c[voyage-context-4]/256d_binary_raw` | hybrid vs dense-only | 112 | 0.1791 | 0.0768 | +0.1024 | [+0.0765, +0.1298] | <0.001 | 0.009 | yes |
| `v3c[voyage-context-4+minicoil-v1]/256d_binary_rescore` | `v3c[voyage-context-4]/256d_binary_rescore` | hybrid vs dense-only | 112 | 0.1770 | 0.0764 | +0.1006 | [+0.0730, +0.1277] | <0.001 | 0.009 | yes |
| `v4a[rerank-3 over splade-pp]/rerank@20` | `v4a[rerank-3 over splade-pp]/hybrid_baseline` | rerank vs own first stage | 112 | 0.3122 | 0.2323 | +0.0799 | [+0.0558, +0.1036] | <0.001 | 0.009 | yes |
| `v4a[rerank-3 over splade-pp]/rerank@20` | `v3b[minicoil-v1]/rrf` | rerank vs best non-reranked | 112 | 0.3122 | 0.2630 | +0.0492 | [+0.0092, +0.0886] | 0.018 | 0.374 | yes |
| `v4a[rerank-3 over splade-pp]/rerank@50` | `v4a[rerank-3 over splade-pp]/hybrid_baseline` | rerank vs own first stage | 112 | 0.4203 | 0.2323 | +0.1880 | [+0.1549, +0.2210] | <0.001 | 0.009 | yes |
| `v4a[rerank-3 over splade-pp]/rerank@50` | `v3b[minicoil-v1]/rrf` | rerank vs best non-reranked | 112 | 0.4203 | 0.2630 | +0.1574 | [+0.1181, +0.1967] | <0.001 | 0.009 | yes |
| `v4a[rerank-3-lite over splade-pp]/rerank@20` | `v4a[rerank-3-lite over splade-pp]/hybrid_baseline` | rerank vs own first stage | 112 | 0.3093 | 0.2323 | +0.0770 | [+0.0562, +0.0980] | <0.001 | 0.009 | yes |
| `v4a[rerank-3-lite over splade-pp]/rerank@20` | `v3b[minicoil-v1]/rrf` | rerank vs best non-reranked | 112 | 0.3093 | 0.2630 | +0.0463 | [+0.0056, +0.0865] | 0.027 | 0.495 | yes |
| `v4a[rerank-3-lite over splade-pp]/rerank@50` | `v4a[rerank-3-lite over splade-pp]/hybrid_baseline` | rerank vs own first stage | 112 | 0.4191 | 0.2323 | +0.1868 | [+0.1579, +0.2165] | <0.001 | 0.009 | yes |
| `v4a[rerank-3-lite over splade-pp]/rerank@50` | `v3b[minicoil-v1]/rrf` | rerank vs best non-reranked | 112 | 0.4191 | 0.2630 | +0.1562 | [+0.1165, +0.1951] | <0.001 | 0.009 | yes |

The opponent in `rerank vs best non-reranked` is the non-reranked system with the highest all-query nDCG@10, i.e. the strongest available opponent.

## 4. Honest model selection

`picked on all` is the figure obtained by choosing the winner on the same queries it is reported on (optimistic). `picked on dev -> test` chooses on the dev half and reports the untouched test half. `agreement` is the share of 1,000 random half-splits that pick the same winner as the dev half; `repeated-split` is the mean held-out nDCG@10 of the per-split winner.

| family | k | picked on all | nDCG@10 (all) | 95% CI | picked on dev | nDCG@10 (test) | 95% CI | same pick | agreement | repeated-split |
|---|---|---|---|---|---|---|---|---|---|---|
| fusion mode in v3a_reasoning.json | 2 | `v3a/rrf` | 0.1917 | [0.1609, 0.2242] | `v3a/rrf` | 0.1987 | [0.1545, 0.2473] | yes | 97% | 0.1896 |
| fusion mode in v3b_reasoning.json | 4 | `v3b[splade-pp]/rrf` | 0.2323 | [0.1986, 0.2675] | `v3b[splade-pp]/rrf` | 0.2370 | [0.1897, 0.2891] | yes | 99% | 0.2311 |
| fusion mode in v3b_reasoning_minicoil-v1.json | 4 | `v3b[minicoil-v1]/rrf` | 0.2630 | [0.2280, 0.2995] | `v3b[minicoil-v1]/rrf` | 0.2686 | [0.2194, 0.3200] | yes | 100% | 0.2623 |
| compression config in v3c_reasoning_voyage-context-4.json | 15 | `v3c[voyage-context-4]/1024d_binary_rescore` | 0.1873 | [0.1584, 0.2170] | `v3c[voyage-context-4]/1024d_binary_rescore` | 0.1932 | [0.1523, 0.2377] | yes | 80% | 0.1851 |
| compression config in v3c_reasoning_voyage-context-4_hybrid_minicoil-v1.json | 15 | `v3c[voyage-context-4+minicoil-v1]/1024d_float32` | 0.2630 | [0.2280, 0.2995] | `v3c[voyage-context-4+minicoil-v1]/1024d_float32` | 0.2686 | [0.2194, 0.3200] | yes | 48% | 0.2536 |
| rerank depth in v4a_reasoning.json | 2 | `v4a[rerank-3 over splade-pp]/rerank@50` | 0.4203 | [0.3852, 0.4558] | `v4a[rerank-3 over splade-pp]/rerank@50` | 0.4181 | [0.3727, 0.4645] | yes | 100% | 0.4209 |
| rerank depth in v4a_reasoning_rerank-3-lite.json | 2 | `v4a[rerank-3-lite over splade-pp]/rerank@50` | 0.4191 | [0.3839, 0.4537] | `v4a[rerank-3-lite over splade-pp]/rerank@50` | 0.4203 | [0.3709, 0.4701] | yes | 100% | 0.4195 |
| sparse encoder x fusion across v3a/v3b records | 6 | `v3b[minicoil-v1]/rrf` | 0.2630 | [0.2280, 0.2995] | `v3b[minicoil-v1]/rrf` | 0.2686 | [0.2194, 0.3200] | yes | 98% | 0.2607 |
| reranker x depth across v4 records | 4 | `v4a[rerank-3 over splade-pp]/rerank@50` | 0.4203 | [0.3852, 0.4558] | `v4a[rerank-3 over splade-pp]/rerank@50` | 0.4181 | [0.3727, 0.4645] | yes | 51% | 0.4166 |
| best non-reranked pipeline | 53 | `v3b[minicoil-v1]/rrf` | 0.2630 | [0.2280, 0.2995] | `v3b[minicoil-v1]/rrf` | 0.2686 | [0.2194, 0.3200] | yes | 48% | 0.2532 |
| best overall pipeline | 57 | `v4a[rerank-3 over splade-pp]/rerank@50` | 0.4203 | [0.3852, 0.4558] | `v4a[rerank-3 over splade-pp]/rerank@50` | 0.4181 | [0.3727, 0.4645] | yes | 51% | 0.4166 |

