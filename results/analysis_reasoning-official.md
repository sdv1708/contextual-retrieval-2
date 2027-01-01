# Offline analysis: slice `reasoning-official`

- Records found (17): `v0_reasoning-official.json`, `v1_reasoning-official.json`, `v2_reasoning-official.json`, `v3a_reasoning-official.json`, `v3a_reasoning-official_bm25-bright-params.json`, `v3a_reasoning-official_dense-v0.json`, `v3b_reasoning-official.json`, `v3b_reasoning-official_minicoil-v1.json`, `v3c_reasoning-official.json`, `v3c_reasoning-official_hybrid_minicoil-v1.json`, `v3c_reasoning-official_voyage-context-4.json`, `v3c_reasoning-official_voyage-context-4_hybrid_minicoil-v1.json`, `v4a_reasoning-official.json`, `v4a_reasoning-official_rerank-3-lite.json`, `v4a_reasoning-official_rerank-3_bm25s.json`, `v4a_reasoning-official_rerank-3_minicoil-v1.json`, `v4a_reasoning-official_rerank-3_splade-pp_dense-v0.json`
- Stages found: v0, v1, v2, v3a, v3b, v3c, v4a; not yet present: none
- Queries: 112 (dev 56 / test 56, split = SHA-256 rank of query_id, split seed 0); relevance unit: chunk
- Uncertainty: 10,000 bootstrap resamples over queries, 95% percentile intervals, seed 42; p-values from a two-sided paired sign-flip test (10,000 draws); `p (Holm)` adjusts across every pair listed below.

## 1. Label concentration

- 43 unique gold units across 112 queries (2219 query-unit labels).
- Gold units per query: mean 19.8, median 21, min 1, max 28.
- The 10 most frequent gold units account for 45.4% of all labels.

Query-independent popularity prior (same 10 units returned for every query):

| frequencies from | scored on | n | nDCG@10 | 95% CI | Recall@10 |
|---|---|---|---|---|---|
| all | all | 112 | 0.9384 | [0.9112, 0.9628] | 0.4805 |
| dev | test | 56 | 0.9528 | [0.9214, 0.9780] | 0.4797 |

Best pipeline chosen on dev (`v4a[rerank-3 over splade-pp]/rerank@100`) vs the dev-fitted prior, on the 56 test queries: 0.2977 vs 0.9528, difference -0.6551 [-0.7038, -0.6020], p=<0.001.

## 2. Systems

| system | n | nDCG@10 | 95% CI | Recall@10 | MRR@10 | Recall@1 | file |
|---|---|---|---|---|---|---|---|
| `v0` (headline) | 112 | 0.0086 | [0.0031, 0.0159] | 0.0078 | 0.0157 | 0.0000 | v0_reasoning-official.json |
| `v1` (headline) | 112 | 0.0139 | [0.0043, 0.0255] | 0.0109 | 0.0275 | 0.0004 | v1_reasoning-official.json |
| `v2` (headline) | 112 | 0.0313 | [0.0177, 0.0474] | 0.0202 | 0.0644 | 0.0018 | v2_reasoning-official.json |
| `v3a/dense~v3a_reasoning-official` | 112 | 0.0313 | [0.0177, 0.0474] | 0.0202 | 0.0644 | 0.0018 | v3a_reasoning-official.json |
| `v3a/bm25s~v3a_reasoning-official` | 112 | 0.0209 | [0.0119, 0.0312] | 0.0136 | 0.0532 | 0.0012 | v3a_reasoning-official.json |
| `v3a/rrf~v3a_reasoning-official` (headline) | 112 | 0.0344 | [0.0212, 0.0491] | 0.0230 | 0.0731 | 0.0020 | v3a_reasoning-official.json |
| `v3a/linear~v3a_reasoning-official` | 112 | 0.0338 | [0.0195, 0.0504] | 0.0220 | 0.0693 | 0.0031 | v3a_reasoning-official.json |
| `v3a/dense~bm25-bright-params` | 112 | 0.0313 | [0.0177, 0.0474] | 0.0202 | 0.0644 | 0.0018 | v3a_reasoning-official_bm25-bright-params.json |
| `v3a/bm25s~bm25-bright-params` | 112 | 0.1212 | [0.0979, 0.1459] | 0.0636 | 0.2589 | 0.0062 | v3a_reasoning-official_bm25-bright-params.json |
| `v3a/rrf~bm25-bright-params` (headline) | 112 | 0.1083 | [0.0852, 0.1328] | 0.0549 | 0.2666 | 0.0093 | v3a_reasoning-official_bm25-bright-params.json |
| `v3a/linear~bm25-bright-params` | 112 | 0.0398 | [0.0243, 0.0584] | 0.0270 | 0.0751 | 0.0031 | v3a_reasoning-official_bm25-bright-params.json |
| `v3a[dense-v0]/dense` | 112 | 0.0086 | [0.0031, 0.0159] | 0.0078 | 0.0157 | 0.0000 | v3a_reasoning-official_dense-v0.json |
| `v3a[dense-v0]/bm25s` | 112 | 0.0209 | [0.0119, 0.0312] | 0.0136 | 0.0532 | 0.0012 | v3a_reasoning-official_dense-v0.json |
| `v3a[dense-v0]/rrf` (headline) | 112 | 0.0198 | [0.0107, 0.0302] | 0.0132 | 0.0490 | 0.0008 | v3a_reasoning-official_dense-v0.json |
| `v3a[dense-v0]/linear` | 112 | 0.0089 | [0.0037, 0.0151] | 0.0075 | 0.0188 | 0.0000 | v3a_reasoning-official_dense-v0.json |
| `v3b[splade-pp]/dense` | 112 | 0.0313 | [0.0177, 0.0474] | 0.0202 | 0.0644 | 0.0018 | v3b_reasoning-official.json |
| `v3b[splade-pp]/bm25s` | 112 | 0.0209 | [0.0119, 0.0312] | 0.0136 | 0.0532 | 0.0012 | v3b_reasoning-official.json |
| `v3b[splade-pp]/bm25s_rrf` | 112 | 0.0344 | [0.0212, 0.0491] | 0.0230 | 0.0731 | 0.0020 | v3b_reasoning-official.json |
| `v3b[splade-pp]/bm25s_linear` | 112 | 0.0338 | [0.0195, 0.0504] | 0.0220 | 0.0693 | 0.0031 | v3b_reasoning-official.json |
| `v3b[splade-pp]/learned_sparse` | 112 | 0.1392 | [0.1154, 0.1659] | 0.0680 | 0.3924 | 0.0243 | v3b_reasoning-official.json |
| `v3b[splade-pp]/rrf` (headline) | 112 | 0.1276 | [0.1030, 0.1547] | 0.0658 | 0.3173 | 0.0159 | v3b_reasoning-official.json |
| `v3b[splade-pp]/linear` | 112 | 0.0495 | [0.0332, 0.0678] | 0.0416 | 0.0863 | 0.0013 | v3b_reasoning-official.json |
| `v3b[minicoil-v1]/dense` | 112 | 0.0313 | [0.0177, 0.0474] | 0.0202 | 0.0644 | 0.0018 | v3b_reasoning-official_minicoil-v1.json |
| `v3b[minicoil-v1]/bm25s` | 112 | 0.0209 | [0.0119, 0.0312] | 0.0136 | 0.0532 | 0.0012 | v3b_reasoning-official_minicoil-v1.json |
| `v3b[minicoil-v1]/bm25s_rrf` | 112 | 0.0344 | [0.0212, 0.0491] | 0.0230 | 0.0731 | 0.0020 | v3b_reasoning-official_minicoil-v1.json |
| `v3b[minicoil-v1]/bm25s_linear` | 112 | 0.0338 | [0.0195, 0.0504] | 0.0220 | 0.0693 | 0.0031 | v3b_reasoning-official_minicoil-v1.json |
| `v3b[minicoil-v1]/learned_sparse` | 112 | 0.1399 | [0.1152, 0.1646] | 0.0570 | 0.3622 | 0.0096 | v3b_reasoning-official_minicoil-v1.json |
| `v3b[minicoil-v1]/rrf` (headline) | 112 | 0.1112 | [0.0901, 0.1338] | 0.0552 | 0.2613 | 0.0054 | v3b_reasoning-official_minicoil-v1.json |
| `v3b[minicoil-v1]/linear` | 112 | 0.0480 | [0.0325, 0.0651] | 0.0306 | 0.0853 | 0.0018 | v3b_reasoning-official_minicoil-v1.json |
| `v3c[voyage-context-4]/2048d_float32` (headline) | 112 | 0.0292 | [0.0147, 0.0468] | 0.0185 | 0.0644 | 0.0026 | v3c_reasoning-official.json |
| `v3c[voyage-context-4]/2048d_int8_raw` | 112 | 0.0301 | [0.0154, 0.0479] | 0.0185 | 0.0694 | 0.0030 | v3c_reasoning-official.json |
| `v3c[voyage-context-4]/2048d_int8_rescore` | 112 | 0.0292 | [0.0147, 0.0468] | 0.0185 | 0.0644 | 0.0026 | v3c_reasoning-official.json |
| `v3c[voyage-context-4]/2048d_binary_raw` | 112 | 0.0242 | [0.0107, 0.0411] | 0.0147 | 0.0434 | 0.0016 | v3c_reasoning-official.json |
| `v3c[voyage-context-4]/2048d_binary_rescore` | 112 | 0.0297 | [0.0150, 0.0476] | 0.0185 | 0.0638 | 0.0026 | v3c_reasoning-official.json |
| `v3c[voyage-context-4]/1024d_float32~v3c_reasoning-official` | 112 | 0.0299 | [0.0171, 0.0448] | 0.0203 | 0.0550 | 0.0004 | v3c_reasoning-official.json |
| `v3c[voyage-context-4]/1024d_int8_raw~v3c_reasoning-official` | 112 | 0.0332 | [0.0188, 0.0502] | 0.0215 | 0.0690 | 0.0019 | v3c_reasoning-official.json |
| `v3c[voyage-context-4]/1024d_int8_rescore~v3c_reasoning-official` | 112 | 0.0299 | [0.0171, 0.0448] | 0.0203 | 0.0550 | 0.0004 | v3c_reasoning-official.json |
| `v3c[voyage-context-4]/1024d_binary_raw~v3c_reasoning-official` | 112 | 0.0259 | [0.0127, 0.0418] | 0.0143 | 0.0558 | 0.0016 | v3c_reasoning-official.json |
| `v3c[voyage-context-4]/1024d_binary_rescore~v3c_reasoning-official` | 112 | 0.0306 | [0.0175, 0.0457] | 0.0202 | 0.0602 | 0.0009 | v3c_reasoning-official.json |
| `v3c[voyage-context-4]/512d_float32~v3c_reasoning-official` | 112 | 0.0130 | [0.0050, 0.0232] | 0.0095 | 0.0263 | 0.0004 | v3c_reasoning-official.json |
| `v3c[voyage-context-4]/512d_int8_raw~v3c_reasoning-official` | 112 | 0.0126 | [0.0043, 0.0235] | 0.0091 | 0.0251 | 0.0004 | v3c_reasoning-official.json |
| `v3c[voyage-context-4]/512d_int8_rescore~v3c_reasoning-official` | 112 | 0.0130 | [0.0050, 0.0232] | 0.0095 | 0.0263 | 0.0004 | v3c_reasoning-official.json |
| `v3c[voyage-context-4]/512d_binary_raw~v3c_reasoning-official` | 112 | 0.0081 | [0.0032, 0.0136] | 0.0055 | 0.0218 | 0.0000 | v3c_reasoning-official.json |
| `v3c[voyage-context-4]/512d_binary_rescore~v3c_reasoning-official` | 112 | 0.0118 | [0.0041, 0.0219] | 0.0071 | 0.0275 | 0.0004 | v3c_reasoning-official.json |
| `v3c[voyage-context-4]/256d_float32~v3c_reasoning-official` | 112 | 0.0118 | [0.0035, 0.0231] | 0.0061 | 0.0214 | 0.0004 | v3c_reasoning-official.json |
| `v3c[voyage-context-4]/256d_int8_raw~v3c_reasoning-official` | 112 | 0.0132 | [0.0044, 0.0251] | 0.0070 | 0.0230 | 0.0004 | v3c_reasoning-official.json |
| `v3c[voyage-context-4]/256d_int8_rescore~v3c_reasoning-official` | 112 | 0.0118 | [0.0035, 0.0231] | 0.0061 | 0.0214 | 0.0004 | v3c_reasoning-official.json |
| `v3c[voyage-context-4]/256d_binary_raw~v3c_reasoning-official` | 112 | 0.0064 | [0.0016, 0.0129] | 0.0034 | 0.0188 | 0.0013 | v3c_reasoning-official.json |
| `v3c[voyage-context-4]/256d_binary_rescore~v3c_reasoning-official` | 112 | 0.0101 | [0.0032, 0.0199] | 0.0063 | 0.0228 | 0.0004 | v3c_reasoning-official.json |
| `v3c[voyage-context-4+minicoil-v1]/2048d_float32` (headline) | 112 | 0.1021 | [0.0812, 0.1246] | 0.0529 | 0.2306 | 0.0039 | v3c_reasoning-official_hybrid_minicoil-v1.json |
| `v3c[voyage-context-4+minicoil-v1]/2048d_int8_raw` | 112 | 0.1028 | [0.0815, 0.1256] | 0.0533 | 0.2304 | 0.0039 | v3c_reasoning-official_hybrid_minicoil-v1.json |
| `v3c[voyage-context-4+minicoil-v1]/2048d_int8_rescore` | 112 | 0.1021 | [0.0812, 0.1246] | 0.0529 | 0.2306 | 0.0039 | v3c_reasoning-official_hybrid_minicoil-v1.json |
| `v3c[voyage-context-4+minicoil-v1]/2048d_binary_raw` | 112 | 0.0993 | [0.0790, 0.1207] | 0.0493 | 0.2297 | 0.0040 | v3c_reasoning-official_hybrid_minicoil-v1.json |
| `v3c[voyage-context-4+minicoil-v1]/2048d_binary_rescore` | 112 | 0.1037 | [0.0816, 0.1273] | 0.0519 | 0.2405 | 0.0056 | v3c_reasoning-official_hybrid_minicoil-v1.json |
| `v3c[voyage-context-4+minicoil-v1]/1024d_float32~hybrid_minicoil-v1` | 112 | 0.1094 | [0.0889, 0.1314] | 0.0547 | 0.2553 | 0.0051 | v3c_reasoning-official_hybrid_minicoil-v1.json |
| `v3c[voyage-context-4+minicoil-v1]/1024d_int8_raw~hybrid_minicoil-v1` | 112 | 0.1087 | [0.0878, 0.1315] | 0.0565 | 0.2418 | 0.0041 | v3c_reasoning-official_hybrid_minicoil-v1.json |
| `v3c[voyage-context-4+minicoil-v1]/1024d_int8_rescore~hybrid_minicoil-v1` | 112 | 0.1094 | [0.0889, 0.1314] | 0.0547 | 0.2553 | 0.0051 | v3c_reasoning-official_hybrid_minicoil-v1.json |
| `v3c[voyage-context-4+minicoil-v1]/1024d_binary_raw~hybrid_minicoil-v1` | 112 | 0.0996 | [0.0793, 0.1213] | 0.0487 | 0.2313 | 0.0049 | v3c_reasoning-official_hybrid_minicoil-v1.json |
| `v3c[voyage-context-4+minicoil-v1]/1024d_binary_rescore~hybrid_minicoil-v1` | 112 | 0.1099 | [0.0895, 0.1317] | 0.0532 | 0.2669 | 0.0064 | v3c_reasoning-official_hybrid_minicoil-v1.json |
| `v3c[voyage-context-4+minicoil-v1]/512d_float32~hybrid_minicoil-v1` | 112 | 0.0922 | [0.0738, 0.1117] | 0.0442 | 0.2282 | 0.0048 | v3c_reasoning-official_hybrid_minicoil-v1.json |
| `v3c[voyage-context-4+minicoil-v1]/512d_int8_raw~hybrid_minicoil-v1` | 112 | 0.0913 | [0.0731, 0.1109] | 0.0443 | 0.2248 | 0.0048 | v3c_reasoning-official_hybrid_minicoil-v1.json |
| `v3c[voyage-context-4+minicoil-v1]/512d_int8_rescore~hybrid_minicoil-v1` | 112 | 0.0922 | [0.0738, 0.1117] | 0.0442 | 0.2282 | 0.0048 | v3c_reasoning-official_hybrid_minicoil-v1.json |
| `v3c[voyage-context-4+minicoil-v1]/512d_binary_raw~hybrid_minicoil-v1` | 112 | 0.0939 | [0.0755, 0.1129] | 0.0447 | 0.2468 | 0.0063 | v3c_reasoning-official_hybrid_minicoil-v1.json |
| `v3c[voyage-context-4+minicoil-v1]/512d_binary_rescore~hybrid_minicoil-v1` | 112 | 0.0906 | [0.0724, 0.1088] | 0.0454 | 0.2204 | 0.0045 | v3c_reasoning-official_hybrid_minicoil-v1.json |
| `v3c[voyage-context-4+minicoil-v1]/256d_float32~hybrid_minicoil-v1` | 112 | 0.0949 | [0.0754, 0.1152] | 0.0423 | 0.2461 | 0.0061 | v3c_reasoning-official_hybrid_minicoil-v1.json |
| `v3c[voyage-context-4+minicoil-v1]/256d_int8_raw~hybrid_minicoil-v1` | 112 | 0.0937 | [0.0744, 0.1140] | 0.0428 | 0.2372 | 0.0058 | v3c_reasoning-official_hybrid_minicoil-v1.json |
| `v3c[voyage-context-4+minicoil-v1]/256d_int8_rescore~hybrid_minicoil-v1` | 112 | 0.0949 | [0.0754, 0.1152] | 0.0423 | 0.2461 | 0.0061 | v3c_reasoning-official_hybrid_minicoil-v1.json |
| `v3c[voyage-context-4+minicoil-v1]/256d_binary_raw~hybrid_minicoil-v1` | 112 | 0.0976 | [0.0772, 0.1186] | 0.0423 | 0.2748 | 0.0083 | v3c_reasoning-official_hybrid_minicoil-v1.json |
| `v3c[voyage-context-4+minicoil-v1]/256d_binary_rescore~hybrid_minicoil-v1` | 112 | 0.0935 | [0.0731, 0.1144] | 0.0402 | 0.2552 | 0.0077 | v3c_reasoning-official_hybrid_minicoil-v1.json |
| `v3c[voyage-context-4]/1024d_float32~voyage-context-4` (headline) | 112 | 0.0313 | [0.0177, 0.0474] | 0.0202 | 0.0644 | 0.0018 | v3c_reasoning-official_voyage-context-4.json |
| `v3c[voyage-context-4]/1024d_int8_raw~voyage-context-4` | 112 | 0.0332 | [0.0192, 0.0495] | 0.0214 | 0.0658 | 0.0014 | v3c_reasoning-official_voyage-context-4.json |
| `v3c[voyage-context-4]/1024d_int8_rescore~voyage-context-4` | 112 | 0.0313 | [0.0177, 0.0474] | 0.0202 | 0.0644 | 0.0018 | v3c_reasoning-official_voyage-context-4.json |
| `v3c[voyage-context-4]/1024d_binary_raw~voyage-context-4` | 112 | 0.0291 | [0.0153, 0.0450] | 0.0160 | 0.0667 | 0.0026 | v3c_reasoning-official_voyage-context-4.json |
| `v3c[voyage-context-4]/1024d_binary_rescore~voyage-context-4` | 112 | 0.0302 | [0.0172, 0.0454] | 0.0197 | 0.0596 | 0.0009 | v3c_reasoning-official_voyage-context-4.json |
| `v3c[voyage-context-4]/512d_float32~voyage-context-4` | 112 | 0.0120 | [0.0044, 0.0220] | 0.0083 | 0.0243 | 0.0004 | v3c_reasoning-official_voyage-context-4.json |
| `v3c[voyage-context-4]/512d_int8_raw~voyage-context-4` | 112 | 0.0118 | [0.0039, 0.0226] | 0.0088 | 0.0239 | 0.0004 | v3c_reasoning-official_voyage-context-4.json |
| `v3c[voyage-context-4]/512d_int8_rescore~voyage-context-4` | 112 | 0.0120 | [0.0044, 0.0220] | 0.0083 | 0.0243 | 0.0004 | v3c_reasoning-official_voyage-context-4.json |
| `v3c[voyage-context-4]/512d_binary_raw~voyage-context-4` | 112 | 0.0120 | [0.0052, 0.0197] | 0.0062 | 0.0395 | 0.0010 | v3c_reasoning-official_voyage-context-4.json |
| `v3c[voyage-context-4]/512d_binary_rescore~voyage-context-4` | 112 | 0.0125 | [0.0047, 0.0224] | 0.0076 | 0.0295 | 0.0004 | v3c_reasoning-official_voyage-context-4.json |
| `v3c[voyage-context-4]/256d_float32~voyage-context-4` | 112 | 0.0137 | [0.0048, 0.0254] | 0.0074 | 0.0235 | 0.0004 | v3c_reasoning-official_voyage-context-4.json |
| `v3c[voyage-context-4]/256d_int8_raw~voyage-context-4` | 112 | 0.0134 | [0.0043, 0.0252] | 0.0070 | 0.0225 | 0.0004 | v3c_reasoning-official_voyage-context-4.json |
| `v3c[voyage-context-4]/256d_int8_rescore~voyage-context-4` | 112 | 0.0137 | [0.0048, 0.0254] | 0.0074 | 0.0235 | 0.0004 | v3c_reasoning-official_voyage-context-4.json |
| `v3c[voyage-context-4]/256d_binary_raw~voyage-context-4` | 112 | 0.0047 | [0.0010, 0.0094] | 0.0030 | 0.0123 | 0.0000 | v3c_reasoning-official_voyage-context-4.json |
| `v3c[voyage-context-4]/256d_binary_rescore~voyage-context-4` | 112 | 0.0086 | [0.0021, 0.0181] | 0.0036 | 0.0214 | 0.0004 | v3c_reasoning-official_voyage-context-4.json |
| `v3c[voyage-context-4+minicoil-v1]/1024d_float32~voyage-context-4_hybrid_minicoil-v1` (headline) | 112 | 0.1112 | [0.0901, 0.1338] | 0.0552 | 0.2613 | 0.0054 | v3c_reasoning-official_voyage-context-4_hybrid_minicoil-v1.json |
| `v3c[voyage-context-4+minicoil-v1]/1024d_int8_raw~voyage-context-4_hybrid_minicoil-v1` | 112 | 0.1126 | [0.0914, 0.1355] | 0.0579 | 0.2562 | 0.0050 | v3c_reasoning-official_voyage-context-4_hybrid_minicoil-v1.json |
| `v3c[voyage-context-4+minicoil-v1]/1024d_int8_rescore~voyage-context-4_hybrid_minicoil-v1` | 112 | 0.1112 | [0.0901, 0.1338] | 0.0552 | 0.2613 | 0.0054 | v3c_reasoning-official_voyage-context-4_hybrid_minicoil-v1.json |
| `v3c[voyage-context-4+minicoil-v1]/1024d_binary_raw~voyage-context-4_hybrid_minicoil-v1` | 112 | 0.0989 | [0.0788, 0.1205] | 0.0488 | 0.2229 | 0.0037 | v3c_reasoning-official_voyage-context-4_hybrid_minicoil-v1.json |
| `v3c[voyage-context-4+minicoil-v1]/1024d_binary_rescore~voyage-context-4_hybrid_minicoil-v1` | 112 | 0.1143 | [0.0931, 0.1370] | 0.0565 | 0.2646 | 0.0062 | v3c_reasoning-official_voyage-context-4_hybrid_minicoil-v1.json |
| `v3c[voyage-context-4+minicoil-v1]/512d_float32~voyage-context-4_hybrid_minicoil-v1` | 112 | 0.0926 | [0.0736, 0.1129] | 0.0435 | 0.2336 | 0.0052 | v3c_reasoning-official_voyage-context-4_hybrid_minicoil-v1.json |
| `v3c[voyage-context-4+minicoil-v1]/512d_int8_raw~voyage-context-4_hybrid_minicoil-v1` | 112 | 0.0911 | [0.0729, 0.1100] | 0.0440 | 0.2235 | 0.0044 | v3c_reasoning-official_voyage-context-4_hybrid_minicoil-v1.json |
| `v3c[voyage-context-4+minicoil-v1]/512d_int8_rescore~voyage-context-4_hybrid_minicoil-v1` | 112 | 0.0926 | [0.0736, 0.1129] | 0.0435 | 0.2336 | 0.0052 | v3c_reasoning-official_voyage-context-4_hybrid_minicoil-v1.json |
| `v3c[voyage-context-4+minicoil-v1]/512d_binary_raw~voyage-context-4_hybrid_minicoil-v1` | 112 | 0.0912 | [0.0732, 0.1093] | 0.0436 | 0.2300 | 0.0054 | v3c_reasoning-official_voyage-context-4_hybrid_minicoil-v1.json |
| `v3c[voyage-context-4+minicoil-v1]/512d_binary_rescore~voyage-context-4_hybrid_minicoil-v1` | 112 | 0.0927 | [0.0727, 0.1133] | 0.0442 | 0.2233 | 0.0049 | v3c_reasoning-official_voyage-context-4_hybrid_minicoil-v1.json |
| `v3c[voyage-context-4+minicoil-v1]/256d_float32~voyage-context-4_hybrid_minicoil-v1` | 112 | 0.0965 | [0.0763, 0.1172] | 0.0423 | 0.2563 | 0.0068 | v3c_reasoning-official_voyage-context-4_hybrid_minicoil-v1.json |
| `v3c[voyage-context-4+minicoil-v1]/256d_int8_raw~voyage-context-4_hybrid_minicoil-v1` | 112 | 0.0961 | [0.0764, 0.1165] | 0.0432 | 0.2484 | 0.0065 | v3c_reasoning-official_voyage-context-4_hybrid_minicoil-v1.json |
| `v3c[voyage-context-4+minicoil-v1]/256d_int8_rescore~voyage-context-4_hybrid_minicoil-v1` | 112 | 0.0965 | [0.0763, 0.1172] | 0.0423 | 0.2563 | 0.0068 | v3c_reasoning-official_voyage-context-4_hybrid_minicoil-v1.json |
| `v3c[voyage-context-4+minicoil-v1]/256d_binary_raw~voyage-context-4_hybrid_minicoil-v1` | 112 | 0.0995 | [0.0787, 0.1209] | 0.0424 | 0.2811 | 0.0091 | v3c_reasoning-official_voyage-context-4_hybrid_minicoil-v1.json |
| `v3c[voyage-context-4+minicoil-v1]/256d_binary_rescore~voyage-context-4_hybrid_minicoil-v1` | 112 | 0.0960 | [0.0761, 0.1167] | 0.0412 | 0.2651 | 0.0076 | v3c_reasoning-official_voyage-context-4_hybrid_minicoil-v1.json |
| `v4a[rerank-3 over splade-pp]/hybrid_baseline` | 112 | 0.1390 | [0.1126, 0.1668] | 0.0742 | 0.3138 | 0.0076 | v4a_reasoning-official.json |
| `v4a[rerank-3 over splade-pp]/rerank@20` | 112 | 0.2368 | [0.2077, 0.2662] | 0.0960 | 0.6917 | 0.0361 | v4a_reasoning-official.json |
| `v4a[rerank-3 over splade-pp]/rerank@50` | 112 | 0.2795 | [0.2486, 0.3103] | 0.1218 | 0.7521 | 0.0423 | v4a_reasoning-official.json |
| `v4a[rerank-3 over splade-pp]/rerank@100` (headline) | 112 | 0.2970 | [0.2706, 0.3235] | 0.1344 | 0.8108 | 0.0456 | v4a_reasoning-official.json |
| `v4a[rerank-3-lite over splade-pp]/hybrid_baseline` | 112 | 0.1390 | [0.1126, 0.1668] | 0.0742 | 0.3138 | 0.0076 | v4a_reasoning-official_rerank-3-lite.json |
| `v4a[rerank-3-lite over splade-pp]/rerank@20` | 112 | 0.2344 | [0.2041, 0.2658] | 0.0944 | 0.6972 | 0.0451 | v4a_reasoning-official_rerank-3-lite.json |
| `v4a[rerank-3-lite over splade-pp]/rerank@50` | 112 | 0.2619 | [0.2325, 0.2926] | 0.1077 | 0.7643 | 0.0495 | v4a_reasoning-official_rerank-3-lite.json |
| `v4a[rerank-3-lite over splade-pp]/rerank@100` (headline) | 112 | 0.2804 | [0.2552, 0.3068] | 0.1180 | 0.8385 | 0.0532 | v4a_reasoning-official_rerank-3-lite.json |
| `v4a[rerank-3 over bm25s]/hybrid_baseline` | 112 | 0.0468 | [0.0298, 0.0660] | 0.0276 | 0.1158 | 0.0036 | v4a_reasoning-official_rerank-3_bm25s.json |
| `v4a[rerank-3 over bm25s]/rerank@20` | 112 | 0.0872 | [0.0622, 0.1145] | 0.0435 | 0.2226 | 0.0098 | v4a_reasoning-official_rerank-3_bm25s.json |
| `v4a[rerank-3 over bm25s]/rerank@50` | 112 | 0.1171 | [0.0888, 0.1476] | 0.0557 | 0.2944 | 0.0136 | v4a_reasoning-official_rerank-3_bm25s.json |
| `v4a[rerank-3 over bm25s]/rerank@100` (headline) | 112 | 0.1519 | [0.1201, 0.1863] | 0.0753 | 0.3570 | 0.0174 | v4a_reasoning-official_rerank-3_bm25s.json |
| `v4a[rerank-3 over minicoil-v1]/hybrid_baseline` | 112 | 0.1128 | [0.0899, 0.1379] | 0.0591 | 0.2191 | 0.0043 | v4a_reasoning-official_rerank-3_minicoil-v1.json |
| `v4a[rerank-3 over minicoil-v1]/rerank@20` | 112 | 0.1755 | [0.1462, 0.2067] | 0.0827 | 0.3942 | 0.0166 | v4a_reasoning-official_rerank-3_minicoil-v1.json |
| `v4a[rerank-3 over minicoil-v1]/rerank@50` | 112 | 0.2100 | [0.1759, 0.2452] | 0.0976 | 0.4934 | 0.0250 | v4a_reasoning-official_rerank-3_minicoil-v1.json |
| `v4a[rerank-3 over minicoil-v1]/rerank@100` (headline) | 112 | 0.2377 | [0.2057, 0.2701] | 0.1111 | 0.5543 | 0.0277 | v4a_reasoning-official_rerank-3_minicoil-v1.json |
| `v4a[rerank-3 over splade-pp, dense-v0]/hybrid_baseline` | 112 | 0.1008 | [0.0814, 0.1212] | 0.0506 | 0.3085 | 0.0107 | v4a_reasoning-official_rerank-3_splade-pp_dense-v0.json |
| `v4a[rerank-3 over splade-pp, dense-v0]/rerank@20` | 112 | 0.1901 | [0.1633, 0.2179] | 0.0762 | 0.6229 | 0.0352 | v4a_reasoning-official_rerank-3_splade-pp_dense-v0.json |
| `v4a[rerank-3 over splade-pp, dense-v0]/rerank@50` | 112 | 0.2167 | [0.1897, 0.2444] | 0.0903 | 0.6740 | 0.0378 | v4a_reasoning-official_rerank-3_splade-pp_dense-v0.json |
| `v4a[rerank-3 over splade-pp, dense-v0]/rerank@100` (headline) | 112 | 0.2461 | [0.2228, 0.2696] | 0.1092 | 0.7452 | 0.0402 | v4a_reasoning-official_rerank-3_splade-pp_dense-v0.json |

## 3. Paired comparisons (nDCG@10, A minus B)

| A | B | why | n | A | B | diff | 95% CI | p | p (Holm) | CI excl. 0 |
|---|---|---|---|---|---|---|---|---|---|---|
| `v1` | `v0` | vs V0 | 112 | 0.0139 | 0.0086 | +0.0053 | [-0.0014, +0.0131] | 0.162 | 1.000 | no |
| `v2` | `v0` | vs V0 | 112 | 0.0313 | 0.0086 | +0.0227 | [+0.0108, +0.0368] | <0.001 | 0.034 | yes |
| `v3a/dense~v3a_reasoning-official` | `v0` | vs V0 | 112 | 0.0313 | 0.0086 | +0.0227 | [+0.0108, +0.0368] | <0.001 | 0.034 | yes |
| `v3a/bm25s~v3a_reasoning-official` | `v0` | vs V0 | 112 | 0.0209 | 0.0086 | +0.0123 | [+0.0010, +0.0238] | 0.038 | 1.000 | yes |
| `v3a/rrf~v3a_reasoning-official` | `v0` | vs V0 | 112 | 0.0344 | 0.0086 | +0.0257 | [+0.0139, +0.0392] | <0.001 | 0.020 | yes |
| `v3a/linear~v3a_reasoning-official` | `v0` | vs V0 | 112 | 0.0338 | 0.0086 | +0.0252 | [+0.0127, +0.0401] | <0.001 | 0.020 | yes |
| `v3a/dense~bm25-bright-params` | `v0` | vs V0 | 112 | 0.0313 | 0.0086 | +0.0227 | [+0.0108, +0.0368] | <0.001 | 0.034 | yes |
| `v3a/bm25s~bm25-bright-params` | `v0` | vs V0 | 112 | 0.1212 | 0.0086 | +0.1126 | [+0.0880, +0.1384] | <0.001 | 0.020 | yes |
| `v3a/rrf~bm25-bright-params` | `v0` | vs V0 | 112 | 0.1083 | 0.0086 | +0.0997 | [+0.0767, +0.1244] | <0.001 | 0.020 | yes |
| `v3a/linear~bm25-bright-params` | `v0` | vs V0 | 112 | 0.0398 | 0.0086 | +0.0311 | [+0.0170, +0.0483] | <0.001 | 0.020 | yes |
| `v3a[dense-v0]/dense` | `v0` | vs V0 | 112 | 0.0086 | 0.0086 | +0.0000 | [+0.0000, +0.0000] | 1.000 | 1.000 | no |
| `v3a[dense-v0]/bm25s` | `v0` | vs V0 | 112 | 0.0209 | 0.0086 | +0.0123 | [+0.0010, +0.0238] | 0.038 | 1.000 | yes |
| `v3a[dense-v0]/rrf` | `v0` | vs V0 | 112 | 0.0198 | 0.0086 | +0.0112 | [+0.0020, +0.0204] | 0.016 | 0.636 | yes |
| `v3a[dense-v0]/linear` | `v0` | vs V0 | 112 | 0.0089 | 0.0086 | +0.0002 | [-0.0030, +0.0033] | 0.929 | 1.000 | no |
| `v3b[splade-pp]/dense` | `v0` | vs V0 | 112 | 0.0313 | 0.0086 | +0.0227 | [+0.0108, +0.0368] | <0.001 | 0.034 | yes |
| `v3b[splade-pp]/bm25s` | `v0` | vs V0 | 112 | 0.0209 | 0.0086 | +0.0123 | [+0.0010, +0.0238] | 0.038 | 1.000 | yes |
| `v3b[splade-pp]/bm25s_rrf` | `v0` | vs V0 | 112 | 0.0344 | 0.0086 | +0.0257 | [+0.0139, +0.0392] | <0.001 | 0.020 | yes |
| `v3b[splade-pp]/bm25s_linear` | `v0` | vs V0 | 112 | 0.0338 | 0.0086 | +0.0252 | [+0.0127, +0.0401] | <0.001 | 0.020 | yes |
| `v3b[splade-pp]/learned_sparse` | `v0` | vs V0 | 112 | 0.1392 | 0.0086 | +0.1306 | [+0.1057, +0.1579] | <0.001 | 0.020 | yes |
| `v3b[splade-pp]/rrf` | `v0` | vs V0 | 112 | 0.1276 | 0.0086 | +0.1190 | [+0.0949, +0.1459] | <0.001 | 0.020 | yes |
| `v3b[splade-pp]/linear` | `v0` | vs V0 | 112 | 0.0495 | 0.0086 | +0.0409 | [+0.0260, +0.0577] | <0.001 | 0.020 | yes |
| `v3b[minicoil-v1]/dense` | `v0` | vs V0 | 112 | 0.0313 | 0.0086 | +0.0227 | [+0.0108, +0.0368] | <0.001 | 0.034 | yes |
| `v3b[minicoil-v1]/bm25s` | `v0` | vs V0 | 112 | 0.0209 | 0.0086 | +0.0123 | [+0.0010, +0.0238] | 0.038 | 1.000 | yes |
| `v3b[minicoil-v1]/bm25s_rrf` | `v0` | vs V0 | 112 | 0.0344 | 0.0086 | +0.0257 | [+0.0139, +0.0392] | <0.001 | 0.020 | yes |
| `v3b[minicoil-v1]/bm25s_linear` | `v0` | vs V0 | 112 | 0.0338 | 0.0086 | +0.0252 | [+0.0127, +0.0401] | <0.001 | 0.020 | yes |
| `v3b[minicoil-v1]/learned_sparse` | `v0` | vs V0 | 112 | 0.1399 | 0.0086 | +0.1312 | [+0.1046, +0.1576] | <0.001 | 0.020 | yes |
| `v3b[minicoil-v1]/rrf` | `v0` | vs V0 | 112 | 0.1112 | 0.0086 | +0.1026 | [+0.0812, +0.1256] | <0.001 | 0.020 | yes |
| `v3b[minicoil-v1]/linear` | `v0` | vs V0 | 112 | 0.0480 | 0.0086 | +0.0394 | [+0.0254, +0.0555] | <0.001 | 0.020 | yes |
| `v3c[voyage-context-4]/2048d_float32` | `v0` | vs V0 | 112 | 0.0292 | 0.0086 | +0.0205 | [+0.0079, +0.0362] | 0.002 | 0.077 | yes |
| `v3c[voyage-context-4]/2048d_int8_raw` | `v0` | vs V0 | 112 | 0.0301 | 0.0086 | +0.0215 | [+0.0084, +0.0375] | 0.001 | 0.069 | yes |
| `v3c[voyage-context-4]/2048d_int8_rescore` | `v0` | vs V0 | 112 | 0.0292 | 0.0086 | +0.0205 | [+0.0079, +0.0362] | 0.002 | 0.077 | yes |
| `v3c[voyage-context-4]/2048d_binary_raw` | `v0` | vs V0 | 112 | 0.0242 | 0.0086 | +0.0155 | [+0.0040, +0.0294] | 0.012 | 0.472 | yes |
| `v3c[voyage-context-4]/2048d_binary_rescore` | `v0` | vs V0 | 112 | 0.0297 | 0.0086 | +0.0211 | [+0.0081, +0.0372] | 0.002 | 0.083 | yes |
| `v3c[voyage-context-4]/1024d_float32~v3c_reasoning-official` | `v0` | vs V0 | 112 | 0.0299 | 0.0086 | +0.0213 | [+0.0104, +0.0337] | <0.001 | 0.029 | yes |
| `v3c[voyage-context-4]/1024d_int8_raw~v3c_reasoning-official` | `v0` | vs V0 | 112 | 0.0332 | 0.0086 | +0.0245 | [+0.0118, +0.0395] | <0.001 | 0.020 | yes |
| `v3c[voyage-context-4]/1024d_int8_rescore~v3c_reasoning-official` | `v0` | vs V0 | 112 | 0.0299 | 0.0086 | +0.0213 | [+0.0104, +0.0337] | <0.001 | 0.029 | yes |
| `v3c[voyage-context-4]/1024d_binary_raw~v3c_reasoning-official` | `v0` | vs V0 | 112 | 0.0259 | 0.0086 | +0.0172 | [+0.0059, +0.0304] | 0.003 | 0.135 | yes |
| `v3c[voyage-context-4]/1024d_binary_rescore~v3c_reasoning-official` | `v0` | vs V0 | 112 | 0.0306 | 0.0086 | +0.0220 | [+0.0107, +0.0347] | <0.001 | 0.020 | yes |
| `v3c[voyage-context-4]/512d_float32~v3c_reasoning-official` | `v0` | vs V0 | 112 | 0.0130 | 0.0086 | +0.0043 | [-0.0020, +0.0115] | 0.207 | 1.000 | no |
| `v3c[voyage-context-4]/512d_int8_raw~v3c_reasoning-official` | `v0` | vs V0 | 112 | 0.0126 | 0.0086 | +0.0039 | [-0.0026, +0.0115] | 0.278 | 1.000 | no |
| `v3c[voyage-context-4]/512d_int8_rescore~v3c_reasoning-official` | `v0` | vs V0 | 112 | 0.0130 | 0.0086 | +0.0043 | [-0.0020, +0.0115] | 0.207 | 1.000 | no |
| `v3c[voyage-context-4]/512d_binary_raw~v3c_reasoning-official` | `v0` | vs V0 | 112 | 0.0081 | 0.0086 | -0.0006 | [-0.0078, +0.0064] | 0.873 | 1.000 | no |
| `v3c[voyage-context-4]/512d_binary_rescore~v3c_reasoning-official` | `v0` | vs V0 | 112 | 0.0118 | 0.0086 | +0.0032 | [-0.0030, +0.0098] | 0.339 | 1.000 | no |
| `v3c[voyage-context-4]/256d_float32~v3c_reasoning-official` | `v0` | vs V0 | 112 | 0.0118 | 0.0086 | +0.0032 | [-0.0042, +0.0116] | 0.463 | 1.000 | no |
| `v3c[voyage-context-4]/256d_int8_raw~v3c_reasoning-official` | `v0` | vs V0 | 112 | 0.0132 | 0.0086 | +0.0046 | [-0.0031, +0.0133] | 0.285 | 1.000 | no |
| `v3c[voyage-context-4]/256d_int8_rescore~v3c_reasoning-official` | `v0` | vs V0 | 112 | 0.0118 | 0.0086 | +0.0032 | [-0.0042, +0.0116] | 0.463 | 1.000 | no |
| `v3c[voyage-context-4]/256d_binary_raw~v3c_reasoning-official` | `v0` | vs V0 | 112 | 0.0064 | 0.0086 | -0.0022 | [-0.0113, +0.0067] | 0.655 | 1.000 | no |
| `v3c[voyage-context-4]/256d_binary_rescore~v3c_reasoning-official` | `v0` | vs V0 | 112 | 0.0101 | 0.0086 | +0.0015 | [-0.0037, +0.0070] | 0.595 | 1.000 | no |
| `v3c[voyage-context-4+minicoil-v1]/2048d_float32` | `v0` | vs V0 | 112 | 0.1021 | 0.0086 | +0.0935 | [+0.0724, +0.1160] | <0.001 | 0.020 | yes |
| `v3c[voyage-context-4+minicoil-v1]/2048d_int8_raw` | `v0` | vs V0 | 112 | 0.1028 | 0.0086 | +0.0942 | [+0.0727, +0.1169] | <0.001 | 0.020 | yes |
| `v3c[voyage-context-4+minicoil-v1]/2048d_int8_rescore` | `v0` | vs V0 | 112 | 0.1021 | 0.0086 | +0.0935 | [+0.0724, +0.1160] | <0.001 | 0.020 | yes |
| `v3c[voyage-context-4+minicoil-v1]/2048d_binary_raw` | `v0` | vs V0 | 112 | 0.0993 | 0.0086 | +0.0906 | [+0.0702, +0.1122] | <0.001 | 0.020 | yes |
| `v3c[voyage-context-4+minicoil-v1]/2048d_binary_rescore` | `v0` | vs V0 | 112 | 0.1037 | 0.0086 | +0.0951 | [+0.0729, +0.1187] | <0.001 | 0.020 | yes |
| `v3c[voyage-context-4+minicoil-v1]/1024d_float32~hybrid_minicoil-v1` | `v0` | vs V0 | 112 | 0.1094 | 0.0086 | +0.1008 | [+0.0796, +0.1236] | <0.001 | 0.020 | yes |
| `v3c[voyage-context-4+minicoil-v1]/1024d_int8_raw~hybrid_minicoil-v1` | `v0` | vs V0 | 112 | 0.1087 | 0.0086 | +0.1000 | [+0.0786, +0.1234] | <0.001 | 0.020 | yes |
| `v3c[voyage-context-4+minicoil-v1]/1024d_int8_rescore~hybrid_minicoil-v1` | `v0` | vs V0 | 112 | 0.1094 | 0.0086 | +0.1008 | [+0.0796, +0.1236] | <0.001 | 0.020 | yes |
| `v3c[voyage-context-4+minicoil-v1]/1024d_binary_raw~hybrid_minicoil-v1` | `v0` | vs V0 | 112 | 0.0996 | 0.0086 | +0.0910 | [+0.0704, +0.1131] | <0.001 | 0.020 | yes |
| `v3c[voyage-context-4+minicoil-v1]/1024d_binary_rescore~hybrid_minicoil-v1` | `v0` | vs V0 | 112 | 0.1099 | 0.0086 | +0.1013 | [+0.0804, +0.1235] | <0.001 | 0.020 | yes |
| `v3c[voyage-context-4+minicoil-v1]/512d_float32~hybrid_minicoil-v1` | `v0` | vs V0 | 112 | 0.0922 | 0.0086 | +0.0836 | [+0.0642, +0.1037] | <0.001 | 0.020 | yes |
| `v3c[voyage-context-4+minicoil-v1]/512d_int8_raw~hybrid_minicoil-v1` | `v0` | vs V0 | 112 | 0.0913 | 0.0086 | +0.0827 | [+0.0636, +0.1027] | <0.001 | 0.020 | yes |
| `v3c[voyage-context-4+minicoil-v1]/512d_int8_rescore~hybrid_minicoil-v1` | `v0` | vs V0 | 112 | 0.0922 | 0.0086 | +0.0836 | [+0.0642, +0.1037] | <0.001 | 0.020 | yes |
| `v3c[voyage-context-4+minicoil-v1]/512d_binary_raw~hybrid_minicoil-v1` | `v0` | vs V0 | 112 | 0.0939 | 0.0086 | +0.0853 | [+0.0657, +0.1054] | <0.001 | 0.020 | yes |
| `v3c[voyage-context-4+minicoil-v1]/512d_binary_rescore~hybrid_minicoil-v1` | `v0` | vs V0 | 112 | 0.0906 | 0.0086 | +0.0820 | [+0.0637, +0.1006] | <0.001 | 0.020 | yes |
| `v3c[voyage-context-4+minicoil-v1]/256d_float32~hybrid_minicoil-v1` | `v0` | vs V0 | 112 | 0.0949 | 0.0086 | +0.0863 | [+0.0665, +0.1072] | <0.001 | 0.020 | yes |
| `v3c[voyage-context-4+minicoil-v1]/256d_int8_raw~hybrid_minicoil-v1` | `v0` | vs V0 | 112 | 0.0937 | 0.0086 | +0.0851 | [+0.0654, +0.1057] | <0.001 | 0.020 | yes |
| `v3c[voyage-context-4+minicoil-v1]/256d_int8_rescore~hybrid_minicoil-v1` | `v0` | vs V0 | 112 | 0.0949 | 0.0086 | +0.0863 | [+0.0665, +0.1072] | <0.001 | 0.020 | yes |
| `v3c[voyage-context-4+minicoil-v1]/256d_binary_raw~hybrid_minicoil-v1` | `v0` | vs V0 | 112 | 0.0976 | 0.0086 | +0.0890 | [+0.0668, +0.1112] | <0.001 | 0.020 | yes |
| `v3c[voyage-context-4+minicoil-v1]/256d_binary_rescore~hybrid_minicoil-v1` | `v0` | vs V0 | 112 | 0.0935 | 0.0086 | +0.0849 | [+0.0638, +0.1065] | <0.001 | 0.020 | yes |
| `v3c[voyage-context-4]/1024d_float32~voyage-context-4` | `v0` | vs V0 | 112 | 0.0313 | 0.0086 | +0.0227 | [+0.0108, +0.0368] | <0.001 | 0.034 | yes |
| `v3c[voyage-context-4]/1024d_int8_raw~voyage-context-4` | `v0` | vs V0 | 112 | 0.0332 | 0.0086 | +0.0246 | [+0.0123, +0.0389] | <0.001 | 0.024 | yes |
| `v3c[voyage-context-4]/1024d_int8_rescore~voyage-context-4` | `v0` | vs V0 | 112 | 0.0313 | 0.0086 | +0.0227 | [+0.0108, +0.0368] | <0.001 | 0.034 | yes |
| `v3c[voyage-context-4]/1024d_binary_raw~voyage-context-4` | `v0` | vs V0 | 112 | 0.0291 | 0.0086 | +0.0205 | [+0.0082, +0.0344] | <0.001 | 0.035 | yes |
| `v3c[voyage-context-4]/1024d_binary_rescore~voyage-context-4` | `v0` | vs V0 | 112 | 0.0302 | 0.0086 | +0.0216 | [+0.0104, +0.0345] | <0.001 | 0.020 | yes |
| `v3c[voyage-context-4]/512d_float32~voyage-context-4` | `v0` | vs V0 | 112 | 0.0120 | 0.0086 | +0.0033 | [-0.0029, +0.0101] | 0.314 | 1.000 | no |
| `v3c[voyage-context-4]/512d_int8_raw~voyage-context-4` | `v0` | vs V0 | 112 | 0.0118 | 0.0086 | +0.0032 | [-0.0031, +0.0102] | 0.342 | 1.000 | no |
| `v3c[voyage-context-4]/512d_int8_rescore~voyage-context-4` | `v0` | vs V0 | 112 | 0.0120 | 0.0086 | +0.0033 | [-0.0029, +0.0101] | 0.314 | 1.000 | no |
| `v3c[voyage-context-4]/512d_binary_raw~voyage-context-4` | `v0` | vs V0 | 112 | 0.0120 | 0.0086 | +0.0033 | [-0.0038, +0.0110] | 0.396 | 1.000 | no |
| `v3c[voyage-context-4]/512d_binary_rescore~voyage-context-4` | `v0` | vs V0 | 112 | 0.0125 | 0.0086 | +0.0039 | [-0.0024, +0.0107] | 0.249 | 1.000 | no |
| `v3c[voyage-context-4]/256d_float32~voyage-context-4` | `v0` | vs V0 | 112 | 0.0137 | 0.0086 | +0.0051 | [-0.0029, +0.0143] | 0.263 | 1.000 | no |
| `v3c[voyage-context-4]/256d_int8_raw~voyage-context-4` | `v0` | vs V0 | 112 | 0.0134 | 0.0086 | +0.0048 | [-0.0032, +0.0141] | 0.301 | 1.000 | no |
| `v3c[voyage-context-4]/256d_int8_rescore~voyage-context-4` | `v0` | vs V0 | 112 | 0.0137 | 0.0086 | +0.0051 | [-0.0029, +0.0143] | 0.263 | 1.000 | no |
| `v3c[voyage-context-4]/256d_binary_raw~voyage-context-4` | `v0` | vs V0 | 112 | 0.0047 | 0.0086 | -0.0039 | [-0.0123, +0.0036] | 0.364 | 1.000 | no |
| `v3c[voyage-context-4]/256d_binary_rescore~voyage-context-4` | `v0` | vs V0 | 112 | 0.0086 | 0.0086 | -0.0001 | [-0.0060, +0.0060] | 0.983 | 1.000 | no |
| `v3c[voyage-context-4+minicoil-v1]/1024d_float32~voyage-context-4_hybrid_minicoil-v1` | `v0` | vs V0 | 112 | 0.1112 | 0.0086 | +0.1026 | [+0.0812, +0.1256] | <0.001 | 0.020 | yes |
| `v3c[voyage-context-4+minicoil-v1]/1024d_int8_raw~voyage-context-4_hybrid_minicoil-v1` | `v0` | vs V0 | 112 | 0.1126 | 0.0086 | +0.1040 | [+0.0822, +0.1274] | <0.001 | 0.020 | yes |
| `v3c[voyage-context-4+minicoil-v1]/1024d_int8_rescore~voyage-context-4_hybrid_minicoil-v1` | `v0` | vs V0 | 112 | 0.1112 | 0.0086 | +0.1026 | [+0.0812, +0.1256] | <0.001 | 0.020 | yes |
| `v3c[voyage-context-4+minicoil-v1]/1024d_binary_raw~voyage-context-4_hybrid_minicoil-v1` | `v0` | vs V0 | 112 | 0.0989 | 0.0086 | +0.0903 | [+0.0699, +0.1124] | <0.001 | 0.020 | yes |
| `v3c[voyage-context-4+minicoil-v1]/1024d_binary_rescore~voyage-context-4_hybrid_minicoil-v1` | `v0` | vs V0 | 112 | 0.1143 | 0.0086 | +0.1057 | [+0.0843, +0.1287] | <0.001 | 0.020 | yes |
| `v3c[voyage-context-4+minicoil-v1]/512d_float32~voyage-context-4_hybrid_minicoil-v1` | `v0` | vs V0 | 112 | 0.0926 | 0.0086 | +0.0840 | [+0.0640, +0.1048] | <0.001 | 0.020 | yes |
| `v3c[voyage-context-4+minicoil-v1]/512d_int8_raw~voyage-context-4_hybrid_minicoil-v1` | `v0` | vs V0 | 112 | 0.0911 | 0.0086 | +0.0824 | [+0.0635, +0.1020] | <0.001 | 0.020 | yes |
| `v3c[voyage-context-4+minicoil-v1]/512d_int8_rescore~voyage-context-4_hybrid_minicoil-v1` | `v0` | vs V0 | 112 | 0.0926 | 0.0086 | +0.0840 | [+0.0640, +0.1048] | <0.001 | 0.020 | yes |
| `v3c[voyage-context-4+minicoil-v1]/512d_binary_raw~voyage-context-4_hybrid_minicoil-v1` | `v0` | vs V0 | 112 | 0.0912 | 0.0086 | +0.0825 | [+0.0634, +0.1020] | <0.001 | 0.020 | yes |
| `v3c[voyage-context-4+minicoil-v1]/512d_binary_rescore~voyage-context-4_hybrid_minicoil-v1` | `v0` | vs V0 | 112 | 0.0927 | 0.0086 | +0.0841 | [+0.0636, +0.1054] | <0.001 | 0.020 | yes |
| `v3c[voyage-context-4+minicoil-v1]/256d_float32~voyage-context-4_hybrid_minicoil-v1` | `v0` | vs V0 | 112 | 0.0965 | 0.0086 | +0.0879 | [+0.0673, +0.1094] | <0.001 | 0.020 | yes |
| `v3c[voyage-context-4+minicoil-v1]/256d_int8_raw~voyage-context-4_hybrid_minicoil-v1` | `v0` | vs V0 | 112 | 0.0961 | 0.0086 | +0.0875 | [+0.0672, +0.1085] | <0.001 | 0.020 | yes |
| `v3c[voyage-context-4+minicoil-v1]/256d_int8_rescore~voyage-context-4_hybrid_minicoil-v1` | `v0` | vs V0 | 112 | 0.0965 | 0.0086 | +0.0879 | [+0.0673, +0.1094] | <0.001 | 0.020 | yes |
| `v3c[voyage-context-4+minicoil-v1]/256d_binary_raw~voyage-context-4_hybrid_minicoil-v1` | `v0` | vs V0 | 112 | 0.0995 | 0.0086 | +0.0909 | [+0.0685, +0.1138] | <0.001 | 0.020 | yes |
| `v3c[voyage-context-4+minicoil-v1]/256d_binary_rescore~voyage-context-4_hybrid_minicoil-v1` | `v0` | vs V0 | 112 | 0.0960 | 0.0086 | +0.0873 | [+0.0669, +0.1087] | <0.001 | 0.020 | yes |
| `v4a[rerank-3 over splade-pp]/hybrid_baseline` | `v0` | vs V0 | 112 | 0.1390 | 0.0086 | +0.1304 | [+0.1045, +0.1578] | <0.001 | 0.020 | yes |
| `v4a[rerank-3 over splade-pp]/rerank@20` | `v0` | vs V0 | 112 | 0.2368 | 0.0086 | +0.2282 | [+0.1999, +0.2570] | <0.001 | 0.020 | yes |
| `v4a[rerank-3 over splade-pp]/rerank@50` | `v0` | vs V0 | 112 | 0.2795 | 0.0086 | +0.2709 | [+0.2407, +0.3014] | <0.001 | 0.020 | yes |
| `v4a[rerank-3 over splade-pp]/rerank@100` | `v0` | vs V0 | 112 | 0.2970 | 0.0086 | +0.2884 | [+0.2625, +0.3143] | <0.001 | 0.020 | yes |
| `v4a[rerank-3-lite over splade-pp]/hybrid_baseline` | `v0` | vs V0 | 112 | 0.1390 | 0.0086 | +0.1304 | [+0.1045, +0.1578] | <0.001 | 0.020 | yes |
| `v4a[rerank-3-lite over splade-pp]/rerank@20` | `v0` | vs V0 | 112 | 0.2344 | 0.0086 | +0.2258 | [+0.1963, +0.2567] | <0.001 | 0.020 | yes |
| `v4a[rerank-3-lite over splade-pp]/rerank@50` | `v0` | vs V0 | 112 | 0.2619 | 0.0086 | +0.2532 | [+0.2238, +0.2838] | <0.001 | 0.020 | yes |
| `v4a[rerank-3-lite over splade-pp]/rerank@100` | `v0` | vs V0 | 112 | 0.2804 | 0.0086 | +0.2718 | [+0.2470, +0.2978] | <0.001 | 0.020 | yes |
| `v4a[rerank-3 over bm25s]/hybrid_baseline` | `v0` | vs V0 | 112 | 0.0468 | 0.0086 | +0.0382 | [+0.0218, +0.0565] | <0.001 | 0.020 | yes |
| `v4a[rerank-3 over bm25s]/rerank@20` | `v0` | vs V0 | 112 | 0.0872 | 0.0086 | +0.0786 | [+0.0558, +0.1032] | <0.001 | 0.020 | yes |
| `v4a[rerank-3 over bm25s]/rerank@50` | `v0` | vs V0 | 112 | 0.1171 | 0.0086 | +0.1084 | [+0.0812, +0.1378] | <0.001 | 0.020 | yes |
| `v4a[rerank-3 over bm25s]/rerank@100` | `v0` | vs V0 | 112 | 0.1519 | 0.0086 | +0.1433 | [+0.1130, +0.1765] | <0.001 | 0.020 | yes |
| `v4a[rerank-3 over minicoil-v1]/hybrid_baseline` | `v0` | vs V0 | 112 | 0.1128 | 0.0086 | +0.1042 | [+0.0809, +0.1295] | <0.001 | 0.020 | yes |
| `v4a[rerank-3 over minicoil-v1]/rerank@20` | `v0` | vs V0 | 112 | 0.1755 | 0.0086 | +0.1669 | [+0.1387, +0.1973] | <0.001 | 0.020 | yes |
| `v4a[rerank-3 over minicoil-v1]/rerank@50` | `v0` | vs V0 | 112 | 0.2100 | 0.0086 | +0.2014 | [+0.1681, +0.2360] | <0.001 | 0.020 | yes |
| `v4a[rerank-3 over minicoil-v1]/rerank@100` | `v0` | vs V0 | 112 | 0.2377 | 0.0086 | +0.2291 | [+0.1979, +0.2612] | <0.001 | 0.020 | yes |
| `v4a[rerank-3 over splade-pp, dense-v0]/hybrid_baseline` | `v0` | vs V0 | 112 | 0.1008 | 0.0086 | +0.0922 | [+0.0734, +0.1119] | <0.001 | 0.020 | yes |
| `v4a[rerank-3 over splade-pp, dense-v0]/rerank@20` | `v0` | vs V0 | 112 | 0.1901 | 0.0086 | +0.1815 | [+0.1561, +0.2072] | <0.001 | 0.020 | yes |
| `v4a[rerank-3 over splade-pp, dense-v0]/rerank@50` | `v0` | vs V0 | 112 | 0.2167 | 0.0086 | +0.2081 | [+0.1819, +0.2349] | <0.001 | 0.020 | yes |
| `v4a[rerank-3 over splade-pp, dense-v0]/rerank@100` | `v0` | vs V0 | 112 | 0.2461 | 0.0086 | +0.2375 | [+0.2148, +0.2600] | <0.001 | 0.020 | yes |
| `v2` | `v1` | V2 vs V1 | 112 | 0.0313 | 0.0139 | +0.0175 | [+0.0059, +0.0304] | 0.004 | 0.158 | yes |
| `v3a/rrf~v3a_reasoning-official` | `v3a/dense~v3a_reasoning-official` | hybrid vs dense-only | 112 | 0.0344 | 0.0313 | +0.0030 | [-0.0105, +0.0169] | 0.670 | 1.000 | no |
| `v3a/linear~v3a_reasoning-official` | `v3a/dense~v3a_reasoning-official` | hybrid vs dense-only | 112 | 0.0338 | 0.0313 | +0.0025 | [-0.0016, +0.0072] | 0.289 | 1.000 | no |
| `v3a/rrf~bm25-bright-params` | `v3a/dense~bm25-bright-params` | hybrid vs dense-only | 112 | 0.1083 | 0.0313 | +0.0770 | [+0.0570, +0.0976] | <0.001 | 0.020 | yes |
| `v3a/linear~bm25-bright-params` | `v3a/dense~bm25-bright-params` | hybrid vs dense-only | 112 | 0.0398 | 0.0313 | +0.0084 | [+0.0025, +0.0155] | 0.006 | 0.273 | yes |
| `v3a[dense-v0]/rrf` | `v3a[dense-v0]/dense` | hybrid vs dense-only | 112 | 0.0198 | 0.0086 | +0.0112 | [+0.0020, +0.0204] | 0.016 | 0.636 | yes |
| `v3a[dense-v0]/linear` | `v3a[dense-v0]/dense` | hybrid vs dense-only | 112 | 0.0089 | 0.0086 | +0.0002 | [-0.0030, +0.0033] | 0.929 | 1.000 | no |
| `v3b[splade-pp]/bm25s_rrf` | `v3b[splade-pp]/dense` | hybrid vs dense-only | 112 | 0.0344 | 0.0313 | +0.0030 | [-0.0105, +0.0169] | 0.670 | 1.000 | no |
| `v3b[splade-pp]/bm25s_linear` | `v3b[splade-pp]/dense` | hybrid vs dense-only | 112 | 0.0338 | 0.0313 | +0.0025 | [-0.0016, +0.0072] | 0.289 | 1.000 | no |
| `v3b[splade-pp]/rrf` | `v3b[splade-pp]/dense` | hybrid vs dense-only | 112 | 0.1276 | 0.0313 | +0.0963 | [+0.0742, +0.1215] | <0.001 | 0.020 | yes |
| `v3b[splade-pp]/linear` | `v3b[splade-pp]/dense` | hybrid vs dense-only | 112 | 0.0495 | 0.0313 | +0.0182 | [+0.0102, +0.0280] | <0.001 | 0.020 | yes |
| `v3b[minicoil-v1]/bm25s_rrf` | `v3b[minicoil-v1]/dense` | hybrid vs dense-only | 112 | 0.0344 | 0.0313 | +0.0030 | [-0.0105, +0.0169] | 0.670 | 1.000 | no |
| `v3b[minicoil-v1]/bm25s_linear` | `v3b[minicoil-v1]/dense` | hybrid vs dense-only | 112 | 0.0338 | 0.0313 | +0.0025 | [-0.0016, +0.0072] | 0.289 | 1.000 | no |
| `v3b[minicoil-v1]/rrf` | `v3b[minicoil-v1]/dense` | hybrid vs dense-only | 112 | 0.1112 | 0.0313 | +0.0799 | [+0.0597, +0.1003] | <0.001 | 0.020 | yes |
| `v3b[minicoil-v1]/linear` | `v3b[minicoil-v1]/dense` | hybrid vs dense-only | 112 | 0.0480 | 0.0313 | +0.0167 | [+0.0098, +0.0244] | <0.001 | 0.020 | yes |
| `v3c[voyage-context-4+minicoil-v1]/2048d_float32` | `v3c[voyage-context-4]/2048d_float32` | hybrid vs dense-only | 112 | 0.1021 | 0.0292 | +0.0729 | [+0.0529, +0.0934] | <0.001 | 0.020 | yes |
| `v3c[voyage-context-4+minicoil-v1]/2048d_int8_raw` | `v3c[voyage-context-4]/2048d_int8_raw` | hybrid vs dense-only | 112 | 0.1028 | 0.0301 | +0.0727 | [+0.0530, +0.0926] | <0.001 | 0.020 | yes |
| `v3c[voyage-context-4+minicoil-v1]/2048d_int8_rescore` | `v3c[voyage-context-4]/2048d_int8_rescore` | hybrid vs dense-only | 112 | 0.1021 | 0.0292 | +0.0729 | [+0.0529, +0.0934] | <0.001 | 0.020 | yes |
| `v3c[voyage-context-4+minicoil-v1]/2048d_binary_raw` | `v3c[voyage-context-4]/2048d_binary_raw` | hybrid vs dense-only | 112 | 0.0993 | 0.0242 | +0.0751 | [+0.0559, +0.0948] | <0.001 | 0.020 | yes |
| `v3c[voyage-context-4+minicoil-v1]/2048d_binary_rescore` | `v3c[voyage-context-4]/2048d_binary_rescore` | hybrid vs dense-only | 112 | 0.1037 | 0.0297 | +0.0740 | [+0.0538, +0.0944] | <0.001 | 0.020 | yes |
| `v3c[voyage-context-4+minicoil-v1]/1024d_float32~hybrid_minicoil-v1` | `v3c[voyage-context-4]/1024d_float32~voyage-context-4` | hybrid vs dense-only | 112 | 0.1094 | 0.0313 | +0.0781 | [+0.0580, +0.0981] | <0.001 | 0.020 | yes |
| `v3c[voyage-context-4+minicoil-v1]/1024d_int8_raw~hybrid_minicoil-v1` | `v3c[voyage-context-4]/1024d_int8_raw~voyage-context-4` | hybrid vs dense-only | 112 | 0.1087 | 0.0332 | +0.0755 | [+0.0556, +0.0956] | <0.001 | 0.020 | yes |
| `v3c[voyage-context-4+minicoil-v1]/1024d_int8_rescore~hybrid_minicoil-v1` | `v3c[voyage-context-4]/1024d_int8_rescore~voyage-context-4` | hybrid vs dense-only | 112 | 0.1094 | 0.0313 | +0.0781 | [+0.0580, +0.0981] | <0.001 | 0.020 | yes |
| `v3c[voyage-context-4+minicoil-v1]/1024d_binary_raw~hybrid_minicoil-v1` | `v3c[voyage-context-4]/1024d_binary_raw~voyage-context-4` | hybrid vs dense-only | 112 | 0.0996 | 0.0291 | +0.0705 | [+0.0501, +0.0909] | <0.001 | 0.020 | yes |
| `v3c[voyage-context-4+minicoil-v1]/1024d_binary_rescore~hybrid_minicoil-v1` | `v3c[voyage-context-4]/1024d_binary_rescore~voyage-context-4` | hybrid vs dense-only | 112 | 0.1099 | 0.0302 | +0.0797 | [+0.0595, +0.1004] | <0.001 | 0.020 | yes |
| `v3c[voyage-context-4+minicoil-v1]/512d_float32~hybrid_minicoil-v1` | `v3c[voyage-context-4]/512d_float32~voyage-context-4` | hybrid vs dense-only | 112 | 0.0922 | 0.0120 | +0.0802 | [+0.0616, +0.0993] | <0.001 | 0.020 | yes |
| `v3c[voyage-context-4+minicoil-v1]/512d_int8_raw~hybrid_minicoil-v1` | `v3c[voyage-context-4]/512d_int8_raw~voyage-context-4` | hybrid vs dense-only | 112 | 0.0913 | 0.0118 | +0.0795 | [+0.0604, +0.0992] | <0.001 | 0.020 | yes |
| `v3c[voyage-context-4+minicoil-v1]/512d_int8_rescore~hybrid_minicoil-v1` | `v3c[voyage-context-4]/512d_int8_rescore~voyage-context-4` | hybrid vs dense-only | 112 | 0.0922 | 0.0120 | +0.0802 | [+0.0616, +0.0993] | <0.001 | 0.020 | yes |
| `v3c[voyage-context-4+minicoil-v1]/512d_binary_raw~hybrid_minicoil-v1` | `v3c[voyage-context-4]/512d_binary_raw~voyage-context-4` | hybrid vs dense-only | 112 | 0.0939 | 0.0120 | +0.0819 | [+0.0632, +0.1013] | <0.001 | 0.020 | yes |
| `v3c[voyage-context-4+minicoil-v1]/512d_binary_rescore~hybrid_minicoil-v1` | `v3c[voyage-context-4]/512d_binary_rescore~voyage-context-4` | hybrid vs dense-only | 112 | 0.0906 | 0.0125 | +0.0781 | [+0.0604, +0.0960] | <0.001 | 0.020 | yes |
| `v3c[voyage-context-4+minicoil-v1]/256d_float32~hybrid_minicoil-v1` | `v3c[voyage-context-4]/256d_float32~voyage-context-4` | hybrid vs dense-only | 112 | 0.0949 | 0.0137 | +0.0812 | [+0.0608, +0.1020] | <0.001 | 0.020 | yes |
| `v3c[voyage-context-4+minicoil-v1]/256d_int8_raw~hybrid_minicoil-v1` | `v3c[voyage-context-4]/256d_int8_raw~voyage-context-4` | hybrid vs dense-only | 112 | 0.0937 | 0.0134 | +0.0803 | [+0.0603, +0.1009] | <0.001 | 0.020 | yes |
| `v3c[voyage-context-4+minicoil-v1]/256d_int8_rescore~hybrid_minicoil-v1` | `v3c[voyage-context-4]/256d_int8_rescore~voyage-context-4` | hybrid vs dense-only | 112 | 0.0949 | 0.0137 | +0.0812 | [+0.0608, +0.1020] | <0.001 | 0.020 | yes |
| `v3c[voyage-context-4+minicoil-v1]/256d_binary_raw~hybrid_minicoil-v1` | `v3c[voyage-context-4]/256d_binary_raw~voyage-context-4` | hybrid vs dense-only | 112 | 0.0976 | 0.0047 | +0.0929 | [+0.0728, +0.1134] | <0.001 | 0.020 | yes |
| `v3c[voyage-context-4+minicoil-v1]/256d_binary_rescore~hybrid_minicoil-v1` | `v3c[voyage-context-4]/256d_binary_rescore~voyage-context-4` | hybrid vs dense-only | 112 | 0.0935 | 0.0086 | +0.0849 | [+0.0633, +0.1066] | <0.001 | 0.020 | yes |
| `v3c[voyage-context-4+minicoil-v1]/1024d_float32~voyage-context-4_hybrid_minicoil-v1` | `v3c[voyage-context-4]/1024d_float32~voyage-context-4` | hybrid vs dense-only | 112 | 0.1112 | 0.0313 | +0.0799 | [+0.0597, +0.1003] | <0.001 | 0.020 | yes |
| `v3c[voyage-context-4+minicoil-v1]/1024d_int8_raw~voyage-context-4_hybrid_minicoil-v1` | `v3c[voyage-context-4]/1024d_int8_raw~voyage-context-4` | hybrid vs dense-only | 112 | 0.1126 | 0.0332 | +0.0794 | [+0.0600, +0.0992] | <0.001 | 0.020 | yes |
| `v3c[voyage-context-4+minicoil-v1]/1024d_int8_rescore~voyage-context-4_hybrid_minicoil-v1` | `v3c[voyage-context-4]/1024d_int8_rescore~voyage-context-4` | hybrid vs dense-only | 112 | 0.1112 | 0.0313 | +0.0799 | [+0.0597, +0.1003] | <0.001 | 0.020 | yes |
| `v3c[voyage-context-4+minicoil-v1]/1024d_binary_raw~voyage-context-4_hybrid_minicoil-v1` | `v3c[voyage-context-4]/1024d_binary_raw~voyage-context-4` | hybrid vs dense-only | 112 | 0.0989 | 0.0291 | +0.0698 | [+0.0501, +0.0894] | <0.001 | 0.020 | yes |
| `v3c[voyage-context-4+minicoil-v1]/1024d_binary_rescore~voyage-context-4_hybrid_minicoil-v1` | `v3c[voyage-context-4]/1024d_binary_rescore~voyage-context-4` | hybrid vs dense-only | 112 | 0.1143 | 0.0302 | +0.0841 | [+0.0638, +0.1051] | <0.001 | 0.020 | yes |
| `v3c[voyage-context-4+minicoil-v1]/512d_float32~voyage-context-4_hybrid_minicoil-v1` | `v3c[voyage-context-4]/512d_float32~voyage-context-4` | hybrid vs dense-only | 112 | 0.0926 | 0.0120 | +0.0806 | [+0.0611, +0.1004] | <0.001 | 0.020 | yes |
| `v3c[voyage-context-4+minicoil-v1]/512d_int8_raw~voyage-context-4_hybrid_minicoil-v1` | `v3c[voyage-context-4]/512d_int8_raw~voyage-context-4` | hybrid vs dense-only | 112 | 0.0911 | 0.0118 | +0.0792 | [+0.0601, +0.0986] | <0.001 | 0.020 | yes |
| `v3c[voyage-context-4+minicoil-v1]/512d_int8_rescore~voyage-context-4_hybrid_minicoil-v1` | `v3c[voyage-context-4]/512d_int8_rescore~voyage-context-4` | hybrid vs dense-only | 112 | 0.0926 | 0.0120 | +0.0806 | [+0.0611, +0.1004] | <0.001 | 0.020 | yes |
| `v3c[voyage-context-4+minicoil-v1]/512d_binary_raw~voyage-context-4_hybrid_minicoil-v1` | `v3c[voyage-context-4]/512d_binary_raw~voyage-context-4` | hybrid vs dense-only | 112 | 0.0912 | 0.0120 | +0.0792 | [+0.0612, +0.0976] | <0.001 | 0.020 | yes |
| `v3c[voyage-context-4+minicoil-v1]/512d_binary_rescore~voyage-context-4_hybrid_minicoil-v1` | `v3c[voyage-context-4]/512d_binary_rescore~voyage-context-4` | hybrid vs dense-only | 112 | 0.0927 | 0.0125 | +0.0802 | [+0.0603, +0.1002] | <0.001 | 0.020 | yes |
| `v3c[voyage-context-4+minicoil-v1]/256d_float32~voyage-context-4_hybrid_minicoil-v1` | `v3c[voyage-context-4]/256d_float32~voyage-context-4` | hybrid vs dense-only | 112 | 0.0965 | 0.0137 | +0.0828 | [+0.0622, +0.1037] | <0.001 | 0.020 | yes |
| `v3c[voyage-context-4+minicoil-v1]/256d_int8_raw~voyage-context-4_hybrid_minicoil-v1` | `v3c[voyage-context-4]/256d_int8_raw~voyage-context-4` | hybrid vs dense-only | 112 | 0.0961 | 0.0134 | +0.0827 | [+0.0624, +0.1034] | <0.001 | 0.020 | yes |
| `v3c[voyage-context-4+minicoil-v1]/256d_int8_rescore~voyage-context-4_hybrid_minicoil-v1` | `v3c[voyage-context-4]/256d_int8_rescore~voyage-context-4` | hybrid vs dense-only | 112 | 0.0965 | 0.0137 | +0.0828 | [+0.0622, +0.1037] | <0.001 | 0.020 | yes |
| `v3c[voyage-context-4+minicoil-v1]/256d_binary_raw~voyage-context-4_hybrid_minicoil-v1` | `v3c[voyage-context-4]/256d_binary_raw~voyage-context-4` | hybrid vs dense-only | 112 | 0.0995 | 0.0047 | +0.0948 | [+0.0743, +0.1162] | <0.001 | 0.020 | yes |
| `v3c[voyage-context-4+minicoil-v1]/256d_binary_rescore~voyage-context-4_hybrid_minicoil-v1` | `v3c[voyage-context-4]/256d_binary_rescore~voyage-context-4` | hybrid vs dense-only | 112 | 0.0960 | 0.0086 | +0.0874 | [+0.0665, +0.1086] | <0.001 | 0.020 | yes |
| `v4a[rerank-3 over splade-pp]/rerank@20` | `v4a[rerank-3 over splade-pp]/hybrid_baseline` | rerank vs own first stage | 112 | 0.2368 | 0.1390 | +0.0978 | [+0.0752, +0.1201] | <0.001 | 0.020 | yes |
| `v4a[rerank-3 over splade-pp]/rerank@20` | `v3b[minicoil-v1]/learned_sparse` | rerank vs best non-reranked | 112 | 0.2368 | 0.1399 | +0.0969 | [+0.0603, +0.1330] | <0.001 | 0.020 | yes |
| `v4a[rerank-3 over splade-pp]/rerank@50` | `v4a[rerank-3 over splade-pp]/hybrid_baseline` | rerank vs own first stage | 112 | 0.2795 | 0.1390 | +0.1405 | [+0.1129, +0.1673] | <0.001 | 0.020 | yes |
| `v4a[rerank-3 over splade-pp]/rerank@50` | `v3b[minicoil-v1]/learned_sparse` | rerank vs best non-reranked | 112 | 0.2795 | 0.1399 | +0.1396 | [+0.1032, +0.1758] | <0.001 | 0.020 | yes |
| `v4a[rerank-3 over splade-pp]/rerank@100` | `v4a[rerank-3 over splade-pp]/hybrid_baseline` | rerank vs own first stage | 112 | 0.2970 | 0.1390 | +0.1580 | [+0.1284, +0.1861] | <0.001 | 0.020 | yes |
| `v4a[rerank-3 over splade-pp]/rerank@100` | `v3b[minicoil-v1]/learned_sparse` | rerank vs best non-reranked | 112 | 0.2970 | 0.1399 | +0.1571 | [+0.1225, +0.1916] | <0.001 | 0.020 | yes |
| `v4a[rerank-3-lite over splade-pp]/rerank@20` | `v4a[rerank-3-lite over splade-pp]/hybrid_baseline` | rerank vs own first stage | 112 | 0.2344 | 0.1390 | +0.0954 | [+0.0729, +0.1179] | <0.001 | 0.020 | yes |
| `v4a[rerank-3-lite over splade-pp]/rerank@20` | `v3b[minicoil-v1]/learned_sparse` | rerank vs best non-reranked | 112 | 0.2344 | 0.1399 | +0.0946 | [+0.0569, +0.1336] | <0.001 | 0.020 | yes |
| `v4a[rerank-3-lite over splade-pp]/rerank@50` | `v4a[rerank-3-lite over splade-pp]/hybrid_baseline` | rerank vs own first stage | 112 | 0.2619 | 0.1390 | +0.1229 | [+0.0977, +0.1478] | <0.001 | 0.020 | yes |
| `v4a[rerank-3-lite over splade-pp]/rerank@50` | `v3b[minicoil-v1]/learned_sparse` | rerank vs best non-reranked | 112 | 0.2619 | 0.1399 | +0.1220 | [+0.0876, +0.1584] | <0.001 | 0.020 | yes |
| `v4a[rerank-3-lite over splade-pp]/rerank@100` | `v4a[rerank-3-lite over splade-pp]/hybrid_baseline` | rerank vs own first stage | 112 | 0.2804 | 0.1390 | +0.1414 | [+0.1138, +0.1680] | <0.001 | 0.020 | yes |
| `v4a[rerank-3-lite over splade-pp]/rerank@100` | `v3b[minicoil-v1]/learned_sparse` | rerank vs best non-reranked | 112 | 0.2804 | 0.1399 | +0.1406 | [+0.1075, +0.1759] | <0.001 | 0.020 | yes |
| `v4a[rerank-3 over bm25s]/rerank@20` | `v4a[rerank-3 over bm25s]/hybrid_baseline` | rerank vs own first stage | 112 | 0.0872 | 0.0468 | +0.0404 | [+0.0254, +0.0568] | <0.001 | 0.020 | yes |
| `v4a[rerank-3 over bm25s]/rerank@20` | `v3b[minicoil-v1]/learned_sparse` | rerank vs best non-reranked | 112 | 0.0872 | 0.1399 | -0.0527 | [-0.0886, -0.0154] | 0.005 | 0.228 | yes |
| `v4a[rerank-3 over bm25s]/rerank@50` | `v4a[rerank-3 over bm25s]/hybrid_baseline` | rerank vs own first stage | 112 | 0.1171 | 0.0468 | +0.0702 | [+0.0486, +0.0930] | <0.001 | 0.020 | yes |
| `v4a[rerank-3 over bm25s]/rerank@50` | `v3b[minicoil-v1]/learned_sparse` | rerank vs best non-reranked | 112 | 0.1171 | 0.1399 | -0.0228 | [-0.0585, +0.0148] | 0.225 | 1.000 | no |
| `v4a[rerank-3 over bm25s]/rerank@100` | `v4a[rerank-3 over bm25s]/hybrid_baseline` | rerank vs own first stage | 112 | 0.1519 | 0.0468 | +0.1051 | [+0.0788, +0.1323] | <0.001 | 0.020 | yes |
| `v4a[rerank-3 over bm25s]/rerank@100` | `v3b[minicoil-v1]/learned_sparse` | rerank vs best non-reranked | 112 | 0.1519 | 0.1399 | +0.0121 | [-0.0259, +0.0517] | 0.544 | 1.000 | no |
| `v4a[rerank-3 over minicoil-v1]/rerank@20` | `v4a[rerank-3 over minicoil-v1]/hybrid_baseline` | rerank vs own first stage | 112 | 0.1755 | 0.1128 | +0.0627 | [+0.0440, +0.0821] | <0.001 | 0.020 | yes |
| `v4a[rerank-3 over minicoil-v1]/rerank@20` | `v3b[minicoil-v1]/learned_sparse` | rerank vs best non-reranked | 112 | 0.1755 | 0.1399 | +0.0356 | [+0.0059, +0.0682] | 0.025 | 0.910 | yes |
| `v4a[rerank-3 over minicoil-v1]/rerank@50` | `v4a[rerank-3 over minicoil-v1]/hybrid_baseline` | rerank vs own first stage | 112 | 0.2100 | 0.1128 | +0.0972 | [+0.0691, +0.1260] | <0.001 | 0.020 | yes |
| `v4a[rerank-3 over minicoil-v1]/rerank@50` | `v3b[minicoil-v1]/learned_sparse` | rerank vs best non-reranked | 112 | 0.2100 | 0.1399 | +0.0702 | [+0.0339, +0.1083] | <0.001 | 0.024 | yes |
| `v4a[rerank-3 over minicoil-v1]/rerank@100` | `v4a[rerank-3 over minicoil-v1]/hybrid_baseline` | rerank vs own first stage | 112 | 0.2377 | 0.1128 | +0.1249 | [+0.0955, +0.1532] | <0.001 | 0.020 | yes |
| `v4a[rerank-3 over minicoil-v1]/rerank@100` | `v3b[minicoil-v1]/learned_sparse` | rerank vs best non-reranked | 112 | 0.2377 | 0.1399 | +0.0978 | [+0.0628, +0.1338] | <0.001 | 0.020 | yes |
| `v4a[rerank-3 over splade-pp, dense-v0]/rerank@20` | `v4a[rerank-3 over splade-pp, dense-v0]/hybrid_baseline` | rerank vs own first stage | 112 | 0.1901 | 0.1008 | +0.0893 | [+0.0681, +0.1115] | <0.001 | 0.020 | yes |
| `v4a[rerank-3 over splade-pp, dense-v0]/rerank@20` | `v3b[minicoil-v1]/learned_sparse` | rerank vs best non-reranked | 112 | 0.1901 | 0.1399 | +0.0503 | [+0.0130, +0.0876] | 0.009 | 0.357 | yes |
| `v4a[rerank-3 over splade-pp, dense-v0]/rerank@50` | `v4a[rerank-3 over splade-pp, dense-v0]/hybrid_baseline` | rerank vs own first stage | 112 | 0.2167 | 0.1008 | +0.1159 | [+0.0916, +0.1417] | <0.001 | 0.020 | yes |
| `v4a[rerank-3 over splade-pp, dense-v0]/rerank@50` | `v3b[minicoil-v1]/learned_sparse` | rerank vs best non-reranked | 112 | 0.2167 | 0.1399 | +0.0769 | [+0.0439, +0.1110] | <0.001 | 0.020 | yes |
| `v4a[rerank-3 over splade-pp, dense-v0]/rerank@100` | `v4a[rerank-3 over splade-pp, dense-v0]/hybrid_baseline` | rerank vs own first stage | 112 | 0.2461 | 0.1008 | +0.1452 | [+0.1203, +0.1709] | <0.001 | 0.020 | yes |
| `v4a[rerank-3 over splade-pp, dense-v0]/rerank@100` | `v3b[minicoil-v1]/learned_sparse` | rerank vs best non-reranked | 112 | 0.2461 | 0.1399 | +0.1062 | [+0.0758, +0.1377] | <0.001 | 0.020 | yes |

The opponent in `rerank vs best non-reranked` is the non-reranked system with the highest all-query nDCG@10, i.e. the strongest available opponent.

## 4. Honest model selection

`picked on all` is the figure obtained by choosing the winner on the same queries it is reported on (optimistic). `picked on dev -> test` chooses on the dev half and reports the untouched test half. `agreement` is the share of 1,000 random half-splits that pick the same winner as the dev half; `repeated-split` is the mean held-out nDCG@10 of the per-split winner.

| family | k | picked on all | nDCG@10 (all) | 95% CI | picked on dev | nDCG@10 (test) | 95% CI | same pick | agreement | repeated-split |
|---|---|---|---|---|---|---|---|---|---|---|
| fusion mode in v3a_reasoning-official.json | 2 | `v3a/rrf~v3a_reasoning-official` | 0.0344 | [0.0212, 0.0491] | `v3a/rrf~v3a_reasoning-official` | 0.0350 | [0.0169, 0.0566] | yes | 53% | 0.0316 |
| fusion mode in v3a_reasoning-official_bm25-bright-params.json | 2 | `v3a/rrf~bm25-bright-params` | 0.1083 | [0.0852, 0.1328] | `v3a/rrf~bm25-bright-params` | 0.1069 | [0.0716, 0.1456] | yes | 100% | 0.1083 |
| fusion mode in v3a_reasoning-official_dense-v0.json | 2 | `v3a[dense-v0]/rrf` | 0.0198 | [0.0107, 0.0302] | `v3a[dense-v0]/rrf` | 0.0220 | [0.0093, 0.0378] | yes | 99% | 0.0194 |
| fusion mode in v3b_reasoning-official.json | 4 | `v3b[splade-pp]/rrf` | 0.1276 | [0.1030, 0.1547] | `v3b[splade-pp]/rrf` | 0.1456 | [0.1064, 0.1925] | yes | 100% | 0.1275 |
| fusion mode in v3b_reasoning-official_minicoil-v1.json | 4 | `v3b[minicoil-v1]/rrf` | 0.1112 | [0.0901, 0.1338] | `v3b[minicoil-v1]/rrf` | 0.1088 | [0.0789, 0.1413] | yes | 100% | 0.1110 |
| compression config in v3c_reasoning-official.json | 20 | `v3c[voyage-context-4]/1024d_int8_raw~v3c_reasoning-official` | 0.0332 | [0.0188, 0.0502] | `v3c[voyage-context-4]/2048d_int8_raw` | 0.0297 | [0.0087, 0.0573] | no | 16% | 0.0276 |
| compression config in v3c_reasoning-official_hybrid_minicoil-v1.json | 20 | `v3c[voyage-context-4+minicoil-v1]/1024d_binary_rescore~hybrid_minicoil-v1` | 0.1099 | [0.0895, 0.1317] | `v3c[voyage-context-4+minicoil-v1]/1024d_binary_rescore~hybrid_minicoil-v1` | 0.0993 | [0.0730, 0.1282] | yes | 38% | 0.1020 |
| compression config in v3c_reasoning-official_voyage-context-4.json | 15 | `v3c[voyage-context-4]/1024d_int8_raw~voyage-context-4` | 0.0332 | [0.0192, 0.0495] | `v3c[voyage-context-4]/1024d_int8_raw~voyage-context-4` | 0.0393 | [0.0166, 0.0668] | yes | 57% | 0.0287 |
| compression config in v3c_reasoning-official_voyage-context-4_hybrid_minicoil-v1.json | 15 | `v3c[voyage-context-4+minicoil-v1]/1024d_binary_rescore~voyage-context-4_hybrid_minicoil-v1` | 0.1143 | [0.0931, 0.1370] | `v3c[voyage-context-4+minicoil-v1]/1024d_binary_rescore~voyage-context-4_hybrid_minicoil-v1` | 0.1079 | [0.0796, 0.1390] | yes | 61% | 0.1095 |
| rerank depth in v4a_reasoning-official.json | 3 | `v4a[rerank-3 over splade-pp]/rerank@100` | 0.2970 | [0.2706, 0.3235] | `v4a[rerank-3 over splade-pp]/rerank@100` | 0.2977 | [0.2599, 0.3368] | yes | 98% | 0.2963 |
| rerank depth in v4a_reasoning-official_rerank-3-lite.json | 3 | `v4a[rerank-3-lite over splade-pp]/rerank@100` | 0.2804 | [0.2552, 0.3068] | `v4a[rerank-3-lite over splade-pp]/rerank@100` | 0.2808 | [0.2412, 0.3263] | yes | 98% | 0.2798 |
| rerank depth in v4a_reasoning-official_rerank-3_bm25s.json | 3 | `v4a[rerank-3 over bm25s]/rerank@100` | 0.1519 | [0.1201, 0.1863] | `v4a[rerank-3 over bm25s]/rerank@100` | 0.1514 | [0.1090, 0.1972] | yes | 100% | 0.1526 |
| rerank depth in v4a_reasoning-official_rerank-3_minicoil-v1.json | 3 | `v4a[rerank-3 over minicoil-v1]/rerank@100` | 0.2377 | [0.2057, 0.2701] | `v4a[rerank-3 over minicoil-v1]/rerank@100` | 0.2403 | [0.1959, 0.2837] | yes | 100% | 0.2382 |
| rerank depth in v4a_reasoning-official_rerank-3_splade-pp_dense-v0.json | 3 | `v4a[rerank-3 over splade-pp, dense-v0]/rerank@100` | 0.2461 | [0.2228, 0.2696] | `v4a[rerank-3 over splade-pp, dense-v0]/rerank@100` | 0.2407 | [0.2092, 0.2725] | yes | 100% | 0.2463 |
| sparse encoder x fusion across v3a/v3b records | 6 | `v3b[splade-pp]/rrf` | 0.1276 | [0.1030, 0.1547] | `v3b[minicoil-v1]/rrf` | 0.1088 | [0.0789, 0.1413] | no | 12% | 0.1227 |
| reranker x depth across v4 records | 15 | `v4a[rerank-3 over splade-pp]/rerank@100` | 0.2970 | [0.2706, 0.3235] | `v4a[rerank-3 over splade-pp]/rerank@100` | 0.2977 | [0.2599, 0.3368] | yes | 95% | 0.2952 |
| best non-reranked pipeline | 104 | `v3b[minicoil-v1]/learned_sparse` | 0.1399 | [0.1152, 0.1646] | `v3b[minicoil-v1]/learned_sparse` | 0.1225 | [0.0965, 0.1499] | yes | 35% | 0.1280 |
| best overall pipeline | 119 | `v4a[rerank-3 over splade-pp]/rerank@100` | 0.2970 | [0.2706, 0.3235] | `v4a[rerank-3 over splade-pp]/rerank@100` | 0.2977 | [0.2599, 0.3368] | yes | 95% | 0.2952 |

## 5. Old (`reasoning`) vs new (`reasoning-official`)

Lift is against each slice's own V0 (absolute difference, relative lift, paired 95% CI of the difference). `survives` means the gain over V0 has a CI above zero on both slices. The slices differ in corpus and relevance unit, so absolute scores are not comparable across columns, and a relative lift over a near-zero V0 is large by construction: read the absolute difference and its CI.

| system | match | old nDCG@10 | old vs V0 | old 95% CI | new nDCG@10 | new vs V0 | new 95% CI | verdict |
|---|---|---|---|---|---|---|---|---|
| `v0` | same label | 0.1174 | +0.0000 (+0%) | n/a | 0.0086 | +0.0000 (+0%) | n/a | n/a |
| `v1` | same label | 0.1772 | +0.0598 (+51%) | [+0.0384, +0.0815] | 0.0139 | +0.0053 (+61%) | [-0.0014, +0.0131] | does not survive (unclear(+)) |
| `v2` | same label | 0.1837 | +0.0663 (+56%) | [+0.0378, +0.0951] | 0.0313 | +0.0227 (+263%) | [+0.0108, +0.0368] | survives |
| `v3b[splade-pp]/dense` | same label | 0.1837 | +0.0663 (+56%) | [+0.0378, +0.0951] | 0.0313 | +0.0227 (+263%) | [+0.0108, +0.0368] | survives |
| `v3b[splade-pp]/bm25s` | same label | 0.1422 | +0.0248 (+21%) | [-0.0116, +0.0611] | 0.0209 | +0.0123 (+142%) | [+0.0010, +0.0238] | old unclear(+) -> new gain |
| `v3b[splade-pp]/bm25s_rrf` | same label | 0.1917 | +0.0743 (+63%) | [+0.0444, +0.1055] | 0.0344 | +0.0257 (+298%) | [+0.0139, +0.0392] | survives |
| `v3b[splade-pp]/bm25s_linear` | same label | 0.1721 | +0.0547 (+47%) | [+0.0245, +0.0851] | 0.0338 | +0.0252 (+292%) | [+0.0127, +0.0401] | survives |
| `v3b[splade-pp]/learned_sparse` | same label | 0.1706 | +0.0532 (+45%) | [+0.0183, +0.0879] | 0.1392 | +0.1306 (+1514%) | [+0.1057, +0.1579] | survives |
| `v3b[splade-pp]/rrf` | same label | 0.2323 | +0.1149 (+98%) | [+0.0830, +0.1468] | 0.1276 | +0.1190 (+1379%) | [+0.0949, +0.1459] | survives |
| `v3b[splade-pp]/linear` | same label | 0.1882 | +0.0708 (+60%) | [+0.0423, +0.0990] | 0.0495 | +0.0409 (+474%) | [+0.0260, +0.0577] | survives |
| `v3b[minicoil-v1]/dense` | same label | 0.1837 | +0.0663 (+56%) | [+0.0378, +0.0951] | 0.0313 | +0.0227 (+263%) | [+0.0108, +0.0368] | survives |
| `v3b[minicoil-v1]/bm25s` | same label | 0.1422 | +0.0248 (+21%) | [-0.0116, +0.0611] | 0.0209 | +0.0123 (+142%) | [+0.0010, +0.0238] | old unclear(+) -> new gain |
| `v3b[minicoil-v1]/bm25s_rrf` | same label | 0.1917 | +0.0743 (+63%) | [+0.0444, +0.1055] | 0.0344 | +0.0257 (+298%) | [+0.0139, +0.0392] | survives |
| `v3b[minicoil-v1]/bm25s_linear` | same label | 0.1721 | +0.0547 (+47%) | [+0.0245, +0.0851] | 0.0338 | +0.0252 (+292%) | [+0.0127, +0.0401] | survives |
| `v3b[minicoil-v1]/learned_sparse` | same label | 0.2220 | +0.1046 (+89%) | [+0.0683, +0.1409] | 0.1399 | +0.1312 (+1521%) | [+0.1046, +0.1576] | survives |
| `v3b[minicoil-v1]/rrf` | same label | 0.2630 | +0.1456 (+124%) | [+0.1140, +0.1779] | 0.1112 | +0.1026 (+1189%) | [+0.0812, +0.1256] | survives |
| `v3b[minicoil-v1]/linear` | same label | 0.2008 | +0.0834 (+71%) | [+0.0519, +0.1154] | 0.0480 | +0.0394 (+456%) | [+0.0254, +0.0555] | survives |
| `v4a[rerank-3 over splade-pp]/hybrid_baseline` | same label | 0.2323 | +0.1149 (+98%) | [+0.0830, +0.1468] | 0.1390 | +0.1304 (+1511%) | [+0.1045, +0.1578] | survives |
| `v4a[rerank-3 over splade-pp]/rerank@20` | same label | 0.3122 | +0.1948 (+166%) | [+0.1564, +0.2332] | 0.2368 | +0.2282 (+2645%) | [+0.1999, +0.2570] | survives |
| `v4a[rerank-3 over splade-pp]/rerank@50` | same label | 0.4203 | +0.3029 (+258%) | [+0.2666, +0.3392] | 0.2795 | +0.2709 (+3140%) | [+0.2407, +0.3014] | survives |
| `v4a[rerank-3-lite over splade-pp]/hybrid_baseline` | same label | 0.2323 | +0.1149 (+98%) | [+0.0830, +0.1468] | 0.1390 | +0.1304 (+1511%) | [+0.1045, +0.1578] | survives |
| `v4a[rerank-3-lite over splade-pp]/rerank@20` | same label | 0.3093 | +0.1919 (+163%) | [+0.1529, +0.2309] | 0.2344 | +0.2258 (+2617%) | [+0.1963, +0.2567] | survives |
| `v4a[rerank-3-lite over splade-pp]/rerank@50` | same label | 0.4191 | +0.3017 (+257%) | [+0.2656, +0.3375] | 0.2619 | +0.2532 (+2935%) | [+0.2238, +0.2838] | survives |
| v3a headline: old `v3a/rrf` / new `v3a/rrf~bm25-bright-params` | stage headline, different configs | 0.1917 | +0.0743 (+63%) | [+0.0444, +0.1055] | 0.1083 | +0.0997 (+1155%) | [+0.0767, +0.1244] | survives |
| v3b headline: old `v3b[minicoil-v1]/rrf` / new `v3b[splade-pp]/rrf` | stage headline, different configs | 0.2630 | +0.1456 (+124%) | [+0.1140, +0.1779] | 0.1276 | +0.1190 (+1379%) | [+0.0949, +0.1459] | survives |
| v3c headline: old `v3c[voyage-context-4+minicoil-v1]/1024d_float32` / new `v3c[voyage-context-4+minicoil-v1]/1024d_float32~voyage-context-4_hybrid_minicoil-v1` | stage headline, different configs | 0.2630 | +0.1456 (+124%) | [+0.1140, +0.1779] | 0.1112 | +0.1026 (+1189%) | [+0.0812, +0.1256] | survives |
| v4a headline: old `v4a[rerank-3 over splade-pp]/rerank@50` / new `v4a[rerank-3 over splade-pp]/rerank@100` | stage headline, different configs | 0.4203 | +0.3029 (+258%) | [+0.2666, +0.3392] | 0.2970 | +0.2884 (+3342%) | [+0.2625, +0.3143] | survives |

Paired comparisons available on both slices (nDCG@10, A minus B):

| A | B | why | old diff | old 95% CI | new diff | new 95% CI | verdict |
|---|---|---|---|---|---|---|---|
| `v1` | `v0` | vs V0 | +0.0598 | [+0.0384, +0.0815] | +0.0053 | [-0.0014, +0.0131] | does not survive (unclear(+)) |
| `v2` | `v0` | vs V0 | +0.0663 | [+0.0378, +0.0951] | +0.0227 | [+0.0108, +0.0368] | survives |
| `v3b[splade-pp]/dense` | `v0` | vs V0 | +0.0663 | [+0.0378, +0.0951] | +0.0227 | [+0.0108, +0.0368] | survives |
| `v3b[splade-pp]/bm25s` | `v0` | vs V0 | +0.0248 | [-0.0116, +0.0611] | +0.0123 | [+0.0010, +0.0238] | old unclear(+) -> new gain |
| `v3b[splade-pp]/bm25s_rrf` | `v0` | vs V0 | +0.0743 | [+0.0444, +0.1055] | +0.0257 | [+0.0139, +0.0392] | survives |
| `v3b[splade-pp]/bm25s_linear` | `v0` | vs V0 | +0.0547 | [+0.0245, +0.0851] | +0.0252 | [+0.0127, +0.0401] | survives |
| `v3b[splade-pp]/learned_sparse` | `v0` | vs V0 | +0.0532 | [+0.0183, +0.0879] | +0.1306 | [+0.1057, +0.1579] | survives |
| `v3b[splade-pp]/rrf` | `v0` | vs V0 | +0.1149 | [+0.0830, +0.1468] | +0.1190 | [+0.0949, +0.1459] | survives |
| `v3b[splade-pp]/linear` | `v0` | vs V0 | +0.0708 | [+0.0423, +0.0990] | +0.0409 | [+0.0260, +0.0577] | survives |
| `v3b[minicoil-v1]/dense` | `v0` | vs V0 | +0.0663 | [+0.0378, +0.0951] | +0.0227 | [+0.0108, +0.0368] | survives |
| `v3b[minicoil-v1]/bm25s` | `v0` | vs V0 | +0.0248 | [-0.0116, +0.0611] | +0.0123 | [+0.0010, +0.0238] | old unclear(+) -> new gain |
| `v3b[minicoil-v1]/bm25s_rrf` | `v0` | vs V0 | +0.0743 | [+0.0444, +0.1055] | +0.0257 | [+0.0139, +0.0392] | survives |
| `v3b[minicoil-v1]/bm25s_linear` | `v0` | vs V0 | +0.0547 | [+0.0245, +0.0851] | +0.0252 | [+0.0127, +0.0401] | survives |
| `v3b[minicoil-v1]/learned_sparse` | `v0` | vs V0 | +0.1046 | [+0.0683, +0.1409] | +0.1312 | [+0.1046, +0.1576] | survives |
| `v3b[minicoil-v1]/rrf` | `v0` | vs V0 | +0.1456 | [+0.1140, +0.1779] | +0.1026 | [+0.0812, +0.1256] | survives |
| `v3b[minicoil-v1]/linear` | `v0` | vs V0 | +0.0834 | [+0.0519, +0.1154] | +0.0394 | [+0.0254, +0.0555] | survives |
| `v4a[rerank-3 over splade-pp]/hybrid_baseline` | `v0` | vs V0 | +0.1149 | [+0.0830, +0.1468] | +0.1304 | [+0.1045, +0.1578] | survives |
| `v4a[rerank-3 over splade-pp]/rerank@20` | `v0` | vs V0 | +0.1948 | [+0.1564, +0.2332] | +0.2282 | [+0.1999, +0.2570] | survives |
| `v4a[rerank-3 over splade-pp]/rerank@50` | `v0` | vs V0 | +0.3029 | [+0.2666, +0.3392] | +0.2709 | [+0.2407, +0.3014] | survives |
| `v4a[rerank-3-lite over splade-pp]/hybrid_baseline` | `v0` | vs V0 | +0.1149 | [+0.0830, +0.1468] | +0.1304 | [+0.1045, +0.1578] | survives |
| `v4a[rerank-3-lite over splade-pp]/rerank@20` | `v0` | vs V0 | +0.1919 | [+0.1529, +0.2309] | +0.2258 | [+0.1963, +0.2567] | survives |
| `v4a[rerank-3-lite over splade-pp]/rerank@50` | `v0` | vs V0 | +0.3017 | [+0.2656, +0.3375] | +0.2532 | [+0.2238, +0.2838] | survives |
| `v2` | `v1` | V2 vs V1 | +0.0065 | [-0.0181, +0.0317] | +0.0175 | [+0.0059, +0.0304] | old unclear(+) -> new gain |
| `v3b[splade-pp]/bm25s_rrf` | `v3b[splade-pp]/dense` | hybrid vs dense-only | +0.0080 | [-0.0185, +0.0345] | +0.0030 | [-0.0105, +0.0169] | old unclear(+) -> new unclear(+) |
| `v3b[splade-pp]/bm25s_linear` | `v3b[splade-pp]/dense` | hybrid vs dense-only | -0.0116 | [-0.0268, +0.0041] | +0.0025 | [-0.0016, +0.0072] | old unclear(-) -> new unclear(+) |
| `v3b[splade-pp]/rrf` | `v3b[splade-pp]/dense` | hybrid vs dense-only | +0.0486 | [+0.0183, +0.0787] | +0.0963 | [+0.0742, +0.1215] | survives |
| `v3b[splade-pp]/linear` | `v3b[splade-pp]/dense` | hybrid vs dense-only | +0.0046 | [-0.0101, +0.0185] | +0.0182 | [+0.0102, +0.0280] | old unclear(+) -> new gain |
| `v3b[minicoil-v1]/bm25s_rrf` | `v3b[minicoil-v1]/dense` | hybrid vs dense-only | +0.0080 | [-0.0185, +0.0345] | +0.0030 | [-0.0105, +0.0169] | old unclear(+) -> new unclear(+) |
| `v3b[minicoil-v1]/bm25s_linear` | `v3b[minicoil-v1]/dense` | hybrid vs dense-only | -0.0116 | [-0.0268, +0.0041] | +0.0025 | [-0.0016, +0.0072] | old unclear(-) -> new unclear(+) |
| `v3b[minicoil-v1]/rrf` | `v3b[minicoil-v1]/dense` | hybrid vs dense-only | +0.0793 | [+0.0517, +0.1078] | +0.0799 | [+0.0597, +0.1003] | survives |
| `v3b[minicoil-v1]/linear` | `v3b[minicoil-v1]/dense` | hybrid vs dense-only | +0.0172 | [-0.0002, +0.0351] | +0.0167 | [+0.0098, +0.0244] | old unclear(+) -> new gain |
| `v4a[rerank-3 over splade-pp]/rerank@20` | `v4a[rerank-3 over splade-pp]/hybrid_baseline` | rerank vs own first stage | +0.0799 | [+0.0558, +0.1036] | +0.0978 | [+0.0752, +0.1201] | survives |
| `v4a[rerank-3 over splade-pp]/rerank@50` | `v4a[rerank-3 over splade-pp]/hybrid_baseline` | rerank vs own first stage | +0.1880 | [+0.1549, +0.2210] | +0.1405 | [+0.1129, +0.1673] | survives |
| `v4a[rerank-3-lite over splade-pp]/rerank@20` | `v4a[rerank-3-lite over splade-pp]/hybrid_baseline` | rerank vs own first stage | +0.0770 | [+0.0562, +0.0980] | +0.0954 | [+0.0729, +0.1179] | survives |
| `v4a[rerank-3-lite over splade-pp]/rerank@50` | `v4a[rerank-3-lite over splade-pp]/hybrid_baseline` | rerank vs own first stage | +0.1868 | [+0.1579, +0.2165] | +0.1229 | [+0.0977, +0.1478] | survives |

