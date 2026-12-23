# Confidence-gated single-hop escalation over open multi-turn agent loops

Stage V5 will gate adaptive retrieval behind a deterministic confidence check (top-1 reranker score threshold and top-1-to-top-5 score margin) and cap escalation to a single reasoning rewrite / sub-query decomposition hop rather than running an unconstrained multi-turn ReAct agent. This preserves sub-second latency on straightforward queries while still rescuing reasoning-heavy queries, and lets us plot an interpretable threshold Pareto curve (% of queries escalated vs. NDCG@10 gain and p95 latency).

## Considered Options

- **Unconstrained multi-turn ReAct agent (up to 3+ hops)**: Higher theoretical recall on extreme multi-hop questions, but introduces high p95 latency variance, unpredictable API spend, and harder-to-debug ablation attribution.
- **HyDE (Hypothetical Document Embeddings)**: Strong for vocabulary mismatch, but less interpretable than diagnosing weak top-3 results and issuing targeted sub-queries on technical documentation.

## Consequences

- Every V5 evaluation run logs `escalation_rate`, `rescued_queries`, and `regressed_queries` alongside overall NDCG@10 and p95 latency.
- Confidence thresholds are tuned strictly as a transparent sweep on the Pareto report rather than hidden magic numbers.
