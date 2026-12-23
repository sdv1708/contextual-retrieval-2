# Two-slice benchmark combining direct codebase lookup and BRIGHT reasoning

We will evaluate every retrieval stage on two distinct benchmark slices: Anthropic's public codebase evaluation set (direct lookup) and a compact coding/technical subset of the BRIGHT benchmark (reasoning-intensive retrieval). Replicating only Anthropic's codebase set makes modern 2026–2027 upgrades like instruction-aware reranking and adaptive query escalation hit an accuracy ceiling where their value is invisible, whereas a two-slice design preserves a direct 1:1 comparison against Anthropic's published baseline while proving real gains on harder queries where surface similarity fails.

## Considered Options

- **Anthropic codebase set only**: Fastest to index and cleanest 1:1 replication, but too easy to differentiate modern rerankers and adaptive retrieval loops.
- **Custom hand-curated domain corpus**: High domain specificity, but spending 1–2 days synthesizing and auditing ground-truth labels would squeeze the 1-week build budget and reduce external comparability.

## Consequences

- Every pipeline stage, disk cache, metric table, and Pareto chart must report Slice 1 and Slice 2 separately (never only an unweighted average).
- Ingestion and caching abstractions must handle both pre-chunked inputs (Anthropic's JSON) and raw documents (BRIGHT).
