# Use BRIGHT pony long_documents split to preserve parent-document context

For Slice 2 (reasoning-intensive retrieval), we will index the `long_documents` split of `BRIGHT/pony` (~217 full Pony language documentation pages, chunked with parent document links intact) rather than the default 7,894 pre-split `documents` passages. Both Anthropic's Contextual Retrieval (V1) and native contextual embeddings (V2) depend on having a real parent document surrounding each chunk; indexing orphan passages from the default split would handicap contextualization while inflating LLM ingestion calls by roughly 5x.

## Considered Options

- **Default BRIGHT `pony` `documents` split (7,894 passages)**: Matches the standard BRIGHT leaderboard corpus directly, but lacks parent-document structure for testing contextual chunking honestly.
- **Other BRIGHT splits (`stackoverflow`, `leetcode`)**: Similar reasoning difficulty, but larger corpora or missing `long_documents` parent pages.

## Consequences

- Benchmark scores on Slice 2 are directly comparable across our own stages (`V0`–`V5`) and clearly labeled as `BRIGHT/pony (long_documents)` rather than conflated with the default short-passage leaderboard.
- Chunk-level retrieval maps retrieved chunks back to parent `gold_ids_long` (or document-level golden IDs) during scoring, which must be defined explicitly in the evaluation harness.
