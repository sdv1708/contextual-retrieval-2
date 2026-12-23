# Deduplicate chunks to parent documents by max score on document-level slices

For Slice 1 (Anthropic codebases), retrieval metrics score exact retrieved chunk IDs against `Golden Chunk` IDs for a 1:1 comparison with Anthropic's cookbook. For Slice 2 (`BRIGHT/pony` `long_documents`), where ground truth is parent-document level (`gold_ids_long`), retrieved chunks are collapsed to unique parent `Document` IDs using each document's highest-scoring chunk before computing `NDCG@10`, `Recall@5/10`, and `MRR@10`.

## Considered Options

- **Raw chunk scoring without deduplication on Slice 2**: Simpler to implement, but allows a single long document with multiple retrieved chunks to occupy several top-10 slots, distorting both `NDCG@10` and `Recall@10`.

## Consequences

- First-stage search and reranking still operate on fine-grained chunks across both slices; only the final evaluation projection maps Slice 2 chunks to their parent `Relevance Unit`.
- When Slice 2 requests top-10 documents, the retriever fetches enough chunks (e.g., top-30+ candidates) before deduplication so 10 distinct parent documents are reliably evaluated.
