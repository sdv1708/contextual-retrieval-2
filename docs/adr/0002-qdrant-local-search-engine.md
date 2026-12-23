# Local Qdrant as the unified search engine for dense, sparse, and compressed indexing

We will use Qdrant in local mode as our single search and indexing engine rather than replicating Anthropic's pickled NumPy arrays plus a separate Elasticsearch cluster. This lets us benchmark real production search mechanics—hybrid dense + sparse (BM25S / SPLADE), RRF vs. weighted score fusion, and Matryoshka + int8/binary quantization with oversampling and rescoring—inside one lightweight, reproducible Python setup without Docker/JVM Elasticsearch overhead.

## Considered Options

- **Pickled NumPy + Elasticsearch (Anthropic original)**: Faithful to the 2024 notebook, but splits search across toy brute-force NumPy and heavy Elasticsearch ops while omitting modern vector quantization mechanics.
- **Pure Python/NumPy from scratch**: Maximizes raw algorithmic transparency, but omits real HNSW and production quantization index behavior and adds unnecessary build time inside a 1-week budget.

## Consequences

- Index memory measurements reflect real vector-index storage and quantization configurations rather than raw Python object sizes.
- All stages share a uniform retrieval interface backed by Qdrant collections, keeping latency comparisons apples-to-apples.
