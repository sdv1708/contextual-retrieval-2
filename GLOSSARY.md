# Contextual Retrieval 2.0

A reproducible retrieval-benchmarking suite that incrementally evolves Anthropic's Contextual Retrieval workflow with 2026–2027 search mechanics, embedding architectures, reranking, and adaptive retrieval, evaluated across quality, latency, memory, and cost.

## Language

### Evaluation Structure

**Benchmark Slice**:
A named evaluation dataset (such as Direct Codebase or Reasoning) containing a **Corpus** and a set of **Queries** scored independently to expose where each **Stage** helps or hurts.
_Avoid_: Dataset, split, test suite

**Corpus**:
The complete set of source **Documents** indexed for a single **Benchmark Slice**.
_Avoid_: Knowledge base, database, collection

**Document**:
An original source unit (such as a code file or technical guide page) prior to segmentation into **Chunks**.
_Avoid_: Record, item, file

**Chunk**:
A bounded segment of a **Document** that serves as the atomic unit of indexing, retrieval, and relevance scoring.
_Avoid_: Passage, snippet, segment, block

**Query**:
A single evaluation question belonging to a **Benchmark Slice**, paired with one or more **Golden Chunks** or **Golden Documents**.
_Avoid_: Prompt, question, search term

**Golden Chunk**:
A ground-truth **Chunk** ID pre-labeled as containing the evidence required to answer a **Query** in a chunk-level **Benchmark Slice**.
_Avoid_: Target, label, ground truth

**Golden Document**:
A ground-truth parent **Document** ID pre-labeled as containing the evidence required to answer a **Query** in a document-level **Benchmark Slice**.
_Avoid_: Target doc, gold page

**Relevance Unit**:
The canonical ID scored by the evaluation harness for a **Benchmark Slice**—either a **Chunk** ID directly (Direct Codebase slice) or a deduplicated parent **Document** ID ranked by its highest-scoring **Chunk** (Reasoning slice).
_Avoid_: Eval ID, scoring key

**Stage**:
One versioned step in the incremental retrieval ladder (`V0`, `V1`, ...) that introduces or swaps a single retrieval component so its isolated effect can be measured against prior **Stages**.
_Avoid_: Level, iteration, experiment, pipeline version

### Retrieval & Search Mechanics

**Contextualized Chunk**:
A **Chunk** enriched with situational awareness from its parent **Document**, either via prepended LLM-generated text or natively via a document-aware embedding model.
_Avoid_: Enriched passage, augmented chunk

**Dense Vector**:
A continuous fixed-length embedding capturing the semantic meaning of a **Chunk** or **Query**, optionally truncated (Matryoshka) or compressed (quantized).
_Avoid_: Semantic vector, embedding array

**Sparse Vector**:
A high-dimensional term-weight representation of a **Chunk** or **Query** (from lexical BM25 or learned expansion like SPLADE) used for keyword-sensitive matching.
_Avoid_: Keyword index, lexical vector

**Fusion Strategy**:
The ranking rule (such as Reciprocal Rank Fusion or Weighted Linear Fusion) that merges separate **Dense Vector** and **Sparse Vector** search results into a single **Candidate Pool**.
_Avoid_: Hybrid combiner, score blender

**Candidate Pool**:
The top-$N$ **Chunks** returned by first-stage search before second-stage scoring or adaptive escalation.
_Avoid_: Initial hits, rough results, pre-rerank list

**Compressed Index**:
A vector index storing reduced-precision (`int8` or `binary`) or truncated **Dense Vectors**, paired with oversampling and full-precision rescoring to cut memory while preserving recall.
_Avoid_: Quantized DB, shrunk index

**Reranker**:
A second-stage scorer that jointly inspects a **Query** alongside each **Chunk** in the **Candidate Pool** to promote the strongest evidence into the final top-$k$.
_Avoid_: Rescorer, second-stage model

### Adaptive Retrieval & Caching

**Confidence Gate**:
A deterministic decision rule evaluated on the **Reranker**'s top scores and score margin to classify a **Query** as confident (return immediately) or uncertain (trigger an **Escalation Loop**).
_Avoid_: Uncertainty trigger, fallback check

**Escalation Loop**:
A bounded single-hop adaptive search pass triggered by the **Confidence Gate** that diagnoses missing concepts from weak initial hits, generates targeted sub-queries, re-searches the index, and reranks the merged **Candidate Pool**.
_Avoid_: Agent retry, fallback loop, multi-hop search

**Artifact Cache**:
A local content-hashed store of expensive external outputs (LLM contexts, **Dense Vectors**, **Sparse Vectors**, **Reranker** scores) ensuring identical inputs are computed once and replayed deterministically across experiments.
_Avoid_: Temp folder, memo store
