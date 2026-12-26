# Slice 2 Study Guide — Reasoning Benchmark & Chunking Experiments

This is a plain-English study guide covering what we built in Issue #2 (`BRIGHT/pony`) and what we learned from testing 3 alternative chunking strategies against our Stage `V0` baseline.

> **Decision**: We kept the original raw `V0` baseline (`0.1174` NDCG@10) in the main codebase so every upcoming stage (`V1`–`V5`) is tested on the exact same unchanged chunks. The 3 chunking experiments below were run as a separate side study to understand *why* raw dense search struggled and what chunking can—and cannot—fix.

---

## 1. Quick Context: What We Built in Issue #2

In Issue #1 (`Direct Codebase`), simple dense vector search (`voyage-4`) already found the right answer **91.8%** of the time in the top 10 (`NDCG@10 = 0.8053`). That is so high that future upgrades (contextual search, hybrid search, rerankers, query rewriting) wouldn't have much room to prove their value.

So in Issue #2, we added a much harder second test set: **`BRIGHT/pony` (`long_documents`)**.

- **The corpus**: `577` full documentation and source-code pages for the Pony programming language (ranging from `54` characters to `108,909` characters long).
- **The queries**: `112` real coding problems in Pony. Each problem needs an average of **~7 different documentation pages** (mostly tutorials on variables, loops, operators, and methods) to solve.
- **How we split them (`V0` baseline)**: Because these are full raw pages (unlike Slice 1, which came pre-split), we cut them into **`1,600`-character pieces with `200` characters of overlap** at paragraph/line/word breaks (`1,827` chunks total). Every chunk remembers which parent document it came from.
- **How we score them (Best-Chunk-Per-Document rule)**: Because ground truth is at the *document* level, if 4 chunks from the same long page show up in search results, we collapse them into **1 document** using its **highest-scoring chunk** (often called **MaxP** in search). We also fetch `50+` chunks first (and expand automatically if needed) so we always get **10 different documents** to score.

---

## 2. Why Baseline `V0` Scored So Low (`0.1174` NDCG@10)

On `Direct Codebase`, `V0` got **`0.8053`**. On `BRIGHT/pony`, the exact same model got **`0.1174`**—and **55 out of 112 queries (49%) got a complete zero** in the top 10.

Two completely different things were dragging it down:

1. **Dirty scraped data**: `136` source-code files in `BRIGHT/pony` had HTML line-number columns pasted at the top of the file like this:
   ```text
   file_path.pony

   1
   2
   3
   ...
   418
   419use "time"
   ```
   That giant wall of numbers (`1` to `419`) plus `use "time"` fooled the embedding model! For **Query 1** (*"count the number of leap years between 1 and a given year"*), `V0` ranked `file_path.pony` **#1** and filled all 10 slots with irrelevant source files.
2. **A real reasoning gap**: Even with clean text, a user asking *"format `1000` into `'1,000'`"* doesn't mention *"loops"*, *"variables"*, or *"modulo operators"*. Simple word/vector similarity chases pages containing the words `"format"` and `"string"` instead of the basic Pony tutorials needed to write the solution.

---

## 3. The 4-Way Chunking Experiment

We tested **3 alternative strategies** against our raw `V0` baseline, keeping everything else identical (same `577` documents, same `112` queries, same `voyage-4` embeddings, same cosine similarity, same best-chunk-per-document scoring):

- **Baseline (`V0`)**: Raw text as-is, split into `1,600`-char chunks (`200` overlap).
- **Strategy 1 — Clean Noise Only (`Gutter-Clean`)**: Strip the scraped `1, 2, 3...` line-number walls and extra blank lines, then run the exact same `1,600 / 200` split.
- **Strategy 2 — Smart Structure Splits (`Header-Aware`)**: Clean the noise, split on Markdown headings (`#`, `##`), API headings (`¶`), and Pony code definitions (`class`, `fun`), keep code blocks together, and repeat the section heading at the top of every chunk (e.g., `# Control Structures > ## Conditionals`).
- **Strategy 3 — Small Chunks + File Labels (`Metadata-Small`)**: Clean the noise, cut into smaller `800`-char chunks (`100` overlap), and stamp a short label at the top of each chunk from the filename (e.g., `Document: Pony/4_control-structures.txt (Pony Tutorial)`).

### Plain-English Metric Refresher
- **NDCG@10**: Overall ranking quality in the top 10 (higher = more right documents, ranked closer to #1).
- **Recall@5 / Recall@10**: What fraction of *all* needed documents made it into the top 5 or top 10.
- **MRR@10**: How high the *first* right document ranked (`1.0` = rank #1, `0.5` = rank #2, `0.2` = rank #5).

### Results Table

| Strategy | Total Chunks | NDCG@10 (vs V0) | Recall@5 | Recall@10 | MRR@10 | Queries Scoring 0 | Est. Cost | Tutorials in Top 10* |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **V0 Baseline** (Raw `1600/200`) | 1,827 | 0.1174 | 0.0764 | 0.1376 | 0.2125 | 55 (49%) | \$0.047 | 22.6% |
| **S1: Gutter-Clean** (Clean `1600/200`) | **1,739** | **0.2054 (+75%)** | **0.1366** | **0.2468** | **0.3196** | **24 (21%)** | \$0.043 | **48.1%** |
| **S2: Header-Aware** (`1600` + headings) | 2,095 | 0.1584 (+35%) | 0.1053 | 0.1749 | 0.2972 | 31 (28%) | **\$0.038** | 40.4% |
| **S3: Metadata-Small** (`800` + file label) | 3,339 | 0.1556 (+33%) | 0.1060 | 0.1806 | 0.2701 | 33 (29%) | \$0.045 | 36.2% |

*\*In `BRIGHT/pony`, **81%** of all right answers are tutorial pages, and only **6%** are raw source-code files. Yet in raw `V0`, noisy source-code files took up **63.3%** of all top-10 results!*

**Win/Loss vs. V0 (`112` queries):**
- **S1 (`Gutter-Clean`)**: Helped `67` queries, hurt only `9`, rescued `31` from zero, and dropped **`0`** to zero. It beat `S2` on `61` vs `30` queries and beat `S3` on `64` vs `30` queries.
- **S2 (`Header-Aware`)**: Helped `56`, hurt `24`, rescued `30` from zero, dropped `6` to zero.
- **S3 (`Metadata-Small`)**: Helped `58`, hurt `29`, rescued `33` from zero, dropped `11` to zero.

---

## 4. The 4 Big Lessons to Remember

### Lesson 1: Clean your data before building fancy chunkers
Most people assume fancy structure-aware chunking or smaller chunks will win. Here, the **simplest change**—deleting `135,368` characters of scraped HTML line numbers—gave a **+75% relative jump in NDCG@10** (`0.1174 → 0.2054`), cut zero-score queries by more than half (`55 → 24`), caused **zero** drops to `0.0`, and **lowered embedding cost by 8.5%**.

Why? Garbage text doesn't just waste tokens—it creates weird embedding vectors that act like magnets for unrelated queries (`src-*` files dropped from `63.3%` of top-10 results down to `24.6%`).

### Lesson 2: Smaller chunks are NOT always better (the "extra lottery tickets" problem)
It sounds intuitive that smaller chunks (`800` chars in `S3`, or splitting on every heading in `S2`) make vectors sharper. Here, both `S2` and `S3` did **worse** than plain `1,600`-char `S1` (`0.158` and `0.156` vs. `0.205`).

Two reasons why:
1. **Breaking apart explanations**: Cutting a tutorial at `800` characters splits an explanation from its code example.
2. **Extra lottery tickets for noisy files**: Because each document is ranked by its *single best-matching chunk*, turning `1,739` chunks into `3,339` chunks gives hundreds of irrelevant source/API files **twice as many chances** to accidentally match a query. Sure enough, source/API files climbed back up to `60%–64%` of top-10 results in `S2` and `S3` (vs. `52%` in `S1`).

### Lesson 3: Mechanical headers/filenames can accidentally backfire
During `S2`, we ran into a great real-world trap: at first, the script stamped the filename (like `file_path.pony`) onto every source-code chunk. That single prefix **crashed `NDCG@10` from `0.1584` down to `0.1093`** (worse than raw `V0`!).

Why? Every single query in `BRIGHT/pony` starts with *"I will use the programming language pony."* Adding `.pony` to source-code chunks tricked the embedding model into thinking irrelevant `.pony` files matched the word *"pony"* in every query! Once we removed `.pony`, `NDCG@10` jumped right back to `0.1584`.

Similarly, in `S3`, stamping `Document: Pony/...` onto small `800`-char chunks ate up 10–15% of each chunk with repetitive boilerplate, diluting the real meaning of the text (for example, Query `103` dropped from `0.6664` in `S1` to `0.1078` in `S3`).

**Key takeaway**: Mechanical metadata prefixes can add bias or noise; real **semantic context** (explaining *what* the chunk teaches and *when* it's useful, which we will test in `V1` and `V2`) is very different from stamping a raw filename.

### Lesson 4: Chunking has a hard ceiling—it cannot bridge a reasoning gap
Look at **Query 2** (*"convert an integer like `1000` into `'1,000'`"*):
- `V0`: **`0.0000`**
- `S1` (`Gutter-Clean`): **`0.0000`**
- `S2` (`Header-Aware`): **`0.0000`**
- `S3` (`Metadata-Small`): **`0.0000`**

Every single chunking strategy failed completely because all 4 still retrieved `format-Format` and `src-builtin-string` instead of the basic Pony tutorials (`4_control-structures`, `1_variables`, `2_primitives`, `2_ops`).

No chunk size or boundary tweak can teach a basic embedding model to **reason** through a coding problem. That is why the rest of this project (`V1`–`V5`) moves beyond chunking:
- **`V1` / `V2` (Contextual Retrieval)**: Add real meaning/context to each chunk so tutorials and internal source files are clearly distinguished.
- **`V3` (Hybrid Search)**: Combine semantic vectors with exact keyword/sparse search.
- **`V4` (Rerankers, especially `gpt-5.2`)**: Read the query and candidate chunks together and *reason* about which docs actually solve the problem.
- **`V5` (Adaptive Escalation)**: When the retriever isn't confident, rewrite the hard coding problem into targeted sub-queries (like *"Pony modulo operator"*, *"Pony while loops"*) and search again.

---

## 5. Short Stories You Can Quote in Interviews

- **Query 1 (The Dirty-Data Trap)**: Asked to count leap years between `1` and `N`. Raw `V0` ranked `file_path.pony` #1 because its first chunk was literally scraped line numbers `1..419` + `use "time"`. Cleaning line numbers rescued the real tutorial (`4_control-structures.txt`) into the top 5 across all 3 experiments (rank #1 in `S3`, rank #3 in `S1`).
- **The `.pony` Prefix Bug**: Adding `<filename>.pony` to chunks accidentally tanked NDCG@10 (`0.158 → 0.109`) because every query mentioned the word *"pony"*. Removing `.pony` fixed it immediately—great proof of why you always measure ablations instead of assuming metadata helps.
- **Query 2 (Why Chunking Isn't Enough)**: Integer-to-comma-string formatting scored `0.0` across all 4 chunking approaches because embeddings matched *"format"* and *"string"* instead of reasoning about loops and operators.

---

## 6. Interview Q&A Cheat Sheet

**Q: "How do you pick a chunking strategy for a RAG system?"**
> *"I start with a simple, deterministic baseline—like `1,600`-character recursive splits with `200`-character overlap—and inspect actual failing chunks before tuning anything complex. In my benchmark on Pony documentation, just inspecting a few failing chunks exposed scraped HTML line-number walls (`1..419`) that were hijacking 63% of top-10 results. Cleaning that noise jumped NDCG@10 by +75% and cut cost by 8.5%, beating both header-aware chunking and smaller 800-character chunks."*

**Q: "Don't smaller chunks usually improve vector search accuracy?"**
> *"Not automatically—especially when you score at the document level using each document's best-matching chunk (MaxP). When we shrank chunks from `1,600` to `800` characters, the chunk count nearly doubled (`1,739 → 3,339`). That split up multi-paragraph tutorials and gave noisy source-code files twice as many 'lottery tickets' to hit a false-positive match, dropping NDCG@10 from `0.205` down to `0.156`."*

**Q: "Should you prepend filenames or headers to every chunk?"**
> *"Only if you test it carefully. Mechanical prefixes can introduce hidden keyword bias. In our experiments, prepending `<file>.pony` to source chunks actually hurt NDCG@10 (`0.158 → 0.109`) because every user query contained the word 'pony', artificially boosting irrelevant source files. If you add context, short semantic summaries (like Anthropic's Contextual Retrieval) work much better than raw filenames."*

**Q: "If cleaning the data improved V0 by +75%, why didn't you merge it into the main benchmark?"**
> *"Because this project is a controlled ablation across Stages `V0` through `V5`. If I keep the raw dataset unchanged from start to finish, every stage is strictly comparable and we can also test how well later stages—like LLM contextualization and reasoning rerankers—handle messy real-world documents without hand-written cleaning rules."*

**Q: "When does chunking stop helping, and what do you do next?"**
> *"Chunking helps when the right words are already in the document and just got buried or cut awkwardly. It hits a wall when the query asks a problem whose wording doesn't match the answer—like our integer-formatting coding question that scored `0.0` under all 4 chunkers. To solve that, you need reasoning-aware rerankers or a confidence-gated query-rewriting step that translates the problem into the concepts you actually need to search for."*
