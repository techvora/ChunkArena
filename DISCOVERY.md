# ChunkArena: Discovery Document

## One-Paragraph Summary

ChunkArena is a controlled-variable benchmark that compares seven text chunking strategies (`fixed_size`, `overlapping`, `recursive`, `sentence`, `paragraph`, `header`, `semantic`) on the same corpus, the same golden dataset of 27 questions, and the same retrieval pipeline. For each chunking method, four retrieval techniques are tested: dense vector search, hybrid (dense + BM25 with RRF), and both reranked with a cross-encoder. The benchmark measures 16 metrics across three categories: retrieval rank metrics (Hit, MRR, Precision, nDCG, Recall, Avg Rank), structural metrics (Redundancy, Boundary Ratio, Token Cost), and RAG-quality embedding proxies (Context Relevance, Faithfulness, Answer Correctness). Results are aggregated per (method, technique) pair, scored with a weighted composite metric, and written to a single Excel report (Experiment Matrix, Raw Results, Heatmap sheets). The corpus is a Central Banks PDF normalized into 100 atomic units (headings, paragraphs, images) totaling ~5,400 words. Execution is deterministic, reproducible, and fully parameterized via `config.py`.

---

## System Map: Input → Output

### Stage 1: Extraction (PDF → Markdown)
**File:** `scripts/run_extraction.py` (execution not traced in detail, but configured to run before normalization)

Raw PDF (`data/raw/Central_banks.pdf`) is converted to markdown by an extraction pipeline (likely via pypdf or similar; implementation not examined). Output goes to `data/bronze/extracted/`. This stage is upstream of the main benchmarking pipeline and its logic is not modeled here.

### Stage 2: Normalization (Markdown → Atomic Units)
**File:** `scripts/run_normalization.py`

Markdown is decomposed into atomic units: typed objects (heading, paragraph, image, table, formula) with `id`, `type`, `level` (for headings), `content`, and `position`. Example: `{"id": "sec_1", "type": "heading", "level": 2, "content": "Central banks", "position": 0}`. Output: `data/silver/normalized/Central_banks.json` (100 units, ~5,400 total words). All downstream chunkers read this same JSON file.

### Stage 3: Chunking (Atomic Units → Chunks)
**File:** `scripts/run_chunking.py`; logic in `src/chunkarena/chunking/`

For each of seven methods in `CHUNK_METHODS`, the runner:
1. Calls `chunk_normalized_documents(units, method, **kwargs)` from the registry in `chunking/__init__.py`.
2. Each chunker first calls `reconstruct_text_and_metadata(units)` to flatten the atomic units into a single markdown string (with heading prefixes, paragraph breaks, image/table placeholders) and builds a character-offset map so chunks can be traced back to source units.
3. Applies the method-specific splitting logic.
4. For each emitted chunk, calls `find_metadata_for_chunk()` to recover which source units it covers.
5. Writes one JSON file per method: `data/gold/chunks/Central_banks/chunks_<method>.json`.

**Chunking Methods & Parameters:**

| Method | Splitter | Parameters | Output Pattern |
|--------|----------|------------|-----------------|
| `fixed_size` | `RecursiveCharacterTextSplitter` | `chunk_size=1000`, `overlap=0`, separators `["\n\n", "\n", " ", ""]` | No overlap; balanced char count |
| `overlapping` | `RecursiveCharacterTextSplitter` | `chunk_size=1000`, `overlap=300`, same separators | 30% overlap (300 of 1000 chars) |
| `recursive` | `RecursiveCharacterTextSplitter` | `chunk_size=1000`, `overlap=300`, richer separators `["\n\n", "\n", ". ", "! ", "? ", "; ", ", ", " ", ""]` | Cuts at sentence/clause boundaries when possible |
| `sentence` | NLTK Punkt tokenizer + grouping | `sentences_per_chunk=3` | Groups consecutive sentences; highly variable length |
| `paragraph` | No splitter (filter only) | None | One chunk per paragraph unit from normalizer |
| `header` | `MarkdownHeaderTextSplitter` | Split on H1, H2, H3 (from markdown prefixes) | One chunk per markdown section; variable length |
| `semantic` | LangChain `SemanticChunker` | Embedding model: BGE-M3; breakpoint: percentile; threshold: dynamic | Cuts at semantic breaks in text |

All methods emit chunks with structure: `{"chunk_id": "prefix_i", "text": "...", "metadata": {...}}`

### Stage 4: Indexing (Chunks → Qdrant Collections)
**File:** `src/chunkarena/indexing/qdrant_store.py` (not examined in detail; assumed to run before evaluation)

Each chunk set is indexed into a Qdrant collection:
- Collection name derived automatically: `{dataset}_{method_prefix}_v{version}` (e.g., `central_banks_semantic_v3`)
- Embeddings: BGE-M3 (1024-dim, normalized), precomputed and stored in Qdrant
- BM25 index built as a parallel index for hybrid retrieval (built in-memory during evaluation in `chunk_store.py`)
- Qdrant host/port: configurable (default localhost:6333)

### Stage 5: Evaluation (Queries → Retrieval → Metrics)
**File:** `scripts/run_evaluation.py` → `src/chunkarena/evaluation/runner.py`

**5.1 Load Golden Dataset**
Data loader reads `data/gold/golden_dataset/Central_banks.xlsx` (27 rows). Schema:
- `Question`: query text
- `Golden Answer`: reference answer (used by RAG proxies)
- `Facts`: semicolon-separated list of key facts/spans (tokenized to `gold_spans` for metric computation)
- Other columns: metadata (Domain, Topic, Document Section, Question_type, Keywords, SOURCE DOC PATH) — loaded but not used by metrics

Output: List of dicts with `{"id": int, "question": str, "gold_spans": list[str], "gold_answer": str}`

**5.2 Load Chunks and Build Indexes**
For each method in `CHUNK_METHODS`:
- Load chunks from JSON file
- Build in-memory chunk cache: `all_chunks_cache[method] = (all_ids, all_texts)`
- Build BM25 index from chunk texts (on lowercased word tokens)
- Query embeddings are cached on first use

**5.3 Compute Chunk Quality Stats (Query-Independent)**
For each method, compute:
- `num_chunks`: count of chunks
- `avg_words`, `std_words`, `min_words`, `max_words`, `median_words`: word-count distribution
- `boundary_ratio`: fraction of chunks ending in `.!?` punctuation (regex `[.!?][\"']?\s*$`)
- `collection_redundancy`: mean pairwise cosine similarity over a seeded random sample of 300 chunks (Seed: 42)

Output: Row per method in `chunk_stats` dataframe.

**5.4 Main Evaluation Loop**
For each method, for each question, for each technique:

1. **Embedding the query:** `q_emb = get_embedding(query)` (cached, uses BGE-M3)

2. **Dense search** (`RETRIEVAL_K=50`): Query embedding → Qdrant `query_points()` → top-50 ids+texts; result cached

3. **Hybrid search** (`RETRIEVAL_K=50`, `HYBRID_CAND_K=100`):
   - Dense top-100 (cache-served)
   - BM25 top-100 (query tokens against index)
   - Reciprocal Rank Fusion: `score = sum(1 / (60 + rank))` across both sources
   - Final: top-50 RRF-fused ids
   - Note: Honest hybrid cost = dense time + BM25+RRF time

4. **Reranking** (cross-encoder, `FINAL_K=5`):
   - MS-MARCO MiniLM scores all `(query, chunk_text)` pairs
   - Top-5 by cross-encoder score
   - Cache key includes technique tag ("dense" vs "hybrid") to prevent collision

5. **Four Technique Results:**
   - `dense`: top-5 from dense search (no rerank)
   - `dense_rerank`: top-5 from dense, then reranked
   - `hybrid`: top-5 from hybrid (no rerank)
   - `hybrid_rerank`: top-5 from hybrid, then reranked

6. **Metric Computation** (for each technique result):

   | Metric | Input | Computation |
   |--------|-------|-------------|
   | **Hit@K** | `chunks[:5]`, `gold_spans` | Binary: 1 if any chunk is relevant to ANY gold span, else 0 |
   | **MRR** | `chunks[:5]`, `gold_spans` | Reciprocal of rank of first relevant chunk; 0 if none relevant |
   | **Precision@K** | `chunks[:5]`, `gold_spans` | Fraction of top-5 chunks that are relevant to ANY gold span |
   | **nDCG@K** | `chunks[:5]`, `gold_spans` | DCG (1 / log2(rank + 2) for relevant chunks) / IDCG (ideal DCG with min(|gold_spans|, 5) relevant items) |
   | **Recall@K** | `chunks[:5]`, `gold_spans` | Fraction of gold spans that are individually covered by at least one chunk in top-5. For each span, check if ANY chunk in top-5 is relevant to that span alone. |
   | **Avg Rank** | `chunks[:5]`, `gold_spans` | Mean rank of relevant chunks; includes miss_rate as companion (computed but not always reported) |
   | **Redundancy** | `chunks[:5]` | Mean pairwise cosine similarity (upper triangle) among top-5 chunk embeddings |
   | **Boundary** | `chunks[:5]` | Fraction of top-5 chunks ending in `.!?` punctuation |
   | **Token Cost** | `chunks[:5]` | Sum of token counts (tiktoken `cl100k_base`) across top-5 chunks, then averaged across questions |
   | **Latency** | N/A | Wall-clock milliseconds per retrieval call (dense, hybrid, rerank separately; honest hybrid includes dense cost) |
   | **Context Relevance** | `query`, `chunks[:5]` | Mean cosine similarity between query embedding and each chunk embedding |
   | **Faithfulness** | `chunks[:5]`, `gold_answer` | Mean cosine similarity between each chunk embedding and gold answer embedding |
   | **Answer Correctness** | `chunks[:5]`, `gold_spans` | For each gold span, max cosine similarity to any chunk; then mean across spans |

   **Relevance Predicate (`is_relevant(chunk, gold_spans)`):**
   - Return True if either:
     1. Any gold span is a case-insensitive substring of the chunk (extracted ground truth), OR
     2. Chunk embedding has cosine similarity ≥ `SOFT_THRESHOLD` (0.72 default, BGE-M3 tuned on banking domain) to at least one gold span embedding
   - Result is memoized per (chunk, tuple(gold_spans))

   **Composite Score:**
   - Weighted combination: `0.30 × nDCG@5 + 0.25 × MRR + 0.20 × Hit@5 + 0.15 × Recall@5 + 0.10 × Precision@5`
   - Weights asserted to sum to 1.0 at config import time (will raise ValueError if drifted)

7. **Per-Query Result Row:**
   Appended to `raw_results` dataframe (757 rows total: 27 questions × 7 methods × 4 techniques ≈ 756, plus 1 extra = 757 reported)

   Columns: `method`, `technique`, `question_id`, `question`, and the 13 metric values above (excluding Avg Rank and Boundary which are computed but not always surfaced).

**5.5 Aggregation & Ranking**
Group `raw_results` by `(method, technique)` and compute mean of each metric. Result: 28 rows (7 methods × 4 techniques). Add:
- `composite_score`: weighted sum of 5 metrics
- Per-metric `*_verdict`: Good/Moderate/Poor threshold labels (thresholds in `config.THRESHOLDS`)
- `rank`: 1–28 based on descending composite score

**5.6 Excel Report Generation**
Build `benchmark_report_Central_banks.xlsx` with three sheets:

1. **Experiment Matrix (7 methods × 4 techniques = 28 rows)**
   - Columns: Experiment ID, Retriever Method, Chunking Method, Chunk Size, Overlap (%), Top-K, plus chunk stats (Num Chunks, Avg Words, Std Words, Min Words, Max Words, Median Words, Corpus Boundary, Corpus Redundancy), plus mean metrics (Recall@K, Precision@K, MRR, nDCG@K, Hit Rate, Context Relevance, Faithfulness, Answer Correctness, Token Cost, Latency), plus Notes

2. **Raw Results (757 rows)**
   - One row per (method, technique, question) triple
   - Columns: Method, Technique, Q_ID, Question, Hit@K, MRR, Precision@K, nDCG@K, Recall@K, Avg Rank, Redundancy, Boundary, Context Relevance, Faithfulness, Answer Correctness, Token Cost, Latency (ms)

3. **Heatmap**
   - Visual matrix of (method, technique) pairs × key metrics, filtered to `hybrid_rerank` technique only (for clarity in report; other techniques still in raw results)

---

## Golden Dataset Profile

**File:** `data/gold/golden_dataset/Central_banks.xlsx`

**Schema:**
| Field | Type | Example | Downstream Use |
|-------|------|---------|-----------------|
| Domain | str | "Finance" | Metadata; not used by metrics |
| Topic | str | "Central Banks" | Metadata; not used by metrics |
| Document Section | str | "Definition" | Metadata; not used by metrics |
| Question_type | str | "Definition", "Conceptual" | Metadata; not used by metrics |
| Question | str | "What is a central bank and what does it do?" | Query text; embedded and retrieved against |
| Golden Answer | str | Long reference answer (truncated in example) | Used by `faithfulness` RAG proxy metric; if absent, synthesized as joined `Facts` |
| Facts | str | "manages monetary policy...; monopoly on..."; semicolon-separated | Tokenized by `;` into `gold_spans` list; core ground truth for all relevance-based metrics (Hit, MRR, Precision, nDCG, Recall) and Answer Correctness proxy |
| Keywords | str | "central bank, monetary policy, ..." | Metadata; not used by metrics |
| SOURCE DOC PATH | str | Google Drive URL | Metadata; not used by metrics |

**Size:** 27 rows (27 questions total)

**Provenance:** Created manually or LLM-generated (method not stated in available docs). Schema mirrors RAGAS golden dataset structure.

**Sample Rows (verbatim):**

```
Row 0:
  Domain: Finance
  Topic: Central Banks
  Document Section: Definition
  Question_type: Definition
  Question: What is a central bank and what does it do?
  Golden Answer: A central bank reserve bank national bank or monetary authority is an institution 
                 that manages the monetary policy of a country or monetary union and possesses 
                 a monopoly on increasing the monetary ba...
  Facts: manages monetary policy of a country or monetary union; monopoly on increasing the 
         monetary base; reserve bank or monetary authority
  Keywords: central bank, monetary policy, monetary authority, reserve bank, monetary base
  SOURCE DOC PATH: https://drive.google.com/file/d/1G0-tgAAwaH5Lju_NveW0G3ODlpGoak2B/view?usp=drive_link

Row 1:
  Domain: Finance
  Topic: Central Banks
  Document Section: Definition
  Question_type: Definition
  Question: How does a central bank differ from a commercial bank?
  Golden Answer: In contrast to a commercial bank a central bank possesses a monopoly on 
                 increasing the monetary base and also has supervisory or regulatory powers 
                 to ensure the stability of commercial banks and preve...
  Facts: monopoly on increasing the monetary base; supervisory or regulatory powers; ensure 
         stability of commercial banks; prevent bank runs
  Keywords: commercial bank, monopoly, regulatory powers, bank runs, stability
  SOURCE DOC PATH: https://drive.google.com/file/d/1G0-tgAAwaH5Lju_NveW0G3ODlpGoak2B/view?usp=drive_link

Row 2:
  Domain: Finance
  Topic: Central Banks
  Document Section: Definition
  Question_type: Conceptual
  Question: When did the notion of central banks emerge as a separate category?
  Golden Answer: The notion of central banks as a separate category from other banks emerged 
                 gradually and only fully coalesced in the 20th century when Montagu Norman 
                 and Benjamin Strong agreed on a definition that w...
  Facts: emerged gradually; fully coalesced in the 20th century; Montagu Norman and Benjamin 
         Strong; definition both positive and normative
  Keywords: 20th century, Montagu Norman, Benjamin Strong, definition, category
  SOURCE DOC PATH: https://drive.google.com/file/d/1G0-tgAAwaH5Lju_NveW0G3ODlpGoak2B/view?usp=drive_link
```

---

## Methods & Configurations

| Component | Type | Choice / Value | Parameters | Source |
|-----------|------|---|---|---|
| **Chunking** | Strategy Registry | 7 methods | See table above (Stage 3) | `chunking/__init__.py` registry + individual strategy files |
| Chunk Size (fixed/overlap/recursive) | Parameter | 1000 characters | | `config.CHUNK_SIZE` |
| Overlap (fixed/overlap/recursive) | Parameter | 300 characters (30% of 1000) | | `config.OVERLAP` |
| Sentences/Chunk (sentence strategy) | Parameter | 3 sentences | | `config.SENTENCES_PER_CHUNK` |
| | | | | |
| **Embedding** | Model | BAAI/bge-m3 | Dimension: 1024; Normalized: True; Device: auto (cuda if available, else cpu) | `config.EMBEDDING_MODEL`, `EMBEDDING_DIMENSION`, `EMBEDDING_NORMALIZE`, `DEVICE` |
| | Cache | In-memory dict per (text, embedding) | Keyed by text; used by all metrics | `metrics/embedding.py` |
| | | | | |
| **Vector Store** | Engine | Qdrant | Host: localhost; Port: 6333 | `config.QDRANT_HOST`, `QDRANT_PORT` |
| | Similarity | Cosine (via Qdrant query_points) | | Default Qdrant metric |
| | Collections | One per method | Named `{dataset}_{prefix}_v{version}` | `config.COLLECTION_NAMES` derived from method list |
| | | | | |
| **BM25** | Engine | Rank-BM25 (via rankbm25 lib) | Query: lowercased word tokens; scoring: standard BM25 | `evaluation/chunk_store.py` |
| | Merge Strategy (Hybrid) | Reciprocal Rank Fusion | k=60; formula: `sum(1 / (60 + rank))` | `evaluation/retrieval.py:hybrid_search()` line 102–107 |
| | | | | |
| **Retrieval** | Dense Technique | Qdrant vector search | `RETRIEVAL_K=50` | `evaluation/retrieval.py:dense_search()` |
| | Hybrid Technique | Dense + BM25 + RRF | `HYBRID_CAND_K=100` per source before RRF | `evaluation/retrieval.py:hybrid_search()` |
| | Reranking Model | cross-encoder/ms-marco-MiniLM-L-6-v2 | Scores (query, chunk) pairs; top-5 selected | `config.RERANKER_MODEL`; `evaluation/retrieval.py:rerank()` |
| | | | | |
| **Relevance** | Predicate | Dual-path: substring + semantic | Substring: case-insensitive; Semantic: cosine ≥ 0.72 | `metrics/relevance.py`; `config.SOFT_THRESHOLD` |
| | Cache | Memoization per (chunk, tuple(gold_spans)) | | `metrics/relevance.py` |
| | | | | |
| **Metrics** | Retrieval Set | 5 metrics | Hit@K, MRR, Precision@K, nDCG@K, Recall@K | `metrics/retrieval/*.py` |
| | Structural Set | 3 metrics | Redundancy, Boundary Ratio, Token Cost | `metrics/structural/*.py` |
| | RAG Quality Set | 3 proxies (embedding-based) | Context Relevance, Faithfulness, Answer Correctness | `metrics/quality/rag_quality.py` |
| | Tokenizer (token_cost) | tiktoken | Encoding: cl100k_base (used by GPT-4, GPT-4o, text-embedding-3-*) | `config.TIKTOKEN_ENCODING` |
| | Composite Score | Weighted linear combination | nDCG: 0.30, MRR: 0.25, Hit: 0.20, Recall: 0.15, Precision: 0.10 | `config.COMPOSITE_WEIGHTS` |
| | Thresholds | Per-metric verdicts | Good/Moderate bands per metric (e.g., Hit Good: 0.8, Moderate: 0.5) | `config.THRESHOLDS` |
| | | | | |
| **Evaluation Parameters** | Final-K | 5 | Chunks returned to user and scored | `config.FINAL_K` |
| | Retrieval-K | 50 | Candidates before trimming to Final-K | `config.RETRIEVAL_K` |
| | Hybrid-Cand-K | 100 | Top-100 from each of dense and BM25 before RRF fusion | `config.HYBRID_CAND_K` |
| | Soft Threshold | 0.72 | Cosine sim cutoff for semantic relevance match | `config.SOFT_THRESHOLD` |
| | Redundancy Sample Seed | 42 | Seeded RNG for reproducible collection_redundancy computation | `config.REDUNDANCY_SAMPLE_SEED` |
| | Redundancy Sample Size | 300 | Max chunks sampled for collection_redundancy | `config.REDUNDANCY_SAMPLE_SIZE` |

---

## What the Project Currently Claims to Measure

The README states: *"A controlled-variable benchmark of seven chunking strategies on the same corpus, the same retriever, the same reranker and the same golden dataset. Only the chunking method varies."*

The project computes the following metrics:
- **Retrieval effectiveness:** Hit@K, MRR, Precision@K, nDCG@K, Recall@K (via the `is_relevant` predicate: substring match OR semantic similarity ≥ 0.72)
- **Structural properties:** Redundancy (mean pairwise chunk similarity), Boundary Ratio (chunks ending in `.!?`), Token Cost (sum of tokens in top-K via tiktoken)
- **RAG-quality indicators:** Context Relevance (mean query-to-chunk similarity), Faithfulness (mean chunk-to-answer similarity), Answer Correctness (mean-of-max span-to-chunk similarity)
- **Overhead:** Latency (wall-clock milliseconds per retrieval call)
- **Composite score:** Weighted sum of nDCG, MRR, Hit, Recall, Precision (weights: 0.30, 0.25, 0.20, 0.15, 0.10)

Each metric is computed per (method, technique, question) triple, aggregated per (method, technique) pair via mean, ranked by composite score, and visualized in three Excel sheets (Experiment Matrix, Raw Results, Heatmap).

---

## Open Questions & Unknowns

- **Extraction pipeline details:** The `run_extraction.py` script exists but its implementation (PDF parser, handling of headers/tables/images, OCR if present) is not examined here. Does it handle all PDFs correctly? Are any elements lost?
- **Qdrant indexing logic:** No script examined for how chunks are ingested into Qdrant. Are all chunks successfully indexed? Is the vector dimension correct (1024 for BGE-M3)? Are there any schema mismatches?
- **BM25 tokenization specifics:** The code tokenizes queries to `word_re.findall(query.lower())` but the regex pattern is not shown in the files examined. How does it handle punctuation, apostrophes, hyphens?
- **Semantic chunker breakpoint calibration:** The SemanticChunker uses a "percentile" breakpoint strategy, but the percentile value is not shown in config or code examined. Is it hard-wired in LangChain? What is its default?
- **Chunk text reconstruction:** The `reconstruct_text_and_metadata()` function adds markdown prefixes and `\n\n` between units. Does this affect chunk boundaries and relevance scoring? For instance, is a fact that spans a heading boundary still detectable?
- **Golden dataset creation methodology:** Are the facts/gold_spans human-labeled, LLM-generated, or extracted programmatically? How were they validated?
- **SOFT_THRESHOLD calibration for Central Banks domain:** The default 0.72 is stated to be tuned for BGE-M3 on "banking corpus." Is Central Banks close enough, or is recalibration needed?
- **Avg Rank metric:** The code computes `avg_rank_score()` per query and includes it in Raw Results, but it does not appear in Experiment Matrix aggregation. Is it intentionally omitted or an oversight?
- **Boundary Score calculation:** Boundary ratio is a structural stat (fraction of chunks ending in `.!?`); is this expected to correlate with retrieval performance, or is it purely diagnostic?
- **Determinism:** Are all retrieval results (Qdrant, BM25, embeddings) deterministic? Are there any random components (e.g., in semantic chunking)?
- **Caching behavior:** Retrieval and rerank results are cached during evaluation. If the same query is asked twice, is the second retrieval instant, or is the cache only within a single evaluation run?
- **Multi-dataset support:** The config mentions Central_banks, Banking_system, Interest_rates datasets. Are the evaluation metrics and golden datasets consistent across them, or domain-specific?

---

## Behavioral Observations (Neutral)

- **Recall metric definition:** Recall@K measures the fraction of gold spans individually covered. This is more strict than "any gold span covered" (Hit@K) but less granular than span-level F1. Two methods might score the same recall even if they cover different subsets of facts.
  
- **Relevance predicate is conservative:** The dual-path (substring OR semantic) matches substring first, only falling back to semantic when substring fails. This means a perfectly extractive fact hidden by one extra sentence will trigger semantic matching, but a paraphrased fact with no substring overlap will also match if embeddings are similar. The trade-off is explicit but the practical impact on method ranking is unknown.

- **Soft threshold (0.72) is domain-specific:** Recalibration guidance exists, but the shipped default was tuned on an unspecified "banking corpus." Central Banks is topically related, but without re-calibration the threshold may be loose (optimistic scores) or tight (pessimistic), biasing the comparison.

- **Token cost is unweighted:** Token cost is the sum of tiktoken tokens in top-K, normalized as mean per query. It does not account for the cost of embedding (query + chunks) or cross-encoder scoring. Retrieval latency is measured separately, so token cost is a proxy for generation cost, not total cost.

- **Latency attribution:** 
  - Dense retrieval latency is the Qdrant query time
  - Hybrid latency = dense (cache-served) + BM25+RRF time
  - Rerank latency = cross-encoder scoring time
  - These are wall-clock times, not isolated batch operations, so caching, batch size, and hardware affect the numbers. Runs on different machines or with different cache states may differ.

- **RAG proxies are upper bounds:** Context Relevance, Faithfulness, and Answer Correctness are embedding-based proxies. They ask "are the chunks in the right semantic neighborhood?" but not "will an LLM actually use them correctly?" A low score guarantees poor generation is possible; a high score is necessary but not sufficient.

- **Composite score weights are static:** The composite score uses a fixed 5-metric weighted sum (nDCG, MRR, Hit, Recall, Precision). No tuning or learning from results; weights are user-specified and asserted to sum to 1.0 at config import. Different weights would produce a different ranking.

- **Chunk count varies widely:** Semantic chunking produces far fewer chunks (~13 for Central Banks) than fixed-size (~64). This affects all downstream metrics: a method with fewer chunks will have higher per-chunk relevance but lower coverage potential. The ranking reflects this trade-off implicitly through the composite score.

- **Paragraph chunking is lossless:** The paragraph strategy emits one chunk per normalized paragraph unit, with zero tokenization overhead. It preserves author boundaries perfectly, but if the source document has very long paragraphs, chunks will be very long; if paragraphs are short, chunks will be short. No control over chunk size.

- **Header chunking degenerate case:** The header strategy groups text under H1/H2/H3 headings. If the source document is headless (e.g., a long unbroken prose section), the entire text becomes one chunk. This is noted in the code but not explicitly warned in the report.

- **Recursive vs. Fixed-size:** The recursive chunker uses a richer separator ladder (includes sentence and clause terminators) versus fixed-size's simpler ladder. Both use the same chunk_size and overlap, but recursive should produce more sentence-aligned chunks. In practice, both produce ~64 chunks (nearly identical count for Central Banks), suggesting the separator differences have minimal impact on the corpus examined.

- **Gold spans field is flexible:** The data loader accepts column names "Facts" or "Gold_spans" and splits on semicolons. Different datasets might use different column names, and tokenization logic depends on semicolon consistency. Span text is trimmed but case is preserved, so "Central bank" and "central bank" are different spans.

- **Answer Correctness is max-pooled:** Answer correctness takes the max similarity per span (best matching chunk) then averages across spans. This is optimistic: a span that matches a mediocre chunk strongly will score high. A method with one great chunk and many poor chunks could score well.

- **Determinism is not enforced:** The code does not set random seeds globally (numpy, torch, python). Semantic chunking and BM25 scoring are deterministic given the same input, but embedding computation (torch) may have non-deterministic floating-point operations or dropout unless seeds are set. Runs may vary slightly across machines or PyTorch versions.

- **CHUNK_METHODS is ordered:** The evaluation iterates `CHUNK_METHODS` in order, and results are ranked afterward. The order in the config (fixed_size, overlapping, sentence, paragraph, recursive, header, semantic) is preserved in output order before sorting by composite score, but this is irrelevant to the final ranking.

---

## Decision Inputs (for the next step)

Before deciding the direction of this project, clarify:

1. **Goal scope:** Is the goal to rank chunking methods (pick a winner for all use cases), or to characterize when each method works best (e.g., semantic for long prose, paragraph for structured docs)? The current design compares methods head-to-head on a single corpus, which supports the first but not the second.

2. **Golden dataset breadth:** The Central Banks corpus is ~5,400 words on a single domain (finance). Is this corpus representative enough to make a general claim about chunking? Should the benchmark span multiple corpora, domains, or text lengths?

3. **Relevance predicate intent:** Is the 0.72 semantic similarity threshold a deliberate design choice (conservative dual-path matching) or a placeholder pending proper calibration? Should the threshold be domain-specific, or should relevance be defined differently (e.g., exact substring only)?

4. **RAG proxies:** Are the embedding-based proxies (Context Relevance, Faithfulness, Answer Correctness) intended as research proxies (honest bounds), or as substitutes for true RAGAS (LLM-judged generation metrics)? Should they be surfaced to decision-makers, or just internal diagnostics?

5. **Composite score:** The weighting (0.30 nDCG, 0.25 MRR, 0.20 Hit, 0.15 Recall, 0.10 Precision) is hardcoded in config. Should this be:
   - A user-tunable parameter (one weight set for all decisions)?
   - A domain-specific parameter (different weights for different use cases)?
   - Derived from data (learned from past deployments)?
   - Or should the report show all metrics individually and let decision-makers judge?

6. **Retrieval setup:** The benchmark uses a single embedder (BGE-M3) and a single reranker (MS-MARCO MiniLM). Should other embedders or rerankers be tested, or is the goal to isolate chunking (not other pipeline components)?

7. **Controlled variables:** Everything except chunking method is pinned (same corpus, same embedder, same reranker, same top-K, same threshold). Is this the right set of controlled variables, or should any be allowed to vary (e.g., chunk_size per method, or top-K per method)?

8. **Failure modes:** No results show what happens when retrieval fails entirely (e.g., no relevant chunks in top-50). Should the benchmark distinguish between "method chose poorly" and "chunk is absent from corpus"?

9. **Iteration cycle:** How often is the benchmark expected to run? If new gold datasets or chunking methods are added, is there a process for versioning, re-weighting, or deprecating old results?

10. **Stakeholder audience:** Who consumes the benchmark results? Engineers choosing a chunking method? Product managers comparing solutions? Researchers publishing comparative analysis? The level of confidence and detail required differs.
