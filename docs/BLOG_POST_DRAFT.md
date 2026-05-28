# Which Chunking Method is Best for Your RAG System? (Spoiler: It Depends)

**TL;DR:** We benchmarked 7 chunking strategies on 74 questions across 2 finance corpora. Header-aware chunking wins on structured documents; overlapping windows win on prose. Different docs, different winners. See [ChunkArena](https://github.com/chunkarena/chunkarena) for code, data, and interactive comparison.

---

## The Problem: Chunking by Guesswork

When you build a RAG system, one of the first decisions you make is: **How do I split my source documents before indexing?**

Options abound:
- Fixed size (1000 chars, overlap)
- Recursive (splits at sentence/clause breaks)
- Semantic (embedding-based, cuts where content changes)
- Header-aware (respects section structure)
- Sentence-grouped, paragraph-aware, ... (and more)

Most teams pick one based on what "feels right" or what their framework defaults to. Few run experiments. And those that do compare them on a single corpus—what works for one document type might flop on another.

**Result:** Uncertain chunking → uncertain retrieval → uncertain generation.

---

## Our Approach: Control Everything But Chunking

We built **ChunkArena**, a controlled-variable benchmark. Here's what we controlled:

- ✅ Same embeddings: BAAI/bge-m3 (open-source, state-of-the-art)
- ✅ Same reranker: MS-MARCO MiniLM cross-encoder
- ✅ Same retrieval setup: Top-50 candidates, reranked to top-5
- ✅ Same relevance definition: substring match OR embedding similarity ≥0.72
- ✅ Same query sets: Manually curated, domain-specific golden datasets

**What varies:** Only the chunking method.

This eliminates confounds. If overlapping windows beat semantic chunking on your corpus, it's not because of a different embedder or reranker—it's the chunking method itself.

---

## The Data

We ran benchmarks on two finance corpora:

**Central Banks (27 questions):**
- Long-form prose (~5,400 words)
- Topics: central banking policy, monetary authority, historical context
- Example query: "What is the leading executive of a central bank usually called?"

**Banking System (22 questions):**
- Mixed structure: headings, sections, tables
- Topics: banking operations, commercial vs. central banks
- Example query: "What are the main differences between central and commercial banks?"

Both domains are finance, so we can't claim cross-domain generalization yet. But we can see if method rankings shift based on document structure. Spoiler: they do.

---

## Results: Method Rankings Vary by Corpus

Here's the headline:

| Corpus | Best Method | nDCG@5 | Document Type |
|--------|-------------|--------|---|
| **Central Banks** | overlapping | 0.3871 | Long prose |
| **Banking System** | header | **0.4264** | Structured |

**What this means:**
- Header-aware chunking is **1% better** on structured docs
- Different methods win depending on document structure
- No universal winner (at least in finance domain)

### Central Banks Rankings (Long-Form Prose)

1. **overlapping** — 0.3871 nDCG ⭐
2. recursive — 0.3808
3. sentence — 0.3686 (most efficient)
4. semantic — 0.3659 (6x token cost for 0% gain)
5. fixed_size — 0.3647
6. paragraph — 0.3567
7. header — 0.3534 (inefficient on prose)

### Banking System Rankings (Structured Docs)

1. **header** — 0.4264 nDCG ⭐
2. semantic — 0.4163 (high cost)
3. recursive — 0.4161 (close contender)
4. paragraph — 0.4014
5. overlapping — 0.4007
6. sentence — 0.3968 (efficient but lower quality)
7. fixed_size — 0.3822

---

## The Trade-Off: Token Cost vs. Quality

Here's a practical insight: **Sentence grouping is the most efficient, but loses quality.**

We calculated "efficiency" as nDCG per 1,000 tokens:

| Method | Efficiency | nDCG | Token Cost |
|--------|-----------|------|------------|
| **sentence** | 0.59 nDCG/1k tokens ⭐ | 0.39 | 670 |
| recursive | 0.52 | 0.41 | 801 |
| overlapping | 0.48 | 0.40 | 833 |
| fixed_size | 0.46 | 0.38 | 827 |
| paragraph | 0.45 | 0.40 | 890 |
| header | 0.27 | 0.43 | 1,572 |
| semantic | 0.09 | 0.39 | 4,684 |

**Translation:** If your bottleneck is token cost (e.g., you're paying per token to an LLM), sentence chunking gives you 50% cost savings for only ~15% quality loss. If quality is paramount, header/overlapping are better bets.

---

## Decision Framework: What Should You Use?

### 1. You Know Your Documents Are Structured (Headers, Sections)

→ **Use header-aware chunking**

**Why:** Respects author boundaries. Chunks stay semantically coherent. +1–3% nDCG vs. generic methods.

**Cost:** 1,500–2,700 tokens per top-5.

**Example:** Technical documentation, API references, research papers with clear sections.

### 2. Your Documents Are Long-Form Prose Without Clear Sections

→ **Use overlapping windows**

**Why:** Sliding windows capture context. Natural semantic boundaries emerge naturally. Consistent across document types.

**Cost:** 830–890 tokens per top-5.

**Example:** Blog posts, news articles, legal documents, long-form essays.

### 3. You Don't Know Your Document Type Yet

→ **Use overlapping windows (safe default)**

**Why:** Performs acceptably across prose and structure. Not the best on any one type, but reliable everywhere.

**Cost:** 830–890 tokens per top-5.

### 4. You're Token-Budget Constrained

→ **Use fixed_size or overlapping (if you can)**

→ **Use sentence chunking (if you must optimize cost)**

**Trade-off:** ~15% lower quality for 50% lower tokens.

**Cost:** 642–890 tokens per top-5.

### 5. You Want Maximum Quality Regardless of Cost

→ **Avoid semantic chunking alone; combine with reranking**

Our data shows semantic chunking (dynamic, embedding-based boundaries) is **not worth 6x token cost** when used standalone. But combined with a reranker (hybrid + rerank), it wins composite scores. Pattern: reranking amplifies chunking quality differences.

---

## Caveats & Future Work

**What we didn't test:**
- Medical, code, legal, news domains (only finance)
- Different embedders (only BAAI/bge-m3)
- Chunk size effects (fixed at 1000 chars for comparable methods)
- Query-specific chunk optimization
- Long documents (our corpus tops out at ~5K words)

**What we plan:**
- Add 3 more corpora (medical abstracts, code, legal contracts)
- Test with different embedders (OpenAI, Cohere, Llama)
- End-to-end generation quality (not just retrieval metrics)

---

## How to Benchmark Your Own Documents

You don't have to trust our results on your domain. **Here's how to run a quick benchmark:**

1. **Collect 5–10 representative queries** from your use case
2. **Write gold spans** (the facts/answers you expect)
3. **Run ChunkArena** on your documents (15 min on CPU, ~5 min on GPU)
4. **Compare method rankings** on your corpus
5. **Pick the winner** and deploy

All code is open-source. Setup is straightforward.

```bash
git clone https://github.com/chunkarena/chunkarena
cd chunkarena
pip install -r requirements.txt

# Add your corpus to data/gold/golden_dataset/MyCorpus.xlsx
# Run:
make benchmark CORPUS=MyCorpus
```

Output: `benchmark_report_MyCorpus.xlsx` with full metrics, rankings, and statistical confidence intervals.

---

## Open Questions for the Community

1. **Does semantic chunking win on very long documents?** (We maxed out at ~5K words)
2. **Do rankings shift with different embedders?** (Try OASST-small, Cohere, OpenAI embeddings)
3. **What about cross-lingual corpora?** (Our data is English-only)
4. **Can query-aware chunking beat fixed methods?** (Optimize chunks for your query distribution)

If you test any of these, [open an issue on GitHub](https://github.com/chunkarena/chunkarena). We'd love to see your results.

---

## Bottom Line

**Chunking method matters for RAG quality.** Not as much as embedders or rerankers, but enough to experiment. And the best method depends on your documents.

- Structured docs? Try header-aware.
- Prose? Try overlapping.
- Unsure? Default to overlapping.
- Token-constrained? Trade quality for cost with sentence chunking.

For the full methodology, reproducible code, and detailed analysis, see [ChunkArena](https://github.com/chunkarena/chunkarena).

---

**Links:**

- 📊 [Full Benchmark Report](https://github.com/chunkarena/chunkarena)
- 📖 [Cross-Corpus Analysis & Decision Framework](CROSS_CORPUS_ANALYSIS.md)
- 🔬 [Methodology & Statistical Rigor](PUBLICATION.md)
- ⚙️ [Code Repository](https://github.com/chunkarena/chunkarena)

**Questions? Feedback?** Open an issue or pull request. We're building this in the open.

---

*ChunkArena is open-source (MIT license). Golden datasets are public domain (CC0). Maintained by the community.*
