# Limitations & Scope

ChunkArena is publication-ready but not universally applicable. This document is required reading before drawing conclusions.

## Critical Limitations

### 1. Single Embedder (BGE-M3)

**The Problem:** All results assume BGE-M3 embeddings. Chunking strategy rankings are embedder-specific.

**Evidence:** Embedding models have different similarity distributions, clustering behavior, and vocabulary coverage. A chunking method optimized for dense embeddings (e.g., short chunks to reduce false negatives) may perform poorly with sparse embeddings.

**Implication:** Swapping to OpenAI embeddings, Cohere, or other models will produce different rankings. We measure chunking *in the context of BGE-M3*, not chunking in general.

**Mitigation:** Phase 2 plans to run the same benchmark on 2–3 additional embedders and report "embedder sensitivity" tables.

---

### 2. Embedding-Based Quality Proxies (RAGAS Correlation ~0.6–0.7)

**The Problem:** Context Relevance, Faithfulness, and Answer Correctness are embedding-based proxies, not LLM-judge metrics.

**What We Measure:**
- Context Relevance: `avg(cosine_sim(query_embedding, retrieved_chunk_embeddings))`
- Faithfulness: `avg(cosine_sim(answer_embedding, retrieved_chunk_embeddings))`
- Answer Correctness: `avg(max(cosine_sim(gold_span_embeddings, retrieved_chunk_embeddings)))`

**Why They're Imperfect:**
- Cosine similarity captures semantic alignment but not factual grounding.
- Two chunks with high cosine similarity to a query may have different relevance to the question's intent.
- The "correct answer" may be paraphrased in a way that lowers cosine similarity.

**Evidence:** RAGAS authors report 0.58–0.72 Spearman correlation between their embedding-based metrics and human judgment across RAG tasks.

**Implication:** These metrics are retrieval-side upper bounds, useful for *comparing* chunking methods on the same corpus, but not reliable for *absolute* quality claims. A method with high Context Relevance is not guaranteed to produce high-quality RAG answers.

**Mitigation:** Use these metrics for relative ranking only. For absolute quality claims, conduct LLM-based evaluation (RAGAS with GPT-4, human annotation, or task-specific metrics).

---

### 3. Single Retrieval Configuration

**Fixed parameters:**
- Retrieval-K: 50 candidates (before rerank/final-K selection)
- Final-K: 5 returned chunks
- Hybrid fusion: RRF with k=60 (standard)

**The Problem:** Chunking strategy effectiveness varies with retrieval depth. A method that excels at top-5 may underperform at top-20.

**Evidence:** Small chunks retrieve more candidates (higher recall, higher redundancy). Large chunks retrieve fewer, sparser candidates. The tradeoff depends on K:
- At K=5, small chunks might miss relevant info; large chunks might overshoot.
- At K=100, both small and large chunks have headroom.

**Implication:** Rankings on our (K=50, Final-K=5) setup do NOT generalize to different K values.

**Mitigation:** Phase 2 will sweep K ∈ {10, 20, 50, 100} and report method rankings per K.

---

### 4. Limited Query Count (27 queries on Central Banks)

**The Problem:** 27 queries is a small sample. Confidence intervals are wide.

**Evidence from our runs:**
- Composite score CIs: [±0.03–0.04] for top-ranked methods
- Hit@5 CIs: [±0.08–0.10]
- nDCG@5 CIs: [±0.05–0.07]

**Implication:** A 0.02 difference in composite score is NOT significant at this sample size (CI likely overlaps zero).

**Mitigation:** Phase 2 targets 100+ queries per corpus. Larger N shrinks CIs proportionally.

---

### 5. One Corpus (Central Banks)

**The Problem:** Central Banks is a specific domain (finance, structured knowledge). Results may not generalize.

**Domain-specific traits:**
- Moderate vocabulary complexity
- Mix of factoid, conceptual, and definitional questions
- Well-defined entities (institutions, policies)
- Moderate average document length (~2K words per document)

**Implication:** Rankings may shift on:
- Medical/legal documents (high terminology, longer docs)
- Conversational text (short, informal)
- Code comments (mixed natural language + code)

**Mitigation:** Phase 2 adds 2+ diverse corpora (short structured FAQ, long narrative prose). Readers will see "method rankings by domain."

---

### 6. Fixed Reranker (MS-MARCO MiniLM)

**The Problem:** Reranking introduces a second embedder (cross-encoder). Results assume this specific reranker.

**Evidence:** Cross-encoders have their own biases. Different cross-encoders (e.g., DPR, ColBERT) will rerank the same candidate set differently.

**Implication:** The ranking of reranking-based techniques (dense_rerank, hybrid_rerank) depends on MS-MARCO MiniLM. Swapping rerankers may flip the ranking.

**Mitigation:** Phase 2 will test 1–2 alternative rerankers and report "reranker sensitivity."

---

### 7. Asymmetric Relevance Predicate (Short Spans = Substring Only)

**The Choice:** Gold spans ≤2 words use substring-only matching; >2 words use substring OR embedding ≥0.72.

**Why This Matters:** If a gold span is ["President", "Chair"] (both 1 word), we require substring match. This is more conservative than embedding-based matching, which might flag semantically related chunks as relevant (false positives).

**Edge Case:** If a dataset uses abbreviations or synonyms for short concepts (e.g., "CEO" as a gold span for "Chief Executive Officer"), substring matching will miss them.

**Mitigation:** The predicate is documented in `docs/metrics/relevance.md`. Users extending ChunkArena to new domains should validate this rule on their golden dataset.

---

### 8. No Chunk-Level Annotation

**The Problem:** Our golden dataset has facts + gold spans, but not exact chunk-level grounding (e.g., "fact X is located in chunk Z").

**Implication:** When we compute recall as "fraction of gold spans covered by top-K chunks," we rely on fuzzy matching (substring + cosine similarity). Some gold spans may be covered by paraphrases or summarized versions, not exact matches.

**Mitigation:** This is acceptable for relative ranking (all methods scored the same way), but limits the benchmark's utility for absolute recall claims.

---

## Scope Boundaries

### What This Benchmark CAN Answer

✅ "Which chunking method scores highest on *this* corpus with *this* embedder?"  
✅ "Does method A significantly outperform method B (p<0.05)?"  
✅ "How does hit rate vary by question type?"  
✅ "What's the retrieval failure rate (miss_rate) per method?"  
✅ "How does chunk count correlate with retrieval metrics?"

### What This Benchmark CANNOT Answer

❌ "Which chunking method is universally best?" (See: Embedding, Corpus, K limitations.)  
❌ "How will this method affect end-to-end RAG answer quality?" (Embedding proxies, not LLM evaluation.)  
❌ "Should I use reranking?" (Method-specific; your cost/latency tradeoffs differ.)  
❌ "What happens with a different embedder/reranker?" (Phase 2 plans to address this.)  
❌ "How does chunking affect long-context retrieval?" (K fixed at 50.)

---

## Reproducibility & Variance

### What You Can Reproduce to ±0.001

- Per-query hit@k, MRR, nDCG, recall, precision (binary & arithmetic operations)
- Composite score (weighted average of normalized metrics)
- Aggregate metrics per (method, technique)
- Significance test p-values & CIs (deterministic bootstrap with seed=42)

### What Will Vary Across Runs

- Embedding-based metrics (Context Relevance, Faithfulness, Answer Correctness)
  - Variance: ±0.01–0.02 depending on embedder model updates
- Latency measurements
  - Variance: ±10–50% depending on hardware, CPU load, network

### How to Reproduce Exactly

```bash
# Set hardware class (GPU affects model quantization & latency)
export CHUNKARENA_DEVICE=cuda:0  # or "cpu"

# Use pinned dependency versions
pip install -r requirements.txt

# Run with seed
python -m chunkarena.evaluation

# Compare output with git-committed results/
diff <(data/results/current/benchmark_report_Central_banks.xlsx) \
     <(git show HEAD:data/results/current/benchmark_report_Central_banks.xlsx)
```

Differences <0.001 in retrieval metrics are acceptable; larger differences indicate a change in the code or data.

---

## Honest Recommendations

### For RAG Practitioners

1. **Don't rely on this alone.** Test chunking strategies on your own domain (corpus, embedder, retrieval-K).
2. **Do use the framework.** The evaluation pipeline (metrics, golden dataset format, report structure) is reusable. Add your own corpora.
3. **Expect domain-specific rankings.** Finance chunking ≠ Medical chunking ≠ Code chunking.

### For Researchers

1. **Document assumptions.** If you cite this benchmark, note the single embedder, single K, single reranker.
2. **Report CIs, not point estimates.** A 0.02 difference in composite score is noise at N=27.
3. **Validate on human judgment.** RAGAS metrics are correlation ~0.65, not ground truth.

---

## How We'll Address Limitations (Roadmap)

| Limitation | Phase | Plan | ETA |
|------------|-------|------|-----|
| Single embedder | 2 | Test OpenAI, Cohere embeddings | Q3 2024 |
| Limited queries | 2 | Add 2 corpora with 100+ queries each | Q3 2024 |
| Single corpus | 2 | Finance + Medical + Code domains | Q3 2024 |
| Fixed K | 2 | Sweep K ∈ {10, 20, 50, 100} | Q3 2024 |
| Embedding proxy validation | 3 | Compare RAGAS vs. LLM-judge on subset | Q4 2024 |

---

## Questions?

See `docs/methodology.md` for full technical details.  
Open an issue: [GitHub Issues](https://github.com/.../ChunkArena/issues)
