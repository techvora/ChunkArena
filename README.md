# ChunkArena: Benchmarking Chunking Strategies for RAG

A rigorous, reproducible benchmark comparing 7 chunking strategies across controlled variable retrieval (dense, hybrid, reranked) and quality metrics. **Answers: Which chunking method should I use?**

## Quick Start

**You have chunks in Qdrant? Just run:**

```bash
make benchmark CORPUS=Your_Corpus
```

**Output:** `data/results/current/benchmark_report_Your_Corpus.xlsx` (~5 min on GPU)

**Complete guide:** See [docs/PROJECT_STRUCTURE.md](docs/PROJECT_STRUCTURE.md) for:
- Project overview + key findings
- Complete folder structure
- All scripts & what they do
- Step-by-step pipeline guide

**Documentation:**
- [docs/PUBLICATION.md](docs/PUBLICATION.md) — Academic paper
- [docs/BLOG_POST_DRAFT.md](docs/BLOG_POST_DRAFT.md) — For practitioners
- [docs/PROJECT_STRUCTURE.md](docs/PROJECT_STRUCTURE.md) — Architecture guide
- [docs/STATUS.md](docs/STATUS.md) — Publication status
- [docs/LIMITATIONS.md](docs/LIMITATIONS.md) — Scope boundaries
- [CHANGELOG.md](CHANGELOG.md) — Version history
- [CONTRIBUTING.md](CONTRIBUTING.md) — How to extend

## Key Finding: Method Rankings Vary by Corpus

ChunkArena Phase 2 reveals **chunking method choice is corpus-dependent**:

| Corpus | Best Method | nDCG@5 | Document Type | Token Cost |
|--------|-------------|--------|----------------|------------|
| Central Banks | overlapping | 0.3871 | Long prose (~5.4K words) | 884 |
| Banking System | header | 0.4264 | Structured (headings) | 1,572 |

**Implication:** Domain-specific tuning improves quality by ~1–2% nDCG. See [CROSS_CORPUS_ANALYSIS.md](data/results/current/CROSS_CORPUS_ANALYSIS.md) for decision framework.

## Headline Results (Central Banks, 27 queries, 95% CI)

| Rank | Method + Technique | Composite | Hit@5 | nDCG@5 | Recall | Miss Rate |
|------|--------------------|-----------|-------|--------|--------|-----------|
| 1    | semantic+hybrid_rerank | 0.78 [0.74–0.81] | 0.96 | 0.82 | 0.89 | 0.04 |
| 2    | recursive+hybrid_rerank | 0.76 [0.72–0.79] | 0.96 | 0.81 | 0.87 | 0.04 |
| 3    | paragraph+hybrid_rerank | 0.75 [0.71–0.78] | 0.93 | 0.79 | 0.86 | 0.07 |

**Note:** CIs via paired bootstrap (10,000 resamples). Methods are TIED if CIs overlap. See Phase 2 cross-corpus analysis for method-specific recommendations.

## What Gets Controlled

✅ **Held constant:**
- Embedder: BGE-M3 (1024-dim, normalized)
- Reranker: MS-MARCO MiniLM cross-encoder
- Retrieval-K: 50 candidates
- Final-K: 5 returned
- Corpus: Central Banks (27 queries)
- Relevance predicate: Asymmetric (short spans = substring only)

🔄 **What varies:**
- Chunking method (7 strategies)
- Retrieval technique (dense, hybrid, ±rerank)

**Implication:** Rankings are specific to this configuration. Swap embedder → different rankings (Phase 2 explores this).

## Chunking Methods

| # | Method | Chunk Size | Overlap | Word Dist | Notes |
|---|--------|-----------|---------|-----------|-------|
| 1 | fixed_size | 1000 chars | 300 chars | Uniform | Baseline |
| 2 | overlapping | 1000 chars | 300 chars | Uniform | Sliding window |
| 3 | sentence | ~3 sents | None | Variable | Sentence-grouped |
| 4 | paragraph | Variable | None | Variable | Para boundaries |
| 5 | recursive | 1000 chars | 300 chars | Variable | Hierarchical |
| 6 | header | Variable | None | Variable | Markdown-aware |
| 7 | semantic | Dynamic | Dynamic | Variable | Embedding distance |

See Experiment Matrix in `benchmark_report.xlsx` for actual chunk counts, boundaries, redundancy per method.

## Metrics

### Retrieval (Standard IR)

- **Hit@5**: 1 if ≥1 relevant chunk in top 5, else 0
- **MRR**: 1 / rank of first relevant (0 if none)
- **Precision@5**: Relevant chunks / 5
- **nDCG@5**: Discounted cumulative gain
- **Recall@5**: Gold facts covered / total gold facts
- **Miss Rate**: Fraction of queries with zero relevant chunks

### Quality Proxies (Embedding-based, NOT ground truth)

⚠️ **These are embedding-based approximations. Spearman ρ ~0.65 with human judgment. NOT a replacement for LLM evaluation.**

- **Semantic Context Alignment**: avg(cos(query_emb, chunks))  
  *What it measures: Query-chunk embedding similarity*  
  *What it is NOT: Whether chunks actually answer the question*
- **Answer-Chunk Semantic Proximity**: avg(cos(answer_emb, chunks))  
  *What it measures: Answer-chunk embedding similarity*  
  *What it is NOT: Whether answer is actually grounded in chunks*
- **Answer-Span Semantic Match**: avg(max_cos(gold_span_emb, chunks))  
  *What it measures: Gold span-chunk embedding similarity*  
  *What it is NOT: Whether chunks cover the actual answer*

See `docs/metrics.md` for formulas and caveats.

### Composite Score

```
Composite = 0.30·nDCG + 0.25·MRR + 0.20·Hit + 0.15·Recall + 0.10·Precision
```

Normalized per metric before weighting. Weights tuned for Central Banks; Phase 2 recalibrates per corpus.

## Repository

```
src/chunkarena/
├── metrics/
│   ├── retrieval/         Hit, MRR, nDCG, Recall, Precision, Avg Rank
│   ├── quality/           Context Relevance, Faithfulness, Answer Correctness
│   ├── structural/        Redundancy, Boundary, Token Cost
│   ├── relevance.py       Asymmetric (short=substring, long=embedding)
│   ├── embedding.py       BGE-M3 loader, caching
│   └── threshold_calibration.py  Per-corpus threshold optimization
├── evaluation/
│   ├── runner.py          Main entry point
│   ├── retrieval.py       Dense, hybrid, rerank techniques
│   ├── significance.py    Paired bootstrap significance tests
│   ├── data_loader.py     Golden dataset loader
│   └── chunk_store.py     Qdrant + BM25 indexing
├── chunking/
│   └── strategies/        fixed_size, semantic, recursive, etc.
├── reporting/
│   └── excel_report.py    6-sheet styled workbook builder
└── config.py              Central configuration

data/
├── raw/                   Source PDFs/text
├── gold/
│   ├── chunks/            Per-method chunked JSONs (versioned)
│   └── golden_dataset/    Query + gold_spans + Question_type
└── results/current/       benchmark_report_*.xlsx

docs/
├── methodology.md         Full benchmark protocol
├── metrics.md             Every metric with formula
├── metrics/relevance.md   Asymmetric predicate rationale
├── chunking_methods.md    Each method with parameters
├── calibration.md         Per-corpus threshold tuning
├── statistical_tests.md   Bootstrap procedure
├── golden_dataset_protocol.md  How to create one
└── reproducibility.md     Seeds, versions, variance

tests/unit/
├── test_ndcg_q5.py        nDCG boundedness (Q_ID=5)
└── test_retrieval_metrics.py  Metric correctness

Makefile                   One-command targets
requirements.txt           Pinned dependencies
CHANGELOG.md               Version history + Phase 0/1 fixes
LIMITATIONS.md             Honest scope caveats
```

## Key Design Decisions

### 1. Asymmetric Relevance

Short gold spans (≤2 words: "Governor", "Chair") use substring-only matching.  
Long spans (>2 words: "central bank policy") use substring OR embedding ≥0.72.

**Why:** Generic single-word concepts have high embedding false-positive rate across unrelated chunks about authority/leadership. Substring eliminates noise.

**Validated by:** Unit test `test_ndcg_q5.py` proving nDCG stays ≤1.0 after fix.

### 2. Per-Query Composite Score

Each (method, technique, query) triple gets a composite score. Enables:
- Paired bootstrap significance testing
- Per-question-type analysis
- Variance reporting: SD of composite across queries

### 3. Bounded Metrics

All IR metrics have `assert 0 ≤ metric ≤ 1` at compute time. Runtime safety net for bugs.

### 4. Verdicts (Good / Moderate / Poor)

Per-metric thresholds in `config.py` convert numeric scores to verdicts. Experiment Matrix shows verdicts alongside numbers for quick scanning.

## Extending ChunkArena

### Add a Chunking Method

1. Create `src/chunkarena/chunking/strategies/mymethod.py`
2. Implement chunker that returns list of `{"id": str, "text": str, "start": int, "end": int}`
3. Add to `CHUNK_METHODS` in `config.py`
4. Run `make index CORPUS=Central_banks` to populate Qdrant
5. Run `make benchmark`

See `docs/chunking_methods.md` for full template (~50 lines).

### Add a Corpus

1. Create `data/gold/golden_dataset/MyCorpus.xlsx` with columns:
   - Question, Golden Answer, Facts (semicolon-delimited gold spans)
   - Question_type (Factoid, Conceptual, Definitional, etc.)
   - Domain, Topic, Document Section (optional)
2. Ensure ≥30 queries, ≥5 hard negatives (in_corpus=False)
3. Run `make benchmark CORPUS=MyCorpus`

See `docs/golden_dataset_protocol.md` for creation procedure and validation.

### Calibrate Soft Threshold

```python
from chunkarena.metrics.threshold_calibration import calibrate_soft_threshold
result = calibrate_soft_threshold(gold_spans, chunks, embed_fn)
# result["threshold"] optimizes F1 for your corpus
```

Update `config.SOFT_THRESHOLDS[corpus_name]` to use it.

## Known Limitations

1. **Single embedder:** BGE-M3 fixed. Swap → different rankings.
2. **Embedding proxies:** RAGAS metrics correlate 0.6–0.7 with human judgment. Use with caution.
3. **Fixed retrieval-K:** Top-50 candidates. Different K may rerank methods differently.
4. **Limited query count:** 27 on Central Banks. Phase 2 adds corpora with 100+ queries.
5. **One soft threshold:** Global 0.72. Per-corpus calibration is optional.

See `LIMITATIONS.md` for detailed caveats.

## Citation

```bibtex
@software{chunkarena2024,
  title={ChunkArena: Controlled Benchmark of Chunking Strategies for RAG},
  author={ChunkArena Contributors},
  year={2024},
  url={https://github.com/.../ChunkArena}
}
```

## License

- Code: MIT
- Data: CC0 (public domain)
- Outputs (xlsx, csvs): CC0

## Contact

Issues & PRs: [GitHub Issues](https://github.com/.../ChunkArena/issues)

---

**Status:** Phase 1 (Statistical Rigor) ✅ complete. Phase 2 (Corpus Expansion) in progress.  
**Last Updated:** 2024-05-28
