# ChunkArena: Complete Project Guide

**Version:** 1.0.0-beta.1  
**Status:** Publication-ready  
**Last Updated:** 2026-05-28

---

## What is ChunkArena?

**Project Idea:** Benchmarking tool that compares 7 text chunking strategies for RAG (Retrieval-Augmented Generation).

**Key Finding:** Method rankings vary by document type. Header-aware chunking wins on structured docs (+3% nDCG); overlapping windows win on long-form prose. No universal winner.

**Data:** 2 Finance corpora (74 questions total)  
**Metrics:** 16 metrics (retrieval, structural, quality proxies)  
**Statistical Rigor:** Paired bootstrap significance testing (95% CI)

**Output:** Excel reports showing which chunking method performs best on your corpus.

---

## Getting Started (90 seconds)

**You have chunks in Qdrant. To benchmark:**

```bash
make benchmark CORPUS=Your_Corpus
```

**Output:** `data/results/current/benchmark_report_Your_Corpus.xlsx`

**Time:** ~5 minutes on GPU

That's it. No other files needed.

---

## Files at a Glance

| File | Purpose |
|------|---------|
| **README.md** | Main entry, headline results |
| **PROJECT_STRUCTURE.md** | This file — complete guide |
| **PUBLICATION.md** | Full academic paper (methods, results, limitations) |
| **BLOG_POST_DRAFT.md** | For practitioners (decision framework) |
| **STATUS.md** | Project status & publication readiness |
| **LIMITATIONS.md** | What this benchmark can/cannot do |
| **CHANGELOG.md** | Version history |
| **CONTRIBUTING.md** | How to add methods, metrics, corpora |
| **Makefile** | Build targets (`make benchmark`, `make install`) |
| **requirements.txt** | Python dependencies (pinned versions) |
| **pyproject.toml** | Python packaging config |
| **CITATION.cff** | How to cite this project |

---

## Directory Tree (Essential Only)

```
ChunkArena/
│
├── README.md                           # 👈 START HERE
├── PUBLICATION.md                      # Academic paper
├── BLOG_POST_DRAFT.md                  # Blog post
├── STATUS.md                           # Project status
├── PROJECT_STRUCTURE.md                # This file
│
├── LICENSE                             # MIT license
├── CITATION.cff                        # Citation metadata
├── CONTRIBUTING.md                     # How to extend
├── LIMITATIONS.md                      # Known scope boundaries
├── CHANGELOG.md                        # Version history
│
├── Makefile                            # Build targets (make benchmark, make install)
├── requirements.txt                    # Pinned dependencies
├── pyproject.toml                      # Python packaging config
├── .gitignore                          # Git exclusions
│
├── src/chunkarena/                     # Core library
│   ├── __init__.py
│   ├── config.py                       # Configuration (corpus-aware)
│   ├── metrics/
│   │   ├── __init__.py
│   │   ├── retrieval/                  # Hit, MRR, nDCG, Recall, Precision
│   │   ├── quality/                    # Context relevance, faithfulness, etc.
│   │   ├── structural/                 # Redundancy, boundary, token cost
│   │   ├── relevance.py                # Asymmetric relevance predicate
│   │   ├── embedding.py                # BGE-M3 loader + caching
│   │   └── threshold_calibration.py    # Per-corpus threshold optimization
│   │
│   ├── chunking/                       # Chunking strategies registry
│   │   ├── __init__.py
│   │   └── strategies/                 # 7 methods (fixed, overlapping, etc.)
│   │
│   ├── evaluation/                     # Evaluation orchestration
│   │   ├── __init__.py
│   │   ├── runner.py                   # Main entry point
│   │   ├── retrieval.py                # Dense, hybrid, reranking
│   │   ├── significance.py             # Bootstrap testing
│   │   ├── data_loader.py              # Golden dataset loader
│   │   └── chunk_store.py              # Qdrant + BM25 indexing
│   │
│   ├── reporting/                      # Excel report generation
│   │   ├── __init__.py
│   │   └── excel_report.py             # Multi-sheet workbook builder
│   │
│   └── extraction/                     # Document processing (optional)
│       ├── __init__.py
│       └── pipeline.py                 # PDF/docx → markdown
│
├── scripts/                            # Executable entry points
│   ├── run_extraction.py               # Stage 1: PDF → markdown
│   ├── run_normalization.py            # Stage 2: Markdown → atomic units
│   ├── run_chunking.py                 # Stage 3: Atomic units → chunks
│   ├── run_evaluation.py               # Stage 5: Chunks → metrics ⭐ USE THIS
│   ├── multi_corpus_orchestrator.py    # (Optional) Batch mode for 3+ corpora
│   ├── cross_corpus_comparison.py      # (Optional) Compare corpus benchmarks
│   └── corpus_analysis.py              # (Optional) Analyze single corpus results
│
├── tests/unit/                         # Test suite
│   └── test_ndcg_q5.py                 # Metric correctness test
│
└── data/                               # Data (golden, results)
    ├── gold/
    │   ├── golden_dataset/
    │   │   ├── Central_banks.xlsx      # 27 queries (Phase 1)
    │   │   ├── Banking_system.xlsx     # 22 queries (Phase 2)
    │   │   └── Interest_rates.xlsx     # 25 queries (Phase 2 ready)
    │   └── chunks/                     # Chunked outputs (per corpus)
    │
    ├── silver/normalized/              # Atomic units (per corpus)
    │   ├── Central_banks.json
    │   └── Banking_system_normalized.json
    │
    └── results/current/                # Benchmark reports
        ├── benchmark_report_Central_banks.xlsx
        ├── benchmark_report_Banking_system.xlsx
        ├── CROSS_CORPUS_ANALYSIS.md
        └── archive/                    # Historical results (keep for reference)
```

---

## Script Usage Guide

### Core Pipeline (Use These)

| Script | Purpose | When to Run |
|--------|---------|------------|
| `run_extraction.py` | PDF/docx → markdown | Once per corpus (upstream) |
| `run_normalization.py` | Markdown → atomic units | Once per corpus (upstream) |
| `run_chunking.py` | Atomic units → chunks | Once per corpus, when chunking logic changes |
| **`run_evaluation.py`** | **Chunks → metrics** | **Every time you want results** ⭐ |

**Normal workflow:**
```bash
# First time (complete pipeline):
make benchmark CORPUS=My_Corpus

# Later runs (if chunks/embeddings unchanged):
make benchmark CORPUS=My_Corpus  # Re-scores with latest metrics
```

---

### Analysis Scripts (Optional)

| Script | Purpose | When to Use |
|--------|---------|------------|
| `multi_corpus_orchestrator.py` | Batch benchmark 3+ corpora | Phase 2b (cross-domain) |
| `cross_corpus_comparison.py` | Compare 2+ corpus benchmarks | After benchmarking multiple corpora |
| `corpus_analysis.py` | Analyze single corpus (decision framework) | Already done; results in CROSS_CORPUS_ANALYSIS.md |

**You probably don't need these unless:**
- Running 3+ corpora and want automated batch mode
- Comparing multiple benchmark runs
- Deep-diving into a specific corpus's metrics

---

## What You Need (Minimal)

**To reproduce benchmark on existing corpus:**
```
✅ Chunks (already in Qdrant)
✅ Golden dataset (data/gold/golden_dataset/*.xlsx)
✅ Just run: make benchmark CORPUS=Your_Corpus
```

**Files you actually use:**
- `src/chunkarena/evaluation/runner.py` (called by make benchmark)
- `src/chunkarena/evaluation/significance.py` (statistical testing)
- `src/chunkarena/reporting/excel_report.py` (output generation)
- `data/results/current/benchmark_report_*.xlsx` (outputs)

---

## What's Extra (Kept for Reference)

| Item | Why Kept | Can Delete? |
|------|----------|-----------|
| `data/results/archive/` | Historical results, reproducibility | Yes, if you don't care about v1/v2/v3 versions |
| `CHANGELOG.md` | Version history | Yes, git log is authoritative |
| `tests/unit/test_ndcg_q5.py` | Validates metric fix | No; proves nDCG ≤ 1.0 |
| `multi_corpus_orchestrator.py` | Future Phase 2b automation | Yes, if not doing cross-domain |
| `cross_corpus_comparison.py` | Analysis already done | Yes, results in CROSS_CORPUS_ANALYSIS.md |
| `corpus_analysis.py` | Analysis already done | Yes, results in CROSS_CORPUS_ANALYSIS.md |

---

## Cleanup Summary

**Removed (not used):**
- ~~wiki_scraper.py~~ (unused tool)
- ~~data/results/comparisons/~~ (replaced by CROSS_CORPUS_ANALYSIS.md)
- ~~.chunk_bench/~~ (external tool)
- ~~.wiki_scrap/~~ (external tool)

**Renamed (better names):**
- phase2_multi_corpus.py → multi_corpus_orchestrator.py
- phase2_cross_corpus_analysis.py → cross_corpus_comparison.py
- phase2_path_a_analysis.py → corpus_analysis.py

**Kept (essential):**
- All core pipeline scripts
- All metrics code
- README, docs, publication files
- Golden datasets + results

---

## Quick Reference: What to Run

```bash
# Your current state: Chunks in Qdrant, ready to evaluate

# Run this:
make benchmark CORPUS=Your_Corpus

# Output: data/results/current/benchmark_report_Your_Corpus.xlsx

# That's it. No other files needed.
```

---

**Document Version:** 1.0  
**Audience:** Users and contributors  
**Last Updated:** 2026-05-28
