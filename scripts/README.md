# Scripts: ChunkArena Entry Points

Scripts in this folder provide entry points for benchmarking workflows. Most are **optional Phase 2 tools** for multi-corpus evaluation. For single-corpus benchmarking, use `make benchmark` instead.

---

## Quick Start

**To benchmark existing chunks:**
```bash
make benchmark CORPUS=Central_banks
```
This uses `src/chunkarena/evaluation/__main__.py` (not scripts).

---

## When to Use Scripts

### Phase 1: Single Corpus (Current)
- ✅ `make benchmark` — Use this
- ❌ Scripts — Not needed. Chunks already indexed.

### Phase 2: Multiple Corpora (Future)
Use scripts to add new corpus from scratch:

1. **Extraction** — PDF/docx → markdown
   ```bash
   python scripts/run_extraction.py
   ```
   Converts raw documents. Output: `data/bronze/extracted/{corpus}.json`

2. **Normalization** — Markdown → atomic units
   ```bash
   python scripts/run_normalization.py
   ```
   Normalizes extracted text. Output: `data/silver/normalized/{corpus}.json`

3. **Chunking** — Atomic units → chunks (7 methods)
   ```bash
   python scripts/run_chunking.py
   ```
   Applies all chunking strategies. Output: `data/gold/chunks/{corpus}_{method}.json`

4. **Indexing & Evaluation**
   ```bash
   make index CORPUS=MyCorpus       # Index chunks in Qdrant
   make benchmark CORPUS=MyCorpus   # Evaluate
   ```

---

## Scripts Reference

| Script | Stage | Input | Output | When |
|--------|-------|-------|--------|------|
| `run_extraction.py` | 1 | Raw PDF/docx | Bronze JSON | New corpus setup |
| `run_normalization.py` | 2 | Bronze JSON | Silver JSON | New corpus setup |
| `run_chunking.py` | 3 | Silver JSON | Chunks (7×) | New corpus setup |
| `multi_corpus_orchestrator.py` | 1-4 | Raw files | Chunks (3+ corpora) | Batch mode |
| `cross_corpus_comparison.py` | Analysis | 2+ reports | Comparison Excel | After 2+ benchmarks |
| `corpus_analysis.py` | Analysis | 1 report | Decision framework | Single corpus insights |

---

## Environment Variables

All scripts respect corpus selection via:
```bash
CHUNKARENA_CORPUS=Banking_system python scripts/run_extraction.py
```

Supported corpora (defined in `data/gold/golden_dataset/`):
- `Central_banks` (default)
- `Banking_system`
- `Interest_rates`

---

## Notes

- Scripts are thin wrappers around core library modules (`chunkarena.*`)
- All path resolution uses `src/chunkarena/config.py` (same as `make benchmark`)
- Run scripts from **project root**
- Requires: `pip install -r requirements.txt` (dependencies)

---

**Last Updated:** 2026-05-29
