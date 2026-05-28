# Contributing to ChunkArena

## Adding a Chunking Method

1. Create `src/chunkarena/chunking/strategies/mymethod.py`

```python
def chunk(text: str, **kwargs) -> list:
    """Chunk text into a list of strings.
    
    Args:
        text: The input text to chunk
        **kwargs: Method-specific parameters from config
    
    Returns:
        List of chunk strings
    """
    # Your chunking logic here
    chunks = []
    # ... split text into chunks ...
    return chunks
```

2. Register in `src/chunkarena/chunking/__init__.py`:

```python
from .strategies import mymethod

CHUNK_REGISTRY = {
    "mymethod": mymethod.chunk,
    # ... other methods ...
}
```

3. Add to `config.py`:

```python
CHUNK_METHODS = [
    "fixed_size", "overlapping", "sentence",
    "paragraph", "recursive", "header", "semantic",
    "mymethod",  # NEW
]

METHOD_PARAMS = {
    # ... existing ...
    "mymethod": {"chunk_size": 500, "overlap_pct": "10%"},
}
```

4. Index chunks:

```bash
python -m chunkarena.chunking --method mymethod
make index CORPUS=Central_banks
```

5. Run benchmark:

```bash
make benchmark
```

6. Document in `docs/chunking_methods.md` with rationale and parameters.

## Adding a New Metric

1. Create `src/chunkarena/metrics/mymetric.py`

```python
def mymetric(chunks: list, gold_spans: list) -> float:
    """Compute my metric.
    
    Args:
        chunks: Retrieved chunk texts (top-K)
        gold_spans: Gold relevance spans
    
    Returns:
        Metric value in [0, 1]
    """
    assert 0.0 <= result <= 1.0, f"Metric out of bounds: {result}"
    return result
```

2. Export from `src/chunkarena/metrics/__init__.py`

3. Wire into `src/chunkarena/evaluation/runner.py`:

```python
from chunkarena.metrics import mymetric

# In the main evaluation loop:
my_val = mymetric(texts, gold_spans)

raw_results.append({
    # ... existing fields ...
    "mymetric": my_val,
})
```

4. Add to Excel report (`src/chunkarena/reporting/excel_report.py`):

```python
headers = [
    # ... existing ...
    "My Metric",
]
vals = [
    # ... existing ...
    round(row.mymetric, 4),
]
```

5. Document in `docs/metrics.md` with formula, bounds, interpretation.

## Adding a Corpus

### Step 1: Create Golden Dataset

Create `data/gold/golden_dataset/MyCorpus.xlsx` with columns:

| Column | Type | Notes |
|--------|------|-------|
| Domain | str | e.g., "Finance", "Medicine" |
| Topic | str | e.g., "Central Banks", "Cardiology" |
| Document Section | str | e.g., "Definition", "Treatment" |
| Question_type | str | Factoid / Conceptual / Definitional / Aggregative |
| Question | str | Natural language question |
| Golden Answer | str | Expected answer text |
| Facts | str | Semicolon-delimited gold spans |
| Keywords | str | Comma-delimited keywords |

**Requirements:**
- ≥30 queries (100+ preferred)
- ≥5 hard negatives (questions whose answers are NOT in the corpus; mark `in_corpus=False`)
- Diverse question types
- Clear, unambiguous gold spans

### Step 2: Prepare Corpus Text

Place raw text in `data/raw/MyCorpus.txt` or PDF.

### Step 3: Configure

Update `config.py`:

```python
# Optionally: per-corpus settings
SOFT_THRESHOLDS = {
    "Central_banks": 0.72,
    "MyCorpus": 0.75,  # Calibrate if desired
}
```

### Step 4: Run Pipeline

```bash
# Normalize (raw → silver)
python -c "from chunkarena.data import normalize_corpus; normalize_corpus('MyCorpus')"

# Chunk all methods (silver → gold chunks)
python -m chunkarena.chunking --corpus MyCorpus

# Index in Qdrant (chunks → Qdrant)
python -c "from chunkarena.evaluation.chunk_store import build_all_stores; build_all_stores()"

# Benchmark
CHUNKARENA_GOLDEN_DATASET=MyCorpus.xlsx python -m chunkarena.evaluation
```

### Step 5: Document

Add to `data/MANIFEST.md`:

```markdown
## MyCorpus

**Source:** ... (provide attribution, URL, license)
**Size:** X documents, Y words
**Complexity:** Factoid/Conceptual/Mixed
**Domain:** Your domain
**Golden Dataset:** 30 queries, Z hard negatives
**License:** CC-BY / CC0 / other
```

Add to `data/gold/golden_dataset/MyCorpus.md`:

```markdown
# MyCorpus Golden Dataset

## Provenance

Created by: [You]
Date: 2024-MM-DD
Method: Human annotation / LLM + human validation / other

## Schema

- Question_type distribution: Factoid 50%, Conceptual 40%, etc.
- Gold span length: mean X words, median Y words
- Hardness: Z queries with zero relevant chunks in corpus

## Validation

Inter-annotator agreement: κ = 0.85 (if multi-annotator)
```

## Calibrating Soft Threshold

To find the optimal soft-threshold for your corpus:

```python
from chunkarena.metrics.threshold_calibration import calibrate_soft_threshold
from chunkarena.metrics.embedding import get_embedding

# Load chunks and gold spans
chunks = [...]  # List of chunk texts
gold_spans = [...]  # List of gold span texts

# Compute embeddings
chunk_embs = [get_embedding(c) for c in chunks]
span_embs = [get_embedding(s) for s in gold_spans]

# Calibrate
result = calibrate_soft_threshold(
    [(s, e) for s, e in zip(gold_spans, span_embs)],
    [(i, c, e) for i, (c, e) in enumerate(zip(chunks, chunk_embs))],
    get_embedding
)

print(f"Optimal threshold: {result['threshold']}")
print(f"F1: {result['f1_max']}, Precision: {result['precision']}, Recall: {result['recall']}")
```

Update `config.py` with the result.

## Reporting Bugs

1. **Metric out of bounds** (e.g., nDCG > 1.0)
   - Open issue with: corpus, method, technique, query_id
   - Attach affected row from `benchmark_report.xlsx`

2. **Retrieval failure** (chunk not found, index error)
   - Include traceback and corpus name
   - Check Qdrant is running: `telnet localhost 6333`

3. **Accuracy issue** (result doesn't match expected)
   - Provide seed used, exact command run
   - Attach `data/results/*/run_metadata.json` with code hash

## Code Style

- Black formatting (`black src/`)
- Type hints on public functions
- Docstrings on all functions and classes (Google style)
- Unit tests in `tests/unit/` for metric correctness

Run before commit:

```bash
black src/ tests/
pytest tests/unit/
```

## Commit Message Format

```
feat: Brief description

Longer explanation if needed. References #issue if applicable.

Metric impact (if applicable):
- Composite score: ±0.00
- nDCG: ±0.00
- [Other changes]
```

## Review Checklist

Before opening a PR:

- [ ] Tests pass: `pytest tests/unit/`
- [ ] Code formatted: `black src/`
- [ ] No metrics out of bounds (runtime assertions catch these)
- [ ] CHANGELOG.md updated
- [ ] New docs added (if extending functionality)
- [ ] No breaking changes to config.py (or documented migration path)

---

Questions? Open an issue or contact @maintainers.
