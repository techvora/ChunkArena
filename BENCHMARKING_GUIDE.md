# ChunkArena Benchmarking Guide

Complete reference for all benchmarking scenarios, what to update, and how to validate.

---

## Table of Contents

1. [Golden Dataset Scenarios](#golden-dataset-scenarios)
2. [Chunking Strategy Scenarios](#chunking-strategy-scenarios)
3. [Retrieval Technique Scenarios](#retrieval-technique-scenarios)
4. [Relevance Matching Scenarios](#relevance-matching-scenarios)
5. [Metric & Threshold Scenarios](#metric--threshold-scenarios)
6. [Validation Checklist](#validation-checklist)

---

## Golden Dataset Scenarios

### Scenario 1.1: Gold Facts Don't Match Chunk Text

**Problem**: Gold facts are semantic summaries, not actual text from documents. Precision@K low (0.15-0.25).

**What to Update**:
- File: `data/gold/golden_dataset/Central_banks.xlsx`
- Column: `Facts`
- Action: Replace summary phrases with actual text spans from source documents
  - ❌ Before: `"manages monetary policy of a country or monetary union"`
  - ✅ After: `"The central bank manages the monetary policy of a country or monetary union and possesses a monopoly on increasing the monetary base."`

**How to Validate**:
```bash
# 1. Run benchmark
source .venv/bin/activate && python -m chunkarena.evaluation

# 2. Check Precision@K in report
# Expected: ≥0.4 (up from 0.2)

# 3. Verify Composite Score improves
# Expected: ≥0.65 (from 0.60)

# 4. Check verdict changes from "Bad" → "Moderate" or "Good"
```

**Expected Impact**:
- Precision@K: +0.15-0.25 (should reach 0.35-0.45)
- Composite: +0.05-0.10
- Verdict: Bad → Moderate (or Good if facts perfectly align)

**Time**: 30-45 min to extract real spans + 30 min benchmark

---

### Scenario 1.2: Gold Dataset Has Wrong Document Source

**Problem**: Facts reference sections not in retrieved chunks, or source doc changed.

**What to Update**:
- File: `data/gold/golden_dataset/Central_banks.xlsx`
- Column: `SOURCE DOC PATH`
- Action: Verify all links point to correct document sections

**How to Validate**:
```bash
# 1. Check raw results for Hit@K
grep "Hit@K" data/results/current/benchmark_report_*.xlsx

# 2. If Hit@K < 0.80, facts likely don't exist in chunks
# 3. Manually verify 3-5 queries: check if gold facts appear in source doc
```

**Expected Impact**:
- Hit@K: Should be ≥0.80 (if facts exist in source)
- If Hit@K stays low, facts don't match any chunks

---

### Scenario 1.3: Expand/Reduce Gold Dataset Size

**Problem**: Need more/fewer test questions for benchmarking.

**What to Update**:
- File: `data/gold/golden_dataset/Central_banks.xlsx`
- Action: Add/remove rows (each row = 1 question)
- Minimum: 10-15 questions for reliable benchmark
- Optimal: 25-30 questions for stable metrics

**How to Validate**:
```bash
# 1. Count rows in golden dataset
python -c "import pandas as pd; print(len(pd.read_excel('data/gold/golden_dataset/Central_banks.xlsx')))"

# 2. Run benchmark - check metric variance
# More questions → lower variance → more reliable scores
```

**Expected Impact**:
- Variance in metrics: decreases with more questions
- Benchmark runtime: +~2 min per 5 questions

---

## Chunking Strategy Scenarios

### Scenario 2.1: Add New Chunking Method

**Problem**: Want to test different chunking (e.g., semantic, hierarchical).

**What to Update**:

1. **Create chunking function** in `src/chunkarena/chunking.py`:
```python
def chunk_my_method(text: str, **kwargs) -> list[str]:
    """Your chunking implementation."""
    # Split logic here
    return chunks
```

2. **Register in config** (`src/chunkarena/config.py`):
```python
CHUNK_METHODS = {
    # ... existing methods ...
    "my_method": {
        "chunk_fn": chunk_my_method,
        "params": {
            "param1": value1,
            "param2": value2,
        }
    }
}
```

3. **Rebuild Qdrant collections**:
```bash
source .venv/bin/activate
make clean-qdrant  # Remove old collections
make index         # Rebuild with new method
```

**How to Validate**:
```bash
# 1. Check collection created
python -c "from chunkarena.evaluation.chunk_store import build_all_stores; build_all_stores()"

# 2. Run benchmark
python -m chunkarena.evaluation

# 3. Compare new method vs baseline
# Check: Hit@K, nDCG@K, Recall@K
```

**Expected Impact**:
- New method should have Hit@K ≥0.80 (if properly implemented)
- Chunk count varies (semantic might have 5-20, fixed might have 50+)
- Precision might improve if chunking preserves context better

**Time**: 30 min implementation + 30 min benchmark

---

### Scenario 2.2: Adjust Chunk Size/Overlap

**Problem**: Current chunks too large/small, losing/gaining context.

**What to Update**:
- File: `src/chunkarena/config.py`
- Parameter examples:
  ```python
  # Fixed size method
  "fixed_size": {"chunk_size": 500, "overlap": 50}  # Change from (1000, 0)
  
  # Sentence method
  "sentence": {"sentences_per_chunk": 3}  # Change from 4
  ```

**How to Validate**:
```bash
# 1. Rebuild with new size
make clean-qdrant && make index

# 2. Analyze chunk distribution
python -c "
from chunkarena.evaluation.chunk_store import build_all_stores
stores = build_all_stores()
for method, store in stores.items():
    points = store.count().count
    print(f'{method}: {points} chunks')
"

# 3. Run benchmark
python -m chunkarena.evaluation

# 4. Compare metrics
# Smaller chunks → higher precision (more specific) but lower recall
# Larger chunks → lower precision but higher recall
```

**Expected Impact**:
- Chunk size ↓ 50% → Precision ↑5-10%, Recall ↓5-10%
- Chunk size ↑ 50% → Precision ↓5-10%, Recall ↑5-10%

**Time**: 5 min config change + 30 min benchmark

---

### Scenario 2.3: Change Document Source/Collection

**Problem**: Want to benchmark on different dataset (not Central_banks).

**What to Update**:

1. **Add documents to**: `data/source_documents/`
2. **Create golden dataset**: `data/gold/golden_dataset/MyDataset.xlsx`
   - Columns: Domain, Topic, Document Section, Question_type, Question, Golden Answer, Facts, Keywords, SOURCE DOC PATH
3. **Update config** (`src/chunkarena/config.py`):
```python
CHUNKARENA_GOLDEN_DATASET = "MyDataset.xlsx"
CHUNK_METHODS = {"my_method": {...}}
```

**How to Validate**:
```bash
# 1. Verify golden dataset loaded
python -c "from chunkarena.evaluation.data_loader import load_questions; questions = load_questions(); print(f'Loaded {len(questions)} questions')"

# 2. Check document source accessible
ls -la data/source_documents/

# 3. Run benchmark
CHUNKARENA_GOLDEN_DATASET=MyDataset.xlsx python -m chunkarena.evaluation
```

**Expected Impact**:
- Metrics depend on document domain and question difficulty
- Baseline Precision@K for new domain might be 0.15-0.40

---

## Retrieval Technique Scenarios

### Scenario 3.1: Add New Retrieval Technique

**Problem**: Want to test new retriever (BM25-only, RRF variant, etc.).

**What to Update**:

1. **Implement retriever** in `src/chunkarena/evaluation/retrieval.py`:
```python
def my_retrieval(query, store, k):
    """Your retrieval logic."""
    return ids, texts, scores
```

2. **Register in runner** (`src/chunkarena/evaluation/runner.py`):
```python
techniques = {
    "my_technique": ((my_ids, my_texts), latency_ms),
    # ... other techniques ...
}
```

**How to Validate**:
```bash
# 1. Run benchmark (new technique included automatically)
python -m chunkarena.evaluation

# 2. Compare new technique vs dense/hybrid
# Check Hit@K, MRR, Precision@K
```

**Expected Impact**:
- Dense: Hit@K ~0.90, Precision ~0.22
- Hybrid: Hit@K ~0.89, Precision ~0.21
- New technique: depends on implementation

---

### Scenario 3.2: Adjust Retrieval Parameters (RETRIEVAL_K, FINAL_K)

**Problem**: Retrieving too many/few docs affects metrics.

**What to Update**:
```python
# src/chunkarena/config.py
RETRIEVAL_K = 50   # Change from 50 to 100 (pre-rerank pool size)
FINAL_K = 5        # Change from 5 to 10 (final returned docs)
```

**How to Validate**:
```bash
# 1. Update config
# 2. Run benchmark
python -m chunkarena.evaluation

# 3. Compare metrics
# RETRIEVAL_K ↑ → minor impact (affects reranking only)
# FINAL_K ↑ → Recall ↑, Precision ↓ (more docs = more noise)
```

**Expected Impact**:
- FINAL_K: 5→10 causes Recall ↑10-15%, Precision ↓10-15%
- RETRIEVAL_K: 50→100 causes <5% metric change

**Time**: 2 min config + 30 min benchmark

---

## Relevance Matching Scenarios

### Scenario 4.1: Gold Facts Don't Match Chunks Semantically

**Problem**: Substring match fails, semantic similarity below threshold. Precision@K ~0.20.

**What to Update**:
- File: `src/chunkarena/config.py`
- Parameter: `SOFT_THRESHOLD`
  ```python
  SOFT_THRESHOLD = 0.72  # Lower to 0.65-0.68 (temporary fix)
  ```

**How to Validate**:
```bash
# 1. Try lower threshold
CHUNKARENA_SOFT_THRESHOLD=0.68 python -m chunkarena.evaluation

# 2. Compare Precision@K
# 0.72 → 0.68 should increase Precision by 5-10%

# 3. Check if improvement is meaningful or just noise
```

**Expected Impact**:
- SOFT_THRESHOLD: 0.72→0.68 causes Precision ↑5-10%
- Warning: Lower threshold risks false positives on generic terms

**⚠️ Use only as temporary fix** - proper fix is improving gold facts (Scenario 1.1)

**Time**: 2 min config + 30 min benchmark

---

### Scenario 4.2: Use Different Relevance Criteria

**Problem**: Current substring+semantic matching too strict.

**What to Update**:
- File: `src/chunkarena/metrics/relevance.py`
- Function: `is_relevant()`
- Options:
  1. Use only semantic matching (remove substring requirement)
  2. Add fuzzy matching (handle typos, stemming)
  3. Use BM25 score as relevance signal

**How to Validate**:
```bash
# 1. Modify relevance function
# 2. Run benchmark
python -m chunkarena.evaluation

# 3. Check if Precision@K improves meaningfully
# Expected: +10-20% if fuzzy matching added
```

**Time**: 30 min implementation + 30 min benchmark

---

## Metric & Threshold Scenarios

### Scenario 5.1: Adjust Composite Score Weights

**Problem**: Hit@K dominates metrics, precision penalty too high.

**What to Update**:
```python
# src/chunkarena/config.py
COMPOSITE_WEIGHTS = {
    "ndcg_at_k": 0.3,      # Change from 0.3 to 0.25
    "mrr": 0.25,
    "hit_at_k": 0.2,       # Change from 0.2 to 0.25 (increase)
    "recall_at_k": 0.15,
    "precision_at_k": 0.1,  # Change from 0.1 to 0.05 (reduce penalty)
}
```

**How to Validate**:
```bash
# 1. Update weights (must sum to 1.0)
# 2. Run benchmark
python -m chunkarena.evaluation

# 3. Check composite score changes
# Should see scores shift based on which metric has high weight
```

**Expected Impact**:
- Higher weight on Hit@K → scores go up (Hit@K is already 0.85)
- Lower weight on Precision@K → scores go up (Precision is 0.20)
- Composite: might shift from 0.60 Bad → 0.65 Moderate

**⚠️ Only change if current weights don't reflect your priorities**

---

### Scenario 5.2: Adjust Verdict Thresholds

**Problem**: All experiments "Bad" because composite threshold too high.

**What to Update**:
```python
# src/chunkarena/config.py
THRESHOLDS = {
    "composite_score": {"good": 0.75, "moderate": 0.65},  # Lower to (0.70, 0.60)?
    "precision_at_k": {"good": 0.7, "moderate": 0.3},    # Lower to (0.5, 0.2)?
    # ... other metrics
}
```

**How to Validate**:
```bash
# 1. Update thresholds
# 2. Run benchmark
python -m chunkarena.evaluation

# 3. Check verdict distribution
# Should see mix of Good/Moderate/Bad, not all Bad
```

**Expected Impact**:
- Lowering thresholds makes more experiments "Good"
- But reduces ability to distinguish performance

**⚠️ Only adjust if your baseline is genuinely good**
- First fix golden dataset (Scenario 1.1)
- Only adjust thresholds if metrics still low with perfect data

---

## Validation Checklist

Use this checklist after making any change:

### Pre-Benchmark
- [ ] Configuration change documented (what, why, expected impact)
- [ ] Code change tested locally (if adding new function)
- [ ] Dependencies installed/updated
- [ ] Golden dataset integrity verified (correct columns, no empty rows)

### Run Benchmark
```bash
# Clean previous results
rm -rf data/results/current/*.xlsx

# Run evaluation
source .venv/bin/activate
python -m chunkarena.evaluation
```

### Post-Benchmark Validation
- [ ] Excel report generated without errors
- [ ] All sheets present: Experiment Matrix, Raw Results, Heatmap, Significance, Per-Question-Type
- [ ] Metrics populated (no NaN, no "N/A" verdict columns)
- [ ] Compare new results vs previous baseline:
  ```bash
  python -c "
  import pandas as pd
  
  new = pd.read_excel('data/results/current/benchmark_report_*.xlsx', sheet_name='Experiment Matrix')
  print(new[['Composite Score', 'Composite Verdict']].head(10))
  
  # Check: Did top methods change? Did composite improve?
  "
  ```
- [ ] Metrics movement makes sense:
  - If threshold lowered → Precision should ↑
  - If chunk size reduced → Precision should ↑, Recall should ↓
  - If new method added → should compare to baseline
- [ ] No regression (old methods shouldn't get worse)

### Statistical Significance
```bash
# Check if differences are real (in Raw Results sheet)
python -c "
import pandas as pd
xls = pd.ExcelFile('data/results/current/benchmark_report_*.xlsx')
sig = pd.read_excel(xls, 'Significance')
print(sig.head())  # Check p-values
"
```
- p < 0.05 = significant difference ✓
- p > 0.05 = difference might be noise ✗

---

## Standard Benchmarking Workflow

### 1. Baseline Benchmark
```bash
# First run to understand current state
python -m chunkarena.evaluation
# Expected: Composite ~0.60, all "Bad" (with summary facts)
```

### 2. Fix Golden Dataset
```bash
# Update Facts column with real text spans (Scenario 1.1)
# Re-run benchmark
python -m chunkarena.evaluation
# Expected: Composite ~0.65-0.70, mix of Moderate/Good
```

### 3. Test Chunking Variations
```bash
# Try different chunk sizes (Scenario 2.2)
for size in 500 750 1000 1500; do
  sed -i "s/\"chunk_size\": [0-9]*/\"chunk_size\": $size/" src/chunkarena/config.py
  make clean-qdrant && make index
  python -m chunkarena.evaluation
  # Record Precision, Recall, Hit@K
done
```

### 4. Test Retrieval Techniques
```bash
# Run once with all techniques (already in code)
python -m chunkarena.evaluation
# Check: Dense vs Hybrid vs Dense+Rerank
# Expected: Dense/Hybrid best for speed, Rerank for quality
```

### 5. Optimize Parameters (if needed)
```bash
# Only if baseline metrics still low:
# Try: lower SOFT_THRESHOLD, adjust weights, improve facts
CHUNKARENA_SOFT_THRESHOLD=0.65 python -m chunkarena.evaluation
# Re-validate composite scores
```

---

## Quick Reference Table

| Scenario | File | Change | Expected Impact | Time |
|----------|------|--------|-----------------|------|
| 1.1: Fix facts | Golden DB | Summaries → Real text | Precision +0.15-0.25 | 45min |
| 2.2: Chunk size | config.py | 1000 → 500 | Precision ↑, Recall ↓ | 35min |
| 3.2: FINAL_K | config.py | 5 → 10 | Recall ↑15%, Precision ↓15% | 35min |
| 4.1: Lower threshold | config.py | 0.72 → 0.68 | Precision ↑5-10% | 35min |
| 5.2: Verdict threshold | config.py | 0.65 → 0.60 | More "Good" verdicts | 35min |

---

## Troubleshooting

### Issue: Benchmark runs but metrics unchanged
- Problem: Changes not actually applied
- Fix: Verify config file saved, Qdrant collections rebuilt, Python cache cleared
  ```bash
  python -c "import chunkarena.config; print(chunkarena.config.SOFT_THRESHOLD)"
  ```

### Issue: Precision stays at 0.20 even after fixing facts
- Problem: Gold facts still don't match chunks
- Fix: 
  1. Verify facts are real text (not summaries) ✓
  2. Check if chunks actually contain the text
  3. Try lowering SOFT_THRESHOLD to 0.65

### Issue: Hit@K drops after changing chunk size
- Problem: Smaller chunks might fragment relevant info
- Fix: Increase overlap % to retain context

---

## When to Run Full Benchmark

**Always run** when:
- ✅ Changing golden dataset
- ✅ Adding/modifying chunking method
- ✅ Changing FINAL_K or retrieval logic
- ✅ Before releasing results

**Can skip** when:
- ❌ Just investigating (use quick scripts)
- ❌ Tuning threshold (check one sample first)

---

**Last Updated**: 2026-05-29
**Status**: Production Ready
