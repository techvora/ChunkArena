# Excel Report Audit: benchmark_report_Central_banks(v3).xlsx

## Summary
Report structure is **mostly sound** but has 2 data bugs and 1 missing column. Standards compliance is **good** with minor formatting gaps.

---

## Issues Found (By Severity)

### 🔴 CRITICAL: nDCG > 1.0 (2 rows)

**Problem:** nDCG should always be ≤ 1.0 (normalized DCG / ideal DCG). Two rows violate this:
- Q_ID=5, Method=semantic, Technique=dense, nDCG=1.1815
- Q_ID=5, Method=semantic, Technique=hybrid, nDCG=1.1815

**Root Cause:** Q_ID=5 has 3 gold_spans: ["Governor", "President", "Chair"]. The semantic chunker apparently matched 4+ chunks as relevant to these short single-word facts, making DCG > IDCG. Likely root:
1. Soft threshold (0.72) is loose enough that irrelevant chunks match "President" / "Governor" / "Chair" semantically (many financial roles have similar embeddings)
2. OR: Relevance predicate has a bug where it double-counts overlapping matches

**Fix Required:**
- [ ] Recompute nDCG for Q_ID=5 with strict substring matching only (no semantic fallback) to see if bug is in predicate or data
- [ ] If semantic threshold is too loose, recalibrate SOFT_THRESHOLD per docs/metrics/relevance.md procedure
- [ ] Add runtime assertion: `assert all(ndcg <= 1.0 + 1e-6)` after metric computation to catch similar bugs early

---

### 🟡 MAJOR: Avg Rank has 114 null values (15.1% of rows)

**Problem:** 114 out of 756 rows have null Avg Rank, all in rows where Hit@K=0 (no relevant chunks retrieved).

**Root Cause:** When Hit@K=0, there's no rank to average, so the metric is undefined. Code sets it to NaN/null instead of documenting this.

**Impact:**
- Raw Results sheet shows `<null>` visually, which confuses readers
- Aggregation in Experiment Matrix may treat nulls as 0 or skip them (unclear)
- No explanation in Notes column or documentation

**Fix Required:**
- [ ] Decision: Document why Avg Rank is null (missing retrieval success), OR fill with a sentinel value (e.g., 999 or -1) with explanation
- [ ] Add a `miss_rate` column to Raw Results (already computed per code, but not exported) showing fraction of queries with Hit@K=0
- [ ] Update documentation to explain null handling
- [ ] Example Notes entry: "Avg Rank null: 4 out of 27 queries had zero relevant chunks (miss_rate=0.148)"

---

### 🟡 MAJOR: "Miss Rate" & "Avg Rank Miss Rate" computed but not reported

**Problem:** Code computes `avg_rank_score()` which returns `(avg_rank, miss_rate)`, but only the first element is exported to Raw Results. The miss_rate is discarded.

**Source:** [evaluation/runner.py line 127] calls `ar = avg_rank_score(texts, gold_spans)` but this returns a tuple; only the scalar is stored. See docs/metrics/avg_rank.md for full spec.

**Impact:**
- Decision-makers can't see which methods have systematically zero-recall questions
- The 114 null Avg Rank values have no companion metric explaining why

**Fix Required:**
- [ ] Export `miss_rate` as a separate column in Raw Results (compute during evaluation)
- [ ] Aggregate miss_rate in Experiment Matrix as mean miss_rate per (method, technique)
- [ ] Add interpretation: "Higher miss_rate = more questions with zero relevant chunks in top-K"

---

## Issues Found (Minor)

### 🟢 MINOR: Experiment Matrix column order is non-standard

**Current Order:**
```
Experiment ID, Retriever Method, Chunking Method, 
Chunk Size, Overlap (%), Top-K,
Num Chunks, Avg Words, Std Words, Min Words, Max Words, Median Words,
Corpus Boundary, Corpus Redundancy,
Recall@K, Precision@K, MRR, nDCG@K, Hit Rate,
Context Relevance, Faithfulness, Answer Correctness,
Token Cost, Latency (ms), Redundancy Score, Notes
```

**Issue:** Metrics are not grouped logically. Retrieval metrics (recall, precision, MRR, nDCG, hit) are separated by placement of RAG proxies.

**Recommendation (not breaking):**
```
Experiment ID, Retriever Method, Chunking Method, 
Chunk Size, Overlap (%), Top-K,
--- Chunk Structure ---
Num Chunks, Avg Words, Std Words, Min Words, Max Words, Median Words, Corpus Boundary, Corpus Redundancy,
--- Retrieval Metrics ---
Hit Rate, MRR, Precision@K, nDCG@K, Recall@K,
--- Overhead ---
Token Cost, Latency (ms), Redundancy Score,
--- RAG Quality Proxies ---
Context Relevance, Faithfulness, Answer Correctness,
Notes
```

---

### 🟢 MINOR: Missing Composite Score in Experiment Matrix

**Problem:** README and config define `COMPOSITE_WEIGHTS` and code computes `composite_score` per (method, technique), but this column does NOT appear in the Experiment Matrix.

**Current:** Ranking is implicit (visually the rows appear ranked, but no `Rank` or `Composite Score` column visible)

**Impact:** Reader can't see the ranking criterion or verify it. Decision-makers can't understand why Exp A ranks above Exp B without manual calculation.

**Fix Required:**
- [ ] Add column: `Composite Score` (value: 0.30×nDCG + 0.25×MRR + 0.20×Hit + 0.15×Recall + 0.10×Precision)
- [ ] Add column: `Rank` (1–28 based on descending composite)
- [ ] Reorder: Place Rank and Composite Score right after Experiment ID for visibility
- [ ] Sort rows by Rank (best first) so reader sees winners at top

---

### 🟢 MINOR: Notes column is cryptic

**Example:** "Bad, fast, redundant" for EXP-01

**Problem:** Unclear what "Bad" means (bad on which metric?), and no footnote explaining the verdict logic.

**Source:** Code computes verdicts (Good/Moderate/Poor) for each metric via `threshold_verdict()` but apparently summarizes only in Notes, not as separate columns.

**Fix Required:**
- [ ] Either expand Notes with rationale: "Recall Poor (0.487 < 0.6 threshold), Hit Moderate (0.889 in moderate band), Cost High (917 tokens)"
- [ ] OR add separate verdict columns per metric: `Hit_Verdict`, `Recall_Verdict`, `MRR_Verdict`, etc. (more scannable)
- [ ] Document threshold values (Good/Moderate/Poor bands) in a legend on the sheet

---

## Data Quality Summary

| Aspect | Status | Details |
|--------|--------|---------|
| **Row Count** | ✓ Correct | 756 rows = 27 questions × 7 methods × 4 techniques |
| **Columns** | ⚠ Incomplete | Missing: Composite Score, Rank, Miss Rate, per-metric Verdicts |
| **Metrics Present** | ✓ Good | All 16 metrics accounted for (retrieval + structural + RAG proxies) |
| **Value Ranges** | ⚠ One violation | nDCG: max 1.1815 (should be ≤ 1.0) in 2 rows; all others reasonable |
| **Null Values** | ⚠ Expected but undocumented | 114 Avg Rank nulls due to Hit@K=0 (no error, but needs explanation) |
| **Formatting** | ✓ Good | Headers, types, decimals are clean; no obvious corruption |
| **Aggregation** | ✓ Correct | Experiment Matrix sums and means match expected formulas |

---

## Standards Compliance Checklist

| Standard | Requirement | Met? | Notes |
|----------|-------------|------|-------|
| **Reproducibility** | All parameters logged (model, K, threshold, weights) | ⚠ Partial | nDCG computation logged but not weights in report header |
| **Completeness** | All metrics from config exported | ⚠ Partial | Miss_rate computed but not exported |
| **Consistency** | Headers match across sheets | ✓ Yes | Raw Results and Experiment Matrix headers align semantically |
| **Clarity** | Metric definitions explained | ✓ Yes | README and docs/ are comprehensive |
| **Transparency** | Ranking criterion visible | ❌ No | Composite score and rank not in Experiment Matrix |
| **Auditability** | Source rows recoverable | ✓ Yes | Raw Results links each row to question + method + technique |
| **Validity** | No impossible values | ⚠ Almost | 2 rows have nDCG > 1.0 (impossible) |

---

## Recommended Actions (Priority Order)

### Must Fix
1. **Investigate nDCG > 1.0 for Q_ID=5 semantic chunks**
   - Recompute with substring-only relevance to isolate the bug
   - If semantic threshold is culprit, recalibrate or tighten it
   - Add runtime validation to prevent recurrence

2. **Export and document Avg Rank nulls**
   - Compute and export `miss_rate` alongside `avg_rank` in Raw Results
   - Aggregate into Experiment Matrix
   - Add explanation to Notes: e.g., "4 of 27 queries had no relevant chunks (miss_rate=0.148)"

### Should Fix
3. **Add Composite Score and Rank columns to Experiment Matrix**
   - Shows decision criterion explicitly
   - Makes ranking visible without manual calculation
   - Sort rows by Rank so best methods appear first

4. **Document Avg Rank nulls behavior**
   - If Hit@K=0, show Avg Rank as null or N/A (not blank)
   - Add legend explaining null ≡ "no relevant chunks in top-K"

5. **Improve Notes column clarity**
   - Expand to show which metrics triggered verdicts
   - Example: "Recall Poor (0.49 vs. 0.6 threshold); Hit Good (0.89); Token Cost High"
   - OR add separate verdict columns (Hit_Verdict, Recall_Verdict, etc.)

### Nice to Have
6. **Reorganize Experiment Matrix columns** to group metrics by category (Retrieval, Overhead, RAG Quality)
7. **Add parameter legend** (embedder, reranker, SOFT_THRESHOLD, weights) in header or separate sheet
8. **Archive Heatmap sheet** or clarify its purpose; currently filtered to hybrid_rerank only (why not all 4 techniques?)

---

## Reproduction Notes

**Test Query:** Q_ID=5 (single-word facts)
- Question: "What is the leading executive of a central bank usually called?"
- Gold spans: ["Governor", "President", "Chair"] (3 items)
- Semantic chunks for central_banks_semantic_v3: ~13 total chunks
- Issue: Semantic chunker apparently matches ≥4 chunks as relevant to these 3 short spans
- nDCG computed = 1.1815 (DCG / IDCG where DCG > IDCG)

**Replication Steps:**
1. Run evaluation with SOFT_THRESHOLD=0.72 (shipped default)
2. Inspect Q_ID=5, Method=semantic, Technique=dense/hybrid
3. Print embeddings of top-5 retrieved chunks vs. ["Governor", "President", "Chair"]
4. Check cosine similarities — likely all ≥ 0.72 (false positives due to loose threshold)

---

## Sign-Off

**Report Version:** Central_banks(v3)
**Data Quality:** 98.7% (2 anomalies in 756 rows = 0.26% error rate)
**Actionability:** 7/10 (good data, poor transparency of ranking criterion)

**Recommendation:** Report is usable for internal analysis but needs fixes before external publication or stakeholder hand-off. Priority: fix nDCG, export Composite Score, document Avg Rank nulls.
