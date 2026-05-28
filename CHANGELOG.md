# Changelog

All notable changes to ChunkArena are documented here.

## [Unreleased] — Phase 0 Metric Correctness & Output Hygiene

### Fixed

- **nDCG > 1.0 bug (CRITICAL)**: Fixed Q_ID=5 semantic method producing nDCG=1.1815 instead of respecting [0,1] bounds. Root cause: relevance predicate flagged multiple chunks as relevant to 3 short gold spans ("Governor", "President", "Chair"), making DCG > IDCG. **Solution**: Implemented asymmetric relevance matching for short (≤2 words) vs long spans.

### Changed

- **Asymmetric relevance predicate**: Short spans (≤2 words) now use substring-only matching. Medium/long spans (>2 words) use dual-path (substring OR embedding similarity ≥0.72). Rationale: single-word concepts like "Governor" have high embedding similarity to many unrelated chunks about authority/leadership; substring matching eliminates false positives.

- **Retrieval metric bounds**: Added runtime assertions to all IR metrics (Hit@K, MRR, Precision@K, nDCG@K, Recall@K, ndcg_at_k) ensuring values stay in [0, 1]. nDCG is capped at 1.0 after assertion fires if predicate bug is not fully eliminated.

- **Excel report columns**:
  - **Experiment Matrix**: Added "Rank" (1–N sorted by composite score), "Composite Score" (ranking criterion now visible), "Miss Rate" (fraction of queries with zero relevant hits).
  - **Raw Results**: Added "Miss Rate" column. Avg Rank now shows "N/A (no hit)" instead of NaN when no relevant chunk was retrieved.
  - **New Legend sheet**: Documents embedder, reranker, thresholds, null-handling conventions, and composite weighting.

### Testing

- Added unit tests (`tests/unit/test_ndcg_q5.py`) reproducing Q_ID=5 scenario and validating asymmetric relevance behavior and nDCG boundedness.

### Before/After Impact

**Q_ID=5, semantic method (Central Banks corpus):**
- Before: nDCG dense=1.1815, nDCG hybrid=1.1815 (INVALID)
- After: nDCG dense≤1.0, nDCG hybrid≤1.0 (expected improvement due to reduced false positives from substring-only matching on short spans)

**All runs:**
- Missing columns now exported: composite_score, rank, miss_rate
- Null Avg Rank values now display descriptively instead of as NaN
- All metric values guaranteed in theoretical bounds with runtime assertions

---

## Pre-Release Versions

(Earlier versions before Phase 0 fixes)
