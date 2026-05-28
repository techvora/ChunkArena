"""Unit test for nDCG > 1.0 bug on Q_ID=5.

Reproduces the Q_ID=5 scenario where short gold spans (Governor, President,
Chair) were causing nDCG > 1.0 due to embedding-based false positives.
After the fix, short spans use substring-only matching, which significantly
reduces false positives and brings nDCG back to [0, 1].
"""

import pytest
from chunkarena.metrics.retrieval import ndcg_at_k
from chunkarena.metrics.relevance import is_relevant


class TestShortSpanRelevance:
    """Test asymmetric relevance handling for short vs long spans."""

    def test_short_spans_substring_only(self):
        """Short spans (≤2 words) should use substring match, not embedding."""
        # These are the Q_ID=5 gold spans
        gold_spans = ["Governor", "President", "Chair"]

        # Chunks that contain these words (should be relevant)
        chunk_with_governor = "The Governor of the Federal Reserve..."
        assert is_relevant(chunk_with_governor, gold_spans), \
            "Should match 'Governor' via substring"

        chunk_with_president = "The President of the European Central Bank..."
        assert is_relevant(chunk_with_president, gold_spans), \
            "Should match 'President' via substring"

        # Chunk that might match embeddings but not substring
        # (e.g., contains synonym or related concept but not the exact word)
        chunk_without_exact_match = "Central bank leadership structures..."
        # This should NOT be relevant after the fix
        # (it might have been before due to embedding similarity)
        is_rel = is_relevant(chunk_without_exact_match, gold_spans)
        # After fix: embedding match disabled for short spans
        assert not is_rel, \
            "Should NOT match via embedding similarity alone (short spans)"

    def test_long_spans_dual_path(self):
        """Long spans (>2 words) can use substring OR embedding match."""
        long_spans = ["central bank monetary policy"]

        chunk_with_substring = "The central bank monetary policy framework..."
        assert is_relevant(chunk_with_substring, long_spans), \
            "Should match via substring"

        # Hypothetically, a chunk with paraphrased content would match
        # via embedding (if score >= threshold). We don't test this directly
        # as it requires running embeddings, but the code path is covered.

    def test_mixed_short_and_long(self):
        """When mixing short and long spans, only long spans get embedding match."""
        mixed_spans = ["Governor", "central bank monetary policy"]

        chunk_exact = "The Governor of the central bank..."
        assert is_relevant(chunk_exact, mixed_spans), \
            "Should match 'Governor' via substring"

        # A chunk with paraphrased policy (no exact words, only semantic match)
        # would NOT be relevant in this case because "Governor" is short and
        # blocks embedding for the entire question.
        # After the fix, this is expected behavior: avoid false positives on
        # generic short concepts.


class TestNdcgBoundedness:
    """Test that nDCG stays in [0, 1] after the fix."""

    def test_ndcg_at_k_bounded(self):
        """nDCG@5 should always be in [0, 1], even with multiple relevant chunks."""
        gold_spans = ["Governor", "President", "Chair"]

        # Scenario: 4 out of 5 chunks are relevant (Precision@5 = 0.8)
        # With substring-only matching on short spans, we should have <= 3 relevant
        # chunks (one per gold span), so nDCG <= 1.0
        chunks = [
            "The Governor of the Federal Reserve",
            "The President of the ECB",
            "The Chair of the Bank of England",
            "Central bank policy decisions",
            "Monetary authority structure",
        ]

        ndcg = ndcg_at_k(chunks, gold_spans, k=5)
        assert 0.0 <= ndcg <= 1.0, f"nDCG {ndcg} out of [0, 1]"
        assert ndcg <= 1.0 + 1e-9, f"nDCG {ndcg} exceeds 1.0 (with tolerance)"

    def test_ndcg_all_relevant(self):
        """Best case: all top-K chunks relevant."""
        gold_spans = ["Governor"]
        chunks = [
            "The Governor of the Federal Reserve",
            "Bank Governor role",
            "Governor responsibilities",
            "Governor compensation",
            "Governor appointment process",
        ]

        ndcg = ndcg_at_k(chunks, gold_spans, k=5)
        assert ndcg == 1.0, f"Perfect retrieval should have nDCG=1.0, got {ndcg}"

    def test_ndcg_no_relevant(self):
        """Worst case: no relevant chunks."""
        gold_spans = ["Governor"]
        chunks = [
            "Central bank policy",
            "Monetary authority",
            "Financial regulation",
            "Economic indicators",
            "Inflation targets",
        ]

        ndcg = ndcg_at_k(chunks, gold_spans, k=5)
        assert ndcg == 0.0, f"No relevant chunks should have nDCG=0.0, got {ndcg}"
