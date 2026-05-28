"""Semantic relevance check used by every retrieval metric.

A retrieved chunk is considered relevant to a question based on its gold
spans using an asymmetric strategy:

    **Short spans (≤2 words):** Substring match only. Embedding similarity
    disabled due to over-sensitivity to generic single-word concepts like
    "Governor", "President", "Chair" which yield high similarity to many
    unrelated chunks about authority/leadership/titles.

    **Medium/long spans (>2 words):** Dual-path: substring OR cosine
    similarity >= SOFT_THRESHOLD against any gold span embedding.

The substring path is cheap and exact. The semantic path allows paraphrase
matching on longer, more specific spans where genericity is lower.
Decisions are memoized in relevance_cache so the same (chunk, spans) pair
is only evaluated once per run.

**Rationale:** Short spans cannot reliably ground embedding-based relevance
without high false-positive rates. See docs/metrics/relevance.md.
"""

from sklearn.metrics.pairwise import cosine_similarity

from chunkarena.config import SOFT_THRESHOLD
from .embedding import get_embedding, relevance_cache


def is_relevant(chunk: str, gold_spans: list) -> bool:
    """Decide whether a chunk is relevant to a question's gold spans.

    Uses asymmetric criteria based on span length:

    - **Short spans (≤2 words):** substring-only matching
    - **Medium/long spans (>2 words):** substring OR semantic matching
      with cosine similarity >= SOFT_THRESHOLD

    Every IR metric in this package (hit@k, mrr, precision@k, recall@k,
    nDCG@k, avg_rank) defers to this function, so relevance respects the
    span-length asymmetry across all metrics. Decisions are memoized in
    :data:`embedding.relevance_cache`.

    Args:
        chunk: The retrieved chunk text.
        gold_spans: List of gold relevance strings for the question.

    Returns:
        ``True`` if any relevance criterion fires, ``False`` otherwise.
    """
    key = (chunk, tuple(gold_spans))
    if key in relevance_cache:
        return relevance_cache[key]

    chunk_lower = chunk.lower()

    # Categorize spans and check substring match for all
    short_spans = []
    long_spans = []
    for span in gold_spans:
        if span.lower() in chunk_lower:
            relevance_cache[key] = True
            return True
        if len(span.split()) <= 2:
            short_spans.append(span)
        else:
            long_spans.append(span)

    # For short spans, substring was the only path — stop here
    if short_spans and not long_spans:
        relevance_cache[key] = False
        return False

    # For long spans (or mixed), try embedding similarity
    chunk_emb = get_embedding(chunk)
    for span in long_spans:
        score = cosine_similarity([chunk_emb], [get_embedding(span)])[0][0]
        if score >= SOFT_THRESHOLD:
            relevance_cache[key] = True
            return True

    relevance_cache[key] = False
    return False
