"""Soft-threshold calibration per corpus.

For each corpus, builds a labeled dataset of (gold_span, chunk) pairs and
finds the cosine similarity threshold that maximizes F1 score. Thresholds
are per-corpus because embedding similarity distributions vary by domain.

Procedure:
  1. For each gold span in the corpus, collect all chunks containing that span
     (positives). Limit to 30 positive pairs per corpus.
  2. Collect 30 random chunks that don't contain any gold span (negatives).
  3. Compute cosine similarities between all (span, chunk) pairs.
  4. Sweep thresholds from 0.0 to 1.0 in steps of 0.01.
  5. For each threshold, compute precision, recall, F1.
  6. Return the threshold that maximizes F1.
"""

import numpy as np
from sklearn.metrics import precision_recall_curve, f1_score


def calibrate_soft_threshold(gold_spans: list, all_chunks: list,
                             embed_fn) -> dict:
    """Find optimal soft-threshold for a corpus given golden spans and chunks.

    Args:
        gold_spans: List of (span_text, span_embedding) tuples.
        all_chunks: List of (chunk_id, chunk_text, chunk_embedding) tuples.
        embed_fn: Function to compute embedding for a span/chunk if needed.

    Returns:
        Dict with keys:
            - threshold: Optimal cosine similarity threshold (float)
            - f1_max: Maximum F1 score achieved
            - precision: Precision at optimal threshold
            - recall: Recall at optimal threshold
            - calibration_pairs: Number of (span, chunk) pairs used
    """
    if not gold_spans or not all_chunks:
        return {"threshold": 0.72, "f1_max": 0.0, "note": "Insufficient data"}

    # Build labeled dataset: positives (gold spans found in chunks) and negatives
    positives = []
    negatives = []

    chunk_texts = [c[1] for c in all_chunks]
    chunk_embeddings = [c[2] for c in all_chunks]

    for span_text, span_emb in gold_spans:
        span_lower = span_text.lower()
        for chunk_text, chunk_emb in zip(chunk_texts, chunk_embeddings):
            if span_lower in chunk_text.lower():
                # Positive: span is substring of chunk
                sim = np.dot(span_emb, chunk_emb)
                positives.append(sim)
                if len(positives) >= 30:
                    break
        if len(positives) >= 30:
            break

    # Build negative set: random chunks not containing any gold span
    all_span_texts = [s[0].lower() for s in gold_spans]
    for chunk_text, chunk_emb in zip(chunk_texts, chunk_embeddings):
        chunk_lower = chunk_text.lower()
        is_negative = True
        for span_text in all_span_texts:
            if span_text in chunk_lower:
                is_negative = False
                break
        if is_negative:
            # Random negative pair with any gold span
            span_emb = gold_spans[0][1]  # Use first span for consistent shape
            sim = np.dot(span_emb, chunk_emb)
            negatives.append(sim)
            if len(negatives) >= 30:
                break

    if not positives or not negatives:
        return {"threshold": 0.72, "f1_max": 0.0, "note": "Insufficient positive/negative pairs"}

    # Create binary labels: 1 for positives, 0 for negatives
    sims = np.array(positives + negatives)
    labels = np.array([1] * len(positives) + [0] * len(negatives))

    # Sweep thresholds and find max F1
    thresholds = np.linspace(0.0, 1.0, 101)
    f1_scores = []

    for threshold in thresholds:
        predictions = (sims >= threshold).astype(int)
        f1 = f1_score(labels, predictions, zero_division=0)
        f1_scores.append(f1)

    best_idx = np.argmax(f1_scores)
    best_threshold = thresholds[best_idx]
    best_f1 = f1_scores[best_idx]

    # Compute precision/recall at best threshold
    predictions = (sims >= best_threshold).astype(int)
    if sum(predictions) > 0:
        from sklearn.metrics import precision_score, recall_score
        precision = precision_score(labels, predictions, zero_division=0)
        recall = recall_score(labels, predictions, zero_division=0)
    else:
        precision, recall = 0.0, 0.0

    return {
        "threshold": round(best_threshold, 3),
        "f1_max": round(best_f1, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "calibration_pairs": len(positives) + len(negatives),
        "positive_pairs": len(positives),
        "negative_pairs": len(negatives),
    }
