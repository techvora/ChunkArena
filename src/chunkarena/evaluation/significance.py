"""Paired bootstrap significance testing for method comparisons.

For every pairwise method comparison, runs 10,000 bootstrap resamples over
the query set to compute 95% confidence intervals on composite score
differences. Methods are marked "TIED" when CIs overlap.

Formula: For each resample, re-sample N queries (with replacement) and
recompute mean composite score per method. CI is the [2.5%, 97.5%] percentile
of the distribution of (score_A - score_B) across resamples.
"""

import numpy as np
import pandas as pd
from itertools import combinations


def paired_bootstrap_ci(scores_a: np.ndarray, scores_b: np.ndarray,
                        n_resamples: int = 10000,
                        ci: float = 0.95) -> dict:
    """Compute paired bootstrap CI on mean difference between two groups.

    Args:
        scores_a: Array of scores for method A (per query).
        scores_b: Array of scores for method B (per query).
        n_resamples: Number of bootstrap resamples (default 10000).
        ci: Confidence interval level (default 0.95 for 95% CI).

    Returns:
        Dict with keys:
            - delta_mean: Mean difference (A - B)
            - ci_lower: Lower CI bound
            - ci_upper: Upper CI bound
            - p_value: Two-tailed p-value
            - tied: Boolean, True if CI crosses zero
    """
    assert len(scores_a) == len(scores_b), \
        f"Scores must have same length. Got {len(scores_a)} and {len(scores_b)}"

    n = len(scores_a)
    deltas = np.zeros(n_resamples)

    np.random.seed(42)  # Reproducible resampling
    for i in range(n_resamples):
        idx = np.random.choice(n, size=n, replace=True)
        mean_a = scores_a[idx].mean()
        mean_b = scores_b[idx].mean()
        deltas[i] = mean_a - mean_b

    # Compute CI
    alpha = 1 - ci
    lower_pct = alpha / 2 * 100
    upper_pct = (1 - alpha / 2) * 100
    ci_lower = np.percentile(deltas, lower_pct)
    ci_upper = np.percentile(deltas, upper_pct)

    # Compute p-value: proportion of resamples where delta has opposite sign
    delta_mean = deltas.mean()
    p_value = min(
        (deltas >= 0).mean(),
        (deltas <= 0).mean()
    ) * 2  # Two-tailed

    tied = (ci_lower <= 0 <= ci_upper)

    return {
        "delta_mean": delta_mean,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "p_value": p_value,
        "tied": tied,
    }


def pairwise_significance_matrix(raw_df: pd.DataFrame) -> dict:
    """Compute pairwise significance tests for all method combinations.

    For each (method, technique) pair in raw_df, extracts composite scores
    per query and runs paired bootstrap against all other pairs. Returns
    a dict mapping (pair_a, pair_b) -> significance result.

    Args:
        raw_df: DataFrame with columns "method", "technique", "question_id",
                and "composite_score" (per-query score, or computed inline).

    Returns:
        Dict mapping (method_a, technique_a, method_b, technique_b)
        -> significance test result dict (with delta_mean, ci_lower, ci_upper,
           p_value, tied).
    """
    if "composite_score" not in raw_df.columns:
        raise ValueError("raw_df must have 'composite_score' column")

    # Get unique (method, technique) pairs
    pairs = raw_df[["method", "technique"]].drop_duplicates().values.tolist()
    pairs = [(m, t) for m, t in pairs]

    results = {}

    # All pairwise comparisons
    for (method_a, tech_a), (method_b, tech_b) in combinations(pairs, 2):
        key = (method_a, tech_a, method_b, tech_b)

        # Extract scores per query for each pair
        mask_a = (raw_df["method"] == method_a) & (raw_df["technique"] == tech_a)
        mask_b = (raw_df["method"] == method_b) & (raw_df["technique"] == tech_b)

        scores_a = raw_df.loc[mask_a, "composite_score"].values
        scores_b = raw_df.loc[mask_b, "composite_score"].values

        if len(scores_a) == 0 or len(scores_b) == 0:
            continue

        # Ensure same query set (both should have same questions)
        # For now, assume they do; in practice, filter to common queries
        min_len = min(len(scores_a), len(scores_b))
        scores_a = scores_a[:min_len]
        scores_b = scores_b[:min_len]

        result = paired_bootstrap_ci(scores_a, scores_b)
        results[key] = result

    return results


def significance_matrix_to_dataframe(results: dict) -> pd.DataFrame:
    """Convert pairwise significance results to a displayable DataFrame.

    Args:
        results: Dict from pairwise_significance_matrix().

    Returns:
        DataFrame with columns:
        - Method_A, Technique_A, Method_B, Technique_B
        - Delta (Mean): Mean difference in composite score
        - CI_Lower, CI_Upper: 95% confidence interval bounds
        - P_Value: Two-tailed p-value
        - Interpretation: "A Better" / "B Better" / "TIED"
    """
    rows = []
    for (m_a, t_a, m_b, t_b), result in results.items():
        delta = result["delta_mean"]
        ci_lower = result["ci_lower"]
        ci_upper = result["ci_upper"]
        p_val = result["p_value"]
        tied = result["tied"]

        if tied:
            interpretation = "TIED"
        elif delta > 0:
            interpretation = "A Better"
        else:
            interpretation = "B Better"

        rows.append({
            "Method_A": m_a,
            "Technique_A": t_a,
            "Method_B": m_b,
            "Technique_B": t_b,
            "Delta_Mean": round(delta, 4),
            "CI_Lower": round(ci_lower, 4),
            "CI_Upper": round(ci_upper, 4),
            "P_Value": round(p_val, 4),
            "Interpretation": interpretation,
        })

    return pd.DataFrame(rows).sort_values("Delta_Mean", ascending=False)
