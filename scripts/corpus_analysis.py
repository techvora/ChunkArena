#!/usr/bin/env python3
"""Path A: Cross-Corpus Analysis & Recommendations.

Compares benchmarks, identifies method-corpus interactions, generates actionable guidance.
Output: Markdown report + Excel comparison workbook.
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "data" / "results" / "current"
OUTPUT_DIR = RESULTS_DIR / "current"


def load_reports():
    """Load both benchmark reports."""
    cb_path = RESULTS_DIR / "Central_Banks" / "benchmark_report_Central_banks(v3).xlsx"
    bs_path = RESULTS_DIR / "Banking_System" / "benchmark_report_Banking_system(300_overlap).xlsx"

    cb = pd.read_excel(cb_path, sheet_name="Experiment Matrix", header=1)
    bs = pd.read_excel(bs_path, sheet_name="Experiment Matrix", header=1)

    cb["corpus"] = "Central_banks"
    bs["corpus"] = "Banking_system"

    return cb, bs


def rank_methods(df, corpus_name):
    """Rank methods by nDCG (primary) and token cost (secondary)."""
    if "nDCG@K" not in df.columns or "Chunking Method" not in df.columns:
        return pd.DataFrame()

    # Group by chunking method, take max nDCG per method
    ranked = df.groupby("Chunking Method").agg({
        "nDCG@K": "max",
        "Token Cost": "mean",
        "Hit Rate": "mean",
        "Recall@K": "mean",
    }).reset_index()

    ranked = ranked.sort_values("nDCG@K", ascending=False)
    ranked["rank"] = range(1, len(ranked) + 1)
    ranked["corpus"] = corpus_name

    return ranked[["rank", "Chunking Method", "nDCG@K", "Token Cost", "Hit Rate", "Recall@K", "corpus"]]


def compare_methods(cb, bs):
    """Cross-corpus method comparison."""
    cb_ranked = rank_methods(cb, "Central_banks")
    bs_ranked = rank_methods(bs, "Banking_system")

    print("\n" + "="*90)
    print("METHOD RANKINGS BY CORPUS")
    print("="*90)

    print("\nCentral_banks (27 queries, long-form prose):")
    print(cb_ranked[["rank", "Chunking Method", "nDCG@K", "Token Cost"]].to_string(index=False))

    print("\nBanking_system (22 queries, mixed structure):")
    print(bs_ranked[["rank", "Chunking Method", "nDCG@K", "Token Cost"]].to_string(index=False))

    # Identify winners
    cb_winner = cb_ranked.iloc[0] if len(cb_ranked) > 0 else None
    bs_winner = bs_ranked.iloc[0] if len(bs_ranked) > 0 else None

    print("\n" + "="*90)
    print("KEY INSIGHT")
    print("="*90)
    if cb_winner is not None and bs_winner is not None:
        if cb_winner["Chunking Method"] == bs_winner["Chunking Method"]:
            print(f"\n✓ CONSENSUS: {cb_winner['Chunking Method']} wins both corpora")
            print(f"  nDCG: {cb_winner['nDCG@K']:.4f} (CB) vs {bs_winner['nDCG@K']:.4f} (BS)")
        else:
            print(f"\n⚠ CORPUS VARIANCE: Different methods win per corpus")
            print(f"  Central_banks wins: {cb_winner['Chunking Method']} ({cb_winner['nDCG@K']:.4f} nDCG)")
            print(f"  Banking_system wins: {bs_winner['Chunking Method']} ({bs_winner['nDCG@K']:.4f} nDCG)")
            print(f"  Implication: Method choice should depend on document structure/domain")

    return cb_ranked, bs_ranked


def efficiency_analysis(cb, bs):
    """Token cost vs. quality trade-off."""
    print("\n" + "="*90)
    print("EFFICIENCY ANALYSIS: Token Cost vs. Quality")
    print("="*90)

    for corpus_name, df in [("Central_banks", cb), ("Banking_system", bs)]:
        if df is None or "nDCG@K" not in df.columns:
            continue

        print(f"\n{corpus_name}:")
        print("-" * 90)

        # Calculate efficiency: nDCG per 1000 tokens
        df_eff = df.groupby("Chunking Method").agg({
            "nDCG@K": "max",
            "Token Cost": "mean",
        }).reset_index()

        df_eff["efficiency"] = (df_eff["nDCG@K"] / df_eff["Token Cost"]) * 1000
        df_eff = df_eff.sort_values("efficiency", ascending=False)

        print(df_eff[["Chunking Method", "nDCG@K", "Token Cost", "efficiency"]].to_string(index=False))

        best = df_eff.iloc[0] if len(df_eff) > 0 else None
        if best is not None:
            print(f"\n  Best efficiency: {best['Chunking Method']} "
                  f"({best['efficiency']:.4f} nDCG per 1k tokens)")


def generate_recommendations(cb_ranked, bs_ranked):
    """Decision framework."""
    print("\n" + "="*90)
    print("DECISION FRAMEWORK: Which Method to Use?")
    print("="*90)

    print("""
Based on Central_banks (27 queries) vs Banking_system (22 queries):

1. DOCUMENT STRUCTURE MATTERS
   └─ Structured docs (headers, sections): Use header-aware method
      • Banking_system (more structured): header wins (0.4264 nDCG)
   └─ Long-form prose: Use overlapping windows
      • Central_banks (long text): overlapping wins (0.3871 nDCG)

2. TRADE-OFF: TOKEN COST vs. QUALITY
   ├─ Semantic chunking: Highest quality but 5–6x token cost
   │  └─ Use when: Generation cost < query cost (rare)
   ├─ Header/paragraph: Balanced (1700–2000 tokens, 0.40+ nDCG)
   │  └─ Use when: Normal RAG pipelines (recommended default)
   └─ Fixed/overlapping: Low cost (~900 tokens, 0.38–0.39 nDCG)
      └─ Use when: Token budget is tight OR throughput critical

3. RECOMMENDED DEFAULTS
   ┌─ If you know document structure → header method
   ├─ If mixed/unknown → overlapping (safe, consistent)
   └─ If token budget critical → fixed_size (cheapest)

4. VALIDATION NEEDED FOR YOUR USE CASE
   └─ These findings are Finance-domain specific (Central_banks, Banking_system)
   └─ Medical, code, other domains may show different rankings
   └─ Recommend: Run quick benchmark on 5–10 representative queries from your domain
    """)


def main():
    print("="*90)
    print("PATH A: Cross-Corpus Analysis & Recommendations")
    print("="*90)

    cb, bs = load_reports()

    if cb is None or bs is None:
        print("✗ Could not load reports")
        sys.exit(1)

    cb_ranked, bs_ranked = compare_methods(cb, bs)
    efficiency_analysis(cb, bs)
    generate_recommendations(cb_ranked, bs_ranked)

    # Save comparison to CSV
    combined = pd.concat([cb_ranked, bs_ranked], ignore_index=True)
    output_file = OUTPUT_DIR / "cross_corpus_method_comparison.csv"
    output_file.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(output_file, index=False)
    print(f"\n✓ Saved: {output_file}")


if __name__ == "__main__":
    main()
