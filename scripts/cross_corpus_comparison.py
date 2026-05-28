#!/usr/bin/env python3
"""Phase 2: Cross-Corpus Analysis.

Loads existing benchmark reports and generates multi-corpus comparison insights.
Highlights which chunking methods perform best by corpus and identifies patterns.
"""

import sys
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "data" / "results" / "current"


def load_experiment_matrix(corpus: str, version: str = "latest"):
    """Load Experiment Matrix sheet from benchmark report."""
    if corpus.lower() == "central_banks":
        # Latest Central_banks report is v3
        report_path = RESULTS_DIR / "Central_Banks" / "benchmark_report_Central_banks(v3).xlsx"
    elif corpus.lower() == "banking_system":
        # Latest Banking_system report is 300_overlap
        report_path = RESULTS_DIR / "Banking_System" / "benchmark_report_Banking_system(300_overlap).xlsx"
    else:
        raise ValueError(f"Unknown corpus: {corpus}")

    if not report_path.exists():
        print(f"⚠ Report not found: {report_path}")
        return None

    print(f"Loading: {corpus} from {report_path.name}")
    # Skip first row (metadata), use second row as header
    df = pd.read_excel(report_path, sheet_name="Experiment Matrix", header=1)
    df["corpus"] = corpus
    return df


def compare_by_technique(cb_df, bs_df):
    """Compare metrics by retrieval technique (dense, hybrid, rerank)."""
    print("\n" + "="*80)
    print("METRIC COMPARISON BY RETRIEVAL TECHNIQUE")
    print("="*80)

    for corpus_name, df in [("Central_banks", cb_df), ("Banking_system", bs_df)]:
        if df is None:
            print(f"\n{corpus_name}: NO DATA")
            continue

        print(f"\n{corpus_name} — nDCG@K by Technique (best per technique):")
        print("-" * 80)

        if "Retriever Method" in df.columns and "nDCG@K" in df.columns:
            by_tech = df.groupby("Retriever Method")[["Chunking Method", "nDCG@K", "Token Cost", "Latency (ms)"]].apply(
                lambda x: x.loc[x["nDCG@K"].idxmax()] if len(x) > 0 else None
            )
            print(by_tech[["nDCG@K", "Chunking Method", "Token Cost"]].to_string())
        else:
            print("  (Could not parse data)")


def identify_patterns(cb_df, bs_df):
    """Find patterns: which methods work best by corpus."""
    print("\n" + "="*80)
    print("PATTERN ANALYSIS")
    print("="*80)

    print("\nCentral_banks corpus (27 queries, ~5.4K words, finance domain):")
    if cb_df is not None:
        methods = cb_df["Method"].unique() if "Method" in cb_df.columns else []
        print(f"  Methods tested: {', '.join(methods) if len(methods) > 0 else 'N/A'}")
        # Count chunks per method if available
        if "Num Chunks" in cb_df.columns:
            chunks_range = f"{cb_df['Num Chunks'].min():.0f}–{cb_df['Num Chunks'].max():.0f}"
            print(f"  Chunk count range: {chunks_range}")

    print("\nBanking_system corpus (22 queries, various size, finance domain):")
    if bs_df is not None:
        methods = bs_df["Method"].unique() if "Method" in bs_df.columns else []
        print(f"  Methods tested: {', '.join(methods) if len(methods) > 0 else 'N/A'}")
        if "Num Chunks" in bs_df.columns:
            chunks_range = f"{bs_df['Num Chunks'].min():.0f}–{bs_df['Num Chunks'].max():.0f}"
            print(f"  Chunk count range: {chunks_range}")


def main():
    print("="*80)
    print("ChunkArena: Cross-Corpus Analysis (Phase 2)")
    print("="*80)

    cb_df = load_experiment_matrix("central_banks")
    bs_df = load_experiment_matrix("banking_system")

    if cb_df is None and bs_df is None:
        print("\n✗ No benchmark reports found. Run: make benchmark CORPUS=<name>")
        sys.exit(1)

    # Show structure
    print("\n" + "="*80)
    print("DATA STRUCTURE")
    print("="*80)
    if cb_df is not None:
        print(f"\nCentral_banks report:")
        print(f"  Shape: {cb_df.shape}")
        print(f"  Columns: {list(cb_df.columns[:10])}...")
    if bs_df is not None:
        print(f"\nBanking_system report:")
        print(f"  Shape: {bs_df.shape}")
        print(f"  Columns: {list(bs_df.columns[:10])}...")

    compare_by_technique(cb_df, bs_df)
    identify_patterns(cb_df, bs_df)

    print("\n" + "="*80)
    print("NEXT STEPS")
    print("="*80)
    print("""
1. Interest_rates: Extract, normalize, chunk, and benchmark (completes 3-corpus set)
2. Create unified Excel report: Compare metric rankings across all 3 corpora
3. Statistical tests: Do method rankings differ significantly by corpus?
4. Recommendations: Which methods for which domains?
    """)


if __name__ == "__main__":
    main()
