#!/usr/bin/env python3
"""Phase 2: Multi-Corpus Expansion.

Orchestrates extraction, normalization, chunking, and evaluation across
multiple corpora (Central_banks, Banking_system, Interest_rates).

Usage:
    python scripts/phase2_multi_corpus.py [--skip-extract] [--skip-norm] [--skip-chunk]

Environment:
    CHUNKARENA_DEVICE: GPU device (default: auto)
    CHUNKARENA_CORPUS: Override to run single corpus only (default: all 3)
"""

import os
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CORPORA = ["Central_banks", "Banking_system", "Interest_rates"]


def run_stage(stage_name: str, env: dict):
    """Execute a pipeline stage with env vars."""
    print(f"\n{'='*70}")
    print(f"{stage_name}")
    print(f"{'='*70}")
    print(f"  Corpus: {env.get('CHUNKARENA_CORPUS', 'unknown')}")
    cmd = f"python -m {stage_name.lower().replace(' ', '_')}"
    result = subprocess.run(cmd, shell=True, env=env, cwd=PROJECT_ROOT)
    if result.returncode != 0:
        print(f"✗ {stage_name} failed")
        return False
    print(f"✓ {stage_name} done")
    return True


def phase2_main():
    device = os.getenv("CHUNKARENA_DEVICE", "auto")
    single_corpus = os.getenv("CHUNKARENA_CORPUS")
    corpora = [single_corpus] if single_corpus else CORPORA

    skip_extract = "--skip-extract" in sys.argv
    skip_norm = "--skip-norm" in sys.argv
    skip_chunk = "--skip-chunk" in sys.argv

    for corpus in corpora:
        print(f"\n\n{'#'*70}")
        print(f"# CORPUS: {corpus}")
        print(f"{'#'*70}")

        base_env = os.environ.copy()
        base_env.update({
            "CHUNKARENA_CORPUS": corpus,
            "CHUNKARENA_DEVICE": device,
        })

        # Stage 1: Extraction (PDF/docx → markdown JSON)
        if not skip_extract:
            if not run_stage("Extraction", base_env):
                print(f"Skipping {corpus} (extraction failed)")
                continue

        # Stage 2: Normalization (markdown → atomic units JSON)
        if not skip_norm:
            if not run_stage("Normalization", base_env):
                print(f"Skipping {corpus} (normalization failed)")
                continue

        # Stage 3: Chunking (atomic units → chunks for all 7 methods)
        if not skip_chunk:
            if not run_stage("Chunking", base_env):
                print(f"Skipping {corpus} (chunking failed)")
                continue

        # Stage 4: Evaluation (Qdrant + metrics)
        print(f"\n{'='*70}")
        print(f"Evaluation: {corpus}")
        print(f"{'='*70}")
        result = subprocess.run(
            "python -m chunkarena.evaluation",
            shell=True,
            env=base_env,
            cwd=PROJECT_ROOT
        )
        if result.returncode != 0:
            print(f"✗ Evaluation failed for {corpus}")
            continue
        print(f"✓ Evaluation done for {corpus}")

    print(f"\n\n{'#'*70}")
    print("# Phase 2 Complete")
    print(f"{'#'*70}")
    print("Output reports in: data/results/current/benchmark_report_*.xlsx")


if __name__ == "__main__":
    phase2_main()
