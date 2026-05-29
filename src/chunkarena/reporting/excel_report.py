"""Excel report builder.

Writes a single consolidated 3-sheet benchmark workbook:

    Experiment Matrix  Flat result table with one row per (method,
                       technique) including chunk quality stats,
                       retrieval metrics, and auto-generated notes.
    Raw Results        Per-question per-technique scores for drilldown.
    Heatmap            All techniques x all methods sorted by composite
                       score (high to low) with color scales for visual
                       comparison.

The top-level function build_workbook takes the summary, raw, and stats
dataframes produced by the runner and saves the styled report to
BENCHMARK_XLSX. This is the sole output artifact — no separate CSV files
are generated.
"""

from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter
from openpyxl.formatting.rule import ColorScaleRule

from pathlib import Path
from chunkarena.config import BENCHMARK_XLSX, GOLDEN_DATASET_PATH


DARK_BLUE  = "1F3864"
MED_BLUE   = "2F5496"
HEADER_BG  = "1F3864"
HEADER_FG  = "FFFFFF"
ALT_ROW    = "EBF3FB"


def hfont(size=11, bold=True, color=HEADER_FG):
    return Font(name="Arial", size=size, bold=bold, color=color)


def bfont(size=10, bold=False, color="000000"):
    return Font(name="Arial", size=size, bold=bold, color=color)


def hfill(color=HEADER_BG):
    return PatternFill("solid", fgColor=color)


def cfill(color):
    return PatternFill("solid", fgColor=color)


def tborder():
    s = Side(style="thin", color="BFBFBF")
    return Border(left=s, right=s, top=s, bottom=s)


def ca():
    return Alignment(horizontal="center", vertical="center", wrap_text=True)


def la():
    return Alignment(horizontal="left", vertical="center", wrap_text=True)


def hrow(ws, row_num, cols):
    for col, val in enumerate(cols, 1):
        c = ws.cell(row=row_num, column=col, value=val)
        c.font = hfont(); c.fill = hfill()
        c.alignment = ca(); c.border = tborder()


def col_widths(ws, widths):
    for col, w in enumerate(widths, 1):
        ws.column_dimensions[get_column_letter(col)].width = w


def build_workbook(summary_df, raw_df, final_k, method_params=None, stats_df=None, significance_df=None, qtype_df=None):
    print("\nBuilding Excel report...")

    wb = Workbook()
    wb.remove(wb.active)

    _build_experiment_matrix_sheet(wb, summary_df, final_k, method_params or {}, stats_df)
    _build_raw_results_sheet(wb, raw_df)
    _build_heatmap_sheet(wb, summary_df)
    if significance_df is not None and len(significance_df) > 0:
        _build_significance_sheet(wb, significance_df)
    if qtype_df is not None and len(qtype_df) > 0:
        _build_qtype_sheet(wb, qtype_df)
    _build_legend_sheet(wb)

    wb.save(BENCHMARK_XLSX)
    print(f"\nExcel report saved -> {BENCHMARK_XLSX}")


def _build_experiment_matrix_sheet(wb, summary_df, final_k, method_params, stats_df=None):
    ws = wb.create_sheet("Experiment Matrix")

    headers = [
        # [ID] - identification and ranking
        "Experiment ID", "Rank", "Composite Score", "Composite Verdict",
        # [Config] - chunking configuration
        "Retriever Method", "Chunking Method", "Chunk Size", "Overlap (%)", "Top-K",
        # [Structure] - chunk quality stats
        "Num Chunks", "Avg Words", "Std Words", "Min Words", "Max Words", "Median Words",
        "Corpus Boundary", "Corpus Redundancy",
        # [Retrieval] - retrieval metrics with verdicts
        "Hit Rate", "Hit Verdict", "Miss Rate", "Recall@K", "Recall Verdict",
        "Precision@K", "Precision Verdict", "MRR", "MRR Verdict", "nDCG@K", "nDCG Verdict",
        # [Quality] - Embedding-based proxy metrics (see Legend sheet)
        "Semantic Context Alignment", "Answer-Chunk Semantic Proximity", "Answer-Span Semantic Match",
        # [Overhead] - computational costs
        "Token Cost", "Latency (ms)", "Redundancy Score", "Redundancy Verdict",
        # [Notes]
        "Notes",
    ]

    # Dataset info banner row
    _ds_name = Path(GOLDEN_DATASET_PATH).stem
    n_header_cols = len(headers)  # dynamic based on headers list
    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=n_header_cols)
    c = ws.cell(row=1, column=1, value=f"Golden Dataset: {_ds_name}")
    c.font = Font(name="Arial", size=12, bold=True, color=DARK_BLUE)
    c.alignment = la()
    ws.row_dimensions[1].height = 26
    hrow(ws, 2, headers)
    ws.row_dimensions[2].height = 32

    # Build a method -> chunk stats lookup
    stats_lookup = {}
    if stats_df is not None:
        for _, srow in stats_df.iterrows():
            stats_lookup[srow["method"]] = srow

    df = summary_df.sort_values(
        "rank", ascending=True
    ).reset_index(drop=True)

    lat_median = df["avg_latency_ms"].median() if len(df) else 0.0
    tc_median  = df["avg_token_cost"].median() if len(df) else 0.0

    def make_note(row):
        parts = [str(row["composite_score_verdict"])]
        if lat_median > 0 and row["avg_latency_ms"] < lat_median * 0.7:
            parts.append("fast")
        elif lat_median > 0 and row["avg_latency_ms"] > lat_median * 1.3:
            parts.append("slow")
        if tc_median > 0 and row["avg_token_cost"] > tc_median * 1.3:
            parts.append("high token cost")
        if row["redundancy"] >= 0.6:
            parts.append("redundant")
        return ", ".join(parts)

    # Column indices for left-aligned text columns (1-indexed)
    text_cols = {1, 5, 6, len(headers)}  # Experiment ID, Retriever Method, Chunking Method, Notes

    for r_idx, row in enumerate(df.itertuples(index=False), 3):
        exp_id = f"EXP-{r_idx - 2:02d}"
        params = method_params.get(row.method, {"chunk_size": "-", "overlap_pct": "-"})
        st = stats_lookup.get(row.method, {})

        vals = [
            # [ID]
            exp_id,
            row.rank,
            round(row.composite_score, 4),
            row.composite_score_verdict if hasattr(row, "composite_score_verdict") else "-",
            # [Config]
            row.technique,
            row.method,
            params.get("chunk_size", "-"),
            params.get("overlap_pct", "-"),
            final_k,
            # [Structure]
            int(st.get("num_chunks", 0)) if st is not None and len(st) else "-",
            round(st.get("avg_words", 0), 2) if st is not None and len(st) else "-",
            round(st.get("std_words", 0), 2) if st is not None and len(st) else "-",
            int(st.get("min_words", 0)) if st is not None and len(st) else "-",
            int(st.get("max_words", 0)) if st is not None and len(st) else "-",
            round(st.get("median_words", 0), 2) if st is not None and len(st) else "-",
            round(st.get("boundary_ratio", 0), 4) if st is not None and len(st) else "-",
            round(st.get("collection_redundancy", 0), 4) if st is not None and len(st) else "-",
            # [Retrieval]
            round(row.hit_at_k, 4),
            row.hit_at_k_verdict if hasattr(row, "hit_at_k_verdict") else "-",
            round(row.miss_rate, 4),
            round(row.recall_at_k, 4),
            row.recall_at_k_verdict if hasattr(row, "recall_at_k_verdict") else "-",
            round(row.precision_at_k, 4),
            row.precision_at_k_verdict if hasattr(row, "precision_at_k_verdict") else "-",
            round(row.mrr, 4),
            row.mrr_verdict if hasattr(row, "mrr_verdict") else "-",
            round(row.ndcg_at_k, 4),
            row.ndcg_at_k_verdict if hasattr(row, "ndcg_at_k_verdict") else "-",
            # [Quality] - Embedding-based proxies
            round(row.context_relevance, 4),
            round(row.faithfulness, 4),
            round(row.answer_correctness, 4),
            # [Overhead]
            int(round(row.avg_token_cost)),
            round(row.avg_latency_ms, 2),
            round(row.redundancy, 4),
            row.redundancy_verdict if hasattr(row, "redundancy_verdict") else "-",
            # [Notes]
            make_note(row._asdict() if hasattr(row, "_asdict") else row.__dict__),
        ]

        alt = cfill(ALT_ROW) if r_idx % 2 == 0 else None
        for c_idx, val in enumerate(vals, 1):
            c = ws.cell(row=r_idx, column=c_idx, value=val)
            c.font = bfont(size=9, bold=(c_idx <= 3))
            c.alignment = la() if c_idx in text_cols else ca()
            c.border = tborder()
            if alt:
                c.fill = alt

    ws.freeze_panes = "D3"

    n_rows = len(df) + 2
    # Higher better: Composite (C), Hit Rate (R), Recall (U), Precision (W), MRR (Y), nDCG (AA),
    # Context Relevance (AC), Faithfulness (AD), Answer Correctness (AE)
    for col_idx in [3, 18, 21, 23, 25, 27, 29, 30, 31]:
        col_letter = get_column_letter(col_idx)
        ws.conditional_formatting.add(
            f"{col_letter}3:{col_letter}{n_rows}",
            ColorScaleRule(start_type="min", start_color="F8696B",
                           mid_type="percentile", mid_value=50, mid_color="FFEB84",
                           end_type="max", end_color="63BE7B")
        )
    # Lower better: Miss Rate (T), Token Cost (AF), Latency (AG), Redundancy (AH)
    for col_idx in [20, 32, 33, 34]:
        col_letter = get_column_letter(col_idx)
        ws.conditional_formatting.add(
            f"{col_letter}3:{col_letter}{n_rows}",
            ColorScaleRule(start_type="min", start_color="63BE7B",
                           mid_type="percentile", mid_value=50, mid_color="FFEB84",
                           end_type="max", end_color="F8696B")
        )

    col_widths(ws, [
        13, 6, 14, 12,                    # ID, Rank, Score, Composite Verdict
        16, 16, 12, 12, 7,                # Retriever, Method, Size, Overlap, K
        12, 11, 11, 11, 11, 13, 14, 16,  # Chunk stats
        10, 10, 10, 10, 10, 12, 10, 8, 10, 8, 10, # Retrieval (Hit, Hit V, Miss, Recall, Recall V, Prec, Prec V, MRR, MRR V, nDCG, nDCG V)
        16, 13, 18,                       # CR, Faith, AC
        12, 14, 14, 10,                   # Cost, Latency, Redundancy, Redundancy V
        32,                               # Notes
    ])


def _build_raw_results_sheet(wb, raw_df):
    ws = wb.create_sheet("Raw Results")
    ws.freeze_panes = "E2"

    raw_cols = ["Method", "Technique", "Q_ID", "Question",
                "Hit@K", "Miss Rate", "MRR", "Precision@K", "nDCG@K", "Recall@K",
                "Avg Rank", "Redundancy", "Boundary",
                "Context Relevance", "Faithfulness", "Answer Correctness",
                "Token Cost", "Latency (ms)"]
    hrow(ws, 1, raw_cols)

    raw_disp = raw_df[[
        "method", "technique", "question_id", "question",
        "hit_at_k", "miss_rate", "mrr", "precision_at_k", "ndcg_at_k", "recall_at_k",
        "avg_rank", "redundancy", "boundary",
        "context_relevance", "faithfulness", "answer_correctness",
        "token_cost", "latency_ms"
    ]].copy()

    # Format avg_rank: replace NaN with descriptive text
    import pandas as pd
    raw_disp["avg_rank"] = raw_disp["avg_rank"].apply(
        lambda x: "N/A (no hit)" if pd.isna(x) else round(x, 2)
    )

    for r_idx, row in enumerate(raw_disp.itertuples(index=False), 2):
        alt = cfill(ALT_ROW) if r_idx % 2 == 0 else None
        for ci, val in enumerate(row, 1):
            c = ws.cell(row=r_idx, column=ci, value=val)
            c.font = bfont(size=9)
            c.alignment = la() if ci == 4 else ca()
            c.border = tborder()
            if alt:
                c.fill = alt

    col_widths(ws, [14, 16, 6, 50, 8, 10, 8, 12, 9, 10, 10, 12, 10, 16, 13, 18, 12, 14])
    ws.row_dimensions[1].height = 28


def _build_heatmap_sheet(wb, summary_df):
    ws = wb.create_sheet("Heatmap")

    metrics_heat = ["hit_at_k", "mrr", "precision_at_k", "ndcg_at_k",
                    "recall_at_k", "context_relevance", "faithfulness",
                    "answer_correctness", "redundancy", "composite_score"]
    m_labels_heat = ["Hit@K", "MRR", "Precision@K", "nDCG@K", "Recall@K",
                     "Context Relev.", "Faithfulness", "Answer Correct.",
                     "Redundancy", "Composite"]

    # All techniques × all methods, sorted by composite score (high → low)
    heat_data = summary_df.sort_values(
        "composite_score", ascending=False
    ).reset_index(drop=True)

    n_cols = 2 + len(m_labels_heat)  # Method + Technique + metrics
    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=n_cols)
    c = ws["A1"]
    _ds_name = Path(GOLDEN_DATASET_PATH).stem
    c.value = f"Performance Heatmap — {_ds_name} — All Techniques (sorted by Composite Score)"
    c.font = Font(name="Arial", size=13, bold=True, color=DARK_BLUE)
    c.alignment = ca()
    ws.row_dimensions[1].height = 28

    hrow(ws, 2, ["Method", "Technique"] + m_labels_heat)

    for r_idx, row in enumerate(heat_data.itertuples(index=False), 3):
        c = ws.cell(row=r_idx, column=1, value=row.method)
        c.font = bfont(bold=True); c.border = tborder(); c.alignment = la()
        c = ws.cell(row=r_idx, column=2, value=row.technique)
        c.font = bfont(); c.border = tborder(); c.alignment = la()
        for ci, met in enumerate(metrics_heat, 3):
            val = getattr(row, met)
            cell = ws.cell(row=r_idx, column=ci, value=round(val, 4))
            cell.font = bfont(); cell.alignment = ca(); cell.border = tborder()
        ws.row_dimensions[r_idx].height = 20

    n_heat = len(heat_data)
    data_start = 3
    data_end = n_heat + 2
    # Higher better: columns 3..10 (Hit through Answer Correct.) and column 12 (Composite)
    for ci in list(range(3, 11)) + [12]:
        cl = get_column_letter(ci)
        ws.conditional_formatting.add(
            f"{cl}{data_start}:{cl}{data_end}",
            ColorScaleRule(start_type="min", start_color="F8696B",
                           mid_type="percentile", mid_value=50, mid_color="FFEB84",
                           end_type="max", end_color="63BE7B")
        )
    # Lower better: column 11 (Redundancy)
    cl = get_column_letter(11)
    ws.conditional_formatting.add(
        f"{cl}{data_start}:{cl}{data_end}",
        ColorScaleRule(start_type="min", start_color="63BE7B",
                       mid_type="percentile", mid_value=50, mid_color="FFEB84",
                       end_type="max", end_color="F8696B")
    )

    col_widths(ws, [18, 16, 10, 10, 12, 10, 10, 14, 12, 16, 12, 12])


def _build_significance_sheet(wb, significance_df):
    """Build a Significance Testing sheet with pairwise bootstrap results."""
    ws = wb.create_sheet("Significance")
    ws.freeze_panes = "E2"

    sig_cols = ["Method_A", "Technique_A", "Method_B", "Technique_B",
                "Delta_Mean", "CI_Lower", "CI_Upper", "P_Value", "Interpretation"]
    hrow(ws, 1, sig_cols)

    for r_idx, row in enumerate(significance_df.itertuples(index=False), 2):
        alt = cfill(ALT_ROW) if r_idx % 2 == 0 else None
        for ci, val in enumerate(row, 1):
            c = ws.cell(row=r_idx, column=ci, value=val)
            c.font = bfont(size=9)
            c.alignment = la() if ci in {1, 2, 3, 4, 9} else ca()
            c.border = tborder()
            if alt:
                c.fill = alt

    col_widths(ws, [14, 14, 14, 14, 12, 12, 12, 10, 12])
    ws.row_dimensions[1].height = 28


def _build_qtype_sheet(wb, qtype_df):
    """Build per-question-type breakdown sheet."""
    ws = wb.create_sheet("Per-Question-Type", index=4)
    ws.freeze_panes = "D2"

    qtype_cols = ["Method", "Technique", "Question Type", "N Queries",
                  "Hit@K", "MRR", "Precision@K", "nDCG@K", "Recall@K",
                  "Miss Rate", "Composite Score"]
    hrow(ws, 1, qtype_cols)

    qtype_disp = qtype_df[[
        "method", "technique", "question_type", "n_queries",
        "hit_at_k", "mrr", "precision_at_k", "ndcg_at_k", "recall_at_k",
        "miss_rate", "composite_score"
    ]].sort_values(["method", "technique", "question_type"])

    for r_idx, row in enumerate(qtype_disp.itertuples(index=False), 2):
        alt = cfill(ALT_ROW) if r_idx % 2 == 0 else None
        for ci, val in enumerate(row, 1):
            c = ws.cell(row=r_idx, column=ci, value=val)
            c.font = bfont(size=9)
            c.alignment = la() if ci in {1, 2, 3} else ca()
            c.border = tborder()
            if alt:
                c.fill = alt

    col_widths(ws, [14, 14, 16, 10, 8, 8, 12, 9, 10, 10, 14])
    ws.row_dimensions[1].height = 28


def _build_legend_sheet(wb):
    """Build a Legend sheet with metric definitions and null-handling notes."""
    ws = wb.create_sheet("Legend")

    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=2)
    c = ws["A1"]
    c.value = "Benchmark Configuration & Metric Definitions"
    c.font = Font(name="Arial", size=13, bold=True, color=DARK_BLUE)
    c.alignment = ca()
    ws.row_dimensions[1].height = 22

    # Configuration section
    hrow(ws, 2, ["Parameter", "Value"])
    config_items = [
        ("Embedder", "BAAI/bge-m3"),
        ("Reranker", "cross-encoder/ms-marco-MiniLM-L-6-v2"),
        ("Soft Threshold (semantic relevance)", "0.72"),
        ("Relevance Predicate", "Asymmetric: short spans (≤2 words) = substring only; long spans (>2 words) = substring OR semantic"),
        ("Retrieval K", "50"),
        ("Final K (top-K returned)", "5"),
        ("Hybrid Candidate K", "100"),
        ("Composite Weights", "nDCG: 0.30, MRR: 0.25, Hit: 0.20, Recall: 0.15, Precision: 0.10"),
    ]

    for r, (param, val) in enumerate(config_items, 3):
        c = ws.cell(row=r, column=1, value=param)
        c.font = bfont(bold=True)
        c.alignment = la()
        c = ws.cell(row=r, column=2, value=val)
        c.alignment = la()

    # Null handling section
    next_row = 3 + len(config_items) + 1
    hrow(ws, next_row, ["Field / Sheet", "Explanation"])
    next_row += 1

    null_items = [
        ("Avg Rank (raw results)", "Shows N/A (no hit) when no relevant chunk retrieved. Aggregated per (method, technique) as mean over non-null values only."),
        ("Miss Rate", "Fraction of queries with zero relevant chunks retrieved (Hit@K=0). Aggregated as mean across queries."),
        ("Composite Score", "Weighted average of normalized metrics: nDCG@5, MRR, Hit@5, Recall@5, Precision@5. Used to rank methods."),
        ("Verdict columns", "One-word summaries (Good/Moderate/Poor) based on configurable thresholds per metric. Provided in Experiment Matrix for quick visual scanning."),
        ("Heatmap sheet", "Shows all techniques × all methods sorted by composite score descending. Complements Raw Results for overall performance visualization."),
        ("Semantic Context Alignment (proxy)", "avg(cosine_sim(query_embedding, chunk_embeddings)). Embedding-based proxy for relevance. NOT ground truth. Correlates ~0.65 with human judgment."),
        ("Answer-Chunk Semantic Proximity (proxy)", "avg(cosine_sim(answer_embedding, chunk_embeddings)). Embedding-based proxy for grounding. NOT ground truth. Use for relative ranking only."),
        ("Answer-Span Semantic Match (proxy)", "avg(max(cosine_sim(gold_span_embeddings, chunk_embeddings))). Embedding-based proxy for answer coverage. NOT ground truth. See LIMITATIONS.md."),
    ]

    for i, (field, handling) in enumerate(null_items):
        r = next_row + i
        c = ws.cell(row=r, column=1, value=field)
        c.font = bfont(bold=True)
        c.alignment = la()
        c = ws.cell(row=r, column=2, value=handling)
        c.alignment = la()
        c.border = tborder()

    col_widths(ws, [30, 70])
