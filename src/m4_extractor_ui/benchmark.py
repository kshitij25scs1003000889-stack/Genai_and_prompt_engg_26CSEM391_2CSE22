"""Module 4 (Member 4): Quantitative Extraction Benchmark Against M1's Held-Out Manifest.

Evaluates the M4 Extraction + Deterministic Mapping pipeline on a configurable sample
(default `sample_size=25`, respecting Free Tier rate limits) of M1's held-out Test PDFs
(`artifacts/m1/synthetic_pdfs/ground_truth_manifest.parquet`):
- Categorical & Status Code Exact-Match Accuracy (%):
  `SEX`, `EDUCATION`, `MARRIAGE`, `AGE`, and `PAY_1..PAY_6`.
- Monetary Mean Absolute Error (MAE in NT$):
  `LIMIT_BAL`, `BILL_AMT1..BILL_AMT6`, and `PAY_AMT1..PAY_AMT6`.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    BILL_AMT_COLS,
    M1_PDF_MANIFEST_PARQUET,
    M1_SYNTHETIC_PDF_DIR,
    M4_ARTIFACTS_DIR,
    PAY_AMT_COLS,
    PAY_STATUS_COLS,
    RAW_23_COLS,
    ensure_directories,
)
from src.m4_extractor_ui.deterministic_mapper import map_statement_to_canonical_row
from src.m4_extractor_ui.gemini_extractor import (
    build_or_load_offline_cache,
    extract_statement_via_gemini,
    get_valid_gemini_api_key,
)

BENCHMARK_RESULTS_JSON: Path = M4_ARTIFACTS_DIR / "extraction_benchmark_results.json"


def run_extraction_benchmark(
    sample_size: int = 25,
    manifest_path: Path = M1_PDF_MANIFEST_PARQUET,
    pdf_dir: Path = M1_SYNTHETIC_PDF_DIR,
    output_json_path: Path = BENCHMARK_RESULTS_JSON,
    rate_limit_delay_sec: float = 4.5,
) -> dict[str, Any]:
    """Benchmark M4 statement extraction and deterministic mapping against M1's ground-truth manifest."""
    ensure_directories()
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Ground-truth manifest {manifest_path} not found. "
            "Please run `python -m src.m1_data_features.pdf_generator` first."
        )

    build_or_load_offline_cache(manifest_path=manifest_path, pdf_dir=pdf_dir)
    manifest_df = pd.read_parquet(manifest_path)
    eval_df = manifest_df.iloc[: min(sample_size, len(manifest_df))].copy().reset_index(drop=True)

    has_live_key = get_valid_gemini_api_key() is not None
    extracted_rows: list[dict[str, Any]] = []
    modes_used: list[str] = []

    for idx, mrow in eval_df.iterrows():
        pdf_path = pdf_dir / str(mrow["pdf_filename"])
        pdf_bytes = pdf_path.read_bytes()

        stmt, mode_label = extract_statement_via_gemini(
            file_bytes=pdf_bytes,
            mime_type="application/pdf",
            use_cache=True,
        )
        canonical_row = map_statement_to_canonical_row(stmt)
        extracted_rows.append(canonical_row.to_ordered_dict())
        modes_used.append(mode_label)

        # If making uncached live Gemini calls, sleep 4.5s between calls (~13 RPM < 15 RPM Free Tier cap)
        if has_live_key and mode_label.startswith("live_gemini") and idx < len(eval_df) - 1:
            time.sleep(rate_limit_delay_sec)

    pred_df = pd.DataFrame(extracted_rows)
    gt_df = eval_df[RAW_23_COLS].copy()

    # 1. Exact-Match Accuracy (%) on discrete status & demographic columns
    discrete_cols = ["SEX", "EDUCATION", "MARRIAGE", "AGE", *PAY_STATUS_COLS]
    exact_match_by_col: dict[str, float] = {}
    for col in discrete_cols:
        matches = np.isclose(pred_df[col].to_numpy(dtype=np.float64), gt_df[col].to_numpy(dtype=np.float64))
        exact_match_by_col[col] = round(float(np.mean(matches) * 100.0), 2)

    pay_status_overall_acc = round(
        float(np.mean([exact_match_by_col[c] for c in PAY_STATUS_COLS])), 2
    )

    # 2. Mean Absolute Error (MAE in NT$) on monetary columns
    monetary_cols = ["LIMIT_BAL", *BILL_AMT_COLS, *PAY_AMT_COLS]
    mae_by_col: dict[str, float] = {}
    for col in monetary_cols:
        abs_err = np.abs(pred_df[col].to_numpy(dtype=np.float64) - gt_df[col].to_numpy(dtype=np.float64))
        mae_by_col[col] = round(float(np.mean(abs_err)), 4)

    overall_monetary_mae = round(
        float(np.mean([mae_by_col[c] for c in monetary_cols])), 4
    )

    # 3. Full 23-feature row-level exact reconstruction rate
    all_23_close = np.all(
        np.isclose(
            pred_df[RAW_23_COLS].to_numpy(dtype=np.float64),
            gt_df[RAW_23_COLS].to_numpy(dtype=np.float64),
            atol=1e-2,
        ),
        axis=1,
    )
    row_exact_match_pct = round(float(np.mean(all_23_close) * 100.0), 2)

    mode_counts = {m: int(modes_used.count(m)) for m in sorted(set(modes_used))}
    report_payload: dict[str, Any] = {
        "step": "Step 6 - M4 Statement Extraction & Deterministic Mapping Benchmark",
        "evaluated_pdf_count": int(len(eval_df)),
        "extraction_modes_used": mode_counts,
        "summary_metrics": {
            "pay_status_exact_match_accuracy_pct": pay_status_overall_acc,
            "overall_monetary_mae_ntd": overall_monetary_mae,
            "full_23_feature_row_exact_match_pct": row_exact_match_pct,
        },
        "exact_match_accuracy_pct_by_discrete_column": exact_match_by_col,
        "mean_absolute_error_ntd_by_monetary_column": mae_by_col,
        "known_production_limitation_note": (
            "Extraction accuracy is benchmarked on our synthetic 6-month Taiwan Consumer "
            "Credit Bank statement template generated from held-out Test rows. Real-world "
            "multi-bank PDF layouts with scanned noise or non-standard billing tables require "
            "human verification via the Editable Confirmation Form in the Streamlit UI."
        ),
    }

    output_json_path.parent.mkdir(parents=True, exist_ok=True)
    output_json_path.write_text(json.dumps(report_payload, indent=2), encoding="utf-8")
    print(
        f"[M4 Step 6 Benchmark] Evaluated {len(eval_df)} PDFs | Modes={mode_counts} | "
        f"PAY_1..6 Exact Match={pay_status_overall_acc}% | Monetary MAE=NT${overall_monetary_mae} | "
        f"Full-Row Match={row_exact_match_pct}%"
    )
    return report_payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run M4 Statement Extraction Benchmark")
    parser.add_argument("--sample-size", type=int, default=25, help="Number of held-out Test PDFs to evaluate")
    args = parser.parse_args()
    run_extraction_benchmark(sample_size=args.sample_size)
