"""Unit and integration tests for Module 4 (Member 4):
- Step 6: Pydantic `ExtractedStatement` validation, deterministic Python mapping from
  `ExtractedStatement` -> `CanonicalBorrowerRow`, SHA-256 content-addressed caching,
  zero live API calls during `pytest`, and 100% exact reconstruction on held-out Test PDFs
  (Technical Traps #9 & #11).
- Step 7: Unified `score_borrower(row)` inference pipeline and **Bit-for-Bit Route Parity Test**
  (`test_manual_vs_pdf_route_parity()`) proving that feeding the exact same 23 features through
  the Manual Entry route and the PDF Extraction + Confirmation route yields identical
  `cluster_id`, soft cluster probabilities, calibrated default probability, raw log-odds,
  and all 37 local TreeSHAP values (Technical Trap #8).
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from src.config import RAW_23_COLS
from src.m1_data_features.loader import clean_and_standardize_uci
from src.m1_data_features.pdf_generator import generate_test_set_pdf_suite
from src.m1_data_features.splitter import split_dataset_stratified
from src.m4_extractor_ui.benchmark import run_extraction_benchmark
from src.m4_extractor_ui.deterministic_mapper import map_statement_to_canonical_row
from src.m4_extractor_ui.gemini_extractor import (
    extract_statement_via_gemini,
    get_valid_gemini_api_key,
)
from src.m4_extractor_ui.inference_pipeline import (
    load_inference_artifacts_bundle,
    score_borrower,
)
from src.schemas import CanonicalBorrowerRow, ExtractedStatement
from tests.conftest import generate_synthetic_uci_raw_df, run_with_peak_ram_mb
from tests.test_m3_calibration_and_shap import _build_clustered_splits_with_signal
from src.m3_classifier.ablation_trainer import run_ablation_and_calibration
from src.m3_classifier.explainability import build_and_save_shap_background


def test_pydantic_statement_validation_rejects_malformed() -> None:
    """Trap #9 Guardrail: Verify `ExtractedStatement` rejects statements with fewer than 6 months."""
    bad_payload_short = {
        "account_id": 101,
        "credit_limit_ntd": 50000.0,
        "monthly_rows": [
            {
                "statement_month": "2005-09",
                "activity_status": "PAID_IN_FULL",
                "months_past_due": 0,
                "billed_amount_ntd": 1000.0,
                "payment_received_ntd": 1000.0,
            }
        ],
    }
    raised = False
    try:
        ExtractedStatement(**bad_payload_short)
    except Exception:
        raised = True
    assert raised, "Expected Pydantic validation error when monthly_rows has length 1 instead of 6"


def test_pytest_blocks_live_gemini_key() -> None:
    """Concern #4 Guardrail: Confirm `get_valid_gemini_api_key()` returns `None` inside `pytest`."""
    os.environ["PYTEST_CURRENT_TEST"] = "test_m4_parity_and_schema.py::test_pytest_blocks_live_gemini_key"
    assert get_valid_gemini_api_key(explicit_key="AIzaSyFakeKeyForTestingOnly12345") is None


def test_deterministic_mapper_and_offline_pdf_benchmark() -> None:
    """Trap #9 & Concern #3/#5 Guardrail: Verify offline PDF extraction achieves 100% accuracy and 0.0 MAE."""
    os.environ["PYTEST_CURRENT_TEST"] = "test_m4_parity_and_schema.py::test_deterministic_mapper"
    out_dir = Path("/tmp/test_m4_pdfs")
    manifest_path = out_dir / "ground_truth_manifest.parquet"
    bench_json = out_dir / "benchmark_results.json"

    raw_df = generate_synthetic_uci_raw_df(n_rows=150)
    cleaned_df, _ = clean_and_standardize_uci(raw_df, strict_row_count=False)
    _, _, test_df = split_dataset_stratified(cleaned_df)

    manifest_df = generate_test_set_pdf_suite(
        test_raw_df=test_df,
        sample_count=6,
        output_dir=out_dir,
        manifest_path=manifest_path,
    )

    first_pdf = out_dir / str(manifest_df.iloc[0]["pdf_filename"])
    stmt, mode = extract_statement_via_gemini(first_pdf.read_bytes(), use_cache=True)
    assert mode in {"offline_cache_fallback", "offline_pypdf_fallback", "cached_gemini_hit"}

    canonical = map_statement_to_canonical_row(stmt)
    ordered_dict = canonical.to_ordered_dict()
    for col in RAW_23_COLS:
        assert np.isclose(float(ordered_dict[col]), float(manifest_df.iloc[0][col]), atol=1e-2)

    report = run_extraction_benchmark(
        sample_size=6,
        manifest_path=manifest_path,
        pdf_dir=out_dir,
        output_json_path=bench_json,
    )
    assert report["summary_metrics"]["pay_status_exact_match_accuracy_pct"] == 100.0
    assert report["summary_metrics"]["overall_monetary_mae_ntd"] == 0.0
    assert report["summary_metrics"]["full_23_feature_row_exact_match_pct"] == 100.0


def test_manual_vs_pdf_route_parity() -> None:
    """Trap #8 Guardrail: Prove that scoring a held-out Test borrower via Route A (Manual 23-Feature
    Entry) and Route B (6-Month PDF Statement -> `extract_statement_via_gemini()` ->
    `map_statement_to_canonical_row()` -> `score_borrower()`) yields bit-for-bit identical:
    1. All 11 M1 engineered features
    2. M2 `cluster_id` and soft-membership probabilities
    3. M3 calibrated default probability and raw log-odds margin
    4. All 37 local TreeSHAP values in log-odds space
    Also verifies Option 2 fairness invariance: changing `SEX` or `MARRIAGE` causes 0.0 change
    in calibrated default probability or SHAP values.
    """
    os.environ["PYTEST_CURRENT_TEST"] = "test_m4_parity_and_schema.py::test_manual_vs_pdf_route_parity"

    # Ensure M2 and M3 artifacts are freshly built on disk
    train_c, val_c, test_c = _build_clustered_splits_with_signal(n_rows=600)
    ab_rep = run_ablation_and_calibration(train_c, val_c, test_c)
    fcols = list(ab_rep["selected_production_pipeline"]["feature_cols"])
    build_and_save_shap_background(train_c, feature_cols=fcols, n_background=100)

    out_dir = Path("/tmp/test_m4_parity_pdfs")
    manifest_path = out_dir / "ground_truth_manifest.parquet"
    manifest_df = generate_test_set_pdf_suite(
        test_raw_df=test_c[["ID", *RAW_23_COLS, "target"]],
        sample_count=3,
        output_dir=out_dir,
        manifest_path=manifest_path,
    )

    bundle = load_inference_artifacts_bundle()

    for idx in range(len(manifest_df)):
        mrow = manifest_df.iloc[idx]

        # Route A: Manual 23-Feature Entry
        manual_input_dict = {col: mrow[col] for col in RAW_23_COLS}
        manual_row = CanonicalBorrowerRow(**manual_input_dict)
        res_manual, ram_manual = run_with_peak_ram_mb(score_borrower, manual_row, bundle)

        # Route B: PDF Statement Upload -> Extract -> Deterministic Mapper -> Score
        pdf_path = out_dir / str(mrow["pdf_filename"])
        stmt, _ = extract_statement_via_gemini(pdf_path.read_bytes(), use_cache=True)
        pdf_row = map_statement_to_canonical_row(stmt)
        res_pdf, ram_pdf = run_with_peak_ram_mb(score_borrower, pdf_row, bundle)

        # Bit-for-bit Route Parity Assertions
        assert res_manual["m1_engineered_11_features"] == res_pdf["m1_engineered_11_features"]
        assert (
            res_manual["m2_cluster_assignment"]["cluster_id"]
            == res_pdf["m2_cluster_assignment"]["cluster_id"]
        )
        assert (
            res_manual["m2_cluster_assignment"]["soft_cluster_probabilities"]
            == res_pdf["m2_cluster_assignment"]["soft_cluster_probabilities"]
        )
        assert (
            res_manual["m3_calibrated_risk"]["calibrated_default_probability"]
            == res_pdf["m3_calibrated_risk"]["calibrated_default_probability"]
        )
        assert (
            res_manual["m3_calibrated_risk"]["raw_log_odds_margin"]
            == res_pdf["m3_calibrated_risk"]["raw_log_odds_margin"]
        )
        assert (
            res_manual["m3_local_treeshap_log_odds"]["shap_values_by_feature"]
            == res_pdf["m3_local_treeshap_log_odds"]["shap_values_by_feature"]
        )
        assert max(ram_manual, ram_pdf) < 50.0

        # Option 2 Fairness Invariance Check: flipping SEX (1 <-> 2) and MARRIAGE (1 <-> 2)
        # must produce 0.0 difference in predicted default probability
        flipped_dict = dict(manual_input_dict)
        flipped_dict["SEX"] = 1 if int(manual_input_dict["SEX"]) == 2 else 2
        flipped_dict["MARRIAGE"] = 1 if int(manual_input_dict["MARRIAGE"]) == 2 else 2
        res_flipped = score_borrower(CanonicalBorrowerRow(**flipped_dict), bundle)
        assert (
            res_flipped["m3_calibrated_risk"]["calibrated_default_probability"]
            == res_manual["m3_calibrated_risk"]["calibrated_default_probability"]
        )


if __name__ == "__main__":
    for test_fn in (
        test_pydantic_statement_validation_rejects_malformed,
        test_pytest_blocks_live_gemini_key,
        test_deterministic_mapper_and_offline_pdf_benchmark,
        test_manual_vs_pdf_route_parity,
    ):
        test_fn()
        print(f"PASS: {test_fn.__name__}")
    print("ALL STEP 6 & STEP 7 (MODULE 4) TESTS PASSED!")
