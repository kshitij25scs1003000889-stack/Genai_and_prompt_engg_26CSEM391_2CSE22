"""Unit and integration tests for Module 1 (Member 1):
- Step 1: Raw UCI schema standardization (`PAY_0` -> `PAY_1`), undocumented category cleaning
  (`EDUCATION` {0,5,6} -> 4, `MARRIAGE` {0} -> 3), duplicate feature auditing, and
  leakage-free Stratified 70/15/15 splitting (Trap #3).
- Step 2: Reverse chronological reordering (`Apr[6] -> Sep[1]`) and positive OLS utilization
  slope verification (Trap #1), empirical payment-to-bill 1-month lag verification and
  safe division on zero/negative bills (Trap #2), and held-out Test set synthetic PDF
  generation + readable text verification.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from pypdf import PdfReader

from src.config import (
    ID_COL,
    M1_ENG_11_COLS,
    RAW_23_COLS,
    RAW_CSV_PATH,
    RAW_XLS_PATH,
    TARGET_COL,
)
from src.m1_data_features.loader import clean_and_standardize_uci, load_raw_uci_dataframe
from src.m1_data_features.pdf_generator import (
    generate_test_set_pdf_suite,
    pay_code_to_status_and_months_due,
    status_and_months_due_to_pay_code,
)
from src.m1_data_features.splitter import (
    audit_exact_feature_duplicates,
    split_dataset_stratified,
)
from src.m1_data_features.temporal_features import (
    compute_temporal_features,
    verify_payment_to_bill_lag_empirically,
)
from src.schemas import CanonicalBorrowerRow, ExtractedStatement
from tests.conftest import generate_synthetic_uci_raw_df, run_with_peak_ram_mb


# ---------------------------------------------------------------------------
# STEP 1 TESTS: Schema Cleaning, Duplicate Audit & Stratified Split
# ---------------------------------------------------------------------------
def test_uci_schema_and_cleaning() -> None:
    """Verify PAY_0 -> PAY_1 rename, undocumented category mapping, and int32/float32 downcasting."""
    raw_df = generate_synthetic_uci_raw_df(n_rows=1000)
    assert "PAY_0" in raw_df.columns
    assert set(raw_df["EDUCATION"].unique()).intersection({0, 5, 6})
    assert 0 in set(raw_df["MARRIAGE"].unique())

    cleaned_df, meta = clean_and_standardize_uci(raw_df, strict_row_count=False)

    assert "PAY_0" not in cleaned_df.columns
    assert "PAY_1" in cleaned_df.columns
    assert list(cleaned_df.columns) == [ID_COL, *RAW_23_COLS, TARGET_COL]
    assert len(cleaned_df) == 1000
    assert meta["null_count"] == 0

    assert set(cleaned_df["EDUCATION"].unique()).issubset({1, 2, 3, 4})
    assert set(cleaned_df["MARRIAGE"].unique()).issubset({1, 2, 3})
    assert meta["education_cleaning"]["undocumented_0_5_6_mapped_to_4_count"] > 0
    assert meta["marriage_cleaning"]["undocumented_0_mapped_to_3_count"] > 0

    assert cleaned_df["LIMIT_BAL"].dtype == np.float32
    assert cleaned_df["BILL_AMT1"].dtype == np.float32
    assert cleaned_df["PAY_1"].dtype == np.int32
    assert cleaned_df[TARGET_COL].dtype == np.int32


def test_zero_id_overlap_and_stratification() -> None:
    """Verify 70/15/15 stratified split preserves class balance and has zero ID overlap (Trap #3)."""
    raw_df = generate_synthetic_uci_raw_df(n_rows=30000)
    (cleaned_df, _), peak_clean_mb = run_with_peak_ram_mb(
        clean_and_standardize_uci, raw_df, strict_row_count=True
    )
    (train_df, val_df, test_df), peak_split_mb = run_with_peak_ram_mb(
        split_dataset_stratified, cleaned_df
    )

    assert len(train_df) == 21000
    assert len(val_df) == 4500
    assert len(test_df) == 4500

    train_ids = set(train_df[ID_COL])
    val_ids = set(val_df[ID_COL])
    test_ids = set(test_df[ID_COL])
    assert len(train_ids & val_ids) == 0
    assert len(train_ids & test_ids) == 0
    assert len(val_ids & test_ids) == 0

    overall_rate = float(cleaned_df[TARGET_COL].mean())
    for split_df in (train_df, val_df, test_df):
        split_rate = float(split_df[TARGET_COL].mean())
        assert abs(split_rate - overall_rate) < 0.001

    assert max(peak_clean_mb, peak_split_mb) < 200.0


def test_duplicate_feature_audit_logged() -> None:
    """Verify exact duplicate 23-feature rows (excluding ID) are detected and counted before splitting."""
    raw_df = generate_synthetic_uci_raw_df(n_rows=500)
    cleaned_df, _ = clean_and_standardize_uci(raw_df, strict_row_count=False)
    dup_report = audit_exact_feature_duplicates(cleaned_df)

    assert dup_report["duplicate_id_count"] == 0
    assert dup_report["redundant_duplicate_23_feature_rows_count"] >= 3
    assert dup_report["rows_sharing_identical_23_features_total"] >= 4


def test_canonical_borrower_pydantic_schema() -> None:
    """Verify CanonicalBorrowerRow validates a cleaned row and preserves exact 23-column ordering."""
    raw_df = generate_synthetic_uci_raw_df(n_rows=10)
    cleaned_df, _ = clean_and_standardize_uci(raw_df, strict_row_count=False)
    sample_dict = cleaned_df.iloc[0][RAW_23_COLS].to_dict()

    validated = CanonicalBorrowerRow(**sample_dict)
    ordered = validated.to_ordered_dict()
    assert list(ordered.keys()) == RAW_23_COLS


# ---------------------------------------------------------------------------
# STEP 2 TESTS: Chronological Slope (Trap #1), Payment Lag (Trap #2) & PDFs
# ---------------------------------------------------------------------------
def test_reverse_chronological_positive_slope() -> None:
    """Trap #1 Guardrail: A borrower whose bill rises from April (BILL_AMT6 = 10,000)
    to September (BILL_AMT1 = 50,000) MUST have a strictly positive utilization slope (> 0)
    and accurate latest delinquency streak.
    """
    rising_borrower = pd.DataFrame(
        [
            {
                "ID": 99901,
                "LIMIT_BAL": 100000.0,
                "SEX": 2,
                "EDUCATION": 2,
                "MARRIAGE": 1,
                "AGE": 35,
                # Delinquent in Sep (PAY_1=2) and Aug (PAY_2=1), paid duly in Jul (PAY_3=-1)
                "PAY_1": 2,
                "PAY_2": 1,
                "PAY_3": -1,
                "PAY_4": 0,
                "PAY_5": 3,  # Older delinquency in May (broken by Jul/Jun <= 0)
                "PAY_6": 0,
                # Bill rises steadily from April (BILL_AMT6=10,000) to September (BILL_AMT1=50,000)
                "BILL_AMT1": 50000.0,  # Sep (newest)
                "BILL_AMT2": 42000.0,  # Aug
                "BILL_AMT3": 34000.0,  # Jul
                "BILL_AMT4": 26000.0,  # Jun
                "BILL_AMT5": 18000.0,  # May
                "BILL_AMT6": 10000.0,  # Apr (oldest)
                "PAY_AMT1": 5000.0,
                "PAY_AMT2": 5000.0,
                "PAY_AMT3": 5000.0,
                "PAY_AMT4": 5000.0,
                "PAY_AMT5": 5000.0,
                "PAY_AMT6": 5000.0,
                "target": 1,
            }
        ]
    )

    feat_df = compute_temporal_features(rising_borrower)
    row = feat_df.iloc[0]

    # Chronological utilization increases by +0.08 per month ([0.10, 0.18, 0.26, 0.34, 0.42, 0.50])
    assert row["util_slope_6m"] > 0.0, f"Expected positive slope, got {row['util_slope_6m']}"
    assert np.isclose(row["util_slope_6m"], 0.08, atol=1e-5)
    assert np.isclose(row["util_latest"], 0.50, atol=1e-5)
    assert np.isclose(row["util_max_6m"], 0.50, atol=1e-5)
    assert np.isclose(row["util_mean_6m"], 0.30, atol=1e-5)

    # Latest consecutive delinquency streak is 2 (Sep PAY_1=2, Aug PAY_2=1; Jul PAY_3=-1 breaks streak)
    assert row["delinq_streak_latest"] == 2.0
    # Total delinquent months across all 6 months is 3 (Sep, Aug, May)
    assert row["delinq_month_count"] == 3.0
    # Max delay across 6 months is 3 (May PAY_5=3)
    assert row["max_pay_delay_6m"] == 3.0


def test_payment_bill_lag_empirical_and_safe_div() -> None:
    """Trap #2 Guardrail: Verify empirical lagged exact-match check (`PAY_AMTk == BILL_AMT(k+1)`)
    and verify safe division when bills are zero, negative, or over-limit (> LIMIT_BAL).
    """
    edge_df = pd.DataFrame(
        [
            # Row 0: Full payer where PAY_AMTk exactly equals BILL_AMT(k+1)
            {
                "ID": 1,
                "LIMIT_BAL": 50000.0,
                "SEX": 1,
                "EDUCATION": 1,
                "MARRIAGE": 2,
                "AGE": 29,
                "PAY_1": -1,
                "PAY_2": -1,
                "PAY_3": -1,
                "PAY_4": -1,
                "PAY_5": -1,
                "PAY_6": -1,
                "BILL_AMT1": 15000.0,
                "BILL_AMT2": 12000.0,
                "BILL_AMT3": 9000.0,
                "BILL_AMT4": 7500.0,
                "BILL_AMT5": 4200.0,
                "BILL_AMT6": 3100.0,
                "PAY_AMT1": 12000.0,  # Pays BILL_AMT2
                "PAY_AMT2": 9000.0,   # Pays BILL_AMT3
                "PAY_AMT3": 7500.0,   # Pays BILL_AMT4
                "PAY_AMT4": 4200.0,   # Pays BILL_AMT5
                "PAY_AMT5": 3100.0,   # Pays BILL_AMT6
                "PAY_AMT6": 2000.0,
                "target": 0,
            },
            # Row 1: Zero bills, negative credit balance (-500), and over-limit bill (75,000 > 50,000)
            {
                "ID": 2,
                "LIMIT_BAL": 50000.0,
                "SEX": 2,
                "EDUCATION": 2,
                "MARRIAGE": 1,
                "AGE": 42,
                "PAY_1": 0,
                "PAY_2": 0,
                "PAY_3": -2,
                "PAY_4": -2,
                "PAY_5": -2,
                "PAY_6": -2,
                "BILL_AMT1": 75000.0,  # Over-limit (1.5x utilization, NOT clipped!)
                "BILL_AMT2": -500.0,   # Negative credit balance
                "BILL_AMT3": 0.0,      # Zero bill
                "BILL_AMT4": 0.0,
                "BILL_AMT5": 0.0,
                "BILL_AMT6": -100.0,
                "PAY_AMT1": 0.0,
                "PAY_AMT2": 500.0,
                "PAY_AMT3": 0.0,
                "PAY_AMT4": 0.0,
                "PAY_AMT5": 0.0,
                "PAY_AMT6": 0.0,
                "target": 0,
            },
        ]
    )

    lag_audit = verify_payment_to_bill_lag_empirically(edge_df)
    assert lag_audit["lag_verified"] is True
    assert lag_audit["total_lagged_exact_matches_k_vs_k_plus_1"] == 5
    assert lag_audit["total_same_index_exact_matches_k_vs_k"] == 0

    feat_df = compute_temporal_features(edge_df)
    assert not feat_df[M1_ENG_11_COLS].isna().any().any()

    # Row 0 paid 100% of every prior bill -> mean & min lagged ratio == 1.0
    assert np.isclose(feat_df.loc[0, "pay_to_bill_mean_5m"], 1.0)
    assert np.isclose(feat_df.loc[0, "pay_to_bill_min_5m"], 1.0)

    # Row 1 has unclipped over-limit utilization (75,000 / 50,000 = 1.50) and negative min bill preserved
    assert np.isclose(feat_df.loc[1, "util_max_6m"], 1.50)
    assert feat_df.loc[1, "overlimit_month_count"] == 1.0
    assert np.isclose(feat_df.loc[1, "pay_to_bill_mean_5m"], 1.0)


def test_pdf_generator_and_manifest_strictly_from_test_split(tmp_path: Path | None = None) -> None:
    """Verify ReportLab generates valid 1-page PDFs from held-out Test rows and round-trips status codes."""
    # Round-trip all valid UCI PAY codes (-2..8)
    for code in [-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8]:
        status_str, months_due = pay_code_to_status_and_months_due(code)
        reconstructed = status_and_months_due_to_pay_code(status_str, months_due)
        assert reconstructed == code

    out_dir = tmp_path if tmp_path is not None else Path("/tmp/test_m1_pdfs")
    manifest_file = out_dir / "ground_truth_manifest.parquet"

    raw_df = generate_synthetic_uci_raw_df(n_rows=200)
    cleaned_df, _ = clean_and_standardize_uci(raw_df, strict_row_count=False)
    _, _, test_df = split_dataset_stratified(cleaned_df)

    manifest_df = generate_test_set_pdf_suite(
        test_raw_df=test_df,
        sample_count=5,
        output_dir=out_dir,
        manifest_path=manifest_file,
    )

    assert len(manifest_df) == 5
    assert manifest_file.exists()

    # Every generated PDF must belong strictly to test_df IDs
    test_ids = set(test_df[ID_COL].tolist())
    for _, mrow in manifest_df.iterrows():
        assert int(mrow[ID_COL]) in test_ids
        pdf_file = out_dir / str(mrow["pdf_filename"])
        assert pdf_file.exists() and pdf_file.stat().st_size > 1000

        # Verify PDF is readable and contains header & chronological months
        reader = PdfReader(str(pdf_file))
        assert len(reader.pages) == 1
        page_text = reader.pages[0].extract_text()
        assert "TAIWAN CONSUMER CREDIT BANK" in page_text
        assert "2005-04" in page_text and "2005-09" in page_text
        assert "default" not in page_text.lower()  # Target never printed on statement!

        # Verify ground_truth_statement_json parses cleanly into ExtractedStatement Pydantic model
        gt_dict = json.loads(mrow["ground_truth_statement_json"])
        validated_stmt = ExtractedStatement(**gt_dict)
        assert len(validated_stmt.monthly_rows) == 6


def test_real_uci_dataset_if_present() -> None:
    """If the real 30,000-row UCI dataset is placed in data/raw/, verify its exact statistics."""
    if not (RAW_CSV_PATH.exists() or RAW_XLS_PATH.exists()):
        return
    raw_df = load_raw_uci_dataframe()
    cleaned_df, meta = clean_and_standardize_uci(raw_df, strict_row_count=True)
    assert meta["row_count"] == 30000
    assert meta["column_count"] == 25
    assert meta["default_positive_count"] == 6636
    assert abs(meta["default_positive_rate"] - 0.2212) < 1e-4


if __name__ == "__main__":
    for test_fn in (
        test_uci_schema_and_cleaning,
        test_zero_id_overlap_and_stratification,
        test_duplicate_feature_audit_logged,
        test_canonical_borrower_pydantic_schema,
        test_reverse_chronological_positive_slope,
        test_payment_bill_lag_empirical_and_safe_div,
        test_pdf_generator_and_manifest_strictly_from_test_split,
        test_real_uci_dataset_if_present,
    ):
        test_fn()
        print(f"PASS: {test_fn.__name__}")
    print("ALL STEP 1 & STEP 2 TESTS PASSED!")
