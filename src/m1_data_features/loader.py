"""Module 1 (Member 1): UCI Credit Card Dataset Loader, Schema Validator & Category Cleaner.

Handles:
1. Automatic format detection for both Kaggle/UCI CSV (`UCI_Credit_Card.csv`) and the
   original UCI 2-header Excel sheet (`default of credit card clients.xls`), plus
   automatic download from the official UCI repository if missing locally.
2. Canonical column standardization (`PAY_0` -> `PAY_1`, `default.payment.next.month` / `Y` -> `target`).
3. Documented cleaning of undocumented category codes (`EDUCATION` in {0,5,6} -> 4 ["Others"],
   `MARRIAGE` == 0 -> 3 ["Others"]) without dropping a single borrower row.
4. Strict memory downcasting (`int32` / `float32`) to keep peak RAM well under the 8 GB cap.
"""

from __future__ import annotations

import io
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    BILL_AMT_COLS,
    EDUCATION_CLEAN_MAP,
    EXPECTED_UCI_COLS,
    EXPECTED_UCI_ROWS,
    ID_COL,
    MARRIAGE_CLEAN_MAP,
    PAY_AMT_COLS,
    PAY_STATUS_COLS,
    RAW_23_COLS,
    RAW_CSV_PATH,
    RAW_DATA_DIR,
    RAW_XLS_PATH,
    TARGET_COL,
    UCI_DIRECT_ZIP_URL,
    VALID_PAY_STATUS_CODES,
    ensure_directories,
)


def download_uci_dataset_if_missing(
    csv_path: Path = RAW_CSV_PATH,
    xls_path: Path = RAW_XLS_PATH,
) -> Path:
    """Locate local UCI dataset or download from the official UCI archive if internet is available."""
    ensure_directories()
    if csv_path.exists():
        return csv_path
    if xls_path.exists():
        return xls_path

    # Also check if any .csv or .xls file exists in data/raw/
    for candidate in sorted(RAW_DATA_DIR.glob("*")):
        if candidate.suffix.lower() in {".csv", ".xls", ".xlsx"}:
            return candidate

    print(f"[M1 Loader] Local dataset not found in {RAW_DATA_DIR}. Downloading from UCI Archive...")
    try:
        with urllib.request.urlopen(UCI_DIRECT_ZIP_URL, timeout=60) as response:
            zip_bytes = response.read()
        with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
            for member in zf.namelist():
                if member.lower().endswith((".xls", ".xlsx", ".csv")):
                    extracted_bytes = zf.read(member)
                    target_path = xls_path if member.lower().endswith(".xls") else csv_path
                    target_path.write_bytes(extracted_bytes)
                    print(f"[M1 Loader] Successfully saved UCI dataset to {target_path}")
                    return target_path
    except Exception as exc:
        raise FileNotFoundError(
            f"Could not find or download the UCI dataset in {RAW_DATA_DIR}. "
            f"Please place 'UCI_Credit_Card.csv' or 'default of credit card clients.xls' "
            f"inside {RAW_DATA_DIR}. Underlying error: {exc}"
        ) from exc

    raise FileNotFoundError(f"No valid dataset file found inside archive from {UCI_DIRECT_ZIP_URL}")


def load_raw_uci_dataframe(file_path: Path | None = None) -> pd.DataFrame:
    """Load raw UCI Credit Card dataset from CSV or XLS, handling 2-row XLS headers automatically."""
    resolved_path = file_path if file_path is not None else download_uci_dataset_if_missing()
    if not resolved_path.exists():
        raise FileNotFoundError(f"Dataset file does not exist: {resolved_path}")

    suffix = resolved_path.suffix.lower()
    if suffix == ".csv":
        df = pd.read_csv(resolved_path)
    elif suffix in {".xls", ".xlsx"}:
        df = pd.read_excel(resolved_path)
    else:
        raise ValueError(f"Unsupported dataset file extension: {suffix}")

    # Handle the classic UCI Excel quirk where row 0 contains ['ID', 'LIMIT_BAL', ...]
    # and the top header row contains ['Unnamed: 0', 'X1', 'X2', ..., 'Y'].
    upper_cols = {str(c).strip().upper() for c in df.columns}
    if "LIMIT_BAL" not in upper_cols and len(df) == EXPECTED_UCI_ROWS + 1:
        first_row_vals = [str(v).strip() for v in df.iloc[0].values]
        if "LIMIT_BAL" in {v.upper() for v in first_row_vals}:
            df = df.iloc[1:].copy()
            df.columns = first_row_vals
            df.reset_index(drop=True, inplace=True)

    return df


def clean_and_standardize_uci(
    raw_df: pd.DataFrame,
    strict_row_count: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Standardize column names, clean undocumented category codes, and downcast types.

    Returns:
        cleaned_df: DataFrame with columns [ID, *RAW_23_COLS, target] in int32/float32.
        cleaning_Metadata: Dictionary summarizing undocumented code counts and schema checks.
    """
    df = raw_df.copy()

    # 1. Strip whitespace and normalize column names
    rename_map: dict[str, str] = {}
    for col in df.columns:
        clean_col = str(col).strip()
        upper_col = clean_col.upper()
        if upper_col == "PAY_0":
            rename_map[col] = "PAY_1"
        elif upper_col in {
            "DEFAULT.PAYMENT.NEXT.MONTH",
            "DEFAULT_PAYMENT_NEXT_MONTH",
            "DEFAULT PAYMENT NEXT MONTH",
            "Y",
            "TARGET",
        }:
            rename_map[col] = TARGET_COL
        elif upper_col == "ID":
            rename_map[col] = ID_COL
        else:
            rename_map[col] = upper_col

    df.rename(columns=rename_map, inplace=True)

    # 2. Validate required 25 columns exist
    expected_all_cols = [ID_COL] + RAW_23_COLS + [TARGET_COL]
    missing_cols = [c for c in expected_all_cols if c not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Dataset is missing required canonical columns: {missing_cols}. "
            f"Found columns: {list(df.columns)}"
        )

    # Order columns canonically
    df = df[expected_all_cols].copy()

    if strict_row_count and len(df) != EXPECTED_UCI_ROWS:
        raise ValueError(
            f"Expected exactly {EXPECTED_UCI_ROWS} rows in UCI dataset, found {len(df)}."
        )
    if df.shape[1] != EXPECTED_UCI_COLS:
        raise ValueError(
            f"Expected {EXPECTED_UCI_COLS} columns, found {df.shape[1]}."
        )

    # 3. Verify zero missing values before type conversion
    total_nulls = int(df.isna().sum().sum())
    if total_nulls > 0:
        raise ValueError(f"Dataset contains {total_nulls} unexpected NaN/null values.")

    # Convert all columns to numeric first
    for col in expected_all_cols:
        df[col] = pd.to_numeric(df[col], errors="raise")

    # 4. Audit and clean undocumented category codes (without dropping rows)
    raw_edu_counts = {int(k): int(v) for k, v in df["EDUCATION"].value_counts().items()}
    undoc_edu_mask = df["EDUCATION"].isin([0, 5, 6])
    undoc_edu_count = int(undoc_edu_mask.sum())
    df["EDUCATION"] = df["EDUCATION"].astype(int).map(
        lambda x: EDUCATION_CLEAN_MAP.get(x, 4)
    )
    cleaned_edu_counts = {int(k): int(v) for k, v in df["EDUCATION"].value_counts().items()}

    raw_mar_counts = {int(k): int(v) for k, v in df["MARRIAGE"].value_counts().items()}
    undoc_mar_mask = df["MARRIAGE"] == 0
    undoc_mar_count = int(undoc_mar_mask.sum())
    df["MARRIAGE"] = df["MARRIAGE"].astype(int).map(
        lambda x: MARRIAGE_CLEAN_MAP.get(x, 3)
    )
    cleaned_mar_counts = {int(k): int(v) for k, v in df["MARRIAGE"].value_counts().items()}

    # 5. Validate PAY_1..PAY_6 status codes (-2..9)
    pay_status_distribution: dict[str, dict[int, int]] = {}
    for pcol in PAY_STATUS_COLS:
        col_vals = df[pcol].astype(int)
        invalid_codes = set(col_vals.unique()) - VALID_PAY_STATUS_CODES
        if invalid_codes:
            raise ValueError(f"Column {pcol} contains invalid PAY status codes: {invalid_codes}")
        pay_status_distribution[pcol] = {
            int(k): int(v) for k, v in col_vals.value_counts().sort_index().items()
        }

    # 6. Downcast to int32 / float32 for strict <= 8 GB RAM compatibility
    int_cols = [ID_COL, "SEX", "EDUCATION", "MARRIAGE", "AGE", *PAY_STATUS_COLS, TARGET_COL]
    float_cols = ["LIMIT_BAL", *BILL_AMT_COLS, *PAY_AMT_COLS]

    for col in int_cols:
        df[col] = df[col].astype(np.int32)
    for col in float_cols:
        df[col] = df[col].astype(np.float32)

    # 7. Verify target binary values and positive class balance
    unique_targets = set(df[TARGET_COL].unique())
    if not unique_targets.issubset({0, 1}):
        raise ValueError(f"Target column must be binary {{0, 1}}, found {unique_targets}")

    default_count = int((df[TARGET_COL] == 1).sum())
    default_rate = float(df[TARGET_COL].mean())

    cleaning_metadata: dict[str, Any] = {
        "row_count": int(len(df)),
        "column_count": int(df.shape[1]),
        "null_count": total_nulls,
        "renamed_pay_0_to_pay_1": True,
        "default_positive_count": default_count,
        "default_positive_rate": round(default_rate, 6),
        "education_cleaning": {
            "raw_distribution": raw_edu_counts,
            "undocumented_0_5_6_mapped_to_4_count": undoc_edu_count,
            "cleaned_distribution": cleaned_edu_counts,
        },
        "marriage_cleaning": {
            "raw_distribution": raw_mar_counts,
            "undocumented_0_mapped_to_3_count": undoc_mar_count,
            "cleaned_distribution": cleaned_mar_counts,
        },
        "pay_status_distribution": pay_status_distribution,
        "memory_usage_mb": round(float(df.memory_usage(deep=True).sum()) / (1024 * 1024), 3),
    }

    return df, cleaning_metadata
