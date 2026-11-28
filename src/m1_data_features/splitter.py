"""Module 1 (Member 1): Pre-Split Duplicate Audit & Leakage-Free Stratified Splitter.

Guards against Technical Trap #3 (Train/Validation/Test Data Leakage):
1. Audits exact duplicate 23-feature rows (excluding `ID`) BEFORE splitting and records
   how many exist (e.g., borrowers with all-zero bills/payments and identical demographics).
2. Performs a deterministic Stratified 70% Train / 15% Validation / 15% Test split
   using `SEED = 42` BEFORE any scaling, clustering, or model training occurs.
3. Saves `train_raw.parquet`, `val_raw.parquet`, `test_raw.parquet`, and
   `artifacts/m1/data_audit_report.json`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    ID_COL,
    M1_AUDIT_REPORT_JSON,
    RAW_23_COLS,
    SEED,
    TARGET_COL,
    TEST_RATIO,
    TEST_RAW_PARQUET,
    TRAIN_RATIO,
    TRAIN_RAW_PARQUET,
    VAL_RATIO,
    VAL_RAW_PARQUET,
    ensure_directories,
)
from src.m1_data_features.loader import clean_and_standardize_uci, load_raw_uci_dataframe


def audit_exact_feature_duplicates(df: pd.DataFrame) -> dict[str, Any]:
    """Inspect exact duplicate rows across the 23 predictor columns (excluding ID).

    Note: In the genuine 30,000-row UCI dataset, 35 borrower rows have identical
    23-feature vectors to another row (mostly inactive cardholders with zero bills).
    We preserve all 30,000 rows to honor the locked 30,000-row dataset specification
    while logging exact duplicate statistics transparently in the audit report.
    """
    dup_feature_mask = df.duplicated(subset=RAW_23_COLS, keep=False)
    dup_feature_drop_first_mask = df.duplicated(subset=RAW_23_COLS, keep="first")
    dup_with_target_mask = df.duplicated(subset=RAW_23_COLS + [TARGET_COL], keep="first")
    dup_id_count = int(df[ID_COL].duplicated().sum())

    return {
        "duplicate_id_count": dup_id_count,
        "rows_sharing_identical_23_features_total": int(dup_feature_mask.sum()),
        "redundant_duplicate_23_feature_rows_count": int(dup_feature_drop_first_mask.sum()),
        "redundant_duplicate_23_feature_and_target_count": int(dup_with_target_mask.sum()),
        "policy_decision": (
            "All 30,000 unique-ID borrower rows are retained to preserve the canonical "
            "UCI 30,000-row benchmark size; exact duplicate feature counts are logged "
            "here prior to stratified splitting."
        ),
    }


def _stratified_split_indices(
    y: np.ndarray,
    train_ratio: float = TRAIN_RATIO,
    val_ratio: float = VAL_RATIO,
    test_ratio: float = TEST_RATIO,
    seed: int = SEED,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic class-stratified index partition into Train (70%), Val (15%), Test (15%).

    Uses pure NumPy seeded permutation within each class stratum so that exact split counts
    (e.g., 21,000 / 4,500 / 4,500 on N=30,000) and identical class proportions are guaranteed
    across every OS and whether or not scikit-learn is imported.
    """
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError("Train, validation, and test ratios must sum to 1.0")

    rng = np.random.default_rng(seed)
    n_total = len(y)
    target_train_n = int(round(n_total * train_ratio))
    target_val_n = int(round(n_total * val_ratio))

    train_idx_list: list[np.ndarray] = []
    val_idx_list: list[np.ndarray] = []
    test_idx_list: list[np.ndarray] = []

    classes = np.unique(y)
    allocated_train = 0
    allocated_val = 0

    for i, cls in enumerate(classes):
        cls_indices = np.where(y == cls)[0]
        shuffled_cls = rng.permutation(cls_indices)
        n_cls = len(shuffled_cls)

        if i < len(classes) - 1:
            n_cls_train = int(round(n_cls * train_ratio))
            n_cls_val = int(round(n_cls * val_ratio))
            allocated_train += n_cls_train
            allocated_val += n_cls_val
        else:
            # Ensure exact total split sizes (21,000 / 4,500 / 4,500)
            n_cls_train = target_train_n - allocated_train
            n_cls_val = target_val_n - allocated_val

        train_idx_list.append(shuffled_cls[:n_cls_train])
        val_idx_list.append(shuffled_cls[n_cls_train : n_cls_train + n_cls_val])
        test_idx_list.append(shuffled_cls[n_cls_train + n_cls_val :])

    train_idx = rng.permutation(np.concatenate(train_idx_list))
    val_idx = rng.permutation(np.concatenate(val_idx_list))
    test_idx = rng.permutation(np.concatenate(test_idx_list))

    return train_idx, val_idx, test_idx


def split_dataset_stratified(
    df: pd.DataFrame,
    seed: int = SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split cleaned UCI DataFrame into stratified Train (70%), Val (15%), and Test (15%) sets."""
    y = df[TARGET_COL].to_numpy()
    train_idx, val_idx, test_idx = _stratified_split_indices(y, seed=seed)

    train_df = df.iloc[train_idx].reset_index(drop=True)
    val_df = df.iloc[val_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)

    # Guardrail assertions: zero ID overlap and exact row conservation
    train_ids = set(train_df[ID_COL].tolist())
    val_ids = set(val_df[ID_COL].tolist())
    test_ids = set(test_df[ID_COL].tolist())

    if (train_ids & val_ids) or (train_ids & test_ids) or (val_ids & test_ids):
        raise RuntimeError("Data leakage detected: overlapping IDs between Train/Val/Test splits!")

    if len(train_df) + len(val_df) + len(test_df) != len(df):
        raise RuntimeError("Row conservation failure during Train/Val/Test split!")

    return train_df, val_df, test_df


def run_step1_ingestion_and_split(
    raw_file_path: Path | None = None,
    strict_row_count: bool = True,
) -> dict[str, Any]:
    """Execute the full Step 1 pipeline: load -> clean -> audit duplicates -> split -> save Parquets."""
    ensure_directories()
    raw_df = load_raw_uci_dataframe(raw_file_path)
    cleaned_df, cleaning_meta = clean_and_standardize_uci(
        raw_df, strict_row_count=strict_row_count
    )
    dup_audit = audit_exact_feature_duplicates(cleaned_df)
    train_df, val_df, test_df = split_dataset_stratified(cleaned_df, seed=SEED)

    # Persist split Parquets
    train_df.to_parquet(TRAIN_RAW_PARQUET, index=False)
    val_df.to_parquet(VAL_RAW_PARQUET, index=False)
    test_df.to_parquet(TEST_RAW_PARQUET, index=False)

    audit_report: dict[str, Any] = {
        "step": "Step 1 - Raw UCI Ingestion, Cleaning & Stratified Split",
        "seed": SEED,
        "cleaning_summary": cleaning_meta,
        "duplicate_audit": dup_audit,
        "splits": {
            "train": {
                "rows": int(len(train_df)),
                "cols": int(train_df.shape[1]),
                "default_count": int((train_df[TARGET_COL] == 1).sum()),
                "default_rate": round(float(train_df[TARGET_COL].mean()), 6),
                "path": str(TRAIN_RAW_PARQUET.relative_to(TRAIN_RAW_PARQUET.parents[2])),
            },
            "val": {
                "rows": int(len(val_df)),
                "cols": int(val_df.shape[1]),
                "default_count": int((val_df[TARGET_COL] == 1).sum()),
                "default_rate": round(float(val_df[TARGET_COL].mean()), 6),
                "path": str(VAL_RAW_PARQUET.relative_to(VAL_RAW_PARQUET.parents[2])),
            },
            "test": {
                "rows": int(len(test_df)),
                "cols": int(test_df.shape[1]),
                "default_count": int((test_df[TARGET_COL] == 1).sum()),
                "default_rate": round(float(test_df[TARGET_COL].mean()), 6),
                "path": str(TEST_RAW_PARQUET.relative_to(TEST_RAW_PARQUET.parents[2])),
            },
        },
    }

    M1_AUDIT_REPORT_JSON.write_text(json.dumps(audit_report, indent=2), encoding="utf-8")
    print(f"[M1 Step 1] Saved Train ({len(train_df)}), Val ({len(val_df)}), Test ({len(test_df)}) Parquets.")
    print(f"[M1 Step 1] Audit report written to {M1_AUDIT_REPORT_JSON}")
    return audit_report


if __name__ == "__main__":
    run_step1_ingestion_and_split()
