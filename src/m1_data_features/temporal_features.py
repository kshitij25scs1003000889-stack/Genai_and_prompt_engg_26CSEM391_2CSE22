"""Module 1 (Member 1): Chronological Reordering, Payment-to-Bill Lag Audit & 11 Trajectory Features.

Guards against:
- Technical Trap #1 (Reverse Chronological Time Order):
  In the raw UCI dataset, index 1 (PAY_1, BILL_AMT1, PAY_AMT1) is September 2005 (newest)
  and index 6 (PAY_6, BILL_AMT6, PAY_AMT6) is April 2005 (oldest). All monthly arrays
  are explicitly reversed to chronological order [April(6) -> May(5) -> June(4) ->
  July(3) -> August(2) -> September(1)] BEFORE computing OLS linear slopes.
- Technical Trap #2 (Payment-vs-Bill Temporal Lag & Zero/Negative Bills):
  A payment in month k (`PAY_AMTk`, e.g., September `PAY_AMT1`) settles the bill statement
  generated in month k+1 (`BILL_AMT(k+1)`, e.g., August `BILL_AMT2`). Thus, exactly 5
  aligned payment-to-bill pairs exist (k = 1..5). We verify this empirically by comparing
  exact-match frequencies (`PAY_AMTk == BILL_AMT(k+1)` vs `PAY_AMTk == BILL_AMTk`) and
  compute safe-division ratios without NaN/inf or silent clipping of utilization.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    CHRONO_BILL_AMT_COLS,
    CHRONO_PAY_STATUS_COLS,
    ID_COL,
    M1_AUDIT_REPORT_JSON,
    M1_ENG_11_COLS,
    PAY_STATUS_COLS,
    RAW_23_COLS,
    TARGET_COL,
    TEST_FEATURES_PARQUET,
    TEST_RAW_PARQUET,
    TRAIN_FEATURES_PARQUET,
    TRAIN_RAW_PARQUET,
    VAL_FEATURES_PARQUET,
    VAL_RAW_PARQUET,
    ensure_directories,
)

# Maximum cap applied ONLY to individual monthly payment-to-bill ratios to prevent
# a single 1,000x overpayment on a tiny NT$10 bill from distorting linear scalers.
PAY_TO_BILL_RATIO_CAP: float = 5.0


def verify_payment_to_bill_lag_empirically(df: pd.DataFrame) -> dict[str, Any]:
    """Empirically compare lagged exact-payment matches (`PAY_AMTk == BILL_AMT(k+1)`)
    against same-index exact-payment matches (`PAY_AMTk == BILL_AMTk`) for positive bills.

    In the UCI Taiwan credit card dataset, when a cardholder pays their statement balance
    in full during month k (`PAY_AMTk`), that amount matches the prior month's statement
    balance (`BILL_AMT(k+1)`).
    """
    lagged_pair_matches: dict[str, int] = {}
    same_index_matches: dict[str, int] = {}

    total_lagged_matches = 0
    total_same_index_matches = 0

    for k in range(1, 6):
        pay_col = f"PAY_AMT{k}"
        lag_bill_col = f"BILL_AMT{k + 1}"
        same_bill_col = f"BILL_AMT{k}"

        pos_lag_bill = df[lag_bill_col] > 0
        pos_same_bill = df[same_bill_col] > 0

        lag_count = int((pos_lag_bill & np.isclose(df[pay_col], df[lag_bill_col], atol=1e-2)).sum())
        same_count = int((pos_same_bill & np.isclose(df[pay_col], df[same_bill_col], atol=1e-2)).sum())

        lagged_pair_matches[f"{pay_col}_vs_{lag_bill_col}"] = lag_count
        same_index_matches[f"{pay_col}_vs_{same_bill_col}"] = same_count

        total_lagged_matches += lag_count
        total_same_index_matches += same_count

    ratio = round(
        float(total_lagged_matches) / max(float(total_same_index_matches), 1.0), 3
    )

    return {
        "total_lagged_exact_matches_k_vs_k_plus_1": total_lagged_matches,
        "total_same_index_exact_matches_k_vs_k": total_same_index_matches,
        "lagged_to_same_index_match_ratio": ratio,
        "lag_verified": bool(total_lagged_matches > total_same_index_matches),
        "per_month_lagged_matches": lagged_pair_matches,
        "per_month_same_index_matches": same_index_matches,
    }


def _compute_ols_slope_6m(chrono_matrix: np.ndarray) -> np.ndarray:
    """Compute vectorized Ordinary Least Squares (OLS) linear slope across 6 chronological
    time steps t = [0, 1, 2, 3, 4, 5] (corresponding to April [6] -> September [1]).

    Formula:
        slope = sum((t - mean(t)) * y_t) / sum((t - mean(t))^2)
        where t - mean(t) = [-2.5, -1.5, -0.5, +0.5, +1.5, +2.5]
        and sum((t - mean(t))^2) = 17.5.
    """
    if chrono_matrix.ndim != 2 or chrono_matrix.shape[1] != 6:
        raise ValueError(
            f"Expected 2D array with 6 chronological columns, got shape {chrono_matrix.shape}"
        )
    weights = np.array([-2.5, -1.5, -0.5, 0.5, 1.5, 2.5], dtype=np.float64)
    numerator = np.dot(chrono_matrix.astype(np.float64), weights)
    return (numerator / 17.5).astype(np.float32)


def compute_temporal_features(df_raw_23: pd.DataFrame) -> pd.DataFrame:
    """Compute the 11 M1 behavioural trajectory features deterministically on any DataFrame
    containing the 23 canonical UCI predictor columns (`RAW_23_COLS`).

    This function is completely stateless (row-wise deterministic): it uses zero cross-row
    statistics so it can be called identically on Train, Val, Test, and single-row runtime
    inputs inside Module 4's `score_borrower(row)`.
    """
    missing = [c for c in RAW_23_COLS if c not in df_raw_23.columns]
    if missing:
        raise ValueError(f"Missing required raw columns for temporal feature engineering: {missing}")

    out = df_raw_23.copy()

    # Safe credit limit denominator (LIMIT_BAL is strictly > 0 in UCI, guarded at >= 1.0)
    limit_bal = np.maximum(out["LIMIT_BAL"].to_numpy(dtype=np.float64), 1.0)

    # 1. Extract monthly bills in strict CHRONOLOGICAL order:
    #    CHRONO_BILL_AMT_COLS = ['BILL_AMT6' (Apr), 'BILL_AMT5' (May), 'BILL_AMT4' (Jun),
    #                            'BILL_AMT3' (Jul), 'BILL_AMT2' (Aug), 'BILL_AMT1' (Sep)]
    chrono_bills = out[CHRONO_BILL_AMT_COLS].to_numpy(dtype=np.float64)
    chrono_utils = chrono_bills / limit_bal[:, None]

    # Utilization trajectory features (unclipped: preserves negative credit balances & >1.0 over-limit)
    out["util_mean_6m"] = np.mean(chrono_utils, axis=1).astype(np.float32)
    out["util_max_6m"] = np.max(chrono_utils, axis=1).astype(np.float32)
    out["util_latest"] = chrono_utils[:, -1].astype(np.float32)  # Index -1 is BILL_AMT1 (Sep 2005)
    out["util_slope_6m"] = _compute_ols_slope_6m(chrono_utils)
    out["bill_slope_6m"] = _compute_ols_slope_6m(chrono_bills / limit_bal[:, None])

    # 2. Compute the 5 aligned lagged payment-to-bill ratios:
    #    r_k = PAY_AMTk / BILL_AMT(k+1) for k in 1..5
    #    Safe division rule:
    #      - If BILL_AMT(k+1) > 0: min(PAY_AMTk / BILL_AMT(k+1), 5.0)
    #      - If BILL_AMT(k+1) <= 0 (zero or negative credit balance): 1.0 (full obligation met)
    lagged_ratios_list: list[np.ndarray] = []
    for k in range(1, 6):
        pay_k = out[f"PAY_AMT{k}"].to_numpy(dtype=np.float64)
        bill_k_plus_1 = out[f"BILL_AMT{k + 1}"].to_numpy(dtype=np.float64)

        safe_denom = np.where(bill_k_plus_1 > 0.0, bill_k_plus_1, 1.0)
        raw_ratio = np.where(bill_k_plus_1 > 0.0, pay_k / safe_denom, 1.0)
        capped_ratio = np.clip(raw_ratio, 0.0, PAY_TO_BILL_RATIO_CAP)
        lagged_ratios_list.append(capped_ratio)

    lagged_ratios_matrix = np.column_stack(lagged_ratios_list)  # shape: (N, 5)
    out["pay_to_bill_mean_5m"] = np.mean(lagged_ratios_matrix, axis=1).astype(np.float32)
    out["pay_to_bill_min_5m"] = np.min(lagged_ratios_matrix, axis=1).astype(np.float32)

    # 3. Over-limit month count (months where BILL_AMTk > LIMIT_BAL)
    out["overlimit_month_count"] = np.sum(
        chrono_bills > limit_bal[:, None], axis=1
    ).astype(np.float32)

    # 4. Delinquency trajectory features from PAY_1..PAY_6
    #    Status > 0 indicates months of payment delay (1..9); <= 0 indicates no delay (-2, -1, 0)
    chrono_pay_status = out[CHRONO_PAY_STATUS_COLS].to_numpy(dtype=np.int32)
    out["delinq_month_count"] = np.sum(chrono_pay_status > 0, axis=1).astype(np.float32)
    out["max_pay_delay_6m"] = np.maximum(np.max(chrono_pay_status, axis=1), 0).astype(
        np.float32
    )

    # 5. Latest consecutive delinquency streak walking backward from September (PAY_1 -> PAY_6)
    reverse_chrono_pay = out[PAY_STATUS_COLS].to_numpy(dtype=np.int32)  # [PAY_1, PAY_2, ..., PAY_6]
    is_delinq_rev = reverse_chrono_pay > 0
    # Cumulative product along [Sep, Aug, Jul, Jun, May, Apr] stops as soon as any month is <= 0
    active_streak_mask = np.cumprod(is_delinq_rev.astype(np.int32), axis=1)
    out["delinq_streak_latest"] = np.sum(active_streak_mask, axis=1).astype(np.float32)

    # Guardrail check: zero NaNs or Infs in all 11 engineered columns
    eng_matrix = out[M1_ENG_11_COLS].to_numpy()
    if not np.all(np.isfinite(eng_matrix)):
        raise RuntimeError("Non-finite (NaN/Inf) values detected in M1 engineered features!")

    # Order columns canonically: [ID (if present), *RAW_23_COLS, *M1_ENG_11_COLS, target (if present)]
    ordered_cols: list[str] = []
    if ID_COL in out.columns:
        ordered_cols.append(ID_COL)
    ordered_cols.extend(RAW_23_COLS)
    ordered_cols.extend(M1_ENG_11_COLS)
    if TARGET_COL in out.columns:
        ordered_cols.append(TARGET_COL)

    return out[ordered_cols].copy()


def run_step2_temporal_feature_pipeline() -> dict[str, Any]:
    """Load Step 1 raw split Parquets, audit payment-to-bill lag on Train, compute 11 features,
    and save `train_features.parquet`, `val_features.parquet`, and `test_features.parquet`.
    """
    ensure_directories()
    if not (
        TRAIN_RAW_PARQUET.exists()
        and VAL_RAW_PARQUET.exists()
        and TEST_RAW_PARQUET.exists()
    ):
        raise FileNotFoundError(
            "Step 1 split Parquets not found in data/processed/. "
            "Please run `python -m src.m1_data_features.splitter` first."
        )

    train_raw = pd.read_parquet(TRAIN_RAW_PARQUET)
    val_raw = pd.read_parquet(VAL_RAW_PARQUET)
    test_raw = pd.read_parquet(TEST_RAW_PARQUET)

    # Verify payment-to-bill lag empirically on the Training split
    lag_audit = verify_payment_to_bill_lag_empirically(train_raw)

    train_feat = compute_temporal_features(train_raw)
    val_feat = compute_temporal_features(val_raw)
    test_feat = compute_temporal_features(test_raw)

    train_feat.to_parquet(TRAIN_FEATURES_PARQUET, index=False)
    val_feat.to_parquet(VAL_FEATURES_PARQUET, index=False)
    test_feat.to_parquet(TEST_FEATURES_PARQUET, index=False)

    # Update M1 audit report JSON with Step 2 empirical lag verification and feature stats
    audit_data: dict[str, Any] = {}
    if M1_AUDIT_REPORT_JSON.exists():
        audit_data = json.loads(M1_AUDIT_REPORT_JSON.read_text(encoding="utf-8"))

    audit_data["step2_temporal_features"] = {
        "engineered_feature_count": len(M1_ENG_11_COLS),
        "engineered_feature_names": M1_ENG_11_COLS,
        "train_features_shape": list(train_feat.shape),
        "val_features_shape": list(val_feat.shape),
        "test_features_shape": list(test_feat.shape),
        "payment_to_bill_lag_audit_on_train": lag_audit,
    }
    M1_AUDIT_REPORT_JSON.write_text(json.dumps(audit_data, indent=2), encoding="utf-8")

    print(
        f"[M1 Step 2] Saved feature Parquets: Train={train_feat.shape}, "
        f"Val={val_feat.shape}, Test={test_feat.shape}"
    )
    print(
        f"[M1 Step 2] Lag Verification (Train): Lagged matches={lag_audit['total_lagged_exact_matches_k_vs_k_plus_1']} "
        f"vs Same-Index matches={lag_audit['total_same_index_exact_matches_k_vs_k']} "
        f"(Ratio={lag_audit['lagged_to_same_index_match_ratio']}x)"
    )
    return audit_data["step2_temporal_features"]


if __name__ == "__main__":
    run_step2_temporal_feature_pipeline()
