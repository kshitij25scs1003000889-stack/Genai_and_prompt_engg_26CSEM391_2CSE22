"""Module 4 (Member 4): Deterministic Statement-to-Feature Mapper (`ExtractedStatement` -> `CanonicalBorrowerRow`).

Guards against Technical Trap #9 (Honest Extractor Scope & Zero LLM Math Hallucination):
1. Gemini ONLY extracts raw printed values from the 6-month credit card statement PDF/image
   into `ExtractedStatement`:
   - `credit_limit_ntd` -> `LIMIT_BAL`
   - 6 monthly rows (`2005-04` .. `2005-09`) with `activity_status`, `months_past_due`,
     `billed_amount_ntd`, and `payment_received_ntd`.
   - `borrower_profile` (`SEX`, `EDUCATION`, `MARRIAGE`, `AGE` from the statement header block
     or overridden by the Streamlit Borrower Profile Form).
2. This pure Python module deterministically maps those extracted statement fields into the
   exact 23 canonical UCI predictor columns (`CanonicalBorrowerRow`), sorting or matching months
   explicitly (`2005-09` -> index `1` [`PAY_1`, `BILL_AMT1`, `PAY_AMT1`], ..., `2005-04` -> index `6`)
   and computing `PAY_1..PAY_6` via `status_and_months_due_to_pay_code()`.
"""

from __future__ import annotations

from typing import Any

from src.config import EDUCATION_CLEAN_MAP, MARRIAGE_CLEAN_MAP
from src.m1_data_features.pdf_generator import status_and_months_due_to_pay_code
from src.schemas import (
    BorrowerMetadata,
    CanonicalBorrowerRow,
    ExtractedStatement,
    StatementMonthRow,
)

# Explicit mapping from statement billing month (YYYY-MM) to UCI reverse-chronological index (1..6)
MONTH_TO_UCI_INDEX: dict[str, int] = {
    "2005-09": 1,  # September 2005 (Most recent) -> PAY_1, BILL_AMT1, PAY_AMT1
    "2005-08": 2,  # August 2005                 -> PAY_2, BILL_AMT2, PAY_AMT2
    "2005-07": 3,  # July 2005                   -> PAY_3, BILL_AMT3, PAY_AMT3
    "2005-06": 4,  # June 2005                   -> PAY_4, BILL_AMT4, PAY_AMT4
    "2005-05": 5,  # May 2005                    -> PAY_5, BILL_AMT5, PAY_AMT5
    "2005-04": 6,  # April 2005 (Oldest)         -> PAY_6, BILL_AMT6, PAY_AMT6
}


def _resolve_uci_month_index(row: StatementMonthRow, fallback_pos: int) -> int:
    """Resolve a monthly statement row to its canonical UCI index `k in {1..6}`.

    Matches by explicit `YYYY-MM` string first; if a real-world statement uses different
    month strings, falls back to chronological row order (`pos 0 -> Apr [6], ..., pos 5 -> Sep [1]`).
    """
    clean_m = str(row.statement_month).strip()
    if clean_m in MONTH_TO_UCI_INDEX:
        return MONTH_TO_UCI_INDEX[clean_m]
    chrono_to_uci = [6, 5, 4, 3, 2, 1]
    return chrono_to_uci[fallback_pos]


def map_statement_to_canonical_row(
    stmt: ExtractedStatement,
    borrower_meta: BorrowerMetadata | None = None,
) -> CanonicalBorrowerRow:
    """Deterministically convert a validated `ExtractedStatement` into a `CanonicalBorrowerRow` (23 UCI features).

    Priority for Borrower Profile Metadata (`SEX`, `EDUCATION`, `MARRIAGE`, `AGE`):
    1. Explicit `borrower_meta` passed from the Streamlit Borrower Profile Form (if provided).
    2. `stmt.borrower_profile` extracted from the statement's Applicant Profile header block.
    3. Safe default `BorrowerMetadata()` if neither is provided.
    """
    if len(stmt.monthly_rows) != 6:
        raise ValueError(
            f"Expected exactly 6 monthly rows in ExtractedStatement, got {len(stmt.monthly_rows)}"
        )

    profile = borrower_meta or stmt.borrower_profile or BorrowerMetadata()

    sex_clean = 1 if int(profile.SEX) == 1 else 2
    edu_clean = EDUCATION_CLEAN_MAP.get(int(profile.EDUCATION), 4)
    mar_clean = MARRIAGE_CLEAN_MAP.get(int(profile.MARRIAGE), 3)
    age_clean = int(max(18, min(100, int(profile.AGE))))

    payload: dict[str, Any] = {
        "LIMIT_BAL": float(stmt.credit_limit_ntd),
        "SEX": sex_clean,
        "EDUCATION": edu_clean,
        "MARRIAGE": mar_clean,
        "AGE": age_clean,
    }

    seen_indices: set[int] = set()
    for pos_idx, mrow in enumerate(stmt.monthly_rows):
        uci_k = _resolve_uci_month_index(mrow, pos_idx)
        if uci_k in seen_indices:
            raise ValueError(
                f"Duplicate monthly statement row mapped to UCI index {uci_k} (month={mrow.statement_month})"
            )
        seen_indices.add(uci_k)

        pay_code = status_and_months_due_to_pay_code(
            mrow.activity_status, mrow.months_past_due
        )
        payload[f"PAY_{uci_k}"] = int(pay_code)
        payload[f"BILL_AMT{uci_k}"] = float(mrow.billed_amount_ntd)
        payload[f"PAY_AMT{uci_k}"] = float(max(0.0, float(mrow.payment_received_ntd)))

    if seen_indices != {1, 2, 3, 4, 5, 6}:
        raise ValueError(f"Incomplete monthly mapping: mapped UCI indices {sorted(seen_indices)}")

    return CanonicalBorrowerRow(**payload)
