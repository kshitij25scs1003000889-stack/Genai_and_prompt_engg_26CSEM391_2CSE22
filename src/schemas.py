"""Pydantic data contracts for statement extraction and unified borrower scoring.

Compatible with both Pydantic v2 (local Python 3.12 environment) and Pydantic v1
(fallback environments) so automated tests execute cleanly everywhere.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from src.config import RAW_23_COLS

AccountActivityStatus = Literal[
    "NO_CONSUMPTION",
    "PAID_IN_FULL",
    "REVOLVING_MIN_MET",
    "PAST_DUE",
]


class BorrowerMetadata(BaseModel):
    """Borrower profile metadata not printed on standard bank statements (or read from synthetic header)."""

    SEX: int = Field(
        default=2,
        ge=1,
        le=2,
        description="Gender code: 1=Male, 2=Female",
    )
    EDUCATION: int = Field(
        default=2,
        ge=1,
        le=4,
        description="Cleaned Education code: 1=Grad School, 2=University, 3=High School, 4=Others",
    )
    MARRIAGE: int = Field(
        default=2,
        ge=1,
        le=3,
        description="Cleaned Marriage code: 1=Married, 2=Single, 3=Others",
    )
    AGE: int = Field(
        default=30,
        ge=18,
        le=100,
        description="Borrower age in years (18..100)",
    )


class StatementMonthRow(BaseModel):
    """Single monthly row extracted from a 6-month credit card billing statement."""

    statement_month: str = Field(
        ...,
        description="Statement billing month in YYYY-MM format (e.g., '2005-09' for September 2005)",
    )
    activity_status: AccountActivityStatus = Field(
        ...,
        description=(
            "Account payment status printed on the statement: "
            "NO_CONSUMPTION (-2), PAID_IN_FULL (-1), REVOLVING_MIN_MET (0), or PAST_DUE (1..8)"
        ),
    )
    months_past_due: int = Field(
        default=0,
        ge=0,
        le=9,
        description="Integer months payment is past due (0 if not past due, 1..9 if PAST_DUE)",
    )
    billed_amount_ntd: float = Field(
        ...,
        description="Statement Billed Amount in NT$ (can be negative/zero for credit balances)",
    )
    payment_received_ntd: float = Field(
        ...,
        ge=0.0,
        description="Total Payment Received in NT$ (must be >= 0)",
    )


class ExtractedStatement(BaseModel):
    """Structured output schema populated by Gemini 2.5 Flash from a 6-month PDF/image statement."""

    account_id: int = Field(
        default=0,
        description="Optional statement account ID if printed on the statement",
    )
    credit_limit_ntd: float = Field(
        ...,
        gt=0.0,
        description="Total Credit Limit (LIMIT_BAL) in NT$ printed in the statement header",
    )
    borrower_profile: BorrowerMetadata | None = Field(
        default=None,
        description="Applicant profile block if printed on a synthetic test statement",
    )
    monthly_rows: list[StatementMonthRow] = Field(
        ...,
        min_length=6,
        max_length=6,
        description="Exactly 6 monthly billing rows covering 2005-04 through 2005-09",
    )


class CanonicalBorrowerRow(BaseModel):
    """Canonical 23-feature UCI predictor vector shared by Manual Entry and PDF Extraction routes."""

    LIMIT_BAL: float = Field(..., gt=0.0, description="Credit limit in NT$")
    SEX: int = Field(..., ge=1, le=2, description="1=Male, 2=Female")
    EDUCATION: int = Field(..., ge=1, le=4, description="1=Grad, 2=Univ, 3=HS, 4=Others")
    MARRIAGE: int = Field(..., ge=1, le=3, description="1=Married, 2=Single, 3=Others")
    AGE: int = Field(..., ge=18, le=100, description="Age in years")

    PAY_1: int = Field(..., ge=-2, le=9, description="Sep 2005 repayment status (-2..9)")
    PAY_2: int = Field(..., ge=-2, le=9, description="Aug 2005 repayment status (-2..9)")
    PAY_3: int = Field(..., ge=-2, le=9, description="Jul 2005 repayment status (-2..9)")
    PAY_4: int = Field(..., ge=-2, le=9, description="Jun 2005 repayment status (-2..9)")
    PAY_5: int = Field(..., ge=-2, le=9, description="May 2005 repayment status (-2..9)")
    PAY_6: int = Field(..., ge=-2, le=9, description="Apr 2005 repayment status (-2..9)")

    BILL_AMT1: float = Field(..., description="Sep 2005 bill statement amount (NT$)")
    BILL_AMT2: float = Field(..., description="Aug 2005 bill statement amount (NT$)")
    BILL_AMT3: float = Field(..., description="Jul 2005 bill statement amount (NT$)")
    BILL_AMT4: float = Field(..., description="Jun 2005 bill statement amount (NT$)")
    BILL_AMT5: float = Field(..., description="May 2005 bill statement amount (NT$)")
    BILL_AMT6: float = Field(..., description="Apr 2005 bill statement amount (NT$)")

    PAY_AMT1: float = Field(..., ge=0.0, description="Sep 2005 previous payment amount (NT$)")
    PAY_AMT2: float = Field(..., ge=0.0, description="Aug 2005 previous payment amount (NT$)")
    PAY_AMT3: float = Field(..., ge=0.0, description="Jul 2005 previous payment amount (NT$)")
    PAY_AMT4: float = Field(..., ge=0.0, description="Jun 2005 previous payment amount (NT$)")
    PAY_AMT5: float = Field(..., ge=0.0, description="May 2005 previous payment amount (NT$)")
    PAY_AMT6: float = Field(..., ge=0.0, description="Apr 2005 previous payment amount (NT$)")

    def to_ordered_dict(self) -> dict[str, Any]:
        """Return the 23 canonical features in the exact column order required by M1/M2/M3."""
        raw_dict = (
            self.model_dump() if hasattr(self, "model_dump") else self.dict()
        )
        return {col: raw_dict[col] for col in RAW_23_COLS}
