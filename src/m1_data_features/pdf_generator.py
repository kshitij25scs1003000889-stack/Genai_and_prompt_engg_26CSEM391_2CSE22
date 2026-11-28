"""Module 1 (Member 1): Synthetic 6-Month Credit Card Statement PDF Generator & Manifest Builder.

Renders held-out **Test set** (`test_raw.parquet`) borrower rows into realistic 1-page
6-month credit card statement PDFs using `ReportLab`, and saves the exact ground-truth
manifest (`artifacts/m1/synthetic_pdfs/ground_truth_manifest.parquet`) so Module 4 can
quantitatively benchmark Gemini 2.5 Flash's extraction accuracy (Exact-Match % and MAE).

Strict Separation Rule:
- The PDF prints the raw observable fields: Account ID, Credit Limit (NT$), the Applicant
  Profile Block (`SEX`, `EDUCATION`, `MARRIAGE`, `AGE`), and a 6-row chronological table
  (`2005-04` to `2005-09`) containing `Account Activity Status`, `Months Past Due`,
  `Statement Billed Amount (NT$)`, and `Total Payment Received (NT$)`.
- The PDF NEVER prints the borrower's target label (`default.payment.next.month`),
  engineered ratios, cluster persona, or risk score.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from src.config import (
    CHRONO_MONTH_LABELS,
    ID_COL,
    M1_PDF_MANIFEST_PARQUET,
    M1_SYNTHETIC_PDF_DIR,
    RAW_23_COLS,
    SEED,
    SYNTHETIC_PDF_SAMPLE_COUNT,
    TARGET_COL,
    TEST_RAW_PARQUET,
    ensure_directories,
)
from src.schemas import AccountActivityStatus

SEX_LABEL_MAP: dict[int, str] = {1: "1 (Male)", 2: "2 (Female)"}
EDUCATION_LABEL_MAP: dict[int, str] = {
    1: "1 (Graduate School)",
    2: "2 (University)",
    3: "3 (High School)",
    4: "4 (Others)",
}
MARRIAGE_LABEL_MAP: dict[int, str] = {
    1: "1 (Married)",
    2: "2 (Single)",
    3: "3 (Others)",
}


def pay_code_to_status_and_months_due(
    pay_code: int,
) -> tuple[AccountActivityStatus, int]:
    """Convert a canonical UCI repayment status code (-2..9) into the printed statement
    status label (`AccountActivityStatus`) and integer `months_past_due` (0..9).

    Inverse rule (used in Module 4's deterministic_mapper.py):
      - NO_CONSUMPTION (months_past_due=0)    -> -2
      - PAID_IN_FULL (months_past_due=0)      -> -1
      - REVOLVING_MIN_MET (months_past_due=0) ->  0
      - PAST_DUE (months_past_due=k in 1..9)  ->  k
    """
    code = int(pay_code)
    if code == -2:
        return "NO_CONSUMPTION", 0
    if code == -1:
        return "PAID_IN_FULL", 0
    if code == 0:
        return "REVOLVING_MIN_MET", 0
    if 1 <= code <= 9:
        return "PAST_DUE", code
    raise ValueError(f"Unsupported UCI PAY status code: {code}")


def status_and_months_due_to_pay_code(
    activity_status: str, months_past_due: int
) -> int:
    """Deterministic inverse mapping from printed statement status & months past due to UCI PAY code."""
    status_clean = str(activity_status).strip().upper()
    months = int(months_past_due)
    if status_clean == "NO_CONSUMPTION":
        return -2
    if status_clean == "PAID_IN_FULL":
        return -1
    if status_clean == "REVOLVING_MIN_MET":
        return 0
    if status_clean == "PAST_DUE":
        if not (1 <= months <= 9):
            raise ValueError(
                f"PAST_DUE status requires months_past_due in 1..9, got {months}"
            )
        return months
    raise ValueError(f"Unknown AccountActivityStatus: {activity_status}")


def render_borrower_statement_pdf(
    borrower_row: pd.Series | dict[str, Any],
    output_pdf_path: Path,
) -> dict[str, Any]:
    """Render a single borrower's 23 canonical UCI features into a 1-page 6-month PDF statement.

    Returns a dictionary containing the exact ground-truth `ExtractedStatement` JSON structure
    and canonical 23 features for manifest verification.
    """
    row_dict = (
        borrower_row.to_dict()
        if isinstance(borrower_row, pd.Series)
        else dict(borrower_row)
    )
    account_id = int(row_dict.get(ID_COL, 0))
    limit_bal = float(row_dict["LIMIT_BAL"])
    sex_code = int(row_dict["SEX"])
    edu_code = int(row_dict["EDUCATION"])
    mar_code = int(row_dict["MARRIAGE"])
    age_val = int(row_dict["AGE"])

    output_pdf_path.parent.mkdir(parents=True, exist_ok=True)

    doc = SimpleDocTemplate(
        str(output_pdf_path),
        pagesize=A4,
        leftMargin=18 * mm,
        rightMargin=18 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
        title=f"Statement_ID_{account_id:05d}",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "StmtTitle",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=15,
        leading=19,
        textColor=colors.HexColor("#0F2942"),
        spaceAfter=4,
    )
    subtitle_style = ParagraphStyle(
        "StmtSubtitle",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9.5,
        leading=13,
        textColor=colors.HexColor("#334E68"),
        spaceAfter=10,
    )
    section_style = ParagraphStyle(
        "StmtSection",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=11,
        leading=14,
        textColor=colors.HexColor("#0F2942"),
        spaceBefore=8,
        spaceAfter=6,
    )
    note_style = ParagraphStyle(
        "StmtNote",
        parent=styles["Normal"],
        fontName="Helvetica-Oblique",
        fontSize=8.5,
        leading=11,
        textColor=colors.HexColor("#486581"),
        spaceBefore=8,
    )

    story: list[Any] = []

    # 1. Header Banner
    story.append(
        Paragraph(
            "TAIWAN CONSUMER CREDIT BANK — 6-MONTH ACCOUNT STATEMENT",
            title_style,
        )
    )
    story.append(
        Paragraph(
            "Statement Period: April 2005 – September 2005 | Currency: New Taiwan Dollar (NT$)",
            subtitle_style,
        )
    )

    # 2. Account Summary & Applicant Profile Block
    story.append(Paragraph("1. Account Summary & Applicant Profile", section_style))

    summary_data = [
        [
            "Account ID:",
            f"{account_id}",
            "Credit Limit (NT$):",
            f"{limit_bal:,.2f}",
        ],
        [
            "Sex Code:",
            SEX_LABEL_MAP.get(sex_code, str(sex_code)),
            "Education Code:",
            EDUCATION_LABEL_MAP.get(edu_code, str(edu_code)),
        ],
        [
            "Marriage Code:",
            MARRIAGE_LABEL_MAP.get(mar_code, str(mar_code)),
            "Applicant Age (Years):",
            f"{age_val}",
        ],
    ]

    summary_table = Table(
        summary_data,
        colWidths=[38 * mm, 48 * mm, 42 * mm, 46 * mm],
        hAlign="LEFT",
    )
    summary_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#F0F4F8")),
                ("BACKGROUND", (2, 0), (2, -1), colors.HexColor("#F0F4F8")),
                ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#102A43")),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
                ("FONTNAME", (1, 0), (1, -1), "Helvetica"),
                ("FONTNAME", (3, 0), (3, -1), "Helvetica"),
                ("FONTSIZE", (0, 0), (-1, -1), 9.5),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#BCCCDC")),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(summary_table)
    story.append(Spacer(1, 6 * mm))

    # 3. 6-Month Billing & Repayment Schedule Table (Chronological: 2005-04 -> 2005-09)
    story.append(
        Paragraph(
            "2. Monthly Billing & Repayment History (Chronological: April 2005 to September 2005)",
            section_style,
        )
    )

    billing_header = [
        "Statement Month",
        "UCI Index",
        "Account Activity Status",
        "Months Past Due",
        "Statement Billed Amount (NT$)",
        "Total Payment Received (NT$)",
    ]
    billing_rows: list[list[str]] = [billing_header]
    ground_truth_monthly_rows: list[dict[str, Any]] = []

    # Chronological index mapping:
    # k=6 -> 2005-04 (Apr), k=5 -> 2005-05 (May), ..., k=1 -> 2005-09 (Sep)
    for chrono_idx, uci_k in enumerate([6, 5, 4, 3, 2, 1]):
        month_str = CHRONO_MONTH_LABELS[chrono_idx]
        pay_code = int(row_dict[f"PAY_{uci_k}"])
        bill_amt = float(row_dict[f"BILL_AMT{uci_k}"])
        pay_amt = float(row_dict[f"PAY_AMT{uci_k}"])

        status_label, months_due = pay_code_to_status_and_months_due(pay_code)

        billing_rows.append(
            [
                month_str,
                f"Month {uci_k}",
                status_label,
                str(months_due),
                f"{bill_amt:,.2f}",
                f"{pay_amt:,.2f}",
            ]
        )

        ground_truth_monthly_rows.append(
            {
                "statement_month": month_str,
                "activity_status": status_label,
                "months_past_due": months_due,
                "billed_amount_ntd": bill_amt,
                "payment_received_ntd": pay_amt,
            }
        )

    billing_table = Table(
        billing_rows,
        colWidths=[27 * mm, 21 * mm, 42 * mm, 24 * mm, 30 * mm, 30 * mm],
        hAlign="LEFT",
    )
    billing_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F2942")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, 0), 8.5),
                ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
                ("FONTSIZE", (0, 1), (-1, -1), 9.0),
                ("ALIGN", (0, 0), (2, -1), "LEFT"),
                ("ALIGN", (3, 0), (-1, -1), "RIGHT"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#BCCCDC")),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(billing_table)

    story.append(
        Paragraph(
            "Status Legend: NO_CONSUMPTION = No card consumption (-2) | "
            "PAID_IN_FULL = Statement balance paid duly in full (-1) | "
            "REVOLVING_MIN_MET = Revolving credit used, minimum payment met (0) | "
            "PAST_DUE = Payment delayed by Months Past Due (1..9).",
            note_style,
        )
    )

    doc.build(story)

    extracted_statement_gt = {
        "account_id": account_id,
        "credit_limit_ntd": limit_bal,
        "borrower_profile": {
            "SEX": sex_code,
            "EDUCATION": edu_code,
            "MARRIAGE": mar_code,
            "AGE": age_val,
        },
        "monthly_rows": ground_truth_monthly_rows,
    }

    return {
        ID_COL: account_id,
        "pdf_filename": output_pdf_path.name,
        "pdf_relative_path": str(output_pdf_path.relative_to(output_pdf_path.parents[3]))
        if len(output_pdf_path.parents) >= 4
        else str(output_pdf_path),
        "ground_truth_statement_json": json.dumps(extracted_statement_gt),
        **{col: row_dict[col] for col in RAW_23_COLS},
        **(
            {TARGET_COL: int(row_dict[TARGET_COL])}
            if TARGET_COL in row_dict
            else {}
        ),
    }


def generate_test_set_pdf_suite(
    test_raw_df: pd.DataFrame | None = None,
    sample_count: int = SYNTHETIC_PDF_SAMPLE_COUNT,
    output_dir: Path = M1_SYNTHETIC_PDF_DIR,
    manifest_path: Path = M1_PDF_MANIFEST_PARQUET,
    seed: int = SEED,
) -> pd.DataFrame:
    """Select `sample_count` stratified rows strictly from the held-out Test set (`test_raw.parquet`),
    render each borrower into a 1-page PDF statement, and save `ground_truth_manifest.parquet`.
    """
    ensure_directories()
    if test_raw_df is None:
        if not TEST_RAW_PARQUET.exists():
            raise FileNotFoundError(
                f"Held-out test split {TEST_RAW_PARQUET} not found. Run Step 1 splitter first."
            )
        test_raw_df = pd.read_parquet(TEST_RAW_PARQUET)

    rng = np.random.default_rng(seed)
    n_avail = len(test_raw_df)
    actual_n = min(sample_count, n_avail)

    # Stratified sample from test_raw_df so both default=1 and default=0 borrowers are represented
    if TARGET_COL in test_raw_df.columns and actual_n < n_avail:
        pos_df = test_raw_df[test_raw_df[TARGET_COL] == 1]
        neg_df = test_raw_df[test_raw_df[TARGET_COL] == 0]
        n_pos = max(1, int(round(actual_n * float(test_raw_df[TARGET_COL].mean()))))
        n_neg = actual_n - n_pos

        pos_idx = rng.choice(pos_df.index.to_numpy(), size=min(n_pos, len(pos_df)), replace=False)
        neg_idx = rng.choice(neg_df.index.to_numpy(), size=min(n_neg, len(neg_df)), replace=False)
        selected_indices = np.concatenate([pos_idx, neg_idx])
        sampled_df = test_raw_df.loc[selected_indices].sort_values(by=ID_COL).reset_index(drop=True)
    else:
        sampled_df = test_raw_df.iloc[:actual_n].copy().reset_index(drop=True)

    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_records: list[dict[str, Any]] = []

    for _, row in sampled_df.iterrows():
        acct_id = int(row[ID_COL])
        pdf_path = output_dir / f"statement_ID_{acct_id:05d}.pdf"
        record = render_borrower_statement_pdf(row, pdf_path)
        manifest_records.append(record)

    manifest_df = pd.DataFrame(manifest_records)
    manifest_df.to_parquet(manifest_path, index=False)

    print(
        f"[M1 Step 2 PDF Generator] Generated {len(manifest_df)} synthetic 6-month PDF statements "
        f"in {output_dir} and saved ground-truth manifest to {manifest_path}"
    )
    return manifest_df


if __name__ == "__main__":
    generate_test_set_pdf_suite()
