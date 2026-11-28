"""Centralized configuration, constants, file paths, schemas, and seeds for AIML #39.

All four modules (M1, M2, M3, M4) import paths, column contracts, and random seeds
exclusively from this file to guarantee cross-platform reproducibility across
Windows 11 PowerShell and Fedora Linux 44 Bash within an 8 GB RAM budget.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Final

# ---------------------------------------------------------------------------
# 1. Cross-Platform Project Paths (Always via pathlib.Path)
# ---------------------------------------------------------------------------
PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parent.parent

DATA_DIR: Final[Path] = PROJECT_ROOT / "data"
RAW_DATA_DIR: Final[Path] = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Final[Path] = DATA_DIR / "processed"

ARTIFACTS_DIR: Final[Path] = PROJECT_ROOT / "artifacts"
M1_ARTIFACTS_DIR: Final[Path] = ARTIFACTS_DIR / "m1"
M1_SYNTHETIC_PDF_DIR: Final[Path] = M1_ARTIFACTS_DIR / "synthetic_pdfs"
M2_ARTIFACTS_DIR: Final[Path] = ARTIFACTS_DIR / "m2"
M2_PLOTS_DIR: Final[Path] = M2_ARTIFACTS_DIR / "plots"
M3_ARTIFACTS_DIR: Final[Path] = ARTIFACTS_DIR / "m3"
M3_PLOTS_DIR: Final[Path] = M3_ARTIFACTS_DIR / "plots"
M4_ARTIFACTS_DIR: Final[Path] = ARTIFACTS_DIR / "m4"
DOCS_DIR: Final[Path] = PROJECT_ROOT / "docs"

# Specific File Paths for Inter-Module Contracts
RAW_CSV_PATH: Final[Path] = RAW_DATA_DIR / "UCI_Credit_Card.csv"
RAW_XLS_PATH: Final[Path] = RAW_DATA_DIR / "default of credit card clients.xls"

TRAIN_RAW_PARQUET: Final[Path] = PROCESSED_DATA_DIR / "train_raw.parquet"
VAL_RAW_PARQUET: Final[Path] = PROCESSED_DATA_DIR / "val_raw.parquet"
TEST_RAW_PARQUET: Final[Path] = PROCESSED_DATA_DIR / "test_raw.parquet"

TRAIN_FEATURES_PARQUET: Final[Path] = PROCESSED_DATA_DIR / "train_features.parquet"
VAL_FEATURES_PARQUET: Final[Path] = PROCESSED_DATA_DIR / "val_features.parquet"
TEST_FEATURES_PARQUET: Final[Path] = PROCESSED_DATA_DIR / "test_features.parquet"

TRAIN_CLUSTERED_PARQUET: Final[Path] = PROCESSED_DATA_DIR / "train_clustered.parquet"
VAL_CLUSTERED_PARQUET: Final[Path] = PROCESSED_DATA_DIR / "val_clustered.parquet"
TEST_CLUSTERED_PARQUET: Final[Path] = PROCESSED_DATA_DIR / "test_clustered.parquet"

M1_AUDIT_REPORT_JSON: Final[Path] = M1_ARTIFACTS_DIR / "data_audit_report.json"
M1_PDF_MANIFEST_PARQUET: Final[Path] = M1_SYNTHETIC_PDF_DIR / "ground_truth_manifest.parquet"

# ---------------------------------------------------------------------------
# 2. Reproducibility, Hardware Budget & Split Proportions
# ---------------------------------------------------------------------------
SEED: Final[int] = 42
CPU_JOBS: Final[int] = 4
MAX_RAM_GB: Final[float] = 8.0
SUBSAMPLE_MAX_ROWS: Final[int] = 5000  # Cap for O(N^2) Silhouette, UMAP, and global SHAP

EXPECTED_UCI_ROWS: Final[int] = 30000
EXPECTED_UCI_COLS: Final[int] = 25

TRAIN_RATIO: Final[float] = 0.70  # 21,000 rows
VAL_RATIO: Final[float] = 0.15    # 4,500 rows
TEST_RATIO: Final[float] = 0.15   # 4,500 rows

# Official UCI Archive Direct URL (Dataset ID 350)
UCI_DIRECT_ZIP_URL: Final[str] = (
    "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip"
)

# ---------------------------------------------------------------------------
# 3. Canonical Column Contracts (23 Raw Predictors + 11 M1 Features)
# ---------------------------------------------------------------------------
ID_COL: Final[str] = "ID"
TARGET_COL: Final[str] = "target"

DEMOGRAPHIC_COLS: Final[list[str]] = [
    "LIMIT_BAL",
    "SEX",
    "EDUCATION",
    "MARRIAGE",
    "AGE",
]

# Standardized repayment status columns (PAY_0 in raw UCI is renamed to PAY_1)
# Reverse chronological index: 1 = Sep 2005 (newest), ..., 6 = Apr 2005 (oldest)
PAY_STATUS_COLS: Final[list[str]] = [
    "PAY_1",
    "PAY_2",
    "PAY_3",
    "PAY_4",
    "PAY_5",
    "PAY_6",
]

BILL_AMT_COLS: Final[list[str]] = [
    "BILL_AMT1",
    "BILL_AMT2",
    "BILL_AMT3",
    "BILL_AMT4",
    "BILL_AMT5",
    "BILL_AMT6",
]

PAY_AMT_COLS: Final[list[str]] = [
    "PAY_AMT1",
    "PAY_AMT2",
    "PAY_AMT3",
    "PAY_AMT4",
    "PAY_AMT5",
    "PAY_AMT6",
]

RAW_23_COLS: Final[list[str]] = (
    DEMOGRAPHIC_COLS + PAY_STATUS_COLS + BILL_AMT_COLS + PAY_AMT_COLS
)

# Chronological order (April 2005 [6] -> September 2005 [1]) for temporal math
CHRONO_PAY_STATUS_COLS: Final[list[str]] = list(reversed(PAY_STATUS_COLS))
CHRONO_BILL_AMT_COLS: Final[list[str]] = list(reversed(BILL_AMT_COLS))
CHRONO_PAY_AMT_COLS: Final[list[str]] = list(reversed(PAY_AMT_COLS))

CHRONO_MONTH_LABELS: Final[list[str]] = [
    "2005-04",
    "2005-05",
    "2005-06",
    "2005-07",
    "2005-08",
    "2005-09",
]

# M1 Engineered Behavioural Trajectory Features (11 columns)
M1_ENG_11_COLS: Final[list[str]] = [
    "util_mean_6m",
    "util_max_6m",
    "util_latest",
    "util_slope_6m",
    "bill_slope_6m",
    "pay_to_bill_mean_5m",
    "pay_to_bill_min_5m",
    "overlimit_month_count",
    "delinq_month_count",
    "max_pay_delay_6m",
    "delinq_streak_latest",
]

# ---------------------------------------------------------------------------
# 4. Category Cleaning & Domain Mapping Rules
# ---------------------------------------------------------------------------
# Undocumented EDUCATION codes {0, 5, 6} are consolidated into 4 ("Others")
EDUCATION_CLEAN_MAP: Final[dict[int, int]] = {
    0: 4,
    1: 1,  # Graduate school
    2: 2,  # University
    3: 3,  # High school
    4: 4,  # Others
    5: 4,  # Undocumented -> Others
    6: 4,  # Undocumented -> Others
}

# Undocumented MARRIAGE code {0} is consolidated into 3 ("Others")
MARRIAGE_CLEAN_MAP: Final[dict[int, int]] = {
    0: 3,  # Undocumented -> Others
    1: 1,  # Married
    2: 2,  # Single
    3: 3,  # Others
}

VALID_PAY_STATUS_CODES: Final[set[int]] = {-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9}

# ---------------------------------------------------------------------------
# 5. Runtime Gemini Extractor Settings (Module 4)
# ---------------------------------------------------------------------------
DEFAULT_GEMINI_MODEL_ID: Final[str] = os.getenv("GEMINI_MODEL_ID", "gemini-flash-lite-latest")
GEMINI_TEMPERATURE: Final[float] = 0.0
SYNTHETIC_PDF_SAMPLE_COUNT: Final[int] = 30


def ensure_directories() -> None:
    """Create all required project data and artifact directories if missing."""
    for folder in (
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        M1_ARTIFACTS_DIR,
        M1_SYNTHETIC_PDF_DIR,
        M2_ARTIFACTS_DIR,
        M2_PLOTS_DIR,
        M3_ARTIFACTS_DIR,
        M3_PLOTS_DIR,
        M4_ARTIFACTS_DIR,
        DOCS_DIR,
    ):
        folder.mkdir(parents=True, exist_ok=True)
