"""Shared fixtures and memory-hygiene helpers for the automated test suite."""

from __future__ import annotations

import tracemalloc
from typing import Any, Callable

import numpy as np
import pandas as pd

from src.config import SEED


def generate_synthetic_uci_raw_df(n_rows: int = 1000, seed: int = SEED) -> pd.DataFrame:
    """Create a realistic synthetic UCI Credit Card DataFrame (including undocumented codes & PAY_0)
    for fast unit testing of M1 schema cleaning, duplicate auditing, and stratified splitting.
    """
    rng = np.random.default_rng(seed)
    n_pos = int(round(n_rows * 0.2212))
    targets = np.array([1] * n_pos + [0] * (n_rows - n_pos), dtype=np.int32)
    rng.shuffle(targets)

    df = pd.DataFrame(
        {
            "ID": np.arange(1, n_rows + 1, dtype=np.int32),
            "LIMIT_BAL": rng.choice(
                [20000, 50000, 100000, 200000, 500000], size=n_rows
            ).astype(np.float32),
            "SEX": rng.choice([1, 2], size=n_rows),
            # Include undocumented EDUCATION codes 0, 5, 6
            "EDUCATION": rng.choice(
                [0, 1, 2, 3, 4, 5, 6],
                size=n_rows,
                p=[0.01, 0.34, 0.46, 0.16, 0.01, 0.01, 0.01],
            ),
            # Include undocumented MARRIAGE code 0
            "MARRIAGE": rng.choice(
                [0, 1, 2, 3], size=n_rows, p=[0.01, 0.45, 0.52, 0.02]
            ),
            "AGE": rng.integers(21, 75, size=n_rows),
            # Raw UCI uses PAY_0 for September 2005
            "PAY_0": rng.choice(
                [-2, -1, 0, 1, 2, 3],
                size=n_rows,
                p=[0.10, 0.20, 0.50, 0.10, 0.08, 0.02],
            ),
            "PAY_2": rng.choice([-2, -1, 0, 1, 2, 3], size=n_rows),
            "PAY_3": rng.choice([-2, -1, 0, 1, 2, 3], size=n_rows),
            "PAY_4": rng.choice([-2, -1, 0, 1, 2, 3], size=n_rows),
            "PAY_5": rng.choice([-2, -1, 0, 1, 2, 3], size=n_rows),
            "PAY_6": rng.choice([-2, -1, 0, 1, 2, 3], size=n_rows),
            "BILL_AMT1": rng.uniform(-500.0, 150000.0, size=n_rows).round(0),
            "BILL_AMT2": rng.uniform(-500.0, 150000.0, size=n_rows).round(0),
            "BILL_AMT3": rng.uniform(-500.0, 150000.0, size=n_rows).round(0),
            "BILL_AMT4": rng.uniform(-500.0, 150000.0, size=n_rows).round(0),
            "BILL_AMT5": rng.uniform(-500.0, 150000.0, size=n_rows).round(0),
            "BILL_AMT6": rng.uniform(-500.0, 150000.0, size=n_rows).round(0),
            "PAY_AMT1": rng.uniform(0.0, 50000.0, size=n_rows).round(0),
            "PAY_AMT2": rng.uniform(0.0, 50000.0, size=n_rows).round(0),
            "PAY_AMT3": rng.uniform(0.0, 50000.0, size=n_rows).round(0),
            "PAY_AMT4": rng.uniform(0.0, 50000.0, size=n_rows).round(0),
            "PAY_AMT5": rng.uniform(0.0, 50000.0, size=n_rows).round(0),
            "PAY_AMT6": rng.uniform(0.0, 50000.0, size=n_rows).round(0),
            "default.payment.next.month": targets,
        }
    )

    # Inject up to 3 exact duplicate feature rows (with distinct IDs) when n_rows >= 4
    dup_indices = [idx for idx in (1, 2, 3) if idx < n_rows]
    for dup_row_idx in dup_indices:
        for col in df.columns:
            if col not in {"ID", "default.payment.next.month"}:
                df.loc[dup_row_idx, col] = df.loc[0, col]

    return df


def run_with_peak_ram_mb(
    func: Callable[..., Any], *args: Any, **kwargs: Any
) -> tuple[Any, float]:
    """Execute `func(*args, **kwargs)` under tracemalloc and return (result, peak_allocated_mb)."""
    tracemalloc.start()
    try:
        result = func(*args, **kwargs)
        _, peak_bytes = tracemalloc.get_traced_memory()
        peak_mb = peak_bytes / (1024.0 * 1024.0)
        return result, peak_mb
    finally:
        tracemalloc.stop()
