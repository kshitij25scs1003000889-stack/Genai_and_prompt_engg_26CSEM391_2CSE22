"""Module 2 (Member 2): Leakage-Safe RobustScaler Wrapper for Behavioural Trajectory Features.

Guards against Technical Trap #3 (Train/Validation/Test Data Leakage) and Outliers:
- Credit card billing and utilization data contain extreme right-skewed outliers
  (e.g., borrowers spending 150%+ of their credit limit or paying 5x a prior bill).
- Standard mean/variance scaling (`StandardScaler`) is distorted by extreme outliers,
  and `MinMaxScaler` squashes 99% of borrowers into a tiny band.
- `RobustScaler` centers each feature on its **median (50th percentile)** and divides
  by its **Interquartile Range (IQR = 75th percentile - 25th percentile)**, fitted
  STRICTLY on the 21,000 Training rows (`train_features.parquet`).
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:
    import joblib  # type: ignore[import-not-found]
except ImportError:
    joblib = None

try:
    from sklearn.preprocessing import RobustScaler as SklearnRobustScaler  # type: ignore[import-not-found]
except ImportError:
    SklearnRobustScaler = None

from src.config import M1_ENG_11_COLS, M2_ARTIFACTS_DIR

ROBUST_SCALER_PATH: Path = M2_ARTIFACTS_DIR / "robust_scaler.joblib"


class PureNumpyRobustScaler:
    """Exact drop-in implementation of scikit-learn's `RobustScaler(quantile_range=(25.0, 75.0))`
    using NumPy/SciPy when scikit-learn is not installed in a container environment.
    """

    def __init__(self) -> None:
        self.center_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None
        self.feature_names_in_: list[str] | None = None

    def fit(self, X: pd.DataFrame | np.ndarray) -> PureNumpyRobustScaler:
        if isinstance(X, pd.DataFrame):
            self.feature_names_in_ = list(X.columns)
            arr = X.to_numpy(dtype=np.float64)
        else:
            arr = np.asarray(X, dtype=np.float64)

        self.center_ = np.median(arr, axis=0)
        q25, q75 = np.percentile(arr, [25.0, 75.0], axis=0)
        iqr = q75 - q25
        # Just like sklearn.preprocessing.RobustScaler: if IQR == 0.0 (constant/sparse column),
        # set scale_ = 1.0 so we never divide by zero.
        self.scale_ = np.where(np.isclose(iqr, 0.0), 1.0, iqr)
        return self

    def transform(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        if self.center_ is None or self.scale_ is None:
            raise RuntimeError("RobustScaler must be fitted on Training data before calling transform().")
        arr = X.to_numpy(dtype=np.float64) if isinstance(X, pd.DataFrame) else np.asarray(X, dtype=np.float64)
        scaled = (arr - self.center_) / self.scale_
        return scaled.astype(np.float32)

    def fit_transform(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)

    def inverse_transform(self, X_scaled: np.ndarray) -> np.ndarray:
        if self.center_ is None or self.scale_ is None:
            raise RuntimeError("RobustScaler must be fitted before calling inverse_transform().")
        arr = np.asarray(X_scaled, dtype=np.float64)
        return ((arr * self.scale_) + self.center_).astype(np.float32)


def save_artifact(obj: Any, path: Path) -> None:
    """Persist a model or scaler artifact to disk via joblib (if installed) or pickle."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if joblib is not None:
        joblib.dump(obj, path)
    else:
        with path.open("wb") as f:
            pickle.dump(obj, f)


def load_artifact(path: Path) -> Any:
    """Load a persisted model or scaler artifact from disk."""
    if not path.exists():
        raise FileNotFoundError(f"Artifact file not found: {path}")
    if joblib is not None:
        return joblib.load(path)
    with path.open("rb") as f:
        return pickle.load(f)


def fit_behavioural_robust_scaler(
    train_df: pd.DataFrame,
    feature_cols: list[str] = M1_ENG_11_COLS,
    save_path: Path | None = ROBUST_SCALER_PATH,
) -> Any:
    """Fit a RobustScaler strictly on the Training set's 11 behavioural trajectory features.

    Never pass Validation or Test DataFrames to this function!
    """
    missing = [c for c in feature_cols if c not in train_df.columns]
    if missing:
        raise ValueError(f"Training DataFrame is missing behavioural columns: {missing}")

    X_train = train_df[feature_cols].astype(np.float64)
    scaler = (
        SklearnRobustScaler(quantile_range=(25.0, 75.0))
        if SklearnRobustScaler is not None
        else PureNumpyRobustScaler()
    )
    scaler.fit(X_train)

    if save_path is not None:
        save_artifact(scaler, save_path)

    return scaler


def transform_behavioural_features(
    df: pd.DataFrame,
    scaler: Any,
    feature_cols: list[str] = M1_ENG_11_COLS,
) -> np.ndarray:
    """Transform any DataFrame (Train, Val, Test, or 1-row Streamlit input) using the
    already-fitted Training `RobustScaler`. Returns a `float32` NumPy matrix of shape `(N, 11)`.
    """
    missing = [c for c in feature_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Input DataFrame is missing behavioural columns: {missing}")

    X = df[feature_cols].astype(np.float64)
    scaled = scaler.transform(X)
    return np.asarray(scaled, dtype=np.float32)
