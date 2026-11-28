"""Module 3 (Member 3): Post-Hoc Probability Calibration & Threshold Optimization on Validation Set.

Guards against:
- Technical Trap #6 (Class Imbalance ~22.1% Default Rate):
  Trains unweighted base models so raw log-odds reflect the true ~22.12% population prior,
  applies post-hoc probability calibration (Platt Sigmoid vs. Isotonic Regression) strictly
  on the held-out Validation set (`val_clustered.parquet`), and tunes the classification
  decision threshold on Validation to maximize F1-score.
- Technical Trap #7 (Calibration vs. TreeSHAP Compatibility):
  Instead of wrapping the tree model inside a deprecated `CalibratedClassifierCV(cv='prefit')`
  black box that breaks `shap.TreeExplainer`, we keep `base_booster.joblib` completely intact
  (outputting raw log-odds margins `z` for exact additive TreeSHAP explanations) and persist
  a lightweight, monotonic `PostHocCalibrator` (`calibrated_classifier.joblib`) fitted on
  Validation predictions that maps `base_booster` predictions -> calibrated probabilities.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize

try:
    from sklearn.isotonic import IsotonicRegression as SklearnIsotonic  # type: ignore[import-not-found]
except ImportError:
    SklearnIsotonic = None

from src.config import M3_ARTIFACTS_DIR, M3_PLOTS_DIR

BASE_BOOSTER_PATH: Path = M3_ARTIFACTS_DIR / "base_booster.joblib"
CALIBRATED_CLASSIFIER_PATH: Path = M3_ARTIFACTS_DIR / "calibrated_classifier.joblib"
MODEL_METADATA_JSON: Path = M3_ARTIFACTS_DIR / "model_metadata.json"
CALIBRATION_PLOT_PATH: Path = M3_PLOTS_DIR / "calibration_reliability_curve.png"


def sigmoid(z: np.ndarray) -> np.ndarray:
    """Numerically stable logistic sigmoid mapping log-odds `z` to probability in `(0, 1)`."""
    z_clip = np.clip(np.asarray(z, dtype=np.float64), -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-z_clip))


def prob_to_log_odds(p: np.ndarray) -> np.ndarray:
    """Numerically stable logit mapping probability `p` in `(0, 1)` to raw log-odds."""
    p_clip = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(p_clip / (1.0 - p_clip))


def extract_raw_log_odds(base_model: Any, X: np.ndarray) -> np.ndarray:
    """Extract raw uncalibrated log-odds margin `z` from any fitted classifier
    (LightGBM, XGBoost, LogisticRegression, or fallback booster).
    """
    arr = np.asarray(X, dtype=np.float32)
    if hasattr(base_model, "predict_raw_margin"):
        return np.asarray(base_model.predict_raw_margin(arr), dtype=np.float64)
    if hasattr(base_model, "decision_function"):
        return np.asarray(base_model.decision_function(arr), dtype=np.float64)
    if hasattr(base_model, "predict_proba"):
        probs = np.asarray(base_model.predict_proba(arr), dtype=np.float64)
        p1 = probs[:, 1] if probs.ndim == 2 else probs.ravel()
        return prob_to_log_odds(p1)
    raise TypeError(f"Unsupported base_model type for log-odds extraction: {type(base_model)}")


def compute_brier_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Compute Brier Score `mean((y_prob - y_true)^2)` (lower is better; 0.0 is perfect)."""
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_prob, dtype=np.float64).ravel()
    return float(np.mean((yp - yt) ** 2))


def _pav_isotonic_fit(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pool-Adjacent-Violators (PAV) algorithm for monotonic non-decreasing Isotonic Regression.

    Used when scikit-learn's `IsotonicRegression` is not installed in a container environment.
    """
    order = np.argsort(x, kind="mergesort")
    x_sorted = x[order].astype(np.float64)
    y_sorted = y[order].astype(np.float64)

    # Collapse exact ties in x_sorted first
    unique_x, inv_idx = np.unique(x_sorted, return_inverse=True)
    weights = np.bincount(inv_idx).astype(np.float64)
    sums = np.bincount(inv_idx, weights=y_sorted).astype(np.float64)
    means = sums / weights

    # Pool Adjacent Violators block merging
    blocks: list[list[float]] = [
        [float(unique_x[i]), float(unique_x[i]), float(means[i]), float(weights[i])]
        for i in range(len(unique_x))
    ]
    i = 0
    while i < len(blocks) - 1:
        if blocks[i][2] > blocks[i + 1][2]:
            tot_w = blocks[i][3] + blocks[i + 1][3]
            merged_mean = (blocks[i][2] * blocks[i][3] + blocks[i + 1][2] * blocks[i + 1][3]) / tot_w
            blocks[i] = [blocks[i][0], blocks[i + 1][1], merged_mean, tot_w]
            blocks.pop(i + 1)
            if i > 0:
                i -= 1
        else:
            i += 1

    # Reconstruct fitted non-decreasing y values at each unique_x knot
    knot_x = np.empty(len(blocks) * 2, dtype=np.float64)
    knot_y = np.empty(len(blocks) * 2, dtype=np.float64)
    for idx_b, b in enumerate(blocks):
        knot_x[2 * idx_b] = b[0]
        knot_x[2 * idx_b + 1] = b[1]
        knot_y[2 * idx_b] = b[2]
        knot_y[2 * idx_b + 1] = b[2]

    return knot_x, np.clip(knot_y, 1e-5, 1.0 - 1e-5)


class PlattSigmoidCalibrator:
    """Monotonic Platt Scaling (`P(y=1|z) = sigmoid(a * z + b)`) fitted on Validation log-odds `z`.

    Enforces `a > 0` so the mapping from raw log-odds `z` to calibrated probability is
    strictly monotonic increasing, preserving 100% of ROC-AUC / PR-AUC rankings and ensuring
    positive TreeSHAP log-odds bars always correspond to higher calibrated default probability.
    """

    def __init__(self) -> None:
        self.a_: float = 1.0
        self.b_: float = 0.0

    def fit(self, raw_log_odds: np.ndarray, y_val: np.ndarray) -> PlattSigmoidCalibrator:
        z = np.asarray(raw_log_odds, dtype=np.float64).ravel()
        y = np.asarray(y_val, dtype=np.float64).ravel()

        def neg_log_likelihood(params: np.ndarray) -> float:
            a, b = float(params[0]), float(params[1])
            p = sigmoid(a * z + b)
            p_clip = np.clip(p, 1e-12, 1.0 - 1e-12)
            return -float(np.mean(y * np.log(p_clip) + (1.0 - y) * np.log(1.0 - p_clip)))

        res = minimize(
            neg_log_likelihood,
            x0=np.array([1.0, 0.0], dtype=np.float64),
            bounds=[(0.05, 10.0), (-10.0, 10.0)],
            method="L-BFGS-B",
        )
        self.a_ = float(res.x[0])
        self.b_ = float(res.x[1])
        return self

    def transform(self, raw_log_odds: np.ndarray) -> np.ndarray:
        z = np.asarray(raw_log_odds, dtype=np.float64).ravel()
        return sigmoid(self.a_ * z + self.b_).astype(np.float32)


class IsotonicCalibrator:
    """Monotonic non-decreasing Isotonic Regression calibrator fitted on Validation log-odds."""

    def __init__(self) -> None:
        self._sklearn_iso: Any = None
        self._knot_x: np.ndarray | None = None
        self._knot_y: np.ndarray | None = None

    def fit(self, raw_log_odds: np.ndarray, y_val: np.ndarray) -> IsotonicCalibrator:
        z = np.asarray(raw_log_odds, dtype=np.float64).ravel()
        y = np.asarray(y_val, dtype=np.float64).ravel()
        if SklearnIsotonic is not None:
            iso = SklearnIsotonic(y_min=1e-5, y_max=1.0 - 1e-5, out_of_bounds="clip")
            iso.fit(z, y)
            self._sklearn_iso = iso
        else:
            self._knot_x, self._knot_y = _pav_isotonic_fit(z, y)
        return self

    def transform(self, raw_log_odds: np.ndarray) -> np.ndarray:
        z = np.asarray(raw_log_odds, dtype=np.float64).ravel()
        if self._sklearn_iso is not None:
            return np.asarray(self._sklearn_iso.transform(z), dtype=np.float32)
        if self._knot_x is None or self._knot_y is None:
            raise RuntimeError("IsotonicCalibrator must be fitted before transform().")
        return np.interp(z, self._knot_x, self._knot_y).astype(np.float32)


class PostHocCalibratedClassifier:
    """Production wrapper pairing the frozen `base_booster` with the winning monotonic
    calibrator (`PlattSigmoidCalibrator` or `IsotonicCalibrator`) and optimal Validation threshold.
    """

    def __init__(
        self,
        base_booster: Any,
        calibrator: Any,
        method_name: str,
        feature_cols: list[str],
        optimal_threshold: float = 0.50,
    ) -> None:
        self.base_booster = base_booster
        self.calibrator = calibrator
        self.method_name = method_name
        self.feature_cols = list(feature_cols)
        self.optimal_threshold = float(optimal_threshold)

    def predict_raw_log_odds(self, X: Any) -> np.ndarray:
        arr = X[self.feature_cols].to_numpy(dtype=np.float32) if hasattr(X, "__getitem__") and hasattr(X, "columns") else np.asarray(X, dtype=np.float32)
        return extract_raw_log_odds(self.base_booster, arr)

    def predict_proba(self, X: Any) -> np.ndarray:
        z = self.predict_raw_log_odds(X)
        p1 = np.clip(self.calibrator.transform(z), 1e-6, 1.0 - 1e-6)
        p0 = 1.0 - p1
        return np.column_stack([p0, p1]).astype(np.float32)

    def predict(self, X: Any, threshold: float | None = None) -> np.ndarray:
        thresh = self.optimal_threshold if threshold is None else float(threshold)
        probs = self.predict_proba(X)[:, 1]
        return (probs >= thresh).astype(np.int32)


def find_optimal_f1_threshold(
    y_val: np.ndarray,
    val_probs: np.ndarray,
) -> tuple[float, float]:
    """Grid-search thresholds in `[0.15, 0.75]` on the Validation set to maximize F1-Score
    under the ~22.12% class imbalance (Technical Trap #6).
    """
    yt = np.asarray(y_val, dtype=np.int32).ravel()
    yp = np.asarray(val_probs, dtype=np.float64).ravel()

    best_thresh = 0.50
    best_f1 = -1.0

    for t in np.linspace(0.15, 0.75, 121):
        preds = (yp >= t).astype(np.int32)
        tp = int(np.sum((preds == 1) & (yt == 1)))
        fp = int(np.sum((preds == 1) & (yt == 0)))
        fn = int(np.sum((preds == 0) & (yt == 1)))
        denom = 2 * tp + fp + fn
        f1 = float(2 * tp) / denom if denom > 0 else 0.0
        if f1 > best_f1:
            best_f1 = f1
            best_thresh = float(round(t, 4))

    return best_thresh, round(best_f1, 4)


def generate_calibration_reliability_plot(
    y_val: np.ndarray,
    uncal_probs: np.ndarray,
    platt_probs: np.ndarray,
    iso_probs: np.ndarray,
    plot_path: Path = CALIBRATION_PLOT_PATH,
    n_bins: int = 10,
) -> None:
    """Plot reliability diagram (predicted probability vs observed fraction of defaults) on Validation."""
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    yt = np.asarray(y_val, dtype=np.float64).ravel()

    fig, ax = plt.subplots(figsize=(7.6, 5.4), dpi=160)
    ax.plot([0.0, 1.0], [0.0, 1.0], linestyle="--", color="#64748B", label="Perfectly Calibrated (Diagonal)")

    series_list = [
        ("Uncalibrated Raw Sigmoid", uncal_probs, "#DC2626", "o"),
        ("Platt Sigmoid Calibrated", platt_probs, "#1D4ED8", "s"),
        ("Isotonic Calibrated", iso_probs, "#059669", "^"),
    ]

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    for label, probs, color, marker in series_list:
        brier = compute_brier_score(yt, probs)
        bin_ids = np.digitize(probs, bins) - 1
        bin_ids = np.clip(bin_ids, 0, n_bins - 1)
        mean_pred: list[float] = []
        frac_pos: list[float] = []
        for b in range(n_bins):
            mask = bin_ids == b
            if np.sum(mask) >= 10:
                mean_pred.append(float(np.mean(probs[mask])))
                frac_pos.append(float(np.mean(yt[mask])))
        ax.plot(
            mean_pred,
            frac_pos,
            marker=marker,
            linewidth=1.8,
            color=color,
            label=f"{label} (Brier = {brier:.4f})",
        )

    ax.set_title("Validation Reliability Curve: Uncalibrated vs. Platt Sigmoid vs. Isotonic", fontsize=11, fontweight="bold")
    ax.set_xlabel("Mean Predicted Default Probability (Bin Average)")
    ax.set_ylabel("Observed Empirical Default Rate (Fraction of Positives)")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.legend(loc="upper left", fontsize=9, frameon=True)
    ax.grid(True, linestyle="--", alpha=0.3)
    fig.tight_layout()
    fig.savefig(plot_path)
    plt.close(fig)


def compare_and_fit_calibrator(
    base_booster: Any,
    X_val: np.ndarray,
    y_val: np.ndarray,
    feature_cols: list[str],
    plot_path: Path = CALIBRATION_PLOT_PATH,
) -> tuple[PostHocCalibratedClassifier, dict[str, Any]]:
    """Compare Uncalibrated, Platt Sigmoid, and Isotonic Regression on the held-out Validation set,
    select the calibrator with the best Validation Brier score & rank preservation, tune the
    optimal F1 threshold on Validation, and return the `PostHocCalibratedClassifier`.
    """
    raw_z_val = extract_raw_log_odds(base_booster, X_val)
    uncal_probs = sigmoid(raw_z_val)

    platt_cal = PlattSigmoidCalibrator().fit(raw_z_val, y_val)
    platt_probs = platt_cal.transform(raw_z_val)

    iso_cal = IsotonicCalibrator().fit(raw_z_val, y_val)
    iso_probs = iso_cal.transform(raw_z_val)

    brier_uncal = compute_brier_score(y_val, uncal_probs)
    brier_platt = compute_brier_score(y_val, platt_probs)
    brier_iso = compute_brier_score(y_val, iso_probs)

    generate_calibration_reliability_plot(
        y_val, uncal_probs, platt_probs, iso_probs, plot_path=plot_path
    )

    # Prefer Platt Sigmoid when its Brier score is within 0.0015 of Isotonic because Platt
    # is strictly monotonic (zero flat steps/ties in probability) and never overfits small bins;
    # otherwise choose whichever achieves the lowest Validation Brier score.
    if brier_platt <= brier_iso + 0.0015:
        chosen_cal = platt_cal
        chosen_name = "platt_sigmoid"
        chosen_val_probs = platt_probs
        chosen_brier = brier_platt
    else:
        chosen_cal = iso_cal
        chosen_name = "isotonic"
        chosen_val_probs = iso_probs
        chosen_brier = brier_iso

    opt_thresh, opt_val_f1 = find_optimal_f1_threshold(y_val, chosen_val_probs)

    wrapped = PostHocCalibratedClassifier(
        base_booster=base_booster,
        calibrator=chosen_cal,
        method_name=chosen_name,
        feature_cols=feature_cols,
        optimal_threshold=opt_thresh,
    )

    cal_summary: dict[str, Any] = {
        "validation_brier_uncalibrated": round(brier_uncal, 5),
        "validation_brier_platt_sigmoid": round(brier_platt, 5),
        "validation_brier_isotonic": round(brier_iso, 5),
        "selected_calibration_method": chosen_name,
        "selected_validation_brier": round(chosen_brier, 5),
        "platt_parameters": {"a": round(platt_cal.a_, 5), "b": round(platt_cal.b_, 5)},
        "optimal_validation_f1_threshold": opt_thresh,
        "optimal_validation_f1_score": opt_val_f1,
    }
    return wrapped, cal_summary
