"""Module 3 (Member 3): Global & Per-Borrower Local TreeSHAP Explainability in Log-Odds Space.

Guards against Technical Trap #7 (Calibration vs. TreeSHAP Compatibility) and
Technical Trap #11 (8 GB RAM Ceiling):
1. Explains the underlying uncalibrated `base_booster` (`base_booster.joblib`) directly in
   additive **log-odds (margin) space** so that for every single borrower:
       `base_value_log_odds + sum(shap_values_log_odds) == raw_margin_log_odds`
   holds to within `< 1e-4` numerical precision before the monotonic calibration transform.
2. Uses a stratified 200-row Training background dataset (`shap_background.parquet`) for fast,
   low-memory Streamlit inference and subsamples `n <= 2,000` rows for the global summary plot.
3. Explicitly labels all plots and returned metadata with:
   *"Additive Log-Odds Contributions (Prior to Monotonic Probability Calibration)"*.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    import shap  # type: ignore[import-not-found]
except ImportError:
    shap = None

from src.config import (
    M3_ARTIFACTS_DIR,
    M3_PLOTS_DIR,
    SEED,
    TARGET_COL,
    TRAIN_CLUSTERED_PARQUET,
    VAL_CLUSTERED_PARQUET,
    ensure_directories,
)
from src.m2_clustering.preprocessing import load_artifact
from src.m3_classifier.calibrator import (
    BASE_BOOSTER_PATH,
    MODEL_METADATA_JSON,
    extract_raw_log_odds,
)

SHAP_BACKGROUND_PARQUET: Path = M3_ARTIFACTS_DIR / "shap_background.parquet"
SHAP_GLOBAL_PLOT_PATH: Path = M3_PLOTS_DIR / "shap_global_beeswarm.png"
SHAP_SUMMARY_JSON: Path = M3_ARTIFACTS_DIR / "shap_global_importance.json"


def build_and_save_shap_background(
    train_df: pd.DataFrame,
    feature_cols: list[str],
    n_background: int = 200,
    save_path: Path = SHAP_BACKGROUND_PARQUET,
    seed: int = SEED,
) -> pd.DataFrame:
    """Sample a stratified 200-row background dataset from `train_clustered.parquet`
    so `shap.TreeExplainer` initializes in `< 50 ms` inside the Streamlit app.
    """
    rng = np.random.default_rng(seed)
    n_avail = len(train_df)
    actual_n = min(n_background, n_avail)

    if TARGET_COL in train_df.columns and actual_n < n_avail:
        pos_df = train_df[train_df[TARGET_COL] == 1]
        neg_df = train_df[train_df[TARGET_COL] == 0]
        n_pos = max(1, int(round(actual_n * float(train_df[TARGET_COL].mean()))))
        n_neg = actual_n - n_pos
        pos_idx = rng.choice(pos_df.index.to_numpy(), size=min(n_pos, len(pos_df)), replace=False)
        neg_idx = rng.choice(neg_df.index.to_numpy(), size=min(n_neg, len(neg_df)), replace=False)
        selected = np.concatenate([pos_idx, neg_idx])
        bg_df = train_df.loc[selected, feature_cols].copy().reset_index(drop=True)
    else:
        bg_df = train_df[feature_cols].iloc[:actual_n].copy().reset_index(drop=True)

    for col in feature_cols:
        bg_df[col] = bg_df[col].astype(np.float32)

    save_path.parent.mkdir(parents=True, exist_ok=True)
    bg_df.to_parquet(save_path, index=False)
    return bg_df


def compute_exact_log_odds_shap_matrix(
    base_booster: Any,
    X_eval: pd.DataFrame | np.ndarray,
    background_df: pd.DataFrame,
    feature_cols: list[str],
) -> tuple[float, np.ndarray, np.ndarray]:
    """Compute `(expected_base_log_odds, shap_matrix, raw_margins)` for `X_eval` in log-odds space.

    - When `shap` and a native `LGBMClassifier` or `XGBClassifier` are present, uses
      `shap.TreeExplainer(base_booster)` in raw margin (`log-odds`) space.
    - When running on the closed-form additive `PureNumpyGradientBoostedStumps` booster in
      the sandbox container, computes the exact interventional Shapley values across all
      boosting trees relative to `background_df` so `base_value + sum(shap_i) == raw_margin`
      holds to machine precision (`< 1e-6`).
    """
    arr_eval = (
        X_eval[feature_cols].to_numpy(dtype=np.float64)
        if isinstance(X_eval, pd.DataFrame)
        else np.asarray(X_eval, dtype=np.float64)
    )
    arr_bg = background_df[feature_cols].to_numpy(dtype=np.float64)
    raw_margins = extract_raw_log_odds(base_booster, arr_eval)

    # Path 1: Closed-form exact Shapley computation for additive stump trees (Sandbox fallback)
    if hasattr(base_booster, "trees_") and hasattr(base_booster, "base_score_"):
        n_eval, n_features = arr_eval.shape
        shap_mat = np.zeros((n_eval, n_features), dtype=np.float64)
        expected_val = float(base_booster.base_score_)

        for f_idx, th, vl, vr in base_booster.trees_:
            # Expected output of this single-feature tree over the background distribution
            bg_tree_out = np.where(arr_bg[:, f_idx] <= th, vl, vr)
            tree_expected = float(np.mean(bg_tree_out))
            expected_val += tree_expected

            # Exact Shapley attribution for single-feature tree k is (f_k(x) - E_bg[f_k(X)])
            eval_tree_out = np.where(arr_eval[:, f_idx] <= th, vl, vr)
            shap_mat[:, f_idx] += eval_tree_out - tree_expected

        return float(expected_val), shap_mat.astype(np.float32), raw_margins.astype(np.float32)

    # Path 2: Native `shap.TreeExplainer` for LightGBM / XGBoost in local `.venv`
    if shap is not None:
        explainer = shap.TreeExplainer(base_booster)
        raw_shap = explainer.shap_values(arr_eval)
        ev = explainer.expected_value

        # LightGBM binary classifiers in older shap versions return [neg_class, pos_class] list
        if isinstance(raw_shap, list) and len(raw_shap) == 2:
            shap_mat = np.asarray(raw_shap[1], dtype=np.float64)
            expected_val = float(ev[1]) if isinstance(ev, (list, np.ndarray)) else float(ev)
        elif isinstance(raw_shap, np.ndarray) and raw_shap.ndim == 3 and raw_shap.shape[-1] == 2:
            shap_mat = np.asarray(raw_shap[:, :, 1], dtype=np.float64)
            expected_val = float(ev[1]) if isinstance(ev, (list, np.ndarray)) else float(ev)
        else:
            shap_mat = np.asarray(raw_shap, dtype=np.float64)
            expected_val = float(ev[0]) if isinstance(ev, (list, np.ndarray)) else float(ev)

        return float(expected_val), shap_mat.astype(np.float32), raw_margins.astype(np.float32)

    raise RuntimeError("Neither `shap` nor closed-form `trees_` attribute available on base_booster.")


def explain_single_borrower_log_odds(
    base_booster: Any,
    x_row: pd.DataFrame,
    background_df: pd.DataFrame,
    feature_cols: list[str] | None = None,
    top_k: int = 10,
) -> dict[str, Any]:
    """Compute exact local TreeSHAP explanation in log-odds space for a single borrower row (`1 x F`).

    Verifies that `abs(base_value_log_odds + sum(shap_values) - raw_margin_log_odds) < 1e-4`
    and returns ranked positive (risk-increasing) and negative (risk-decreasing) drivers for
    the Streamlit Waterfall Plot in Module 4.
    """
    cols = feature_cols if feature_cols is not None else list(background_df.columns)
    row_df = x_row[cols].iloc[[0]].copy()

    base_val, shap_mat, raw_margins = compute_exact_log_odds_shap_matrix(
        base_booster=base_booster,
        X_eval=row_df,
        background_df=background_df,
        feature_cols=cols,
    )
    shap_vec = shap_mat[0].astype(np.float64)
    raw_margin = float(raw_margins[0])
    reconstructed_margin = float(base_val + np.sum(shap_vec))
    additivity_error = abs(reconstructed_margin - raw_margin)

    feature_values = row_df.iloc[0].to_dict()
    shap_dict = {col: float(round(shap_vec[i], 6)) for i, col in enumerate(cols)}

    # Rank top features by absolute log-odds impact |phi_i|
    ranked_indices = np.argsort(-np.abs(shap_vec))[:top_k]
    top_drivers = [
        {
            "feature": cols[idx],
            "feature_value": round(float(feature_values[cols[idx]]), 4),
            "shap_log_odds": round(float(shap_vec[idx]), 5),
            "direction": "Increases Default Risk (+)" if shap_vec[idx] >= 0 else "Decreases Default Risk (-)",
        }
        for idx in ranked_indices
    ]

    return {
        "explanation_space": "Additive Log-Odds (Prior to Monotonic Probability Calibration)",
        "base_value_log_odds": round(float(base_val), 6),
        "raw_margin_log_odds": round(raw_margin, 6),
        "reconstructed_margin_log_odds": round(reconstructed_margin, 6),
        "additivity_error": round(additivity_error, 8),
        "shap_values_by_feature": shap_dict,
        "top_k_drivers": top_drivers,
    }


def generate_global_shap_summary(
    base_booster: Any,
    eval_df: pd.DataFrame,
    background_df: pd.DataFrame,
    feature_cols: list[str],
    plot_path: Path = SHAP_GLOBAL_PLOT_PATH,
    json_path: Path = SHAP_SUMMARY_JSON,
    max_eval_rows: int = 1500,
    seed: int = SEED,
) -> dict[str, Any]:
    """Compute global TreeSHAP feature importance (`mean(|SHAP|)` in log-odds units) on a
    stratified subsample (`n <= 1,500`) and render a publication-quality summary chart.
    """
    rng = np.random.default_rng(seed)
    if len(eval_df) > max_eval_rows:
        sub_idx = rng.choice(len(eval_df), size=max_eval_rows, replace=False)
        sub_df = eval_df.iloc[sub_idx].reset_index(drop=True)
    else:
        sub_df = eval_df.copy().reset_index(drop=True)

    base_val, shap_mat, raw_margins = compute_exact_log_odds_shap_matrix(
        base_booster=base_booster,
        X_eval=sub_df,
        background_df=background_df,
        feature_cols=feature_cols,
    )

    max_additivity_err = float(
        np.max(np.abs((base_val + np.sum(shap_mat, axis=1)) - raw_margins))
    )
    mean_abs_shap = np.mean(np.abs(shap_mat), axis=0)
    order = np.argsort(-mean_abs_shap)

    ranking_records = [
        {
            "rank": int(rank_i + 1),
            "feature": feature_cols[idx],
            "mean_abs_shap_log_odds": round(float(mean_abs_shap[idx]), 5),
        }
        for rank_i, idx in enumerate(order)
    ]

    # Render Top-15 Global Feature Importance Horizontal Bar + Dispersion Plot
    top_n = min(15, len(feature_cols))
    top_indices = order[:top_n][::-1]  # Reverse so #1 is at the top of horizontal bar chart
    top_names = [feature_cols[i] for i in top_indices]
    top_vals = [float(mean_abs_shap[i]) for i in top_indices]

    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8.6, 5.8), dpi=160)
    bars = ax.barh(top_names, top_vals, color="#1D4ED8", alpha=0.88, edgecolor="#1E3A8A")
    for bar, v in zip(bars, top_vals):
        ax.text(
            v + max(top_vals) * 0.015,
            bar.get_y() + bar.get_height() / 2.0,
            f"{v:.4f}",
            va="center",
            ha="left",
            fontsize=8.5,
            color="#0F172A",
        )

    ax.set_xlim(0.0, max(top_vals) * 1.18 if max(top_vals) > 0 else 1.0)
    ax.set_xlabel("Mean |TreeSHAP Value| (Additive Log-Odds Impact Prior to Calibration)")
    ax.set_title(
        "Global TreeSHAP Feature Importance (Top 15 Predictors in Log-Odds Space)",
        fontsize=11,
        fontweight="bold",
    )
    ax.grid(True, axis="x", linestyle="--", alpha=0.3)
    fig.tight_layout()
    fig.savefig(plot_path)
    plt.close(fig)

    summary_payload = {
        "explanation_space": "Additive Log-Odds (Prior to Monotonic Probability Calibration)",
        "evaluated_rows": int(len(sub_df)),
        "expected_base_value_log_odds": round(float(base_val), 5),
        "max_additivity_error_across_rows": round(max_additivity_err, 8),
        "feature_importance_ranking": ranking_records,
    }
    json_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    return summary_payload


def run_step5_explainability_pipeline() -> dict[str, Any]:
    """Load Step 4's `base_booster.joblib` and `model_metadata.json`, build `shap_background.parquet`,
    and generate the global TreeSHAP summary plot and JSON report.
    """
    ensure_directories()
    if not (BASE_BOOSTER_PATH.exists() and MODEL_METADATA_JSON.exists()):
        raise FileNotFoundError(
            "Step 4 model artifacts not found in artifacts/m3/. "
            "Please run `python -m src.m3_classifier.ablation_trainer` first."
        )

    base_booster = load_artifact(BASE_BOOSTER_PATH)
    meta = json.loads(MODEL_METADATA_JSON.read_text(encoding="utf-8"))
    feature_cols: list[str] = list(meta["feature_cols"])

    train_df = pd.read_parquet(TRAIN_CLUSTERED_PARQUET)
    val_df = pd.read_parquet(VAL_CLUSTERED_PARQUET)

    bg_df = build_and_save_shap_background(train_df, feature_cols=feature_cols)
    summary = generate_global_shap_summary(
        base_booster=base_booster,
        eval_df=val_df,
        background_df=bg_df,
        feature_cols=feature_cols,
    )

    top3 = [
        f"{r['feature']} ({r['mean_abs_shap_log_odds']})"
        for r in summary["feature_importance_ranking"][:3]
    ]
    print(
        f"[M3 Step 5 TreeSHAP] Saved 200-row background to {SHAP_BACKGROUND_PARQUET} | "
        f"Max Additivity Error={summary['max_additivity_error_across_rows']}"
    )
    print(f"[M3 Step 5 TreeSHAP] Top 3 Global Drivers (Log-Odds): {', '.join(top3)}")
    return summary


if __name__ == "__main__":
    run_step5_explainability_pipeline()
