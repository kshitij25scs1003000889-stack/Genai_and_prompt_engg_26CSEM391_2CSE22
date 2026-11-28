"""Module 3 (Member 3): Supervised Default-Risk Classifier & 3-Stage Ablation Trainer.

Supervisor Decision (Gate 5 — Option 2 Locked):
- To uphold fair-lending principles while keeping the 23-field UI schema intact,
  protected attributes `SEX` and `MARRIAGE` are neutralized (excluded from the active
  production classifier splits) so gender or marital status never alter a borrower's
  predicted default risk.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize

try:
    from sklearn.linear_model import LogisticRegression as SklearnLogReg  # type: ignore[import-not-found]
    from sklearn.metrics import (  # type: ignore[import-not-found]
        average_precision_score as sklearn_pr_auc,
        f1_score as sklearn_f1,
        roc_auc_score as sklearn_roc_auc,
    )
    from sklearn.pipeline import Pipeline as SklearnPipeline  # type: ignore[import-not-found]
    from sklearn.preprocessing import RobustScaler as SklearnRobustScaler  # type: ignore[import-not-found]
except ImportError:
    SklearnLogReg = None
    sklearn_pr_auc = None
    sklearn_f1 = None
    sklearn_roc_auc = None
    SklearnPipeline = None
    SklearnRobustScaler = None

try:
    from lightgbm import LGBMClassifier  # type: ignore[import-not-found]
except ImportError:
    LGBMClassifier = None

try:
    from xgboost import XGBClassifier  # type: ignore[import-not-found]
except ImportError:
    XGBClassifier = None

from src.config import (
    CPU_JOBS,
    M1_ENG_11_COLS,
    M3_ARTIFACTS_DIR,
    RAW_23_COLS,
    SEED,
    TARGET_COL,
    TEST_CLUSTERED_PARQUET,
    TRAIN_CLUSTERED_PARQUET,
    VAL_CLUSTERED_PARQUET,
    ensure_directories,
)
from src.m2_clustering.preprocessing import PureNumpyRobustScaler, save_artifact
from src.m3_classifier.calibrator import (
    BASE_BOOSTER_PATH,
    CALIBRATED_CLASSIFIER_PATH,
    MODEL_METADATA_JSON,
    compare_and_fit_calibrator,
    compute_brier_score,
    extract_raw_log_odds,
    find_optimal_f1_threshold,
    sigmoid,
)

ABLATION_RESULTS_JSON: Path = M3_ARTIFACTS_DIR / "ablation_results.json"
PROTECTED_FAIRNESS_COLS: set[str] = {"SEX", "MARRIAGE"}


def compute_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Compute Area Under the ROC Curve."""
    if sklearn_roc_auc is not None:
        return float(sklearn_roc_auc(y_true, y_score))
    yt = np.asarray(y_true, dtype=np.int32).ravel()
    ys = np.asarray(y_score, dtype=np.float64).ravel()
    pos_mask = yt == 1
    n_pos = int(np.sum(pos_mask))
    n_neg = len(yt) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(ys, kind="mergesort")
    sorted_scores = ys[order]
    ranks = np.empty(len(ys), dtype=np.float64)
    i = 0
    n = len(ys)
    while i < n:
        j = i
        while j + 1 < n and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        ranks[order[i : j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    u_stat = float(np.sum(ranks[pos_mask])) - (n_pos * (n_pos + 1)) / 2.0
    return float(u_stat / (n_pos * n_neg))


def compute_pr_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Compute Area Under the Precision-Recall Curve (Average Precision)."""
    if sklearn_pr_auc is not None:
        return float(sklearn_pr_auc(y_true, y_score))
    yt = np.asarray(y_true, dtype=np.int32).ravel()
    ys = np.asarray(y_score, dtype=np.float64).ravel()
    n_pos = int(np.sum(yt == 1))
    if n_pos == 0:
        return 0.0
    desc_order = np.argsort(-ys, kind="mergesort")
    yt_sorted = yt[desc_order]
    tps = np.cumsum(yt_sorted == 1).astype(np.float64)
    fps = np.cumsum(yt_sorted == 0).astype(np.float64)
    precision = tps / np.maximum(tps + fps, 1.0)
    recall = tps / float(n_pos)
    recall_prev = np.concatenate([[0.0], recall[:-1]])
    return float(np.sum((recall - recall_prev) * precision))


def compute_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute binary F1-score."""
    if sklearn_f1 is not None:
        return float(sklearn_f1(y_true, y_pred, zero_division=0))
    yt = np.asarray(y_true, dtype=np.int32).ravel()
    yp = np.asarray(y_pred, dtype=np.int32).ravel()
    tp = int(np.sum((yp == 1) & (yt == 1)))
    fp = int(np.sum((yp == 1) & (yt == 0)))
    fn = int(np.sum((yp == 0) & (yt == 1)))
    denom = 2 * tp + fp + fn
    return float(2 * tp) / denom if denom > 0 else 0.0


def evaluate_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.50,
) -> dict[str, float]:
    """Return ROC-AUC, PR-AUC, F1 (at `threshold`), and Brier Score."""
    preds = (np.asarray(y_prob) >= threshold).astype(np.int32)
    return {
        "roc_auc": round(compute_roc_auc(y_true, y_prob), 4),
        "pr_auc": round(compute_pr_auc(y_true, y_prob), 4),
        "f1_score": round(compute_f1(y_true, preds), 4),
        "brier_score": round(compute_brier_score(y_true, y_prob), 4),
        "threshold_used": round(float(threshold), 4),
    }


class PureSciPyLogisticBaseline:
    """L2-Regularized Logistic Regression fitted on RobustScaled features via SciPy L-BFGS-B."""

    def __init__(self, reg_lambda: float = 1.0) -> None:
        self.reg_lambda = float(reg_lambda)
        self.scaler = PureNumpyRobustScaler()
        self.coef_: np.ndarray | None = None
        self.intercept_: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> PureSciPyLogisticBaseline:
        X_sc = np.clip(self.scaler.fit_transform(X).astype(np.float64), -10.0, 10.0)
        yt = np.asarray(y, dtype=np.float64).ravel()
        n_samples, n_features = X_sc.shape

        def loss_and_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
            coef = w[:-1]
            b = w[-1]
            z = X_sc @ coef + b
            p = sigmoid(z)
            p_clip = np.clip(p, 1e-12, 1.0 - 1e-12)
            nll = -np.mean(yt * np.log(p_clip) + (1.0 - yt) * np.log(1.0 - p_clip))
            reg = 0.5 * (self.reg_lambda / n_samples) * float(np.sum(coef * coef))
            diff = (p - yt) / n_samples
            grad_coef = (X_sc.T @ diff) + (self.reg_lambda / n_samples) * coef
            grad_b = float(np.sum(diff))
            return float(nll + reg), np.concatenate([grad_coef, [grad_b]])

        init_w = np.zeros(n_features + 1, dtype=np.float64)
        p_bar = float(np.clip(np.mean(yt), 0.01, 0.99))
        init_w[-1] = float(np.log(p_bar / (1.0 - p_bar)))
        res = minimize(loss_and_grad, x0=init_w, jac=True, method="L-BFGS-B", options={"maxiter": 120})
        self.coef_ = res.x[:-1].astype(np.float64)
        self.intercept_ = float(res.x[-1])
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        assert self.coef_ is not None
        X_sc = np.clip(self.scaler.transform(X).astype(np.float64), -10.0, 10.0)
        return (X_sc @ self.coef_ + self.intercept_).astype(np.float64)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        p1 = sigmoid(self.decision_function(X)).astype(np.float32)
        return np.column_stack([1.0 - p1, p1])


class PureNumpyGradientBoostedStumps:
    """Deterministic Gradient Boosted Decision Trees in log-odds space (Sandbox fallback)."""

    def __init__(
        self,
        n_estimators: int = 60,
        learning_rate: float = 0.12,
        l2_leaf_reg: float = 5.0,
        colsample_bytree: float = 1.0,
        seed: int = SEED,
    ) -> None:
        self.n_estimators = int(n_estimators)
        self.learning_rate = float(learning_rate)
        self.l2_leaf_reg = float(l2_leaf_reg)
        self.colsample_bytree = float(colsample_bytree)
        self.seed = int(seed)
        self.base_score_: float = 0.0
        self.trees_: list[tuple[int, float, float, float]] = []
        self.n_features_in_: int = 0

    def fit(self, X: np.ndarray, y: np.ndarray) -> PureNumpyGradientBoostedStumps:
        arr = np.asarray(X, dtype=np.float64)
        yt = np.asarray(y, dtype=np.float64).ravel()
        n_samples, n_features = arr.shape
        self.n_features_in_ = n_features

        p_init = float(np.clip(np.mean(yt), 1e-4, 1.0 - 1e-4))
        self.base_score_ = float(np.log(p_init / (1.0 - p_init)))
        raw_margins = np.full(n_samples, self.base_score_, dtype=np.float64)

        quantiles = np.linspace(10.0, 90.0, 9)
        cand_thresholds = [
            np.unique(np.percentile(arr[:, j], quantiles)) for j in range(n_features)
        ]

        rng = np.random.default_rng(self.seed)
        self.trees_ = []

        for _ in range(self.n_estimators):
            probs = sigmoid(raw_margins)
            grad = probs - yt
            hess = np.maximum(probs * (1.0 - probs), 1e-6)

            if self.colsample_bytree < 1.0:
                k_cols = max(1, int(round(n_features * self.colsample_bytree)))
                feat_indices = rng.choice(n_features, size=k_cols, replace=False)
            else:
                feat_indices = np.arange(n_features)

            best_gain = -np.inf
            best_tree = (0, 0.0, 0.0, 0.0)
            g_tot = float(np.sum(grad))
            h_tot = float(np.sum(hess))

            for j in feat_indices:
                col = arr[:, j]
                for thresh in cand_thresholds[j]:
                    left_mask = col <= thresh
                    n_left = int(np.sum(left_mask))
                    if n_left < 20 or (n_samples - n_left) < 20:
                        continue
                    g_left = float(np.sum(grad[left_mask]))
                    h_left = float(np.sum(hess[left_mask]))
                    g_right = g_tot - g_left
                    h_right = h_tot - h_left

                    gain = (
                        (g_left * g_left) / (h_left + self.l2_leaf_reg)
                        + (g_right * g_right) / (h_right + self.l2_leaf_reg)
                        - (g_tot * g_tot) / (h_tot + self.l2_leaf_reg)
                    )
                    if gain > best_gain:
                        best_gain = gain
                        v_left = -self.learning_rate * (g_left / (h_left + self.l2_leaf_reg))
                        v_right = -self.learning_rate * (g_right / (h_right + self.l2_leaf_reg))
                        best_tree = (int(j), float(thresh), float(v_left), float(v_right))

            f_idx, th, vl, vr = best_tree
            self.trees_.append(best_tree)
            raw_margins += np.where(arr[:, f_idx] <= th, vl, vr)

        return self

    def predict_raw_margin(self, X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float64)
        margins = np.full(len(arr), self.base_score_, dtype=np.float64)
        for f_idx, th, vl, vr in self.trees_:
            margins += np.where(arr[:, f_idx] <= th, vl, vr)
        return margins

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        return self.predict_raw_margin(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        p1 = sigmoid(self.predict_raw_margin(X)).astype(np.float32)
        return np.column_stack([1.0 - p1, p1])


def _fit_logistic_regression(X_train: np.ndarray, y_train: np.ndarray, seed: int = SEED) -> Any:
    if SklearnLogReg is not None and SklearnPipeline is not None and SklearnRobustScaler is not None:
        pipe = SklearnPipeline(
            [
                ("scaler", SklearnRobustScaler()),
                ("clf", SklearnLogReg(C=1.0, max_iter=400, random_state=seed)),
            ]
        )
        return pipe.fit(X_train, y_train)
    return PureSciPyLogisticBaseline(reg_lambda=1.0).fit(X_train, y_train)


def _fit_lightgbm(X_train: np.ndarray, y_train: np.ndarray, seed: int = SEED) -> Any:
    if LGBMClassifier is not None:
        model = LGBMClassifier(
            n_estimators=220,
            learning_rate=0.04,
            num_leaves=31,
            max_depth=6,
            min_child_samples=40,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_alpha=1.0,
            reg_lambda=5.0,
            random_state=seed,
            n_jobs=CPU_JOBS,
            verbose=-1,
        )
        return model.fit(X_train, y_train)
    return PureNumpyGradientBoostedStumps(
        n_estimators=70, learning_rate=0.14, l2_leaf_reg=4.0, colsample_bytree=0.90, seed=seed
    ).fit(X_train, y_train)


def _fit_xgboost(X_train: np.ndarray, y_train: np.ndarray, seed: int = SEED) -> Any:
    if XGBClassifier is not None:
        model = XGBClassifier(
            n_estimators=220,
            learning_rate=0.04,
            max_depth=5,
            min_child_weight=25,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_alpha=1.0,
            reg_lambda=5.0,
            tree_method="hist",
            eval_metric="logloss",
            random_state=seed,
            n_jobs=CPU_JOBS,
        )
        return model.fit(X_train, y_train)
    return PureNumpyGradientBoostedStumps(
        n_estimators=75, learning_rate=0.12, l2_leaf_reg=6.0, colsample_bytree=0.80, seed=seed + 17
    ).fit(X_train, y_train)


def get_ablation_feature_sets(
    df: pd.DataFrame,
    exclude_protected: bool = True,
) -> dict[str, list[str]]:
    """Return the three progressive feature sets for the M3 Ablation Study.

    By Supervisor Decision at Gate 5 (`exclude_protected=True`, Option 2), `SEX` and `MARRIAGE`
    are excluded from the active classifier feature lists so gender and marital status never
    alter a borrower's predicted risk score, while the 23-field UI input schema remains intact.
    """
    raw_base = [
        c for c in RAW_23_COLS if not (exclude_protected and c in PROTECTED_FAIRNESS_COLS)
    ]
    cluster_cols = [
        c for c in df.columns if c == "cluster_id" or c.startswith("cluster_prob_")
    ]
    return {
        "Stage_A_Raw_23": list(raw_base),
        "Stage_B_Raw_Plus_M1_34": list(raw_base) + list(M1_ENG_11_COLS),
        "Stage_C_Full_M1_M2": list(raw_base) + list(M1_ENG_11_COLS) + cluster_cols,
    }


def run_ablation_and_calibration(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    seed: int = SEED,
    exclude_protected: bool = True,
) -> dict[str, Any]:
    """Run the 3x3 Ablation Study on Train/Val, calibrate the winning tree model on Val,
    and evaluate the held-out Test set once.
    """
    ensure_directories()
    feature_sets = get_ablation_feature_sets(train_df, exclude_protected=exclude_protected)

    y_train = train_df[TARGET_COL].to_numpy(dtype=np.int32)
    y_val = val_df[TARGET_COL].to_numpy(dtype=np.int32)
    y_test = test_df[TARGET_COL].to_numpy(dtype=np.int32)

    model_builders = [
        ("LogisticRegression_L2", _fit_logistic_regression),
        ("LightGBM", _fit_lightgbm),
        ("XGBoost", _fit_xgboost),
    ]

    ablation_grid_records: list[dict[str, Any]] = []
    fitted_stage_c_models: dict[str, Any] = {}

    for stage_name, cols in feature_sets.items():
        X_tr = train_df[cols].to_numpy(dtype=np.float32)
        X_va = val_df[cols].to_numpy(dtype=np.float32)

        for model_name, builder_fn in model_builders:
            fitted_model = builder_fn(X_tr, y_train, seed=seed)
            val_raw_z = extract_raw_log_odds(fitted_model, X_va)
            val_uncal_probs = sigmoid(val_raw_z)
            opt_t, _ = find_optimal_f1_threshold(y_val, val_uncal_probs)
            val_metrics = evaluate_predictions(y_val, val_uncal_probs, threshold=opt_t)

            ablation_grid_records.append(
                {
                    "feature_stage": stage_name,
                    "feature_count": len(cols),
                    "model_family": model_name,
                    "validation_metrics_uncalibrated": val_metrics,
                }
            )

            if stage_name == "Stage_C_Full_M1_M2":
                fitted_stage_c_models[model_name] = fitted_model

    stage_c_cols = feature_sets["Stage_C_Full_M1_M2"]
    tree_candidates = [
        r
        for r in ablation_grid_records
        if r["feature_stage"] == "Stage_C_Full_M1_M2"
        and r["model_family"] in {"LightGBM", "XGBoost"}
    ]
    best_tree_record = max(
        tree_candidates,
        key=lambda r: (
            r["validation_metrics_uncalibrated"]["roc_auc"]
            + r["validation_metrics_uncalibrated"]["pr_auc"]
        ),
    )
    winning_model_name = str(best_tree_record["model_family"])
    base_booster = fitted_stage_c_models[winning_model_name]

    X_val_c = val_df[stage_c_cols].to_numpy(dtype=np.float32)
    calibrated_clf, cal_summary = compare_and_fit_calibrator(
        base_booster=base_booster,
        X_val=X_val_c,
        y_val=y_val,
        feature_cols=stage_c_cols,
    )

    save_artifact(base_booster, BASE_BOOSTER_PATH)
    save_artifact(calibrated_clf, CALIBRATED_CLASSIFIER_PATH)

    val_cal_probs = calibrated_clf.predict_proba(val_df)[:, 1]
    test_cal_probs = calibrated_clf.predict_proba(test_df)[:, 1]
    opt_threshold = calibrated_clf.optimal_threshold

    val_final_metrics = evaluate_predictions(y_val, val_cal_probs, threshold=opt_threshold)
    test_final_metrics = evaluate_predictions(y_test, test_cal_probs, threshold=opt_threshold)

    metadata_payload: dict[str, Any] = {
        "winning_model_family": winning_model_name,
        "feature_stage": "Stage_C_Full_M1_M2",
        "fairness_policy": "Option 2 (SEX and MARRIAGE excluded from active classifier splits)",
        "feature_count": len(stage_c_cols),
        "feature_cols": stage_c_cols,
        "calibration_summary": cal_summary,
        "optimal_threshold": opt_threshold,
        "validation_calibrated_metrics": val_final_metrics,
        "test_calibrated_metrics": test_final_metrics,
    }
    MODEL_METADATA_JSON.write_text(json.dumps(metadata_payload, indent=2), encoding="utf-8")

    ablation_payload: dict[str, Any] = {
        "step": "Step 4 - 3x3 Supervised Ablation Study & Post-Hoc Probability Calibration",
        "seed": seed,
        "fairness_policy_locked": "Option 2: SEX & MARRIAGE excluded from classifier splits",
        "ablation_grid_9_runs": ablation_grid_records,
        "selected_production_pipeline": metadata_payload,
    }
    ABLATION_RESULTS_JSON.write_text(json.dumps(ablation_payload, indent=2), encoding="utf-8")

    return ablation_payload


def run_step4_training_pipeline() -> dict[str, Any]:
    """Load `train/val/test_clustered.parquet`, execute the 9-run ablation study and calibration,
    and save all Step 4 model artifacts and JSON reports.
    """
    if not (
        TRAIN_CLUSTERED_PARQUET.exists()
        and VAL_CLUSTERED_PARQUET.exists()
        and TEST_CLUSTERED_PARQUET.exists()
    ):
        raise FileNotFoundError(
            "Step 3 clustered Parquets not found in data/processed/. "
            "Please run `python -m src.m2_clustering.cluster_engine` first."
        )

    train_df = pd.read_parquet(TRAIN_CLUSTERED_PARQUET)
    val_df = pd.read_parquet(VAL_CLUSTERED_PARQUET)
    test_df = pd.read_parquet(TEST_CLUSTERED_PARQUET)

    report = run_ablation_and_calibration(train_df, val_df, test_df, seed=SEED)
    sel = report["selected_production_pipeline"]
    print(
        f"[M3 Step 4] Winning Base Booster: {sel['winning_model_family']} on {sel['feature_stage']} "
        f"({sel['feature_count']} features; Policy: {sel['fairness_policy']})"
    )
    return report


if __name__ == "__main__":
    run_step4_training_pipeline()
