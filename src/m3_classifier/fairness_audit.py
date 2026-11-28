"""Module 3 (Member 3): Demographic Fairness Audit & Protected-Attribute Regulatory Gate.

Supervisor Decision Locked (Gate 5 — Option 2):
- `SEX` and `MARRIAGE` are excluded from the active production classifier feature splits
  (`37` features in Stage C) so gender and marital status never influence a borrower's
  predicted default risk, while the 23-field UI input schema remains intact.
- `compare_with_vs_without_protected_attributes()` compares the full 39-feature (with `SEX`
  and `MARRIAGE`) vs. the active 37-feature (without `SEX` and `MARRIAGE`) pipelines side by side.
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

from src.config import (
    M1_ENG_11_COLS,
    M3_ARTIFACTS_DIR,
    M3_PLOTS_DIR,
    RAW_23_COLS,
    SEED,
    TARGET_COL,
    TEST_CLUSTERED_PARQUET,
    TRAIN_CLUSTERED_PARQUET,
    VAL_CLUSTERED_PARQUET,
    ensure_directories,
)
from src.m2_clustering.preprocessing import load_artifact
from src.m3_classifier.ablation_trainer import (
    _fit_lightgbm,
    _fit_xgboost,
    evaluate_predictions,
)
from src.m3_classifier.calibrator import (
    CALIBRATED_CLASSIFIER_PATH,
    MODEL_METADATA_JSON,
    compare_and_fit_calibrator,
    compute_brier_score,
)

FAIRNESS_REPORT_JSON: Path = M3_ARTIFACTS_DIR / "fairness_audit_report.json"
FAIRNESS_PLOT_PATH: Path = M3_PLOTS_DIR / "fairness_group_comparison.png"

DEMOGRAPHIC_GROUP_LABELS: dict[str, dict[int, str]] = {
    "SEX": {1: "Male (1)", 2: "Female (2)"},
    "EDUCATION": {
        1: "Graduate School (1)",
        2: "University (2)",
        3: "High School (3)",
        4: "Others (4)",
    },
    "MARRIAGE": {1: "Married (1)", 2: "Single (2)", 3: "Others (3)"},
}


def compute_group_fairness_table(
    df: pd.DataFrame,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    attr_col: str,
) -> dict[str, Any]:
    """Compute per-subgroup Selection Rate, TPR, FPR, Mean Predicted Prob, and Brier Score."""
    yt = np.asarray(y_true, dtype=np.int32).ravel()
    yp = np.asarray(y_prob, dtype=np.float64).ravel()
    y_pred = (yp >= threshold).astype(np.int32)
    groups = df[attr_col].to_numpy(dtype=np.int32)

    label_map = DEMOGRAPHIC_GROUP_LABELS.get(attr_col, {})
    subgroup_rows: list[dict[str, Any]] = []

    for g_val in sorted(int(v) for v in np.unique(groups)):
        mask = groups == g_val
        n_g = int(np.sum(mask))
        if n_g == 0:
            continue

        yt_g = yt[mask]
        yp_g = yp[mask]
        pred_g = y_pred[mask]

        pos_mask = yt_g == 1
        neg_mask = yt_g == 0
        n_pos = int(np.sum(pos_mask))
        n_neg = int(np.sum(neg_mask))

        tpr = float(np.mean(pred_g[pos_mask] == 1)) if n_pos > 0 else 0.0
        fpr = float(np.mean(pred_g[neg_mask] == 1)) if n_neg > 0 else 0.0
        sel_rate = float(np.mean(pred_g == 1))
        actual_rate = float(np.mean(yt_g == 1))
        mean_prob = float(np.mean(yp_g))
        brier_g = compute_brier_score(yt_g, yp_g)

        subgroup_rows.append(
            {
                "group_code": g_val,
                "group_label": label_map.get(g_val, f"{attr_col}={g_val}"),
                "sample_count": n_g,
                "actual_default_rate": round(actual_rate, 4),
                "mean_predicted_prob": round(mean_prob, 4),
                "selection_rate": round(sel_rate, 4),
                "true_positive_rate_tpr": round(tpr, 4),
                "false_positive_rate_fpr": round(fpr, 4),
                "brier_score": round(brier_g, 4),
            }
        )

    major_rows = [r for r in subgroup_rows if r["sample_count"] >= 30] or subgroup_rows
    sel_rates = [r["selection_rate"] for r in major_rows if r["selection_rate"] > 0]
    tprs = [r["true_positive_rate_tpr"] for r in major_rows]
    fprs = [r["false_positive_rate_fpr"] for r in major_rows]

    disparate_impact_ratio = (
        round(min(sel_rates) / max(sel_rates), 4)
        if len(sel_rates) >= 2 and max(sel_rates) > 0
        else 1.0
    )
    tpr_gap = round(max(tprs) - min(tprs), 4) if len(tprs) >= 2 else 0.0
    fpr_gap = round(max(fprs) - min(fprs), 4) if len(fprs) >= 2 else 0.0

    return {
        "attribute": attr_col,
        "subgroups": subgroup_rows,
        "disparity_summary": {
            "disparate_impact_ratio_min_over_max": disparate_impact_ratio,
            "equal_opportunity_tpr_max_gap": tpr_gap,
            "false_positive_rate_fpr_max_gap": fpr_gap,
        },
    }


def compare_with_vs_without_protected_attributes(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    winning_model_family: str,
    seed: int = SEED,
) -> dict[str, Any]:
    """Compare the 39-feature model (WITH `SEX` and `MARRIAGE`) against the active Option 2
    37-feature model (WITHOUT `SEX` and `MARRIAGE`).
    """
    protected_cols = ["SEX", "MARRIAGE"]
    cluster_cols = [
        c for c in train_df.columns if c == "cluster_id" or c.startswith("cluster_prob_")
    ]
    with_prot_cols = list(RAW_23_COLS) + list(M1_ENG_11_COLS) + cluster_cols
    without_prot_cols = [c for c in with_prot_cols if c not in protected_cols]

    y_tr = train_df[TARGET_COL].to_numpy(dtype=np.int32)
    y_va = val_df[TARGET_COL].to_numpy(dtype=np.int32)
    y_te = test_df[TARGET_COL].to_numpy(dtype=np.int32)

    builder = _fit_lightgbm if winning_model_family == "LightGBM" else _fit_xgboost

    # 1. With protected attributes (39 cols)
    booster_with = builder(train_df[with_prot_cols].to_numpy(dtype=np.float32), y_tr, seed=seed)
    cal_with, _ = compare_and_fit_calibrator(
        base_booster=booster_with,
        X_val=val_df[with_prot_cols].to_numpy(dtype=np.float32),
        y_val=y_va,
        feature_cols=with_prot_cols,
        plot_path=M3_PLOTS_DIR / "calibration_curve_with_protected.png",
    )
    val_m_with = evaluate_predictions(y_va, cal_with.predict_proba(val_df)[:, 1], cal_with.optimal_threshold)
    test_m_with = evaluate_predictions(y_te, cal_with.predict_proba(test_df)[:, 1], cal_with.optimal_threshold)

    # 2. Without protected attributes (37 cols — Option 2 Production Pipeline)
    booster_without = builder(train_df[without_prot_cols].to_numpy(dtype=np.float32), y_tr, seed=seed)
    cal_without, _ = compare_and_fit_calibrator(
        base_booster=booster_without,
        X_val=val_df[without_prot_cols].to_numpy(dtype=np.float32),
        y_val=y_va,
        feature_cols=without_prot_cols,
        plot_path=M3_PLOTS_DIR / "calibration_curve_without_protected.png",
    )
    val_m_without = evaluate_predictions(y_va, cal_without.predict_proba(val_df)[:, 1], cal_without.optimal_threshold)
    test_m_without = evaluate_predictions(y_te, cal_without.predict_proba(test_df)[:, 1], cal_without.optimal_threshold)

    roc_auc_delta = round(test_m_without["roc_auc"] - test_m_with["roc_auc"], 4)
    pr_auc_delta = round(test_m_without["pr_auc"] - test_m_with["pr_auc"], 4)

    return {
        "protected_attributes_evaluated": protected_cols,
        "selected_supervisor_policy": "Option 2 (Exclude SEX and MARRIAGE from classifier splits)",
        "with_protected_23_contract": {
            "feature_count": len(with_prot_cols),
            "validation_metrics": val_m_with,
            "test_metrics": test_m_with,
        },
        "without_protected_sex_marriage": {
            "feature_count": len(without_prot_cols),
            "validation_metrics": val_m_without,
            "test_metrics": test_m_without,
        },
        "test_roc_auc_difference_without_minus_with": roc_auc_delta,
        "test_pr_auc_difference_without_minus_with": pr_auc_delta,
    }


def render_fairness_comparison_plot(
    audit_tables: dict[str, dict[str, Any]],
    plot_path: Path = FAIRNESS_PLOT_PATH,
) -> None:
    """Render side-by-side subgroup Selection Rate, TPR, and FPR bar charts across SEX, EDUCATION, MARRIAGE."""
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.6), dpi=160, sharey=True)
    attrs = ["SEX", "EDUCATION", "MARRIAGE"]

    for ax, attr in zip(axes, attrs):
        subgroups = audit_tables[attr]["subgroups"]
        labels = [r["group_label"] for r in subgroups]
        sel_rates = [r["selection_rate"] for r in subgroups]
        tprs = [r["true_positive_rate_tpr"] for r in subgroups]
        fprs = [r["false_positive_rate_fpr"] for r in subgroups]

        x = np.arange(len(labels))
        w = 0.25
        ax.bar(x - w, sel_rates, width=w, color="#1D4ED8", label="Selection Rate")
        ax.bar(x, tprs, width=w, color="#059669", label="TPR (Recall)")
        ax.bar(x + w, fprs, width=w, color="#DC2626", label="FPR (False Alarm)")

        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=8.5)
        ax.set_title(f"{attr} Subgroup Rates", fontsize=10.5, fontweight="bold")
        ax.grid(True, axis="y", linestyle="--", alpha=0.3)
        if attr == "SEX":
            ax.set_ylabel("Rate (0.0 to 1.0)")
            ax.legend(loc="upper right", fontsize=8, frameon=True)

    fig.suptitle(
        "Demographic Fairness Audit: Selection Rate, TPR & FPR Across Protected Subgroups (Test Set)",
        fontsize=11.5,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(plot_path)
    plt.close(fig)


def run_fairness_audit(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    calibrated_clf: Any,
    meta: dict[str, Any],
    seed: int = SEED,
) -> dict[str, Any]:
    """Run the full Demographic Fairness Audit on the Test set and generate the Regulatory Gate report."""
    y_test = test_df[TARGET_COL].to_numpy(dtype=np.int32)
    test_probs = calibrated_clf.predict_proba(test_df)[:, 1]
    opt_thresh = float(calibrated_clf.optimal_threshold)

    audit_tables: dict[str, dict[str, Any]] = {}
    for attr in ("SEX", "EDUCATION", "MARRIAGE"):
        audit_tables[attr] = compute_group_fairness_table(
            df=test_df,
            y_true=y_test,
            y_prob=test_probs,
            threshold=opt_thresh,
            attr_col=attr,
        )

    render_fairness_comparison_plot(audit_tables, plot_path=FAIRNESS_PLOT_PATH)

    protected_comparison = compare_with_vs_without_protected_attributes(
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        winning_model_family=str(meta["winning_model_family"]),
        seed=seed,
    )

    report_payload: dict[str, Any] = {
        "step": "Step 5 - Demographic Fairness Audit & Protected-Attribute Regulatory Gate",
        "evaluated_split": "test_clustered.parquet",
        "threshold_used": opt_thresh,
        "demographic_group_audits": audit_tables,
        "protected_attribute_ablation_gate": protected_comparison,
    }
    FAIRNESS_REPORT_JSON.write_text(json.dumps(report_payload, indent=2), encoding="utf-8")
    return report_payload


def run_step5_fairness_pipeline() -> dict[str, Any]:
    """Load Step 4 artifacts and Train/Val/Test clustered Parquets and execute the Fairness Audit."""
    ensure_directories()
    if not (CALIBRATED_CLASSIFIER_PATH.exists() and MODEL_METADATA_JSON.exists()):
        raise FileNotFoundError(
            "Step 4 calibrated classifier artifacts not found in artifacts/m3/. "
            "Please run `python -m src.m3_classifier.ablation_trainer` first."
        )

    calibrated_clf = load_artifact(CALIBRATED_CLASSIFIER_PATH)
    meta = json.loads(MODEL_METADATA_JSON.read_text(encoding="utf-8"))

    train_df = pd.read_parquet(TRAIN_CLUSTERED_PARQUET)
    val_df = pd.read_parquet(VAL_CLUSTERED_PARQUET)
    test_df = pd.read_parquet(TEST_CLUSTERED_PARQUET)

    return run_fairness_audit(train_df, val_df, test_df, calibrated_clf, meta, seed=SEED)


if __name__ == "__main__":
    run_step5_fairness_pipeline()
