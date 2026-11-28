"""Unit and integration tests for Module 3 (Member 3):
- Step 4: 3x3 Ablation Study (`Stage_A_Raw_23`, `Stage_B_Raw_Plus_M1_34`, `Stage_C_Full_M1_M2`
  across Logistic Regression, LightGBM, and XGBoost), post-hoc probability calibration
  (Platt Sigmoid vs. Isotonic Regression on Validation), monotonic rank preservation,
  and Brier score verification (Technical Traps #5, #6, #7).
- Step 5: Global and per-borrower local TreeSHAP explainability in log-odds space
  (`|base_value + sum(shap_i) - raw_margin| < 1e-4`; Technical Trap #7) and Demographic
  Fairness Audit across `SEX`, `EDUCATION`, and `MARRIAGE` + Protected-Attribute Gate
  (Technical Trap #10).
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.m1_data_features.loader import clean_and_standardize_uci
from src.m1_data_features.splitter import split_dataset_stratified
from src.m1_data_features.temporal_features import compute_temporal_features
from src.m2_clustering.cluster_engine import fit_clustering_pipeline
from src.m2_clustering.persona_mapper import (
    PERSONA_PROFILES_JSON,
    assign_borrower_cluster,
    load_persona_profiles,
)
from src.m2_clustering.preprocessing import load_artifact
from src.m3_classifier.ablation_trainer import (
    compute_roc_auc,
    run_ablation_and_calibration,
)
from src.m3_classifier.calibrator import (
    BASE_BOOSTER_PATH,
    CALIBRATED_CLASSIFIER_PATH,
    CALIBRATION_PLOT_PATH,
    MODEL_METADATA_JSON,
)
from src.m3_classifier.explainability import (
    SHAP_BACKGROUND_PARQUET,
    SHAP_GLOBAL_PLOT_PATH,
    build_and_save_shap_background,
    explain_single_borrower_log_odds,
    generate_global_shap_summary,
)
from src.m3_classifier.fairness_audit import (
    FAIRNESS_PLOT_PATH,
    FAIRNESS_REPORT_JSON,
    run_fairness_audit,
)
from tests.conftest import generate_synthetic_uci_raw_df, run_with_peak_ram_mb


def _build_clustered_splits_with_signal(
    n_rows: int = 900,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create a realistic synthetic dataset where default probability correlates with
    delinquency (`PAY_1..PAY_6`) and credit utilization so classifiers and calibrators
    can be meaningfully tested.
    """
    raw_df = generate_synthetic_uci_raw_df(n_rows=n_rows)
    rng = np.random.default_rng(42)
    util_1 = raw_df["BILL_AMT1"].to_numpy(dtype=np.float64) / np.maximum(
        raw_df["LIMIT_BAL"].to_numpy(dtype=np.float64), 1.0
    )
    pay_0 = raw_df["PAY_0"].to_numpy(dtype=np.float64)
    logit = -1.65 + 0.85 * np.maximum(pay_0, 0.0) + 0.65 * util_1
    prob = 1.0 / (1.0 + np.exp(-logit))
    raw_df["default.payment.next.month"] = (
        rng.uniform(0.0, 1.0, size=n_rows) < prob
    ).astype(np.int32)

    cleaned_df, _ = clean_and_standardize_uci(raw_df, strict_row_count=False)
    train_raw, val_raw, test_raw = split_dataset_stratified(cleaned_df)

    train_feat = compute_temporal_features(train_raw)
    val_feat = compute_temporal_features(val_raw)
    test_feat = compute_temporal_features(test_raw)

    scaler, clusterer, _ = fit_clustering_pipeline(train_feat, k_range=[3, 4])
    persona_map = load_persona_profiles(PERSONA_PROFILES_JSON)

    return (
        assign_borrower_cluster(train_feat, scaler, clusterer, persona_map),
        assign_borrower_cluster(val_feat, scaler, clusterer, persona_map),
        assign_borrower_cluster(test_feat, scaler, clusterer, persona_map),
    )


def test_ablation_9_runs_and_calibration() -> None:
    """Verify all 9 ablation combinations (3 models x 3 feature sets) run cleanly,
    save `base_booster.joblib` and `calibrated_classifier.joblib`, and produce valid
    calibrated probabilities in (0, 1).
    """
    train_c, val_c, test_c = _build_clustered_splits_with_signal(n_rows=900)
    report, peak_ram_mb = run_with_peak_ram_mb(
        run_ablation_and_calibration, train_c, val_c, test_c
    )

    grid = report["ablation_grid_9_runs"]
    assert len(grid) == 9
    stages_seen = {r["feature_stage"] for r in grid}
    models_seen = {r["model_family"] for r in grid}
    assert stages_seen == {"Stage_A_Raw_23", "Stage_B_Raw_Plus_M1_34", "Stage_C_Full_M1_M2"}
    assert models_seen == {"LogisticRegression_L2", "LightGBM", "XGBoost"}

    assert BASE_BOOSTER_PATH.exists()
    assert CALIBRATED_CLASSIFIER_PATH.exists()
    assert CALIBRATION_PLOT_PATH.exists()

    cal_clf = load_artifact(CALIBRATED_CLASSIFIER_PATH)
    probs = cal_clf.predict_proba(test_c)
    assert probs.shape == (len(test_c), 2)
    assert np.all((probs > 0.0) & (probs < 1.0))
    assert np.allclose(np.sum(probs, axis=1), 1.0, atol=1e-5)

    raw_z = cal_clf.predict_raw_log_odds(test_c)
    y_test = test_c["target"].to_numpy()
    auc_raw = compute_roc_auc(y_test, raw_z)
    auc_cal = compute_roc_auc(y_test, probs[:, 1])
    assert abs(auc_raw - auc_cal) < 0.005

    single_prob = cal_clf.predict_proba(test_c.iloc[[0]])
    assert np.allclose(single_prob, probs[[0]], atol=1e-6)
    assert peak_ram_mb < 400.0


def test_treeshap_log_odds_additivity() -> None:
    """Trap #7 Guardrail: Verify that local and global TreeSHAP explanations on `base_booster`
    are computed in additive log-odds space and satisfy `|base_value + sum(shap_i) - raw_margin| < 1e-4`.
    """
    train_c, val_c, test_c = _build_clustered_splits_with_signal(n_rows=600)
    run_ablation_and_calibration(train_c, val_c, test_c)

    base_booster = load_artifact(BASE_BOOSTER_PATH)
    meta = json.loads(MODEL_METADATA_JSON.read_text(encoding="utf-8"))
    feature_cols = list(meta["feature_cols"])

    bg_df = build_and_save_shap_background(train_c, feature_cols=feature_cols, n_background=100)
    assert SHAP_BACKGROUND_PARQUET.exists()
    assert len(bg_df) == min(100, len(train_c))

    # 1. Verify global SHAP summary and plot
    global_summary = generate_global_shap_summary(
        base_booster=base_booster,
        eval_df=val_c,
        background_df=bg_df,
        feature_cols=feature_cols,
    )
    assert SHAP_GLOBAL_PLOT_PATH.exists()
    assert global_summary["max_additivity_error_across_rows"] < 1e-4
    assert len(global_summary["feature_importance_ranking"]) == len(feature_cols)

    # 2. Verify local single-borrower TreeSHAP explanation for 5 individual test borrowers
    for row_idx in range(5):
        local_exp = explain_single_borrower_log_odds(
            base_booster=base_booster,
            x_row=test_c.iloc[[row_idx]],
            background_df=bg_df,
            feature_cols=feature_cols,
            top_k=10,
        )
        assert local_exp["additivity_error"] < 1e-4
        assert len(local_exp["shap_values_by_feature"]) == len(feature_cols)
        assert len(local_exp["top_k_drivers"]) == 10
        assert "Log-Odds" in local_exp["explanation_space"]


def test_fairness_metrics_schema_and_protected_gate() -> None:
    """Trap #10 Guardrail: Verify per-group Selection Rate, TPR, FPR, and Brier Score across
    SEX, EDUCATION, and MARRIAGE, and verify the With vs. Without Protected Attributes comparison.
    """
    train_c, val_c, test_c = _build_clustered_splits_with_signal(n_rows=800)
    run_ablation_and_calibration(train_c, val_c, test_c)

    calibrated_clf = load_artifact(CALIBRATED_CLASSIFIER_PATH)
    meta = json.loads(MODEL_METADATA_JSON.read_text(encoding="utf-8"))

    report, peak_ram_mb = run_with_peak_ram_mb(
        run_fairness_audit, train_c, val_c, test_c, calibrated_clf, meta
    )

    assert FAIRNESS_REPORT_JSON.exists()
    assert FAIRNESS_PLOT_PATH.exists()

    audits = report["demographic_group_audits"]
    for attr in ("SEX", "EDUCATION", "MARRIAGE"):
        assert attr in audits
        assert len(audits[attr]["subgroups"]) >= 2
        for sg in audits[attr]["subgroups"]:
            assert 0.0 <= sg["selection_rate"] <= 1.0
            assert 0.0 <= sg["true_positive_rate_tpr"] <= 1.0
            assert 0.0 <= sg["false_positive_rate_fpr"] <= 1.0
            assert sg["brier_score"] >= 0.0

    gate = report["protected_attribute_ablation_gate"]
    assert gate["without_protected_sex_marriage"]["feature_count"] == gate["with_protected_23_contract"]["feature_count"] - 2
    assert "roc_auc" in gate["without_protected_sex_marriage"]["test_metrics"]
    assert peak_ram_mb < 350.0


if __name__ == "__main__":
    for test_fn in (
        test_ablation_9_runs_and_calibration,
        test_treeshap_log_odds_additivity,
        test_fairness_metrics_schema_and_protected_gate,
    ):
        test_fn()
        print(f"PASS: {test_fn.__name__}")
    print("ALL STEP 4 & STEP 5 (MODULE 3) TESTS PASSED!")
