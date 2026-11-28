"""Module 4 (Member 4): Unified Single-Borrower Inference Pipeline (`score_borrower(row)`).

Guards against Technical Trap #8 (Single Inference Pipeline & Route Parity):
1. Both the Manual Entry tab and the PDF/Image Extraction tab (after the Human-in-the-Loop
   Editable Confirmation Form) validate their 23 inputs into the exact same Pydantic
   `CanonicalBorrowerRow` model and call `score_borrower(row, bundle)`.
2. Inside `score_borrower(row, bundle)`:
   - Step A (M1): Deterministically computes the 11 temporal trajectory features via
     `compute_temporal_features()`.
   - Step B (M2): Scales the 11 trajectory features with the frozen `robust_scaler.joblib`
     and predicts `cluster_id` + soft-membership probabilities (`cluster_prob_0..K-1`) via
     `assign_borrower_cluster()`.
   - Step C (M3 Calibration): Predicts raw uncalibrated log-odds and calibrated default
     probability via `calibrated_classifier.joblib` (which automatically uses the 37
     unprotected features locked in Option 2 so `SEX` and `MARRIAGE` never alter risk).
   - Step D (M3 TreeSHAP): Computes exact local TreeSHAP values in additive log-odds space
     on `base_booster.joblib` against `shap_background.parquet`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import M1_ENG_11_COLS, RAW_23_COLS
from src.m1_data_features.temporal_features import compute_temporal_features
from src.m2_clustering.cluster_engine import CLUSTER_MODEL_PATH
from src.m2_clustering.persona_mapper import (
    PERSONA_PROFILES_JSON,
    assign_borrower_cluster,
    load_persona_profiles,
)
from src.m2_clustering.preprocessing import ROBUST_SCALER_PATH, load_artifact
from src.m3_classifier.calibrator import (
    BASE_BOOSTER_PATH,
    CALIBRATED_CLASSIFIER_PATH,
    MODEL_METADATA_JSON,
)
from src.m3_classifier.explainability import (
    SHAP_BACKGROUND_PARQUET,
    explain_single_borrower_log_odds,
)
from src.schemas import CanonicalBorrowerRow


def load_inference_artifacts_bundle(
    scaler_path: Path = ROBUST_SCALER_PATH,
    cluster_model_path: Path = CLUSTER_MODEL_PATH,
    persona_json_path: Path = PERSONA_PROFILES_JSON,
    base_booster_path: Path = BASE_BOOSTER_PATH,
    calibrated_clf_path: Path = CALIBRATED_CLASSIFIER_PATH,
    metadata_json_path: Path = MODEL_METADATA_JSON,
    shap_bg_path: Path = SHAP_BACKGROUND_PARQUET,
) -> dict[str, Any]:
    """Load all trained M2 and M3 artifacts into memory once (cached in Streamlit via `@st.cache_resource`)."""
    required_files = [
        scaler_path,
        cluster_model_path,
        persona_json_path,
        base_booster_path,
        calibrated_clf_path,
        metadata_json_path,
        shap_bg_path,
    ]
    missing = [str(p) for p in required_files if not p.exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing trained model artifacts: {missing}. "
            "Please run Steps 1–5 training scripts before launching inference."
        )

    return {
        "robust_scaler": load_artifact(scaler_path),
        "cluster_model": load_artifact(cluster_model_path),
        "persona_profiles": load_persona_profiles(persona_json_path),
        "base_booster": load_artifact(base_booster_path),
        "calibrated_classifier": load_artifact(calibrated_clf_path),
        "model_metadata": json.loads(metadata_json_path.read_text(encoding="utf-8")),
        "shap_background_df": pd.read_parquet(shap_bg_path),
    }


def _classify_risk_band(prob: float, threshold: float) -> tuple[str, str]:
    """Assign a human-readable Risk Band and hex color badge relative to the calibrated threshold."""
    if prob < 0.55 * threshold:
        return "Low Default Risk", "#059669"
    if prob < threshold:
        return "Moderate Default Risk (Watchlist)", "#D97706"
    if prob < min(1.0, 1.55 * threshold):
        return "Elevated Default Risk (Above Threshold)", "#EA580C"
    return "High Default Risk (Priority Intervention)", "#DC2626"


def score_borrower(
    row: CanonicalBorrowerRow | dict[str, Any],
    artifacts_bundle: dict[str, Any] | None = None,
    top_k_shap: int = 10,
) -> dict[str, Any]:
    """Unified, 100% deterministic inference pipeline serving both Manual Entry and PDF Upload tabs.

    Accepts a `CanonicalBorrowerRow` (or raw 23-feature dict), validates it through Pydantic,
    runs M1 feature engineering -> M2 clustering -> M3 calibrated probability -> M3 local
    TreeSHAP in log-odds space, and returns a complete, structured dictionary.
    """
    validated_row = (
        row
        if isinstance(row, CanonicalBorrowerRow)
        else CanonicalBorrowerRow(**dict(row))
    )
    bundle = (
        artifacts_bundle
        if artifacts_bundle is not None
        else load_inference_artifacts_bundle()
    )

    ordered_23 = validated_row.to_ordered_dict()
    df_1row_raw = pd.DataFrame([ordered_23])

    # 1. M1: Compute 11 temporal trajectory features deterministically
    df_1row_m1 = compute_temporal_features(df_1row_raw)
    engineered_11_dict = {
        col: round(float(df_1row_m1[col].iloc[0]), 6) for col in M1_ENG_11_COLS
    }

    # 2. M2: Scale 11 trajectory features and assign deterministic cluster ID + soft probabilities
    df_1row_m2 = assign_borrower_cluster(
        df_eng=df_1row_m1,
        scaler=bundle["robust_scaler"],
        clusterer=bundle["cluster_model"],
        persona_map=bundle["persona_profiles"],
    )
    cluster_id = int(df_1row_m2["cluster_id"].iloc[0])
    persona_info = bundle["persona_profiles"][cluster_id]
    prob_cols = [c for c in df_1row_m2.columns if c.startswith("cluster_prob_")]
    cluster_probs_dict = {
        col: round(float(df_1row_m2[col].iloc[0]), 6) for col in prob_cols
    }

    # 3. M3 Calibration: Predict raw log-odds margin and calibrated default probability
    cal_clf = bundle["calibrated_classifier"]
    raw_log_odds = float(cal_clf.predict_raw_log_odds(df_1row_m2)[0])
    cal_prob = float(cal_clf.predict_proba(df_1row_m2)[0, 1])
    opt_thresh = float(cal_clf.optimal_threshold)
    pred_label = int(cal_prob >= opt_thresh)
    risk_band_label, risk_band_color = _classify_risk_band(cal_prob, opt_thresh)

    # 4. M3 TreeSHAP: Compute exact local explanation in additive log-odds space
    feature_cols: list[str] = list(bundle["model_metadata"]["feature_cols"])
    shap_explanation = explain_single_borrower_log_odds(
        base_booster=bundle["base_booster"],
        x_row=df_1row_m2,
        background_df=bundle["shap_background_df"],
        feature_cols=feature_cols,
        top_k=top_k_shap,
    )

    return {
        "canonical_23_features": {
            col: ordered_23[col] for col in RAW_23_COLS
        },
        "m1_engineered_11_features": engineered_11_dict,
        "m2_cluster_assignment": {
            "cluster_id": cluster_id,
            "persona_name": persona_info["persona_name"],
            "persona_risk_tier": persona_info["risk_tier"],
            "persona_summary": persona_info["persona_summary"],
            "cluster_train_default_rate": persona_info["observed_train_default_rate"],
            "soft_cluster_probabilities": cluster_probs_dict,
        },
        "m3_calibrated_risk": {
            "calibrated_default_probability": round(cal_prob, 6),
            "raw_log_odds_margin": round(raw_log_odds, 6),
            "optimal_decision_threshold": round(opt_thresh, 4),
            "predicted_default_flag": pred_label,
            "risk_band_label": risk_band_label,
            "risk_band_hex_color": risk_band_color,
            "calibration_method": str(cal_clf.method_name),
            "fairness_policy": bundle["model_metadata"].get(
                "fairness_policy",
                "Option 2 (SEX and MARRIAGE excluded from active classifier splits)",
            ),
        },
        "m3_local_treeshap_log_odds": shap_explanation,
    }
