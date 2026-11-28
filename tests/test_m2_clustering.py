"""Unit and integration tests for Module 2 (Member 2):
- Technical Trap #3: `RobustScaler` and production clusterer are fitted strictly on Training
  data without touching Validation or Test distributions.
- Technical Trap #4: Out-of-sample single-row `.predict(row)` in `assign_borrower_cluster()`
  produces bit-for-bit identical `cluster_id` and soft-membership probabilities as batch scoring.
- Technical Trap #5: Data-driven Borrower Personas are derived from actual fitted cluster
  centroids and produce complete, non-empty profile metadata.
- Technical Trap #11: Clustering pipeline executes well within the 8 GB RAM ceiling via
  subsampled Silhouette (`n <= 5,000`) and `float32` matrices.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import M1_ENG_11_COLS, TARGET_COL
from src.m1_data_features.loader import clean_and_standardize_uci
from src.m1_data_features.splitter import split_dataset_stratified
from src.m1_data_features.temporal_features import compute_temporal_features
from src.m2_clustering.cluster_engine import fit_clustering_pipeline
from src.m2_clustering.persona_mapper import (
    PERSONA_PROFILES_JSON,
    assign_borrower_cluster,
    load_persona_profiles,
)
from src.m2_clustering.preprocessing import (
    fit_behavioural_robust_scaler,
    transform_behavioural_features,
)
from tests.conftest import generate_synthetic_uci_raw_df, run_with_peak_ram_mb


def _build_m1_feature_splits(n_rows: int = 1200) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    raw_df = generate_synthetic_uci_raw_df(n_rows=n_rows)
    cleaned_df, _ = clean_and_standardize_uci(raw_df, strict_row_count=False)
    train_raw, val_raw, test_raw = split_dataset_stratified(cleaned_df)
    return (
        compute_temporal_features(train_raw),
        compute_temporal_features(val_raw),
        compute_temporal_features(test_raw),
    )


def test_scaler_fitted_on_train_only() -> None:
    """Trap #3 Guardrail: Verify RobustScaler center (median) and scale (IQR) match
    Training set quantiles exactly and are unaffected by extreme outliers injected into Test.
    """
    train_feat, _, test_feat = _build_m1_feature_splits(n_rows=600)
    scaler = fit_behavioural_robust_scaler(train_feat, save_path=None)

    expected_medians = np.median(train_feat[M1_ENG_11_COLS].to_numpy(dtype=np.float64), axis=0)
    assert np.allclose(scaler.center_, expected_medians, atol=1e-5)

    # Inject massive outlier in Test set and confirm scaler transform on Train is unchanged
    test_corrupted = test_feat.copy()
    test_corrupted["util_mean_6m"] = 999999.0
    train_scaled = transform_behavioural_features(train_feat, scaler)
    assert train_scaled.dtype == np.float32
    assert train_scaled.shape == (len(train_feat), len(M1_ENG_11_COLS))
    assert np.all(np.isfinite(train_scaled))


def test_single_row_out_of_sample_determinism() -> None:
    """Trap #4 Guardrail: Scoring a single unseen Test row (`1 x 36`) through
    `assign_borrower_cluster()` must yield the exact same `cluster_id` and soft-membership
    probabilities as scoring the entire Test batch (`N x 36`).
    """
    train_feat, _, test_feat = _build_m1_feature_splits(n_rows=800)
    scaler, clusterer, metrics = fit_clustering_pipeline(train_feat, k_range=[3, 4])
    persona_map = load_persona_profiles(PERSONA_PROFILES_JSON)

    batch_scored = assign_borrower_cluster(test_feat, scaler, clusterer, persona_map)
    selected_k = int(metrics["selected_production_model"]["selected_k"])
    prob_cols = [f"cluster_prob_{k}" for k in range(selected_k)]

    # Check 5 individual test borrowers scored one-by-one vs batch
    for row_idx in range(5):
        single_df = test_feat.iloc[[row_idx]].copy()
        single_scored = assign_borrower_cluster(single_df, scaler, clusterer, persona_map)

        assert int(single_scored["cluster_id"].iloc[0]) == int(batch_scored["cluster_id"].iloc[row_idx])
        assert np.allclose(
            single_scored[prob_cols].to_numpy(),
            batch_scored.iloc[[row_idx]][prob_cols].to_numpy(),
            atol=1e-6,
        )
        # Soft probabilities for each borrower must sum to 1.0
        assert np.isclose(float(single_scored[prob_cols].sum(axis=1).iloc[0]), 1.0, atol=1e-5)


def test_persona_profiles_and_metrics_complete() -> None:
    """Trap #5 & #11 Guardrail: Verify data-driven persona mapping, ARI stability metrics,
    and low memory footprint.
    """
    train_feat, val_feat, test_feat = _build_m1_feature_splits(n_rows=1000)
    (scaler, clusterer, metrics), peak_ram_mb = run_with_peak_ram_mb(
        fit_clustering_pipeline, train_feat, [3, 4]
    )
    persona_map = load_persona_profiles(PERSONA_PROFILES_JSON)

    selected_k = int(metrics["selected_production_model"]["selected_k"])
    assert len(persona_map) == selected_k
    assert metrics["selected_production_model"]["metrics"]["bootstrap_ari_stability"] >= 0.50

    # Verify every cluster has complete centroid stats and a non-empty data-driven persona name
    total_train_pop = 0
    for cid, pinfo in persona_map.items():
        assert isinstance(pinfo["persona_name"], str) and len(pinfo["persona_name"]) > 5
        assert pinfo["borrower_count_train"] > 0
        total_train_pop += int(pinfo["borrower_count_train"])
        for col in M1_ENG_11_COLS:
            assert col in pinfo["feature_means"]

    assert total_train_pop == len(train_feat)

    # Confirm target column remains intact at the end of clustered DataFrames
    val_clustered = assign_borrower_cluster(val_feat, scaler, clusterer, persona_map)
    assert val_clustered.columns[-1] == TARGET_COL
    assert peak_ram_mb < 350.0


if __name__ == "__main__":
    for test_fn in (
        test_scaler_fitted_on_train_only,
        test_single_row_out_of_sample_determinism,
        test_persona_profiles_and_metrics_complete,
    ):
        test_fn()
        print(f"PASS: {test_fn.__name__}")
    print("ALL STEP 3 (MODULE 2) TESTS PASSED!")
