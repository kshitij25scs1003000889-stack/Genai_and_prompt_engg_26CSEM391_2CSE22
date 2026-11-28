"""Module 2 (Member 2): Data-Driven Borrower Persona Mapper & Out-of-Sample Cluster Assignment.

Guards against Technical Trap #4 (Deterministic Out-of-Sample Clustering) and
Technical Trap #5 (Data-Driven Personas vs Hardcoded Assumptions):
1. Inspects the actual fitted cluster centroids in original feature units (unscaled medians/means
   of utilization, payment-to-bill ratio, delinquency streak, and max payment delay) on the
   Training set and assigns distinct, human-readable Borrower Personas strictly from data.
2. Provides `assign_borrower_cluster()`, which deterministically assigns both batch DataFrames
   (Train/Val/Test) and single unseen borrower rows (`1 x 11` in Module 4's Streamlit UI) to:
   - `cluster_id` (int32: 0 .. K-1)
   - `cluster_prob_0` .. `cluster_prob_{K-1}` (float32 soft-assignment probabilities so Module 3's
     GBDT/LogReg ablation study receives smooth distance/probability signals in addition to ID).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.special import softmax

from src.config import M1_ENG_11_COLS, M2_ARTIFACTS_DIR, TARGET_COL
from src.m2_clustering.preprocessing import transform_behavioural_features

PERSONA_PROFILES_JSON: Path = M2_ARTIFACTS_DIR / "persona_profiles.json"


def _compute_soft_cluster_probabilities(
    X_scaled: np.ndarray,
    clusterer: Any,
) -> np.ndarray:
    """Compute strictly row-wise, deterministic soft-membership probabilities `(N, K)`.

    Why the temperature scale must depend ONLY on `clusterer.cluster_centers_`:
    If we used `np.median(sq_dists)` across the input batch `X_scaled`, then scoring a
    1-row DataFrame in Streamlit would have a different denominator than scoring a 4,500-row
    Test batch! By computing `centroid_scale` strictly from the frozen `cluster_centers_`
    matrix (`pdist` between centroids, which is a constant property of the fitted model),
    soft-membership probabilities are 100% identical between single-row and batch calls.
    """
    if hasattr(clusterer, "predict_proba"):
        probs = clusterer.predict_proba(X_scaled)
        return np.asarray(probs, dtype=np.float32)

    centers = np.asarray(clusterer.cluster_centers_, dtype=np.float64)
    sq_dists = cdist(X_scaled.astype(np.float64), centers, metric="sqeuclidean")

    # Constant temperature scale derived strictly from the frozen centroids (independent of batch size)
    centroid_pair_dists = cdist(centers, centers, metric="sqeuclidean")
    off_diag = centroid_pair_dists[~np.eye(len(centers), dtype=bool)]
    const_scale = max(float(np.mean(off_diag)) if len(off_diag) > 0 else 1.0, 1.0)

    probs = softmax(-sq_dists / (0.5 * const_scale), axis=1)
    return probs.astype(np.float32)


def derive_data_driven_personas(
    train_df: pd.DataFrame,
    train_cluster_ids: np.ndarray,
) -> dict[int, dict[str, Any]]:
    """Inspect actual Training set cluster profiles in original feature units and assign
    distinct, data-driven Borrower Persona titles and risk descriptions (Trap #5).
    """
    df_prof = train_df[M1_ENG_11_COLS].copy()
    df_prof["cluster_id"] = train_cluster_ids.astype(int)
    if TARGET_COL in train_df.columns:
        df_prof[TARGET_COL] = train_df[TARGET_COL].to_numpy(dtype=np.float32)

    unique_clusters = sorted(int(c) for c in np.unique(train_cluster_ids))
    raw_stats: dict[int, dict[str, Any]] = {}

    for cid in unique_clusters:
        sub = df_prof[df_prof["cluster_id"] == cid]
        feature_means = {col: round(float(sub[col].mean()), 4) for col in M1_ENG_11_COLS}
        feature_medians = {col: round(float(sub[col].median()), 4) for col in M1_ENG_11_COLS}
        obs_default_rate = (
            round(float(sub[TARGET_COL].mean()), 4)
            if TARGET_COL in sub.columns
            else None
        )
        raw_stats[cid] = {
            "cluster_id": cid,
            "borrower_count_train": int(len(sub)),
            "population_share_train": round(float(len(sub)) / max(len(df_prof), 1), 4),
            "observed_train_default_rate": obs_default_rate,
            "feature_means": feature_means,
            "feature_medians": feature_medians,
        }

    unassigned = set(unique_clusters)
    persona_map: dict[int, dict[str, Any]] = {}

    # 1. Identify highest delinquency severity cluster
    chronic_cid = max(
        unassigned,
        key=lambda c: (
            raw_stats[c]["feature_means"]["max_pay_delay_6m"],
            raw_stats[c]["feature_means"]["delinq_month_count"],
        ),
    )
    unassigned.remove(chronic_cid)
    persona_map[chronic_cid] = {
        **raw_stats[chronic_cid],
        "persona_name": "Chronic & Multi-Month Delinquents",
        "risk_tier": "High Behavioral Risk",
        "persona_summary": (
            "Borrowers exhibiting repeated payment delays (elevated max_pay_delay_6m and "
            "delinq_streak_latest) across the 6-month window."
        ),
    }

    if unassigned:
        # 2. Identify lowest-utilization / highest-fulfillment cluster ("Transactors & Full Payers")
        transactor_cid = min(
            unassigned,
            key=lambda c: (
                raw_stats[c]["feature_means"]["util_mean_6m"]
                - 0.25 * raw_stats[c]["feature_means"]["pay_to_bill_mean_5m"]
                + 0.50 * raw_stats[c]["feature_means"]["delinq_month_count"]
            ),
        )
        unassigned.remove(transactor_cid)
        persona_map[transactor_cid] = {
            **raw_stats[transactor_cid],
            "persona_name": "Transactors & Low-Utilization Full Payers",
            "risk_tier": "Low Behavioral Risk",
            "persona_summary": (
                "Cardholders who maintain low credit utilization and consistently settle "
                "prior statement balances on time."
            ),
        }

    if unassigned:
        # 3. Identify highest credit utilization revolver cluster
        revolver_cid = max(
            unassigned,
            key=lambda c: raw_stats[c]["feature_means"]["util_mean_6m"],
        )
        unassigned.remove(revolver_cid)
        persona_map[revolver_cid] = {
            **raw_stats[revolver_cid],
            "persona_name": "High-Utilization Revolving Borrowers",
            "risk_tier": "Moderate-to-Elevated Behavioral Risk",
            "persona_summary": (
                "Active credit Revolvers carrying high monthly statement balances relative "
                "to their credit limit while meeting minimum or partial payments."
            ),
        }

    # 4. Any remaining clusters (for K=4, 5, 6) labeled by their empirical trajectory signature
    for rank_idx, rem_cid in enumerate(
        sorted(
            unassigned,
            key=lambda c: raw_stats[c]["feature_means"]["delinq_month_count"],
            reverse=True,
        )
    ):
        means = raw_stats[rem_cid]["feature_means"]
        if means["delinq_month_count"] >= 0.40 or means["util_slope_6m"] > 0.01:
            pname = (
                "Recent Liquidity Shock & Rising Utilization"
                if rank_idx == 0
                else f"Intermittent Delinquency Segment ({rem_cid})"
            )
            rtier = "Elevated Behavioral Risk"
            psummary = (
                "Borrowers showing recent payment slippage or upward credit utilization velocity "
                "over the 6-month observation window."
            )
        else:
            pname = (
                "Moderate-Utilization Revolver Stabilizers"
                if rank_idx == 0
                else f"Balanced Revolving Segment ({rem_cid})"
            )
            rtier = "Moderate Behavioral Risk"
            psummary = (
                "Borrowers with moderate statement utilization and stable repayment trajectories."
            )

        persona_map[rem_cid] = {
            **raw_stats[rem_cid],
            "persona_name": pname,
            "risk_tier": rtier,
            "persona_summary": psummary,
        }

    return {cid: persona_map[cid] for cid in unique_clusters}


def save_persona_profiles(
    persona_map: dict[int, dict[str, Any]],
    output_path: Path = PERSONA_PROFILES_JSON,
) -> None:
    """Save the data-driven cluster persona profiles to JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    serializable = {str(k): v for k, v in persona_map.items()}
    output_path.write_text(json.dumps(serializable, indent=2), encoding="utf-8")


def load_persona_profiles(path: Path = PERSONA_PROFILES_JSON) -> dict[int, dict[str, Any]]:
    """Load the saved persona profile dictionary keyed by integer `cluster_id`."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {int(k): v for k, v in raw.items()}


def assign_borrower_cluster(
    df_eng: pd.DataFrame,
    scaler: Any,
    clusterer: Any,
    persona_map: dict[int, dict[str, Any]] | None = None,
) -> pd.DataFrame:
    """Deterministically assign `cluster_id` and soft-membership probability columns
    (`cluster_prob_0 .. cluster_prob_{K-1}`) to any DataFrame (Train, Val, Test, or 1-row UI input).
    """
    out = df_eng.copy()
    X_scaled = transform_behavioural_features(out, scaler, feature_cols=M1_ENG_11_COLS)

    cluster_ids = np.asarray(clusterer.predict(X_scaled), dtype=np.int32)
    probs = _compute_soft_cluster_probabilities(X_scaled, clusterer)
    n_clusters = probs.shape[1]

    target_series = out.pop(TARGET_COL) if TARGET_COL in out.columns else None

    out["cluster_id"] = cluster_ids
    for k in range(n_clusters):
        out[f"cluster_prob_{k}"] = probs[:, k].astype(np.float32)

    if persona_map is not None:
        out.attrs["persona_names"] = {
            int(k): v["persona_name"] for k, v in persona_map.items()
        }

    if target_series is not None:
        out[TARGET_COL] = target_series.astype(np.int32)

    return out
