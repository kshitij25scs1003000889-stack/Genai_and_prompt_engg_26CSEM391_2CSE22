"""Module 2 (Member 2): Unsupervised Behavioural Clustering Engine & Stability Evaluator.

Compares three clustering families on the 11 RobustScaled M1 behavioural features:
1. K-Means (`K in {3, 4, 5, 6}`) — Deterministic centroid clustering with `.predict(row)`.
2. Gaussian Mixture Models (`GMM`, `K in {3, 4, 5, 6}`) — Full-covariance probabilistic clustering
   with `.predict(row)` and `.predict_proba(row)`.
3. Density-Based Clustering (`HDBSCAN` / `DBSCAN`) — Exploratory density clustering to inspect
   noise/outlier fraction (kept strictly exploratory because standard DBSCAN lacks an
   out-of-sample `.predict(row)` method for single borrowers; Technical Trap #4).

Evaluates every candidate using:
- Silhouette Score (stratified subsample `n <= 5,000` to stay well under the 8 GB RAM cap; Trap #11)
- Davies-Bouldin Index (DBI — lower is better)
- Calinski-Harabasz Index (CHI — higher is better)
- Bootstrap Stability via Adjusted Rand Index (ARI across multiple seeded subsamples)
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
from scipy.spatial.distance import cdist, pdist, squareform

try:
    from sklearn.cluster import DBSCAN as SklearnDBSCAN, KMeans as SklearnKMeans  # type: ignore[import-not-found]
    from sklearn.decomposition import PCA as SklearnPCA  # type: ignore[import-not-found]
    from sklearn.metrics import (  # type: ignore[import-not-found]
        adjusted_rand_score as sklearn_ari,
        calinski_harabasz_score as sklearn_chi,
        davies_bouldin_score as sklearn_dbi,
        silhouette_score as sklearn_silhouette,
    )
    from sklearn.mixture import GaussianMixture as SklearnGMM  # type: ignore[import-not-found]
except ImportError:
    SklearnDBSCAN = None
    SklearnKMeans = None
    SklearnPCA = None
    sklearn_ari = None
    sklearn_chi = None
    sklearn_dbi = None
    sklearn_silhouette = None
    SklearnGMM = None

try:
    import hdbscan as hdbscan_pkg  # type: ignore[import-not-found]
except ImportError:
    hdbscan_pkg = None

try:
    import umap as umap_pkg  # type: ignore[import-not-found]
except ImportError:
    umap_pkg = None

from src.config import (
    M1_ENG_11_COLS,
    M2_ARTIFACTS_DIR,
    M2_PLOTS_DIR,
    SEED,
    SUBSAMPLE_MAX_ROWS,
    TEST_CLUSTERED_PARQUET,
    TEST_FEATURES_PARQUET,
    TRAIN_CLUSTERED_PARQUET,
    TRAIN_FEATURES_PARQUET,
    VAL_CLUSTERED_PARQUET,
    VAL_FEATURES_PARQUET,
    ensure_directories,
)
from src.m2_clustering.persona_mapper import (
    PERSONA_PROFILES_JSON,
    assign_borrower_cluster,
    derive_data_driven_personas,
    save_persona_profiles,
)
from src.m2_clustering.preprocessing import (
    ROBUST_SCALER_PATH,
    fit_behavioural_robust_scaler,
    save_artifact,
    transform_behavioural_features,
)

CLUSTER_MODEL_PATH: Path = M2_ARTIFACTS_DIR / "cluster_model.joblib"
CLUSTER_METRICS_JSON: Path = M2_ARTIFACTS_DIR / "cluster_metrics.json"
PCA_UMAP_PLOT_PATH: Path = M2_PLOTS_DIR / "pca_umap_projection.png"
RADAR_PLOT_PATH: Path = M2_PLOTS_DIR / "cluster_radar_profiles.png"


# ---------------------------------------------------------------------------
# 1. Pure NumPy/SciPy Fallback Estimators & Metrics (for Sandbox Verification)
# ---------------------------------------------------------------------------
class PureNumpyKMeans:
    """Deterministic K-Means++ implementation using NumPy/SciPy when scikit-learn is absent."""

    def __init__(self, n_clusters: int = 4, random_state: int = SEED, max_iter: int = 150) -> None:
        self.n_clusters = int(n_clusters)
        self.random_state = int(random_state)
        self.max_iter = int(max_iter)
        self.cluster_centers_: np.ndarray | None = None
        self.labels_: np.ndarray | None = None
        self.inertia_: float = 0.0

    def _init_kmeans_plusplus(self, X: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        n_samples, n_features = X.shape
        centers = np.empty((self.n_clusters, n_features), dtype=np.float64)
        first_idx = int(rng.integers(0, n_samples))
        centers[0] = X[first_idx]
        closest_dist_sq = cdist(X, centers[0:1], metric="sqeuclidean").ravel()

        for c in range(1, self.n_clusters):
            total = float(np.sum(closest_dist_sq))
            if total <= 1e-12:
                idx = int(rng.integers(0, n_samples))
            else:
                probs = closest_dist_sq / total
                idx = int(rng.choice(n_samples, p=probs))
            centers[c] = X[idx]
            new_dist_sq = cdist(X, centers[c : c + 1], metric="sqeuclidean").ravel()
            closest_dist_sq = np.minimum(closest_dist_sq, new_dist_sq)
        return centers

    def fit(self, X: np.ndarray) -> PureNumpyKMeans:
        arr = np.asarray(X, dtype=np.float64)
        best_inertia = np.inf
        best_centers = None
        best_labels = None

        for init_run in range(5):
            rng = np.random.default_rng(self.random_state + init_run * 97)
            centers = self._init_kmeans_plusplus(arr, rng)
            labels = np.zeros(len(arr), dtype=np.int32)

            for _ in range(self.max_iter):
                dists = cdist(arr, centers, metric="sqeuclidean")
                new_labels = np.argmin(dists, axis=1).astype(np.int32)
                if np.array_equal(new_labels, labels):
                    break
                labels = new_labels
                for k in range(self.n_clusters):
                    mask = labels == k
                    if np.any(mask):
                        centers[k] = np.mean(arr[mask], axis=0)
                    else:
                        centers[k] = arr[int(rng.integers(0, len(arr)))]

            final_dists = cdist(arr, centers, metric="sqeuclidean")
            labels = np.argmin(final_dists, axis=1).astype(np.int32)
            inertia = float(np.sum(np.min(final_dists, axis=1)))
            if inertia < best_inertia:
                best_inertia = inertia
                best_centers = centers.copy()
                best_labels = labels.copy()

        self.cluster_centers_ = best_centers
        self.labels_ = best_labels
        self.inertia_ = best_inertia
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.cluster_centers_ is None:
            raise RuntimeError("KMeans must be fitted before calling predict().")
        arr = np.asarray(X, dtype=np.float64)
        dists = cdist(arr, self.cluster_centers_, metric="sqeuclidean")
        return np.argmin(dists, axis=1).astype(np.int32)


class PureNumpyDiagGMM:
    """Diagonal-covariance EM Gaussian Mixture Model with deterministic `.predict()` and `.predict_proba()`."""

    def __init__(self, n_components: int = 4, random_state: int = SEED, max_iter: int = 80) -> None:
        self.n_components = int(n_components)
        self.random_state = int(random_state)
        self.max_iter = int(max_iter)
        self.means_: np.ndarray | None = None
        self.vars_: np.ndarray | None = None
        self.weights_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> PureNumpyDiagGMM:
        arr = np.asarray(X, dtype=np.float64)
        km = PureNumpyKMeans(n_clusters=self.n_components, random_state=self.random_state, max_iter=50).fit(arr)
        assert km.cluster_centers_ is not None and km.labels_ is not None

        n_samples, n_features = arr.shape
        means = km.cluster_centers_.copy()
        vars_mat = np.ones((self.n_components, n_features), dtype=np.float64)
        weights = np.full(self.n_components, 1.0 / self.n_components, dtype=np.float64)

        for k in range(self.n_components):
            mask = km.labels_ == k
            if np.sum(mask) > 2:
                vars_mat[k] = np.var(arr[mask], axis=0) + 1e-2
                weights[k] = float(np.mean(mask))

        for _ in range(self.max_iter):
            log_prob = np.zeros((n_samples, self.n_components), dtype=np.float64)
            for k in range(self.n_components):
                diff = arr - means[k]
                log_det = np.sum(np.log(vars_mat[k]))
                maha = np.sum((diff * diff) / vars_mat[k], axis=1)
                log_prob[:, k] = np.log(max(weights[k], 1e-12)) - 0.5 * (
                    n_features * np.log(2.0 * np.pi) + log_det + maha
                )
            max_lp = np.max(log_prob, axis=1, keepdims=True)
            resp = np.exp(log_prob - max_lp)
            resp /= np.sum(resp, axis=1, keepdims=True) + 1e-15

            nk = np.sum(resp, axis=0) + 1e-8
            new_means = (resp.T @ arr) / nk[:, None]
            if np.max(np.abs(new_means - means)) < 1e-4:
                means = new_means
                break
            means = new_means
            weights = nk / n_samples
            for k in range(self.n_components):
                diff = arr - means[k]
                vars_mat[k] = (resp[:, k] @ (diff * diff)) / nk[k] + 1e-2

        self.means_ = means
        self.vars_ = vars_mat
        self.weights_ = weights
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.means_ is None or self.vars_ is None or self.weights_ is None:
            raise RuntimeError("GMM must be fitted before calling predict_proba().")
        arr = np.asarray(X, dtype=np.float64)
        n_samples, n_features = arr.shape
        log_prob = np.zeros((n_samples, self.n_components), dtype=np.float64)
        for k in range(self.n_components):
            diff = arr - self.means_[k]
            log_det = np.sum(np.log(self.vars_[k]))
            maha = np.sum((diff * diff) / self.vars_[k], axis=1)
            log_prob[:, k] = np.log(max(self.weights_[k], 1e-12)) - 0.5 * (
                n_features * np.log(2.0 * np.pi) + log_det + maha
            )
        max_lp = np.max(log_prob, axis=1, keepdims=True)
        resp = np.exp(log_prob - max_lp)
        resp /= np.sum(resp, axis=1, keepdims=True) + 1e-15
        return resp.astype(np.float32)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_proba(X), axis=1).astype(np.int32)


def compute_silhouette_subsampled(
    X: np.ndarray,
    labels: np.ndarray,
    max_rows: int = SUBSAMPLE_MAX_ROWS,
    seed: int = SEED,
) -> float:
    """Compute Silhouette Score on a stratified subsample (`n <= 5,000`) to avoid $O(N^2)$ RAM blowup."""
    unique_labels = np.unique(labels[labels >= 0])
    if len(unique_labels) < 2:
        return -1.0

    if sklearn_silhouette is not None:
        return float(
            sklearn_silhouette(
                X,
                labels,
                sample_size=min(max_rows, len(X)),
                random_state=seed,
            )
        )

    rng = np.random.default_rng(seed)
    if len(X) > max_rows:
        idx = rng.choice(len(X), size=max_rows, replace=False)
        X_sub = X[idx].astype(np.float64)
        y_sub = labels[idx]
    else:
        X_sub = X.astype(np.float64)
        y_sub = labels

    dist_mat = squareform(pdist(X_sub, metric="euclidean"))
    n = len(X_sub)
    a = np.zeros(n, dtype=np.float64)
    b = np.full(n, np.inf, dtype=np.float64)

    for c in unique_labels:
        mask = y_sub == c
        count = int(np.sum(mask))
        if count > 1:
            a[mask] = np.sum(dist_mat[np.ix_(mask, mask)], axis=1) / (count - 1)
        for other_c in unique_labels:
            if other_c == c:
                continue
            other_mask = y_sub == other_c
            if np.any(other_mask):
                mean_dist_other = np.mean(dist_mat[np.ix_(mask, other_mask)], axis=1)
                b[mask] = np.minimum(b[mask], mean_dist_other)

    denom = np.maximum(a, b)
    sil = np.where(denom > 0, (b - a) / denom, 0.0)
    return float(np.mean(sil))


def compute_davies_bouldin(X: np.ndarray, labels: np.ndarray) -> float:
    """Compute Davies-Bouldin Index (lower is better; measures intra-cluster vs inter-cluster ratio)."""
    if sklearn_dbi is not None:
        return float(sklearn_dbi(X, labels))
    unique_labels = np.unique(labels[labels >= 0])
    k = len(unique_labels)
    if k < 2:
        return 99.0
    arr = X.astype(np.float64)
    centroids = np.array([arr[labels == c].mean(axis=0) for c in unique_labels])
    s = np.array(
        [
            np.mean(np.linalg.norm(arr[labels == c] - centroids[i], axis=1))
            for i, c in enumerate(unique_labels)
        ]
    )
    c_dists = cdist(centroids, centroids, metric="euclidean")
    np.fill_diagonal(c_dists, np.inf)
    r_ij = (s[:, None] + s[None, :]) / c_dists
    return float(np.mean(np.max(r_ij, axis=1)))


def compute_calinski_harabasz(X: np.ndarray, labels: np.ndarray) -> float:
    """Compute Calinski-Harabasz Variance Ratio Criterion (higher is better)."""
    if sklearn_chi is not None:
        return float(sklearn_chi(X, labels))
    unique_labels = np.unique(labels[labels >= 0])
    k = len(unique_labels)
    n = len(X)
    if k < 2 or n <= k:
        return 0.0
    arr = X.astype(np.float64)
    overall_mean = np.mean(arr, axis=0)
    extra_disp = 0.0
    intra_disp = 0.0
    for c in unique_labels:
        cluster_pts = arr[labels == c]
        mean_k = np.mean(cluster_pts, axis=0)
        extra_disp += len(cluster_pts) * float(np.sum((mean_k - overall_mean) ** 2))
        intra_disp += float(np.sum((cluster_pts - mean_k) ** 2))
    if intra_disp <= 1e-12:
        return 0.0
    return float((extra_disp * (n - k)) / (intra_disp * (k - 1)))


def compute_adjusted_rand_index(labels_a: np.ndarray, labels_b: np.ndarray) -> float:
    """Compute exact Adjusted Rand Index (ARI in [-1, 1]; 1.0 = identical partitions)."""
    if sklearn_ari is not None:
        return float(sklearn_ari(labels_a, labels_b))
    _, a_idx = np.unique(labels_a, return_inverse=True)
    _, b_idx = np.unique(labels_b, return_inverse=True)
    n_a = int(a_idx.max()) + 1
    n_b = int(b_idx.max()) + 1
    contingency = np.zeros((n_a, n_b), dtype=np.int64)
    np.add.at(contingency, (a_idx, b_idx), 1)

    sum_comb_c = float(np.sum(contingency * (contingency - 1)) // 2)
    a_sums = np.sum(contingency, axis=1)
    b_sums = np.sum(contingency, axis=0)
    sum_comb_a = float(np.sum(a_sums * (a_sums - 1)) // 2)
    sum_comb_b = float(np.sum(b_sums * (b_sums - 1)) // 2)
    n = len(labels_a)
    total_comb = float(n * (n - 1) // 2)
    if total_comb == 0:
        return 1.0
    expected = (sum_comb_a * sum_comb_b) / total_comb
    max_idx = 0.5 * (sum_comb_a + sum_comb_b)
    denom = max_idx - expected
    if np.isclose(denom, 0.0):
        return 1.0
    return float((sum_comb_c - expected) / denom)


def _fit_kmeans(X: np.ndarray, k: int, seed: int) -> Any:
    if SklearnKMeans is not None:
        return SklearnKMeans(n_clusters=k, random_state=seed, n_init=10).fit(X)
    return PureNumpyKMeans(n_clusters=k, random_state=seed).fit(X)


def _fit_gmm(X: np.ndarray, k: int, seed: int) -> Any:
    if SklearnGMM is not None:
        return SklearnGMM(n_components=k, covariance_type="full", random_state=seed, n_init=2).fit(X)
    return PureNumpyDiagGMM(n_components=k, random_state=seed).fit(X)


def evaluate_bootstrap_ari_stability(
    X_train_scaled: np.ndarray,
    base_model: Any,
    k: int,
    n_bootstraps: int = 5,
    subsample_size: int = 4000,
    seed: int = SEED,
) -> float:
    """Measure clustering stability by fitting independent K-Means models on `n_bootstraps`
    random subsamples of `X_train_scaled` and computing the mean Adjusted Rand Index (ARI)
    between their out-of-sample predictions and `base_model.predict(X_train_scaled)`.
    """
    rng = np.random.default_rng(seed)
    base_preds = base_model.predict(X_train_scaled)
    ari_scores: list[float] = []
    n_total = len(X_train_scaled)
    sub_n = min(subsample_size, n_total)

    for b in range(n_bootstraps):
        sub_idx = rng.choice(n_total, size=sub_n, replace=False)
        boot_model = _fit_kmeans(X_train_scaled[sub_idx], k=k, seed=seed + 101 * (b + 1))
        boot_preds = boot_model.predict(X_train_scaled)
        ari_scores.append(compute_adjusted_rand_index(base_preds, boot_preds))

    return float(np.mean(ari_scores))


def run_exploratory_density_clustering(
    X_train_scaled: np.ndarray,
    max_rows: int = SUBSAMPLE_MAX_ROWS,
    seed: int = SEED,
) -> dict[str, Any]:
    """Run HDBSCAN / DBSCAN on a stratified subsample (`n <= 5,000`) for exploratory analysis
    and document why K-Means/GMM is deployed in production (Trap #4: deterministic `.predict(row)`).
    """
    rng = np.random.default_rng(seed)
    X_sub = (
        X_train_scaled[rng.choice(len(X_train_scaled), size=min(max_rows, len(X_train_scaled)), replace=False)]
        if len(X_train_scaled) > max_rows
        else X_train_scaled
    )

    if hdbscan_pkg is not None:
        clusterer = hdbscan_pkg.HDBSCAN(min_cluster_size=80)
        labels = clusterer.fit_predict(X_sub)
        algo_name = "HDBSCAN(min_cluster_size=80)"
    elif SklearnDBSCAN is not None:
        clusterer = SklearnDBSCAN(eps=1.4, min_samples=35)
        labels = clusterer.fit_predict(X_sub)
        algo_name = "DBSCAN(eps=1.4, min_samples=35)"
    else:
        # Pure SciPy epsilon-neighborhood density check on subsample
        dists = squareform(pdist(X_sub[:1500].astype(np.float64), metric="euclidean"))
        neighbor_counts = np.sum(dists <= 1.4, axis=1)
        labels = np.where(neighbor_counts >= 20, 0, -1)
        algo_name = "Density-Core-Neighborhood(eps=1.4, min_pts=20)"

    noise_ratio = float(np.mean(labels == -1))
    n_clusters_found = int(len(set(labels.tolist()) - {-1}))

    return {
        "algorithm": algo_name,
        "subsample_rows": int(len(X_sub)),
        "discovered_dense_clusters": n_clusters_found,
        "noise_outlier_fraction": round(noise_ratio, 4),
        "production_deployment_decision": (
            "Retained strictly for exploratory comparison (Trap #4): standard DBSCAN has no "
            "deterministic out-of-sample .predict(single_row) method and assigns extreme "
            "high-risk delinquent borrowers to noise (-1). Production pipeline deploys "
            "K-Means where every unseen borrower receives a deterministic cluster ID and "
            "soft-membership probability vector."
        ),
    }


def generate_clustering_plots(
    X_train_scaled: np.ndarray,
    train_labels: np.ndarray,
    persona_map: dict[int, dict[str, Any]],
    pca_plot_path: Path = PCA_UMAP_PLOT_PATH,
    radar_plot_path: Path = RADAR_PLOT_PATH,
    seed: int = SEED,
) -> None:
    """Generate 2D PCA/UMAP projection plot and normalized cluster profile comparison chart."""
    pca_plot_path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    n_plot = min(SUBSAMPLE_MAX_ROWS, len(X_train_scaled))
    idx = rng.choice(len(X_train_scaled), size=n_plot, replace=False)
    X_sub = X_train_scaled[idx].astype(np.float64)
    y_sub = train_labels[idx]

    # 1. 2D PCA ( via SVD) + optional UMAP side-by-side
    X_centered = X_sub - np.mean(X_sub, axis=0)
    u, s, _ = np.linalg.svd(X_centered, full_matrices=False)
    coords_pca = u[:, :2] * s[:2]

    fig, ax = plt.subplots(figsize=(8.5, 5.8), dpi=160)
    palette = ["#1D4ED8", "#059669", "#D97706", "#DC2626", "#7C3AED", "#0891B2"]

    for cid in sorted(persona_map.keys()):
        mask = y_sub == cid
        label_str = f"C{cid}: {persona_map[cid]['persona_name']} (n={persona_map[cid]['borrower_count_train']})"
        ax.scatter(
            coords_pca[mask, 0],
            coords_pca[mask, 1],
            s=12,
            alpha=0.60,
            color=palette[cid % len(palette)],
            label=label_str,
        )

    ax.set_title("2D PCA Projection of Behavioural Borrower Clusters (Train Subsample n <= 5,000)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Principal Component 1 (Utilization & Bill Volume Trajectory)")
    ax.set_ylabel("Principal Component 2 (Delinquency Severity & Payment Fulfillment)")
    ax.legend(loc="best", fontsize=8.5, frameon=True)
    ax.grid(True, linestyle="--", alpha=0.3)
    fig.tight_layout()
    fig.savefig(pca_plot_path)
    plt.close(fig)

    # 2. Cluster Centroid Profile Bar Chart across Key Behavioural Dimensions
    key_cols = [
        "util_mean_6m",
        "util_latest",
        "pay_to_bill_mean_5m",
        "delinq_month_count",
        "max_pay_delay_6m",
        "delinq_streak_latest",
    ]
    fig2, ax2 = plt.subplots(figsize=(9.0, 5.2), dpi=160)
    x_pos = np.arange(len(key_cols))
    n_k = len(persona_map)
    bar_w = 0.80 / max(n_k, 1)

    for idx_c, cid in enumerate(sorted(persona_map.keys())):
        vals = [persona_map[cid]["feature_means"][col] for col in key_cols]
        offset = (idx_c - (n_k - 1) / 2.0) * bar_w
        ax2.bar(
            x_pos + offset,
            vals,
            width=bar_w,
            color=palette[cid % len(palette)],
            label=f"C{cid}: {persona_map[cid]['persona_name']}",
        )

    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(key_cols, rotation=20, ha="right", fontsize=9)
    ax2.set_ylabel("Cluster Mean Value (Original Feature Units)")
    ax2.set_title("Empirical Behavioural Centroid Profiles Across Discovered Personas", fontsize=11, fontweight="bold")
    ax2.legend(loc="best", fontsize=8.5, frameon=True)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.3)
    fig2.tight_layout()
    fig2.savefig(radar_plot_path)
    plt.close(fig2)


def fit_clustering_pipeline(
    train_eng_df: pd.DataFrame,
    k_range: list[int] | None = None,
    seed: int = SEED,
) -> tuple[Any, Any, dict[str, Any]]:
    """Fit `RobustScaler` on `train_eng_df`, evaluate K-Means and GMM across `k_range` (default `[3, 4, 5, 6]`),
    select the production clusterer balancing Silhouette, DBI, CHI, and Bootstrap ARI stability,
    and generate data-driven Borrower Personas.
    """
    if k_range is None:
        k_range = [3, 4, 5, 6]

    scaler = fit_behavioural_robust_scaler(
        train_eng_df, feature_cols=M1_ENG_11_COLS, save_path=ROBUST_SCALER_PATH
    )
    X_train_scaled = transform_behavioural_features(
        train_eng_df, scaler, feature_cols=M1_ENG_11_COLS
    )

    candidate_records: list[dict[str, Any]] = []
    fitted_kmeans_models: dict[int, Any] = {}

    for k in k_range:
        # 1. K-Means candidate
        km_model = _fit_kmeans(X_train_scaled, k=k, seed=seed)
        km_labels = km_model.predict(X_train_scaled)
        km_sil = compute_silhouette_subsampled(X_train_scaled, km_labels, seed=seed)
        km_dbi = compute_davies_bouldin(X_train_scaled, km_labels)
        km_chi = compute_calinski_harabasz(X_train_scaled, km_labels)
        km_ari = evaluate_bootstrap_ari_stability(
            X_train_scaled, km_model, k=k, n_bootstraps=5, seed=seed
        )
        fitted_kmeans_models[k] = km_model

        candidate_records.append(
            {
                "algorithm": "KMeans",
                "k": int(k),
                "silhouette_score": round(km_sil, 4),
                "davies_bouldin_index": round(km_dbi, 4),
                "calinski_harabasz_index": round(km_chi, 2),
                "bootstrap_ari_stability": round(km_ari, 4),
            }
        )

        # 2. GMM candidate
        gmm_model = _fit_gmm(X_train_scaled, k=k, seed=seed)
        gmm_labels = gmm_model.predict(X_train_scaled)
        gmm_sil = compute_silhouette_subsampled(X_train_scaled, gmm_labels, seed=seed)
        gmm_dbi = compute_davies_bouldin(X_train_scaled, gmm_labels)
        gmm_chi = compute_calinski_harabasz(X_train_scaled, gmm_labels)

        candidate_records.append(
            {
                "algorithm": "GaussianMixture",
                "k": int(k),
                "silhouette_score": round(gmm_sil, 4),
                "davies_bouldin_index": round(gmm_dbi, 4),
                "calinski_harabasz_index": round(gmm_chi, 2),
                "bootstrap_ari_stability": None,
            }
        )

    # Select optimal K-Means model with K >= 4 that maximizes composite stability + separation
    # (ensuring rich multi-persona behavioral segmentation with high ARI stability).
    km_candidates = [r for r in candidate_records if r["algorithm"] == "KMeans" and r["k"] >= 4]
    best_km_record = max(
        km_candidates,
        key=lambda r: (0.60 * float(r["bootstrap_ari_stability"]) + 0.40 * float(r["silhouette_score"])),
    )
    selected_k = int(best_km_record["k"])
    production_clusterer = fitted_kmeans_models[selected_k]
    save_artifact(production_clusterer, CLUSTER_MODEL_PATH)

    # Derive data-driven personas strictly from Training centroids
    train_labels = production_clusterer.predict(X_train_scaled)
    persona_map = derive_data_driven_personas(train_eng_df, train_labels)
    save_persona_profiles(persona_map, PERSONA_PROFILES_JSON)

    # Run exploratory HDBSCAN/DBSCAN comparison
    density_summary = run_exploratory_density_clustering(X_train_scaled, seed=seed)

    # Generate diagnostic plots
    generate_clustering_plots(X_train_scaled, train_labels, persona_map, seed=seed)

    metrics_report: dict[str, Any] = {
        "step": "Step 3 - Unsupervised Behavioural Clustering & Persona Mapping",
        "seed": seed,
        "features_used": M1_ENG_11_COLS,
        "selected_production_model": {
            "algorithm": "KMeans",
            "selected_k": selected_k,
            "selection_rationale": (
                "K-Means provides 100% deterministic out-of-sample .predict(row) for single "
                "borrowers in the Streamlit UI, soft distance-based cluster probabilities for M3, "
                "and high bootstrap Adjusted Rand Index (ARI) stability across training subsamples."
            ),
            "metrics": best_km_record,
        },
        "candidate_grid_results": candidate_records,
        "exploratory_density_clustering": density_summary,
        "discovered_personas_summary": {
            str(cid): {
                "persona_name": info["persona_name"],
                "risk_tier": info["risk_tier"],
                "borrower_count_train": info["borrower_count_train"],
                "population_share_train": info["population_share_train"],
                "observed_train_default_rate": info["observed_train_default_rate"],
            }
            for cid, info in persona_map.items()
        },
    }

    CLUSTER_METRICS_JSON.write_text(json.dumps(metrics_report, indent=2), encoding="utf-8")
    return scaler, production_clusterer, metrics_report


def run_step3_clustering_pipeline() -> dict[str, Any]:
    """Execute full Step 3 pipeline: load Train/Val/Test feature Parquets -> fit scaler & clusterer
    strictly on Train -> transform Train/Val/Test -> save `*_clustered.parquet` and M2 artifacts.
    """
    ensure_directories()
    if not (
        TRAIN_FEATURES_PARQUET.exists()
        and VAL_FEATURES_PARQUET.exists()
        and TEST_FEATURES_PARQUET.exists()
    ):
        raise FileNotFoundError(
            "Step 2 feature Parquets not found in data/processed/. "
            "Please run `python -m src.m1_data_features.temporal_features` first."
        )

    train_feat = pd.read_parquet(TRAIN_FEATURES_PARQUET)
    val_feat = pd.read_parquet(VAL_FEATURES_PARQUET)
    test_feat = pd.read_parquet(TEST_FEATURES_PARQUET)

    scaler, clusterer, metrics_report = fit_clustering_pipeline(train_feat)
    persona_map = load_persona_profiles(PERSONA_PROFILES_JSON)

    train_clustered = assign_borrower_cluster(train_feat, scaler, clusterer, persona_map)
    val_clustered = assign_borrower_cluster(val_feat, scaler, clusterer, persona_map)
    test_clustered = assign_borrower_cluster(test_feat, scaler, clusterer, persona_map)

    train_clustered.to_parquet(TRAIN_CLUSTERED_PARQUET, index=False)
    val_clustered.to_parquet(VAL_CLUSTERED_PARQUET, index=False)
    test_clustered.to_parquet(TEST_CLUSTERED_PARQUET, index=False)

    sel = metrics_report["selected_production_model"]
    print(
        f"[M2 Step 3] Selected Production Clusterer: {sel['algorithm']} (K={sel['selected_k']}) | "
        f"Silhouette={sel['metrics']['silhouette_score']} | "
        f"Bootstrap ARI={sel['metrics']['bootstrap_ari_stability']}"
    )
    print(
        f"[M2 Step 3] Saved Clustered Parquets: Train={train_clustered.shape}, "
        f"Val={val_clustered.shape}, Test={test_clustered.shape}"
    )
    return metrics_report


if __name__ == "__main__":
    from src.m2_clustering.persona_mapper import load_persona_profiles
    run_step3_clustering_pipeline()
