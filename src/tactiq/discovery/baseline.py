"""Classical clustering baselines (StandardScaler + K-Means & GMM) with no leakage."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from tactiq.features.team_state import FEATURE_COLUMNS


@dataclass(frozen=True)
class ClusterSweepEntry:
    """Diagnostics for one k value fitted strictly on training data."""

    k: int
    n_train: int
    kmeans_silhouette: float
    kmeans_inertia: float
    kmeans_occupancy_pct: tuple[float, ...]
    gmm_bic: float
    gmm_aic: float
    gmm_silhouette: float
    gmm_mean_entropy: float
    gmm_occupancy_pct: tuple[float, ...]


@dataclass(frozen=True)
class CrossMatchModel:
    """Frozen train-fitted StandardScaler + K-Means + GMM bundle."""

    train_match_id: str
    feature_columns: tuple[str, ...]
    k: int
    random_state: int
    scaler: StandardScaler
    kmeans: KMeans
    gmm: GaussianMixture

    def predict(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return `(kmeans_labels, gmm_labels, gmm_probs)` using the frozen train scaler."""
        x = df.loc[:, list(self.feature_columns)].to_numpy(dtype=np.float64)
        if not np.all(np.isfinite(x)):
            raise ValueError("Input features contain non-finite values")
        x_scaled = self.scaler.transform(x)
        km_labels = self.kmeans.predict(x_scaled)
        gm_probs = self.gmm.predict_proba(x_scaled)
        gm_labels = np.argmax(gm_probs, axis=1)
        return km_labels, gm_labels, gm_probs


@dataclass(frozen=True)
class CrossMatchEvaluation:
    """Train-to-test evaluation metrics with zero test leakage."""

    model: CrossMatchModel
    test_match_id: str
    n_train: int
    n_test: int
    train_kmeans_silhouette: float
    test_kmeans_silhouette: float
    train_gmm_bic: float
    train_gmm_silhouette: float
    test_gmm_silhouette: float
    train_gmm_mean_entropy: float
    test_gmm_mean_entropy: float
    train_kmeans_occupancy_pct: tuple[float, ...]
    test_kmeans_occupancy_pct: tuple[float, ...]
    train_gmm_occupancy_pct: tuple[float, ...]
    test_gmm_occupancy_pct: tuple[float, ...]


def predictive_entropy(probs: np.ndarray) -> np.ndarray:
    """Shannon predictive entropy (nats) per row: H(p) = -sum(p * log(p))."""
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-15, 1.0)
    return -np.sum(p * np.log(p), axis=1)


def min_mahalanobis_distances(model: CrossMatchModel, df: pd.DataFrame) -> np.ndarray:
    """Minimum Mahalanobis distance to any frozen GMM component in standardized space.

    Uses scikit-learn's `precisions_cholesky_` directly: for full covariance,
    d_M(x, mu_c) = || (x - mu_c) @ precisions_cholesky_[c] ||_2.
    """
    x = df.loc[:, list(model.feature_columns)].to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(x)):
        raise ValueError("Input features contain non-finite values")
    x_scaled = model.scaler.transform(x)
    gmm = model.gmm
    if gmm.covariance_type != "full":
        raise NotImplementedError(
            f"min_mahalanobis_distances currently supports covariance_type='full', got {gmm.covariance_type!r}"
        )
    dists_sq = np.empty((len(x_scaled), gmm.n_components), dtype=np.float64)
    for c in range(gmm.n_components):
        y = (x_scaled - gmm.means_[c]) @ gmm.precisions_cholesky_[c]
        dists_sq[:, c] = np.sum(y * y, axis=1)
    return np.sqrt(np.min(dists_sq, axis=1))


def _occupancy_pct(labels: np.ndarray, k: int) -> tuple[float, ...]:
    n = len(labels)
    if n == 0:
        return tuple(0.0 for _ in range(k))
    counts = np.bincount(labels, minlength=k)[:k]
    return tuple(float(c / n * 100.0) for c in counts)


def _safe_silhouette(x_scaled: np.ndarray, labels: np.ndarray, random_state: int) -> float:
    n_unique = len(np.unique(labels))
    if n_unique < 2 or n_unique >= len(x_scaled):
        return float("nan")
    sample_size = min(len(x_scaled), 10_000) if len(x_scaled) > 10_000 else None
    return float(
        silhouette_score(x_scaled, labels, sample_size=sample_size, random_state=random_state)
    )


def sweep_k_baselines(
    train_df: pd.DataFrame,
    *,
    feature_columns: tuple[str, ...] = FEATURE_COLUMNS,
    k_values: tuple[int, ...] = (3, 4, 5, 6),
    random_state: int = 42,
) -> list[ClusterSweepEntry]:
    """Fit StandardScaler once on train_df and evaluate K-Means & GMM across `k_values`."""
    x_train = train_df.loc[:, list(feature_columns)].to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(x_train)):
        raise ValueError("train_df features contain non-finite values")
    scaler = StandardScaler().fit(x_train)
    x_scaled = scaler.transform(x_train)

    entries: list[ClusterSweepEntry] = []
    for k in k_values:
        km = KMeans(n_clusters=k, n_init=10, random_state=random_state).fit(x_scaled)
        gm = GaussianMixture(
            n_components=k,
            covariance_type="full",
            n_init=5,
            reg_covar=1e-6,
            random_state=random_state,
        ).fit(x_scaled)
        gm_probs = gm.predict_proba(x_scaled)
        gm_labels = np.argmax(gm_probs, axis=1)
        entries.append(
            ClusterSweepEntry(
                k=k,
                n_train=len(x_train),
                kmeans_silhouette=_safe_silhouette(x_scaled, km.labels_, random_state),
                kmeans_inertia=float(km.inertia_),
                kmeans_occupancy_pct=_occupancy_pct(km.labels_, k),
                gmm_bic=float(gm.bic(x_scaled)),
                gmm_aic=float(gm.aic(x_scaled)),
                gmm_silhouette=_safe_silhouette(x_scaled, gm_labels, random_state),
                gmm_mean_entropy=float(np.mean(predictive_entropy(gm_probs))),
                gmm_occupancy_pct=_occupancy_pct(gm_labels, k),
            )
        )
    return entries


def fit_cross_match_model(
    train_df: pd.DataFrame,
    *,
    k: int = 4,
    feature_columns: tuple[str, ...] = FEATURE_COLUMNS,
    train_match_id: str | None = None,
    random_state: int = 42,
) -> CrossMatchModel:
    """Fit StandardScaler + K-Means + GMM strictly on `train_df`."""
    x_train = train_df.loc[:, list(feature_columns)].to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(x_train)):
        raise ValueError("train_df features contain non-finite values")
    scaler = StandardScaler().fit(x_train)
    x_scaled = scaler.transform(x_train)
    km = KMeans(n_clusters=k, n_init=10, random_state=random_state).fit(x_scaled)
    gm = GaussianMixture(
        n_components=k,
        covariance_type="full",
        n_init=5,
        reg_covar=1e-6,
        random_state=random_state,
    ).fit(x_scaled)
    mid = (
        train_match_id
        if train_match_id is not None
        else (str(train_df["match_id"].iloc[0]) if "match_id" in train_df.columns else "train")
    )
    return CrossMatchModel(
        train_match_id=mid,
        feature_columns=tuple(feature_columns),
        k=k,
        random_state=random_state,
        scaler=scaler,
        kmeans=km,
        gmm=gm,
    )


def evaluate_cross_match(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    k: int = 4,
    feature_columns: tuple[str, ...] = FEATURE_COLUMNS,
    random_state: int = 42,
) -> CrossMatchEvaluation:
    """Fit strictly on `train_df`, evaluate on `test_df` with zero leakage."""
    model = fit_cross_match_model(
        train_df, k=k, feature_columns=feature_columns, random_state=random_state
    )
    x_train_s = model.scaler.transform(
        train_df.loc[:, list(feature_columns)].to_numpy(dtype=np.float64)
    )
    x_test_s = model.scaler.transform(
        test_df.loc[:, list(feature_columns)].to_numpy(dtype=np.float64)
    )

    tr_km, tr_gm, tr_probs = model.predict(train_df)
    te_km, te_gm, te_probs = model.predict(test_df)
    test_mid = str(test_df["match_id"].iloc[0]) if "match_id" in test_df.columns else "test"

    return CrossMatchEvaluation(
        model=model,
        test_match_id=test_mid,
        n_train=len(train_df),
        n_test=len(test_df),
        train_kmeans_silhouette=_safe_silhouette(x_train_s, tr_km, random_state),
        test_kmeans_silhouette=_safe_silhouette(x_test_s, te_km, random_state),
        train_gmm_bic=float(model.gmm.bic(x_train_s)),
        train_gmm_silhouette=_safe_silhouette(x_train_s, tr_gm, random_state),
        test_gmm_silhouette=_safe_silhouette(x_test_s, te_gm, random_state),
        train_gmm_mean_entropy=float(np.mean(predictive_entropy(tr_probs))),
        test_gmm_mean_entropy=float(np.mean(predictive_entropy(te_probs))),
        train_kmeans_occupancy_pct=_occupancy_pct(tr_km, k),
        test_kmeans_occupancy_pct=_occupancy_pct(te_km, k),
        train_gmm_occupancy_pct=_occupancy_pct(tr_gm, k),
        test_gmm_occupancy_pct=_occupancy_pct(te_gm, k),
    )
