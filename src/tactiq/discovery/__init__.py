"""Classical K-Means and GMM tactical discovery baselines with strict train-only scaling."""

from tactiq.discovery.baseline import (
    ClusterSweepEntry,
    CrossMatchEvaluation,
    CrossMatchModel,
    evaluate_cross_match,
    fit_cross_match_model,
    min_mahalanobis_distances,
    predictive_entropy,
    sweep_k_baselines,
)

__all__ = [
    "ClusterSweepEntry",
    "CrossMatchEvaluation",
    "CrossMatchModel",
    "evaluate_cross_match",
    "fit_cross_match_model",
    "min_mahalanobis_distances",
    "predictive_entropy",
    "sweep_k_baselines",
]
