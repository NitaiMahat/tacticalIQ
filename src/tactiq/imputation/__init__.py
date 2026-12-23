"""Non-destructive missing-position imputation baselines and temporal model (Phases 9 & 15)."""

from tactiq.imputation.baselines import (
    ImputationMetadata,
    ImputationResult,
    constant_velocity_extrapolation,
    role_template_fallback,
    temporal_linear_interpolation,
)
from tactiq.imputation.temporal_model import (
    FEATURE_DIM,
    FEATURE_NAMES,
    MaskedTemporalMLP,
    TemporalImputationResult,
    TemporalTrainingConfig,
    TemporalTrainingHistory,
    apply_temporal_model_imputation,
    build_masked_training_samples,
)

__all__ = [
    "FEATURE_DIM",
    "FEATURE_NAMES",
    "ImputationMetadata",
    "ImputationResult",
    "MaskedTemporalMLP",
    "TemporalImputationResult",
    "TemporalTrainingConfig",
    "TemporalTrainingHistory",
    "apply_temporal_model_imputation",
    "build_masked_training_samples",
    "constant_velocity_extrapolation",
    "role_template_fallback",
    "temporal_linear_interpolation",
]
