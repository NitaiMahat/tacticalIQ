"""Non-destructive classical missing-position imputation baselines (Phase 9)."""

from tactiq.imputation.baselines import (
    ImputationMetadata,
    ImputationResult,
    constant_velocity_extrapolation,
    role_template_fallback,
    temporal_linear_interpolation,
)

__all__ = [
    "ImputationMetadata",
    "ImputationResult",
    "constant_velocity_extrapolation",
    "role_template_fallback",
    "temporal_linear_interpolation",
]
