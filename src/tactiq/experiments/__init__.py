"""Seeded partial-observability masking and position-noise degradation benchmark."""

from tactiq.experiments.masking_benchmark import (
    DegradationCondition,
    MaskingBenchmarkRow,
    apply_degradation,
    run_masking_benchmark,
)

__all__ = [
    "DegradationCondition",
    "MaskingBenchmarkRow",
    "apply_degradation",
    "run_masking_benchmark",
]
