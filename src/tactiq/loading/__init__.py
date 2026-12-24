"""Provider-specific tracking loaders."""

from tactiq.loading.broadcast_cv import (
    CV_SCHEMA_VERSION,
    BroadcastCVExtras,
    HomographyQualityFlag,
    compute_camera_polygon,
    load_broadcast_cv_clip,
    project_pixel_points,
    summarize_cv_clip_audit,
)
from tactiq.loading.cv_postprocess import (
    DeadIdGuardResult,
    ShotBoundaryResult,
    StitchReport,
    detect_shot_boundaries,
    filter_imputation_to_internal_gaps,
    stitch_tracklets,
)
from tactiq.loading.metrica import load_metrica_match
from tactiq.loading.metrica_epts import load_metrica_epts_match
from tactiq.loading.skillcorner import SkillCornerExtras, load_skillcorner_match

__all__ = [
    "CV_SCHEMA_VERSION",
    "BroadcastCVExtras",
    "DeadIdGuardResult",
    "HomographyQualityFlag",
    "ShotBoundaryResult",
    "SkillCornerExtras",
    "StitchReport",
    "compute_camera_polygon",
    "detect_shot_boundaries",
    "filter_imputation_to_internal_gaps",
    "load_broadcast_cv_clip",
    "load_metrica_epts_match",
    "load_metrica_match",
    "load_skillcorner_match",
    "project_pixel_points",
    "stitch_tracklets",
    "summarize_cv_clip_audit",
]
