"""TactIQ — AI Football Tactical Intelligence."""

from tactiq.coordinates import (
    DEFAULT_PITCH_LENGTH_M,
    DEFAULT_PITCH_WIDTH_M,
    identify_coordinate_system,
    make_coordinate_spec,
    transform_tracking_coordinates,
    transform_xy,
)
from tactiq.tracking import (
    AttackingDirectionInfo,
    CoordinateSpec,
    EstimateSource,
    FrameFlag,
    FrameSnapshot,
    InferredSubstitutionSpan,
    MatchMetadata,
    ObservationStatus,
    ParticipationStatus,
    PlayerMetadata,
    TeamMetadata,
    TrackingData,
)

__all__ = [
    "DEFAULT_PITCH_LENGTH_M",
    "DEFAULT_PITCH_WIDTH_M",
    "AttackingDirectionInfo",
    "CoordinateSpec",
    "EstimateSource",
    "FrameFlag",
    "FrameSnapshot",
    "InferredSubstitutionSpan",
    "MatchMetadata",
    "ObservationStatus",
    "ParticipationStatus",
    "PlayerMetadata",
    "TeamMetadata",
    "TrackingData",
    "identify_coordinate_system",
    "make_coordinate_spec",
    "transform_tracking_coordinates",
    "transform_xy",
]
