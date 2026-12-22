"""Explicit, invertible coordinate transformations without clipping or mutation.

Canonical coordinate frames supported:
- normalized_top_left: x in [0, 1] right, y in [0, 1] down, origin (0, 0) top-left.
- metric_top_left:     x in [0, L] right, y in [0, W] down, origin (0, 0) top-left.
- metric_bottom_left:  x in [0, L] right, y in [0, W] up,   origin (0, 0) bottom-left.
- metric_center:       x in [-L/2, L/2] right, y in [-W/2, W/2] up, origin center spot.

Conversions always execute arithmetic in float64, preserve NaNs and out-of-bounds
coordinates, never normalize attacking direction automatically, and never mutate
the input arrays or TrackingData.
"""

from __future__ import annotations

from typing import Literal

import numpy as np

from tactiq.tracking import CoordinateSpec, DimensionSource, TrackingData

CoordinateSystem = Literal[
    "normalized_top_left",
    "metric_top_left",
    "metric_bottom_left",
    "metric_center",
]

DEFAULT_PITCH_LENGTH_M = 105.0
DEFAULT_PITCH_WIDTH_M = 68.0


def identify_coordinate_system(spec: CoordinateSpec) -> CoordinateSystem:
    """Map a CoordinateSpec to one of the supported canonical frames."""
    key = (spec.unit, spec.origin, spec.x_direction, spec.y_direction)
    mapping: dict[tuple[str, str, str, str], CoordinateSystem] = {
        ("normalized", "top_left", "right", "down"): "normalized_top_left",
        ("meters", "top_left", "right", "down"): "metric_top_left",
        ("meters", "bottom_left", "right", "up"): "metric_bottom_left",
        ("meters", "center", "right", "up"): "metric_center",
    }
    if key not in mapping:
        raise ValueError(
            f"Unsupported coordinate system: unit={spec.unit!r}, origin={spec.origin!r}, "
            f"x_direction={spec.x_direction!r}, y_direction={spec.y_direction!r}"
        )
    return mapping[key]


def make_coordinate_spec(
    system: CoordinateSystem,
    pitch_length_m: float,
    pitch_width_m: float,
    pitch_dimensions_source: DimensionSource,
    is_clipped: bool = False,
    is_direction_normalized: bool = False,
) -> CoordinateSpec:
    """Build a CoordinateSpec for a supported canonical coordinate system."""
    if pitch_length_m <= 0 or pitch_width_m <= 0:
        raise ValueError("Pitch dimensions must be strictly positive meters")
    if system == "normalized_top_left":
        return CoordinateSpec(
            unit="normalized",
            origin="top_left",
            x_direction="right",
            y_direction="down",
            pitch_length_m=float(pitch_length_m),
            pitch_width_m=float(pitch_width_m),
            pitch_dimensions_source=pitch_dimensions_source,
            nominal_bounds=((0.0, 1.0), (0.0, 1.0)),
            is_clipped=is_clipped,
            is_direction_normalized=is_direction_normalized,
        )
    if system == "metric_top_left":
        return CoordinateSpec(
            unit="meters",
            origin="top_left",
            x_direction="right",
            y_direction="down",
            pitch_length_m=float(pitch_length_m),
            pitch_width_m=float(pitch_width_m),
            pitch_dimensions_source=pitch_dimensions_source,
            nominal_bounds=((0.0, float(pitch_length_m)), (0.0, float(pitch_width_m))),
            is_clipped=is_clipped,
            is_direction_normalized=is_direction_normalized,
        )
    if system == "metric_bottom_left":
        return CoordinateSpec(
            unit="meters",
            origin="bottom_left",
            x_direction="right",
            y_direction="up",
            pitch_length_m=float(pitch_length_m),
            pitch_width_m=float(pitch_width_m),
            pitch_dimensions_source=pitch_dimensions_source,
            nominal_bounds=((0.0, float(pitch_length_m)), (0.0, float(pitch_width_m))),
            is_clipped=is_clipped,
            is_direction_normalized=is_direction_normalized,
        )
    if system == "metric_center":
        hl = float(pitch_length_m) / 2.0
        hw = float(pitch_width_m) / 2.0
        return CoordinateSpec(
            unit="meters",
            origin="center",
            x_direction="right",
            y_direction="up",
            pitch_length_m=float(pitch_length_m),
            pitch_width_m=float(pitch_width_m),
            pitch_dimensions_source=pitch_dimensions_source,
            nominal_bounds=((-hl, hl), (-hw, hw)),
            is_clipped=is_clipped,
            is_direction_normalized=is_direction_normalized,
        )
    raise ValueError(f"Unknown target coordinate system: {system!r}")


def _resolve_dimensions(
    spec: CoordinateSpec,
    pitch_length_m: float | None,
    pitch_width_m: float | None,
    pitch_dimensions_source: DimensionSource | None,
) -> tuple[float, float, DimensionSource]:
    if pitch_length_m is not None or pitch_width_m is not None:
        if pitch_length_m is None or pitch_width_m is None:
            raise ValueError("Provide both pitch_length_m and pitch_width_m together")
        src = pitch_dimensions_source if pitch_dimensions_source is not None else "assumed"
        return float(pitch_length_m), float(pitch_width_m), src
    if spec.pitch_length_m is not None and spec.pitch_width_m is not None:
        src = (
            pitch_dimensions_source
            if pitch_dimensions_source is not None
            else spec.pitch_dimensions_source
        )
        return float(spec.pitch_length_m), float(spec.pitch_width_m), src
    raise ValueError(
        "Pitch dimensions are missing from CoordinateSpec; pass explicit pitch_length_m "
        "and pitch_width_m (e.g., 105.0, 68.0 with pitch_dimensions_source='assumed')."
    )


def _to_normalized_top_left(
    xy_f64: np.ndarray,
    source: CoordinateSystem,
    length_m: float,
    width_m: float,
) -> np.ndarray:
    out = np.empty_like(xy_f64, dtype=np.float64)
    if source == "normalized_top_left":
        out[...] = xy_f64
    elif source == "metric_top_left":
        out[..., 0] = xy_f64[..., 0] / length_m
        out[..., 1] = xy_f64[..., 1] / width_m
    elif source == "metric_bottom_left":
        out[..., 0] = xy_f64[..., 0] / length_m
        out[..., 1] = 1.0 - xy_f64[..., 1] / width_m
    elif source == "metric_center":
        out[..., 0] = xy_f64[..., 0] / length_m + 0.5
        out[..., 1] = 0.5 - xy_f64[..., 1] / width_m
    else:
        raise ValueError(f"Unsupported source coordinate system: {source!r}")
    return out


def _from_normalized_top_left(
    norm_f64: np.ndarray,
    target: CoordinateSystem,
    length_m: float,
    width_m: float,
) -> np.ndarray:
    out = np.empty_like(norm_f64, dtype=np.float64)
    if target == "normalized_top_left":
        out[...] = norm_f64
    elif target == "metric_top_left":
        out[..., 0] = norm_f64[..., 0] * length_m
        out[..., 1] = norm_f64[..., 1] * width_m
    elif target == "metric_bottom_left":
        out[..., 0] = norm_f64[..., 0] * length_m
        out[..., 1] = (1.0 - norm_f64[..., 1]) * width_m
    elif target == "metric_center":
        out[..., 0] = (norm_f64[..., 0] - 0.5) * length_m
        out[..., 1] = (0.5 - norm_f64[..., 1]) * width_m
    else:
        raise ValueError(f"Unsupported target coordinate system: {target!r}")
    return out


def transform_xy(
    xy: np.ndarray,
    source: CoordinateSystem,
    target: CoordinateSystem,
    pitch_length_m: float = DEFAULT_PITCH_LENGTH_M,
    pitch_width_m: float = DEFAULT_PITCH_WIDTH_M,
    dtype: np.dtype | type = np.float32,
) -> np.ndarray:
    """Transform an array ending in `(x, y)` between canonical coordinate systems.

    Always computes intermediate values in float64, preserves NaNs/partial pairs
    and out-of-bounds values, and returns a new array without mutating `xy`.
    """
    if xy.ndim < 1 or xy.shape[-1] != 2:
        raise ValueError(f"Expected coordinate array ending in size 2, got shape {xy.shape}")
    if pitch_length_m <= 0 or pitch_width_m <= 0:
        raise ValueError("Pitch dimensions must be strictly positive meters")
    if source == target:
        return np.array(xy, dtype=dtype, copy=True)
    xy_f64 = np.asarray(xy, dtype=np.float64)
    norm = _to_normalized_top_left(xy_f64, source, float(pitch_length_m), float(pitch_width_m))
    converted = _from_normalized_top_left(norm, target, float(pitch_length_m), float(pitch_width_m))
    return converted.astype(dtype, copy=False)


def transform_tracking_coordinates(
    data: TrackingData,
    target: CoordinateSystem,
    pitch_length_m: float | None = None,
    pitch_width_m: float | None = None,
    pitch_dimensions_source: DimensionSource | None = None,
    dtype: np.dtype | type | None = None,
) -> TrackingData:
    """Return a new TrackingData converted to `target` without mutating `data`."""
    source = identify_coordinate_system(data.coordinate_spec)
    length_m, width_m, dim_source = _resolve_dimensions(
        data.coordinate_spec, pitch_length_m, pitch_width_m, pitch_dimensions_source
    )
    out_dtype = data.player_xy.dtype if dtype is None else np.dtype(dtype)
    new_player_xy = transform_xy(data.player_xy, source, target, length_m, width_m, dtype=out_dtype)
    new_ball_xy = transform_xy(data.ball_xy, source, target, length_m, width_m, dtype=out_dtype)
    new_spec = make_coordinate_spec(
        system=target,
        pitch_length_m=length_m,
        pitch_width_m=width_m,
        pitch_dimensions_source=dim_source,
        is_clipped=data.coordinate_spec.is_clipped,
        is_direction_normalized=data.coordinate_spec.is_direction_normalized,
    )
    return TrackingData(
        player_xy=new_player_xy,
        player_obs_status=data.player_obs_status.copy(),
        player_part_status=data.player_part_status.copy(),
        ball_xy=new_ball_xy,
        ball_obs_status=data.ball_obs_status.copy(),
        frame_ids=data.frame_ids.copy(),
        timestamps_s=data.timestamps_s.copy(),
        periods=data.periods.copy(),
        frame_flags=data.frame_flags.copy(),
        coordinate_spec=new_spec,
        metadata=data.metadata,
        teams=data.teams,
        players=data.players,
        events=data.events.copy() if data.events is not None else None,
        inferred_substitutions=data.inferred_substitutions,
    )
