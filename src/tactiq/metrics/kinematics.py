"""Per-player and ball kinematics (velocity/acceleration) via central differences."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.signal import savgol_filter

from tactiq.coordinates import (
    DEFAULT_PITCH_LENGTH_M,
    DEFAULT_PITCH_WIDTH_M,
    identify_coordinate_system,
    transform_xy,
)
from tactiq.tracking import DimensionSource, ObservationStatus, TrackingData


@dataclass(frozen=True)
class SmoothingParams:
    """Configuration recorded whenever optional Savitzky-Golay smoothing is applied."""

    method: str = "savgol"
    window_length: int = 7
    polyorder: int = 2
    short_segment_policy: Literal["keep_raw", "nan"] = "keep_raw"


@dataclass(frozen=True)
class KinematicsMetadata:
    """Provenance and configuration metadata for MatchKinematics."""

    match_id: str
    coordinate_system: str
    pitch_length_m: float
    pitch_width_m: float
    pitch_dimensions_source: DimensionSource
    method: str
    nominal_dt_s: float | None
    smoothing: SmoothingParams | None = None
    dtype: str = "float64"


@dataclass(frozen=True)
class EntityKinematics:
    """Velocity and acceleration arrays in SI units (m/s, m/s^2), float64."""

    velocity: np.ndarray  # [..., 2] float64 (m/s)
    speed: np.ndarray  # [...] float64 (m/s)
    acceleration: np.ndarray  # [..., 2] float64 (m/s^2)
    accel_magnitude: np.ndarray  # [...] float64 (m/s^2)


@dataclass(frozen=True)
class MatchKinematics:
    """Read-only per-player and ball kinematics for a synchronized TrackingData match."""

    frame_ids: np.ndarray  # [T] int32
    timestamps_s: np.ndarray  # [T] float64
    periods: np.ndarray  # [T] uint8
    players: EntityKinematics  # [T, N, 2] / [T, N]
    ball: EntityKinematics  # [T, 2] / [T]
    metadata: KinematicsMetadata


def _freeze(arr: np.ndarray) -> np.ndarray:
    view = arr.view()
    view.flags.writeable = False
    return view


def _resolve_pitch_dims(
    data: TrackingData,
    pitch_length_m: float | None,
    pitch_width_m: float | None,
    pitch_dimensions_source: DimensionSource | None,
) -> tuple[float, float, DimensionSource]:
    spec = data.coordinate_spec
    if pitch_length_m is not None or pitch_width_m is not None:
        if pitch_length_m is None or pitch_width_m is None:
            raise ValueError("Provide both pitch_length_m and pitch_width_m together")
        src: DimensionSource = (
            pitch_dimensions_source if pitch_dimensions_source is not None else "assumed"
        )
        return float(pitch_length_m), float(pitch_width_m), src
    if spec.pitch_length_m is not None and spec.pitch_width_m is not None:
        src = (
            pitch_dimensions_source
            if pitch_dimensions_source is not None
            else spec.pitch_dimensions_source
        )
        return float(spec.pitch_length_m), float(spec.pitch_width_m), src
    src = pitch_dimensions_source if pitch_dimensions_source is not None else "assumed"
    return DEFAULT_PITCH_LENGTH_M, DEFAULT_PITCH_WIDTH_M, src


def _contiguous_interior_mask(periods: np.ndarray, frame_ids: np.ndarray) -> np.ndarray:
    """True at index t iff frames t-1, t, t+1 share the same period and consecutive IDs."""
    n = len(frame_ids)
    mask = np.zeros(n, dtype=bool)
    if n < 3:
        return mask
    same_prev = (periods[1:-1] == periods[:-2]) & (frame_ids[1:-1] == frame_ids[:-2] + 1)
    same_next = (periods[2:] == periods[1:-1]) & (frame_ids[2:] == frame_ids[1:-1] + 1)
    mask[1:-1] = same_prev & same_next
    return mask


def _central_diff_xy(
    xy_m: np.ndarray,
    obs_status: np.ndarray,
    timestamps_s: np.ndarray,
    interior_mask: np.ndarray,
) -> EntityKinematics:
    """Compute central-difference velocity & acceleration strictly on valid interior triples."""
    is_ball = xy_m.ndim == 2
    if is_ball:
        pos = xy_m[:, None, :]
        obs = obs_status[:, None]
    else:
        pos = xy_m
        obs = obs_status

    n_frames, n_entities, _ = pos.shape
    vel = np.full((n_frames, n_entities, 2), np.nan, dtype=np.float64)
    accel = np.full((n_frames, n_entities, 2), np.nan, dtype=np.float64)

    if n_frames >= 3:
        is_obs = obs == ObservationStatus.OBSERVED
        # Require t-1, t, and t+1 all OBSERVED (masks frames adjacent to MISSING / PARTIAL_PAIR)
        v_valid = interior_mask[:, None] & is_obs
        v_triples = np.zeros((n_frames, n_entities), dtype=bool)
        v_triples[1:-1] = v_valid[1:-1] & is_obs[:-2] & is_obs[2:]

        dt2 = timestamps_s[2:] - timestamps_s[:-2]
        dt_ok = dt2 > 0.0
        dt2_safe = np.where(dt_ok, dt2, np.nan)[:, None, None]
        raw_v = (pos[2:] - pos[:-2]) / dt2_safe
        vel[1:-1] = np.where(v_triples[1:-1, :, None], raw_v, np.nan)

        # Acceleration uses central difference of velocity; requires finite v[t-1], v[t], v[t+1]
        v_fin = np.isfinite(vel).all(axis=-1)
        a_triples = np.zeros((n_frames, n_entities), dtype=bool)
        a_triples[1:-1] = interior_mask[1:-1, None] & v_fin[:-2] & v_fin[1:-1] & v_fin[2:]
        raw_a = (vel[2:] - vel[:-2]) / dt2_safe
        accel[1:-1] = np.where(a_triples[1:-1, :, None], raw_a, np.nan)

    speed = np.hypot(vel[..., 0], vel[..., 1])
    accel_mag = np.hypot(accel[..., 0], accel[..., 1])

    if is_ball:
        return EntityKinematics(
            velocity=_freeze(vel[:, 0, :]),
            speed=_freeze(speed[:, 0]),
            acceleration=_freeze(accel[:, 0, :]),
            accel_magnitude=_freeze(accel_mag[:, 0]),
        )
    return EntityKinematics(
        velocity=_freeze(vel),
        speed=_freeze(speed),
        acceleration=_freeze(accel),
        accel_magnitude=_freeze(accel_mag),
    )


def compute_kinematics(
    data: TrackingData,
    *,
    pitch_length_m: float | None = None,
    pitch_width_m: float | None = None,
    pitch_dimensions_source: DimensionSource | None = None,
) -> MatchKinematics:
    """Compute raw central-difference velocity & acceleration in float64 metric_center coords.

    Never mutates `data`. Masks out values at period boundaries, frame ID
    discontinuities, and frames adjacent to `MISSING` or `PARTIAL_PAIR` status.
    """
    source_sys = identify_coordinate_system(data.coordinate_spec)
    length_m, width_m, dim_source = _resolve_pitch_dims(
        data, pitch_length_m, pitch_width_m, pitch_dimensions_source
    )

    p_xy_m = transform_xy(
        data.player_xy, source_sys, "metric_center", length_m, width_m, dtype=np.float64
    )
    b_xy_m = transform_xy(
        data.ball_xy, source_sys, "metric_center", length_m, width_m, dtype=np.float64
    )
    interior = _contiguous_interior_mask(data.periods, data.frame_ids)

    players_kin = _central_diff_xy(p_xy_m, data.player_obs_status, data.timestamps_s, interior)
    ball_kin = _central_diff_xy(b_xy_m, data.ball_obs_status, data.timestamps_s, interior)

    meta = KinematicsMetadata(
        match_id=data.metadata.match_id,
        coordinate_system="metric_center",
        pitch_length_m=length_m,
        pitch_width_m=width_m,
        pitch_dimensions_source=dim_source,
        method="central_finite_difference",
        nominal_dt_s=data.metadata.nominal_dt_s,
        smoothing=None,
        dtype="float64",
    )
    return MatchKinematics(
        frame_ids=_freeze(data.frame_ids.copy()),
        timestamps_s=_freeze(data.timestamps_s.copy()),
        periods=_freeze(data.periods.copy()),
        players=players_kin,
        ball=ball_kin,
        metadata=meta,
    )


def _smooth_1d_segments(
    series: np.ndarray,
    periods: np.ndarray,
    frame_ids: np.ndarray,
    params: SmoothingParams,
) -> np.ndarray:
    out = np.full(series.shape, np.nan, dtype=np.float64)
    finite = np.isfinite(series)
    if not np.any(finite):
        return out

    # Break segments whenever value is non-finite, period changes, or frame_id jumps
    breaks = np.zeros(len(series), dtype=bool)
    breaks[1:] = (periods[1:] != periods[:-1]) | (frame_ids[1:] != frame_ids[:-1] + 1)

    start = None
    for i in range(len(series)):
        if not finite[i]:
            if start is not None:
                seg_len = i - start
                if seg_len >= params.window_length:
                    out[start:i] = savgol_filter(
                        series[start:i],
                        window_length=params.window_length,
                        polyorder=params.polyorder,
                    )
                elif params.short_segment_policy == "keep_raw":
                    out[start:i] = series[start:i]
                start = None
            continue
        if start is None:
            start = i
        elif breaks[i]:
            seg_len = i - start
            if seg_len >= params.window_length:
                out[start:i] = savgol_filter(
                    series[start:i],
                    window_length=params.window_length,
                    polyorder=params.polyorder,
                )
            elif params.short_segment_policy == "keep_raw":
                out[start:i] = series[start:i]
            start = i
    if start is not None:
        seg_len = len(series) - start
        if seg_len >= params.window_length:
            out[start:] = savgol_filter(
                series[start:],
                window_length=params.window_length,
                polyorder=params.polyorder,
            )
        elif params.short_segment_policy == "keep_raw":
            out[start:] = series[start:]
    return out


def smooth_savgol_preserving_nans(
    values: np.ndarray,
    *,
    periods: np.ndarray,
    frame_ids: np.ndarray,
    window_length: int = 7,
    polyorder: int = 2,
    short_segment_policy: Literal["keep_raw", "nan"] = "keep_raw",
) -> np.ndarray:
    """Apply Savitzky-Golay smoothing along axis 0 without bridging NaNs or periods.

    Returns a new read-only `float64` array with the exact same `NaN` mask as
    `values` (or additional `NaN`s for short segments if policy='nan'). Never
    modifies `values`.
    """
    if window_length < 3 or window_length % 2 == 0:
        raise ValueError(f"window_length must be an odd integer >= 3, got {window_length}")
    if polyorder < 0 or polyorder >= window_length:
        raise ValueError(
            f"polyorder must satisfy 0 <= polyorder < window_length, got {polyorder} (window={window_length})"
        )
    if values.ndim < 1 or values.shape[0] != len(periods) or values.shape[0] != len(frame_ids):
        raise ValueError("values axis 0 length must match periods and frame_ids")

    params = SmoothingParams(
        method="savgol",
        window_length=window_length,
        polyorder=polyorder,
        short_segment_policy=short_segment_policy,
    )
    arr = np.asarray(values, dtype=np.float64)
    flat = arr.reshape(arr.shape[0], -1)
    out = np.empty_like(flat, dtype=np.float64)
    for col in range(flat.shape[1]):
        out[:, col] = _smooth_1d_segments(flat[:, col], periods, frame_ids, params)
    return _freeze(out.reshape(arr.shape))
