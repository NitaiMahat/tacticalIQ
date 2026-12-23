"""Lightweight masked temporal imputation model for multi-second (> 1.5 s) gaps.

Pure NumPy implementation (zero PyTorch dependency) trained via Adam on
heteroscedastic Gaussian Negative Log-Likelihood (NLL) to predict:
  - Expected displacement `(mu_dx, mu_dy)` from the last `OBSERVED` anchor `t_0`
    in attacking-direction-oriented `metric_center` coordinates (meters).
  - Predictive uncertainty `(sigma_dx, sigma_dy)` -> Euclidean `sigma = sqrt(sx^2 + sy^2)`.

Design invariants (DEC-008):
  - Never mutates input `TrackingData` or overwrites `OBSERVED` cells.
  - Only reads `ObservationStatus.OBSERVED` frames for inputs (never `EXTRAPOLATED`).
  - Uses paired common-observed teammate/ball deltas (`S_{0,t}`) so camera pans do not
    inject composition-shift jumps into `delta_c`.
  - Tags every model-filled cell explicitly as `EstimateSource.MODEL_ESTIMATED`.
  - Optional hybrid layering (`base_result`) keeps `<= 1.5 s` `const_vel` cells tagged
    strictly as `EstimateSource.EXTRAPOLATED` while filling only `> 1.5 s` gaps as
    `EstimateSource.MODEL_ESTIMATED`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from tactiq.coordinates import identify_coordinate_system, transform_tracking_coordinates
from tactiq.imputation.baselines import ImputationMetadata, ImputationResult, _freeze
from tactiq.tracking import (
    EstimateSource,
    ObservationStatus,
    ParticipationStatus,
    TrackingData,
    classify_coord_pairs,
)

FEATURE_DIM = 30
FEATURE_NAMES: tuple[str, ...] = (
    "h_scaled",
    "log1p_h",
    "damp_exp",
    "x0_norm",
    "y0_norm",
    "vx0",
    "vy0",
    "vx0_damp",
    "vy0_damp",
    "vel_obs",
    "ax0",
    "ay0",
    "acc_obs",
    "dx_05",
    "dy_05",
    "hist05_obs",
    "dx_10",
    "dy_10",
    "hist10_obs",
    "dcx_common",
    "dcy_common",
    "frac_common",
    "rel_x0_common",
    "rel_y0_common",
    "bx0_rel",
    "by0_rel",
    "ball_t0_obs",
    "dbx",
    "dby",
    "ball_pair_obs",
)

_LOG_SIGMA_MIN = -2.0  # sigma >= ~0.135 m
_LOG_SIGMA_MAX = 3.8  # sigma <= ~44.7 m
_DAMP_TAU_S = 2.5
_MAX_INPUT_SPEED_MPS = 12.0
_MAX_INPUT_ACC_MPS2 = 8.0

# Indices negated under lateral (y -> -y) pitch reflection augmentation
_LATERAL_FLIP_INDICES = np.array([4, 6, 8, 11, 14, 17, 20, 23, 25, 28], dtype=np.intp)


@dataclass(frozen=True)
class TemporalTrainingConfig:
    """Hyperparameters for the heteroscedastic masked temporal MLP."""

    hidden_dim: int = 64
    learning_rate: float = 2e-3
    weight_decay: float = 1e-4
    batch_size: int = 512
    max_epochs: int = 40
    patience: int = 7
    grad_clip_norm: float = 5.0
    augment_lateral_flip: bool = True
    seed: int = 42


@dataclass(frozen=True)
class TemporalTrainingHistory:
    """Per-epoch training diagnostics for auditability."""

    train_nll: tuple[float, ...]
    val_nll: tuple[float, ...]
    val_rmse_m: tuple[float, ...]
    best_epoch: int
    calibration_scale: float
    n_train_samples: int
    n_val_samples: int


@dataclass(frozen=True)
class TemporalImputationResult:
    """Read-only imputation result plus calibrated per-cell Euclidean uncertainty `sigma` (m)."""

    imputation: ImputationResult
    uncertainty_sigma_m: np.ndarray  # [T, N] float64 (0.0 for OBSERVED, NaN for un-modeled)
    n_model_filled: int
    n_base_preserved: int


@dataclass(frozen=True)
class _ContextCache:
    """Precomputed oriented metric coordinates and observation masks for fast lookup."""

    xy_oriented: np.ndarray  # [T, N, 2] float64 (NaN where not OBSERVED)
    obs: np.ndarray  # [T, N] bool
    ball_oriented: np.ndarray  # [T, 2] float64
    ball_obs: np.ndarray  # [T] bool
    ts: np.ndarray  # [T] float64
    periods: np.ndarray  # [T] uint8
    team_out_slots: dict[str, np.ndarray]
    team_flip_per_frame: dict[str, np.ndarray]
    slot_team: list[str]
    slot_is_gk: np.ndarray
    pitch_length_m: float
    pitch_width_m: float


def _as_metric_center(tracking: TrackingData) -> TrackingData:
    if identify_coordinate_system(tracking.coordinate_spec) == "metric_center":
        return tracking
    return transform_tracking_coordinates(tracking, "metric_center", dtype=np.float64)


def _build_context_cache(
    tracking: TrackingData,
    *,
    orient_attack_direction: bool = True,
    exclude_inferred_gk: bool = True,
) -> _ContextCache:
    base = _as_metric_center(tracking)
    xy = base.player_xy.astype(np.float64, copy=True)
    obs = base.player_obs_status == ObservationStatus.OBSERVED
    xy[~obs] = np.nan

    ball_xy = base.ball_xy.astype(np.float64, copy=True)
    ball_obs = base.ball_obs_status == ObservationStatus.OBSERVED
    ball_xy[~ball_obs] = np.nan

    periods = base.periods
    team_out_slots: dict[str, np.ndarray] = {}
    team_flip_per_frame: dict[str, np.ndarray] = {}
    slot_team = [p.team_id for p in base.players]
    slot_is_gk = np.array([p.role_hint == "goalkeeper" for p in base.players], dtype=bool)

    for team in base.teams:
        slots = np.asarray(
            [
                s
                for s in base.team_slot_indices(team.team_id)
                if (not exclude_inferred_gk) or (not slot_is_gk[s])
            ],
            dtype=np.intp,
        )
        team_out_slots[team.team_id] = slots
        flip = np.zeros(base.n_frames, dtype=bool)
        if orient_attack_direction:
            for p_num in np.unique(periods):
                if team.attacking_direction(int(p_num)).direction == "-x":
                    flip[periods == p_num] = True
        team_flip_per_frame[team.team_id] = flip

    return _ContextCache(
        xy_oriented=xy,
        obs=obs,
        ball_oriented=ball_xy,
        ball_obs=ball_obs,
        ts=base.timestamps_s.astype(np.float64, copy=False),
        periods=periods,
        team_out_slots=team_out_slots,
        team_flip_per_frame=team_flip_per_frame,
        slot_team=slot_team,
        slot_is_gk=slot_is_gk,
        pitch_length_m=float(base.coordinate_spec.pitch_length_m),
        pitch_width_m=float(base.coordinate_spec.pitch_width_m),
    )


def _clip_vec_norm(vx: float, vy: float, max_norm: float) -> tuple[float, float]:
    nrm = float(np.hypot(vx, vy))
    if nrm > max_norm and nrm > 0.0:
        scale = max_norm / nrm
        return vx * scale, vy * scale
    return vx, vy


def _find_prev_obs_near_lag(
    p_rel_obs: np.ndarray,
    p_ts: np.ndarray,
    anchor_pos_in_obs: int,
    target_lag_s: float,
    tol_s: float,
) -> int | None:
    """Return relative frame index inside period closest to `t_anchor - target_lag_s`."""
    t_target = p_ts[int(p_rel_obs[anchor_pos_in_obs])] - target_lag_s
    best_idx: int | None = None
    best_err = tol_s + 1e-12
    for j in range(anchor_pos_in_obs - 1, -1, -1):
        r = int(p_rel_obs[j])
        dt = float(p_ts[int(p_rel_obs[anchor_pos_in_obs])] - p_ts[r])
        if dt > target_lag_s + tol_s + 1e-12:
            break
        err = abs(float(p_ts[r]) - t_target)
        if err <= best_err:
            best_err = err
            best_idx = r
    return best_idx


def _build_single_feature(
    cache: _ContextCache,
    slot: int,
    t0: int,
    t: int,
    *,
    p_rel_obs: np.ndarray,
    p_idx: np.ndarray,
    anchor_obs_k: int,
    max_vel_gap_s: float,
    exclude_team_slot_at_target: bool = True,
) -> np.ndarray:
    """Build 30-D oriented feature vector using strictly OBSERVED frames."""
    tid = cache.slot_team[slot]
    sign = -1.0 if cache.team_flip_per_frame[tid][t0] else 1.0
    h = float(cache.ts[t] - cache.ts[t0])
    h_damp = _DAMP_TAU_S * (1.0 - float(np.exp(-h / _DAMP_TAU_S)))

    x0 = float(cache.xy_oriented[t0, slot, 0]) * sign
    y0 = float(cache.xy_oriented[t0, slot, 1]) * sign

    p_ts = cache.ts[p_idx]
    vx0 = vy0 = 0.0
    vel_obs = 0.0
    ax0 = ay0 = 0.0
    acc_obs = 0.0
    if anchor_obs_k >= 1:
        r_prev = int(p_rel_obs[anchor_obs_k - 1])
        dt1 = float(p_ts[int(p_rel_obs[anchor_obs_k])] - p_ts[r_prev])
        if 0.0 < dt1 <= max_vel_gap_s + 1e-12:
            g_prev = int(p_idx[r_prev])
            raw_vx = (x0 - float(cache.xy_oriented[g_prev, slot, 0]) * sign) / dt1
            raw_vy = (y0 - float(cache.xy_oriented[g_prev, slot, 1]) * sign) / dt1
            vx0, vy0 = _clip_vec_norm(raw_vx, raw_vy, _MAX_INPUT_SPEED_MPS)
            vel_obs = 1.0
            if anchor_obs_k >= 2:
                r_pprev = int(p_rel_obs[anchor_obs_k - 2])
                dt2 = float(p_ts[r_prev] - p_ts[r_pprev])
                if 0.0 < dt2 <= max_vel_gap_s + 1e-12:
                    g_pp = int(p_idx[r_pprev])
                    px_prev = float(cache.xy_oriented[g_prev, slot, 0]) * sign
                    py_prev = float(cache.xy_oriented[g_prev, slot, 1]) * sign
                    px_pp = float(cache.xy_oriented[g_pp, slot, 0]) * sign
                    py_pp = float(cache.xy_oriented[g_pp, slot, 1]) * sign
                    vx_p, vy_p = _clip_vec_norm(
                        (px_prev - px_pp) / dt2, (py_prev - py_pp) / dt2, _MAX_INPUT_SPEED_MPS
                    )
                    dt_mid = 0.5 * (dt1 + dt2)
                    ax0, ay0 = _clip_vec_norm(
                        (vx0 - vx_p) / dt_mid, (vy0 - vy_p) / dt_mid, _MAX_INPUT_ACC_MPS2
                    )
                    acc_obs = 1.0

    # Multi-scale pre-gap displacement history
    dx05 = dy05 = h05 = 0.0
    r05 = _find_prev_obs_near_lag(p_rel_obs, p_ts, anchor_obs_k, 0.5, 0.25)
    if r05 is not None:
        g05 = int(p_idx[r05])
        dx05 = x0 - float(cache.xy_oriented[g05, slot, 0]) * sign
        dy05 = y0 - float(cache.xy_oriented[g05, slot, 1]) * sign
        h05 = 1.0

    dx10 = dy10 = h10 = 0.0
    r10 = _find_prev_obs_near_lag(p_rel_obs, p_ts, anchor_obs_k, 1.0, 0.35)
    if r10 is not None:
        g10 = int(p_idx[r10])
        dx10 = x0 - float(cache.xy_oriented[g10, slot, 0]) * sign
        dy10 = y0 - float(cache.xy_oriented[g10, slot, 1]) * sign
        h10 = 1.0

    # Paired common-observed teammate context S_{0,t} (immune to camera-pan composition shift)
    out_slots = cache.team_out_slots[tid]
    if exclude_team_slot_at_target:
        cand_mask = out_slots != slot
        mates = out_slots[cand_mask]
    else:
        mates = out_slots
    common = mates[cache.obs[t0, mates] & cache.obs[t, mates]]
    dcx = dcy = frac_c = rel_x0 = rel_y0 = 0.0
    if common.size > 0:
        c0x = float(np.mean(cache.xy_oriented[t0, common, 0])) * sign
        c0y = float(np.mean(cache.xy_oriented[t0, common, 1])) * sign
        ctx = float(np.mean(cache.xy_oriented[t, common, 0])) * sign
        cty = float(np.mean(cache.xy_oriented[t, common, 1])) * sign
        dcx = (ctx - c0x) / 10.0
        dcy = (cty - c0y) / 10.0
        frac_c = float(common.size) / 10.0
        rel_x0 = (x0 - c0x) / 20.0
        rel_y0 = (y0 - c0y) / 20.0

    # Observed ball context (never uses extrapolated ball)
    bx0_rel = by0_rel = b0_obs = dbx = dby = bp_obs = 0.0
    if cache.ball_obs[t0]:
        b0x = float(cache.ball_oriented[t0, 0]) * sign
        b0y = float(cache.ball_oriented[t0, 1]) * sign
        bx0_rel = (b0x - x0) / 30.0
        by0_rel = (b0y - y0) / 30.0
        b0_obs = 1.0
        if cache.ball_obs[t]:
            btx = float(cache.ball_oriented[t, 0]) * sign
            bty = float(cache.ball_oriented[t, 1]) * sign
            dbx = (btx - b0x) / 20.0
            dby = (bty - b0y) / 20.0
            bp_obs = 1.0

    return np.array(
        [
            h / 10.0,
            float(np.log1p(h)),
            float(np.exp(-h / _DAMP_TAU_S)),
            x0 / (0.5 * cache.pitch_length_m),
            y0 / (0.5 * cache.pitch_width_m),
            vx0 / 5.0,
            vy0 / 5.0,
            (vx0 * h_damp) / 10.0,
            (vy0 * h_damp) / 10.0,
            vel_obs,
            ax0 / 4.0,
            ay0 / 4.0,
            acc_obs,
            dx05 / 5.0,
            dy05 / 5.0,
            h05,
            dx10 / 10.0,
            dy10 / 10.0,
            h10,
            dcx,
            dcy,
            frac_c,
            rel_x0,
            rel_y0,
            bx0_rel,
            by0_rel,
            b0_obs,
            dbx,
            dby,
            bp_obs,
        ],
        dtype=np.float64,
    )


def build_masked_training_samples(
    tracking: TrackingData,
    *,
    frame_mask: np.ndarray | None = None,
    min_gap_s: float = 1.5,
    max_gap_s: float = 15.0,
    max_samples: int = 8000,
    max_vel_gap_s: float = 0.5,
    exclude_inferred_gk: bool = True,
    orient_attack_direction: bool = True,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample masked `(t0 -> t)` displacement pairs strictly from `OBSERVED` cells.

    Returns `(X [M, 30], y_dxy [M, 2], horizons_s [M])`.
    Never reads `EXTRAPOLATED` coordinates.
    """
    cache = _build_context_cache(
        tracking,
        orient_attack_direction=orient_attack_direction,
        exclude_inferred_gk=exclude_inferred_gk,
    )
    rng = np.random.default_rng(seed)
    eligible_frames = (
        np.ones(tracking.n_frames, dtype=bool)
        if frame_mask is None
        else np.asarray(frame_mask, dtype=bool)
    )

    # Pre-index observed relative frames per (period, slot)
    period_data: list[tuple[np.ndarray, np.ndarray, dict[int, np.ndarray]]] = []
    for p in np.unique(cache.periods):
        p_idx = np.flatnonzero(cache.periods == p)
        if len(p_idx) < 5:
            continue
        p_ts = cache.ts[p_idx]
        obs_by_slot: dict[int, np.ndarray] = {}
        for s in range(tracking.n_players):
            if exclude_inferred_gk and cache.slot_is_gk[s]:
                continue
            rel = np.flatnonzero(cache.obs[p_idx, s] & eligible_frames[p_idx])
            if rel.size >= 4:
                obs_by_slot[s] = rel
        if obs_by_slot:
            period_data.append((p_idx, p_ts, obs_by_slot))

    if not period_data:
        return (
            np.empty((0, FEATURE_DIM), dtype=np.float64),
            np.empty((0, 2), dtype=np.float64),
            np.empty((0,), dtype=np.float64),
        )

    # Build candidate anchor indices for uniform random sampling
    candidates: list[tuple[int, int, int]] = []  # (pd_i, slot, anchor_k)
    for pd_i, (_p_idx, _p_ts, obs_by_slot) in enumerate(period_data):
        for s, rel in obs_by_slot.items():
            # Subsample anchors every ~5 frames (~0.5 s at 10 Hz) to keep candidate pool light
            step = max(1, round(0.5 / max(np.median(np.diff(_p_ts)), 1e-3)))
            for k in range(1, rel.size - 1, step):
                candidates.append((pd_i, s, k))

    if not candidates:
        return (
            np.empty((0, FEATURE_DIM), dtype=np.float64),
            np.empty((0, 2), dtype=np.float64),
            np.empty((0,), dtype=np.float64),
        )

    order = rng.permutation(len(candidates))
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    hs: list[float] = []

    for ci in order:
        if len(xs) >= max_samples:
            break
        pd_i, slot, anchor_k = candidates[int(ci)]
        p_idx, p_ts, obs_by_slot = period_data[pd_i]
        rel = obs_by_slot[slot]
        t0_rel = int(rel[anchor_k])
        t0_ts = float(p_ts[t0_rel])
        t_min = t0_ts + min_gap_s
        t_max = t0_ts + max_gap_s

        # Binary search observed future frames inside (min_gap_s, max_gap_s]
        obs_ts = p_ts[rel]
        lo = int(np.searchsorted(obs_ts, t_min, side="right"))
        hi = int(np.searchsorted(obs_ts, t_max, side="right"))
        if hi <= lo:
            continue
        pick_k = int(rng.integers(lo, hi))
        t_rel = int(rel[pick_k])
        t0 = int(p_idx[t0_rel])
        t = int(p_idx[t_rel])
        h = float(p_ts[t_rel] - t0_ts)
        if not (min_gap_s < h <= max_gap_s + 1e-12):
            continue

        # Target displacement in oriented coordinates (sanity guard against teleport spikes)
        tid = cache.slot_team[slot]
        sign = -1.0 if cache.team_flip_per_frame[tid][t0] else 1.0
        dx = (float(cache.xy_oriented[t, slot, 0]) - float(cache.xy_oriented[t0, slot, 0])) * sign
        dy = (float(cache.xy_oriented[t, slot, 1]) - float(cache.xy_oriented[t0, slot, 1])) * sign
        if not (np.isfinite(dx) and np.isfinite(dy)):
            continue
        if np.hypot(dx, dy) > _MAX_INPUT_SPEED_MPS * h:
            continue

        feat = _build_single_feature(
            cache,
            slot,
            t0,
            t,
            p_rel_obs=rel,
            p_idx=p_idx,
            anchor_obs_k=anchor_k,
            max_vel_gap_s=max_vel_gap_s,
            exclude_team_slot_at_target=True,
        )
        if not np.all(np.isfinite(feat)):
            continue
        xs.append(feat)
        ys.append(np.array([dx, dy], dtype=np.float64))
        hs.append(h)

    if not xs:
        return (
            np.empty((0, FEATURE_DIM), dtype=np.float64),
            np.empty((0, 2), dtype=np.float64),
            np.empty((0,), dtype=np.float64),
        )
    return np.vstack(xs), np.vstack(ys), np.asarray(hs, dtype=np.float64)


class MaskedTemporalMLP:
    """Two-hidden-layer tanh MLP predicting heteroscedastic `(mu_dx, mu_dy, log_sx, log_sy)`."""

    def __init__(self, input_dim: int = FEATURE_DIM, hidden_dim: int = 64, seed: int = 42) -> None:
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        rng = np.random.default_rng(seed)
        # Xavier/Glorot uniform initialization
        l1 = np.sqrt(6.0 / (input_dim + hidden_dim))
        l2 = np.sqrt(6.0 / (hidden_dim + hidden_dim))
        l3 = np.sqrt(6.0 / (hidden_dim + 4))
        self.params: dict[str, np.ndarray] = {
            "W1": rng.uniform(-l1, l1, (input_dim, hidden_dim)),
            "b1": np.zeros(hidden_dim, dtype=np.float64),
            "W2": rng.uniform(-l2, l2, (hidden_dim, hidden_dim)),
            "b2": np.zeros(hidden_dim, dtype=np.float64),
            "W3": rng.uniform(-l3, l3, (hidden_dim, 4)),
            "b3": np.array([0.0, 0.0, np.log(6.0), np.log(5.0)], dtype=np.float64),
        }
        self.x_mean = np.zeros(input_dim, dtype=np.float64)
        self.x_std = np.ones(input_dim, dtype=np.float64)
        self.calibration_scale = 1.0
        self.history: TemporalTrainingHistory | None = None

    def _standardize(self, X: np.ndarray) -> np.ndarray:
        return (X - self.x_mean) / self.x_std

    def _forward(self, Xn: np.ndarray) -> tuple[np.ndarray, tuple[np.ndarray, ...]]:
        z1 = Xn @ self.params["W1"] + self.params["b1"]
        a1 = np.tanh(z1)
        z2 = a1 @ self.params["W2"] + self.params["b2"]
        a2 = np.tanh(z2)
        out = a2 @ self.params["W3"] + self.params["b3"]
        return out, (Xn, a1, a2)

    @staticmethod
    def _nll_loss_and_grad(
        out: np.ndarray, y: np.ndarray
    ) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
        mu = out[:, :2]
        raw_ls = out[:, 2:]
        ls = np.clip(raw_ls, _LOG_SIGMA_MIN, _LOG_SIGMA_MAX)
        inv_var = np.exp(-2.0 * ls)
        err = mu - y
        sq_z = (err * err) * inv_var
        loss = float(np.mean(0.5 * np.sum(sq_z + 2.0 * ls, axis=1)))

        n = float(y.shape[0])
        d_mu = (err * inv_var) / n
        d_ls = (1.0 - sq_z) / n
        # Zero gradient outside clamp bounds
        in_bounds = (raw_ls >= _LOG_SIGMA_MIN) & (raw_ls <= _LOG_SIGMA_MAX)
        d_ls = d_ls * in_bounds
        d_out = np.concatenate([d_mu, d_ls], axis=1)
        return loss, d_out, mu, np.exp(ls)

    def _backward(
        self, d_out: np.ndarray, cache: tuple[np.ndarray, ...], weight_decay: float
    ) -> dict[str, np.ndarray]:
        Xn, a1, a2 = cache
        dW3 = a2.T @ d_out + weight_decay * self.params["W3"]
        db3 = np.sum(d_out, axis=0)
        da2 = d_out @ self.params["W3"].T
        dz2 = da2 * (1.0 - a2 * a2)
        dW2 = a1.T @ dz2 + weight_decay * self.params["W2"]
        db2 = np.sum(dz2, axis=0)
        da1 = dz2 @ self.params["W2"].T
        dz1 = da1 * (1.0 - a1 * a1)
        dW1 = Xn.T @ dz1 + weight_decay * self.params["W1"]
        db1 = np.sum(dz1, axis=0)
        return {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2, "W3": dW3, "b3": db3}

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        config: TemporalTrainingConfig | None = None,
    ) -> TemporalTrainingHistory:
        """Fit scaler, weights (Adam + early stopping on val NLL), and val calibration scale."""
        cfg = config or TemporalTrainingConfig()
        if X_train.shape[0] == 0 or X_val.shape[0] == 0:
            raise ValueError("Training and validation sample arrays must be non-empty.")

        if cfg.augment_lateral_flip:
            X_flip = X_train.copy()
            X_flip[:, _LATERAL_FLIP_INDICES] *= -1.0
            y_flip = y_train.copy()
            y_flip[:, 1] *= -1.0
            X_tr = np.concatenate([X_train, X_flip], axis=0)
            y_tr = np.concatenate([y_train, y_flip], axis=0)
        else:
            X_tr = X_train.copy()
            y_tr = y_train.copy()

        # Fit scaler strictly on training split
        self.x_mean = np.mean(X_tr, axis=0)
        std = np.std(X_tr, axis=0)
        self.x_std = np.where(std > 1e-8, std, 1.0)
        Xn_tr = self._standardize(X_tr)
        Xn_val = self._standardize(X_val)

        # Reset Adam moments
        m = {k: np.zeros_like(v) for k, v in self.params.items()}
        v = {k: np.zeros_like(val) for k, val in self.params.items()}
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        step_i = 0
        rng = np.random.default_rng(cfg.seed)

        best_val_nll = float("inf")
        best_epoch = 0
        best_params = {k: val.copy() for k, val in self.params.items()}
        train_nlls: list[float] = []
        val_nlls: list[float] = []
        val_rmses: list[float] = []
        stale = 0

        n_tr = Xn_tr.shape[0]
        for epoch in range(1, cfg.max_epochs + 1):
            perm = rng.permutation(n_tr)
            # Cosine LR decay over max_epochs
            lr = cfg.learning_rate * 0.5 * (1.0 + np.cos(np.pi * (epoch - 1) / cfg.max_epochs))
            ep_losses: list[float] = []
            for start in range(0, n_tr, cfg.batch_size):
                idx = perm[start : start + cfg.batch_size]
                out, fcache = self._forward(Xn_tr[idx])
                loss, d_out, _, _ = self._nll_loss_and_grad(out, y_tr[idx])
                grads = self._backward(d_out, fcache, cfg.weight_decay)

                # Global gradient norm clip
                sq_norm = sum(float(np.sum(g * g)) for g in grads.values())
                gnorm = float(np.sqrt(sq_norm))
                if gnorm > cfg.grad_clip_norm and gnorm > 0.0:
                    scale = cfg.grad_clip_norm / gnorm
                    for k in grads:
                        grads[k] = grads[k] * scale

                step_i += 1
                bc1 = 1.0 - beta1**step_i
                bc2 = 1.0 - beta2**step_i
                for k in self.params:
                    m[k] = beta1 * m[k] + (1.0 - beta1) * grads[k]
                    v[k] = beta2 * v[k] + (1.0 - beta2) * (grads[k] * grads[k])
                    m_hat = m[k] / bc1
                    v_hat = v[k] / bc2
                    self.params[k] -= lr * m_hat / (np.sqrt(v_hat) + eps)
                ep_losses.append(loss)

            v_out, _ = self._forward(Xn_val)
            v_nll, _, v_mu, _ = self._nll_loss_and_grad(v_out, y_val)
            v_rmse = float(np.sqrt(np.mean(np.sum((v_mu - y_val) ** 2, axis=1))))
            train_nlls.append(float(np.mean(ep_losses)))
            val_nlls.append(v_nll)
            val_rmses.append(v_rmse)

            if v_nll < best_val_nll - 1e-5:
                best_val_nll = v_nll
                best_epoch = epoch
                best_params = {k: val.copy() for k, val in self.params.items()}
                stale = 0
            else:
                stale += 1
                if stale >= cfg.patience:
                    break

        self.params = best_params

        # Post-hoc variance calibration strictly on validation split: RMS(z_norm) == 1.0
        v_mu_best, v_sig_raw = self.predict(X_val, calibrated=False)
        v_err_sq = np.sum((v_mu_best - y_val) ** 2, axis=1)
        v_var_raw = np.sum(v_sig_raw * v_sig_raw, axis=1)
        self.calibration_scale = float(np.sqrt(np.mean(v_err_sq / np.maximum(v_var_raw, 1e-6))))

        self.history = TemporalTrainingHistory(
            train_nll=tuple(train_nlls),
            val_nll=tuple(val_nlls),
            val_rmse_m=tuple(val_rmses),
            best_epoch=best_epoch,
            calibration_scale=self.calibration_scale,
            n_train_samples=int(X_tr.shape[0]),
            n_val_samples=int(X_val.shape[0]),
        )
        return self.history

    def predict(self, X: np.ndarray, *, calibrated: bool = True) -> tuple[np.ndarray, np.ndarray]:
        """Predict `(mu_dxy [M, 2], sigma_xy [M, 2])` in oriented meters."""
        if X.shape[0] == 0:
            return np.empty((0, 2), dtype=np.float64), np.empty((0, 2), dtype=np.float64)
        Xn = self._standardize(X)
        out, _ = self._forward(Xn)
        mu = out[:, :2]
        ls = np.clip(out[:, 2:], _LOG_SIGMA_MIN, _LOG_SIGMA_MAX)
        sig = np.exp(ls)
        if calibrated:
            sig = sig * self.calibration_scale
        return mu, sig


def apply_temporal_model_imputation(
    tracking: TrackingData,
    model: MaskedTemporalMLP,
    *,
    min_gap_s: float = 1.5,
    max_gap_s: float = 15.0,
    max_vel_gap_s: float = 0.5,
    base_result: ImputationResult | None = None,
    exclude_inferred_gk: bool = True,
    orient_attack_direction: bool = True,
    batch_size: int = 8192,
) -> TemporalImputationResult:
    """Fill missing cells with `min_gap_s < h <= max_gap_s` strictly as `MODEL_ESTIMATED`.

    - Input features are ALWAYS computed strictly from `tracking` (`OBSERVED` cells only).
    - If `base_result` (e.g., `constant_velocity_extrapolation`) is supplied, its filled
      cells retain their original coordinates and `EstimateSource` tag untouched.
    - Original `OBSERVED` coordinates in `tracking` are preserved bit-for-bit (`NONE`).
    """
    if min_gap_s < 0.0 or max_gap_s <= min_gap_s:
        raise ValueError(f"Expected 0 <= min_gap_s < max_gap_s, got ({min_gap_s}, {max_gap_s})")

    base_tracking = _as_metric_center(tracking)
    cache = _build_context_cache(
        base_tracking,
        orient_attack_direction=orient_attack_direction,
        exclude_inferred_gk=exclude_inferred_gk,
    )

    out_xy = base_tracking.player_xy.astype(np.float64, copy=True)
    orig_obs = base_tracking.player_obs_status == ObservationStatus.OBSERVED
    est_src = np.full(orig_obs.shape, EstimateSource.NONE, dtype=np.uint8)
    sigma_eucl = np.full(orig_obs.shape, np.nan, dtype=np.float64)
    sigma_eucl[orig_obs] = 0.0
    n_base_preserved = 0

    part = base_tracking.player_part_status
    has_part = bool(np.any(part == ParticipationStatus.CONFIRMED_ACTIVE))
    if base_result is not None:
        if base_result.player_xy.shape != out_xy.shape:
            raise ValueError("base_result shape mismatch with tracking")
        base_filled = (~orig_obs) & (base_result.player_estimate_source != EstimateSource.NONE)
        if has_part:
            base_filled &= part != ParticipationStatus.CONFIRMED_INACTIVE
        out_xy[base_filled] = base_result.player_xy[base_filled]
        est_src[base_filled] = base_result.player_estimate_source[base_filled]
        n_base_preserved = int(base_filled.sum())

    # Collect target cells to predict (strictly missing in BOTH orig_obs and base_result)
    occupied = orig_obs | (est_src != EstimateSource.NONE)
    feats: list[np.ndarray] = []
    targets: list[tuple[int, int, float, float, float]] = []  # (t, slot, x0_world, y0_world, sign)

    for p in np.unique(cache.periods):
        p_idx = np.flatnonzero(cache.periods == p)
        if len(p_idx) < 3:
            continue
        p_ts = cache.ts[p_idx]
        for slot in range(base_tracking.n_players):
            if exclude_inferred_gk and cache.slot_is_gk[slot]:
                continue
            rel_obs = np.flatnonzero(cache.obs[p_idx, slot])
            if rel_obs.size == 0:
                continue
            tid = cache.slot_team[slot]
            for k in range(rel_obs.size):
                last_r = int(rel_obs[k])
                end_r = int(rel_obs[k + 1]) if k + 1 < rel_obs.size else len(p_idx)
                if end_r - last_r <= 1:
                    continue
                t0 = int(p_idx[last_r])
                t0_ts = float(p_ts[last_r])
                gap_slice = p_idx[last_r + 1 : end_r]
                horizons = cache.ts[gap_slice] - t0_ts
                in_win = (horizons > min_gap_s + 1e-12) & (horizons <= max_gap_s + 1e-12)
                if not np.any(in_win):
                    continue
                sign = -1.0 if cache.team_flip_per_frame[tid][t0] else 1.0
                x0_w = float(cache.xy_oriented[t0, slot, 0])
                y0_w = float(cache.xy_oriented[t0, slot, 1])
                for t in gap_slice[in_win]:
                    ti = int(t)
                    if occupied[ti, slot]:
                        continue
                    if has_part and part[ti, slot] == ParticipationStatus.CONFIRMED_INACTIVE:
                        continue
                    fvec = _build_single_feature(
                        cache,
                        slot,
                        t0,
                        ti,
                        p_rel_obs=rel_obs,
                        p_idx=p_idx,
                        anchor_obs_k=k,
                        max_vel_gap_s=max_vel_gap_s,
                        exclude_team_slot_at_target=True,
                    )
                    if not np.all(np.isfinite(fvec)):
                        continue
                    feats.append(fvec)
                    targets.append((ti, slot, x0_w, y0_w, sign))

    n_model_filled = len(targets)
    if n_model_filled > 0:
        X_all = np.vstack(feats)
        for start in range(0, n_model_filled, batch_size):
            X_b = X_all[start : start + batch_size]
            mu_b, sig_b = model.predict(X_b, calibrated=True)
            sig_e_b = np.hypot(sig_b[:, 0], sig_b[:, 1])
            for j in range(len(X_b)):
                ti, slot, x0_w, y0_w, sign = targets[start + j]
                # Rotate oriented displacement back to world metric_center
                out_xy[ti, slot, 0] = x0_w + float(mu_b[j, 0]) * sign
                out_xy[ti, slot, 1] = y0_w + float(mu_b[j, 1]) * sign
                est_src[ti, slot] = EstimateSource.MODEL_ESTIMATED
                sigma_eucl[ti, slot] = float(sig_e_b[j])

    new_obs = classify_coord_pairs(out_xy)
    n_rem = int((new_obs != ObservationStatus.OBSERVED).sum())
    imp = ImputationResult(
        player_xy=_freeze(out_xy),
        player_obs_status=_freeze(new_obs),
        player_estimate_source=_freeze(est_src),
        metadata=ImputationMetadata(
            method=(
                "const_vel_plus_masked_temporal_mlp"
                if base_result is not None
                else "masked_temporal_mlp"
            ),
            estimate_source=EstimateSource.MODEL_ESTIMATED,
            max_gap_s=float(max_gap_s),
            n_observed_input=int(orig_obs.sum()),
            n_imputed=n_model_filled + n_base_preserved,
            n_remaining_missing=n_rem,
            uses_inferred_attack_direction=orient_attack_direction,
            notes=(
                (
                    f"min_gap_s={min_gap_s}, max_gap_s={max_gap_s}, "
                    f"n_model_filled={n_model_filled}, n_base_preserved={n_base_preserved}, "
                    f"cal_scale={model.calibration_scale:.4f}"
                ),
            ),
        ),
    )
    return TemporalImputationResult(
        imputation=imp,
        uncertainty_sigma_m=_freeze(sigma_eucl),
        n_model_filled=n_model_filled,
        n_base_preserved=n_base_preserved,
    )
