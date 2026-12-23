"""Unit tests for Phase 15 masked temporal imputation model (DEC-008 provenance)."""

from __future__ import annotations

import numpy as np

from tactiq.imputation import (
    FEATURE_DIM,
    MaskedTemporalMLP,
    TemporalTrainingConfig,
    apply_temporal_model_imputation,
    build_masked_training_samples,
    constant_velocity_extrapolation,
)
from tactiq.tracking import (
    AttackingDirectionInfo,
    CoordinateSpec,
    EstimateSource,
    MatchMetadata,
    ObservationStatus,
    ParticipationStatus,
    PlayerMetadata,
    TeamMetadata,
    TrackingData,
    classify_coord_pairs,
)


def _make_synthetic_match(
    *,
    n_frames: int = 80,
    fps: float = 10.0,
    period_split: int = 40,
    drop_slot: int = 1,
    drop_slice: slice | None = None,
    p2_flip: bool = True,
) -> TrackingData:
    """Create a smooth synthetic match in metric_center with 4 outfield + 1 GK on home."""
    rng = np.random.default_rng(7)
    n_players = 6
    ts = np.arange(n_frames, dtype=np.float64) / fps
    fids = np.arange(n_frames, dtype=np.int32)
    periods = np.where(np.arange(n_frames) < period_split, 1, 2).astype(np.uint8)
    xy = np.zeros((n_frames, n_players, 2), dtype=np.float64)

    base_x = np.array([-45.0, -5.0, 5.0, 0.0, 10.0, 45.0])
    base_y = np.array([0.0, -10.0, 10.0, 0.0, -5.0, 0.0])
    vx = np.array([0.0, 1.8, 1.4, 1.6, 1.2, 0.0])
    vy = np.array([0.0, 0.4, -0.3, 0.2, 0.1, 0.0])
    for s in range(n_players):
        t_p = np.where(periods == 1, ts, ts - ts[period_split])
        xy[:, s, 0] = base_x[s] + vx[s] * t_p + 0.05 * rng.normal(size=n_frames)
        xy[:, s, 1] = base_y[s] + vy[s] * t_p + 0.05 * rng.normal(size=n_frames)

    if drop_slice is not None:
        xy[drop_slice, drop_slot, :] = np.nan

    obs = classify_coord_pairs(xy)
    part = np.full((n_frames, n_players), ParticipationStatus.CONFIRMED_ACTIVE, dtype=np.uint8)
    # Mark slot 4 inactive during last 10 frames to test CONFIRMED_INACTIVE guard
    part[-10:, 4] = ParticipationStatus.CONFIRMED_INACTIVE
    xy[-10:, 4, :] = np.nan
    obs[-10:, 4] = ObservationStatus.MISSING

    ball_xy = np.column_stack([2.0 * ts - 10.0, np.sin(ts) * 4.0]).astype(np.float64)
    ball_obs = classify_coord_pairs(ball_xy)
    p2_dir = "-x" if p2_flip else "+x"
    teams = (
        TeamMetadata(
            team_id="home",
            raw_label="Home",
            attacking_direction_by_period=(
                (1, AttackingDirectionInfo("+x", "provider")),
                (2, AttackingDirectionInfo(p2_dir, "provider")),
            ),
        ),
        TeamMetadata(
            team_id="away",
            raw_label="Away",
            attacking_direction_by_period=(
                (1, AttackingDirectionInfo("-x", "provider")),
                (2, AttackingDirectionInfo("+x" if p2_flip else "-x", "provider")),
            ),
        ),
    )
    players = tuple(
        PlayerMetadata(
            slot_index=i,
            player_id=f"p{i}",
            team_id="home" if i < 5 else "away",
            provider_label=f"P{i}",
            role_hint="goalkeeper" if i in (0, 5) else "outfield",
        )
        for i in range(n_players)
    )
    return TrackingData(
        player_xy=xy,
        player_obs_status=obs,
        player_part_status=part,
        ball_xy=ball_xy,
        ball_obs_status=ball_obs,
        frame_ids=fids,
        timestamps_s=ts,
        periods=periods,
        frame_flags=np.zeros(n_frames, dtype=np.uint16),
        coordinate_spec=CoordinateSpec(
            unit="meters",
            origin="center",
            x_direction="right",
            y_direction="up",
            pitch_length_m=105.0,
            pitch_width_m=68.0,
            pitch_dimensions_source="provider_documented",
        ),
        metadata=MatchMetadata(match_id="synth_p15", provider="synthetic", sampling_rate_hz=fps),
        teams=teams,
        players=players,
    )


def test_analytical_gradients_match_finite_differences() -> None:
    rng = np.random.default_rng(123)
    model = MaskedTemporalMLP(input_dim=6, hidden_dim=8, seed=123)
    Xn = rng.normal(size=(10, 6))
    y = rng.normal(scale=3.0, size=(10, 2))
    out, fcache = model._forward(Xn)
    loss, d_out, _, _ = model._nll_loss_and_grad(out, y)
    assert np.isfinite(loss)
    grads = model._backward(d_out, fcache, weight_decay=1e-3)

    eps = 1e-6
    for k in ("W1", "b1", "W2", "b2", "W3", "b3"):
        orig = model.params[k].copy()
        num_g = np.zeros_like(orig)
        it = np.nditer(orig, flags=["multi_index"])
        for _ in it:
            idx = it.multi_index
            model.params[k][idx] = orig[idx] + eps
            lp, _, _, _ = model._nll_loss_and_grad(model._forward(Xn)[0], y)
            lp += 0.5 * 1e-3 * sum(float(np.sum(model.params[w] ** 2)) for w in ("W1", "W2", "W3"))
            model.params[k][idx] = orig[idx] - eps
            lm, _, _, _ = model._nll_loss_and_grad(model._forward(Xn)[0], y)
            lm += 0.5 * 1e-3 * sum(float(np.sum(model.params[w] ** 2)) for w in ("W1", "W2", "W3"))
            num_g[idx] = (lp - lm) / (2.0 * eps)
            model.params[k][idx] = orig[idx]
        np.testing.assert_allclose(grads[k], num_g, rtol=1e-4, atol=1e-5)


def test_training_determinism_and_non_mutation_provenance() -> None:
    train_tr = _make_synthetic_match(n_frames=120, period_split=60, drop_slice=None)
    # Gap from frame 15 to 38 (at 10 Hz => t0=1.4s -> h up to 2.4s, so >1.5s is frames 30..38)
    eval_tr = _make_synthetic_match(
        n_frames=80, period_split=40, drop_slot=1, drop_slice=slice(15, 39)
    )
    raw_xy_before = eval_tr.player_xy.copy()

    X_tr, y_tr, h_tr = build_masked_training_samples(
        train_tr, min_gap_s=1.5, max_gap_s=4.0, max_samples=200, seed=42
    )
    assert X_tr.shape[1] == FEATURE_DIM
    assert y_tr.shape == (X_tr.shape[0], 2)
    assert np.all(h_tr > 1.5) and np.all(h_tr <= 4.0)
    assert np.all(np.isfinite(X_tr)) and np.all(np.isfinite(y_tr))

    cfg = TemporalTrainingConfig(hidden_dim=16, max_epochs=5, batch_size=32, seed=99)
    split = int(0.75 * len(X_tr))
    assert split > 0 and split < len(X_tr)
    m1 = MaskedTemporalMLP(input_dim=FEATURE_DIM, hidden_dim=16, seed=99)
    h1 = m1.fit(X_tr[:split], y_tr[:split], X_tr[split:], y_tr[split:], cfg)
    m2 = MaskedTemporalMLP(input_dim=FEATURE_DIM, hidden_dim=16, seed=99)
    h2 = m2.fit(X_tr[:split], y_tr[:split], X_tr[split:], y_tr[split:], cfg)
    assert h1.val_nll == h2.val_nll
    assert np.isclose(m1.calibration_scale, m2.calibration_scale)
    assert np.all(np.isfinite(h1.train_nll)) and np.all(np.isfinite(h1.val_nll))

    base_cv = constant_velocity_extrapolation(eval_tr, max_gap_s=1.5)
    res = apply_temporal_model_imputation(
        eval_tr, m1, min_gap_s=1.5, max_gap_s=4.0, base_result=base_cv
    )

    # Zero mutation of original OBSERVED arrays
    np.testing.assert_array_equal(eval_tr.player_xy, raw_xy_before)
    obs_in = eval_tr.player_obs_status == ObservationStatus.OBSERVED
    np.testing.assert_array_equal(res.imputation.player_xy[obs_in], eval_tr.player_xy[obs_in])
    assert np.all(res.imputation.player_estimate_source[obs_in] == EstimateSource.NONE)
    assert np.all(res.uncertainty_sigma_m[obs_in] == 0.0)

    # Strict separation: <=1.5s is EXTRAPOLATED, >1.5s is MODEL_ESTIMATED
    src = res.imputation.player_estimate_source
    assert np.all(src[15:30, 1] == EstimateSource.EXTRAPOLATED)  # dt = 0.1..1.5 s
    assert np.all(src[30:39, 1] == EstimateSource.MODEL_ESTIMATED)  # dt = 1.6..2.4 s
    assert np.all(np.isfinite(res.uncertainty_sigma_m[30:39, 1]))
    assert np.all(res.uncertainty_sigma_m[30:39, 1] > 0.0)
    assert res.n_model_filled == 9
    assert res.n_base_preserved == 15

    # CONFIRMED_INACTIVE player (slot 4, last 10 frames) is never hallucinated
    assert np.all(src[-10:, 4] == EstimateSource.NONE)
    assert np.all(np.isnan(res.imputation.player_xy[-10:, 4, :]))

    # Returned arrays are read-only
    assert not res.imputation.player_xy.flags.writeable
    assert not res.imputation.player_estimate_source.flags.writeable
    assert not res.uncertainty_sigma_m.flags.writeable
