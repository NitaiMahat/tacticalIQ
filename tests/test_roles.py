"""Unit tests for Hungarian role matching, permutation invariance, and centroid bias."""

from __future__ import annotations

import numpy as np
import pytest

from tactiq import (
    AttackingDirectionInfo,
    CoordinateSpec,
    MatchMetadata,
    ObservationStatus,
    ParticipationStatus,
    PlayerMetadata,
    TeamMetadata,
    TrackingData,
)
from tactiq.experiments import DegradationCondition
from tactiq.roles import (
    RoleTemplate,
    assign_roles,
    evaluate_centroid_and_role_stability,
    fit_role_template,
)


def _make_tracking(
    p_xy: np.ndarray,
    *,
    gk_slot: int | None = 0,
    periods: np.ndarray | None = None,
) -> TrackingData:
    n_frames, n_players, _ = p_xy.shape
    per = np.ones(n_frames, dtype=np.uint8) if periods is None else periods
    fin = np.isfinite(p_xy)
    both = fin[..., 0] & fin[..., 1]
    either = fin[..., 0] | fin[..., 1]
    obs = np.full((n_frames, n_players), ObservationStatus.MISSING, dtype=np.uint8)
    obs[either & ~both] = ObservationStatus.PARTIAL_PAIR
    obs[both] = ObservationStatus.OBSERVED

    players = tuple(
        PlayerMetadata(
            slot_index=i,
            player_id=f"P{i}",
            team_id="home",
            role_hint="goalkeeper" if (gk_slot is not None and i == gk_slot) else None,
            role_source="inferred_gk" if (gk_slot is not None and i == gk_slot) else "unknown",
        )
        for i in range(n_players)
    )
    teams = (
        TeamMetadata(
            team_id="home",
            raw_label="Home",
            attacking_direction_by_period=(
                (1, AttackingDirectionInfo(direction="+x", source="inferred_gk")),
                (2, AttackingDirectionInfo(direction="-x", source="inferred_gk")),
            ),
        ),
    )
    spec = CoordinateSpec(
        unit="meters",
        origin="center",
        x_direction="right",
        y_direction="up",
        pitch_length_m=105.0,
        pitch_width_m=68.0,
        pitch_dimensions_source="assumed",
        nominal_bounds=((-52.5, 52.5), (-34.0, 34.0)),
    )
    b_xy = np.full((n_frames, 2), np.nan, dtype=np.float64)
    return TrackingData(
        player_xy=np.asarray(p_xy, dtype=np.float64),
        player_obs_status=obs,
        player_part_status=np.full(
            (n_frames, n_players), ParticipationStatus.UNKNOWN, dtype=np.uint8
        ),
        ball_xy=b_xy,
        ball_obs_status=np.full(n_frames, ObservationStatus.MISSING, dtype=np.uint8),
        frame_ids=np.arange(1, n_frames + 1, dtype=np.int32),
        timestamps_s=np.arange(n_frames, dtype=np.float64) * 0.04,
        periods=per,
        frame_flags=np.zeros(n_frames, dtype=np.uint16),
        coordinate_spec=spec,
        metadata=MatchMetadata(match_id="syn_roles", provider="synthetic", sampling_rate_hz=25.0),
        teams=teams,
        players=players,
    )


def test_permutation_invariance_and_identity_traceability():
    # 1 GK + 4 distinct outfield corners in asymmetric positions
    outfield = np.array(
        [
            [-14.0, -10.0],
            [-10.0, 12.0],
            [8.0, -15.0],
            [16.0, 13.0],
        ]
    )
    base_frame = np.vstack([[-45.0, 0.0], outfield])
    rng = np.random.default_rng(0)
    frames = np.stack(
        [base_frame + np.vstack([[0, 0], rng.normal(0, 0.5, size=(4, 2))]) for _ in range(8)]
    )

    d_orig = _make_tracking(frames, gk_slot=0)
    # Permute outfield slots [1, 2, 3, 4] -> [3, 1, 4, 2]
    perm = [0, 3, 1, 4, 2]
    d_perm = _make_tracking(frames[:, perm, :], gk_slot=0)

    tmpl_orig = fit_role_template([(d_orig, None)], n_roles=4, step=1, random_state=42)
    tmpl_perm = fit_role_template([(d_perm, None)], n_roles=4, step=1, random_state=42)
    np.testing.assert_allclose(tmpl_orig.positions, tmpl_perm.positions, atol=1e-10)

    r_orig = assign_roles(d_orig, tmpl_orig, "home")
    r_perm = assign_roles(d_perm, tmpl_orig, "home")

    # Role-ordered coordinates and centroids must match identically
    np.testing.assert_allclose(r_orig.centroid, r_perm.centroid, atol=1e-12)
    np.testing.assert_allclose(r_orig.role_xy, r_perm.role_xy, atol=1e-12)
    np.testing.assert_allclose(r_orig.role_abs_xy, r_perm.role_abs_xy, atol=1e-12)
    # Slot-to-role must follow each player's identity across the permutation
    out_perm = np.array(
        [2, 0, 3, 1]
    )  # maps permuted outfield local idx -> original outfield local idx
    np.testing.assert_array_equal(r_perm.slot_to_role, r_orig.slot_to_role[:, out_perm])

    # Read-only output arrays
    with pytest.raises(ValueError, match="read-only"):
        r_orig.role_xy[0, 0, 0] = 0.0


def test_rectangular_assignment_and_overlap_dedup():
    # Known 4-role template
    tmpl_pos = np.array([[-10.0, -10.0], [-10.0, 10.0], [10.0, -10.0], [10.0, 10.0]])
    tmpl = RoleTemplate(
        positions=tmpl_pos,
        n_roles=4,
        n_train_frames=1,
        n_iters_run=1,
        converged_shift_m=0.0,
        train_match_ids=("syn",),
        uses_inferred_attack_direction=False,
        pitch_length_m=105.0,
        pitch_width_m=68.0,
    )

    # 5 outfield slots (no GK excluded):
    # Frame 0: 2 players observed -> rectangular 2x4, 2 roles left unassigned (-1 / NaN)
    # Frame 1: 5 players where slot 4 duplicates slot 0 exact coords -> deduped (>max_team_players=4)
    p_xy = np.full((2, 5, 2), np.nan, dtype=np.float64)
    p_xy[0, :2] = [[-10.0, -10.0], [10.0, 10.0]]
    p_xy[1] = [[-10.0, -10.0], [-10.0, 10.0], [10.0, -10.0], [10.0, 10.0], [-10.0, -10.0]]

    data = _make_tracking(p_xy, gk_slot=None)
    raw_before = data.player_xy.copy()
    res = assign_roles(data, tmpl, "home", exclude_inferred_gk=False, max_team_players=4)
    np.testing.assert_array_equal(data.player_xy, raw_before)

    # Frame 0: exactly 2 assigned, 2 unassigned (-1 / NaN)
    assert res.n_observed[0] == 2
    assert int((res.role_to_slot[0] >= 0).sum()) == 2
    assert int((res.role_to_slot[0] == -1).sum()) == 2
    unassigned = res.role_to_slot[0] == -1
    assert np.isnan(res.role_xy[0, unassigned]).all()
    assert np.isnan(res.role_abs_xy[0, unassigned]).all()
    # Frame 1: overlap deduped from 5 -> 4
    assert bool(res.overlap_deduped[1]) is True
    assert res.n_observed[1] == 4
    assert res.slot_to_role[1, 4] == -1
    assert set(res.role_to_slot[1].tolist()) == {0, 1, 2, 3}


def test_centroid_bias_zero_degradation_and_asymmetric_shift():
    # 1 GK + 4 outfield players where 1 wing sits at y = +28 m (above edge threshold 22 m)
    frame = np.array(
        [
            [-45.0, 0.0],  # GK
            [-10.0, -5.0],
            [-2.0, -2.0],
            [4.0, 3.0],
            [8.0, 28.0],  # wing dropped by |y|>22m -> shifts centroid sharply in -y and -x
        ]
    )
    frames = np.stack([frame, frame], axis=0)
    data = _make_tracking(frames, gk_slot=0)
    tmpl = fit_role_template([(data, None)], n_roles=4, step=1, random_state=42)

    conds = [
        DegradationCondition("rand_0", "random_dropout", dropout_prob=0.0),
        DegradationCondition("edge_22m", "touchline_dropout", y_threshold_m=22.0),
    ]
    rows = evaluate_centroid_and_role_stability(
        data, tmpl, {"home": np.array([0, 1])}, conds, seed=42
    )
    by_name = {r.condition: r for r in rows}

    r0 = by_name["rand_0"]
    assert r0.dx_bias_m == 0.0
    assert r0.dy_bias_m == 0.0
    assert r0.dc_norm_mean_m == 0.0
    assert r0.dc_norm_p95_m == 0.0
    assert r0.role_flip_rate_pct == 0.0
    assert r0.n_role_flips == 0

    re = by_name["edge_22m"]
    assert re.mean_n_observed == 3.0
    # Removing (8, 28) shifts centroid mean from (0, 6) to (-2.667, -1.333)
    np.testing.assert_allclose(re.dx_bias_m, -8.0 / 3.0, atol=1e-10)
    np.testing.assert_allclose(re.dy_bias_m, -22.0 / 3.0, atol=1e-10)
    assert re.dc_norm_mean_m > 7.5
