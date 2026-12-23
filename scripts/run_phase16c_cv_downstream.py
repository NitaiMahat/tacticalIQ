"""Phase 16C: End-to-end broadcast CV analytics, zero-shot transfer & uncertainty propagation.

Feeds `data/derived/cv_clips/sample_clip.json` (Phase 16B real 30.0 s Bundesliga broadcast clip)
through TactIQ's existing spatial metrics, kinematics, Metrica `G1+G2` `k=4` zero-shot baseline,
imputation provenance baselines (`const_vel` + Phase 15 `MaskedTemporalMLP`), and
`BroadcastCVExtras` uncertainty propagation.

Honest real-CV safeguards:
  - Never mutates raw arrays or Phase 2-16B outputs.
  - Attacking direction (`team_white=+x`, `team_lime=-x`) is applied ONLY on an in-memory
    derived view and explicitly marked as visual clip-level assumption (`source="inferred_gk"`).
  - Separates **raw un-stitched ByteTrack gaps** (`131` short internal gaps, `0` internal `>1.5 s`,
    `62` trailing tracklet ends!) from a **controlled `4.0 s` dropout** on continuous `trk_16`
    (`750/750` frames) so broken IDs are never disguised as camera-exit imputation wins.
"""

from __future__ import annotations

import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd

from tactiq.discovery import evaluate_cross_match, min_mahalanobis_distances, predictive_entropy
from tactiq.features import (
    FEATURE_COLUMNS,
    build_match_team_state_features,
    build_team_state_features,
)
from tactiq.imputation import (
    MaskedTemporalMLP,
    TemporalTrainingConfig,
    apply_temporal_model_imputation,
    build_masked_training_samples,
    constant_velocity_extrapolation,
)
from tactiq.loading import (
    HomographyQualityFlag,
    load_broadcast_cv_clip,
    load_metrica_match,
    load_skillcorner_match,
)
from tactiq.metrics import compute_kinematics, compute_team_shape
from tactiq.quality import compute_quality_flags, estimate_play_state
from tactiq.tracking import (
    AttackingDirectionInfo,
    EstimateSource,
    ObservationStatus,
    TeamMetadata,
    TrackingData,
    classify_coord_pairs,
)

ROOT = Path(__file__).resolve().parents[1]
CV_JSON = ROOT / "data/derived/cv_clips/sample_clip.json"
PHASE15_JSON = ROOT / "reports/phase15_temporal_eval.json"
SC_ROOT = ROOT / "data/raw/skillcorner"
OUTPUT_JSON = ROOT / "reports/phase16c_cv_downstream.json"

SEED = 42
K_CLUSTERS = 4
STEP_1HZ = 25
SHAPE_ONLY_COLUMNS: tuple[str, ...] = tuple(c for c in FEATURE_COLUMNS if c != "mean_team_speed")
MASK_SLOT_ID = "trk_16"  # longest continuous 750/750 team_white tracklet
MASK_START, MASK_END = 300, 400  # 12.0–16.0 s (4.0 s real dropout)


def _prepare_metrica(game_num: int) -> pd.DataFrame:
    gdir = ROOT / f"data/raw/metrica/game_{game_num}"
    match = load_metrica_match(gdir, match_id=f"metrica_game_{game_num}", verify_checksums=True)
    shapes = {t.team_id: compute_team_shape(match, t.team_id) for t in match.teams}
    kin = compute_kinematics(match)
    flags = compute_quality_flags(match, kin)
    ps = estimate_play_state(match, pre_kickoff_mask=flags.pre_kickoff_window)
    return build_match_team_state_features(match, shapes, kin, flags, ps, step=STEP_1HZ)


def _with_clip_directions(tr: TrackingData) -> TrackingData:
    """Create read-only derived view with visually verified clip-level attacking directions."""
    dir_map = {"team_white": "+x", "team_lime": "-x", "unknown": "unknown"}
    new_teams = tuple(
        TeamMetadata(
            team_id=t.team_id,
            raw_label=t.raw_label,
            name=t.name,
            attacking_direction_by_period=(
                (
                    1,
                    AttackingDirectionInfo(
                        dir_map.get(t.team_id, "unknown"),  # type: ignore[arg-type]
                        "inferred_gk" if t.team_id in ("team_white", "team_lime") else "unknown",
                    ),
                ),
            ),
        )
        for t in tr.teams
    )
    return TrackingData(
        player_xy=tr.player_xy.copy(),
        player_obs_status=tr.player_obs_status.copy(),
        player_part_status=tr.player_part_status.copy(),
        ball_xy=tr.ball_xy.copy(),
        ball_obs_status=tr.ball_obs_status.copy(),
        frame_ids=tr.frame_ids.copy(),
        timestamps_s=tr.timestamps_s.copy(),
        periods=tr.periods.copy(),
        frame_flags=tr.frame_flags.copy(),
        coordinate_spec=tr.coordinate_spec,
        metadata=tr.metadata,
        teams=new_teams,
        players=tr.players,
        events=None,
    )


def _train_phase15_mlp() -> MaskedTemporalMLP:
    """Re-train exact Phase 15 pure-NumPy MLP on 14/3/3 SkillCorner split (zero CV leakage)."""
    p15 = json.loads(PHASE15_JSON.read_text(encoding="utf-8"))
    split = p15["metadata"]["split"]
    x_tr, y_tr = [], []
    for i, mid in enumerate(split["train_ids"]):
        tr, ex = load_skillcorner_match(
            SC_ROOT / f"match_{mid}",
            mode="detected_only",
            verify_checksums=True,
            include_companion_events=False,
        )
        xi, yi, _ = build_masked_training_samples(
            tr,
            frame_mask=ex.camera_present,
            min_gap_s=1.5,
            max_gap_s=15.0,
            max_samples=5000,
            seed=SEED + i,
        )
        x_tr.append(xi)
        y_tr.append(yi)
    x_va, y_va = [], []
    for i, mid in enumerate(split["val_ids"]):
        tr, ex = load_skillcorner_match(
            SC_ROOT / f"match_{mid}",
            mode="detected_only",
            verify_checksums=True,
            include_companion_events=False,
        )
        xi, yi, _ = build_masked_training_samples(
            tr,
            frame_mask=ex.camera_present,
            min_gap_s=1.5,
            max_gap_s=15.0,
            max_samples=4000,
            seed=100 + SEED + i,
        )
        x_va.append(xi)
        y_va.append(yi)
    mlp = MaskedTemporalMLP(hidden_dim=64, seed=SEED)
    mlp.fit(
        np.concatenate(x_tr, axis=0),
        np.concatenate(y_tr, axis=0),
        np.concatenate(x_va, axis=0),
        np.concatenate(y_va, axis=0),
        TemporalTrainingConfig(
            hidden_dim=64,
            learning_rate=2e-3,
            weight_decay=1e-4,
            batch_size=512,
            max_epochs=45,
            patience=8,
            augment_lateral_flip=True,
            seed=SEED,
        ),
    )
    return mlp


def _gap_audit(obs: np.ndarray, slots: np.ndarray) -> dict[str, int]:
    n_int = n_int_gt15 = n_trail = n_lead = 0
    n_t = obs.shape[0]
    for s in slots:
        idx = np.flatnonzero(obs[:, s])
        if idx.size == 0:
            continue
        if idx[0] > 0:
            n_lead += 1
        if idx[-1] < n_t - 1:
            n_trail += 1
        gaps = np.diff(idx) - 1
        n_int += int(np.sum(gaps > 0))
        n_int_gt15 += int(np.sum(gaps > 37))  # >1.5s at 25 Hz
    return {
        "n_internal_gaps": n_int,
        "n_internal_gaps_gt_1p5s": n_int_gt15,
        "n_leading_starts": n_lead,
        "n_trailing_ends": n_trail,
    }


def main() -> None:
    t0 = time.perf_counter()
    print("Loading Phase 16B real broadcast CV clip...")
    tr_raw, ex = load_broadcast_cv_clip(CV_JSON)
    tr = _with_clip_directions(tr_raw)
    obs = tr.player_obs_status == ObservationStatus.OBSERVED
    n_t = tr.n_frames
    ts = tr.timestamps_s

    # 1. Per-team spatial metrics & kinematics at 25 Hz and 1 Hz
    print("Computing 25 Hz & 1 Hz spatial metrics and kinematics...")
    kin = compute_kinematics(tr)
    team_ids = ("team_white", "team_lime")
    shapes = {
        tid: compute_team_shape(tr, tid, exclude_inferred_gk=False, min_players=3)
        for tid in team_ids
    }
    team_counts = {
        t.team_id: obs[:, tr.team_slot_indices(t.team_id)].sum(axis=1).astype(int) for t in tr.teams
    }

    spatial_summary: dict[str, dict[str, object]] = {}
    for tid in team_ids:
        sh = shapes[tid]
        fin_w = np.isfinite(sh.width_trimmed)
        fin_h = np.isfinite(sh.convex_hull_area)
        spatial_summary[tid] = {
            "n_frames_25hz_total": n_t,
            "n_frames_25hz_valid_shape": int(fin_w.sum()),
            "n_frames_25hz_valid_hull": int(fin_h.sum()),
            "n_frames_1hz_valid_shape": int(fin_w[::STEP_1HZ].sum()),
            "count_min_med_max": [
                int(team_counts[tid].min()),
                int(np.median(team_counts[tid])),
                int(team_counts[tid].max()),
            ],
            "centroid_x_mean_m": float(np.nanmean(sh.centroid[:, 0])),
            "centroid_y_mean_m": float(np.nanmean(sh.centroid[:, 1])),
            "width_trimmed_mean_m": float(np.nanmean(sh.width_trimmed)),
            "length_trimmed_mean_m": float(np.nanmean(sh.length_trimmed)),
            "spread_mean_m": float(np.nanmean(sh.spread)),
            "convex_hull_area_mean_m2": float(np.nanmean(sh.convex_hull_area)),
            "gaps": _gap_audit(obs, tr.team_slot_indices(tid)),
        }
        print(
            f"  {tid}: valid_shape={int(fin_w.sum())}/{n_t}, "
            f"W_trim={spatial_summary[tid]['width_trimmed_mean_m']:.1f}m, "
            f"L_trim={spatial_summary[tid]['length_trimmed_mean_m']:.1f}m, "
            f"spread={spatial_summary[tid]['spread_mean_m']:.1f}m, "
            f"hull={spatial_summary[tid]['convex_hull_area_mean_m2']:.0f}m²"
        )

    # 2. Zero-shot Metrica G1+G2 k=4 tactical-state projection & dM_min / H monitoring
    print("\nFitting frozen Metrica G1+G2 k=4 baseline & projecting 30 s broadcast clip...")
    df_m1 = _prepare_metrica(1)
    df_m2 = _prepare_metrica(2)
    train_df = pd.concat([df_m1, df_m2], ignore_index=True)
    models = {}
    for v_name, cols in (("full_raw", FEATURE_COLUMNS), ("shape_only", SHAPE_ONLY_COLUMNS)):
        ev = evaluate_cross_match(
            train_df, df_m1, k=K_CLUSTERS, feature_columns=cols, random_state=SEED
        )
        models[v_name] = (ev.model, list(cols))

    idx_1hz = np.arange(0, n_t, STEP_1HZ, dtype=np.intp)
    feat_parts = []
    for tid in team_ids:
        f_obj = build_team_state_features(
            tr,
            shapes[tid],
            kin,
            quality_flags=None,
            play_state=None,
            team_id=tid,
            orient_attack_direction=True,
            exclude_implausible_player_speed=False,
            fixed_frame_indices=idx_1hz,
        )
        tbl = f_obj.table.copy()
        tbl["n_observed"] = shapes[tid].n_observed[idx_1hz].astype(float)
        tbl["missing_count"] = np.maximum(0.0, 10.0 - tbl["n_observed"])
        feat_parts.append(tbl)
    cv_df_1hz = pd.concat(feat_parts, ignore_index=True)

    zeroshot_summary: dict[str, dict[str, object]] = {}
    dm_1hz_by_team: dict[str, dict[str, np.ndarray]] = {t: {} for t in team_ids}
    for v_name, (model, fcols) in models.items():
        mat = cv_df_1hz.loc[:, fcols].to_numpy(dtype=np.float64)
        valid = np.isfinite(mat).all(axis=1)
        sub = cv_df_1hz.loc[valid].reset_index(drop=True)
        km_l, gm_l, gm_p = model.predict(sub)
        dm = min_mahalanobis_distances(model, sub)
        ent = predictive_entropy(gm_p)
        zeroshot_summary[v_name] = {
            "n_team_frames_1hz_total": len(cv_df_1hz),
            "n_team_frames_1hz_valid": int(valid.sum()),
            "kmeans_cluster_counts": {
                str(int(k)): int((km_l == k).sum()) for k in range(K_CLUSTERS)
            },
            "gmm_cluster_counts": {str(int(k)): int((gm_l == k).sum()) for k in range(K_CLUSTERS)},
            "dm_min_mean": float(np.mean(dm)),
            "dm_min_median": float(np.median(dm)),
            "dm_min_p95": float(np.percentile(dm, 95)),
            "entropy_mean": float(np.mean(ent)),
        }
        # Store aligned 1 Hz dM_min per team for fig12
        for tid in team_ids:
            arr = np.full(len(idx_1hz), np.nan, dtype=np.float64)
            t_rows = sub["team_id"].to_numpy() == tid
            t_fids = sub.loc[t_rows, "frame_id"].to_numpy(dtype=int) // STEP_1HZ
            arr[t_fids] = dm[t_rows]
            dm_1hz_by_team[tid][v_name] = arr
        print(
            f"  [{v_name}] valid={int(valid.sum())}/{len(cv_df_1hz)} | "
            f"KM={zeroshot_summary[v_name]['kmeans_cluster_counts']} | "
            f"dM_min med={zeroshot_summary[v_name]['dm_min_median']:.2f} "
            f"(p95={zeroshot_summary[v_name]['dm_min_p95']:.2f}), H={np.mean(ent):.3f}"
        )

    # 3. Imputation audit: (A) raw un-stitched clip vs (B) controlled 4.0 s real dropout on trk_16
    print("\nTraining Phase 15 pure-NumPy MLP (zero CV data) for controlled imputation test...")
    mlp = _train_phase15_mlp()

    # (A) Raw clip — measure internal vs trailing fills explicitly (exposes ID-fragmentation trap!)
    raw_cv = constant_velocity_extrapolation(tr, max_gap_s=1.5)
    raw_tm = apply_temporal_model_imputation(
        tr, mlp, min_gap_s=1.5, max_gap_s=15.0, base_result=raw_cv
    )
    out_slots = np.concatenate(
        [tr.team_slot_indices("team_white"), tr.team_slot_indices("team_lime")]
    )
    is_internal = np.zeros(obs.shape, dtype=bool)
    is_trailing = np.zeros(obs.shape, dtype=bool)
    for s in out_slots:
        idx = np.flatnonzero(obs[:, s])
        if idx.size == 0:
            continue
        is_internal[idx[0] : idx[-1] + 1, s] = ~obs[idx[0] : idx[-1] + 1, s]
        if idx[-1] < n_t - 1:
            is_trailing[idx[-1] + 1 :, s] = True

    src_cv = raw_cv.player_estimate_source[:, out_slots]
    src_tm = raw_tm.imputation.player_estimate_source[:, out_slots]
    raw_imp_audit = {
        "warning": (
            "Un-stitched ByteTrack IDs produce 62 trailing tracklet ends and 0 internal >1.5 s gaps; "
            "unguarded forward extrapolation hallucinates dead tracklet IDs."
        ),
        "const_vel_extrapolated_total": int((src_cv == EstimateSource.EXTRAPOLATED).sum()),
        "const_vel_on_internal_gaps": int(
            ((src_cv == EstimateSource.EXTRAPOLATED) & is_internal[:, out_slots]).sum()
        ),
        "const_vel_on_trailing_dead_ids": int(
            ((src_cv == EstimateSource.EXTRAPOLATED) & is_trailing[:, out_slots]).sum()
        ),
        "mlp_model_estimated_total": int((src_tm == EstimateSource.MODEL_ESTIMATED).sum()),
        "mlp_on_internal_gaps": int(
            ((src_tm == EstimateSource.MODEL_ESTIMATED) & is_internal[:, out_slots]).sum()
        ),
        "mlp_on_trailing_dead_ids": int(
            ((src_tm == EstimateSource.MODEL_ESTIMATED) & is_trailing[:, out_slots]).sum()
        ),
    }
    print(
        f"  Raw un-stitched audit: CV filled {raw_imp_audit['const_vel_extrapolated_total']} "
        f"(internal={raw_imp_audit['const_vel_on_internal_gaps']}, "
        f"trailing_dead={raw_imp_audit['const_vel_on_trailing_dead_ids']}) | "
        f"MLP filled {raw_imp_audit['mlp_model_estimated_total']} "
        f"(internal={raw_imp_audit['mlp_on_internal_gaps']}, "
        f"trailing_dead={raw_imp_audit['mlp_on_trailing_dead_ids']})"
    )

    # (B) Controlled 4.0 s real dropout on longest continuous tracklet `trk_16` (frames 300..399)
    slot_idx = next(p.slot_index for p in tr.players if p.player_id == MASK_SLOT_ID)
    gt_xy = tr.player_xy[:, slot_idx, :].astype(np.float64)
    xy_masked = tr.player_xy.astype(np.float64, copy=True)
    xy_masked[MASK_START:MASK_END, slot_idx, :] = np.nan
    tr_masked = TrackingData(
        player_xy=xy_masked,
        player_obs_status=classify_coord_pairs(xy_masked),
        player_part_status=tr.player_part_status.copy(),
        ball_xy=tr.ball_xy.copy(),
        ball_obs_status=tr.ball_obs_status.copy(),
        frame_ids=tr.frame_ids.copy(),
        timestamps_s=tr.timestamps_s.copy(),
        periods=tr.periods.copy(),
        frame_flags=tr.frame_flags.copy(),
        coordinate_spec=tr.coordinate_spec,
        metadata=tr.metadata,
        teams=tr.teams,
        players=tr.players,
        events=None,
    )
    cv_m = constant_velocity_extrapolation(tr_masked, max_gap_s=1.5)
    tm_m = apply_temporal_model_imputation(
        tr_masked, mlp, min_gap_s=1.5, max_gap_s=15.0, base_result=cv_m
    )
    src_slot = tm_m.imputation.player_estimate_source[MASK_START:MASK_END, slot_idx]
    ext_m = src_slot == EstimateSource.EXTRAPOLATED
    mod_m = src_slot == EstimateSource.MODEL_ESTIMATED
    e_ext = np.hypot(
        tm_m.imputation.player_xy[MASK_START:MASK_END, slot_idx, 0][ext_m]
        - gt_xy[MASK_START:MASK_END, 0][ext_m],
        tm_m.imputation.player_xy[MASK_START:MASK_END, slot_idx, 1][ext_m]
        - gt_xy[MASK_START:MASK_END, 1][ext_m],
    )
    e_mod = np.hypot(
        tm_m.imputation.player_xy[MASK_START:MASK_END, slot_idx, 0][mod_m]
        - gt_xy[MASK_START:MASK_END, 0][mod_m],
        tm_m.imputation.player_xy[MASK_START:MASK_END, slot_idx, 1][mod_m]
        - gt_xy[MASK_START:MASK_END, 1][mod_m],
    )
    sig_mod = tm_m.uncertainty_sigma_m[MASK_START:MASK_END, slot_idx][mod_m]
    controlled_test = {
        "track_id": MASK_SLOT_ID,
        "mask_frames": [MASK_START, MASK_END],
        "mask_time_s": [round(float(ts[MASK_START]), 2), round(float(ts[MASK_END - 1]), 2)],
        "n_extrapolated_le_1p5s": int(ext_m.sum()),
        "n_model_estimated_gt_1p5s": int(mod_m.sum()),
        "const_vel_rmse_le_1p5s_m": float(np.sqrt(np.mean(e_ext**2))) if e_ext.size else None,
        "mlp_rmse_gt_1p5s_m": float(np.sqrt(np.mean(e_mod**2))) if e_mod.size else None,
        "mlp_mean_sigma_cal_m": float(np.mean(sig_mod)) if sig_mod.size else None,
        "zero_anchor_rmse_gt_1p5s_m": float(
            np.sqrt(
                np.mean(
                    (gt_xy[MASK_START:MASK_END, 0][mod_m] - gt_xy[MASK_START - 1, 0]) ** 2
                    + (gt_xy[MASK_START:MASK_END, 1][mod_m] - gt_xy[MASK_START - 1, 1]) ** 2
                )
            )
        )
        if mod_m.any()
        else None,
        "trajectory_xy": {
            "t_s": [round(float(v), 3) for v in ts[MASK_START - 25 : MASK_END + 25]],
            "gt_x": [round(float(v), 3) for v in gt_xy[MASK_START - 25 : MASK_END + 25, 0]],
            "gt_y": [round(float(v), 3) for v in gt_xy[MASK_START - 25 : MASK_END + 25, 1]],
            "imp_x": [
                round(float(v), 3) if np.isfinite(v) else None
                for v in tm_m.imputation.player_xy[MASK_START - 25 : MASK_END + 25, slot_idx, 0]
            ],
            "imp_y": [
                round(float(v), 3) if np.isfinite(v) else None
                for v in tm_m.imputation.player_xy[MASK_START - 25 : MASK_END + 25, slot_idx, 1]
            ],
            "source": [
                int(v)
                for v in tm_m.imputation.player_estimate_source[
                    MASK_START - 25 : MASK_END + 25, slot_idx
                ]
            ],
        },
    }
    print(
        f"  Controlled 4.0 s mask on {MASK_SLOT_ID} (12–16 s): "
        f"CV(≤1.5s) RMSE={controlled_test['const_vel_rmse_le_1p5s_m']:.2f}m ({int(ext_m.sum())} fr) | "
        f"MLP(>1.5s) RMSE={controlled_test['mlp_rmse_gt_1p5s_m']:.2f}m vs "
        f"zero={controlled_test['zero_anchor_rmse_gt_1p5s_m']:.2f}m "
        f"(σ_cal={controlled_test['mlp_mean_sigma_cal_m']:.2f}m, {int(mod_m.sum())} fr)"
    )

    # 4. Combined per-frame quality & uncertainty summary (BroadcastCVExtras -> timeseries)
    flag_counts = {
        fl.name: int(np.sum((ex.homography_flags & np.uint16(fl)) != 0))
        for fl in HomographyQualityFlag
        if fl != HomographyQualityFlag.NONE
    }
    timeseries_25hz = {
        "t_s": [round(float(v), 3) for v in ts],
        "n_team_white": team_counts["team_white"].tolist(),
        "n_team_lime": team_counts["team_lime"].tolist(),
        "n_unknown": team_counts["unknown"].tolist(),
        "reproj_error_m": [
            round(float(v), 5) if np.isfinite(v) else None for v in ex.reproj_error_m
        ],
        "reproj_error_px": [
            round(float(v), 3) if np.isfinite(v) else None for v in ex.reproj_error_px
        ],
        "homography_inliers": ex.homography_inliers.tolist(),
        "team_unresolved_flag": [
            bool(f & int(HomographyQualityFlag.TEAM_UNRESOLVED)) for f in ex.homography_flags
        ],
        "ball_unresolved_flag": [
            bool(f & int(HomographyQualityFlag.BALL_UNRESOLVED)) for f in ex.homography_flags
        ],
        "team_white_centroid_x": [
            round(float(v), 3) if np.isfinite(v) else None
            for v in shapes["team_white"].centroid[:, 0]
        ],
        "team_lime_centroid_x": [
            round(float(v), 3) if np.isfinite(v) else None
            for v in shapes["team_lime"].centroid[:, 0]
        ],
        "team_white_spread": [
            round(float(v), 3) if np.isfinite(v) else None for v in shapes["team_white"].spread
        ],
        "team_lime_spread": [
            round(float(v), 3) if np.isfinite(v) else None for v in shapes["team_lime"].spread
        ],
    }
    timeseries_1hz = {
        "t_s": [round(float(v), 3) for v in ts[idx_1hz]],
        "team_white_dm_full": [
            round(float(v), 3) if np.isfinite(v) else None
            for v in dm_1hz_by_team["team_white"]["full_raw"]
        ],
        "team_lime_dm_full": [
            round(float(v), 3) if np.isfinite(v) else None
            for v in dm_1hz_by_team["team_lime"]["full_raw"]
        ],
        "team_white_dm_shape": [
            round(float(v), 3) if np.isfinite(v) else None
            for v in dm_1hz_by_team["team_white"]["shape_only"]
        ],
        "team_lime_dm_shape": [
            round(float(v), 3) if np.isfinite(v) else None
            for v in dm_1hz_by_team["team_lime"]["shape_only"]
        ],
    }

    runtime_s = time.perf_counter() - t0
    payload = {
        "metadata": {
            "experiment": "phase16c_broadcast_cv_end_to_end_downstream",
            "environment": platform.platform(),
            "clip_json": str(CV_JSON.relative_to(ROOT)),
            "pitch_dims_m": [105.0, 68.0],
            "pitch_dimensions_source": tr.coordinate_spec.pitch_dimensions_source,
            "attacking_direction_assumption": "team_white=+x, team_lime=-x (visual clip-level, inferred_gk)",
            "seed": SEED,
            "runtime_s": round(runtime_s, 2),
        },
        "spatial_metrics_summary": spatial_summary,
        "zeroshot_metrica_k4_transfer": zeroshot_summary,
        "raw_unstitched_imputation_audit": raw_imp_audit,
        "controlled_4s_dropout_test": controlled_test,
        "homography_quality_summary": {
            "reproj_error_m_median_frames_1_749": float(np.nanmedian(ex.reproj_error_m[1:])),
            "reproj_error_m_p95_frames_1_749": float(np.nanpercentile(ex.reproj_error_m[1:], 95)),
            "reproj_error_m_frame0_anchor": float(ex.reproj_error_m[0]),
            "homography_inliers_min_med_max": [
                int(ex.homography_inliers[1:].min()),
                int(np.median(ex.homography_inliers[1:])),
                int(ex.homography_inliers[1:].max()),
            ],
            "flag_counts": flag_counts,
        },
        "timeseries_25hz": timeseries_25hz,
        "timeseries_1hz": timeseries_1hz,
    }
    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {OUTPUT_JSON.relative_to(ROOT)} in {runtime_s:.1f} s")


if __name__ == "__main__":
    main()
