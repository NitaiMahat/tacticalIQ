"""Phase 5.5: Temporal smoothing baseline & leakage-free composite uncertainty score (G1+G2 -> G3)."""

from __future__ import annotations

import json
import platform
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from tactiq.coordinates import identify_coordinate_system, transform_tracking_coordinates
from tactiq.discovery import evaluate_cross_match, min_mahalanobis_distances, predictive_entropy
from tactiq.experiments import DegradationCondition, apply_degradation
from tactiq.experiments.masking_benchmark import (
    _extract_features_at_indices,
    _extract_neighborhood_tracking,
)
from tactiq.features import FEATURE_COLUMNS, build_match_team_state_features
from tactiq.loading import load_metrica_epts_match, load_metrica_match
from tactiq.metrics import compute_kinematics, compute_team_shape
from tactiq.quality import compute_quality_flags, estimate_play_state

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_JSON = ROOT / "reports/phase5_5_results.json"
SHAPE_ONLY_COLUMNS: tuple[str, ...] = tuple(c for c in FEATURE_COLUMNS if c != "mean_team_speed")
K_CLUSTERS = 4
TRAIN_DEG_SEED = 101
TEST_SEED = 42
STEP = 25
MIN_PLAYERS_EVAL = 3
MAX_GAP_S = 2.0  # break temporal smoothing across stoppages longer than 2 s


def _prepare_game(game_num: int):
    gdir = ROOT / f"data/raw/metrica/game_{game_num}"
    mid = f"metrica_game_{game_num}"
    if game_num in (1, 2):
        match = load_metrica_match(gdir, match_id=mid, verify_checksums=True)
    else:
        match = load_metrica_epts_match(gdir, match_id=mid, verify_checksums=True)
    shapes = {t.team_id: compute_team_shape(match, t.team_id) for t in match.teams}
    kin = compute_kinematics(match)
    flags = compute_quality_flags(match, kin)
    ps = estimate_play_state(match, pre_kickoff_mask=flags.pre_kickoff_window)
    df = build_match_team_state_features(match, shapes, kin, flags, ps, step=STEP)
    return match, df


def _contiguous_segments(df: pd.DataFrame, max_gap_s: float = MAX_GAP_S) -> list[np.ndarray]:
    """Return index arrays (into df) of contiguous same-match/team/period sequences."""
    segments: list[np.ndarray] = []
    if len(df) == 0:
        return segments
    group_cols = ["match_id", "team_id", "period"]
    for _, grp in df.groupby(group_cols, sort=False):
        ord_grp = grp.sort_values("timestamp_s")
        idxs = ord_grp.index.to_numpy(dtype=np.intp)
        ts = ord_grp["timestamp_s"].to_numpy(dtype=np.float64)
        start = 0
        for i in range(1, len(idxs)):
            if ts[i] - ts[i - 1] > max_gap_s:
                segments.append(idxs[start:i])
                start = i
        segments.append(idxs[start:])
    return segments


def _estimate_markov(
    df: pd.DataFrame,
    labels: np.ndarray,
    k: int,
    alpha: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate Laplace-smoothed initial probs pi [K] and transition matrix T [K, K]."""
    init_counts = np.full(k, alpha, dtype=np.float64)
    trans_counts = np.full((k, k), alpha, dtype=np.float64)
    for seg in _contiguous_segments(df):
        if len(seg) == 0:
            continue
        init_counts[int(labels[seg[0]])] += 1.0
        for a, b in zip(labels[seg[:-1]], labels[seg[1:]], strict=True):
            trans_counts[int(a), int(b)] += 1.0
    pi = init_counts / init_counts.sum()
    trans = trans_counts / trans_counts.sum(axis=1, keepdims=True)
    return pi, trans


def _viterbi_decode_segments(
    df: pd.DataFrame,
    probs: np.ndarray,
    pi: np.ndarray,
    trans: np.ndarray,
) -> np.ndarray:
    """Log-space Viterbi decoding over bounded GMM posteriors per contiguous segment."""
    k = trans.shape[0]
    log_pi = np.log(np.clip(pi, 1e-15, 1.0))
    log_trans = np.log(np.clip(trans, 1e-15, 1.0))
    log_emit = np.log(np.clip(probs, 1e-15, 1.0))
    decoded = np.empty(len(df), dtype=np.int64)

    for seg in _contiguous_segments(df):
        n = len(seg)
        if n == 0:
            continue
        dp = np.empty((n, k), dtype=np.float64)
        back = np.zeros((n, k), dtype=np.int64)
        dp[0] = log_pi + log_emit[seg[0]]
        for t in range(1, n):
            scores = dp[t - 1, :, None] + log_trans
            back[t] = np.argmax(scores, axis=0)
            dp[t] = scores[back[t], np.arange(k)] + log_emit[seg[t]]
        path = np.empty(n, dtype=np.int64)
        path[-1] = int(np.argmax(dp[-1]))
        for t in range(n - 2, -1, -1):
            path[t] = back[t + 1, path[t + 1]]
        decoded[seg] = path
    return decoded


def _majority_vote_segments(df: pd.DataFrame, labels: np.ndarray, window: int) -> np.ndarray:
    """Centered sliding-window majority vote strictly inside contiguous segments."""
    half = window // 2
    out = np.empty(len(df), dtype=np.int64)
    for seg in _contiguous_segments(df):
        n = len(seg)
        seg_labels = labels[seg]
        for i in range(n):
            lo = max(0, i - half)
            hi = min(n, i + half + 1)
            counts = Counter(int(v) for v in seg_labels[lo:hi])
            max_cnt = max(counts.values())
            raw_lbl = int(seg_labels[i])
            if counts[raw_lbl] == max_cnt:
                out[seg[i]] = raw_lbl
            else:
                out[seg[i]] = min(c for c, cnt in counts.items() if cnt == max_cnt)
    return out


def _flicker_per_minute(df: pd.DataFrame, labels: np.ndarray) -> float:
    """Average regime transitions per minute across contiguous 1 Hz segments."""
    total_transitions = 0
    total_minutes = 0.0
    for seg in _contiguous_segments(df):
        if len(seg) < 2:
            continue
        seg_labels = labels[seg]
        ts = df["timestamp_s"].to_numpy(dtype=np.float64)[seg]
        total_transitions += int(np.sum(seg_labels[1:] != seg_labels[:-1]))
        total_minutes += float(ts[-1] - ts[0]) / 60.0
    return (total_transitions / total_minutes) if total_minutes > 0 else float("nan")


def _extract_compact_metric(match, df: pd.DataFrame):
    ref_indices_by_team: dict[str, np.ndarray] = {}
    all_needed: list[np.ndarray] = []
    for team in match.teams:
        t_rows = df[df["team_id"] == team.team_id]
        if len(t_rows) == 0:
            continue
        orig_idx = np.asarray(
            [match.frame_index(int(fid)) for fid in t_rows["frame_id"].to_numpy()],
            dtype=np.intp,
        )
        ref_indices_by_team[team.team_id] = orig_idx
        all_needed.append(orig_idx)
    union_ref = np.unique(np.concatenate(all_needed))
    compact_base, _ = _extract_neighborhood_tracking(match, union_ref, radius=1)
    compact_idx_by_team = {
        tid: np.asarray(
            [compact_base.frame_index(int(match.frame_ids[i])) for i in idxs],
            dtype=np.intp,
        )
        for tid, idxs in ref_indices_by_team.items()
    }
    compact_metric = (
        compact_base
        if identify_coordinate_system(compact_base.coordinate_spec) == "metric_center"
        else transform_tracking_coordinates(compact_base, "metric_center", dtype=np.float64)
    )
    return compact_metric, compact_idx_by_team


def _collect_signal_matrix(
    model,
    compact_metric,
    compact_idx_by_team,
    ref_table: pd.DataFrame,
    ref_gm: np.ndarray,
    conditions: list[DegradationCondition],
    *,
    seed: int,
) -> list[dict[str, object]]:
    feature_cols = list(model.feature_columns)
    ref_mat = ref_table.loc[:, feature_cols].to_numpy(dtype=np.float64)
    out = []
    for cond in conditions:
        degraded, emp_drop = apply_degradation(
            compact_metric, cond, seed=seed, exclude_inferred_gk=True
        )
        deg_table, deg_n_obs = _extract_features_at_indices(
            degraded,
            compact_idx_by_team,
            min_players=MIN_PLAYERS_EVAL,
            exclude_inferred_gk=True,
            orient_attack_direction=True,
        )
        deg_mat = deg_table.loc[:, feature_cols].to_numpy(dtype=np.float64)
        valid = np.isfinite(deg_mat).all(axis=1) & np.isfinite(ref_mat).all(axis=1)
        deg_valid_df = deg_table.loc[valid].reset_index(drop=True)
        _, deg_gm, deg_probs = model.predict(deg_valid_df)
        is_err = (deg_gm != ref_gm[valid]).astype(np.int8)
        h_vals = predictive_entropy(deg_probs)
        dm_vals = min_mahalanobis_distances(model, deg_valid_df)
        miss_vals = np.maximum(0.0, 10.0 - deg_n_obs[valid])
        signals = np.column_stack([h_vals, dm_vals, miss_vals])
        out.append(
            {
                "condition": cond.name,
                "empirical_dropout_pct": emp_drop,
                "deg_valid_df": deg_valid_df,
                "deg_probs": deg_probs,
                "deg_gm": deg_gm,
                "valid_mask": valid,
                "is_error": is_err,
                "signals": signals,
            }
        )
    return out


def _safe_auroc(y: np.ndarray, s: np.ndarray) -> float:
    return float(roc_auc_score(y, s)) if len(np.unique(y)) >= 2 else float("nan")


def main() -> None:
    t0 = time.perf_counter()
    print("Loading Metrica Games 1, 2 (CSV) and 3 (FIFA EPTS) with SHA-256 verification...")
    m1, df1 = _prepare_game(1)
    m2, df2 = _prepare_game(2)
    m3, df3 = _prepare_game(3)

    cm1, ci1 = _extract_compact_metric(m1, df1)
    cm2, ci2 = _extract_compact_metric(m2, df2)
    cm3, ci3 = _extract_compact_metric(m3, df3)

    temporal_conds = [
        DegradationCondition("rand_20", "random_dropout", dropout_prob=0.20),
        DegradationCondition("edge_18m", "touchline_dropout", y_threshold_m=18.0),
    ]
    composite_conds = [
        DegradationCondition("rand_20", "random_dropout", dropout_prob=0.20),
        DegradationCondition("edge_18m", "touchline_dropout", y_threshold_m=18.0),
        DegradationCondition("noise_0.5m", "gaussian_noise", noise_sigma_m=0.5),
        DegradationCondition("noise_2.0m", "gaussian_noise", noise_sigma_m=2.0),
    ]

    variants = [("full_raw", FEATURE_COLUMNS), ("shape_only", SHAPE_ONLY_COLUMNS)]
    temporal_out: dict[str, list[dict[str, object]]] = {}
    composite_out: dict[str, dict[str, object]] = {}

    for v_name, cols in variants:
        print(f"\n=== VARIANT: {v_name} (k={K_CLUSTERS}) ===")
        train_df = pd.concat([df1, df2], ignore_index=True)
        ev = evaluate_cross_match(
            train_df, df3, k=K_CLUSTERS, feature_columns=cols, random_state=TEST_SEED
        )
        model = ev.model

        # Estimate Markov transition matrix strictly on G1+G2 training sequence
        _, tr_gm, _ = model.predict(train_df)
        pi, trans = _estimate_markov(train_df, tr_gm, k=K_CLUSTERS, alpha=1.0)

        # Clean G3 reference tables & predictions
        ref3_tbl, _ = _extract_features_at_indices(
            cm3,
            ci3,
            min_players=MIN_PLAYERS_EVAL,
            exclude_inferred_gk=True,
            orient_attack_direction=True,
        )
        _, ref3_gm, ref3_probs = model.predict(ref3_tbl)

        clean_decoders = {
            "raw": ref3_gm,
            "maj_5": _majority_vote_segments(ref3_tbl, ref3_gm, window=5),
            "maj_11": _majority_vote_segments(ref3_tbl, ref3_gm, window=11),
            "viterbi": _viterbi_decode_segments(ref3_tbl, ref3_probs, pi, trans),
        }
        flicker_clean = {
            name: _flicker_per_minute(ref3_tbl, lbls) for name, lbls in clean_decoders.items()
        }

        # Temporal smoothing degradation on rand_20 & edge_18m
        g3_temp_runs = _collect_signal_matrix(
            model, cm3, ci3, ref3_tbl, ref3_gm, temporal_conds, seed=TEST_SEED
        )
        v_temp_rows = []
        print("  -- Temporal smoothing (G1+G2 Markov T -> G3) --")
        for d_name in ("raw", "maj_5", "maj_11", "viterbi"):
            row: dict[str, object] = {
                "decoder": d_name,
                "clean_flicker_per_min": flicker_clean[d_name],
            }
            for run in g3_temp_runs:
                deg_df = run["deg_valid_df"]
                deg_gm = run["deg_gm"]
                deg_probs = run["deg_probs"]
                valid = run["valid_mask"]
                if d_name == "raw":
                    pred_d = deg_gm
                elif d_name == "maj_5":
                    pred_d = _majority_vote_segments(deg_df, deg_gm, window=5)
                elif d_name == "maj_11":
                    pred_d = _majority_vote_segments(deg_df, deg_gm, window=11)
                else:
                    pred_d = _viterbi_decode_segments(deg_df, deg_probs, pi, trans)
                ref_d = clean_decoders[d_name][valid]
                row[f"{run['condition']}_ari"] = float(adjusted_rand_score(ref_d, pred_d))
                row[f"{run['condition']}_agree_pct"] = float(np.mean(ref_d == pred_d) * 100.0)
                row[f"{run['condition']}_flicker_per_min"] = _flicker_per_minute(deg_df, pred_d)
            v_temp_rows.append(row)
            print(
                f"    {d_name:<8} clean_flick={row['clean_flicker_per_min']:5.2f}/min | "
                f"rand_20 ARI={row['rand_20_ari']:.3f} ({row['rand_20_agree_pct']:.1f}%) | "
                f"edge_18m ARI={row['edge_18m_ari']:.3f} ({row['edge_18m_agree_pct']:.1f}%)"
            )
        temporal_out[v_name] = v_temp_rows

        # Composite uncertainty score fitted strictly on G1+G2 self-degraded splits (seed=101)
        ref1_tbl, _ = _extract_features_at_indices(
            cm1,
            ci1,
            min_players=MIN_PLAYERS_EVAL,
            exclude_inferred_gk=True,
            orient_attack_direction=True,
        )
        ref2_tbl, _ = _extract_features_at_indices(
            cm2,
            ci2,
            min_players=MIN_PLAYERS_EVAL,
            exclude_inferred_gk=True,
            orient_attack_direction=True,
        )
        _, ref1_gm, _ = model.predict(ref1_tbl)
        _, ref2_gm, _ = model.predict(ref2_tbl)

        tr_runs = _collect_signal_matrix(
            model, cm1, ci1, ref1_tbl, ref1_gm, composite_conds, seed=TRAIN_DEG_SEED
        ) + _collect_signal_matrix(
            model, cm2, ci2, ref2_tbl, ref2_gm, composite_conds, seed=TRAIN_DEG_SEED + 1
        )
        x_sig_tr = np.vstack([r["signals"] for r in tr_runs])
        y_err_tr = np.concatenate([r["is_error"] for r in tr_runs])

        sig_scaler = StandardScaler().fit(x_sig_tr)
        x_sig_tr_s = sig_scaler.transform(x_sig_tr)
        clf = LogisticRegression(class_weight="balanced", random_state=TEST_SEED).fit(
            x_sig_tr_s, y_err_tr
        )
        # Empirical CDF reference sorted columns strictly from G1+G2 self-degraded signals
        cdf_refs = [np.sort(x_sig_tr[:, j]) for j in range(3)]
        coef = clf.coef_[0].tolist()
        print(
            f"  -- Composite uncertainty (fit G1+G2 self-degraded n={len(y_err_tr):,}, "
            f"err={y_err_tr.mean() * 100:.1f}%) --"
        )
        print(f"    LogReg coef [H, dM_min, miss]: {[round(c, 3) for c in coef]}")

        g3_comp_runs = _collect_signal_matrix(
            model, cm3, ci3, ref3_tbl, ref3_gm, composite_conds, seed=TEST_SEED
        )
        comp_rows = []
        for run in g3_comp_runs:
            x_te = run["signals"]
            y_te = run["is_error"]
            lr_score = clf.predict_proba(sig_scaler.transform(x_te))[:, 1]
            rank_score = np.mean(
                [
                    np.searchsorted(cdf_refs[j], x_te[:, j], side="right") / len(cdf_refs[j])
                    for j in range(3)
                ],
                axis=0,
            )
            crow = {
                "condition": run["condition"],
                "n_eval": len(y_te),
                "error_rate_pct": float(y_te.mean() * 100.0),
                "auroc_H": _safe_auroc(y_te, x_te[:, 0]),
                "auroc_dM_min": _safe_auroc(y_te, x_te[:, 1]),
                "auroc_miss": _safe_auroc(y_te, x_te[:, 2]),
                "auroc_rank_avg": _safe_auroc(y_te, rank_score),
                "auroc_logreg": _safe_auroc(y_te, lr_score),
            }
            comp_rows.append(crow)
            print(
                f"    {crow['condition']:<11} err={crow['error_rate_pct']:5.1f}% | "
                f"H={crow['auroc_H']:.3f} dM={crow['auroc_dM_min']:.3f} miss={crow['auroc_miss']:.3f} | "
                f"rank={crow['auroc_rank_avg']:.3f} logreg={crow['auroc_logreg']:.3f}"
            )
        composite_out[v_name] = {
            "train_n": len(y_err_tr),
            "train_error_rate_pct": float(y_err_tr.mean() * 100.0),
            "logreg_coef_H_dM_miss": coef,
            "logreg_intercept": float(clf.intercept_[0]),
            "results": comp_rows,
        }

    runtime_s = time.perf_counter() - t0
    payload = {
        "metadata": {
            "experiment": "phase5_5_temporal_smoothing_and_composite_uncertainty",
            "environment": platform.platform(),
            "k_clusters": K_CLUSTERS,
            "step": STEP,
            "max_gap_s": MAX_GAP_S,
            "train_deg_seed": TRAIN_DEG_SEED,
            "test_seed": TEST_SEED,
            "min_players_eval": MIN_PLAYERS_EVAL,
            "viterbi_emission": "log(GMM posterior P(c|x_t)) with Laplace-smoothed Markov T fit on G1+G2",
            "composite_training": "StandardScaler + LogisticRegression(class_weight='balanced') and G1+G2 empirical rank average fit strictly on self-degraded G1+G2",
            "runtime_s": round(runtime_s, 2),
        },
        "temporal_smoothing": temporal_out,
        "composite_uncertainty": composite_out,
    }
    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {OUTPUT_JSON.relative_to(ROOT)} in {runtime_s:.1f} s")


if __name__ == "__main__":
    main()
