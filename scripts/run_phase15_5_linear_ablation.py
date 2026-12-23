"""Phase 15.5: Zero-parameter analytical ablation (`linear_damped + Δc_{0,t}`) vs. Phase 15 MLP.

Decomposes how much of Phase 15's > 1.5 s recovery comes from:
  1. Simple collective translation via paired common-observed teammates (`Δc_{0,t}`).
  2. Damped pre-gap constant velocity (`τ(1 - exp(-h/τ)) * v_0`, `τ = 2.5 s`).
  3. Learned nonlinear heteroscedastic interactions (Phase 15 `MaskedTemporalMLP`).

Reuses the exact Phase 15 14/3/3 SkillCorner match split (seed=42), `FEATURE_NAMES`,
and Metrica Game 3 EPTS continuous 25 Hz replay (`edge_18m` + contiguous `camera_polygon`).
Reads `reports/phase15_temporal_eval.json` without modifying it.
"""

from __future__ import annotations

import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from scripts.run_phase15_temporal_eval import (
    CV_MAX_GAP_S,
    CV_VEL_BASE_GAP_S,
    K_CLUSTERS,
    METRICA_STEP,
    MODEL_MAX_GAP_S,
    MODEL_MIN_GAP_S,
    SAMPLES_PER_VAL_MATCH,
    SC_ROOT,
    SC_STEP,
    SEED,
    SHAPE_ONLY_COLUMNS,
    _aggregate_sc_test_matches,
    _align_phases_mask,
    _apply_contiguous_camera_polygon,
    _build_extrapolated_reference,
    _compute_calibration_metrics,
    _evaluate_suite_on_match,
    _prepare_metrica,
)
from tactiq.coordinates import transform_tracking_coordinates
from tactiq.discovery import evaluate_cross_match
from tactiq.experiments import DegradationCondition, apply_degradation
from tactiq.features import FEATURE_COLUMNS
from tactiq.imputation import (
    apply_temporal_model_imputation,
    build_masked_training_samples,
    constant_velocity_extrapolation,
)
from tactiq.loading import load_skillcorner_match
from tactiq.roles import fit_role_template
from tactiq.tracking import ObservationStatus

ROOT = Path(__file__).resolve().parents[1]
PHASE15_JSON = ROOT / "reports/phase15_temporal_eval.json"
OUTPUT_JSON = ROOT / "reports/phase15_5_linear_ablation.json"

# Exact feature indices in src/tactiq/imputation/temporal_model.py FEATURE_NAMES
_IDX_H_SCALED = 0  # h / 10.0
_IDX_VX0_DAMP = 7  # (vx0 * h_damp) / 10.0
_IDX_VY0_DAMP = 8  # (vy0 * h_damp) / 10.0
_IDX_DCX_COMMON = 19  # dcx_common / 10.0
_IDX_DCY_COMMON = 20  # dcy_common / 10.0


class LinearDampedDeltaCModel:
    """Zero-parameter analytical displacement baseline with val-calibrated sqrt(h) sigma.

    Predicts:
        mu_dxy = damped_vel_disp + delta_c_common
               = τ (1 - exp(-h / τ)) v_0 + Δc_{0,t}^{common}   (τ = 2.5 s)
    Uncertainty:
        sigma_axis(h) = (c_val / sqrt(2)) * sqrt(h)   (c_val fit on val split only)
    """

    def __init__(self, *, use_damped_vel: bool = True, use_delta_c: bool = True) -> None:
        self.use_damped_vel = use_damped_vel
        self.use_delta_c = use_delta_c
        self.c_val_eucl_per_sqrt_s = 1.0
        self.calibration_scale = 1.0

    def _raw_mu(self, X: np.ndarray) -> np.ndarray:
        mu = np.zeros((X.shape[0], 2), dtype=np.float64)
        if self.use_damped_vel:
            mu += X[:, [_IDX_VX0_DAMP, _IDX_VY0_DAMP]] * 10.0
        if self.use_delta_c:
            mu += X[:, [_IDX_DCX_COMMON, _IDX_DCY_COMMON]] * 10.0
        return mu

    def calibrate(self, X_val: np.ndarray, y_val: np.ndarray) -> float:
        """Fit single scalar `c_val` strictly on validation split so RMS(z) == 1.0."""
        h_val = np.maximum(X_val[:, _IDX_H_SCALED] * 10.0, 1e-3)
        err_sq = np.sum((self._raw_mu(X_val) - y_val) ** 2, axis=1)
        # E[||e||^2 / h] = c_val^2
        self.c_val_eucl_per_sqrt_s = float(np.sqrt(np.mean(err_sq / h_val)))
        self.calibration_scale = self.c_val_eucl_per_sqrt_s
        return self.c_val_eucl_per_sqrt_s

    def predict(self, X: np.ndarray, *, calibrated: bool = True) -> tuple[np.ndarray, np.ndarray]:
        if X.shape[0] == 0:
            return np.empty((0, 2), dtype=np.float64), np.empty((0, 2), dtype=np.float64)
        mu = self._raw_mu(X)
        h = np.maximum(X[:, _IDX_H_SCALED] * 10.0, 1e-3)
        scale = self.c_val_eucl_per_sqrt_s if calibrated else 1.0
        sig_axis = (scale / np.sqrt(2.0)) * np.sqrt(h)
        sig = np.column_stack([sig_axis, sig_axis])
        return mu, sig


def _decomp_stats(name: str, mu: np.ndarray, y: np.ndarray, h: np.ndarray) -> dict[str, object]:
    e = np.hypot(mu[:, 0] - y[:, 0], mu[:, 1] - y[:, 1])
    out: dict[str, object] = {
        "name": name,
        "overall_rmse_m": float(np.sqrt(np.mean(e * e))),
        "overall_mae_m": float(np.mean(e)),
    }
    for bname, lo, hi in (
        ("h_1.5_3.0s", 1.5, 3.0),
        ("h_3.0_6.0s", 3.0, 6.0),
        ("h_6.0_15.0s", 6.0, 15.0),
    ):
        m = (h > lo) & (h <= hi)
        out[bname] = {"rmse_m": float(np.sqrt(np.mean(e[m] ** 2)))} if m.any() else {}
    return out


def _print_comparison_row(
    label: str,
    fill_pct: float,
    m_dict: dict[str, object],
    scope: str = "gt_1p5s_frames",
) -> None:
    cf = m_dict["clustering"]["full_raw"][scope]  # type: ignore[index]
    cs = m_dict["clustering"]["shape_only"][scope]  # type: ignore[index]
    rl = m_dict["roles"][scope]  # type: ignore[index]
    asg = (
        f"{cf['auc_sigma_plus_miss']:.3f}" if cf.get("auc_sigma_plus_miss") is not None else "  n/a"
    )
    print(
        f"  {label:<22} {fill_pct:5.1f} | "
        f"{cf['kmeans_ari']:.3f}/{cs['kmeans_ari']:.3f} | "
        f"{cf['gmm_ari']:.3f}/{cs['gmm_ari']:.3f} | "
        f"{rl['dc_norm_mean_m']:5.2f}/{rl['dc_norm_p95_m']:5.2f} | "
        f"{rl['dy_world_bias_m']:+5.2f} | {rl['role_flip_rate_pct']:5.2f} | "
        f"{cf['auc_post']:.3f}/{cf['auc_raw']:.3f}/{asg}"
    )


def main() -> None:
    t0 = time.perf_counter()
    p15 = json.loads(PHASE15_JSON.read_text(encoding="utf-8"))
    split = p15["metadata"]["split"]
    val_ids = split["val_ids"]
    test_ids = split["test_ids"]
    assert not (set(val_ids) & set(test_ids))
    assert not (set(split["train_ids"]) & set(test_ids))
    print(f"Reusing Phase 15 split: val={val_ids}, test={test_ids}")

    # 1. Sample exact Phase 15 val & held-out test OBSERVED-only pairs
    x_va_parts, y_va_parts = [], []
    for i, mid in enumerate(val_ids):
        tr, ex = load_skillcorner_match(
            SC_ROOT / f"match_{mid}",
            mode="detected_only",
            verify_checksums=True,
            include_companion_events=False,
        )
        xi, yi, _hi = build_masked_training_samples(
            tr,
            frame_mask=ex.camera_present,
            min_gap_s=MODEL_MIN_GAP_S,
            max_gap_s=MODEL_MAX_GAP_S,
            max_samples=SAMPLES_PER_VAL_MATCH,
            seed=100 + SEED + i,
        )
        x_va_parts.append(xi)
        y_va_parts.append(yi)
    X_val = np.concatenate(x_va_parts, axis=0)
    y_val = np.concatenate(y_va_parts, axis=0)

    x_te_parts, y_te_parts, h_te_parts = [], [], []
    sc_test_loaded = []
    for i, mid in enumerate(test_ids):
        tr, ex = load_skillcorner_match(
            SC_ROOT / f"match_{mid}",
            mode="detected_only",
            verify_checksums=True,
            include_companion_events=True,
        )
        sc_test_loaded.append((mid, tr, ex))
        xi, yi, hi = build_masked_training_samples(
            tr,
            frame_mask=ex.camera_present,
            min_gap_s=MODEL_MIN_GAP_S,
            max_gap_s=MODEL_MAX_GAP_S,
            max_samples=SAMPLES_PER_VAL_MATCH,
            seed=200 + SEED + i,
        )
        x_te_parts.append(xi)
        y_te_parts.append(yi)
        h_te_parts.append(hi)
    X_test = np.concatenate(x_te_parts, axis=0)
    y_test = np.concatenate(y_te_parts, axis=0)
    h_test = np.concatenate(h_te_parts, axis=0)

    # Verify exact match with Phase 15 zero-anchor RMSE
    z_rmse = float(np.sqrt(np.mean(np.sum(y_test**2, axis=1))))
    p15_z_rmse = p15["observed_only_test_calibration"]["zero_anchor_baseline"]["overall_1.5_15s"][
        "rmse_m"
    ]
    assert abs(z_rmse - p15_z_rmse) < 1e-9, f"Mismatch zero RMSE: {z_rmse} vs {p15_z_rmse}"

    # 2. Error decomposition across analytical baselines vs Phase 15 MLP
    lin_damped_only = LinearDampedDeltaCModel(use_damped_vel=True, use_delta_c=False)
    lin_dc_only = LinearDampedDeltaCModel(use_damped_vel=False, use_delta_c=True)
    lin_model = LinearDampedDeltaCModel(use_damped_vel=True, use_delta_c=True)
    lin_damped_only.calibrate(X_val, y_val)
    lin_dc_only.calibrate(X_val, y_val)
    c_val = lin_model.calibrate(X_val, y_val)

    decomp = {
        "zero_anchor": _decomp_stats("zero_anchor", np.zeros_like(y_test), y_test, h_test),
        "damped_vel_only": _decomp_stats(
            "damped_vel_only", lin_damped_only.predict(X_test)[0], y_test, h_test
        ),
        "delta_c_only": _decomp_stats(
            "delta_c_only", lin_dc_only.predict(X_test)[0], y_test, h_test
        ),
        "linear_damped_plus_dc": _decomp_stats(
            "linear_damped_plus_dc", lin_model.predict(X_test)[0], y_test, h_test
        ),
        "phase15_mlp": {
            "name": "phase15_mlp",
            "overall_rmse_m": p15["observed_only_test_calibration"]["temporal_model_buckets"][
                "overall_1.5_15s"
            ]["rmse_m"],
            "overall_mae_m": p15["observed_only_test_calibration"]["temporal_model_buckets"][
                "overall_1.5_15s"
            ]["mae_m"],
            "h_1.5_3.0s": {
                "rmse_m": p15["observed_only_test_calibration"]["temporal_model_buckets"][
                    "h_1.5_3.0s"
                ]["rmse_m"]
            },
            "h_3.0_6.0s": {
                "rmse_m": p15["observed_only_test_calibration"]["temporal_model_buckets"][
                    "h_3.0_6.0s"
                ]["rmse_m"]
            },
            "h_6.0_15.0s": {
                "rmse_m": p15["observed_only_test_calibration"]["temporal_model_buckets"][
                    "h_6.0_15.0s"
                ]["rmse_m"]
            },
        },
    }
    mu_lin_te, sig_raw_lin_te = lin_model.predict(X_test, calibrated=False)
    calib_lin = _compute_calibration_metrics(
        mu_lin_te - y_test, sig_raw_lin_te, lin_model.calibration_scale, h_test
    )
    print("\n=== HELD-OUT OBSERVED-ONLY RMSE DECOMPOSITION (n = 12,000, 1.5–15.0 s) ===")
    for k in (
        "zero_anchor",
        "damped_vel_only",
        "delta_c_only",
        "linear_damped_plus_dc",
        "phase15_mlp",
    ):
        d = decomp[k]
        print(
            f"  {k:<22} overall={d['overall_rmse_m']:5.2f}m | "
            f"1.5-3s={d['h_1.5_3.0s']['rmse_m']:4.2f} | "
            f"3-6s={d['h_3.0_6.0s']['rmse_m']:4.2f} | "
            f"6-15s={d['h_6.0_15.0s']['rmse_m']:5.2f}"
        )
    lc = calib_lin["overall_1.5_15s"]
    print(
        f"  linear sqrt(h) sigma (c_val={c_val:.3f}): r={lc['pearson_r_sigma_err']:.3f}, "
        f"rho={lc['spearman_rho_sigma_err']:.3f}, cov68={lc['cov68_cal']:.3f}, "
        f"cov90={lc['cov90_cal']:.3f}"
    )

    # 3. Fit frozen Metrica G1+G2 models & 10-role template (identical to Phase 15)
    m1, ps1, df1 = _prepare_metrica(1)
    m2, ps2, df2 = _prepare_metrica(2)
    m3, _ps3, df3 = _prepare_metrica(3)
    m3_metric = transform_tracking_coordinates(m3, "metric_center", dtype=np.float64)
    train_df = pd.concat([df1, df2], ignore_index=True)
    models = {}
    for v_name, cols in (("full_raw", FEATURE_COLUMNS), ("shape_only", SHAPE_ONLY_COLUMNS)):
        ev = evaluate_cross_match(
            train_df, df3, k=K_CLUSTERS, feature_columns=cols, random_state=SEED
        )
        models[v_name] = (ev.model, list(cols))
    template = fit_role_template(
        [(m1, ps1), (m2, ps2)],
        n_roles=10,
        n_iters=15,
        step=METRICA_STEP,
        require_active=True,
        exclude_inferred_gk=True,
        orient_attack_direction=True,
        random_state=SEED,
    )

    # 4. Evaluate linear_damped + Δc_{0,t} on Testbed A (3 SkillCorner test matches)
    print("\nEvaluating linear_damped + Δc_{0,t} on 3 held-out SkillCorner matches...")
    sc_lin_results: list[dict[str, object]] = []
    for mid, tr_det, ex in sc_test_loaded:
        tr_ref = _build_extrapolated_reference(tr_det, ex)
        cv_res = constant_velocity_extrapolation(
            tr_det, max_gap_s=CV_MAX_GAP_S, max_vel_baseline_gap_s=CV_VEL_BASE_GAP_S
        )
        tm_res = apply_temporal_model_imputation(
            tr_det,
            lin_model,  # type: ignore[arg-type]
            min_gap_s=MODEL_MIN_GAP_S,
            max_gap_s=MODEL_MAX_GAP_S,
            base_result=cv_res,
        )
        active_ph = _align_phases_mask(tr_det, ex.phases_of_play)
        sub_idx = np.arange(0, tr_det.n_frames, SC_STEP, dtype=np.intp)
        eval_idx = sub_idx[ex.camera_present[sub_idx] & active_ph[sub_idx]]
        eval_idx_by_team = {t.team_id: eval_idx for t in tr_det.teams}
        res = _evaluate_suite_on_match(
            f"skillcorner_{mid}", tr_ref, tr_det, cv_res, tm_res, models, template, eval_idx_by_team
        )
        sc_lin_results.append(res)
        pw = res["pointwise_model_vs_ref"]
        print(
            f"  {mid}: vs_EXTRAP RMSE={pw.get('rmse_m', float('nan')):.2f}m "
            f"(r={pw.get('pearson_r_sigma_err', float('nan')):.3f})"
        )
    sc_lin_agg = _aggregate_sc_test_matches(sc_lin_results)

    # 5. Evaluate linear_damped + Δc_{0,t} on Testbed B (Metrica G3 25 Hz optical GT)
    print("\nEvaluating linear_damped + Δc_{0,t} on Metrica G3 (edge_18m + camera_polygon)...")
    sc_polys, sc_bxs = [], []
    for _mid, tr_det, ex in sc_test_loaded:
        ok = ex.camera_present & (tr_det.ball_obs_status == ObservationStatus.OBSERVED)
        idx = np.flatnonzero(ok)
        sc_polys.append(ex.camera_polygon[idx].astype(np.float64))
        sc_bxs.append(tr_det.ball_xy[idx, 0].astype(np.float64))
    poly_pool = np.concatenate(sc_polys, axis=0)
    bx_pool = np.concatenate(sc_bxs, axis=0)
    rng_offset = int(np.random.default_rng(SEED).integers(0, len(poly_pool)))

    deg_edge, _ = apply_degradation(
        m3_metric,
        DegradationCondition("edge_18m", "touchline_dropout", y_threshold_m=18.0),
        seed=SEED,
        exclude_inferred_gk=True,
    )
    deg_poly, _ = _apply_contiguous_camera_polygon(
        m3_metric, poly_pool, bx_pool, start_offset=rng_offset
    )
    ref_idx_by_team = {
        t.team_id: np.asarray(
            [m3.frame_index(int(fid)) for fid in df3[df3["team_id"] == t.team_id]["frame_id"]],
            dtype=np.intp,
        )
        for t in m3.teams
    }

    g3_lin_results: dict[str, dict[str, object]] = {}
    for reg_name, deg_tr in (("edge_18m", deg_edge), ("camera_polygon", deg_poly)):
        cv_res = constant_velocity_extrapolation(
            deg_tr, max_gap_s=CV_MAX_GAP_S, max_vel_baseline_gap_s=CV_VEL_BASE_GAP_S
        )
        tm_res = apply_temporal_model_imputation(
            deg_tr,
            lin_model,  # type: ignore[arg-type]
            min_gap_s=MODEL_MIN_GAP_S,
            max_gap_s=MODEL_MAX_GAP_S,
            base_result=cv_res,
        )
        res = _evaluate_suite_on_match(
            f"metrica_g3_{reg_name}",
            m3_metric,
            deg_tr,
            cv_res,
            tm_res,
            models,
            template,
            ref_idx_by_team,
        )
        g3_lin_results[reg_name] = res
        pw = res["pointwise_model_vs_ref"]
        print(
            f"  G3 {reg_name}: vs_GT RMSE={pw.get('rmse_m', float('nan')):.2f}m "
            f"(r={pw.get('pearson_r_sigma_err', float('nan')):.3f})"
        )
        # Verify exact match with Phase 15 unimputed/const_vel numbers
        p15_u = p15["metrica_g3_zero_shot_replay"][reg_name]["methods"]["unimputed"]
        diff_ari = abs(
            res["methods"]["unimputed"]["clustering"]["full_raw"]["gt_1p5s_frames"]["kmeans_ari"]
            - p15_u["clustering"]["full_raw"]["gt_1p5s_frames"]["kmeans_ari"]
        )
        assert diff_ari < 1e-9, f"Alignment mismatch on {reg_name}: {diff_ari}"

    # 6. Print compact side-by-side comparison tables (gt_1p5s_frames)
    hdr = (
        f"  {'method':<22} {'fill%':>5} | {'KM ARI f/s':>11} | {'GM ARI f/s':>11} | "
        f"{'||dc||/p95':>11} | {'dy_w':>5} | {'flip%':>5} | {'AUC p/r/σ (f)':>17}"
    )
    print("\n=== SIDE-BY-SIDE ABLATION (scope = gt_1p5s_frames) ===")
    p15_sc = p15["skillcorner_heldout_test"]["mean_across_3_test_matches"]
    print("\n[SkillCorner 3 held-out test matches — vs. EXTRAPOLATED ref]")
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    _print_comparison_row(
        "unimputed", p15_sc["unimputed"]["fill_total_pct_mean"], p15_sc["unimputed"]
    )
    _print_comparison_row(
        "const_vel (1.5 s)", p15_sc["const_vel"]["fill_total_pct_mean"], p15_sc["const_vel"]
    )
    _print_comparison_row(
        "linear_damped + Δc",
        sc_lin_agg["temporal_model"]["fill_total_pct_mean"],
        sc_lin_agg["temporal_model"],
    )
    _print_comparison_row(
        "const_vel + MLP", p15_sc["temporal_model"]["fill_total_pct_mean"], p15_sc["temporal_model"]
    )

    for reg_name in ("camera_polygon", "edge_18m"):
        p15_m = p15["metrica_g3_zero_shot_replay"][reg_name]["methods"]
        lin_m = g3_lin_results[reg_name]["methods"]["temporal_model"]
        print(f"\n[Metrica G3 {reg_name} — vs. optical ground truth]")
        print(hdr)
        print("  " + "-" * (len(hdr) - 2))
        _print_comparison_row("unimputed", p15_m["unimputed"]["fill_total_pct"], p15_m["unimputed"])
        _print_comparison_row(
            "const_vel (1.5 s)", p15_m["const_vel"]["fill_total_pct"], p15_m["const_vel"]
        )
        _print_comparison_row("linear_damped + Δc", lin_m["fill_total_pct"], lin_m)
        _print_comparison_row(
            "const_vel + MLP", p15_m["temporal_model"]["fill_total_pct"], p15_m["temporal_model"]
        )

    # Extra summary: share of RMSE drop & KM ARI gain captured by linear_damped + Δc
    z_r = decomp["zero_anchor"]["overall_rmse_m"]
    lin_r = decomp["linear_damped_plus_dc"]["overall_rmse_m"]
    mlp_r = decomp["phase15_mlp"]["overall_rmse_m"]
    dc_r = decomp["delta_c_only"]["overall_rmse_m"]
    dv_r = decomp["damped_vel_only"]["overall_rmse_m"]
    print("\n=== SHARE OF GAIN (OBSERVED-only RMSE vs. zero-anchor) ===")
    print(
        f"  damped_vel_only : {z_r - dv_r:+.2f} m ({(z_r - dv_r) / (z_r - mlp_r) * 100:.1f}% of MLP gain)"
    )
    print(
        f"  delta_c_only    : {z_r - dc_r:+.2f} m ({(z_r - dc_r) / (z_r - mlp_r) * 100:.1f}% of MLP gain)"
    )
    print(
        f"  linear_damped+Δc: {z_r - lin_r:+.2f} m ({(z_r - lin_r) / (z_r - mlp_r) * 100:.1f}% of MLP gain)"
    )
    print(
        f"  MLP residual    : {lin_r - mlp_r:+.2f} m ({(lin_r - mlp_r) / (z_r - mlp_r) * 100:.1f}% of MLP gain)"
    )

    # Verify Spearman correlation on linear sqrt(h) sigma
    s_cal = np.hypot(*lin_model.predict(X_test, calibrated=True)[1].T)
    e_n = np.hypot(mu_lin_te[:, 0] - y_test[:, 0], mu_lin_te[:, 1] - y_test[:, 1])
    rho_check = float(spearmanr(s_cal, e_n).statistic)
    print(
        f"  Check linear Spearman rho={rho_check:.3f} vs MLP rho={p15['observed_only_test_calibration']['temporal_model_buckets']['overall_1.5_15s']['spearman_rho_sigma_err']:.3f}"
    )

    runtime_s = time.perf_counter() - t0
    payload = {
        "metadata": {
            "experiment": "phase15_5_linear_damped_delta_c_ablation",
            "environment": platform.platform(),
            "seed": SEED,
            "tau_damp_s": 2.5,
            "c_val_eucl_per_sqrt_s": c_val,
            "split": split,
            "runtime_s": round(runtime_s, 2),
        },
        "observed_only_rmse_decomposition": decomp,
        "linear_damped_plus_dc_calibration": calib_lin,
        "skillcorner_heldout_test_linear": {
            "per_match": sc_lin_results,
            "mean_across_3_test_matches": sc_lin_agg,
        },
        "metrica_g3_zero_shot_linear": g3_lin_results,
    }
    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {OUTPUT_JSON.relative_to(ROOT)} in {runtime_s:.1f} s")


if __name__ == "__main__":
    main()
