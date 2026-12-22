"""Phase 6: Fit Hungarian role template on G1+G2, evaluate centroid bias & role flips on G3."""

from __future__ import annotations

import json
import platform
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from tactiq.experiments import DegradationCondition
from tactiq.loading import load_metrica_epts_match, load_metrica_match
from tactiq.metrics import compute_kinematics
from tactiq.quality import compute_quality_flags, estimate_play_state
from tactiq.roles import evaluate_centroid_and_role_stability, fit_role_template

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_JSON = ROOT / "reports/phase6_role_bias_results.json"
SEED = 42
STEP = 25


def _load_with_play_state(game_num: int):
    gdir = ROOT / f"data/raw/metrica/game_{game_num}"
    mid = f"metrica_game_{game_num}"
    if game_num in (1, 2):
        match = load_metrica_match(gdir, match_id=mid, verify_checksums=True)
    else:
        match = load_metrica_epts_match(gdir, match_id=mid, verify_checksums=True)
    kin = compute_kinematics(match)
    flags = compute_quality_flags(match, kin)
    ps = estimate_play_state(match, pre_kickoff_mask=flags.pre_kickoff_window)
    return match, ps


def main() -> None:
    t0 = time.perf_counter()
    print("Loading Metrica Games 1, 2 (CSV) and 3 (FIFA EPTS) with SHA-256 verification...")
    m1, ps1 = _load_with_play_state(1)
    m2, ps2 = _load_with_play_state(2)
    m3, ps3 = _load_with_play_state(3)

    print("Fitting 10-role Hungarian template strictly on G1+G2 ACTIVE_ESTIMATED frames (1 Hz)...")
    template = fit_role_template(
        [(m1, ps1), (m2, ps2)],
        n_roles=10,
        n_iters=15,
        step=STEP,
        require_active=True,
        exclude_inferred_gk=True,
        orient_attack_direction=True,
        random_state=SEED,
    )
    print(
        f"Template fitted on {template.n_train_frames:,} team-frames "
        f"({template.n_iters_run} iters, final shift={template.converged_shift_m:.4f} m)"
    )

    # Active-play 1 Hz reference frames on unseen Game 3
    sub_idx = np.arange(0, m3.n_frames, STEP, dtype=np.intp)
    active_idx = sub_idx[ps3.states[sub_idx] == 3]  # PlayState.ACTIVE_ESTIMATED
    ref_indices_by_team = {t.team_id: active_idx for t in m3.teams}

    conditions = [
        DegradationCondition("rand_0", "random_dropout", dropout_prob=0.0),
        DegradationCondition("rand_10", "random_dropout", dropout_prob=0.10),
        DegradationCondition("rand_20", "random_dropout", dropout_prob=0.20),
        DegradationCondition("rand_30", "random_dropout", dropout_prob=0.30),
        DegradationCondition("edge_26m", "touchline_dropout", y_threshold_m=26.0),
        DegradationCondition("edge_22m", "touchline_dropout", y_threshold_m=22.0),
        DegradationCondition("edge_18m", "touchline_dropout", y_threshold_m=18.0),
    ]
    rows = evaluate_centroid_and_role_stability(
        m3, template, ref_indices_by_team, conditions, seed=SEED
    )

    hdr = (
        f"{'cond':<10} {'drop%':>6} {'n_obs':>5} {'dx_b':>6} {'dy_b':>6} "
        f"{'|dx|':>5} {'|dy|':>5} {'||dc||m':>7} {'p95':>6} {'flip%':>6} {'flips/cmp':>13}"
    )
    print("\n=== PHASE 6 CENTROID BIAS & ROLE FLIP RATE (G1+G2 TEMPLATE -> UNSEEN G3) ===")
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        print(
            f"{r.condition:<10} {r.empirical_dropout_pct:6.1f} {r.mean_n_observed:5.2f} "
            f"{r.dx_bias_m:+6.2f} {r.dy_bias_m:+6.2f} "
            f"{r.dx_mae_m:5.2f} {r.dy_mae_m:5.2f} "
            f"{r.dc_norm_mean_m:7.2f} {r.dc_norm_p95_m:6.2f} "
            f"{r.role_flip_rate_pct:6.2f} {r.n_role_flips:5d}/{r.n_player_frames_compared:<7d}"
        )

    runtime_s = time.perf_counter() - t0
    payload = {
        "metadata": {
            "experiment": "phase6_hungarian_roles_centroid_bias_g12_to_g3",
            "environment": platform.platform(),
            "seed": SEED,
            "step": STEP,
            "template_n_roles": template.n_roles,
            "template_n_train_frames": template.n_train_frames,
            "template_n_iters": template.n_iters_run,
            "template_converged_shift_m": template.converged_shift_m,
            "template_train_match_ids": list(template.train_match_ids),
            "template_uses_inferred_attack_direction": template.uses_inferred_attack_direction,
            "template_positions_m": template.positions.tolist(),
            "runtime_s": round(runtime_s, 2),
        },
        "results": [asdict(r) for r in rows],
    }
    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {OUTPUT_JSON.relative_to(ROOT)} in {runtime_s:.1f} s")


if __name__ == "__main__":
    main()
