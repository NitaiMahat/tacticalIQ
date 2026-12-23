"""Phase 16A: Audit a single broadcast-CV clip JSON against TactIQ's DEC-008 contract.

Usage:
    .venv/bin/python scripts/audit_broadcast_cv_clip.py \
        --clip-json data/derived/cv_clips/<clip_id>.json \
        --out reports/phase16a_cv_audit.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tactiq.loading import load_broadcast_cv_clip, summarize_cv_clip_audit

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Audit a standardized broadcast-CV clip JSON into TrackingData + BroadcastCVExtras."
    )
    parser.add_argument("--clip-json", type=Path, required=True, help="Input broadcast CV JSON.")
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "reports/phase16a_cv_audit.json",
        help="Output audit JSON path.",
    )
    parser.add_argument("--max-reproj-m", type=float, default=1.0)
    parser.add_argument("--max-reproj-px", type=float, default=8.0)
    parser.add_argument("--min-inliers", type=int, default=4)
    args = parser.parse_args()

    tr, ex = load_broadcast_cv_clip(
        args.clip_json,
        max_reproj_error_m=args.max_reproj_m,
        max_reproj_error_px=args.max_reproj_px,
        min_inliers=args.min_inliers,
    )
    summary = summarize_cv_clip_audit(tr, ex)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"\nSaved audit report to {args.out}")


if __name__ == "__main__":
    main()
