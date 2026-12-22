"""Download pinned SkillCorner Open Data matches with LFS SHA-256 verification."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import requests

REPO = "SkillCorner/opendata"
PINNED_COMMIT = "4340d274572876239c154c90bc507a9b3250a656"
RAW_BASE = f"https://raw.githubusercontent.com/{REPO}/{PINNED_COMMIT}"
MEDIA_BASE = f"https://media.githubusercontent.com/media/{REPO}/{PINNED_COMMIT}"
DEFAULT_MATCHES = (2017461, 2015213, 1996435)
ROOT = Path(__file__).resolve().parents[1]
OUT_ROOT = ROOT / "data/raw/skillcorner"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _parse_lfs_pointer(text: str) -> tuple[str, int] | None:
    if not text.startswith("version https://git-lfs.github.com/spec/v1"):
        return None
    sha: str | None = None
    size: int | None = None
    for line in text.splitlines():
        if line.startswith("oid sha256:"):
            sha = line.split(":", 1)[1].strip()
        elif line.startswith("size "):
            size = int(line.split(" ", 1)[1].strip())
    if sha is None or size is None:
        raise ValueError(f"Malformed Git LFS pointer:\n{text}")
    return sha, size


def _download_stream(url: str, dest: Path) -> tuple[int, str]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    h = hashlib.sha256()
    total = 0
    with requests.get(url, stream=True, timeout=60) as resp:
        resp.raise_for_status()
        with tmp.open("wb") as fh:
            for chunk in resp.iter_content(chunk_size=1 << 20):
                if chunk:
                    fh.write(chunk)
                    h.update(chunk)
                    total += len(chunk)
    # Reject accidental HTML error pages or raw LFS pointers
    head = tmp.read_bytes()[:80]
    if head.startswith(b"version https://git-lfs.github.com/spec/v1"):
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"Refusing Git LFS pointer saved from {url}")
    if total == 0:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"Empty download from {url}")
    tmp.replace(dest)
    return total, h.hexdigest()


def _fetch_repo_file(rel_path: str, dest: Path, *, force: bool = False) -> dict[str, object]:
    raw_url = f"{RAW_BASE}/{rel_path}"
    expected_sha: str | None = None
    expected_size: int | None = None
    source_url = raw_url

    # Check if raw file is an LFS pointer first (small read for known .jsonl)
    if rel_path.endswith(".jsonl"):
        ptr_resp = requests.get(raw_url, timeout=30)
        ptr_resp.raise_for_status()
        lfs = _parse_lfs_pointer(ptr_resp.text)
        if lfs is not None:
            expected_sha, expected_size = lfs
            source_url = f"{MEDIA_BASE}/{rel_path}"

    if dest.exists() and not force:
        actual_size = dest.stat().st_size
        actual_sha = _sha256_file(dest)
        if expected_sha is not None and (
            actual_sha != expected_sha or actual_size != expected_size
        ):
            raise RuntimeError(f"Existing file mismatch for {dest}: sha={actual_sha}")
        return {
            "file": dest.name,
            "source": source_url,
            "bytes": actual_size,
            "sha256": actual_sha,
            "lfs_expected_sha256": expected_sha,
            "repo_commit": PINNED_COMMIT,
            "license": "MIT",
            "downloaded_at_utc": datetime.now(UTC).isoformat(),
            "status": "existing_verified",
        }

    actual_size, actual_sha = _download_stream(source_url, dest)
    if expected_sha is not None and actual_sha != expected_sha:
        dest.unlink(missing_ok=True)
        raise RuntimeError(
            f"SHA-256 mismatch for {dest}: expected {expected_sha}, got {actual_sha}"
        )
    if expected_size is not None and actual_size != expected_size:
        dest.unlink(missing_ok=True)
        raise RuntimeError(f"Size mismatch for {dest}: expected {expected_size}, got {actual_size}")

    return {
        "file": dest.name,
        "source": source_url,
        "bytes": actual_size,
        "sha256": actual_sha,
        "lfs_expected_sha256": expected_sha,
        "repo_commit": PINNED_COMMIT,
        "license": "MIT",
        "downloaded_at_utc": datetime.now(UTC).isoformat(),
        "status": "downloaded_verified",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--matches",
        type=int,
        nargs="+",
        default=list(DEFAULT_MATCHES),
        help="SkillCorner match IDs to download",
    )
    parser.add_argument("--force", action="store_true", help="Re-download existing files")
    args = parser.parse_args()

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    # Save LICENSE and matches.json index snapshot
    for rel, name in [("LICENSE", "LICENSE"), ("data/matches.json", "matches.json")]:
        rec = _fetch_repo_file(rel, OUT_ROOT / name, force=args.force)
        print(f"  {name}: {rec['bytes']} bytes ({rec['status']})")

    for mid in args.matches:
        mdir = OUT_ROOT / f"match_{mid}"
        mdir.mkdir(parents=True, exist_ok=True)
        print(f"\nFetching SkillCorner match {mid}...")
        files = [
            f"{mid}_match.json",
            f"{mid}_tracking_extrapolated.jsonl",
            f"{mid}_phases_of_play.csv",
            f"{mid}_dynamic_events.csv",
        ]
        manifest: list[dict[str, object]] = []
        for fname in files:
            rel = f"data/matches/{mid}/{fname}"
            rec = _fetch_repo_file(rel, mdir / fname, force=args.force)
            manifest.append(rec)
            print(
                f"  {fname}: {rec['bytes'] / (1 << 20):.2f} MiB "
                f"sha256={str(rec['sha256'])[:12]}... ({rec['status']})"
            )
        (mdir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
