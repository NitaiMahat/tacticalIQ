"""Acquire official Metrica Sports sample games (1, 2, and 3) and record provenance."""

import argparse
import csv
import hashlib
import json
import os
import time
from datetime import UTC, datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
REPO_COMMIT = "e706dd506b360d69d9d123d5b8026e7294b13996"
RAW_BASE = f"https://raw.githubusercontent.com/metrica-sports/sample-data/{REPO_COMMIT}/data/"

GAMES: dict[int, dict[str, tuple[int, str]]] = {
    1: {
        "Sample_Game_1_RawEventsData.csv": (139446, "3c426dd4f442dd433bccf89e3634f91aa310cd8f"),
        "Sample_Game_1_RawTrackingData_Away_Team.csv": (
            32782073,
            "ff409a5680fd75acc7cebcf786827214c687478b",
        ),
        "Sample_Game_1_RawTrackingData_Home_Team.csv": (
            32782961,
            "ce2e91c0e633426cec1146f4e728b72417454e3d",
        ),
    },
    2: {
        "Sample_Game_2_RawEventsData.csv": (153897, "decccd47c1d53960d290cb6679337eec83a8a97f"),
        "Sample_Game_2_RawTrackingData_Away_Team.csv": (
            29627711,
            "e7334d8d762954a215c49e55f211855000243fdc",
        ),
        "Sample_Game_2_RawTrackingData_Home_Team.csv": (
            31890338,
            "8b4d3648888cc8b033e7142919ebaea04f6328e0",
        ),
    },
    3: {
        "Sample_Game_3_events.json": (1709486, "992b4cb502f0b0bc1244174f014f3f7ecb6d38ef"),
        "Sample_Game_3_metadata.xml": (81806, "74b55a80f6aeeb8f8df7fd26e4b3a94e2cc1738d"),
        "Sample_Game_3_tracking.txt": (53443115, "7062b7ceaa44d53345a4625b8f447efc74895b1d"),
    },
}

# Backward-compatible aliases for Game 1 (used by existing scripts and tests)
DATA = ROOT / "data/raw/metrica/game_1"
BASE = "https://raw.githubusercontent.com/metrica-sports/sample-data/master/data/Sample_Game_1/"
FILES = GAMES[1]


def game_dir(game: int) -> Path:
    return ROOT / f"data/raw/metrica/game_{game}"


def validate(path: Path) -> None:
    """Validate downloaded file content according to its extension."""
    with path.open("rb") as file:
        prefix = file.read(1024).strip().lower()
    if not prefix or prefix.startswith(b"version https://git-lfs.github.com/spec/"):
        raise ValueError(f"Invalid file content: {path.name}")
    suffix = path.suffix.lower()
    if suffix == ".xml":
        if not prefix.startswith((b"<?xml", b"<")):
            raise ValueError(f"Invalid XML content: {path.name}")
        return
    if prefix.startswith(b"<"):
        raise ValueError(f"Unexpected HTML/XML content in {path.name}")
    if suffix == ".json":
        json.loads(path.read_text(encoding="utf-8-sig"))
        return
    if suffix == ".txt":
        with path.open(encoding="utf-8-sig") as file:
            first_line = file.readline().strip()
        if ":" not in first_line:
            raise ValueError(f"Unexpected EPTS tracking format: {path.name}")
        return
    # Default CSV validation (Game 1 & 2)
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = csv.reader(file)
        if len(next(rows, [])) < 3 or len(next(rows, [])) < 3:
            raise ValueError(f"Missing CSV structure: {path.name}")


def metadata(path: Path, name: str, game: int = 1) -> dict:
    validate(path)
    size, blob = GAMES[game][name]
    content = path.read_bytes()
    actual_blob = hashlib.sha1(f"blob {len(content)}\0".encode() + content).hexdigest()
    if len(content) != size or actual_blob != blob:
        raise ValueError(f"Official blob mismatch: {name}")
    source_base = BASE if game == 1 else f"{RAW_BASE}Sample_Game_{game}/"
    record = {
        "file": name,
        "source": source_base + name,
        "bytes": size,
        "sha256": hashlib.sha256(content).hexdigest(),
        "git_blob": blob,
    }
    if game != 1:
        record["repo_commit"] = REPO_COMMIT
    return record


def download(name: str, force: bool = False, game: int = 1) -> dict:
    target_dir = game_dir(game)
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / name
    if target.exists() and not force:
        return metadata(target, name, game=game)
    source_url = f"{RAW_BASE}Sample_Game_{game}/{name}"
    for attempt in range(3):
        temp = None
        try:
            with NamedTemporaryFile(dir=target_dir, suffix=".part", delete=False) as file:
                temp = Path(file.name)
                with urlopen(source_url, timeout=90) as response:
                    while chunk := response.read(1024 * 1024):
                        file.write(chunk)
            # Validate using the final filename extension via a soft check or metadata
            size, blob = GAMES[game][name]
            content = temp.read_bytes()
            actual_blob = hashlib.sha1(f"blob {len(content)}\0".encode() + content).hexdigest()
            if len(content) != size or actual_blob != blob:
                raise ValueError(f"Official blob mismatch: {name}")
            os.replace(temp, target)
            result = metadata(target, name, game=game)
            result["downloaded_at_utc"] = datetime.now(UTC).isoformat()
            return result
        except (OSError, ValueError) as error:
            if attempt == 2:
                raise RuntimeError(f"Download failed for {name}: {error}") from error
            time.sleep(2**attempt)
        finally:
            if temp is not None:
                temp.unlink(missing_ok=True)
    raise RuntimeError("Retry limit exceeded")


def acquire_game(game: int, force: bool = False) -> list[dict]:
    target_dir = game_dir(game)
    target_dir.mkdir(parents=True, exist_ok=True)
    manifest = target_dir / "manifest.json"
    previous = {}
    if manifest.exists():
        previous = {row["file"]: row for row in json.loads(manifest.read_text(encoding="utf-8"))}
    records = []
    for name in GAMES[game]:
        record = download(name, force=force, game=game)
        record.setdefault("downloaded_at_utc", previous.get(name, {}).get("downloaded_at_utc"))
        records.append(record)
        manifest.write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
        print(f"game_{game}", name, record["bytes"], record["sha256"])
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games", nargs="+", type=int, choices=sorted(GAMES), default=[1])
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    for game in args.games:
        acquire_game(game, force=args.force)


if __name__ == "__main__":
    main()
