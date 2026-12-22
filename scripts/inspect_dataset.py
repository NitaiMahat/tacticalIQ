"""Inspect Game 1 raw CSVs without modifying their contents."""

import csv
import platform
import sys
from pathlib import Path

import pandas as pd

if __package__:
    from .download_metrica import DATA, FILES, ROOT
else:
    from download_metrica import DATA, FILES, ROOT

REPORT = ROOT / "reports/data_audit/metrica_game_1_audit.md"


def read_tracking(path: Path) -> tuple[pd.DataFrame, list[list[str]]]:
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.reader(file)
        headers = [next(reader) for _ in range(3)]
    names = headers[2][:3]
    for index in range(3, len(headers[2]), 2):
        label = headers[2][index]
        names.extend([f"{label}_x", f"{label}_y"])
    return pd.read_csv(path, skiprows=3, names=names), headers


def audit_tracking(path: Path) -> tuple[list[str], pd.DataFrame]:
    data, headers = read_tracking(path)
    lines = [
        f"Rows/columns: {data.shape}; bytes: {path.stat().st_size}",
        f"Raw headers: `{headers}`",
        f"Types: `{data.dtypes.to_dict()}`",
        f"Preview: `{data.head(1).to_dict('records')}`",
        f"Duplicate rows: {data.duplicated().sum()}",
    ]
    period, frame, timestamp = data.columns[:3]
    lines.append(f"Duplicate frame IDs: {data[frame].duplicated().sum()}")
    for label, group in data.groupby(period):
        delta = group[timestamp].diff().dropna()
        median = delta.median()
        lines.append(
            f"Period {label}: frames {group[frame].min()}–{group[frame].max()}, "
            f"time {group[timestamp].min()}–{group[timestamp].max()}, "
            f"median interval {median:.6g} s ({1 / median if median else float('nan'):.4g} Hz), "
            f"missing frame IDs {int(group[frame].max() - group[frame].min() + 1 - group[frame].nunique())}, "
            f"interval counts `{delta.round(6).value_counts().to_dict()}`"
        )
    lines.append(f"Global time range: {data[timestamp].min()}–{data[timestamp].max()}")
    transitions = data.loc[data[period].ne(data[period].shift()), [period, frame, timestamp]]
    lines.append(f"Period starts: `{transitions.to_dict('records')}`")
    lines.append(f"Nonpositive timestamp changes: {data[timestamp].diff().le(0).sum()}")
    players = [col[:-2] for col in data.columns[3:] if col.endswith("_x") and col != "Ball_x"]
    counts = pd.Series(0, index=data.index)
    lines.append(f"Player identifiers ({len(players)}): {players}")
    for label in players + ["Ball"]:
        pair = data[[f"{label}_x", f"{label}_y"]]
        numeric = pair.apply(pd.to_numeric, errors="coerce")
        valid = numeric.notna().all(axis=1)
        if label != "Ball":
            counts += valid.astype(int)
        lines.append(
            f"{label}: complete {valid.sum()}, incomplete {(~valid).sum()}, "
            f"only one coordinate {numeric.notna().sum(axis=1).eq(1).sum()}, "
            f"invalid numeric {(pair.notna() & numeric.isna()).sum().sum()}, "
            f"outside [0,1] {((numeric < 0) | (numeric > 1)).sum().sum()}, "
            f"ranges `{numeric.agg(['min', 'max']).to_dict()}`, "
            f"first/last recorded frame {data.loc[valid, frame].min()}–{data.loc[valid, frame].max()}"
        )
    for axis in ("x", "y"):
        positions = data[[f"{label}_{axis}" for label in players]].apply(
            pd.to_numeric, errors="coerce"
        )
        lines.append(f"Player {axis} range: {positions.min().min()}–{positions.max().max()}")
    lines.append(
        f"Complete player pairs per frame: `{counts.value_counts().sort_index().to_dict()}`"
    )
    lines.append(
        "Incomplete pairs can include inactive players or unobserved positions. Participation intervals require investigation."
    )
    return lines, data


def missing(data: pd.DataFrame) -> list[str]:
    return [
        f"Missing counts: `{data.isna().sum().to_dict()}`",
        f"Missing percentages: `{(data.isna().mean() * 100).round(3).to_dict()}`",
        f"Empty columns: {data.columns[data.isna().all()].tolist()}",
    ]


def main() -> None:
    lines = [
        "# Metrica Game 1 preliminary audit",
        "",
        "Command ` .venv/bin/python scripts/inspect_dataset.py`",
        f"Environment `{platform.platform()}`, Python {sys.version.split()[0]}, pandas {pd.__version__}.",
        (
            "Provider documents normalized coordinates, top-left origin, positive x right and y down, "
            "105 × 68 m pitch. [Source](https://github.com/metrica-sports/sample-data)."
        ),
        "",
    ]
    tracking = []
    for name in FILES:
        path = DATA / name
        lines += [f"## {name}", ""]
        if "Tracking" in name:
            details, data = audit_tracking(path)
            tracking.append(data)
            lines += details
        else:
            data = pd.read_csv(path)
            events = data
            lines += [
                f"Rows/columns: {data.shape}; bytes: {path.stat().st_size}",
                f"Types: `{data.dtypes.to_dict()}`",
                f"Preview: `{data.head(1).to_dict('records')}`",
                f"Duplicate rows: {data.duplicated().sum()}",
            ]
            for column in data.columns:
                if column in ("Team", "Type", "Subtype"):
                    lines.append(f"{column}: `{data[column].value_counts(dropna=False).to_dict()}`")
                elif "Frame" in column or "Time" in column or column.endswith((" X", " Y")):
                    lines.append(f"{column} range: {data[column].min()}–{data[column].max()}")
        lines += missing(data) + [""]
    home, away = tracking
    lines += [
        "## Synchronization",
        "",
        f"Tracking frame/time keys identical: {home.iloc[:, :3].equals(away.iloc[:, :3])}",
    ]
    lines.append(
        f"Ball coordinates identical across teams: {home[['Ball_x', 'Ball_y']].equals(away[['Ball_x', 'Ball_y']])}"
    )
    for side in ("Start", "End"):
        lookup = home.set_index(home.columns[1])[home.columns[2]]
        reference = events[f"{side} Frame"].map(lookup)
        error = (reference - events[f"{side} Time [s]"]).abs()
        lines.append(
            f"{side}: unmatched frames {reference.isna().sum()}, absolute time difference max {error.max():.6g} s; zero frame references {(events[f'{side} Frame'] == 0).sum()}"
        )
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n\n".join(lines) + "\n", encoding="utf-8")
    print(REPORT.relative_to(ROOT))


if __name__ == "__main__":
    main()
