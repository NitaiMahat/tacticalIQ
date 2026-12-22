import importlib
from pathlib import Path

import nbformat
import pytest

from scripts.download_metrica import DATA, ROOT, validate
from scripts.inspect_dataset import audit_tracking


@pytest.mark.parametrize(
    "name", ["numpy", "pandas", "scipy", "matplotlib", "mplsoccer", "sklearn", "requests", "tactiq"]
)
def test_import(name):
    assert importlib.import_module(name)


def test_paths():
    assert ROOT == Path(__file__).resolve().parents[1]
    assert DATA == ROOT / "data/raw/metrica/game_1"


@pytest.mark.parametrize(
    "content", [b"", b"<html>Error</html>", b"version https://git-lfs.github.com/spec/v1\n"]
)
def test_invalid_download(tmp_path, content):
    path = tmp_path / "bad.csv"
    path.write_bytes(content)
    with pytest.raises(ValueError):
        validate(path)


def test_tracking_fixture(tmp_path):
    path = tmp_path / "tracking.csv"
    path.write_text(
        ",,,Home,,,\n,,,1,,,\nPeriod,Frame,Time [s],Player1,,Ball,\n"
        "1,1,0.04,0.1,0.2,0.3,0.4\n1,2,0.08,NaN,NaN,0.4,0.5\n"
    )
    lines, data = audit_tracking(path)
    assert data.shape == (2, 7)
    assert any("Player1: complete 1, incomplete 1" in line for line in lines)


def test_notebook():
    notebook = nbformat.read(ROOT / "notebooks/01_data_exploration.ipynb", as_version=4)
    nbformat.validate(notebook)
