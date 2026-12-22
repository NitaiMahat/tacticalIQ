# Local setup

Prefer Python 3.12. Python 3.11 or 3.13 is supported subject to dependency compatibility.

On macOS/Linux:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m pip install -e .
.venv/bin/python -m pip check
.venv/bin/python -m pytest
.venv/bin/python -m ruff check .
.venv/bin/python -m ruff format --check .
.venv/bin/python scripts/download_metrica.py
.venv/bin/python scripts/inspect_dataset.py
.venv/bin/python -m jupyter lab
```

On Windows PowerShell use `py -3.12 -m venv .venv`, activate with `.venv\Scripts\Activate.ps1` and replace `.venv/bin/python` with `.venv\Scripts\python.exe` in the commands above.

In VS Code select the project .venv interpreter using Python: Select Interpreter. For the notebook choose the same Python environment in Select Kernel. Recreate with a new virtual environment and the requirements files. See PROJECT_STATUS.md for the verified local interpreter and run results.

For this machine, a project-local Conda Python 3.12.16 bootstrap was created under .python from conda-forge, then .venv was created from .python/bin/python. Keep .python available while using this virtual environment. If recreating on a machine with no compatible interpreter, install one locally or use a suitable Conda environment as the venv base. Neither directory belongs in Git.
