# Environment — CPU-first, cross-platform installation

## Version contract

- Python: `>=3.12`.
- PyTorch: `>=2.5,<3.0`.
- pytest: `>=8,<10`.
- The first four chapters are CPU-first. A CUDA GPU is not required for the core P1 learning path.

These are dependency ranges, not a claim that every OS/Python/PyTorch combination has been tested.

## Installation routes

Create and activate a virtual environment first.

### Linux x86_64

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.5,<3.0"
python -m pip install -e ".[dev]"
```

### Windows x86_64 — PowerShell

The documented Windows route uses CPython 3.12 x64, matching the project's minimum Python version. Check installed interpreters with `py -0p`; if Python 3.12 is absent, install it before continuing.

```powershell
py -3.12 --version
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.5,<3.0"
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

If PowerShell activation is permitted, you may activate the environment and use `python` instead of the explicit interpreter path.

### macOS Apple Silicon

Use the default PyPI index for PyTorch:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install "torch>=2.5,<3.0"
python -m pip install -e ".[dev]"
```

The Starter's smoke configuration explicitly uses CPU. The presence of MPS support in a local PyTorch build is not part of the P1 Gate.

## Compatibility matrix

| OS / architecture | Python | PyTorch install source | Status |
|---|---|---|---|
| Linux x86_64 | 3.13.5 | Official CPU wheel index | Verified in the source dense seed |
| Windows x86_64 | 3.12 | Official CPU wheel index | Install route documented; no Windows CI validation is included in Starter v1 |
| macOS arm64 | 3.12+ | Default PyPI index | Install route documented; not yet validated by Starter CI |
| macOS x86_64 / Windows ARM64 | — | — | Not in the initial v1 validation matrix |

The inherited Linux validation record used PyTorch 2.10.0 CPU. It is historical evidence for the source seed, not a fresh validation of every Starter v1 file. Starter v1 does not include a GitHub Actions workflow that validates the documented Windows or macOS routes; do not describe those routes as CI-verified.

## Why there is no mandatory lock file

Starter v1 uses bounded dependency ranges plus OS-specific install instructions. It does not ship a mandatory single-platform wheel index or a lock file that has not been validated across the target operating systems.

A universal `uv.lock` can be added after Linux, Windows, and macOS CI have all resolved and installed the project successfully. Until then, claiming exact cross-platform reproducibility would be stronger than the available evidence.

## Smoke checks

After installation:

```bash
python -m pip show torch pytest
python -c "import torch; print(torch.__version__); print(torch.zeros(2, device='cpu'))"
python -m pytest -q tests/
python -m compileall -q src
python -m msa_lab.training.cli --config configs/dense_smoke.json
```

The shell script `scripts/run_cpu_smoke.sh` runs the same repository-side baseline on Linux/macOS. On Windows, run the commands above directly.
