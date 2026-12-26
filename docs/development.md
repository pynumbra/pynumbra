# Development Guide

## Environment Setup

```sh
git clone https://github.com/pynumbra/pynumbra.git
cd pynumbra
uv sync --group reference
```

`uv sync` installs the core dependencies (`numpy`, `pydicom`) and the `dev` group (`pytest`, `pytest-cov`, `ruff`, `pyright`, `build`, `twine`). Adding `--group reference` installs `simpleitk`, `nibabel`, `scikit-learn`, and `lifelines` for reference-parity testing.

## Standard Checks

Run the full local verification pipeline (or `./scripts/check.sh`):

```sh
uv run ruff check .
uv run ruff format --check .
uv run pyright
uv run pytest --cov --cov-report=term-missing
PYNUMBRA_REQUIRE_REFERENCE=1 uv run pytest tests/reference
```

## Test Categories

- `tests/unit/` — Data contract invariants, cryptographic hashing, coordinate transforms, and AST-enforced package layering (`test_architecture.py`).
- `tests/scientific/` — Analytical, hand-computed expected values for anisotropic/oblique geometry, Hounsfield Unit rescaling, slice sorting, and phantom statistics.
- `tests/contracts/` — Explicit rejections for missing tags, irregular/duplicate slices, gantry-tilt shear, mixed series, unsupported SOP classes, and corrupt files.
- `tests/integration/` — End-to-end CLI tests, exit codes, reproducibility, and sentinel privacy checks.
- `tests/reference/` — Cross-validation against third-party reference libraries (`SimpleITK`, `nibabel`, `scikit-learn`, `lifelines`; marked `reference`; fails if `PYNUMBRA_REQUIRE_REFERENCE=1` and any required reference library is missing).

## Multi-Python & Minimum-Version Testing

```sh
uv run --isolated --python 3.14 pytest --ignore=tests/reference

uv venv /tmp/pn-min --python 3.11
uv pip install --python /tmp/pn-min/bin/python --resolution lowest-direct .
uv pip install --python /tmp/pn-min/bin/python pytest
/tmp/pn-min/bin/pytest tests --ignore=tests/reference
```

## Building and Clean Wheel Verification

```sh
rm -rf dist && uv build
uv run twine check --strict dist/*
uv run python scripts/check_dist.py dist
python3 scripts/verify_wheel.py --dist dist --python 3.11
```

## Building Documentation Locally

To render the Sphinx documentation site (including the API reference and interactive notebooks):

```sh
uv sync --group docs
uv run sphinx-build -b html docs docs/_build/html
```
