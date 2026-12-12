# Release Process

> **Current status:** PyNumbra (`0.1.0.dev0`) is **NOT** approved for publication and has **NOT** been published to PyPI or TestPyPI.

## Pre-Release Checklist (Owner Approval Required)

- [ ] Owner reviews full code diff, architecture docs, and completes the Notebook 01 learning exercise (`examples/notebooks/01_dicom_ct_geometry.ipynb`).
- [ ] Ownership, institutional IP disclosure, author email (`pyproject.toml`), and Apache-2.0 license clearance completed (`docs/project/ip-and-boundaries.md`).
- [ ] All CI checks pass on `main` (lint, format, Pyright, unit/scientific/contract/integration matrix, SimpleITK reference parity, min-versions, clean wheel install).
- [ ] Bump version in `pyproject.toml` from `0.1.0.dev0` to `0.1.0`, update `uv.lock` (`uv lock`), and move `[Unreleased]` entries in `CHANGELOG.md` into `[0.1.0] - YYYY-MM-DD`.
- [ ] Verify clean build locally: `rm -rf dist && uv build && uv run twine check --strict dist/* && uv run python scripts/check_dist.py dist && python3 scripts/verify_wheel.py --dist dist --python 3.11`.

## GitHub & PyPI Trusted Publishing Setup (One-Time Manual Owner Steps)

1. In GitHub repo settings (`pynumbra/pynumbra`), enable **Private vulnerability reporting** (`SECURITY.md`) and configure two protected deployment environments: `testpypi` and `pypi` (with **Required reviewers** enabled on `pypi`).
2. On **TestPyPI** and **PyPI**, register a **Trusted Publisher** for owner `pynumbra`, repository `pynumbra`, workflow `release.yml`, and environment `testpypi` / `pypi` respectively (no long-lived API tokens needed).
3. Test via GitHub Actions `workflow_dispatch` on `release.yml` (`target: testpypi`).
4. Only after TestPyPI verification succeeds, push annotated tag `v0.1.0` and publish the GitHub Release, triggering `publish-pypi` after manual environment approval.
