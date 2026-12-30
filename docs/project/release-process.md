# Release Process

> **Current status:** PyNumbra `0.1.0` release preparation is underway on `release/v0.1.0-prep`. It has **NOT** yet been published to PyPI or TestPyPI and awaits TestPyPI verification and owner publication.

## Versioning Policy

PyNumbra follows **PEP 440** for development/pre-release tags and **pre-1.0 Semantic Versioning** for public releases:

| Version Stage | Scope & Stability | Trigger Criteria |
| --- | --- | --- |
| `0.1.0` | **Initial Public PyPI Release (Alpha)** — Ships the implemented `v0.1`–`v0.6` and ADR-0021–0029 foundations on `main`: core spatial/tabular/multi-omic contracts, DICOM CT/RT/MR/PET/CBCT/SEG ingestion, NIfTI/3D Slicer interchange, TCIA discovery, model adapters & introspection, evaluation & survival/DCA/recalibration auditing, `AuditReport`/`RunManifest`/`CaseManifest`, CLI, and offline PyNumbra Studio. | Owner review complete, pre-release checklist green, TestPyPI smoke install verified, GitHub Release published. |
| `0.2.x` – `0.6.x` | **Subsequent Minor Milestones** — Hardening against eclectic public DICOM/RT collections, native `nnU-Net v2` preprocessing parity benchmarks, additional optional adapters (`XGBoost`, `PyRadiomics`, `SHAP`, `Transformers`/LLMs), `DICOM REG`, multi-timepoint adaptive RT benchmarks, and Studio workflow extensions. | Feature benchmarks pass leakage, parity, and provenance checks. |
| `1.0.0` | **Stable Research Framework** — Frozen public v1 API contracts, community plugin conformance suite, multi-modality benchmarks. | Sustained multi-project stability and external reproduction. |

Patch versions (`0.x.y`) are reserved for backwards-compatible bug fixes and documentation corrections within a minor milestone. See the [Roadmap](https://github.com/pynumbra/pynumbra/blob/main/ROADMAP.md) for detailed scope and fallback principles.

## Pre-Release Checklist (Owner Approval Required)

- [x] Ownership, institutional IP separation policy, personal author email (`pyproject.toml`), and Apache-2.0 license clearance completed (`docs/project/ip-and-boundaries.md`).
- [x] Bundled `studio-ui` third-party notices documented in `THIRD_PARTY_NOTICES.md` and included in `pyproject.toml` `license-files`.
- [x] Sdist exclusions hardened (`docs/_build`, `docs/_generated`, `.ipynb_checkpoints`, gitignored local tooling) and verified by `scripts/check_dist.py`.
- [x] GitHub Actions in `.github/workflows/release.yml` pinned to full commit SHAs.
- [x] Version bumped to `0.1.0` in `pyproject.toml`, `uv.lock` refreshed, `CITATION.cff` updated, and `[0.1.0] - 2026-12-30` cut in `CHANGELOG.md`.
- [x] All CI checks pass on `main` (Ruff, Pyright strict, Python 3.11–3.15 matrix, >= 90% branch coverage, SimpleITK reference parity, min-versions, clean wheel install).
- [x] Documentation site live at `https://docs.pynumbra.org/` with HTTPS enforced via GitHub Pages.
- [ ] Owner reviews `release/v0.1.0-prep`, merges to `main`, and approves `0.1.0` release.
- [ ] Verify clean build & isolated wheel install: `rm -rf /tmp/pynumbra_release_check && uv build --no-sources --out-dir /tmp/pynumbra_release_check && uv run twine check --strict /tmp/pynumbra_release_check/* && uv run python scripts/check_dist.py /tmp/pynumbra_release_check && uv run python scripts/verify_wheel.py --dist /tmp/pynumbra_release_check --python 3.11`.
- [ ] TestPyPI dry run via `workflow_dispatch` (`target: testpypi`) verified in a fresh venv.
- [ ] Tag `v0.1.0` pushed and GitHub Release published to trigger Trusted Publishing to PyPI.

## GitHub & PyPI Trusted Publishing Setup (One-Time Manual Owner Steps)

1. In GitHub repo settings (`pynumbra/pynumbra`), enable **Private vulnerability reporting** (`SECURITY.md`) and configure two protected deployment environments: `testpypi` and `pypi` (with **Required reviewers** enabled on `pypi`).
2. On **TestPyPI** and **PyPI**, register a **Trusted Publisher** for owner `pynumbra`, repository `pynumbra`, workflow `release.yml`, and environment `testpypi` / `pypi` respectively (no long-lived API tokens needed).
3. Test via GitHub Actions `workflow_dispatch` on `release.yml` (`target: testpypi`).
4. Only after TestPyPI verification succeeds, push annotated tag `v0.1.0` and publish the GitHub Release, triggering `publish-pypi` after manual environment approval.
