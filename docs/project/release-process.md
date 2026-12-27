# Release Process

> **Current status:** PyNumbra (`0.1.0.dev0`) is **NOT** approved for publication and has **NOT** been published to PyPI or TestPyPI.

## Versioning Policy

PyNumbra follows **PEP 440** for development/pre-release tags and **pre-1.0 Semantic Versioning** for public releases:

| Version Stage | Scope & Stability | Trigger Criteria |
| --- | --- | --- |
| `0.1.0.dev0` → `0.1.0` | **Initial Release Candidate** — Core spatial contracts, DICOM CT/RT ingestion, resampling, Slicer/NIfTI interchange, TCIA discovery, CLI, and `CaseManifest`. | Owner review complete, pre-release checklist green, TestPyPI smoke install verified. |
| `0.2.0` | **Segmentation, Introspection & Attribution** — Grouped splits, `ModelSpec`/capability negotiation, PyTorch hooks/gradients, 3D segmentation metrics, cohort clustered CIs, Integrated Gradients, controlled occlusion, uncertainty/calibration, `RunManifest`, and public DICOM corpus hardening. | Public DICOM edge-case fixes and `MONAI` / `nnU-Net v2` inference parity spikes validated. |
| `0.3.0` | **Tabular, Radiomics, Genomics / Multi-Omics & Fusion** — `FeatureTable`, `MultimodalCase` (first-class missing modalities), `scikit-learn`/`XGBoost`/`PyRadiomics`/`SHAP` adapters, classification & survival metrics, multi-head models. | Cross-modal & multi-omic benchmarks pass leakage and missing-modality checks. |
| `0.4.0` | **Dose Prediction & Longitudinal / Adaptive RT** — Regional dose contracts, DVH endpoint error metrics, multi-timepoint case graphs, deformation/registration QC. | Analytical/public dose & longitudinal registration benchmarks pass. |
| `0.5.0` | **Clinical NLP Evidence Auditing & Failure Discovery** — Extraction schemas, retrieval/evidence-span tracing, representation analysis (PCA/UMAP/CKA), stability-checked failure discovery. | Evidence-grounding and synthetic extraction benchmarks pass. |
| `0.6.0` | **Deep Model Exploration & PyNumbra Studio (implemented on `main`)** — Executed computation graph tracing (`torch.fx`/hooks), channel diagnostics, checkpoint comparison, and the local browser workbench over the Python engine (including Track A/B cohort audit and survival views under `schema_version: "2.0"`). | Zero-reimplementation parity between Python CLI/API and Studio UI verified. |
| `1.0.0` | **Stable Research Framework** — Frozen public v1 API contracts, community plugin conformance suite, multi-modality benchmarks. | Sustained multi-project stability and external reproduction. |

Patch versions (`0.x.y`) are reserved for backwards-compatible bug fixes and documentation corrections within a minor milestone. See the [Roadmap](https://github.com/pynumbra/pynumbra/blob/main/ROADMAP.md) for detailed scope and fallback principles.

## Pre-Release Checklist (Owner Approval Required)

- [x] Ownership, institutional IP separation policy, personal author email (`pyproject.toml`), and Apache-2.0 license clearance completed (`docs/project/ip-and-boundaries.md`).
- [x] All CI checks pass on `main` (Ruff, Pyright strict, Python 3.11–3.15 matrix, >= 90% branch coverage, SimpleITK reference parity, min-versions, clean wheel install).
- [x] Documentation site live at `https://docs.pynumbra.org/` with HTTPS enforced via GitHub Pages.
- [ ] Owner reviews full code diff, architecture docs, completes the Notebook 01 learning exercise (`examples/notebooks/01_dicom_ct_geometry.ipynb`), and approves `0.1.0` release.
- [ ] Bump version in `pyproject.toml` from `0.1.0.dev0` to `0.1.0`, update `uv.lock` (`uv lock`), and move `[Unreleased]` entries in `CHANGELOG.md` into `[0.1.0] - YYYY-MM-DD`.
- [ ] Verify clean build locally: `rm -rf dist && uv build && uv run twine check --strict dist/* && uv run python scripts/check_dist.py dist && python3 scripts/verify_wheel.py --dist dist --python 3.11`.

## GitHub & PyPI Trusted Publishing Setup (One-Time Manual Owner Steps)

1. In GitHub repo settings (`pynumbra/pynumbra`), enable **Private vulnerability reporting** (`SECURITY.md`) and configure two protected deployment environments: `testpypi` and `pypi` (with **Required reviewers** enabled on `pypi`).
2. On **TestPyPI** and **PyPI**, register a **Trusted Publisher** for owner `pynumbra`, repository `pynumbra`, workflow `release.yml`, and environment `testpypi` / `pypi` respectively (no long-lived API tokens needed).
3. Test via GitHub Actions `workflow_dispatch` on `release.yml` (`target: testpypi`).
4. Only after TestPyPI verification succeeds, push annotated tag `v0.1.0` and publish the GitHub Release, triggering `publish-pypi` after manual environment approval.
