# AGENTS.md — Canonical Agent Instructions for PyNumbra

This file is the authoritative instruction set for all coding agents working on PyNumbra. Read applicable Architecture Decision Records (`docs/adr/`) and design docs (`docs/architecture/`) before making structural or scientific changes.

## 1. Project Purpose and Layering

PyNumbra is an open-source, Python-first, model-agnostic scientific software foundation for biomedical AI research (research use only).

Package layering under `src/pynumbra/` is strictly enforced (tested in `tests/unit/test_architecture.py`):

- `core/` — Framework-independent data contracts (`SpatialGeometry`, `SpatialImage`, `CaseRef`, `Finding`, `GeometryTolerance`, `ProcessingStep`, `DVHResult`, `AffineTransform`, `resample_image`, `warp_image_dvf`, `FeatureTable`, `MultimodalCase`, `ClinicalDocument`, `LongitudinalSeries`, `radiobiology.py`, `nomenclature.py`, `radiomics.py`, `splits.py`). Imports **only** Python stdlib, `numpy`, and `pynumbra.errors`. Never imports `pydicom`, ML frameworks, or UI libraries.
- `artifacts/` — Deterministic hashing, runtime environment capture, and JSON `CaseManifest` / `RunManifest` export. Imports `core/`, `pynumbra.errors`, stdlib, and `numpy`. Never imports `pydicom`.
- `imaging/` — DICOM discovery, physical geometry validation, multi-modality loaders (`ct.py`, `dicom_series.py` for MR/PET/CBCT), DICOM-RT (`rt.py`), binary DICOM `SEG` (`seg.py`), alignment & Slicer export (`pipeline.py`: `align_rt_case`, `align_rt_volume`, `export_for_slicer(..., extra_maps=...)`), public benchmark parsers (`datasets.py`: `load_cbioportal_study_json`, `load_openkbp_case_csv`), optional NIfTI/TCIA extras, and synthetic test phantoms. Imports `core/`, `artifacts/`, `pynumbra.errors`, `numpy`, and `pydicom`.
- `models/` — Model contracts (`ModelSpec`, `PredictionBundle`, `TargetSpec`), runtime executed graph tracing (`graph.py`), and framework adapters (`CallableModelAdapter`, optional `PyTorchModelAdapter` with `load_torch_state_dict` / `from_state_dict`, optional `ScikitLearnModelAdapter`, optional `MonaiSlidingWindowAdapter`). Imports `core/`, `artifacts/`, `pynumbra.errors`, and `numpy`. Never imports `pydicom` or `imaging/`.
- `evaluation/` — Task evaluation (`segmentation.py`, `dose.py` incl. `compute_gamma_index`, `longitudinal.py`, `classification.py`, `survival.py` incl. `evaluate_competing_risks`, `decision.py`, `external.py`, `extraction.py` incl. `compute_inter_rater_agreement`) and patient-clustered cohort aggregation (`CohortResult`, `aggregate_cohort_metrics`). Imports `core/`, `artifacts/`, `models/`, `pynumbra.errors`, and `numpy`. Never imports `pydicom` or `imaging/`.
- `analysis/` — Capability-negotiated attribution (`integrated_gradients`), controlled interventions (`run_occlusion_intervention`, `run_channel_ablation`, `run_modality_ablation`), channel diagnostics (`diagnose_layer_channels`), checkpoint comparison (`compare_model_adapters`), representation geometry (`fit_reference_pca`, `linear_cka`, `rbf_cka`), failure discovery (`discover_failure_modes`), and uncertainty/calibration (`ensemble_uncertainty`, `calibration_metrics`, `risk_coverage_curve`). Imports `core/`, `artifacts/`, `models/`, `pynumbra.errors`, and `numpy`. Never imports `pydicom` or `imaging/`.
- `viz/` — Optional lazy `matplotlib` plotting helpers (`plotting.py`: `plot_orthogonal_slices`, `plot_dvh_curves`, `plot_decision_curve`). Imports `core/`, `evaluation/`, `pynumbra.errors`, and `numpy`. Never imports `pydicom` or `imaging/`.
- `studio/` — Zero-dependency stdlib HTTP server (`server.py`), session persistence (`session.py`), live workspace controller (`workspace.py`), and self-contained offline HTML5/JS assets (`_static/index.html`) consuming Python engine outputs (with localhost-only `save-session` and callback-delegated `export-slicer` endpoints). Imports `core/`, `artifacts/`, `models/`, `evaluation/`, `analysis/`, `pynumbra.errors`, and `numpy`. Never imports `pydicom` or `imaging/`.
- `cli/` — Thin `argparse` presentation layer (`pynumbra` entry point, including `discover`, `ct`, `rt` incl. `rt export-slicer`, `tcia`, and `studio`). May import all internal subpackages.
- `errors.py` — Shared `PyNumbraError` exception hierarchy (including `CapabilityError`).

No module in `src/pynumbra/` may have top-level imports of PyTorch, MONAI, scikit-learn, TensorFlow, SimpleITK, nibabel, matplotlib, or GUI/web frameworks. Optional extras (`tcia`, `nifti`, `torch`, `sklearn`, `monai`, `viz`) are imported lazily inside functions/methods only (see ADR-0012, ADR-0013, ADR-0014, ADR-0017, ADR-0021).

## 2. Coding Conventions

- Every Python file under `src/` and `tests/` starts with `# SPDX-License-Identifier: Apache-2.0` (no copyright lines).
- Use `src`-layout and explicit `__all__` exports in `__init__.py` and public modules. Modules prefixed with `_` (e.g., `imaging/_tags.py`) are private.
- Use `from __future__ import annotations`, frozen dataclasses for immutable contracts, and keyword-only options (`*, ...`) for optional flags.
- Document every public module, class, function, and method using NumPy-style docstrings that explicitly state units, coordinate systems, and axis order.
- Raise explicit exceptions from `pynumbra.errors` (`InputError`, `MissingMetadataError`, `UnsupportedInputError`, `GeometryError`, `SeriesSelectionError`, `ContractViolationError`).
- Keep `pyproject.toml` Ruff (`E,F,W,I,UP,B,SIM,NPY,PT,RUF,D,N`) and strict Pyright (`strict = ["src"]`) clean. Any `# pyright: ignore[rule]` must include a justification comment.

## 3. Scientific Validation & Integrity Rules

- **Fail loudly on invalid or unsupported inputs.** Never silently guess orientation, slice order, units, or missing metadata, and never silently coerce malformed DICOM data.
- **Never infer orientation or axis semantics from array shape.** Always carry explicit `SpatialGeometry` with documented `axes`, `affine`, `coordinate_system` (`"LPS"` or `"RAS"`), and `"mm"` units.
- **Never fabricate** model representations, gradients, attributions, spatial geometry, clinical outputs, test results, or unimplemented features.
- Analytical expected values come first: verify geometry and intensity calculations against independent hand-derived or analytical ground truth, and cross-validate against trusted reference tools (`tests/reference/` with SimpleITK) where practical.

## 4. Data Handling, Privacy, and Institutional Boundaries

- **Public or synthetic data only.** Never commit patient data, protected health information (PHI), `.dcm` files, `.nii`/`.nrrd`/`.mha` volumes, model weights, or credentials. `.gitignore` blocks common imaging/weight formats.
- **No raw identifiers in exported outputs.** Summaries, CLI output, and manifests must never emit `PatientName`, `PatientID`, dates, `InstitutionName`, `ReferringPhysicianName`, `AccessionNumber`, study/series descriptions, raw file paths, or DICOM UIDs.
- Maintain strict separation between: (1) general-purpose PyNumbra core, (2) public research extensions, (3) disease-specific research projects, (4) institutional clinical datasets, and (5) institutional models/integrations. Never couple core PyNumbra to private institutional clinical infrastructure, datasets, or proprietary models.

## 5. Reproducibility

- Manifests and synthetic outputs must be deterministic across runs (no wall-clock timestamps inside canonical `CaseManifest` JSON; deterministic `generate_uid` seeds and atomic `os.replace` writes).
- Record software versions, tolerances, processing lineage, and SHA-256 fingerprints for inputs and derived arrays.

## 6. Dependency & Licensing Rules

- Apache-2.0 is the provisional project license (see `LICENSE` and `docs/project/ip-and-boundaries.md`).
- **Do not add new runtime dependencies without an ADR** and an update to `docs/architecture/dependency-strategy.md`.
- Keep core lightweight (`numpy`, `pydicom`). Heavyweight ML, radiotherapy, or visualization frameworks belong only in future optional extras.
- Never add GPL/AGPL packages as required dependencies.
- Never copy third-party code into the repository without verified provenance, license compatibility review, and attribution.

## 7. Testing & Documentation Standards

- Separate tests under `tests/unit/`, `tests/scientific/`, `tests/contracts/`, `tests/integration/`, and `tests/reference/`.
- Never write execution-only tests that fail to verify scientific or contract outputs.
- Document new scientific methods under `docs/methods/`, irreversible or major design choices as ADRs under `docs/adr/`, and user-visible changes in `CHANGELOG.md` under `[Unreleased]`.

## 8. Explicit Scope Boundaries

Unless specifically scoped by an approved plan, do not add speculative empty packages, full web frontends, custom imaging viewers, clinical diagnostic models, dose-prediction pipelines, or institutional integrations.

## 9. Required Checks Before Declaring Work Complete

Run and verify all of the following (no fabricated results):

```sh
uv run ruff check .
uv run ruff format --check .
uv run pyright
uv run pytest --cov --cov-report=term-missing
PYNUMBRA_REQUIRE_REFERENCE=1 uv run pytest tests/reference
```

For packaging changes, also build (`uv build`), run `uv run twine check --strict dist/*`, `uv run python scripts/check_dist.py dist`, and `python3 scripts/verify_wheel.py --dist dist --python 3.11`.

## 10. Git & Publishing Rules

- **Never** push, merge into `main`/`master`, tag, create a GitHub release, publish to PyPI/TestPyPI, or modify repository/organization settings without explicit owner approval.
- Local commits on dedicated feature or roadmap branches are allowed and encouraged to record verified, auditable units of work. Do not commit directly to `main`/`master` unless explicitly asked, and avoid destructive Git operations (`reset --hard`, `clean -fd`, `checkout --`).
