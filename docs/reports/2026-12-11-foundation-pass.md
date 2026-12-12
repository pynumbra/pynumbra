# PyNumbra Foundation Pass Report (2026-12-11)

## 1. Initial Repository State

At audit start (`2026-12-11`):
- Local directory: `~/Projects/pynumbra`, branch `main` tracking `origin/main` (`https://github.com/pynumbra/pynumbra.git`, public visibility, SPDX `Apache-2.0`).
- Commit history: single commit `649ff37 Initial commit` by `Amir Mina <23126870+amirmina@users.noreply.github.com>` containing only `LICENSE` (201 lines, Apache-2.0).
- Untracked files from prior `uv init --lib`: `.python-version` (`3.11`), empty `README.md` (0 bytes), `pyproject.toml` (`version = "0.1.0"`, `numpy>=2.4.6`, `pydicom>=3.0.2`, `uv_build`, dev group `build`, `pyright`, `pytest`, `pytest-cov`, `ruff`, `twine`), `src/pynumbra/__init__.py` (template `hello()`), `src/pynumbra/py.typed`, and `uv.lock`.
- `https://pynumbra.org` did not respond to HTTP probe; omitted from package metadata.

## 2. Completed Work

- **Packaging & tooling:** Updated `pyproject.toml` (`0.1.0.dev0`, PEP 639 `license = "Apache-2.0"`, relaxed `numpy>=2.0`, `pydicom>=3.0`, added `reference = ["simpleitk>=2.5"]`, CLI entry point `pynumbra`, Ruff/Pyright/pytest/coverage config, `uv_build` sdist includes), added `.gitignore` with imaging/checkpoint guards, and ran `uv lock` + `uv sync --group reference`. Replaced the template `hello()` stub with real package exports.
- **Core contracts & errors:** Implemented `pynumbra.errors` (`PyNumbraError`, `InputError`, `MissingMetadataError`, `UnsupportedInputError`, `GeometryError`, `SeriesSelectionError`, `ContractViolationError`) and `pynumbra.core` (`CaseRef`, `Finding`, `GeometryTolerance`, `SpatialGeometry`, `lps_to_ras_points`, `ProcessingStep`, `SpatialImage`).
- **Artifacts:** Implemented `pynumbra.artifacts` (`sha256_file`, `sha256_array`, `aggregate_sha256`, `software_environment`, `CaseManifest`, atomic `write_manifest`).
- **DICOM CT vertical slice:** Implemented `pynumbra.imaging` (`_tags`, `discover_dicom_series`, pure-NumPy `dicom_geometry`, `load_ct_series`, `CTSeries`, `build_case_manifest`, deterministic `SyntheticCTSpec` phantom generator).
- **CLI & example:** Implemented `pynumbra.cli` (`--version`, `discover`, `ct inspect`, `ct phantom`) and `examples/inspect_synthetic_ct.py`.
- **Testing & scripts:** Built five test suites (`tests/unit`, `tests/scientific`, `tests/contracts`, `tests/integration`, `tests/reference`) plus `scripts/verify_wheel.py`, `scripts/check_dist.py`, and `scripts/check.sh`.
- **CI, release & governance docs:** Added `.github/workflows/ci.yml`, `.github/workflows/release.yml`, issue/PR templates, `README.md`, `AGENTS.md` (canonical; Antigravity reads `AGENTS.md` natively, so no duplicate rules file was created), `CITATION.cff`, `CHANGELOG.md`, `CONTRIBUTING.md`, `GOVERNANCE.md`, `SECURITY.md`, `ROADMAP.md`, `docs/architecture/*`, `docs/adr/0001`–`0011`, `docs/methods/*`, `docs/tutorials/01-dicom-ct-geometry.md`, and `docs/project/*`.

## 3. Final Repository Structure

```text
pynumbra/
  .github/
    ISSUE_TEMPLATE/{bug_report.yml,feature_request.yml,config.yml}
    workflows/{ci.yml,release.yml}
    pull_request_template.md
  docs/
    README.md, development.md
    adr/{README.md,template.md,0001..0011*.md}
    architecture/{overview,requirements,coordinate-conventions,case-manifest,dependency-strategy,provenance-conventions}.md
    methods/{README,dicom-ct-series-loading}.md
    project/{ip-and-boundaries,private-records-checklist,release-process}.md
    reports/2026-12-11-foundation-pass.md
    tutorials/01-dicom-ct-geometry.md
  examples/{README.md,inspect_synthetic_ct.py}
  scripts/{check.sh,check_dist.py,verify_wheel.py}
  src/pynumbra/
    __init__.py, __main__.py, py.typed, errors.py
    core/{__init__,findings,geometry,identity,image}.py
    artifacts/{__init__,environment,hashing,manifest}.py
    imaging/{__init__,_tags,ct,dicom_discovery,dicom_geometry,synthetic}.py
    cli/{__init__,main}.py
  tests/
    conftest.py
    fixtures/{__init__,dicom}.py
    unit/{test_architecture,test_artifacts,test_contracts}.py
    scientific/test_ct_geometry_and_rescale.py
    contracts/test_ct_rejections.py
    integration/test_cli_and_privacy.py
    reference/test_simpleitk_parity.py
  AGENTS.md, CHANGELOG.md, CITATION.cff, CONTRIBUTING.md, GOVERNANCE.md, LICENSE, ROADMAP.md, SECURITY.md, README.md, pyproject.toml, uv.lock, .gitignore, .python-version
```

## 4. Architectural Decisions and Rationale

Recorded in [`docs/adr/README.md`](../adr/README.md):
- **ADR-0001:** Python-first, local-first modular architecture with AST-enforced layering (`core` -> `artifacts` -> `imaging` -> `cli`).
- **ADR-0002:** Minimal runtime dependencies (`numpy`, `pydicom`), `simpleitk` isolated in `reference` group, `argparse` CLI, `uv`/`uv_build`.
- **ADR-0003:** `("slice", "row", "column")` voxel arrays paired with explicit 4x4 LPS affines (mm), never inferred from shape, with explicit LPS↔RAS conversions.
- **ADR-0004:** Deterministic, identifier-free `CaseManifest` JSON with SHA-256 digests and atomic writes.
- **ADR-0005:** `pydicom` for DICOM binary parsing/decoding + pure-NumPy geometry cross-checked against SimpleITK.
- **ADR-0006:** Five-tier scientific testing with analytical ground truth and runtime synthetic fixtures (no committed `.dcm` files).
- **ADR-0007:** Proposed capability-negotiated `ModelAdapter` / `TaskAdapter` / `AnalysisPlugin` boundaries (deferred until Phase 2).
- **ADR-0008 / 0009 / 0010 / 0011:** UI independence; research-use-only scope; five-tier institutional separation; stdlib frozen dataclasses for v0.1 contracts.

## 5. Open-Source Components Adopted, Deferred, or Rejected

- **Adopted (runtime):** `numpy` (`2.4.6` on py3.11 / `2.5.5` on py3.12+, BSD-3-Clause/permissive), `pydicom` (`3.0.2`, MIT).
- **Adopted (reference tests):** `simpleitk` (`2.5.8`, Apache-2.0) in `reference` dependency group.
- **Dev transitive note:** `twine` -> `keyring` -> `importlib-metadata 10.2.0` pulls `lazy-importer 0.1.0` (`Apache-2.0`), dev-only.
- **Deferred:** `scipy`, `nibabel`, `highdicom`, `MONAI`, `PyTorch`, `nnU-Net v2`, `Captum`, `SHAP`, `Quantus` (license unverified on GitHub API), `PyMedPhys`, `PyRadiomics`, `scikit-learn`, `MLflow`, `Zarr`, `Pydantic`, `pylibjpeg-openjpeg`/`python-gdcm`, `3D Slicer`/`SlicerRT` (external file interchange), `OHIF`/`Cornerstone3D`, `FiftyOne`.
- **Avoided in core / GPL isolated:** `scikit-survival` (`GPL-3.0-or-later`) and `pylibjpeg-libjpeg` (`GPLv3`) must never become required dependencies.
- **CodeVault:** CodeVault review deferred at owner request.

## 6. Scientific Methods Implemented

Documented in [`docs/methods/dicom-ct-series-loading.md`](../methods/dicom-ct-series-loading.md):
- Conventional single-frame CT Image Storage discovery (`stop_before_pixels=True, force=False`), refusing partial loads if unreadable files exist.
- Orthonormality check of `ImageOrientationPatient` (`X = IOP[:3]`, `Y = IOP[3:6]`) within `tolerance.orientation = 1e-4` without silent renormalization; slice normal `n = X x Y`.
- Physical sorting along `IPP . n`, duplicate-position rejection (`<= 0.01 mm`), global uniform-line spacing check (`|p_k - (p_0 + k*Delta)| <= 0.01 mm`), and perpendicular collinearity check (rejecting gantry-tilt shear).
- `("slice", "row", "column")` voxel-to-LPS affine `A[:, :3] = [Delta*n, PixelSpacing[0]*Y, PixelSpacing[1]*X]`.
- Per-slice linear HU rescaling `raw.astype(float64) * slope_k + intercept_k` into `float32`, rejecting non-HU `RescaleType` and `ModalityLUTSequence`, and flagging padding/thickness/instance-number diagnostics via `Finding`.

## 7. Tests Executed and Actual Results

All local checks ran after implementation and passed:
- `uv run ruff check .` -> `All checks passed!` (exit 0).
- `uv run ruff format --check .` -> `35 files left unchanged` (exit 0).
- `uv run pyright` -> `0 errors, 0 warnings, 0 informations` (exit 0).
- `uv run pytest --cov --cov-report=term-missing` (Python 3.11.18): **50 passed in 3.09s**, total branch coverage **91.52%** (`>=90%` threshold passed).
- `PYNUMBRA_REQUIRE_REFERENCE=1 uv run pytest tests/reference` (SimpleITK 2.5.8): **5 passed in 0.31s** (axial anisotropic, double oblique, shuffled, per-slice intercept, default phantom).
- `uv run --isolated --python 3.14 pytest --ignore=tests/reference` (Python 3.14.6): **45 passed in 2.45s**.
- Minimum-versions check (`--resolution lowest-direct` on Python 3.11.18, resolving `numpy==2.0.0`, `pydicom==3.0.0`): **45 passed in 2.40s**.
- `uvx cffconvert --validate -i CITATION.cff`: `Citation metadata are valid according to schema version 1.2.0.`
- `uvx --from actionlint-py actionlint`: exited 0 (no workflow syntax/type errors).
- *Note:* `zizmor` security workflow scan, local Python 3.13/3.15 matrix runs, and live GitHub Actions execution were not run locally (CI covers Linux/macOS/Windows across 3.11–3.15).

## 8. Packaging and Installation Verification

- `uv build` built `dist/pynumbra-0.1.0.dev0.tar.gz` and `dist/pynumbra-0.1.0.dev0-py3-none-any.whl`.
- `uv run twine check --strict dist/*`: both wheel and sdist `PASSED`.
- `uv run python scripts/check_dist.py dist`: `Distribution checks passed` (verified `py.typed`, `.dist-info/licenses/LICENSE`, `entry_points.txt`, sdist contents, and absence of caches/`.dcm`).
- `python3 scripts/verify_wheel.py --dist dist --python 3.11` and `--python 3.14`: both installed the wheel into a clean venv from a temp working directory, confirmed `pynumbra.__file__` resolved inside `site-packages/`, ran CLI smoke commands (`--version`, `ct phantom`, `discover`, `ct inspect --manifest`), and passed **45/45** non-reference tests.

## 9. Example Commands for the Owner

```sh
# Run all quality gates
./scripts/check.sh

# Generate a synthetic CT phantom, discover it, and inspect/export a manifest
uv run pynumbra ct phantom /tmp/pynumbra_demo
uv run pynumbra discover /tmp/pynumbra_demo
uv run pynumbra ct inspect /tmp/pynumbra_demo --case-id DEMO-001 --manifest /tmp/demo.manifest.json

# Run the standalone geometry walkthrough
uv run python examples/inspect_synthetic_ct.py
```

## 10. Remaining Limitations and Unresolved Risks

- **Supported DICOM scope:** Only conventional single-frame CT Image Storage with uncompressed little-endian or RLE Lossless syntaxes, uniform collinear spacing, and linear HU rescale is supported. Compressed JPEG/JPEG2000 syntaxes, Enhanced/multiframe CT, 4D/multiphase stacks, and gantry-tilt CT are explicitly rejected.
- **Missing end slices:** Geometry alone cannot detect a missing first or last slice (only advisory `InstanceNumber` gap warnings are emitted when present).
- **Python 3.11 support window:** `requires-python = ">=3.11"` is configured per existing setup, though NumPy 2.5+ and SciPy/scikit-learn/SHAP/Zarr have moved to `>=3.12` (SPEC 0). Revisit before `0.1.0`.
- **Deferred features:** `RTSTRUCT`/`RTDOSE`/`RTPLAN`, NIfTI export and RAS axis permutation, keyed-HMAC identifiers, content-addressed artifact store, SHA-pinning of GitHub Actions, optional `.github/dependabot.yml`, and 3D Slicer manual comparison (owner Week 1 exercise).
- **Unverified owner-side items:** `pynumbra.org` reachability, GitHub Private Vulnerability Reporting setting, PyPI/TestPyPI Trusted Publishing configuration, institutional IP/ownership review, author email choice in `pyproject.toml`.

## 11. Proposed Next Curriculum Task

After completing the Week 1 independent exercise in [`docs/tutorials/01-dicom-ct-geometry.md`](../tutorials/01-dicom-ct-geometry.md) (including 3D Slicer inspection and the `PixelSpacing`-swap experiment), proceed to **Week 2: `RTSTRUCT` / `RTDOSE` / `RTPLAN` import and analytical DVH verification**.

## 12. Release Readiness Assessment

**Not ready for immediate PyPI publication (`0.1.0.dev0` intentional).** Code, tests, packaging, and docs are in place for owner review, but publication requires: (1) owner diff review and Week 1 exercise completion, (2) IP/ownership, author-email, and license clearance, (3) bumping `0.1.0.dev0` -> `0.1.0` and updating `CHANGELOG.md`, and (4) configuring protected `testpypi`/`pypi` environments and Trusted Publishing.

## 13. Files Requiring Owner Review

1. `pyproject.toml` (author email `amm500@pitt.edu`, `requires-python = ">=3.11"`, `0.1.0.dev0`, licensing).
2. `CITATION.cff` (author name spelling, no ORCID/affiliation).
3. `docs/project/ip-and-boundaries.md` & `docs/project/private-records-checklist.md` (sanitized public boundaries; note institutional names/clinical concepts were intentionally omitted from public files).
4. `docs/architecture/dependency-strategy.md` & `docs/architecture/requirements.md`.
5. `CONTRIBUTING.md` (DCO vs. Apache-2.0 §5), `GOVERNANCE.md`, `SECURITY.md`, `.github/workflows/{ci,release}.yml` (major-tag vs SHA pinning).
6. `src/pynumbra/core/geometry.py`, `src/pynumbra/imaging/ct.py`, `docs/tutorials/01-dicom-ct-geometry.md`.

## 14. Git Diff and Status Summary

- Existing committed file (`LICENSE`) was untouched (`git diff` on tracked files is empty; `git diff --check` exited 0).
- All foundation work remains unstaged/uncommitted in the working tree (`??` paths in `git status --porcelain`): `.github/`, `.gitignore`, `.python-version`, `AGENTS.md`, `CHANGELOG.md`, `CITATION.cff`, `CONTRIBUTING.md`, `GOVERNANCE.md`, `README.md`, `ROADMAP.md`, `SECURITY.md`, `docs/`, `examples/`, `pyproject.toml`, `scripts/`, `src/`, `tests/`, `uv.lock`.
- **Suggested commit plan (when owner is ready):**
  1. `chore: configure packaging, tooling, CI, and project governance` (`.gitignore`, `.python-version`, `pyproject.toml`, `uv.lock`, `.github/`, `AGENTS.md`, `CITATION.cff`, `CHANGELOG.md`, `CONTRIBUTING.md`, `GOVERNANCE.md`, `ROADMAP.md`, `SECURITY.md`, `README.md`)
  2. `feat: implement core spatial contracts, artifact manifests, DICOM CT loader, and CLI` (`src/`, `examples/`, `scripts/`, `tests/`)
  3. `docs: add architecture specs, ADRs 0001-0011, method card, tutorial, and report` (`docs/`)
  - Include provenance note in commit descriptions (e.g., `Generated with AI-assisted development; reviewed by Amir Mina`).

## 15. Handoff for Next Development Agent

- **Read first:** [`AGENTS.md`](../../AGENTS.md), [`docs/adr/README.md`](../adr/README.md), and [`docs/architecture/overview.md`](../architecture/overview.md).
- **Current state:** `0.1.0.dev0` foundation pass is complete in the working tree (uncommitted by design). All 50 pytest checks, SimpleITK parity (5/5), Ruff, Pyright strict, Twine strict, and clean wheel installs (3.11, 3.14) passed.
- **Next scope:** Once the owner commits this foundation and completes Week 1, implement Week 2 (`RTSTRUCT`/`RTDOSE`/`RTPLAN` contracts + analytical DVH fixture tests) without breaking `core/` independence from `pydicom`.
