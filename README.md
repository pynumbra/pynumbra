<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/_static/logo-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/_static/logo-light.svg">
  <img alt="PyNumbra" src="docs/_static/logo-light.svg" width="280">
</picture>

[![CI](https://github.com/pynumbra/pynumbra/actions/workflows/ci.yml/badge.svg)](https://github.com/pynumbra/pynumbra/actions/workflows/ci.yml)
[![Docs](https://img.shields.io/badge/docs-docs.pynumbra.org-0A7EA4?logo=readthedocs&logoColor=white)](https://docs.pynumbra.org/)
[![Version](https://img.shields.io/badge/version-0.1.0.dev0%20(pre--release)-orange)](CHANGELOG.md)
[![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13%20%7C%203.14%20%7C%203.15-blue)](pyproject.toml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-green)](LICENSE)
[Licences and notices](docs/architecture/dependency-strategy.md)

**Model-agnostic scientific software infrastructure for biomedical AI research.**

> **Research Use Only — Pre-Alpha (`0.1.0.dev0`):** PyNumbra is **not** a medical device, clinical diagnostic tool, or treatment planning system, and is **not** validated for clinical use. It has not yet been published to PyPI.

## Scientific Purpose & Scope

PyNumbra separates framework-independent spatial data contracts, validated medical image ingestion, capability-negotiated model execution, controlled scientific interventions, cohort evaluation, and reproducible provenance manifests from downstream ML frameworks and viewers. Its design philosophy emphasizes mathematical correctness, explicit coordinate conventions, failing loudly on invalid/unsupported geometry or capabilities, and privacy-conscious artifact tracking.

### Currently Implemented (`0.1.0.dev0`)

- **Core contracts (`pynumbra.core`):** `SpatialGeometry`, `GeometryTolerance`, `SpatialImage`, `ProcessingStep`, `CaseRef`, `Finding`, `CaseRecord` (with `lesion_id` / `patient_stratify_labels`), `SplitAssignment`, `group_split_cases`, `FeatureTable` (incl. `combat_harmonize` / `CombatParameters`), `MultimodalCase`, `TimepointRecord`, `LongitudinalSeries`, `ClinicalDocument`, `EvidenceSpan`, `ExtractedClaim`, `ExtractionRecord`, `compute_displacement_jacobian`, `evaluate_registration_qc`, `lps_to_ras_points`, `compute_dvh` / `DVHResult`, `AffineTransform`, `resample_image`, `warp_image_dvf`, radiobiology (`compute_bed`, `compute_eqd2`, `accumulate_eqd2_doses`, `DoseConstraint`, `evaluate_dose_constraints`), AAPM TG-263 ROI auditing (`audit_tg263_names`, `map_roi_names`), and IBSI-aligned 3D radiomics (`extract_radiomics_features`, `RadiomicsResult`) with explicit `("slice", "row", "column")` axis order and DICOM LPS coordinates (mm).
- **Artifact provenance (`pynumbra.artifacts`):** Canonical SHA-256 file and array hashing, runtime environment capture, deterministic identifier-free `CaseManifest` and `RunManifest` (`cache_key()`, status tracking) JSON export with atomic writes.
- **Multi-modality DICOM, RT, SEG & Slicer interchange (`pynumbra.imaging`):** Directory series discovery (`discover_dicom_series`), physical CT and multi-modality loaders (`load_ct_series`, `load_mr_series`, `load_pet_series`, `load_cbct_series`, `DicomVolumeSeries`), DICOM-RT & binary `SEG` loaders (`load_rtdose`, `load_rtstruct`, `load_rtplan`, `load_dicom_seg`), modality-agnostic RT alignment & 3D Slicer export (`align_rt_volume`, `align_rt_case`, `export_for_slicer(..., extra_maps=...)`), public benchmark dataset parsers (`load_cbioportal_study_json`, `load_openkbp_case_csv`), optional NIfTI-1 I/O (`save_nifti`, `load_nifti`, `[nifti]` extra), optional TCIA/IDC manifest download (`[tcia]` extra), and deterministic synthetic CT phantoms.
- **Model contracts & introspection (`pynumbra.models`):** `ModelSpec`, `ModelCapability`, `PredictionBundle`, `TargetSpec`, capability negotiation (`CapabilityError`), `CallableModelAdapter`, optional `PyTorchModelAdapter` (`[torch]` extra) with safe `load_torch_state_dict` / `PyTorchModelAdapter.from_state_dict` (`weights_only=True`, SHA-256 provenance), selective forward hooks, target gradients, and runtime executed graph tracing (`trace_executed_graph`, `ExecutedGraph`), optional `ScikitLearnModelAdapter` (`[sklearn]` extra), and optional `MonaiSlidingWindowAdapter` (`[monai]` extra).
- **Evaluation, deep diagnostics, plotting & Studio (`pynumbra.evaluation`, `pynumbra.analysis`, `pynumbra.viz`, `pynumbra.studio`):** 3D segmentation metrics (Dice, Surface Dice, HD95, ASD, `added_path_length_mm`, volume error, spatial error maps), 3D dose-prediction, Gamma QA & DVH errors (`evaluate_dose_prediction`, `build_dose_difference_map`, `compute_gamma_index`), QC-gated longitudinal change (`evaluate_longitudinal_change`), binary classification (`evaluate_classification`), decision curve analysis (`decision_curve_analysis`), right-censored survival & competing risks (`evaluate_survival`, `evaluate_competing_risks`), external multi-site validation (`evaluate_external_validation`), clinical NLP span auditing & inter-rater agreement (`evaluate_structured_extraction`, `compute_inter_rater_agreement`), reference-fit PCA & debiased CKA (`fit_reference_pca`, `linear_cka`, `rbf_cka`), bootstrap-ARI failure discovery (`discover_failure_modes`), patient-clustered bootstrap `CohortResult`, Integrated Gradients, controlled spatial occlusion, `diagnose_layer_channels`, `run_channel_ablation`, `compare_model_adapters`, `run_modality_ablation`, BALD ensemble uncertainty, ECE/Brier calibration, AURC risk-coverage curves, optional lazy `[viz]` plotting (`plot_orthogonal_slices`, `plot_dvh_curves`, `plot_decision_curve`), and zero-dependency localhost **PyNumbra Studio** (`StudioSession`, `StudioWorkspace` with `register_adapter`, `evaluate_active_model`, `export_case_for_slicer`, multi-case cohort append, DICOM `SEG`/multi-mask MPR, and localhost-only `save-session`/`export-slicer` routes, `create_studio_server`, `serve_studio`).
- **CLI (`pynumbra`):** `discover`, `ct inspect`, `ct phantom`, `ct export-nifti`, `rt inspect-dose`, `rt inspect-struct`, `rt inspect-plan`, `rt dvh`, `rt export-slicer`, `tcia download`, and `studio` (`--demo`, `--session`, `--dicom-dir`, `--series`, `--seg-series`, `--recursive`, `--case-id`, `--cbioportal`, `--cohort-csv`, `--time-col`, `--event-col`, `--label-col`, `--score-col`, `--subgroup-col`, `--patient-col`, `--time-unit`, `--export-demo`, `--host`, `--port`, `--open-browser`).

### Long-Term Scope & Planned Ecosystem (Roadmap Highlights)

While radiation oncology and volumetric CT/RT represent the first implemented vertical, PyNumbra is architected to support biomedical AI research broadly (see [Roadmap](ROADMAP.md) and [Requirements](docs/architecture/requirements.md)):

- **Additional Modalities & Multi-Omics (*Planned*):** DICOM `REG` registration objects, full 4D/longitudinal DICOM ingestion pipelines, expanded radiomics/multi-omics benchmark suites (`PyRadiomics` optional adapter, IBSI stability benchmarks), and future digital pathology (WSI) and physiological time series (EEG/ECG) with first-class missing modalities (core MR/PET/CBCT/SEG loaders, IBSI-aligned 3D radiomics, ComBat harmonization, and `MultimodalCase`/`FeatureTable`/`load_cbioportal_study_json` are implemented).
- **Multi-Family & Multi-Axis Models (*Planned*):** `nnU-Net v2`, `XGBoost`, `SHAP`, survival frameworks, `Transformers`/LLMs, `ONNX`/remote callables, and multi-head / multi-omic fusion adapters (complementing existing `PyTorchModelAdapter`, `ScikitLearnModelAdapter`, and `MonaiSlidingWindowAdapter`).
- **Deep Model Exploration & PyNumbra Studio (`v0.6` Core + `m01`–`m04` Implemented):** Executed computation graph inspection (`trace_executed_graph`), channel diagnostics/ablations (`diagnose_layer_channels`, `run_channel_ablation`), checkpoint comparison (`compare_model_adapters`), safe `weights_only=True` checkpoint loading (`load_torch_state_dict`), external adapter registration, live cohort evaluation provenance, DICOM `SEG`/multi-mask MPR switching, multi-case DICOM cohort append, 3D Slicer bundle export (`export_case_for_slicer`, `pynumbra rt export-slicer`), and localhost `pynumbra studio` over Python artifacts.

### Supported DICOM CT Subset & Explicit Exclusions

- **Supported:** Conventional single-frame CT Image Storage (`1.2.840.10008.5.1.4.1.1.2`), `MONOCHROME2`, 16-bit integer pixels, uncompressed little-endian or RLE Lossless transfer syntaxes, uniform collinear stacks of `>= 2` slices, linear `RescaleSlope`/`RescaleIntercept` with `RescaleType` absent or `"HU"`.
- **Rejected explicitly:** Enhanced/multiframe CT, compressed JPEG/JPEG2000 syntaxes, non-HU `RescaleType`, `ModalityLUTSequence`, gantry-tilt shear, irregular/duplicate slice positions, inconsistent dimensions/orientation/spacing/FrameOfReference, single-slice stacks, and mixed ambiguous CT series.

## Installation (From Source)

PyNumbra targets Python 3.11+ and is managed with [`uv`](https://docs.astral.sh/uv/) (PyPI release pending):

```sh
git clone https://github.com/pynumbra/pynumbra.git
cd pynumbra
uv sync --group reference --extra tcia
```

### Optional Extras Matrix

PyNumbra's core installs only `numpy` and `pydicom` (including zero-dependency **PyNumbra Studio**, which runs out of the box with no extra web framework install; installing `--extra torch` unlocks live PyTorch 3D CNN neural explorer introspection and layer hooks).

| Extra | Packages | Unlocks |
| --- | --- | --- |
| `nifti` | `nibabel>=5.0` | NIfTI-1 I/O (`save_nifti`, `load_nifti`) and 3D Slicer bundle export |
| `torch` | `torch>=2.4` | `PyTorchModelAdapter`, `weights_only=True` checkpoint loading, Studio live neural hooks |
| `sklearn` | `scikit-learn>=1.5` | `ScikitLearnModelAdapter` for tabular/multi-omic estimators |
| `monai` | `monai>=1.4`, `torch>=2.4,<2.16` | `MonaiSlidingWindowAdapter` for tiled 3D sliding-window inference |
| `tcia` | `tcia-data-retriever>=0.1` | `.tcia` manifest downloads via `pynumbra tcia download` |
| `viz` | `matplotlib>=3.8` | Lazy plotting helpers (`plot_orthogonal_slices`, `plot_dvh_curves`, `plot_decision_curve`) |

Combine any extras with `uv sync --extra nifti --extra torch --extra sklearn --extra monai --extra tcia --extra viz`.

## Functional Quickstart

### CLI Example

```sh
uv run pynumbra ct phantom /tmp/pynumbra_demo
uv run pynumbra discover /tmp/pynumbra_demo
uv run pynumbra ct inspect /tmp/pynumbra_demo --case-id DEMO-001 --manifest /tmp/demo.manifest.json

# Or work directly with a TCIA manifest (.tcia, .csv, .tsv, .xlsx, .s5cmd, .json/.jsonld):
uv run pynumbra discover /path/to/cohort_manifest.csv

# Launch PyNumbra Studio directly (upload DICOM/session, switch presets, explore live models):
uv run pynumbra studio --open-browser
uv run pynumbra studio --demo
uv run pynumbra studio --dicom-dir /tmp/pynumbra_demo --recursive
# (Optional: pass --seg-series <series_key_or_uid> to select a specific SEG, or --seg-series none to skip)
# Or launch directly on a pan-cancer cBioPortal JSON or CSV cohort:
uv run pynumbra studio --cbioportal /path/to/hnsc_tcga_sample.json
uv run pynumbra studio --cohort-csv /path/to/cohort.csv --time-col os_months --event-col os_event

# Export an aligned 3D Slicer NIfTI-1 bundle with an identifier-free manifest:
uv run pynumbra rt export-slicer /tmp/pynumbra_demo --out /tmp/slicer_bundle --case-id DEMO-001
```

### Attach Your Own Checkpoint in Studio (Python, `weights_only=True`)

PyNumbra Studio never accepts pickled model uploads over HTTP. Register your own checkpoint directly in Python and launch Studio:

```python
from pynumbra.models.contracts import ModelTask
from pynumbra.models.pytorch import PyTorchModelAdapter
from pynumbra.studio import StudioWorkspace, build_demo_session, serve_studio

adapter = PyTorchModelAdapter.from_state_dict(
    MySegmentationNet(),
    "path/to/weights.pt",  # enforces weights_only=True + SHA-256
    name="my_segnet_v1",
    task=ModelTask.SEGMENTATION,
    output_name="foreground_prob",
    output_kind="probabilities",
)
ws = StudioWorkspace(build_demo_session())
ws.register_adapter("my_segnet_v1", adapter, set_active=True)
serve_studio(ws, open_browser=True)
```

### Python API Example

```python
import tempfile
from pathlib import Path

from pynumbra import CaseRef, build_case_manifest, load_ct_series, write_manifest
from pynumbra.imaging import SyntheticCTSpec, write_synthetic_ct_series

with tempfile.TemporaryDirectory() as tmp:
    dicom_dir = Path(tmp) / "ct"
    write_synthetic_ct_series(dicom_dir, spec=SyntheticCTSpec(shape=(8, 32, 32)))
    ct = load_ct_series(dicom_dir)
    print(ct.image.geometry.shape, ct.image.geometry.spacing, ct.image.geometry.orientation_codes)
    manifest = build_case_manifest(ct, case=CaseRef(case_id="DEMO-001", timepoint="tp0"))
    write_manifest(manifest, Path(tmp) / "case.manifest.json")
```

See [`examples/inspect_synthetic_ct.py`](examples/inspect_synthetic_ct.py) for a standalone script, or browse the [Examples & Interactive Notebooks Guide](examples/README.md) to run the self-paced curriculum Jupyter notebooks (`01`–`14`).

### Multi-Site Reliability Audits & Reporting (`ADR-0022`–`0024`)

Run reproducible, identifier-free multi-site audits directly from the CLI or inspect them live inside **PyNumbra Studio** (`pynumbra studio --demo`):

```sh
pynumbra audit signal --demo
pynumbra audit calibration --demo --method platt
pynumbra audit cohort --demo --format markdown
pynumbra audit report --demo --out-dir ./audit_out
```

## Architecture Overview

```text
core (stdlib + numpy + errors)
  ^
artifacts (core + stdlib + numpy)
  ^
imaging (core + artifacts + pydicom)     models (core + artifacts + lazy ML)
  |                                        ^
  |                     +------------------+------------------+
  |                     |                                     |
  |             evaluation (core + artifacts + models)   analysis (core + artifacts + models)
  |                     ^                                     ^
  |                     +--------+----------------------------+
  |                              |
  |        viz (core + evaluation + lazy matplotlib)   studio (core + artifacts + models
  |                              |                             + evaluation + analysis + stdlib HTTP)
  +------------------------------+----------------------------+
                                 ^
                   cli (argparse presentation layer)
```

`core`, `artifacts`, `models`, `evaluation`, `analysis`, `viz`, and `studio` never import `pydicom` or `imaging/`. Heavyweight ML, NIfTI, TCIA, and plotting frameworks are loaded lazily only inside optional extras. See [Architecture Overview](docs/architecture/overview.md), [Coordinate Conventions](docs/architecture/coordinate-conventions.md), and [ADRs](docs/adr/README.md).

## Development & Checks

```sh
uv run ruff check .
uv run ruff format --check .
uv run pyright
uv run pytest --cov --cov-report=term-missing
PYNUMBRA_REQUIRE_REFERENCE=1 uv run pytest tests/reference
```

## Documentation & Contributing

- [Documentation Site (Sphinx)](https://docs.pynumbra.org/)
- [Documentation Index](docs/README.md)
- [Examples & Interactive Notebooks](examples/README.md)
- [Roadmap](ROADMAP.md)
- [Contributing Guidelines](CONTRIBUTING.md)
- [Security Policy](SECURITY.md)
- [Citation Metadata](CITATION.cff)

Licensed under [Apache-2.0](LICENSE) (see [IP & Institutional Boundaries](docs/project/ip-and-boundaries.md)).
