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

- **Core contracts (`pynumbra.core`):** `SpatialGeometry`, `GeometryTolerance`, `SpatialImage`, `ProcessingStep`, `CaseRef`, `Finding`, `CaseRecord`, `SplitAssignment`, `group_split_cases`, `FeatureTable`, `MultimodalCase`, `TimepointRecord`, `LongitudinalSeries`, `ClinicalDocument`, `EvidenceSpan`, `ExtractedClaim`, `ExtractionRecord`, `compute_displacement_jacobian`, `evaluate_registration_qc`, `lps_to_ras_points`, `compute_dvh` / `DVHResult`, `AffineTransform`, and `resample_image` with explicit `("slice", "row", "column")` axis order and DICOM LPS coordinates (mm).
- **Artifact provenance (`pynumbra.artifacts`):** Canonical SHA-256 file and array hashing, runtime environment capture, deterministic identifier-free `CaseManifest` and `RunManifest` (`cache_key()`, status tracking) JSON export with atomic writes.
- **DICOM CT, RT & Slicer interchange (`pynumbra.imaging`):** Directory series discovery (`discover_dicom_series`), physical CT loading (`load_ct_series`), DICOM-RT loaders (`load_rtdose`, `load_rtstruct`, `load_rtplan`), reusable RT alignment (`align_rt_case`, `export_for_slicer`), optional NIfTI-1 I/O (`save_nifti`, `load_nifti`, `[nifti]` extra), optional TCIA/IDC manifest download (`[tcia]` extra), and deterministic synthetic CT phantoms.
- **Model contracts & introspection (`pynumbra.models`):** `ModelSpec`, `ModelCapability`, `PredictionBundle`, `TargetSpec`, capability negotiation (`CapabilityError`), `CallableModelAdapter`, optional `PyTorchModelAdapter` (`[torch]` extra) with selective forward hooks, target gradients, and runtime executed graph tracing (`trace_executed_graph`, `ExecutedGraph`), optional `ScikitLearnModelAdapter` (`[sklearn]` extra), and optional `MonaiSlidingWindowAdapter` (`[monai]` extra).
- **Evaluation, deep diagnostics & Studio (`pynumbra.evaluation`, `pynumbra.analysis`, `pynumbra.studio`):** 3D segmentation metrics (Dice, Surface Dice, HD95, ASD, volume error, spatial error maps), 3D dose-prediction & DVH errors (`evaluate_dose_prediction`, `build_dose_difference_map`), QC-gated longitudinal change (`evaluate_longitudinal_change`), binary classification (`evaluate_classification`), right-censored survival (`evaluate_survival`), external multi-site validation (`evaluate_external_validation`), clinical NLP span auditing (`evaluate_structured_extraction`), reference-fit PCA & debiased CKA (`fit_reference_pca`, `linear_cka`, `rbf_cka`), bootstrap-ARI failure discovery (`discover_failure_modes`), patient-clustered bootstrap `CohortResult`, Integrated Gradients, controlled spatial occlusion, `diagnose_layer_channels`, `run_channel_ablation`, `compare_model_adapters`, `run_modality_ablation`, BALD ensemble uncertainty, ECE/Brier calibration, AURC risk-coverage curves, and optional zero-dependency read-only local **PyNumbra Studio** (`StudioSession`, `create_studio_server`, `serve_studio`).
- **CLI (`pynumbra`):** `discover`, `ct inspect`, `ct phantom`, `ct export-nifti`, `rt inspect-dose`, `rt inspect-struct`, `rt inspect-plan`, `rt dvh`, `tcia download`, and `studio` (`--demo`, `--session`, `--export-demo`).

### Long-Term Scope & Planned Ecosystem (Roadmap Highlights)

While radiation oncology and volumetric CT/RT represent the first implemented vertical, PyNumbra is architected to support biomedical AI research broadly (see [Roadmap](ROADMAP.md) and [Requirements](docs/architecture/requirements.md)):

- **Additional Modalities & Multi-Omics (*Planned*):** Multi-parametric MRI, PET (SUV), CBCT, longitudinal/4D studies, clinical/tabular EHR variables, IBSI radiomics, **genomics & multi-omics** (transcriptomics, mutations, CNV, methylation, radiogenomics), clinical text/LLMs, and future digital pathology (WSI) and physiological time series (EEG/ECG) with first-class missing modalities.
- **Multi-Family & Multi-Axis Models (*Planned*):** `nnU-Net v2`, `XGBoost`, survival frameworks, `Transformers`/LLMs, `ONNX`/remote callables, and multi-head / multi-omic fusion adapters (complementing existing `PyTorchModelAdapter`, `ScikitLearnModelAdapter`, and `MonaiSlidingWindowAdapter`).
- **Deep Model Exploration & PyNumbra Studio (`v0.6` Core Implemented):** Executed computation graph inspection (`trace_executed_graph`), channel diagnostics/ablations (`diagnose_layer_channels`, `run_channel_ablation`), checkpoint comparison (`compare_model_adapters`), and read-only local `pynumbra studio --demo` over Python artifacts.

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

(`--extra tcia` installs the optional `tcia-data-retriever` package for `.tcia` manifest downloads.)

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
uv run pynumbra studio --dicom-dir /tmp/pynumbra_demo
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

See [`examples/inspect_synthetic_ct.py`](examples/inspect_synthetic_ct.py) for a standalone script, or browse the [Examples & Interactive Notebooks Guide](examples/README.md) to run the self-paced curriculum Jupyter notebooks (`01`–`13`).

## Architecture Overview

```text
core (stdlib + numpy + errors)
  ^
artifacts (core + stdlib + numpy)
  ^
imaging (core + artifacts + pydicom)     models (core + artifacts + lazy ML)
  |                                        ^
  |                                      evaluation & analysis (core + artifacts + models)
  +----------------------------------------+
                      ^
                cli (argparse presentation layer)
```

`core` and `artifacts` never import `pydicom`, ML frameworks, or GUI toolkits. See [Architecture Overview](docs/architecture/overview.md), [Coordinate Conventions](docs/architecture/coordinate-conventions.md), and [ADRs](docs/adr/README.md).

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
