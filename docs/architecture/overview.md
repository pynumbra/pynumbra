# Architecture Overview

PyNumbra is organized as a modular, Python-first, local-first scientific library with strict dependency layering and thin presentation interfaces.

## Intended Research Workflow

```text
Data ingestion -> canonical data contracts -> preprocessing with transform lineage
  -> model adapter -> typed prediction bundle -> task semantics
  -> scientific analysis / interventions -> cohort evaluation -> reproducible artifacts
```

PyNumbra now covers Phase 1 (medical imaging, DICOM-RT/DVH, spatial resampling, NIfTI/3D Slicer interchange) and the initial Phase 2 model/split contracts (`core.splits`, `models.contracts`, `CallableModelAdapter`, and optional `PyTorchModelAdapter`). Additional subpackages are introduced only when concrete requirements and tests warrant them.

## Implemented Package Layout & Layering

```text
src/pynumbra/
  __init__.py          # Public API re-exports and __version__
  __main__.py          # python -m pynumbra entry point
  py.typed             # PEP 561 marker
  errors.py            # PyNumbraError exception hierarchy
  core/                # Framework-independent data contracts (stdlib + numpy + errors)
    identity.py        # CaseRef (pseudonymous identifiers)
    splits.py          # CaseRecord, SplitAssignment, group_split_cases (patient-level splits)
    findings.py        # Finding (structured non-fatal diagnostics)
    geometry.py        # SpatialGeometry, GeometryTolerance, lps_to_ras_points
    image.py           # SpatialImage, ProcessingStep
    transforms.py      # AffineTransform
    resampling.py      # resample_image (mask NN guardrail + lineage)
    dvh.py             # DVHResult, compute_dvh
  artifacts/           # Provenance & manifests (core + errors + stdlib + numpy)
    hashing.py         # sha256_file, sha256_array, aggregate_sha256
    environment.py     # software_environment, package_version
    manifest.py        # CaseManifest, write_manifest
  imaging/             # DICOM CT/RT ingestion & interchange (core + artifacts + pydicom)
    _tags.py           # Private validated DICOM tag accessors
    dicom_discovery.py # discover_dicom_series, SeriesDiscovery, DicomSeriesSummary
    dicom_geometry.py  # Pure NumPy orientation, sorting, and affine builders
    ct.py              # load_ct_series, CTSeries, build_case_manifest
    rt.py              # RTDose, RTPlan, RTStruct, load_rtdose/rtplan/rtstruct
    nifti.py           # Lazy nibabel NIfTI-1 interchange (nifti extra)
    tcia.py            # Lazy tcia-data-retriever wrapper (tcia extra)
    pipeline.py        # align_rt_case, export_for_slicer
    synthetic.py       # SyntheticCTSpec, build_synthetic_ct_datasets, write_synthetic_ct_series
  models/              # Model contracts & adapters (core + artifacts + errors + numpy; lazy ML)
    contracts.py       # ModelSpec, ModelCapability, PredictionBundle, TargetSpec, summaries
    callable.py        # CallableModelAdapter (pure-Python prediction-only)
    pytorch.py         # PyTorchModelAdapter (lazy torch extra; hooks & autograd)
  cli/                 # Thin argparse CLI (may import all internal modules)
    main.py
```

### Enforced Dependency Rules

Verified automatically by [`tests/unit/test_architecture.py`](../../tests/unit/test_architecture.py):

- `core/` must not import `pydicom`, `artifacts/`, `imaging/`, `cli/`, ML frameworks, or UI libraries.
- `artifacts/` must not import `pydicom`, `imaging/`, `cli/`, ML frameworks, or UI libraries.
- `imaging/` may import `core/`, `artifacts/`, `errors`, `numpy`, and `pydicom`.
- `models/` may import `core/`, `artifacts/`, `errors`, and `numpy`; must not import `pydicom` or `imaging/`.
- No module in `src/pynumbra/` may have top-level or static imports of PyTorch, MONAI, TensorFlow, SimpleITK, nibabel, or GUI/web frameworks (optional extras load lazily inside functions via `importlib`).

## Public vs. Private API

- **Public API:** Symbols listed in `__all__` of `pynumbra` and its subpackages (`pynumbra.core`, `pynumbra.artifacts`, `pynumbra.imaging`, `pynumbra.cli`, `pynumbra.errors`).
- **Internal implementation details:** Modules or helpers prefixed with `_` (such as `pynumbra.imaging._tags`). Optional configuration arguments use keyword-only parameters (`*, ...`).

## Future Extension Boundaries & Capability Negotiation (Proposed)

As curriculum milestones progress, new modules (`rt`, `data`, `models`, `tasks`, `inspect`, `explain`, `intervene`, `uncertainty`, `evaluate`, `discover`, `plugins`) will sit outside `core/` and depend on core contracts and optional extras.

- **Capability negotiation (ADR-0007):** "Model-agnostic" means sharing a common contract with explicit capability declarations rather than assuming every model supports introspection. A prediction-only adapter (e.g., black-box callable or ONNX) will explicitly reject requests for gradients or internal activations instead of fabricating outputs.
- **Criteria for introducing new packages:** Add a new subpackage only when two concrete adapters/tasks or a verified curriculum milestone require it, backed by an ADR and independent tests.
