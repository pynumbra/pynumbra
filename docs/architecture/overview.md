# Architecture Overview

PyNumbra is organized as a modular, Python-first, local-first scientific library with strict dependency layering and thin presentation interfaces.

## Intended Research Workflow & Pillars

```text
Ingest & align (imaging + core.geometry) -> Execute (models) -> Inspect (hooks)
  -> Explain (analysis.attribution) -> Intervene (analysis.interventions)
  -> Quantify (evaluation + analysis.uncertainty) -> Provenance (artifacts.RunManifest)
```

Dependencies always point inward toward `core/` contracts, never from `core/` toward frameworks, viewers, or UI toolkits.

## Implemented Package Layout & Layering

```text
src/pynumbra/
  __init__.py          # Public API re-exports and __version__
  __main__.py          # python -m pynumbra entry point
  py.typed             # PEP 561 marker
  errors.py            # PyNumbraError exception hierarchy (incl. CapabilityError)
  core/                # Framework-independent data contracts (stdlib + numpy + errors)
    identity.py        # CaseRef (pseudonymous identifiers)
    splits.py          # CaseRecord, SplitAssignment, group_split_cases (patient-level splits)
    findings.py        # Finding (structured non-fatal diagnostics)
    geometry.py        # SpatialGeometry, GeometryTolerance, lps_to_ras_points
    image.py           # SpatialImage, ProcessingStep
    transforms.py      # AffineTransform
    resampling.py      # resample_image (mask NN guardrail + lineage)
    dvh.py             # DVHResult, compute_dvh
    tabular.py         # FeatureTable, MultimodalCase (missingness & leak-free standardization)
    text.py            # ClinicalDocument, EvidenceSpan, ExtractedClaim, ExtractionRecord
    longitudinal.py    # TimepointRecord, LongitudinalSeries, Jacobian & registration QC
  artifacts/           # Provenance & manifests (core + errors + stdlib + numpy)
    hashing.py         # sha256_file, sha256_array, aggregate_sha256
    environment.py     # software_environment, package_version
    manifest.py        # CaseManifest, write_json_atomic, write_manifest
    run_manifest.py    # RunManifest, cache_key, build_run_manifest, write_run_manifest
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
    graph.py           # ExecutedGraph, trace_executed_graph (runtime hooks + FX check)
    sklearn.py         # ScikitLearnModelAdapter (lazy sklearn extra; FeatureTable/MultimodalCase)
    monai.py           # MonaiSlidingWindowAdapter (lazy monai extra; tiled 3D inference)
  evaluation/          # Task evaluation & cohort stats (core + artifacts + models + errors + numpy)
    segmentation.py    # SegmentationMetrics, evaluate_segmentation, build_error_map
    dose.py            # DoseEvaluationResult, build_dose_difference_map, evaluate_dose_prediction
    longitudinal.py    # LongitudinalChangeReport, ROIChangeSummary, evaluate_longitudinal_change
    classification.py  # ClassificationMetrics, evaluate_classification (tie-aware AUROC/AUPRC)
    survival.py        # SurvivalMetrics, evaluate_survival (Harrell C & Graf IPCW Brier)
    external.py        # ExternalValidationReport, evaluate_external_validation (multi-site CIs)
    extraction.py      # ExtractionAuditResult, evaluate_structured_extraction (span provenance)
    cohort.py          # CaseMetricRecord, MetricSummary, CohortResult, aggregate_cohort_metrics
  analysis/            # Capability-negotiated analysis plugins (core + artifacts + models + numpy)
    contracts.py       # AnalysisRequest, AnalysisResult, AnalysisPlugin
    attribution.py     # integrated_gradients, IntegratedGradientsPlugin
    discovery.py       # FailureCluster, discover_failure_modes, adjusted_rand_index
    interventions.py   # run_occlusion_intervention, OcclusionInterventionPlugin
    channels.py        # diagnose_layer_channels, run_channel_ablation (zero/mean + controls)
    comparison.py      # CheckpointComparisonResult, compare_model_adapters
    ablation.py        # run_modality_ablation (leave-one-modality-out sensitivity)
    representation.py  # ReferencePCA, fit_reference_pca, linear_cka, rbf_cka
    uncertainty.py     # predictive_entropy, ensemble_uncertainty, calibration_metrics, risk_coverage_curve
  studio/              # Read-only local PyNumbra Studio server & session bundles (stdlib + _static/)
    session.py         # StudioCaseBundle, StudioSession, build_demo_session
    server.py          # create_studio_server, serve_studio (ThreadingHTTPServer)
    _static/           # Offline self-contained HTML5 canvas / JS frontend
  cli/                 # Thin argparse CLI (may import all internal modules)
    main.py
```

### Component Responsibility Matrix

| Component | Owns | Must Not Own |
| --- | --- | --- |
| `core/` | Data contracts, splits, coordinate transforms, DVHs, errors | Framework tensors, DICOM I/O, GUI |
| `imaging/` | DICOM CT/RT discovery, geometry validation, NIfTI/TCIA extras | Disease-specific labels or ML model logic |
| `models/` | Adapter contracts, capability declarations, execution, hooks, autograd | Cohort metrics or clinical thresholds |
| `evaluation/` | Volumetric segmentation metrics, error maps, clustered bootstrap CIs | Model training or DICOM parsing |
| `analysis/` | Attributions, controlled interventions, uncertainty & calibration | Causal clinical claims without evidence |
| `artifacts/` | Deterministic `CaseManifest` / `RunManifest`, SHA-256 cache keys | Raw PHI, paths, or framework state |
| `studio/` | Read-only local HTTP server & serialized `StudioSession` UI bundles | Any independent scientific math, `pydicom`, or writes |
| `cli/` | CLI argument formatting and exit codes | Reimplementation of scientific math |

### Enforced Dependency Rules

Verified automatically by [`tests/unit/test_architecture.py`](../../tests/unit/test_architecture.py):

- `core/` must not import `pydicom`, `artifacts/`, `imaging/`, `models/`, `evaluation/`, `analysis/`, `cli/`, ML frameworks, or UI libraries.
- `artifacts/` must not import `pydicom`, `imaging/`, `models/`, `evaluation/`, `analysis/`, `cli/`, ML frameworks, or UI libraries.
- `imaging/` may import `core/`, `artifacts/`, `errors`, `numpy`, and `pydicom`.
- `models/` may import `core/`, `artifacts/`, `errors`, and `numpy`; must not import `pydicom` or `imaging/`.
- `evaluation/` and `analysis/` may import `core/`, `artifacts/`, `models/`, `errors`, and `numpy`; must not import `pydicom`, `imaging/`, `studio/`, or `cli/`.
- `studio/` may import `core/`, `artifacts/`, `models/`, `evaluation/`, `analysis/`, `errors`, and `numpy`; must not import `pydicom` or `imaging/`.
- No module in `src/pynumbra/` may have top-level or static imports of PyTorch, MONAI, TensorFlow, SimpleITK, nibabel, or GUI/web frameworks (optional extras load lazily inside functions via `importlib`).

## Public vs. Private API

- **Public API:** Symbols listed in `__all__` of `pynumbra` and its subpackages (`pynumbra.core`, `pynumbra.artifacts`, `pynumbra.imaging`, `pynumbra.models`, `pynumbra.evaluation`, `pynumbra.analysis`, `pynumbra.studio`, `pynumbra.cli`, `pynumbra.errors`).
- **Internal implementation details:** Modules or helpers prefixed with `_` (such as `pynumbra.imaging._tags`). Optional configuration arguments use keyword-only parameters (`*, ...`).

## Planned Architectural Extensions (Multi-Omics, Multi-Axis Fusion & PyNumbra Studio)

To ensure PyNumbra scales seamlessly beyond single-modality 3D imaging without rewriting `core/`, planned modules will attach strictly inward onto `core/` contracts:

- **`core/` multi-omic & multi-modal contracts (`v0.3`):** `FeatureTable` and `MultimodalCase` dataclasses pairing `CaseRef`/timepoint identity with arbitrary named axes (volumetric `SpatialImage`, IBSI radiomics, clinical tabular covariates, RNA-seq/mutation/CNV/methylation matrices, or clinical text) while treating missing modalities as first-class (`None` / explicit missingness masks, never silent zeros).
- **Extended `models/` & `tasks/` (`v0.3`–`v0.5`):** Optional lazy adapters for `scikit-learn`, `XGBoost`, survival estimators, `MONAI`, `nnU-Net v2`, `Transformers`/LLMs, and multi-head/multi-omic fusion architectures exposing per-head `TargetSpec` selectors and calibration semantics.
- **Extended `evaluation/` & `analysis/` (`v0.3`–`v0.5`):** Classification (`AUROC`, `AUPRC`), censored survival (`C-index`, time-dependent AUC, IPCW Brier), regional dose/DVH error, longitudinal registration QC, LLM evidence-span auditing, `SHAP`, Grad-CAM, and representation geometry (`PCA`/`UMAP`/`CKA` fit strictly on reference cohorts) + stability-checked failure discovery.
- **Deep model exploration & optional `PyNumbra Studio` (`v0.6` Implemented):** Executed computation graph builders (`trace_executed_graph` using runtime forward hooks + non-fatal `torch.fx` fallback handling control flow and reused modules), channel diagnostics/ablations (`diagnose_layer_channels`, `run_channel_ablation`), checkpoint comparison (`compare_model_adapters`), and the optional zero-dependency local `PyNumbra Studio` (`pynumbra studio`) consuming Python engine outputs and `RunManifest` artifacts without reimplementing any scientific computation in frontend code.
