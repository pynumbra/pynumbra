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
    _metrics.py        # Shared tie-aware AUROC, Spearman, ICC, calibration primitives (private)
    identity.py        # CaseRef, sanitize_identifiers (pseudonymous identifiers)
    splits.py          # CaseRecord (incl. lesion_id, site_id), group_split_cases, group_kfold_cases, leave_site_out_splits
    findings.py        # Finding, FindingSeverity (structured non-fatal diagnostics)
    geometry.py        # SpatialGeometry, GeometryTolerance, lps_to_ras_points
    image.py           # SpatialImage, ProcessingStep, normalize_intensity, bounding boxes & affine-preserving crops
    transforms.py      # AffineTransform
    resampling.py      # resample_image (mask NN guardrail + lineage), warp_image_dvf
    dvh.py             # DVHResult, compute_dvh
    radiobiology.py    # compute_bed, compute_eqd2, accumulate_eqd2_doses, DoseConstraint
    nomenclature.py    # audit_tg263_names, map_roi_names (AAPM TG-263 ROI auditing)
    radiomics.py       # RadiomicsResult, MultimodalRadiomicsResult, extract_radiomics_features, extract_multimodal_radiomics, build_radiomics_feature_table
    instances.py       # label_connected_components_3d, analyze_mask_instances (multi-instance 3D morphometry)
    cohort_audit.py    # CohortRow, CohortAuditResult, audit_cohort_integrity (ADR-0026)
    tabular.py         # FeatureTable (incl. combat_harmonize, apply_combat, deduplicate_features), MultimodalCase
    text.py            # ClinicalDocument, EvidenceSpan, ExtractedClaim, ExtractionRecord
    longitudinal.py    # TimepointRecord, LongitudinalSeries, Jacobian & registration QC
  artifacts/           # Provenance & manifests (core + errors + stdlib + numpy)
    hashing.py         # sha256_file, sha256_array, aggregate_sha256
    environment.py     # software_environment, package_version
    manifest.py        # CaseManifest, write_json_atomic, write_manifest
    run_manifest.py    # RunManifest, cache_key, build_run_manifest, write_run_manifest
  imaging/             # Multi-modality DICOM/RT/SEG ingestion & interchange (core + artifacts + pydicom)
    _tags.py           # Private validated DICOM tag accessors
    dicom_discovery.py # discover_dicom_series, SeriesDiscovery, DicomSeriesSummary
    dicom_geometry.py  # Pure NumPy orientation, sorting, and affine builders
    ct.py              # load_ct_series, CTSeries, build_case_manifest
    dicom_series.py    # DicomVolumeSeries, load_mr_series, load_pet_series, load_cbct_series
    rt.py              # RTDose, RTPlan, RTStruct, load_rtdose/rtplan/rtstruct
    seg.py             # DicomSegment, DicomSegmentation, load_dicom_seg
    datasets.py        # load_cbioportal_study_json, load_cohort_csv (TabularCohort), load_openkbp_case_csv
    nifti.py           # Lazy nibabel NIfTI-1 interchange (nifti extra)
    tcia.py            # Lazy tcia-data-retriever wrapper (tcia extra)
    pipeline.py        # align_rt_case, align_rt_volume, export_for_slicer(..., extra_maps=...)
    synthetic.py       # SyntheticCTSpec, build_synthetic_ct_datasets, write_synthetic_ct_series
  models/              # Model contracts & adapters (core + artifacts + errors + numpy; lazy ML)
    contracts.py       # ModelSpec, ModelCapability, PredictionBundle, TargetSpec, summaries
    callable.py        # CallableModelAdapter (pure-Python prediction-only)
    pytorch.py         # PyTorchModelAdapter, load_torch_state_dict (lazy torch; weights_only=True)
    graph.py           # ExecutedGraph, trace_executed_graph (runtime hooks + FX check)
    sklearn.py         # ScikitLearnModelAdapter (lazy sklearn extra; FeatureTable/MultimodalCase)
    monai.py           # MonaiSlidingWindowAdapter, MonaiBundleAdapter, load_monai_bundle_adapter (lazy monai extra)
    nnunet.py          # NNUNetV2Adapter (thin prediction-only adapter; injected predictor or opt-in checkpoint load)
  evaluation/          # Task evaluation & cohort stats (core + artifacts + models + errors + numpy)
    segmentation.py    # SegmentationMetrics (incl. added_path_length_mm), evaluate_segmentation, build_error_map, extract_surface_voxels
    instance_segmentation.py  # evaluate_instance_segmentation, aggregate_cohort_instance_segmentation (size-stratified)
    dose.py            # DoseEvaluationResult, compute_gamma_index, build_dose_difference_map, evaluate_dose_prediction
    longitudinal.py    # LongitudinalChangeReport, ROIChangeSummary, evaluate_longitudinal_change
    classification.py  # ClassificationMetrics, evaluate_classification, compute_classification_curves, bootstrap_classification_ci
    decision.py        # DecisionCurveResult, SurvivalDecisionCurveResult, decision_curve_analysis, survival_decision_curve_analysis
    survival.py        # evaluate_survival, evaluate_competing_risks, compute_kaplan_meier, survival recalibration & horizon calibration
    external.py        # evaluate_external_validation, evaluate_site_classification, evaluate_site_survival
    extraction.py      # ExtractionAuditResult, ClaimProvenanceRow, evaluate_structured_extraction, compute_inter_rater_agreement
    cohort.py          # CaseMetricRecord, MetricSummary, CohortResult, aggregate_cohort_metrics
  analysis/            # Capability-negotiated analysis plugins (core + artifacts + models + numpy)
    contracts.py       # AnalysisRequest, AnalysisResult, AnalysisPlugin
    attribution.py     # integrated_gradients, compare_attribution_randomization, evaluate_deletion_faithfulness, summarize_attribution_by_roi
    discovery.py       # FailureCluster, discover_failure_modes, adjusted_rand_index
    interventions.py   # run_occlusion_intervention, perturb_mask_mm, evaluate_perturbation_stability
    channels.py        # diagnose_layer_channels, run_channel_ablation (zero/mean + controls)
    comparison.py      # CheckpointComparisonResult, compare_model_adapters
    ablation.py        # run_modality_ablation (leave-one-modality-out sensitivity)
    representation.py  # ReferencePCA, fit_reference_pca, linear_cka, rbf_cka
    signal_audit.py    # audit_feature_signals (within-site signal & site-shortcut audit)
    decision_stability.py  # DecisionPolicy, evaluate_decision_policy, audit_decision_flips
    uncertainty.py     # predictive_entropy, ensemble_uncertainty, calibration_metrics, fit_probability_recalibrator, selective_classification_curve, risk_coverage_curve
  viz/                 # Optional lazy matplotlib plotting helpers (core + evaluation + errors + numpy)
    plotting.py        # plot_orthogonal_slices, plot_dvh_curves, plot_decision_curve
  studio/              # Localhost PyNumbra Studio server & session bundles (stdlib + _static/)
    session.py         # StudioCaseBundle (reference_masks), StudioOverlay, StudioSession, build_demo_session
    workspace.py       # StudioWorkspace (register_adapter, evaluate_active_model, append, SlicerExportFn)
    server.py          # create_studio_server, serve_studio (ThreadingHTTPServer; localhost write routes)
    _static/           # Offline self-contained HTML5 canvas / JS frontend (index.html)
  cli/                 # Thin argparse CLI (may import all internal modules; incl. rt export-slicer)
    main.py
```

### Component Responsibility Matrix

| Component | Owns | Must Not Own |
| --- | --- | --- |
| `core/` | Data contracts, grouped/K-fold/leave-site-out splits, preprocessing, multi-instance morphometry, cohort integrity auditing, coordinate transforms, DVHs, radiobiology, TG-263, IBSI/multimodal radiomics, errors | Framework tensors, DICOM I/O, GUI |
| `imaging/` | DICOM CT/MR/PET/CBCT/RT/SEG discovery, geometry validation, cBioPortal/CSV/OpenKBP dataset parsers, NIfTI/TCIA/Slicer export | Disease-specific labels or ML model logic |
| `models/` | Adapter contracts, capability declarations, safe `weights_only=True` state-dict loading, execution, hooks, autograd, thin external segmentation adapters | Cohort metrics or clinical thresholds |
| `evaluation/` | Volumetric & instance segmentation, dose/Gamma, decision curves (binary & survival), survival/recalibration/competing risks, site-stratified evaluation, NLP/inter-rater metrics, clustered CIs | Model training or DICOM parsing |
| `analysis/` | Attributions & sanity gates, controlled interventions & perturbation QA, channel ablation, checkpoint comparison, signal audit, decision-flip auditing, uncertainty/calibration/recalibration | Causal clinical claims without evidence |
| `artifacts/` | Deterministic `CaseManifest` / `RunManifest`, SHA-256 cache keys | Raw PHI, paths, or framework state |
| `viz/` | Optional lazy `matplotlib` plotting helpers (`[viz]` extra) | Core math, `pydicom`, `imaging/`, or required GUI dependencies |
| `studio/` | Localhost HTTP server, `StudioWorkspace`, serialized `StudioSession` UI bundles, `save-session` & callback-delegated `export-slicer` | Any independent scientific math, `pydicom`, `imaging/`, or HTTP `torch.load` |
| `cli/` | CLI argument formatting, callback wiring (`rt export-slicer`, `studio`), and exit codes | Reimplementation of scientific math |

### Enforced Dependency Rules

Verified automatically by [`tests/unit/test_architecture.py`](../../tests/unit/test_architecture.py):

- `core/` must not import `pydicom`, `artifacts/`, `imaging/`, `models/`, `evaluation/`, `analysis/`, `viz/`, `studio/`, `cli/`, ML frameworks, or UI libraries.
- `artifacts/` must not import `pydicom`, `imaging/`, `models/`, `evaluation/`, `analysis/`, `viz/`, `studio/`, `cli/`, ML frameworks, or UI libraries.
- `imaging/` may import `core/`, `artifacts/`, `errors`, `numpy`, and `pydicom`.
- `models/` may import `core/`, `artifacts/`, `errors`, and `numpy`; must not import `pydicom` or `imaging/`.
- `evaluation/` and `analysis/` may import `core/`, `artifacts/`, `models/`, `errors`, and `numpy`; must not import `pydicom`, `imaging/`, `viz/`, `studio/`, or `cli/`.
- `viz/` may import `core/`, `evaluation/`, `errors`, and `numpy`; must not import `pydicom` or `imaging/`.
- `studio/` may import `core/`, `artifacts/`, `models/`, `evaluation/`, `analysis/`, `errors`, and `numpy`; must not import `pydicom` or `imaging/`.
- No module in `src/pynumbra/` may have top-level or static imports of PyTorch, MONAI, scikit-learn, TensorFlow, SimpleITK, nibabel, matplotlib, or GUI/web frameworks (optional extras load lazily inside functions via `importlib`).

## Public vs. Private API

- **Public API:** Symbols listed in `__all__` of `pynumbra` and its subpackages (`pynumbra.core`, `pynumbra.artifacts`, `pynumbra.imaging`, `pynumbra.models`, `pynumbra.evaluation`, `pynumbra.analysis`, `pynumbra.viz`, `pynumbra.studio`, `pynumbra.cli`, `pynumbra.errors`).
- **Internal implementation details:** Modules or helpers prefixed with `_` (such as `pynumbra.imaging._tags`). Optional configuration arguments use keyword-only parameters (`*, ...`).

## Architectural Extensions: Implemented vs. Planned

Modules attach strictly inward onto `core/` contracts without rewriting `core/`:

- **Implemented (`v0.3`–`v0.5`, `ADR-0021`):** `FeatureTable` (incl. `combat_harmonize`), `MultimodalCase`, `radiobiology.py`, `nomenclature.py`, `radiomics.py`, `warp_image_dvf`, `CaseRecord.lesion_id`, `load_mr_series`/`load_pet_series`/`load_cbct_series`/`load_dicom_seg`, `align_rt_volume`, `export_for_slicer(..., extra_maps=...)`, `load_cbioportal_study_json`/`load_openkbp_case_csv`, `ScikitLearnModelAdapter`, `MonaiSlidingWindowAdapter`, `compute_gamma_index`, `added_path_length_mm`, `decision_curve_analysis`, `evaluate_competing_risks`, `compute_inter_rater_agreement`, `fit_reference_pca`, `linear_cka`/`rbf_cka`, `discover_failure_modes`, `evaluate_external_validation`, `evaluate_structured_extraction`, and lazy `[viz]` helpers.
- **Implemented (`v0.6` + `m01`–`m04`, `ADR-0020`):** Executed computation graph tracing (`trace_executed_graph`), channel diagnostics/ablations (`diagnose_layer_channels`, `run_channel_ablation`), checkpoint comparison (`compare_model_adapters`), safe `weights_only=True` checkpoint loading (`load_torch_state_dict`, `PyTorchModelAdapter.from_state_dict`), external adapter registration (`StudioWorkspace.register_adapter`), live cohort evaluation (`evaluate_active_model`), DICOM `SEG`/multi-mask switching, multi-case DICOM cohort append, and callback-delegated 3D Slicer bundle export (`SlicerExportFn`, `pynumbra rt export-slicer`) in localhost `pynumbra studio` (with `save-session` and `export-slicer` write endpoints and no HTTP `torch.load` route).
- **Implemented (`ADR-0022`–`ADR-0027`):** Label-conditioned signal/site-shortcut auditing (`audit_feature_signals`), attribution randomization/deletion-faithfulness sanity gates, out-of-sample ComBat (`CombatParameters.transform`, `FeatureTable.apply_combat`) and feature deduplication, multi-site/K-fold splits (`group_kfold_cases`, `leave_site_out_splits`), TRIPOD+AI calibration/recalibration and selective abstention, site-stratified classification/survival evaluation, contour perturbation QA, affine-preserving preprocessing, deduplicated multimodal radiomics and ROI attribution, multi-instance 3D morphometry & size-stratified instance segmentation evaluation, declarative decision-flip auditing, thin `NNUNetV2Adapter` / `MonaiBundleAdapter`, pre-modeling cohort integrity auditing (`audit_cohort_integrity`), external survival recalibration, multi-site survival evaluation, and Vickers survival DCA.
- **Still Planned:** `DICOM REG` loaders, native `nnU-Net v2` preprocessing parity benchmarks, `XGBoost`, `PyRadiomics`, `SHAP`, survival framework adapters, `Transformers`/LLMs, `ONNX`/remote callables, UMAP, multi-head/multi-omic fusion training recipes, digital pathology (WSI), and physiological time series (EEG/ECG).
