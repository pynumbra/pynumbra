<img alt="PyNumbra" src="https://raw.githubusercontent.com/pynumbra/pynumbra/v0.1.0/docs/_static/logo-light.svg" width="280">

[![CI](https://github.com/pynumbra/pynumbra/actions/workflows/ci.yml/badge.svg)](https://github.com/pynumbra/pynumbra/actions/workflows/ci.yml)
[![Docs](https://img.shields.io/badge/docs-docs.pynumbra.org-0A7EA4?logo=readthedocs&logoColor=white)](https://docs.pynumbra.org/)
[![Version](https://img.shields.io/badge/version-0.1.0-blue)](https://github.com/pynumbra/pynumbra/blob/v0.1.0/CHANGELOG.md)
[![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13%20%7C%203.14%20%7C%203.15-blue)](https://github.com/pynumbra/pynumbra/blob/v0.1.0/pyproject.toml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-green)](https://github.com/pynumbra/pynumbra/blob/v0.1.0/LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25814279.svg)](https://doi.org/10.5281/zenodo.25814279)
[Licenses and notices](https://github.com/pynumbra/pynumbra/blob/v0.1.0/docs/architecture/dependency-strategy.md)

**Model-agnostic scientific software infrastructure for biomedical AI research.**

> **Research Use Only — Alpha (`0.1.0`):** PyNumbra is **not** a medical device, clinical diagnostic tool, or treatment planning system, and is **not** validated for clinical use.

## Scientific Purpose & Scope

PyNumbra separates framework-independent spatial data contracts, validated medical image ingestion, capability-negotiated model execution, controlled scientific interventions, cohort evaluation, and reproducible provenance manifests from downstream ML frameworks and viewers. Its design philosophy emphasizes mathematical correctness, explicit coordinate conventions, failing loudly on invalid/unsupported geometry or capabilities, and privacy-conscious artifact tracking.

### Currently Implemented (`0.1.0`)

- **Core contracts (`pynumbra.core`):** `SpatialGeometry`, `GeometryTolerance`, `SpatialImage`, `ProcessingStep`, `CaseRef`, `Finding` (severities incl. `error`/`critical`), `CaseRecord` (with `lesion_id`, `site_id` / `patient_stratify_labels`), `SplitAssignment`, patient-grouped & nested splits (`group_split_cases`, `group_kfold_cases`, `leave_site_out_splits`, `nested_splits`, `NestedSplitPlan`, `NestedSplitFold`), affine-preserving preprocessing (`normalize_intensity`, `compute_mask_bounding_box_mm`, `crop_spatial_image`, `crop_to_mask_mm`), multi-instance morphometry (`label_connected_components_3d`, `analyze_mask_instances`), cohort integrity auditing (`CohortRow`, `audit_cohort_integrity`), `sanitize_identifiers`, `FeatureTable` (incl. `combat_harmonize` / `CombatParameters`, out-of-sample `apply_combat`, `deduplicate_features`), `MultimodalCase`, `TimepointRecord`, `LongitudinalSeries`, `ClinicalDocument`, `EvidenceSpan`, `ExtractedClaim`, `ExtractionRecord`, `compute_displacement_jacobian`, `evaluate_registration_qc`, `lps_to_ras_points`, `compute_dvh` / `DVHResult`, `AffineTransform`, `resample_image`, `warp_image_dvf`, radiobiology (`compute_bed`, `compute_eqd2`, `accumulate_eqd2_doses`, `DoseConstraint`, `evaluate_dose_constraints`), AAPM TG-263 ROI auditing (`audit_tg263_names`, `map_roi_names`), and IBSI-aligned 3D/multimodal radiomics (`extract_radiomics_features`, `extract_multimodal_radiomics`, `build_radiomics_feature_table`, `RadiomicsResult`) with explicit `("slice", "row", "column")` axis order and DICOM LPS coordinates (mm).
- **Artifact provenance (`pynumbra.artifacts`):** Canonical SHA-256 file and array hashing, runtime environment capture, deterministic identifier-free `CaseManifest` and `RunManifest` (`cache_key()`, status tracking) JSON export with atomic writes, `AuditReport` compilation (`build_audit_report`, `write_audit_report_json`, `write_audit_report_markdown`, `write_audit_report_csv_dir`) with four-state reporting-checklist provenance across TRIPOD+AI, CLAIM, FUTURE-AI, and PROBAST+AI (`ADR-0028`), fail-closed outbound privacy gating and small-cell suppression (`PrivacyGateConfig`, `audit_export_privacy`, `suppress_small_cells`), deterministic Table 1/2 builders & exporters (`PublicationTable`, `build_table1_cohort_summary`, `build_table2_evaluation_summary`, `export_publication_table`), staged atomic bundle publishing (`publish_audit_bundle`, `load_and_verify_deid_receipt`, `ADR-0030`), and upstream broker-ready de-identification contracts (`DeidPolicy`, `TabularDeidConfig`, `PseudonymRegistry`, `validate_vault_path`, `deidentify_tabular_csv`, `DeidAuditReceipt`, `build_deid_receipt`, `write_deid_receipt`, `ADR-0031`).
- **Multi-modality DICOM, RT, SEG & Slicer interchange (`pynumbra.imaging`):** Directory series discovery (`discover_dicom_series`), physical CT and multi-modality loaders (`load_ct_series`, `load_mr_series`, `load_pet_series`, `load_cbct_series`, `DicomVolumeSeries`), DICOM-RT & binary `SEG` loaders (`load_rtdose`, `load_rtstruct`, `load_rtplan`, `load_dicom_seg`), PS3.15 Annex E DICOM de-identification with fail-closed quarantine and coherent UID remapping (`deidentify_dicom_directory`, `DicomDeidResult`, `ADR-0031`), modality-agnostic RT alignment & 3D Slicer export (`align_rt_volume`, `align_rt_case`, `export_for_slicer(..., extra_maps=...)`), public benchmark dataset parsers (`load_cbioportal_study_json` with `sample_by_patient`-aware missingness, `load_openkbp_case_csv`, pseudonymized CSV cohorts via `load_cohort_csv` / `TabularCohort` with optional `site_col`), optional NIfTI-1 I/O (`save_nifti`, `load_nifti`, `[nifti]` extra), optional TCIA/IDC manifest download (`[tcia]` extra), and deterministic synthetic CT phantoms.
- **Model contracts & introspection (`pynumbra.models`):** `ModelSpec`, `ModelCapability`, `PredictionBundle`, `TargetSpec`, capability negotiation (`CapabilityError`), `CallableModelAdapter`, optional `PyTorchModelAdapter` (`[torch]` extra) with safe `load_torch_state_dict` / `PyTorchModelAdapter.from_state_dict` (`weights_only=True`, SHA-256 provenance), selective forward hooks, target gradients, and runtime executed graph tracing (`trace_executed_graph`, `ExecutedGraph`), optional `ScikitLearnModelAdapter` (`[sklearn]` extra), optional `MonaiSlidingWindowAdapter` (`[monai]` extra), and thin prediction-only external adapters `NNUNetV2Adapter` and `MonaiBundleAdapter` / `load_monai_bundle_adapter` with pre-parse config scanning, explicit `trust_bundle_code` / `allow_unsafe_pickle` opt-ins, and SHA-256 provenance.
- **Evaluation, deep diagnostics & plotting (`pynumbra.evaluation`, `pynumbra.analysis`, `pynumbra.viz`):** 3D segmentation metrics (Dice, Surface Dice, HD95, ASD, `added_path_length_mm`, volume error, spatial error maps), component-matched size-stratified instance segmentation evaluation (`evaluate_instance_segmentation`, `aggregate_cohort_instance_segmentation`), 3D dose-prediction, Gamma QA & DVH errors (`evaluate_dose_prediction`, `build_dose_difference_map`, `compute_gamma_index`), QC-gated longitudinal change (`evaluate_longitudinal_change`), binary classification curves & stratified bootstrap CIs (`evaluate_classification`, `compute_classification_curves`, `bootstrap_classification_ci`), decision curve analysis (`decision_curve_analysis`), right-censored survival & competing risks (`evaluate_survival`, `evaluate_competing_risks`, `compute_kaplan_meier`), external validation & site-stratified classification/survival (`evaluate_external_validation`, `evaluate_site_classification`, `evaluate_site_survival`), leak-free survival recalibration & horizon calibration (`fit_survival_recalibrator`, `apply_survival_recalibrator`, `evaluate_horizon_survival_calibration`), Vickers survival DCA (`survival_decision_curve_analysis`), clinical NLP span auditing & inter-rater agreement (`evaluate_structured_extraction` with privacy-safe per-claim provenance rows, `compute_inter_rater_agreement`), reference-fit PCA & debiased CKA (`fit_reference_pca`, `linear_cka`, `rbf_cka`), bootstrap-ARI failure discovery (`discover_failure_modes`), label-conditioned signal & site-shortcut auditing (`audit_feature_signals` with site-stratified p-values, BH-FDR, Kruskal-Wallis rank effect sizes, and paired patient-clustered bootstrap `GroupComparisonRecord`s), patient-clustered bootstrap `CohortResult`, Integrated Gradients, attribution-randomization sanity gates & deletion faithfulness (`compare_attribution_randomization`, `evaluate_deletion_faithfulness`), ROI attribution localization (`summarize_attribution_by_roi`), controlled spatial occlusion, spacing-aware contour perturbation QA (`perturb_mask_mm`, `evaluate_perturbation_stability`), `diagnose_layer_channels`, `run_channel_ablation`, `compare_model_adapters`, `run_modality_ablation`, declarative decision-flip auditing (`DecisionPolicy`, `evaluate_decision_policy`, `audit_decision_flips`), BALD ensemble uncertainty, TRIPOD+AI ECE/O-E/intercept/slope calibration, probability recalibration (`fit_probability_recalibrator`), selective abstention curves (`selective_classification_curve`), AURC risk-coverage curves, and optional lazy `[viz]` plotting (`plot_orthogonal_slices`, `plot_dvh_curves`, `plot_decision_curve`) plus headless journal-ready publication figures (`JOURNAL_PRESETS`, `OKABE_ITO_PALETTE`, `export_publication_figure`, `plot_calibration_publication`, `plot_kaplan_meier_publication`, `plot_decision_curve_publication`, `plot_risk_coverage_publication`, `plot_signal_audit_dotplot`, `plot_slice_montage_publication`).
- **PyNumbra Studio (`pynumbra.studio`):** Zero-dependency localhost workbench (`StudioSession`, `StudioWorkspace` with `register_adapter`, `evaluate_active_model`, `export_case_for_slicer`, multi-case cohort append, DICOM `SEG`/multi-mask MPR, tabular/cBioPortal/CSV cohorts, and localhost-only `save-session`/`export-slicer` routes, `create_studio_server`, `serve_studio`) plus read-only Track A/B views under additive `schema_version: "2.0"` payloads: cohort integrity audit, multi-site survival, Vickers survival DCA, and leave-site-out survival recalibration (`--site-col`, `--survival-horizon`).
- **CLI (`pynumbra`):** `discover`, `ct inspect`, `ct phantom`, `ct export-nifti`, `rt inspect-dose`, `rt inspect-struct`, `rt inspect-plan`, `rt dvh`, `rt export-slicer`, `tcia download`, `studio` (`--demo`, `--session`, `--dicom-dir`, `--series`, `--seg-series`, `--recursive`, `--case-id`, `--cbioportal`, `--cohort-csv`, `--time-col`, `--event-col`, `--label-col`, `--score-col`, `--subgroup-col`, `--site-col`, `--patient-col`, `--time-unit`, `--survival-horizon`, `--export-demo`, `--host`, `--port`, `--open-browser`), `report` (`--report-id`, `--title`, `--task-type`, `--manifest`, section JSON flags, `--json`, `--markdown`, `--csv-dir`, `--publish-bundle`, `--small-cell-k`, `--table-formats`, `--figure-formats`, `--journal-preset`, `--deid-receipt`, `--skip-figures`, `--overwrite`), and `deid` (`--dicom-in`, `--csv-in`, `--out`, `--vault-out`/`--no-vault`, `--vault-format`, `--vault-passphrase-env`, `--quarantine-dir`, CSV column & `--date-mode` flags, DICOM CID 7050 retention flags, `--pixel-phi-verified`, `--recursive`/`--no-recursive`, `--seed`, `--overwrite`, `--json`).

### Long-Term Scope & Planned Ecosystem (Roadmap Highlights)

While radiation oncology and volumetric CT/RT represent the first implemented vertical, PyNumbra is architected to support biomedical AI research broadly (see [Roadmap](https://github.com/pynumbra/pynumbra/blob/v0.1.0/ROADMAP.md) and [Requirements](https://github.com/pynumbra/pynumbra/blob/v0.1.0/docs/architecture/requirements.md)):

- **Additional Modalities & Multi-Omics (*Planned*):** DICOM `REG` registration objects, full 4D/longitudinal DICOM ingestion pipelines, expanded radiomics/multi-omics benchmark suites (`PyRadiomics` optional adapter, IBSI stability benchmarks), and future digital pathology (WSI) and physiological time series (EEG/ECG) with first-class missing modalities (core MR/PET/CBCT/SEG loaders, IBSI-aligned 3D/multimodal radiomics, out-of-sample ComBat harmonization, `MultimodalCase`/`FeatureTable`/`load_cbioportal_study_json`/`load_cohort_csv`, and pre-modeling cohort integrity auditing are implemented).
- **Multi-Family & Multi-Axis Models (*Planned*):** Native `nnU-Net v2` preprocessing parity benchmarks, `XGBoost`, `SHAP`, survival frameworks, `Transformers`/LLMs, `ONNX`/remote callables, and multi-head / multi-omic fusion adapters (complementing existing `PyTorchModelAdapter`, `ScikitLearnModelAdapter`, `MonaiSlidingWindowAdapter`, `NNUNetV2Adapter`, and `MonaiBundleAdapter`).
- **Deep Model Exploration & PyNumbra Studio (`v0.6` Core + `m01`–`m04` Implemented):** Executed computation graph inspection (`trace_executed_graph`), channel diagnostics/ablations (`diagnose_layer_channels`, `run_channel_ablation`), checkpoint comparison (`compare_model_adapters`), safe `weights_only=True` checkpoint loading (`load_torch_state_dict`), external adapter registration, live cohort evaluation provenance, DICOM `SEG`/multi-mask MPR switching, multi-case DICOM cohort append, 3D Slicer bundle export (`export_case_for_slicer`, `pynumbra rt export-slicer`), tabular/cBioPortal/CSV cohorts with read-only Track A/B views (cohort integrity audit, multi-site survival, survival DCA, leave-site-out survival recalibration under `schema_version: "2.0"`), and localhost `pynumbra studio` over Python artifacts.

### Supported DICOM CT Subset & Explicit Exclusions

- **Supported:** Conventional single-frame CT Image Storage (`1.2.840.10008.5.1.4.1.1.2`), `MONOCHROME2`, 16-bit integer pixels, uncompressed little-endian or RLE Lossless transfer syntaxes, uniform collinear stacks of `>= 2` slices, linear `RescaleSlope`/`RescaleIntercept` with `RescaleType` absent or `"HU"`.
- **Rejected explicitly:** Enhanced/multiframe CT, compressed JPEG/JPEG2000 syntaxes, non-HU `RescaleType`, `ModalityLUTSequence`, gantry-tilt shear, irregular/duplicate slice positions, inconsistent dimensions/orientation/spacing/FrameOfReference, single-slice stacks, and mixed ambiguous CT series.

## Installation

PyNumbra targets Python 3.11+ and can be installed from PyPI with `pip` or [`uv`](https://docs.astral.sh/uv/):

```sh
pip install pynumbra
# or with uv:
uv add pynumbra

# Include optional extras as needed:
pip install "pynumbra[torch,nifti]"

# De-identification vault encryption and publication exports (.docx tables + figures):
pip install "pynumbra[deid]"
pip install "pynumbra[publish]"
pip install "pynumbra[deid,publish]"
```

### Development / From Source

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
| `deid` | `cryptography>=49.0` | AES-256-GCM + scrypt encrypted linkage vaults for `pynumbra deid` (`--vault-format encrypted`) |
| `publish` | `matplotlib>=3.8`, `python-docx>=1.1` | Publication figures and metadata-stripped `.docx` tables for `pynumbra report --publish-bundle` (`--table-formats ...docx`) |

Combine any extras with `uv sync --extra nifti --extra torch --extra sklearn --extra monai --extra tcia --extra viz --extra deid --extra publish`.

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
# Optional: add --site-col SITE --survival-horizon 24 for multi-site survival, survival DCA, and leave-site-out recalibration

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

### Tabular / Non-PyTorch Adapters & Synthetic Multi-Site CSV Recipe

For tabular or multi-omic cohorts, Studio evaluates precomputed `score_col` predictions directly; fit and run non-PyTorch models (such as `ScikitLearnModelAdapter` with `pynumbra[sklearn]`) in Python against a `FeatureTable` and export predictions to CSV:

```python
from pynumbra.models.contracts import ModelTask
from pynumbra.models.sklearn import ScikitLearnModelAdapter

sk_adapter = ScikitLearnModelAdapter(
    fitted_estimator,
    name="my_tabular_clf",
    task=ModelTask.CLASSIFICATION,
    feature_names=("age_years", "tumor_volume_cc"),
)
# preds = sk_adapter.predict(feature_table)  # -> write probabilities into CSV score_col
```

To try Track A cohort integrity auditing and Track B multi-site survival / LSO recalibration on a deterministic synthetic CSV (no PHI):

```sh
uv run python examples/generate_multisite_cohort_csv.py --out /tmp/multisite_cohort.csv
uv run pynumbra studio --cohort-csv /tmp/multisite_cohort.csv \
  --patient-col patient_id --site-col site --subgroup-col stage \
  --time-col os_months --event-col os_event --label-col label \
  --score-col score --time-unit months --survival-horizon 24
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

See [`examples/inspect_synthetic_ct.py`](https://github.com/pynumbra/pynumbra/blob/v0.1.0/examples/inspect_synthetic_ct.py) for a standalone script, or browse the [Examples & Interactive Notebooks Guide](https://github.com/pynumbra/pynumbra/blob/v0.1.0/examples/README.md) to run the self-paced curriculum Jupyter notebooks (`01`–`14`).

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

`core`, `artifacts`, `models`, `evaluation`, `analysis`, `viz`, and `studio` never import `pydicom` or `imaging/`. Heavyweight ML, NIfTI, TCIA, and plotting frameworks are loaded lazily only inside optional extras. See [Architecture Overview](https://github.com/pynumbra/pynumbra/blob/v0.1.0/docs/architecture/overview.md), [Coordinate Conventions](https://github.com/pynumbra/pynumbra/blob/v0.1.0/docs/architecture/coordinate-conventions.md), and [ADRs](https://github.com/pynumbra/pynumbra/blob/v0.1.0/docs/adr/README.md).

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
- [Documentation Index](https://github.com/pynumbra/pynumbra/blob/v0.1.0/docs/README.md)
- [Examples & Interactive Notebooks](https://github.com/pynumbra/pynumbra/blob/v0.1.0/examples/README.md)
- [Roadmap](https://github.com/pynumbra/pynumbra/blob/v0.1.0/ROADMAP.md)
- [Contributing Guidelines](https://github.com/pynumbra/pynumbra/blob/v0.1.0/CONTRIBUTING.md)
- [Security Policy](https://github.com/pynumbra/pynumbra/blob/v0.1.0/SECURITY.md)
- [Citation Metadata](https://github.com/pynumbra/pynumbra/blob/v0.1.0/CITATION.cff)

Licensed under [Apache-2.0](https://github.com/pynumbra/pynumbra/blob/v0.1.0/LICENSE) (see [Third-Party Notices](https://github.com/pynumbra/pynumbra/blob/v0.1.0/THIRD_PARTY_NOTICES.md) and [IP & Institutional Boundaries](https://github.com/pynumbra/pynumbra/blob/v0.1.0/docs/project/ip-and-boundaries.md)).
