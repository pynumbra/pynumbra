# How-To Guides

Task-focused recipes for practitioners who know what they want to accomplish with PyNumbra. Guides are organized into five tracks so **imaging-optional** clinical, genomic, and proteomic teams can go straight to their workflows alongside imaging and radiotherapy teams.

## 1. Multiaxial, Clinical & Omics Data (Imaging-Optional)

Tabular and matrix workflows for clinical covariates, WES/mutation summaries, transcriptomics/cBioPortal cohorts, circulating biomarkers, and microarray/panel expression tables—with explicit `np.nan` missingness and no raw bioinformatics pipelines claimed.

```{toctree}
:maxdepth: 1

multiaxial-and-omics/clinical-genomics-proteomics-tables
multiaxial-and-omics/harmonize-and-prevent-leakage
multiaxial-and-omics/run-cohort-integrity-audit
```

| Guide | Core Verified Contracts | Status |
| --- | --- | --- |
| {doc}`multiaxial-and-omics/clinical-genomics-proteomics-tables` | `FeatureTable`, `MultimodalCase`, `load_cohort_csv`, `load_cbioportal_study_json` | **Live** |
| {doc}`multiaxial-and-omics/harmonize-and-prevent-leakage` | `group_kfold_cases`, `leave_site_out_splits`, `nested_splits`, `FeatureTable.deduplicate_features`, `FeatureTable.combat_harmonize`, `FeatureTable.apply_combat`, `CombatParameters.transform`, `audit_feature_signals` | **Live** |
| {doc}`multiaxial-and-omics/run-cohort-integrity-audit` | `CohortRow`, `audit_cohort_integrity`, `Finding` | **Live** |

**Related references:**
- [Multi-Omic Contracts, Classification & Survival](../methods/multiomics-classification-and-survival.md)
- [Signal Audit, Cohort Integrity & Decision Stability](../methods/signal-audit-cohort-integrity-and-decision-stability.md)
- {doc}`/_generated/notebooks/09_multiomics_classification_and_survival`

## 2. Medical Imaging & Radiotherapy (Optional Axis)

```{toctree}
:maxdepth: 1

imaging-and-rt/load-dicom-rt-and-nifti
imaging-and-rt/segmentation-instances-and-contour-qa
```

| Guide | Core Verified Contracts | Status |
| --- | --- | --- |
| {doc}`imaging-and-rt/load-dicom-rt-and-nifti` | `load_ct_series`, `load_rtstruct`, `load_rtdose`, `load_dicom_seg`, `align_rt_case`, `export_for_slicer`, `save_nifti` / `load_nifti`, `pynumbra rt export-slicer` | **Live** |
| {doc}`imaging-and-rt/segmentation-instances-and-contour-qa` | `analyze_mask_instances`, `evaluate_instance_segmentation`, `aggregate_cohort_instance_segmentation`, `perturb_mask_mm`, `evaluate_perturbation_stability` | **Live** |

**Related references:**
- [DICOM CT Series Loading](../methods/dicom-ct-series-loading.md)
- [DICOM-RT Loading & Analytical DVH](../methods/dicom-rt-and-dvh.md)
- [Spatial Resampling & NIfTI Interchange](../methods/spatial-resampling-and-nifti.md)
- [Segmentation Metrics & Cohort Evaluation](../methods/segmentation-metrics-and-cohort-evaluation.md)
- [Radiobiology, Multi-Modality Ingestion, Clinical QA & Plotting](../methods/radiobiology-multimodality-and-clinical-qa.md)

## 3. Models & Adapters

```{toctree}
:maxdepth: 1

models-and-adapters/wrap-pytorch-and-sklearn
models-and-adapters/wrap-nnunet-and-monai
models-and-adapters/audit-neural-internals
```

| Guide | Core Verified Contracts | Status |
| --- | --- | --- |
| {doc}`models-and-adapters/wrap-pytorch-and-sklearn` | `CallableModelAdapter`, `PyTorchModelAdapter`, `ScikitLearnModelAdapter`, `ModelCapability`, `TargetSpec`, `CapabilityError` | **Live** |
| {doc}`models-and-adapters/wrap-nnunet-and-monai` | `NNUNetV2Adapter`, `MonaiSlidingWindowAdapter`, `load_monai_bundle_adapter`, SHA-256 provenance, fail-closed security gates | **Live** |
| {doc}`models-and-adapters/audit-neural-internals` | `trace_executed_graph`, `diagnose_layer_channels`, `run_channel_ablation`, `integrated_gradients`, `compare_attribution_randomization`, `linear_cka` | **Live** |

**Related references:**
- [Model Contracts, Splits & Introspection](../methods/model-contracts-and-introspection.md)
- [Attribution, Interventions & Uncertainty](../methods/attribution-interventions-and-uncertainty.md)
- [Executed Graph, Channel Ablation & Studio](../methods/executed-graph-channel-ablation-and-studio.md)

## 4. Evaluation & Clinical QA (Imaging-Optional)

```{toctree}
:maxdepth: 1

evaluation-and-clinical-qa/calibration-and-abstention
evaluation-and-clinical-qa/survival-and-dca
evaluation-and-clinical-qa/decision-flip-auditing
```

| Guide | Core Verified Contracts | Status |
| --- | --- | --- |
| {doc}`evaluation-and-clinical-qa/calibration-and-abstention` | `calibration_metrics`, `fit_probability_recalibrator`, `evaluate_site_classification`, `selective_classification_curve` | **Live** |
| {doc}`evaluation-and-clinical-qa/survival-and-dca` | `evaluate_site_survival`, `fit_survival_recalibrator`, `apply_survival_recalibrator`, `evaluate_horizon_survival_calibration`, `survival_decision_curve_analysis` | **Live** |
| {doc}`evaluation-and-clinical-qa/decision-flip-auditing` | `DecisionPolicy`, `DecisionTierRule`, `ThresholdCondition`, `evaluate_decision_policy`, `audit_decision_flips` | **Live** |

**Related references:**
- [Multi-Omic Contracts, Classification & Survival](../methods/multiomics-classification-and-survival.md)
- [Dose Prediction & Longitudinal Registration QC](../methods/dose-prediction-and-longitudinal-qc.md)
- [Clinical NLP, Representation & Failure Discovery](../methods/clinical-nlp-representation-and-failure-discovery.md)
- {doc}`/_generated/notebooks/14_multi_instance_cohort_and_survival_audit`

## 5. Studio & Provenance

```{toctree}
:maxdepth: 1

studio-and-reproducibility/studio-cli-and-sessions
studio-and-reproducibility/reproducible-manifests
```

| Guide | Core Verified Contracts | Status |
| --- | --- | --- |
| {doc}`studio-and-reproducibility/studio-cli-and-sessions` | `pynumbra studio`, `StudioSession`, `build_demo_session`, `create_studio_server`, localhost security & PHI boundaries | **Live** |
| {doc}`studio-and-reproducibility/reproducible-manifests` | `sha256_file`, `sha256_array`, `aggregate_sha256`, `software_environment`, `RunManifest`, `build_run_manifest`, `write_run_manifest`, `AuditReport`, `build_audit_report`, `write_audit_report_json`, `write_audit_report_markdown`, `write_audit_report_csv_dir`, `PrivacyGateConfig`, `audit_export_privacy`, `suppress_small_cells`, `build_table1_cohort_summary`, `build_table2_evaluation_summary`, `publish_audit_bundle`, `pynumbra report`, `DeidPolicy`, `PseudonymRegistry`, `deidentify_tabular_csv`, `deidentify_dicom_directory`, `build_deid_receipt`, `write_deid_receipt`, `pynumbra deid` | **Live** |

**Related references:**
- [Case Manifest Specification](../architecture/case-manifest.md)
- [Provenance Conventions](../architecture/provenance-conventions.md)
- [Executed Graph, Channel Ablation & Studio](../methods/executed-graph-channel-ablation-and-studio.md)
