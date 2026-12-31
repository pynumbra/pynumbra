# Structured Findings Catalog

Complete AST-verified catalog of structured `Finding` diagnostics emitted by
PyNumbra (`pynumbra.core.findings`). Every entry reflects an exact
`Finding(...)` construction in `src/pynumbra/`.

## Contract

```python
Finding(code: str, message: str, severity: Literal["info", "warning", "error", "critical"] = "warning")
```

- `code`: machine-readable `snake_case` identifier.
- `message`: sanitized diagnostic string free of raw patient identifiers or file paths.
- `severity`: `"info"`, `"warning"`, `"error"`, or `"critical"`.
- `.to_dict()`: returns `{"code": str, "severity": str, "message": str}`.

Total AST `Finding(...)` call sites across cataloged emitting subsystems: **175** (154 static literal unique codes in `Finding(...)` calls plus dynamic forwarding/rehydration/skip helper call sites, and 9 additional static literal privacy-leak/violation codes emitted via `PrivacyViolation.to_finding()`).

## `core` (18 call sites)

| Code | Severity | Emitting Function | Trigger Summary | Recommended Action |
| --- | --- | --- | --- | --- |
| `cross_site_patient_collision` | `error` | `audit_cohort_integrity` | Same `patient_id` appears under more than one distinct `site_id`. | Reconcile site identity mapping before splitting; blocks `leave_site_out_splits`. |
| `duplicate_case_ids` | `error` | `audit_cohort_integrity` | One or more `case_id` values occur in multiple rows. | Deduplicate rows or assign distinct case IDs for separate visits. |
| `empty_container_mask` | `warning` | `analyze_mask_instances` | `container_mask` has zero foreground voxels. | Supply a non-empty container mask or omit it. |
| `empty_instance_mask` | `warning` | `analyze_mask_instances` | Input instance mask has zero foreground voxels. | Confirm empty mask is expected; downstream counts are zero. |
| `instances_filtered_below_min_voxels` | `warning` | `analyze_mask_instances` | Components smaller than `min_voxels` were excluded. | Record `min_voxels` threshold in study protocol and verify no true small lesions were dropped. |
| `instances_outside_container_mask` | `warning` | `analyze_mask_instances` | Retained instance voxels fall outside `container_mask`. | Inspect mask alignment or container ROI coverage. |
| `label_discordance` | `warning` | `audit_cohort_integrity` | Secondary label source disagrees with primary label above `max_label_discordance`. | Adjudicate discordant labels and review site-stratified discordance table. |
| `patient_id_collapse` | `warning` | `audit_cohort_integrity` | Single `patient_id` exceeds `max_cases_per_patient_warning` or `max_patient_share_warning`. | Verify anonymization did not collapse distinct patients into one ID. |
| `placeholder_patient_ids` | `warning` | `audit_cohort_integrity` | Rows use placeholder `patient_id` tokens (e.g., `unknown`, `na`, `0`). | Replace placeholders with true pseudonymous patient grouping IDs before splitting. |
| `registration_jacobian_folding` | `warning` | `evaluate_registration_qc` | Deformation Jacobian folding fraction exceeds `max_folding_fraction`. | Inspect DVF smoothness and re-register before propagating contours or dose. |
| `registration_roi_dice_low` | `warning` | `evaluate_registration_qc` | Aligned ROI Dice falls below `min_roi_dice`. | Review alignment visually and verify rigid/deformable registration parameters. |
| `registration_tre_exceeded` | `warning` | `evaluate_registration_qc` | Max landmark target registration error exceeds `max_tre_threshold_mm`. | Re-check landmark pairing and registration transform quality. |
| `roi_below_min_voxels` | `warning` | `extract_multimodal_radiomics` | ROI contains fewer than `min_voxels` voxels and was skipped. | Verify segmentation/resampling or lower threshold only if scientifically justified. |
| `site_covariate_shift` | `warning` | `audit_cohort_integrity` | Numeric metadata field exhibits cross-site `\|SMD\| >= max_smd_warning`. | Account for case-mix shift in evaluation and subgroup reporting. |
| `site_missingness_disparity` | `warning` | `audit_cohort_integrity` | Cross-site missingness range exceeds `max_missingness_gap`. | Investigate site-level data collection gaps and avoid naive imputation. |
| `site_prevalence_shift` | `warning` | `audit_cohort_integrity` | Cross-site label prevalence spread exceeds `max_prevalence_spread`. | Report site-stratified metrics and watch for Simpson shifts or shortcut risk. |
| `tg263_ambiguous_rois` | `warning` | `audit_tg263_names` | ROI names are ambiguous (e.g., paired organ missing `_L`/`_R`). | Provide an explicit unambiguous ROI mapping before batch analysis. |
| `tg263_noncompliant_rois` | `warning` | `audit_tg263_names` | ROI names do not match canonical TG-263 nomenclature. | Standardize structure names or document crosswalk table. |

## `imaging` (25 call sites)

| Code | Severity | Emitting Function | Trigger Summary | Recommended Action |
| --- | --- | --- | --- | --- |
| `cbct_hu_calibration_caveat` | `warning` | `load_cbct_series` | CBCT HU values can drift due to scatter/truncation relative to fan-beam CT. | Verify HU stability before direct dose calculation or radiomics. |
| `dicom_high_risk_files_quarantined` | `warning` | `deidentify_dicom_directory` | One or more high-risk (`SC`/`US`/`DOC`), unreadable, or `BurnedInAnnotation='YES'` DICOM files were quarantined and excluded from output. | Review quarantined items in `quarantine_dir` or `deid_receipt.json` digests; `(0012,0062)` remains `'NO'`. |
| `dicom_missing_patient_id_scoped_to_study` | `warning` | `deidentify_dicom_directory` | One or more DICOM instances omitted `PatientID`; pseudonyms were scoped per `StudyInstanceUID`. | Verify multi-study patient grouping before cohort modeling or longitudinal joins. |
| `dicom_modified_dates_retained` | `info` | `deidentify_dicom_directory` | Per-patient randomly shifted longitudinal dates were retained under CID 7050 code `113107`. | Confirm shifted calendar dates satisfy institutional governance requirements. |
| `dicom_safe_private_retained` | `info` | `deidentify_dicom_directory` | Explicitly allowlisted private DICOM tags were retained under CID 7050 code `113111`. | Verify each allowlisted `(group, element)` tag contains no PHI. |
| `dicom_seg_duplicate_labels_disambiguated` | `info` | `load_dicom_seg` | Duplicate `SegmentLabel` entries were suffixed with `SegmentNumber`. | Inspect segment mapping to select the intended binary mask. |
| `facial_anatomy_defacing_review_required` | `warning` | `deidentify_dicom_directory` | Head/neck or facial anatomical descriptors were detected during DICOM de-identification. | Evaluate 3D surface defacing and institutional approval before external sharing. |
| `inconsistent_slice_thickness` | `warning` | `_collect_findings` (`ct.py`) | `SliceThickness` tag varies across slices in the series. | Confirm slice spacing from geometric `ImagePositionPatient` projections. |
| `instance_number_gaps` | `warning` | `_collect_findings` (`ct.py`) | `InstanceNumber` values are non-consecutive or duplicated. | Verify end slices are not missing (geometry alone cannot detect missing end slices). |
| `instance_number_order_differs` | `info` | `_collect_findings` (`ct.py`) | Physical slice-normal order differs from ascending `InstanceNumber`. | Informational; PyNumbra always orders slices physically. |
| `mr_arbitrary_intensity_units` | `info` | `_load_volume_series` (`dicom_series.py`) | MR intensities are non-quantitative arbitrary signal units. | Normalize per imaging protocol before modeling or radiomics. |
| `multiple_fraction_groups` | `info` | `load_rtplan` | `RTPLAN` contains multiple fraction groups; summary reports the first only. | Inspect all fraction groups directly if multi-phase summation is needed. |
| `multiple_frames_of_reference` | `warning` | `load_rtstruct` | `RTSTRUCT` references multiple `FrameOfReferenceUID` values across ROIs. | Align each ROI only against a matching-frame reference volume. |
| `mutation_panel_coverage_assumed` | `info` | `load_cbioportal_study_json` | Un-sampled patients set to `NaN`; sampled patients with zero rows set to `0.0`. | Supply panel-level coverage if distinguishing untested genes is required. |
| `mutation_sampling_unverified` | `info` | `load_cbioportal_study_json` | No `sample_by_patient` or `sequenced_patient_ids` provided; zero rows encoded as `0.0`. | Provide profiled patient IDs to avoid conflating unsequenced samples with wild-type. |
| `no_case_id` | `warning` | `build_case_manifest` (`ct.py`), `AlignedRTCase.build_manifest`, `AlignedRTVolume.build_manifest` | No pseudonymous `CaseRef` supplied when building manifest. | Pass `case=CaseRef(case_id=...)` to link manifests reproducibly. |
| `orientation_not_exactly_orthonormal` | `info` | `_collect_findings` (`ct.py`) | `ImageOrientationPatient` deviates slightly from exact orthonormality (within tolerance). | Informational; verify tolerance if deviations grow. |
| `pet_units_missing_or_mixed` | `warning` | `_load_volume_series` (`dicom_series.py`) | DICOM `Units` tag missing or inconsistent across slices. | Do not infer SUV conversion; verify acquisition units explicitly. |
| `pixel_padding_present` | `warning` | `_collect_findings` (`ct.py`) | Voxels match `PixelPaddingValue` and remain in HU arrays/summaries. | Mask padded voxels explicitly before intensity statistics or modeling. |
| `rtdose_frames_reordered` | `info` | `load_rtdose` | `RTDOSE` frames were reordered to ascend along the slice normal. | Informational; physical coordinates remain consistent. |
| `rtdose_resampled_to_ct_grid` | `info` | `align_rt_case` | `RTDOSE` grid differed from CT and was linearly resampled. | Record resampling lineage; note trilinear smoothing on steep dose gradients. |
| `rtdose_resampled_to_reference_grid` | `info` | `align_rt_volume` | `RTDOSE` grid differed from reference volume and was linearly resampled. | Record resampling lineage before DVH or dose evaluation. |
| `slice_thickness_differs_from_spacing` | `warning` | `_collect_findings` (`ct.py`) | `SliceThickness` differs from geometric slice spacing. | Confirm whether slices overlap or have inter-slice gaps. |

## `models` (7 call sites)

| Code | Severity | Emitting Function | Trigger Summary | Recommended Action |
| --- | --- | --- | --- | --- |
| `activation_budget_exceeded` | `warning` | `PyTorchModelAdapter.inspect` | Retained activation bytes exceeded `max_retained_bytes`; summary stored only. | Narrow requested `layers` or increase `max_retained_bytes` if raw tensors are needed. |
| `fx_fallback_to_runtime_hooks` | `info` | `trace_executed_graph` | `torch.fx` symbolic tracing failed on dynamic control flow; runtime hooks used instead. | Informational; graph reflects the actual forward pass on the provided input. |
| `layer_not_executed` | `warning` | `PyTorchModelAdapter.inspect` | Requested layer name was not invoked during forward execution. | Check conditional branches or verify layer name via `list_layers()`. |
| `non_tensor_activation` | `warning` | `PyTorchModelAdapter.inspect` | Layer returned a non-tensor object and was skipped. | Target a submodule emitting tensor activations. |
| `reused_modules_detected` | `info` | `trace_executed_graph` | One or more modules were called multiple times in a single forward pass. | Disambiguate downstream hooks using `call_index`. |
| `tuple_activation_output` | `warning` | `PyTorchModelAdapter.inspect` | Layer returned a sequence; element `0` was inspected. | Verify element `0` is the intended feature tensor. |
| `unexecuted_branches_detected` | `info` | `trace_executed_graph` | Static submodules were not executed on the traced input. | Confirm expected conditional routing across representative inputs. |

## `evaluation` (46 call sites)

| Code | Severity | Emitting Function | Trigger Summary | Recommended Action |
| --- | --- | --- | --- | --- |
| `all_values_missing_or_nonfinite` | `warning` | `_summarize_metric` (`cohort.py`) | Cohort metric has zero finite observations in scope. | Check exclusion reasons and per-case metric computation. |
| `both_masks_empty` | `info` | `evaluate_segmentation`, `evaluate_instance_segmentation` | Both prediction and reference masks are empty; overlap set to `1.0`. | Report empty-case counts separately from positive-case overlap averages. |
| `cohort_cases_excluded` | `info` | `aggregate_cohort_metrics` | Cases were excluded with explicit exclusion reasons. | Disclose excluded case counts and reasons in study reporting. |
| `cohort_prediction_empty` | `warning` | `aggregate_cohort_instance_segmentation` | Total predicted instances is zero while references are non-empty. | Verify model threshold, post-processing, or input normalization. |
| `cohort_reference_empty` | `warning` | `aggregate_cohort_instance_segmentation` | Total reference instances is zero while predictions are non-empty. | Audit false-positive rate per case rather than sensitivity. |
| `cross_site_patient_overlap` | `error` | `evaluate_external_validation`, `evaluate_site_classification`, `evaluate_site_survival` | Same `patient_id` appears in multiple sites when `allow_patient_overlap=True`. | Reconcile site assignment or pass `allow_patient_overlap=False` to block cross-site leakage. |
| `degenerate_bootstrap_draws` | `warning` | `bootstrap_classification_ci` | No patient-clustered bootstrap replicate contained both classes; confidence intervals are undefined. | Ensure patient clusters span both classes or increase the number of clusters. |
| `deliverability_not_inferred` | `info` | `evaluate_dose_prediction`, `compute_gamma_index` | Dose/DVH/Gamma agreement does not imply physical plan deliverability. | Include this disclaimer in dose-prediction reports. |
| `empty_mask_mismatch` | `warning` | `evaluate_segmentation` | Exactly one of prediction or reference mask is empty; surface distances are infinite. | Handle empty-mask failures explicitly in cohort aggregation. |
| `empty_roi_skipped` | `warning` | `evaluate_dose_prediction` | ROI has zero voxels and was skipped from DVH error stats. | Check contour rasterization and grid alignment. |
| `external_performance_degradation` | `warning` | `evaluate_external_validation` | External site shows statistically supported degradation vs. reference site. | Investigate shift, recalibrate out of sample, or narrow deployment scope. |
| `hallucinated_citations_detected` | `warning` | `evaluate_structured_extraction` | Cited evidence spans failed document ID or character-offset verification. | Reject ungrounded claims and inspect extraction prompt/parser. |
| `high_censoring_before_horizon` | `warning` | `survival_decision_curve_analysis`, `evaluate_horizon_survival_calibration` | Heavy censoring occurs before `horizon_time`. | Verify independent censoring or pick an earlier well-supported horizon. |
| `insufficient_patients_for_ci` | `warning` | `_summarize_metric` (`cohort.py`) | Fewer than 2 patients have finite values; CI omitted. | Pool more patients or report point estimate without CI. |
| `ipcw_horizon_beyond_support` | `warning` | `evaluate_survival` | Censoring survival reached zero or no known outcome at horizon; IPCW Brier set to `None`. | Evaluate at an earlier horizon with adequate follow-up. |
| `km_all_censored` | `warning` | `compute_kaplan_meier` | All observations are right-censored; median survival not reached. | Confirm event coding (`0`/`1`) and follow-up duration. |
| `merged_predicted_instances` | `warning` | `evaluate_instance_segmentation` | Predicted instance overlaps 2+ reference instances. | Review post-processing/connectivity and report merge count. |
| `model_fails_to_beat_treat_all` | `warning` | `survival_decision_curve_analysis` | Model net benefit never exceeds treat-all across evaluated thresholds. | Revisit discrimination, calibration, or threshold range. |
| `model_fails_to_beat_treat_none` | `warning` | `survival_decision_curve_analysis` | Model net benefit is never positive across evaluated thresholds. | Verify probability scale (`1 - S(t_0)`) and calibration. |
| `naive_km_competing_risk_upward_bias` | `info` | `evaluate_competing_risks` | Naive `1 - KM` exceeds Aalen-Johansen CIF due to competing events. | Report Aalen-Johansen CIF instead of naive `1 - KM`. |
| `negative_net_benefit_thresholds` | `warning` | `decision_curve_analysis` | Negative net benefit at one or more thresholds (worse than treat-none). | Check probability calibration and avoid operating in harmful threshold ranges. |
| `negative_predicted_dose` | `warning` | `evaluate_dose_prediction` | `predicted_dose` contains negative Gy values. | Inspect model output clamping and post-processing. |
| `no_comparable_pairs` | `warning` | `evaluate_survival` | Zero comparable pairs exist; Harrell's C-index is undefined. | Verify event counts and non-tied follow-up times. |
| `no_shared_rois` | `info` | `evaluate_longitudinal_change` | Baseline and follow-up share no identically named ROI masks. | Standardize ROI names across timepoints. |
| `pooled_site_simpson_shift` | `warning` | `evaluate_site_classification`, `evaluate_site_survival` | Pooled metric trails sample-weighted within-site mean beyond `simpson_gap_threshold`. | Report per-site metrics and inspect site offsets/prevalence shifts. |
| `prediction_mask_empty` | `warning` | `evaluate_instance_segmentation` | Prediction mask is empty while reference is non-empty; metrics set to `0.0`. | Inspect model thresholding and preprocessing. |
| `reasoning_not_verified` | `info` | `evaluate_structured_extraction` | Span verification confirms provenance only, not clinical reasoning faithfulness. | Pair automated span checks with human audit for reasoning quality. |
| `reference_mask_empty` | `warning` | `evaluate_instance_segmentation` | Reference mask is empty while prediction is non-empty; metrics set to `0.0`. | Track false-positive counts on negative cases separately. |
| `registration_qc_unverified` | `warning` | `evaluate_longitudinal_change` | Longitudinal comparison run with unverified or failed registration QC. | Pass registration QC before interpreting longitudinal deltas. |
| `single_class_cohort` | `warning` | `evaluate_classification`, `compute_classification_curves`, `bootstrap_classification_ci` | Only one class present; AUROC/AUPRC/curves are undefined. | Ensure both classes exist in the evaluation slice. |
| `site_calibration_drift` | `warning` | `evaluate_site_classification` | Per-site O/E ratio falls outside `[0.80, 1.25]`. | Apply leak-free site recalibration or report site-specific calibration. |
| `site_event_rate_heterogeneity` | `warning` | `evaluate_site_survival` | Cross-site event-rate spread reaches `event_rate_spread_threshold`. | Report per-site event counts and baseline hazard differences. |
| `site_insufficient_horizon_followup` | `warning` | `evaluate_site_survival` | Site max follow-up is below `horizon_time`. | Choose an earlier horizon or exclude unsupported sites from horizon metrics. |
| `sparse_event_site` | `warning` | `evaluate_site_survival` | Site has fewer observed events than `min_site_events`. | Treat per-site C-index and calibration as low-precision estimates. |
| `split_reference_instances` | `warning` | `evaluate_instance_segmentation` | Reference instance overlaps 2+ predicted instances. | Review over-fragmentation and connectivity settings. |
| `subgroup_insufficient_horizon_followup` | `warning` | `survival_decision_curve_analysis` | Screen-positive subgroup max follow-up is below `horizon_time`. | Use a better-supported horizon or inspect subgroup follow-up distribution. |
| `survival_calibration_slope_extreme` | `warning` | `evaluate_horizon_survival_calibration` | Survival calibration slope falls outside configured range. | Check overfitting and consider slope/intercept recalibration. |
| `survival_miscalibration_oe` | `warning` | `evaluate_horizon_survival_calibration` | Horizon observed/expected event risk ratio falls outside configured range. | Refit `cloglog` intercept on development sites only. |
| `uncalibrated_scores` | `info` | `evaluate_classification` | `probabilities_calibrated=False`; scores not declared calibrated. | Run `calibration_metrics` before interpreting decision thresholds. |
| `zero_reference_dose` | `warning` | `compute_gamma_index` | Reference dose maximum is `<= 0.0` Gy; pass rate set to `0.0`. | Confirm reference RTDOSE scaling and units. |

## `analysis` (46 call sites)

| Code | Severity | Emitting Function | Trigger Summary | Recommended Action |
| --- | --- | --- | --- | --- |
| `calibration_mean_drift` | `warning` | `calibration_metrics` | O/E ratio falls outside `[0.80, 1.25]`. | Apply leak-free intercept recalibration on development data. |
| `calibration_slope_misaligned` | `warning` | `calibration_metrics` | Calibration slope falls outside `[0.70, 1.30]`. | Inspect overfitting/underfitting; consider Platt or temperature scaling. |
| `channel_ablation_single_case` | `info` | `run_channel_ablation` | Single-case ablation does not generalize across a cohort. | Aggregate ablation deltas across independent held-out cases. |
| `channel_axis_unavailable` | `info` | `diagnose_layer_channels` | Activation lacks a 2D+ channel axis and was skipped. | Target convolutional or spatial-channel layers. |
| `cka_skipped_degenerate_layer` | `info` | `compare_model_adapters` | Layer representation has zero variance; CKA skipped. | Inspect layer for dead/constant outputs. |
| `cka_skipped_insufficient_samples` | `info` | `compare_model_adapters` | Sample counts differ across compared layers; CKA skipped. | Verify matching input batches/shapes. |
| `cka_spatial_subsampled` | `info` | `compare_model_adapters` | Spatial positions subsampled to `max_cka_samples` for bounded `O(N^2)` CKA. | Informational; note subsample cap when comparing exact values. |
| `dead_channels_detected` | `info` | `diagnose_layer_channels` | Channels meet dead zero-fraction / std tolerances. | Check pruning opportunities or training initialization. |
| `deletion_faithfulness_below_random` | `warning` | `evaluate_deletion_faithfulness` | Top-attributed deletion drop did not exceed random control. | Treat attribution localization cautiously and test alternate methods/baselines. |
| `duplicate_features_detected` | `warning` | `audit_feature_signals` | Exact duplicate feature columns detected. | Deduplicate via `FeatureTable.deduplicate_features()`. |
| `empty_input_mask` | `warning` | `perturb_mask_mm` | Input mask is empty; returned unchanged. | Confirm mask validity before contour QA. |
| `erosion_emptied_mask` | `warning` | `perturb_mask_mm` | Erosion radius emptied the ROI mask. | Reduce radius or set `preserve_non_empty=True` if required. |
| `fusion_all_outer_folds_skipped` | `warning` | `evaluate_stacked_late_fusion` | Zero evaluable two-class pooled outer-test rows remained across all fusion arms. | Inspect outer/inner class counts and missingness before fusion evaluation. |
| `fusion_auroc_degradation` | `warning` | `evaluate_stacked_late_fusion` | Stacked fusion AUROC CI upper bound lies strictly below `0.0` vs. baseline. | Avoid adding the candidate block; inspect shortcut shift or overfitting. |
| `fusion_brier_degradation` | `warning` | `evaluate_stacked_late_fusion` | Stacked fusion increased Brier score (`delta_brier > 0.0`) relative to baseline. | Check CI bounds, regularization (`meta_alpha`), and candidate calibration. |
| `fusion_calibration_drift` | `warning` | `evaluate_stacked_late_fusion` | Stacked fusion outer-test O:E ratio outside `[0.80, 1.25]` or calibration slope outside `[0.70, 1.30]`. | Inspect site shift, prevalence drift, or meta-learner regularization strength. |
| `fusion_degenerate_inner_fold` | `warning` | `evaluate_stacked_late_fusion` | Inner train or validation fold contains fewer than 2 classes and was skipped. | Use more patients per class or fewer inner folds (with stratification when valid). |
| `fusion_degenerate_outer_fold` | `warning` | `evaluate_stacked_late_fusion` | Outer train split or inner OOF predictions lack 2 classes; outer fold skipped (2 call sites). | Ensure outer training splits and inner OOF sets contain both binary classes. |
| `fusion_no_significant_auroc_gain` | `info` | `evaluate_stacked_late_fusion` | Paired bootstrap CI for `stacked_fusion - baseline_only` delta AUROC spans `0.0`. | Report uncertainty overlap rather than claiming incremental fusion gain. |
| `fusion_ridge_predictions_clipped` | `info` | `evaluate_stacked_late_fusion` | One or more ridge meta-learner outer-test predictions fell outside `[0.0, 1.0]` and were clipped. | Consider `"logistic"` meta-learner or stronger L2 regularization (`meta_alpha`). |
| `group_comparison_not_significant` | `info` | `audit_feature_signals` | Paired bootstrap CI for candidate vs. baseline delta AUROC spans `0.0`. | Report uncertainty overlap rather than claiming group improvement. |
| `group_comparison_skipped` | `warning` | `audit_feature_signals` | Paired bootstrap comparison skipped (missing baseline predictions or single-class shared OOF mask). | Ensure both groups produce finite predictions across both classes. |
| `high_decision_flip_rate` | `warning` | `audit_decision_flips` | Flip rate exceeds `max_flip_rate_warning`. | Review boundary sensitivity, thresholds, or model robustness. |
| `hypothesis_generating_only` | `info` | `discover_failure_modes` | Discovered failure clusters are exploratory hypotheses only. | Confirm on an independent locked held-out cohort. |
| `ig_convergence_delta_high` | `warning` | `integrated_gradients` | Completeness residual exceeded `convergence_warn_tol`. | Increase `steps` until residual falls within tolerance. |
| `missing_policy_metrics` | `warning` | `audit_decision_flips` | Policy metric keys missing in one or more cases. | Populate missing metrics or document fallback behavior. |
| `ood_ablation_caveat` | `info` | `run_modality_ablation` | Modality ablation measures sensitivity under missingness, not biological causality. | Report as sensitivity analysis rather than causal proof. |
| `perturbation_rank_instability` | `warning` | `evaluate_perturbation_stability` | Spearman `rho` fell below `min_spearman_warning`. | Investigate fragile features or contour-sensitive preprocessing. |
| `perturbation_reclassification_high` | `warning` | `evaluate_perturbation_stability` | Reclassification rate reached `max_reclassification_warning`. | Review clinical decision threshold margin or stabilize model inputs. |
| `pooled_cv_stratification_fallback` | `warning` | `_build_pooled_cv_folds` (`signal_audit.py`) | Pooled patient-grouped CV fell back to unstratified splitting due to inconsistent patient labels or small class strata. | Verify per-patient label consistency and class counts per fold. |
| `pooled_lso_simpson_shift` | `warning` | `audit_feature_signals` | Group pooled LSO AUROC trails within-site mean beyond `simpson_gap_threshold`. | Audit site shifts and remove batch-shortcut features. |
| `saturated_channels_detected` | `warning` | `diagnose_layer_channels` | Channels exceed `saturation_abs_limit`. | Check normalization, numerical stability, or exploding activations. |
| `scanner_shortcut_risk` | `warning` | `audit_feature_signals` | Top features exceed label-conditioned site separability `>= risk_thr`. | Test leave-site-out performance without shortcut features. |
| `selective_abstention_rule_out_only` | `info` | `selective_classification_curve` | Zero positive predictions retained at partial coverage (PPV undefined). | Treat partial-coverage triage strictly as rule-out (NPV). |
| `selective_abstention_uninformative` | `warning` | `selective_classification_curve` | Lowest-coverage error did not improve over highest-coverage error. | Recalibrate or replace the uncertainty estimator. |
| `shift_emptied_mask` | `warning` | `perturb_mask_mm` | Physical shift moved ROI completely outside the volume. | Use smaller shift or verify ROI margin from volume boundary. |
| `signed_attribution_randomization_failure` | `warning` | `compare_attribution_randomization` | Signed attribution remained correlated after weight randomization. | Do not rely on this saliency method for model-specific explanations. |
| `site_direction_flip` | `info` | `audit_feature_signals` | Top unique features reverse effect direction across sites. | Inspect label definitions, preprocessing polarity, or site confounding. |
| `site_rank_effect_dominates` | `warning` | `audit_feature_signals` | Top `scanner_shortcut_risk` features show `site_rank_eta2 > label_rank_eta2`. | Inspect batch/site effects and consider excluding or harmonizing affected features. |
| `unsigned_magnitude_input_artifact` | `warning` | `compare_attribution_randomization` | Signed check passed, but unsigned `\|attribution\|` remained high after randomization. | Prefer signed attribution overlays or non-zero reference baselines. |
| `unstable_failure_clusters` | `warning` | `discover_failure_modes` | Bootstrap cluster stability mean ARI below `min_stability_ari`. | Avoid over-interpreting subgroup labels; refine features or `k`. |
| `weak_uncertainty_flip_detection` | `warning` | `audit_decision_flips` | Uncertainty flip-detection AUROC below `min_flip_auroc_warning`. | Evaluate alternative uncertainty scores for flip triage. |
| `zero_attribution_map` | `warning` | `summarize_attribution_by_roi` | Total absolute attribution mass is zero; ratios degenerate. | Check vanishing gradients, saturation, or identical input/baseline. |

## `studio` (7 call sites)

| Code | Severity | Emitting Function | Trigger Summary | Recommended Action |
| --- | --- | --- | --- | --- |
| `adapter_auto_switched_incompatible_modalities` | `info` / `warning` | `StudioWorkspace._apply_adapter_compatibility_check` | Active adapter switched automatically when case modalities were incompatible (`warning` if non-HU). | Verify the selected adapter matches the loaded modality. |
| `adapter_incompatible_no_fallback` | `warning` | `StudioWorkspace._apply_adapter_compatibility_check` | No compatible fallback adapter found for loaded modalities. | Register or select an adapter matching the loaded modality. |
| `cka_skipped_missing_activations` | `info` | `StudioWorkspace.compare_adapters` | At least one adapter lacks `ACTIVATIONS` capability; predictions compared only. | Use white-box adapters (e.g., `PyTorchModelAdapter`) for layer CKA. |
| `cka_skipped_no_shared_layers` | `info` | `StudioWorkspace.compare_adapters` | Executed graphs share no layer names; predictions compared only. | Informational when comparing distinct architectures. |
| `evaluation_cropped_patch` | `warning` | `StudioWorkspace.evaluate_active_model` | Case exceeds live CPU voxel budget; evaluated on centered patch only. | Run full-volume evaluation offline for final reporting. |
| `missing_reference_mask` | `warning` | `StudioWorkspace.evaluate_active_model` | Case lacks `reference_mask`; prediction saved without segmentation metrics. | Supply a co-registered reference mask to compute Dice/HD95. |
| `torch_optional_unavailable` | `info` | `build_demo_session` | Optional `pynumbra[torch]` extra not installed. | Install `pynumbra[torch]` to populate executed graph & channel panels. |

## `cli` (11 call sites; 9 literal + 2 dynamic helpers)

| Code | Severity | Emitting Function | Trigger Summary | Recommended Action |
| --- | --- | --- | --- | --- |
| `cohort_audit_metadata_truncated` | `info` | `_assemble_tabular_studio_session` | Feature columns capped for Studio `cohort_audit` metadata. | Run `audit_cohort_integrity` directly in Python for full column coverage. |
| `dca_skipped_scores_out_of_unit_interval` | `info` | `_assemble_tabular_studio_session` | `score_col` lies outside `[0, 1]`; binary DCA skipped. | Supply calibrated probabilities in `[0, 1]` to enable binary DCA. |
| `rtdose_frame_of_reference_mismatch` | `warning` | `_load_and_align_dicom_case` | `RTDOSE` `FrameOfReferenceUID` differs from primary volume; omitted. | Register dose explicitly before alignment. |
| `rtplan_load_skipped` | `warning` | `_load_and_align_dicom_case` | `RTPLAN` metadata could not be inspected. | Validate `RTPLAN` independently with `pynumbra rt inspect-plan`. |
| `rtplan_series_ambiguous_omitted` | `info` | `_load_and_align_dicom_case` | Multiple `RTPLAN` series discovered; summary omitted. | Inspect individual plans explicitly via CLI. |
| `rtstruct_frame_of_reference_mismatch` | `warning` | `_load_and_align_dicom_case` | `RTSTRUCT` `FrameOfReferenceUID` differs from primary volume; omitted. | Register contours explicitly before alignment. |
| `seg_frame_of_reference_mismatch` | `warning` | `_load_and_align_dicom_case` | DICOM `SEG` `FrameOfReferenceUID` differs from primary volume; omitted (2 call sites). | Register `SEG` volume explicitly or verify matching UID. |
| `seg_series_ambiguous_omitted` | `warning` | `_load_and_align_dicom_case` | Multiple `SEG` series found without `--seg-series`. | Pass `--seg-series <key>` (or `'none'`) explicitly. |
| `<prefix>_skipped_<reason>` *(dynamic helper)* | `info` | `_skip_track_b_finding` | Track B survival/recalibration/DCA skipped (`site_survival`, `survival_recalibration`, `survival_dca`) due to `invalid_horizon`, `missing_site_values`, `missing_scores`, `patient_site_leakage`, `fold_fit_failed`, `insufficient_data`, or `scores_out_of_unit_interval`. | Check message text for missing columns, horizon, or site-leakage error. |
| *forwarded manifest code* *(dynamic helper)* | `info` / `warning` | `_export_case_for_slicer_from_studio` | Preserves upstream `CaseManifest` findings during Studio Slicer export. | Address the underlying upstream finding code. |

## `artifacts` (15 call sites + `PrivacyViolation.to_finding()` leak codes)

| Code | Severity | Emitting Function | Trigger Summary | Recommended Action |
| --- | --- | --- | --- | --- |
| `dicom_patient_identity_removed_no` | `info` | `build_deid_receipt` | DICOM `(0012,0062) Patient Identity Removed` remained `'NO'` because pixel-level PHI verification was not attested, zero files were written, or files were quarantined. | Complete pixel/quarantine review before setting `pixel_phi_verified=True`. |
| `free_text_human_qa_required` | `warning` | `deidentify_tabular_csv` | One or more explicitly allowlisted free-text CSV columns were retained. | Perform manual human QA for residual PHI before sharing outputs. |
| `privacy_complementary_suppression_risk` | `warning` | `suppress_small_cells`, `audit_export_privacy` | Row or column with a visible marginal total contains a single suppressed cell, risking back-calculation by subtraction. | Enable `apply_complementary=True` or suppress/omit the marginal total before publication. |
| `privacy_dicom_uid_detected` | `error` | `audit_export_privacy` (via `scan_string_for_leaks`) | Raw DICOM UID prefix (`1.2.840.*` or `2.25.*`) detected in outbound text or file. | Replace raw DICOM UIDs with pseudonymous keys or SHA-256 digests. |
| `privacy_email_detected` | `error` | `audit_export_privacy` (via `scan_string_for_leaks`) | Email address pattern detected in outbound text or file. | Remove personal contact strings from outbound tables, captions, and reports. |
| `privacy_forbidden_term_detected` | `error` | `audit_export_privacy` (via `scan_string_for_leaks`) | Case-insensitive term configured in `PrivacyGateConfig.extra_forbidden_terms` detected. | Redact or rename the flagged term before publishing. |
| `privacy_host_path_detected` | `error` | `audit_export_privacy` (via `scan_string_for_leaks`) | Host filesystem path (`/Users/...`, `/home/...`, `/var/folders/...`, `/private/var/...`, or Windows drive path) detected. | Strip local filesystem paths from provenance fields, titles, and captions. |
| `privacy_iso_date_detected` | `error` | `audit_export_privacy` (via `scan_string_for_leaks`) | ISO calendar date (`YYYY-MM-DD`) detected when `allow_iso_dates=False`. | Replace calendar dates with relative study intervals or disable only when non-PHI. |
| `privacy_non_pseudonymous_id` | `error` | `audit_export_privacy` (via `_scan_nested` & `scan_string_for_leaks`) | Identifier value under `pseudonym_id_keys` lacks an allowed prefix, is non-string, or text contains labeled `MRN` / `Patient ID`. | Map identifiers to pseudonymous prefixes (e.g., `PAT_`, `CASE_`, `SITE_`) before export. |
| `privacy_phi_key_detected` | `error` | `audit_export_privacy` | Forbidden raw PHI or DICOM identifier key (e.g., `PatientName`, `PatientID`, `StudyDate`, `InstitutionName`) present in mapping. | Drop forbidden raw keys before compiling `AuditReport` or publication bundles. |
| `privacy_phone_detected` | `error` | `audit_export_privacy` (via `scan_string_for_leaks`) | Phone number pattern detected in outbound text or file. | Remove contact numbers from outbound strings and files. |
| `privacy_small_cell_suppressed` | `info` | `suppress_small_cells`, `build_table1_cohort_summary` | Non-zero count `0 < n < small_cell_k` masked as `<k`. | Retain `<k` masking in published tables and review any complementary risk warnings. |
| `privacy_ssn_detected` | `error` | `audit_export_privacy` (via `scan_string_for_leaks`) | SSN-like pattern detected in outbound text or file. | Remove or redact sensitive numeric strings prior to export. |
| `pseudonym_rng_seeded` | `info` | `build_deid_receipt` | Deterministic PRNG seed was used for pseudonyms, date offsets, or UID remappings. | Omit `seed` on real cohorts (reserved strictly for reproducible synthetic testing). |
| `tabular_shifted_dates_retained` | `info` | `deidentify_tabular_csv` | Shifted calendar dates were retained (`date_mode="shift"`) to preserve intra-patient intervals. | Confirm whether `date_mode="relative"` or `"drop"` is required under your protocol. |
| `vault_not_persisted_one_way` | `info` | `build_deid_receipt` | One-way irreversible mode selected (`vault_mode="none"`); no linkage vault was persisted. | Confirm irreversible de-identification is intended before discarding source access. |
| `vault_unencrypted_json_os_encryption_required` | `warning` | `PseudonymRegistry.save_vault` | Linkage vault saved in plaintext JSON format with POSIX `0o600` permissions. | Store only on full-disk encrypted OS storage controlled by the honest broker, or use `vault_format="encrypted"`. |
| *rehydrated finding code* *(dynamic helper)* | `info` / `warning` / `error` / `critical` | `_normalize_finding` (`report.py`) | Validates and rehydrates upstream `Finding` entries into `AuditReport.findings`. | Inspect and resolve the underlying upstream finding code. |
