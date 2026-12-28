export type NavSectionId =
  | "overview"
  | "mpr"
  | "neural"
  | "cohort"
  | "analytics"
  | "discovery"
  | "models";

export type SessionMode = "imaging" | "tabular" | "imaging_tabular" | "empty";

export type FindingSeverity = "info" | "warning" | "error" | "critical";

export interface FindingItem {
  code: string;
  severity: FindingSeverity;
  message: string;
  source?: string;
}

export interface OverlayMeta {
  label: string;
  kind?: string;
  colormap?: string;
  intensity_unit?: string;
  min?: number;
  max?: number;
  baseline_description?: string;
  notes?: string;
}

export interface CaseSummary {
  case_id: string;
  subgroup?: string | null;
  shape: number[];
  spacing_mm: number[];
  coordinate_system?: string;
  intensity_unit?: string;
  modalities_present?: Record<string, boolean>;
  available_overlays?: Record<string, OverlayMeta> | string[];
  available_reference_masks?: string[];
  default_reference_mask_key?: string | null;
  has_reference_mask?: boolean;
  has_prediction_mask?: boolean;
  has_error_map?: boolean;
  has_overlay_map?: boolean;
  overlay_label?: string;
  metrics?: Record<string, number | null>;
  notes?: string;
  timepoint?: string | null;
  rtplan_summary?: Record<string, unknown> | null;
  initial_crosshair?: {
    s: number;
    r: number;
    c: number;
    reason?: string;
    air_padded_slices?: number;
  } | null;
}

export interface ModelSpecSummary {
  name?: string;
  framework?: string;
  task?: string;
  version?: string | null;
  checkpoint_sha256?: string | null;
  output_names?: string[];
}

export interface OverviewPayload {
  title: string;
  is_synthetic_demo: boolean;
  session_mode?: SessionMode;
  has_imaging?: boolean;
  n_cases: number;
  has_tabular: boolean;
  n_tabular_samples: number;
  cases: CaseSummary[];
  model_spec: ModelSpecSummary | null;
  has_cohort: boolean;
  has_graph: boolean;
  has_channels: boolean;
  has_comparison: boolean;
  has_analytics: boolean;
  has_interventions: boolean;
  has_discovery: boolean;
  has_nlp: boolean;
  n_manifests: number;
  n_case_manifests: number;
  findings?: FindingItem[];
  adapter_switch?: {
    previous_model_key: string;
    active_model_key: string;
    reason: string;
    non_hu_warning?: boolean;
  };
}

export interface WorkspacePreset {
  key: string;
  label: string;
  description: string;
}

export interface AvailableModel {
  key: string;
  name: string;
  framework: string;
  capabilities: string[];
  is_demo_adapter: boolean;
  weights_status: string;
  checkpoint_sha256: string | null;
  is_multimodal: boolean;
  compatible_with_session?: boolean;
  output_names: string[];
}

export interface WorkspaceStatusPayload {
  preset_key: string;
  session_mode?: SessionMode;
  has_imaging?: boolean;
  available_presets: WorkspacePreset[];
  active_model_key: string | null;
  active_model_compatible?: boolean;
  available_models: AvailableModel[];
  can_scan_dicom: boolean;
  can_export_slicer: boolean;
  can_load_tabular: boolean;
  can_inspect_csv?: boolean;
  has_torch: boolean;
  max_batch_cases?: number;
  memory_note?: string;
  local_data_hints: string[];
  local_tabular_hints: string[];
}

export interface TabularFeatureStat {
  name: string;
  n_observed: number;
  n_missing: number;
  missing_fraction: number | null;
  min: number | null;
  median: number | null;
  mean: number | null;
  std: number | null;
  unit?: string | null;
}

export interface TabularModalitySummary {
  name?: string;
  modality?: string;
  n_features?: number;
  n_samples?: number;
  overall_missing_fraction?: number | null;
  missing_fraction?: number | null;
  n_lineage_steps?: number;
  lineage?: Array<Record<string, unknown>>;
  features?: TabularFeatureStat[];
  feature_names?: string[];
}

export interface TabularRowPreview {
  case_id: string;
  patient_id: string;
  subgroup: string | null;
  event_time: number | null;
  event_observed: number | null;
  label: number | null;
  score: number | null;
  n_missing_features: number;
  n_total_features: number;
  missing_fraction: number;
  modality_missing: Record<string, number>;
}

export interface PatientCluster {
  patient_id: string;
  case_ids: string[];
  site_ids: string[];
  case_count: number;
  timepoint_counts: Record<string, number>;
  distinct_timepoint_count: number;
  missing_timepoint_count: number;
  cross_site: boolean;
}

export interface LabelDiscordanceSummary {
  secondary_label: string;
  n_compared: number;
  discordant_count: number;
  agreement_rate: number | null;
  discordance_rate: number | null;
  cohen_kappa: number | null;
  confusion: Record<string, Record<string, number>>;
  per_site_discordance: Record<string, number>;
  per_site_compared: Record<string, number>;
  per_site_discordance_rate: Record<string, number | null>;
}

export interface CovariateSiteStats {
  n_finite: number;
  median: number | null;
  iqr: number | null;
  mean: number | null;
  std: number | null;
}

export interface CovariateShiftSummary {
  field_name: string;
  site_stats: Record<string, CovariateSiteStats>;
  pairwise_smd: Record<string, number | null>;
  max_abs_smd: number | null;
  max_smd_site_pair: [string, string] | null;
}

export interface CohortAuditPayload {
  n_rows: number;
  n_unique_cases: number;
  n_unique_patients: number;
  sites: string[];
  duplicate_case_ids: string[];
  duplicate_case_counts: Record<string, number>;
  repeat_patient_clusters: PatientCluster[];
  cross_site_patient_ids: string[];
  placeholder_patient_id_counts: Record<string, number>;
  placeholder_row_count: number;
  patient_id_collapse_flagged: boolean;
  max_cases_per_patient: number;
  max_patient_case_share: number;
  metadata_columns: string[];
  overall_missingness: Record<string, number>;
  site_missingness: Record<string, Record<string, number>>;
  missingness_gap_by_field: Record<string, number>;
  max_missingness_gap: number;
  label_discordance: Record<string, LabelDiscordanceSummary>;
  site_class_counts: Record<string, Record<string, number>>;
  site_label_prevalence: Record<string, Record<string, number>>;
  max_prevalence_spread: number;
  prevalence_shift_flagged: boolean;
  numeric_covariate_shift: Record<string, CovariateShiftSummary>;
  findings: FindingItem[];
}

export interface CohortAuditMeta {
  n_metadata_columns_total: number;
  n_metadata_columns_included: number;
  metadata_columns: string[];
  metadata_columns_truncated: boolean;
}

export interface TabularPayload {
  format?: string;
  cohort_name?: string;
  n_samples?: number;
  n_patients?: number;
  n_features_total?: number;
  has_survival?: boolean;
  time_unit?: string | null;
  n_events?: number | null;
  n_censored?: number | null;
  has_labels?: boolean;
  has_scores?: boolean;
  source_sha256?: string;
  modalities?: TabularModalitySummary[];
  subgroup_column?: string | null;
  subgroup_counts?: Record<string, number>;
  subgroup_distributions?: Record<string, Record<string, number>>;
  rows_truncated?: boolean;
  n_rows_shown?: number;
  rows?: TabularRowPreview[];
  rows_preview?: Array<Record<string, unknown>>;
  lineage?: Array<Record<string, unknown>>;
  cohort_audit?: CohortAuditPayload | null;
  cohort_audit_meta?: CohortAuditMeta | null;
  survival_horizon?: number | null;
  horizon_source?: string | null;
  findings?: FindingItem[];
  [key: string]: unknown;
}

export interface MetricSummary {
  metric_name: string;
  n_cases: number;
  n_patients: number;
  n_finite: number;
  n_missing_or_nonfinite: number;
  mean: number | null;
  std: number | null;
  median: number | null;
  iqr: number | null;
  ci_low: number | null;
  ci_high: number | null;
  ci_level: number;
}

export interface CohortPayload {
  n_included_cases: number;
  n_excluded_cases: number;
  n_included_patients: number;
  ci_level: number;
  n_bootstrap: number;
  seed: number;
  overall: Record<string, MetricSummary>;
  by_subgroup: Record<string, Record<string, MetricSummary>>;
  excluded_reasons: Record<string, string | null>;
  findings: FindingItem[];
}

export interface KaplanMeierAtRiskRow {
  time: number;
  n_at_risk: number;
  n_events: number;
  n_censored: number;
}

export interface KmAtRiskSummaryRow {
  time: number;
  time_end: number;
  n_at_risk: number;
  n_events: number;
  n_censored: number;
  is_binned: boolean;
}

export interface KaplanMeierPayload {
  n_samples: number;
  n_events: number;
  n_censored: number;
  time_unit: string;
  ci_level: number;
  times: number[];
  survival: number[];
  ci_low: Array<number | null>;
  ci_high: Array<number | null>;
  censored_times: number[];
  censored_survival: number[];
  at_risk_table: KaplanMeierAtRiskRow[];
  median_survival: number | null;
  findings: FindingItem[];
}

export interface StratifiedKmGroup {
  label: string;
  n: number;
  n_events: number;
  median_survival: number | null;
  curve: KaplanMeierPayload;
}

export interface StratifiedKmPayload {
  time_unit: string;
  n_groups: number;
  n_missing_excluded: number;
  missing_note: string;
  groups: StratifiedKmGroup[];
}

export interface SurvivalEndpointPayload {
  label: string;
  time_unit: string;
  n_samples: number;
  n_events: number;
  n_censored: number;
  kaplan_meier: KaplanMeierPayload;
  kaplan_meier_at_risk_summary?: KmAtRiskSummaryRow[] | null;
  stratified_km?: Record<string, StratifiedKmPayload>;
}

export interface SurvivalMetricsPayload {
  n_samples: number;
  n_events: number;
  censoring_fraction: number;
  n_comparable_pairs: number;
  c_index: number | null;
  ipcw_brier_by_horizon: Record<string, number | null>;
  findings: FindingItem[];
}

export interface CompetingRisksPayload {
  n_samples: number;
  target_event: number;
  n_target_events: number;
  n_competing_events: number;
  n_censored: number;
  event_times: number[];
  aalen_johansen_cif: number[];
  naive_one_minus_km: number[];
  cif_by_horizon: Record<string, number>;
  cause_specific_c_index: number | null;
  findings: FindingItem[];
}

export interface SurvivalCalibrationBin {
  bin_index: number;
  n_samples: number;
  n_events_by_horizon: number;
  mean_predicted_event_probability: number | null;
  km_observed_event_probability: number | null;
}

export interface SurvivalCalibrationPayload {
  n_samples: number;
  n_events: number;
  n_events_by_horizon: number;
  n_censored_before_horizon: number;
  censoring_fraction_before_horizon: number | null;
  horizon_time: number;
  observed_event_probability: number | null;
  mean_predicted_event_probability: number | null;
  oe_ratio: number | null;
  calibration_in_the_large: number | null;
  calibration_intercept: number | null;
  calibration_slope: number | null;
  ipcw_brier_score: number | null;
  n_bins: number;
  bins: SurvivalCalibrationBin[];
  findings: FindingItem[];
}

export interface SurvivalRecalibratorPayload {
  method: string;
  horizon_time: number;
  intercept: number;
  baseline_log_cumulative_hazard: number;
  slope: number;
  clip_eps: number;
  n_fit_samples: number;
  n_fit_events: number;
  n_fit_events_by_horizon: number;
  n_fit_censored_before_horizon: number;
  observed_event_probability: number;
  converged: boolean;
  l2_penalty: number;
  input_source: string;
}

export interface SurvivalRecalibrationFold {
  fold_id: string;
  held_out_site: string;
  n_train: number;
  n_test: number;
  train_sites: string[];
  recalibrator: SurvivalRecalibratorPayload;
  calibration: SurvivalCalibrationPayload;
  raw_calibration: SurvivalCalibrationPayload | null;
}

export interface SurvivalRecalibrationPayload {
  evaluation_mode: string;
  method: string;
  horizon_time: number;
  horizon_source: string | null;
  n_sites: number;
  n_samples: number;
  n_events: number;
  folds: SurvivalRecalibrationFold[];
  recalibrated_calibration: SurvivalCalibrationPayload;
  raw_calibration: SurvivalCalibrationPayload | null;
  findings: FindingItem[];
}

export interface SiteSurvivalSummary {
  site_id: string;
  n_samples: number;
  n_events: number;
  event_rate: number | null;
  c_index: number | null;
  c_index_ci_low: number | null;
  c_index_ci_high: number | null;
  ipcw_auroc: number | null;
  ipcw_brier_score: number | null;
  oe_ratio: number | null;
  observed_event_probability: number | null;
  mean_predicted_event_probability: number | null;
}

export interface SiteSurvivalPayload {
  n_samples: number;
  n_events: number;
  event_rate: number | null;
  n_sites: number;
  horizon_time: number | null;
  horizon_source?: string | null;
  n_bootstrap?: number;
  seed?: number;
  predicted_survival_source?: string | null;
  pooled_c_index: number | null;
  pooled_c_index_ci_low: number | null;
  pooled_c_index_ci_high: number | null;
  weighted_within_site_c_index: number | null;
  pooled_vs_within_site_gap: number | null;
  worst_site_c_index: number | null;
  event_rate_spread: number | null;
  pooled_ipcw_auroc: number | null;
  pooled_ipcw_brier_score: number | null;
  pooled_oe_ratio: number | null;
  pooled_observed_event_probability: number | null;
  pooled_mean_predicted_event_probability: number | null;
  site_summaries: SiteSurvivalSummary[];
  findings: FindingItem[];
}

export interface DecisionCurvePayload {
  n_samples: number;
  n_positive: number;
  prevalence: number;
  thresholds: number[];
  net_benefit_model: number[];
  net_benefit_all: number[];
  net_benefit_none: number[];
  net_interventions_avoided_per_100: number[];
  findings: FindingItem[];
}

export interface SurvivalDecisionCurvePayload {
  n_samples: number;
  n_events: number;
  horizon_time: number;
  horizon_source?: string | null;
  risk_source?: string | null;
  observed_event_probability: number;
  censoring_fraction_before_horizon: number;
  thresholds: number[];
  net_benefit_model: number[];
  net_benefit_all: number[];
  net_benefit_none: number[];
  net_interventions_avoided_per_100: number[];
  positive_threshold_min: number | null;
  positive_threshold_max: number | null;
  findings: FindingItem[];
}

export interface ClassificationMetricsPayload {
  n_samples: number;
  n_positive: number;
  n_negative: number;
  prevalence: number;
  threshold: number;
  probabilities_calibrated: boolean;
  confusion_matrix: {
    tp: number;
    fp: number;
    tn: number;
    fn: number;
  };
  auroc: number | null;
  auprc: number | null;
  sensitivity: number | null;
  specificity: number | null;
  ppv: number | null;
  npv: number | null;
  f1: number | null;
  balanced_accuracy: number | null;
  findings: FindingItem[];
}

export interface ClassificationCurvesPayload {
  n_samples: number;
  n_positive: number;
  n_negative: number;
  prevalence: number;
  threshold: number;
  auroc: number | null;
  auprc: number | null;
  fpr: number[];
  tpr: number[];
  roc_thresholds: Array<number | null>;
  precision: number[];
  recall: number[];
  pr_thresholds: number[];
  operating_fpr: number | null;
  operating_tpr: number | null;
  operating_precision: number | null;
  operating_recall: number | null;
  findings: FindingItem[];
}

export interface ClassificationCIPayload {
  n_samples: number;
  n_positive: number;
  n_negative: number;
  n_bootstrap: number;
  ci_level: number;
  seed: number;
  auroc: number | null;
  auroc_ci_low: number | null;
  auroc_ci_high: number | null;
  auprc: number | null;
  auprc_ci_low: number | null;
  auprc_ci_high: number | null;
  findings: FindingItem[];
}

export interface CalibrationPayload {
  brier_score: number | null;
  expected_calibration_error: number | null;
  max_calibration_error: number | null;
  prevalence: number | null;
  n_samples: number;
  n_bins: number;
  bin_counts: number[];
  bin_confidences: Array<number | null>;
  bin_accuracies: Array<number | null>;
  observed_rate: number | null;
  expected_rate: number | null;
  oe_ratio: number | null;
  calibration_intercept: number | null;
  calibration_slope: number | null;
  converged: boolean;
  findings: FindingItem[];
}

export interface RiskCoveragePayload {
  coverages: number[];
  risks: number[];
  aurc: number | null;
  n_samples: number;
}

export interface DvhCurvePayload {
  roi_name: string;
  dose_unit: string;
  volume_unit: string;
  voxel_count: number;
  volume_cc: number;
  min_gy: number;
  max_gy: number;
  mean_gy: number;
  d98_gy: number;
  d95_gy: number;
  d50_gy: number;
  d2_gy: number;
  bin_width_gy: number;
  n_bins: number;
  curve_dose_gy?: number[];
  curve_volume_pct?: number[];
}

export interface RoiDoseErrorPayload {
  roi_name: string;
  dose_unit: string;
  volume_unit: string;
  voxel_count: number;
  volume_cc: number;
  mae_gy: number;
  rmse_gy: number;
  bias_gy: number;
  max_abs_error_gy: number;
  dmean_error_gy: number;
  d98_error_gy: number;
  d95_error_gy: number;
  d50_error_gy: number;
  d2_error_gy: number;
  dmax_error_gy: number;
}

export interface DoseEvaluationPayload {
  case: { case_id?: string; patient_id?: string } | null;
  dose_unit: string;
  evaluated_region: string;
  global_mae_gy: number;
  global_rmse_gy: number;
  global_bias_gy: number;
  dvh_score_gy: number | null;
  roi_errors: Record<string, RoiDoseErrorPayload>;
  findings: FindingItem[];
}

export interface SiteMetricComparisonPayload {
  site_name: string;
  metric_name: string;
  reference_mean: number | null;
  external_mean: number | null;
  delta_mean: number | null;
  delta_ci_low: number | null;
  delta_ci_high: number | null;
  lower_is_better: boolean;
  degradation_detected: boolean;
  reference_n_patients: number;
  external_n_patients: number;
}

export interface ExternalValidationPayload {
  reference_site_name: string;
  reference_cohort: CohortPayload;
  external_cohorts: Record<string, CohortPayload>;
  comparisons: Record<string, Record<string, SiteMetricComparisonPayload>>;
  findings: FindingItem[];
}

export interface AnalyticsPayload {
  calibration?: CalibrationPayload | null;
  risk_coverage?: RiskCoveragePayload | null;
  dvh_curves?: Record<string, DvhCurvePayload>;
  dvh_reference_roi?: string | null;
  dose_evaluation?: DoseEvaluationPayload | null;
  classification?: ClassificationMetricsPayload | null;
  classification_curves?: ClassificationCurvesPayload | null;
  classification_ci?: ClassificationCIPayload | null;
  survival?: SurvivalMetricsPayload | null;
  kaplan_meier?: KaplanMeierPayload | null;
  kaplan_meier_at_risk_summary?: KmAtRiskSummaryRow[] | null;
  stratified_km?: Record<string, StratifiedKmPayload>;
  survival_endpoints?: Record<string, SurvivalEndpointPayload>;
  site_survival?: SiteSurvivalPayload | null;
  survival_dca?: SurvivalDecisionCurvePayload | null;
  survival_recalibration?: SurvivalRecalibrationPayload | null;
  competing_risks?: CompetingRisksPayload | null;
  decision_curve?: DecisionCurvePayload | null;
  external_validation?: ExternalValidationPayload | null;
  [key: string]: unknown;
}

export interface CsvSuggestedMapping {
  time_col: string | null;
  event_col: string | null;
  label_col: string | null;
  score_col: string | null;
  subgroup_col: string | null;
  site_col: string | null;
  patient_col: string | null;
}

export interface InspectCsvResponse {
  headers: string[];
  preview_rows: string[][];
  row_count_capped: boolean;
  suggested_mapping: CsvSuggestedMapping;
}

export interface LoadTabularRequest {
  path: string;
  format: "auto" | "csv" | "cbioportal";
  time_col: string | null;
  event_col: string | null;
  label_col: string | null;
  score_col: string | null;
  subgroup_col: string | null;
  site_col: string | null;
  patient_col: string | null;
  time_unit: string;
  survival_horizon: number | null;
}

export interface DicomSeriesItem {
  series_key?: string;
  modality?: string;
  n_instances?: number;
  num_instances?: number;
  rows?: number | null;
  columns?: number | null;
  sop_class_name?: string;
  frame_of_reference_key?: string | null;
  label?: string;
}

export interface DicomCaseRecommendedSeries {
  ct_series: string | null;
  rtstruct_series: string | null;
  rtdose_series: string | null;
  seg_series: string | null;
}

export interface DicomCaseGroup {
  case_id: string;
  patient_id: string;
  patient_key?: string | null;
  study_key?: string | null;
  modalities: string[];
  modality_counts: Record<string, number>;
  primary_series_count: number;
  total_instances: number;
  primary_slices: number | null;
  recommended_series: DicomCaseRecommendedSeries;
  pairing_hints: string[];
  loadable: boolean;
  unloaded_reason?: string | null;
  series: DicomSeriesItem[];
}

export interface DicomBatchCaseSpec {
  case_id: string;
  patient_id?: string | null;
  ct_series?: string | null;
  rtstruct_series?: string | null;
  rtdose_series?: string | null;
  seg_series?: string | null;
}

export interface DicomBatchLoadRequest {
  path: string;
  cases: DicomBatchCaseSpec[];
  recursive: boolean;
  append: boolean;
  max_cases?: number | null;
}

export interface DicomBatchSkippedItem {
  case_id: string;
  error_code: string;
  reason: string;
}

export interface DicomBatchLoadResponse {
  n_requested: number;
  n_loaded: number;
  n_skipped: number;
  loaded_case_ids: string[];
  skipped: DicomBatchSkippedItem[];
  append: boolean;
  max_batch_cases: number;
  batch_cap_applied: boolean;
  memory_note: string;
  overview: OverviewPayload;
}

export interface ScanDicomResponse {
  directory?: string;
  directory_name?: string;
  series?: DicomSeriesItem[];
  cases?: DicomCaseGroup[];
  n_cases?: number;
  n_loadable_cases?: number;
  max_batch_cases?: number;
  memory_note?: string;
  ct_series?: DicomSeriesItem[];
  rtstruct_series?: DicomSeriesItem[];
  rtdose_series?: DicomSeriesItem[];
  seg_series?: DicomSeriesItem[];
  skipped?: Record<string, number>;
  [key: string]: unknown;
}

export interface BrowseResponse {
  current_path: string;
  parent_path: string | null;
  bookmarks: Array<{ label: string; path: string }>;
  entries: Array<{ name: string; path: string; has_session_json: boolean }>;
  files?: Array<{ name: string; path: string; ext: string }>;
  n_files_here: number;
  has_session_json: boolean;
}

export interface SlicePayload {
  case_id: string;
  plane: "axial" | "coronal" | "sagittal";
  index: number;
  max_index: number;
  stride: number;
  stride_r: number;
  stride_c: number;
  shape_3d: number[];
  spacing_mm: number[];
  height: number;
  width: number;
  pixel_aspect: number;
  physical_height_mm: number;
  physical_width_mm: number;
  flip_vertical: boolean;
  intensity_unit: string;
  volume_min: number;
  volume_max: number;
  image: number[][];
  reference_mask: number[][] | null;
  reference_mask_key: string | null;
  prediction_mask: number[][] | null;
  error_map: number[][] | null;
  overlay_key: string | null;
  overlay_meta: OverlayMeta | null;
  overlay_map: number[][] | null;
  overlay_label: string;
  overlay_min: number | null;
  overlay_max: number | null;
}

export interface VoxelPayload {
  case_id: string;
  voxel_index: [number, number, number];
  lps_mm: [number, number, number];
  coordinate_system: string;
  intensity: number;
  intensity_unit: string;
  reference_mask_key: string | null;
  in_reference_mask: boolean | null;
  in_prediction_mask: boolean | null;
  error_code: number | null;
  overlays: Record<string, { value: number; unit: string; label: string }>;
}

export interface ExecutedGraphNode {
  node_id: string;
  module_name: string;
  module_type: string;
  call_index: number;
  execution_order: number;
  parent_path: string | null;
  depth: number;
  is_leaf: boolean;
  param_count: number;
  input_shapes: number[][];
  output_shapes: number[][];
  dtype: string;
}

export interface ExecutedGraphEdge {
  source: string;
  target: string;
  tensor_shape: number[];
  dtype: string;
}

export interface ExecutedGraphPayload {
  model_name: string;
  trace_method: string;
  fx_traceable: boolean;
  nodes: ExecutedGraphNode[];
  edges: ExecutedGraphEdge[];
  reused_modules: string[];
  unexecuted_modules: string[];
  findings: FindingItem[];
  mermaid?: string;
}

export interface ExplorerLayerSummary {
  node_id: string;
  layer_name: string;
  module_type: string;
  call_index: number;
  param_count: number;
  output_shape: number[];
  n_channels: number;
}

export interface ExplorerOverviewPayload {
  case_id: string;
  model_key: string;
  model_spec: ModelSpecSummary | null;
  is_multimodal: boolean;
  modalities_present: Record<string, boolean>;
  branch_present: Record<string, boolean> | null;
  branch_provenance: Record<string, string> | null;
  branch_simulated: Record<string, boolean> | null;
  compatible_with_case: boolean;
  active_branches: Record<string, boolean> | null;
  branch_norms: Record<string, number> | null;
  cls_probs: number[] | null;
  crop_shape: number[];
  was_cropped: boolean;
  slice_index: number;
  max_slice_index: number;
  input_slice: number[][];
  baseline_prob_slice: number[][] | null;
  baseline_mean_prob: number | null;
  executed_graph: ExecutedGraphPayload | null;
  layers: ExplorerLayerSummary[];
  findings?: FindingItem[];
}

export interface ExplorerChannelMap {
  channel_index: number;
  mean: number;
  std: number;
  zero_fraction: number;
  is_dead: boolean;
  is_saturated: boolean;
  slice_map: number[][];
}

export interface ExplorerLayerMapsPayload {
  case_id: string;
  layer_name: string;
  slice_index: number;
  shape: number[];
  global_min: number;
  global_max: number;
  channels: ExplorerChannelMap[];
}

export interface ExplorerAblationPayload {
  case_id: string;
  layer_name: string;
  channels: number[];
  mode: string;
  slice_index: number;
  target_source: string;
  slice_source: string;
  baseline_scalar: number;
  intervened_scalar: number;
  target_delta: number;
  control_delta_mean: number | null;
  delta_vs_control: number | null;
  baseline_prob_slice: number[][];
  intervened_prob_slice: number[][];
  diff_slice: number[][];
}

export interface ExplorerOcclusionPayload {
  case_id: string;
  center: [number, number, number];
  radius: number;
  fill_value: number;
  baseline_scalar: number;
  intervened_scalar: number;
  target_delta: number;
  occluded_input_slice: number[][];
  baseline_prob_slice: number[][];
  intervened_prob_slice: number[][];
  diff_slice: number[][];
}

export interface ExplorerMultimodalProbePayload {
  case_id: string;
  active_branches: Record<string, boolean>;
  branch_norms: Record<string, number>;
  fusion_l2_shift: number;
  baseline_recurrence_prob: number | null;
  intervened_recurrence_prob: number | null;
  recurrence_prob_delta: number | null;
  baseline_mean_seg_prob: number | null;
  intervened_mean_seg_prob: number | null;
  seg_prob_delta: number | null;
  slice_index: number;
  baseline_prob_slice: number[][] | null;
  intervened_prob_slice: number[][] | null;
  diff_slice: number[][] | null;
}

export interface FailureCluster {
  cluster_id: number;
  n_cases: number;
  n_patients: number;
  mean_error: number;
  median_error: number;
  case_ids: string[];
  centroid: number[];
}

export interface FactorEnrichment {
  factor_name: string;
  level: string;
  n_cases: number;
  n_failures: number;
  failure_rate: number;
  baseline_failure_rate: number;
  risk_difference: number;
  relative_risk: number | null;
  permutation_p_value: number | null;
}

export interface FailureDiscoveryPayload {
  n_cases: number;
  n_patients: number;
  n_failure_cases: number;
  failure_threshold: number;
  n_clusters: number;
  clusters: FailureCluster[];
  mean_bootstrap_ari: number | null;
  bootstrap_ari_std: number | null;
  min_stability_ari: number | null;
  stability_passed: boolean | null;
  enrichments: FactorEnrichment[];
  findings: FindingItem[];
}

export interface RepresentationPoint {
  case_id: string;
  subgroup?: string | null;
  x: number;
  y: number;
  dice?: number | null;
  error_score?: number | null;
  cluster_id?: number | null;
}

export interface ModalityMatrixRow {
  case_id: string;
  subgroup?: string | null;
  modalities: Record<string, boolean>;
}

export interface DiscoveryPayload {
  failure_discovery: FailureDiscoveryPayload | null;
  representation_points: RepresentationPoint[];
  modality_columns: string[];
  modality_matrix: ModalityMatrixRow[];
}

export interface InterventionsPayload {
  occlusion: Record<string, unknown> | null;
  attribution: Record<string, unknown> | null;
  modality_ablation: {
    baseline_score?: number;
    entries?: Array<{
      modality?: string;
      ablated_score?: number;
      score_delta?: number;
      delta?: number;
      relative_drop?: number;
      [key: string]: unknown;
    }>;
    modalities?: Array<Record<string, unknown>>;
    dropped_modalities?: Array<Record<string, unknown>>;
    findings?: FindingItem[];
    [key: string]: unknown;
  } | null;
  modality_ablation_meta: {
    scope?: string;
    case_id?: string;
    target_name?: string;
    target_unit?: string;
    baseline_score?: number;
    source?: string;
    is_heuristic?: boolean;
    is_synthetic_demo?: boolean;
    note?: string;
    [key: string]: unknown;
  } | null;
}

export interface NlpFieldMetric {
  field_name: string;
  weight: number;
  n_cases: number;
  n_answered: number;
  n_abstained: number;
  n_correct: number;
  n_verified_grounded: number;
  n_unsupported: number;
  n_spans_total: number;
  n_spans_hallucinated: number;
  accuracy: number | null;
  selective_accuracy: number | null;
  abstention_rate: number | null;
  grounding_rate: number | null;
  hallucination_rate: number | null;
}

export interface NlpClaimAudit {
  case_id: string;
  doc_id: string | null;
  field_name: string;
  exact_match: boolean;
  abstained: boolean;
  span_status: string;
  start: number | null;
  end: number | null;
  doc_sha256: string | null;
}

export interface NlpPayload {
  n_records: number;
  n_claims_evaluated: number;
  n_answered: number;
  n_abstained: number;
  n_verified_grounded: number;
  n_spans_total: number;
  n_spans_hallucinated: number;
  exact_accuracy: number | null;
  severity_weighted_accuracy: number | null;
  selective_accuracy: number | null;
  abstention_rate: number | null;
  evidence_grounding_rate: number | null;
  unsupported_claim_rate: number | null;
  hallucinated_citation_rate: number | null;
  field_metrics: Record<string, NlpFieldMetric>;
  claim_audits: NlpClaimAudit[];
  findings?: FindingItem[];
}

export interface ComparisonPayload {
  model_a_name: string;
  model_b_name: string;
  model_a_key?: string;
  model_b_key?: string;
  case_id?: string;
  output_name: string;
  prediction_max_abs_diff: number;
  prediction_mean_abs_diff: number;
  prediction_dice: number | null;
  target_scalar_a: number | null;
  target_scalar_b: number | null;
  target_delta: number | null;
  layer_cka: Record<string, number>;
  was_cropped?: boolean;
  crop_shape?: number[];
  max_cka_samples?: number;
  findings: FindingItem[];
}

export interface EvaluateCohortResponse {
  model_key: string;
  evaluation_scope: string;
  n_requested: number;
  n_evaluated_full: number;
  n_evaluated_cropped: number;
  n_missing_reference: number;
  case_scopes: Record<string, string>;
  cohort: CohortPayload | null;
  findings?: FindingItem[];
}

export interface ExportSlicerResponse {
  case_id?: string;
  output_dir?: string;
  files?: string[] | Record<string, string>;
  [key: string]: unknown;
}

export interface StudioAppData {
  overview: OverviewPayload;
  status: WorkspaceStatusPayload;
  tabular: TabularPayload | null;
  cohort: CohortPayload | null;
  imagingAudit?: CohortAuditPayload | null;
  analytics: AnalyticsPayload | null;
  discovery?: DiscoveryPayload | null;
  nlp?: NlpPayload | null;
  manifests: Array<Record<string, unknown>>;
  findings: FindingItem[];
}
