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

export interface CaseSummary {
  case_id: string;
  subgroup?: string | null;
  shape: number[];
  spacing_mm: number[];
  intensity_unit?: string;
  modalities_present?: Record<string, boolean>;
  available_overlays?: string[];
  available_masks?: string[];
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
  local_data_hints: string[];
  local_tabular_hints: string[];
}

export interface TabularModalitySummary {
  name?: string;
  modality?: string;
  n_features?: number;
  n_samples?: number;
  missing_fraction?: number | null;
  feature_names?: string[];
}

export interface TabularPayload {
  format?: string;
  cohort_name?: string;
  n_samples?: number;
  n_patients?: number;
  n_features_total?: number;
  time_unit?: string;
  modalities?: TabularModalitySummary[];
  findings?: FindingItem[];
  cohort_audit?: Record<string, unknown> | null;
  subgroup_distributions?: Record<string, unknown> | null;
  rows_preview?: Array<Record<string, unknown>>;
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
  num_instances?: number;
  rows?: number | null;
  columns?: number | null;
  label?: string;
}

export interface ScanDicomResponse {
  directory?: string;
  series?: DicomSeriesItem[];
  ct_series?: DicomSeriesItem[];
  rtstruct_series?: DicomSeriesItem[];
  rtdose_series?: DicomSeriesItem[];
  seg_series?: DicomSeriesItem[];
  [key: string]: unknown;
}

export interface BrowseResponse {
  current_path: string;
  parent_path: string | null;
  bookmarks: Array<{ label: string; path: string }>;
  entries: Array<{ name: string; path: string; has_session_json: boolean }>;
  n_files_here: number;
  has_session_json: boolean;
}

export interface StudioAppData {
  overview: OverviewPayload;
  status: WorkspaceStatusPayload;
  tabular: TabularPayload | null;
  cohort: Record<string, unknown> | null;
  analytics: Record<string, unknown> | null;
  manifests: Array<Record<string, unknown>>;
  findings: FindingItem[];
}
