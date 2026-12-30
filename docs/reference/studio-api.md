# Studio HTTP API & Session Schema Reference

Authoritative reference for PyNumbra Studio's zero-dependency localhost HTTP
server (`pynumbra.studio.server`), workspace controller
(`pynumbra.studio.workspace`), and `StudioSession` `schema_version: "2.0"`
serialization format (`pynumbra.studio.session`).

## Server Security & Privacy Boundaries

| Property | Contract |
| --- | --- |
| Bind address | `127.0.0.1:8765` by default (`ThreadingHTTPServer` in `create_studio_server` / `serve_studio`). `host` is strictly validated to resolve to a loopback address (`127.0.0.1`, `localhost`, `::1`, or canonical loopback IP without zone ID or IPv4-mapped IPv6); non-loopback or empty/whitespace-padded hosts raise `InputError`. |
| External network calls | None. All HTML, JS, CSS, and font assets are bundled offline under the Studio static directory. |
| Zero-PHI-egress | No telemetry, cloud calls, or external CDNs. Tabular CSV loaders replace raw IDs with sequential `PAT_0000` / `CASE_0000` pseudonyms. |
| Request origin & media type | `GET` and `POST` handlers enforce an exact `Host` header for the bound loopback host/port, a matching `http://...` `Origin` header when present, and reject `Sec-Fetch-Site: cross-site` (`403 Forbidden`). All `POST` routes require `Content-Type: application/json` (`415 Unsupported Media Type` otherwise). |
| Static asset path safety | `/assets/...` rejects `\x00`, `\`, `..`, `%00`, `%2e`, `%2f`, `%5c`, decoded traversal segments, and symlinks resolving outside `_static`. |
| Request body limit | `POST` JSON bodies are capped at 2 MiB (`2 * 1024 * 1024` bytes). |
| Response headers | All JSON, HTML, and static byte responses emit `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, and a restrictive offline `Content-Security-Policy` (`default-src 'self'`, `script-src 'self'`, `connect-src 'self'`, `object-src 'none'`, `frame-ancestors 'none'`). JSON responses also set `Cache-Control: no-store`. |
| Error status codes | `200 OK`, `400 Bad Request` (`InputError`, `ValueError`, `TypeError`, `KeyError`, `FileNotFoundError`, `IsADirectoryError`, `NotADirectoryError`, `OSError`, `PyNumbraError`, with path-free sanitized messages on filesystem/session errors), `403 Forbidden` (disallowed `Host`/`Origin`/`Sec-Fetch-Site`, or `PermissionError` on `POST`), `404 Not Found` (unknown route/asset/case), `415 Unsupported Media Type` (`POST` without `Content-Type: application/json`), `422 Unprocessable Entity` (`CapabilityError`, e.g., imaging routes on tabular-only sessions). |

## Zero-Frontend-Math Contract

All scientific, statistical, geometric, attribution, survival, calibration,
recalibration, decision-curve, cohort-audit, and ablation calculations run
exclusively in Python (`pynumbra.core`, `pynumbra.evaluation`,
`pynumbra.analysis`, `pynumbra.studio`). The browser UI is a pure presentation
and interaction layer over the JSON routes below.

## Built-In Presets & Session Keys

| `preset_key` | Kind | Description |
| --- | --- | --- |
| `rt_demo` | Built-in synthetic preset | Default synthetic radiotherapy workbench demo (`build_demo_session`). |
| `brain_rn_multimodal` | Built-in synthetic preset | Synthetic multimodal workbench session (`build_brain_multimodal_session`). |
| `dicom_study` | Workspace session key | Loaded from a local DICOM directory via CLI or `/api/workspace/load-dicom`. |
| `tabular_cohort` | Workspace session key | Loaded from CSV or cBioPortal JSON via CLI or `/api/workspace/load-tabular`. |
| `saved_session` | Workspace session key | Reloaded from an exported `session.json` directory. |
| `custom` | Default `StudioWorkspace` key | Used when constructing `StudioWorkspace` programmatically with a custom `StudioSession`. |

## HTTP `GET` Routes (22 Handlers)

| Route | Query Parameters | Response Summary |
| --- | --- | --- |
| `/` and `/index.html` | — | Self-contained offline Studio HTML (`text/html; charset=utf-8`). |
| `/assets/<path>` | — | Bundled static asset strictly inside `_static` (`400` on invalid/traversal path, `404` if missing). |
| `/api/health` | — | `{"status": "ok", "version": str, "n_cases": int}`. |
| `/api/workspace/status` | — | Current `preset_key`, active model, available adapters, loaded cases, and capabilities (`StudioWorkspace.status_dict`). |
| `/api/workspace/browse` | `path` (optional), `include_files` (`0`/`1`/`true`/`yes`, default `0`) | Local directory listing for interactive dataset selection. |
| `/api/overview` | — | `StudioSession.overview_dict()` (title, case summaries, capabilities, flags). |
| `/api/cohort` | — | `StudioSession.cohort_payload()` (`CohortResult` dict or `null`). |
| `/api/imaging-audit` | — | `StudioWorkspace.imaging_cohort_audit()` (dict or `null`). |
| `/api/graph` | — | `StudioSession.graph_payload()` (`ExecutedGraph` dict or `null`). |
| `/api/channels` | — | `StudioSession.channels_payload()` (diagnostics + ablation dicts). |
| `/api/comparison` | — | `StudioSession.comparison_payload()` (`CheckpointComparisonResult` dict or `null`). |
| `/api/analytics` | — | `StudioSession.analytics_payload()` (calibration, classification, survival, DCA, DVH, dose, external validation). |
| `/api/interventions` | — | `StudioSession.interventions_payload()` (occlusion, attribution, modality ablation). |
| `/api/discovery` | — | `StudioSession.discovery_payload()` (failure discovery clusters + representation PCA points). |
| `/api/nlp` | — | `StudioSession.nlp_payload()` (`ExtractionAuditResult` dict or `null`). |
| `/api/tabular` | — | `StudioSession.tabular_payload()` (tabular/multi-omic cohort payload or `null`). |
| `/api/manifests` | — | `StudioSession.manifests_payload()` (list of `RunManifest` dicts). |
| `/api/export/session.json` | — | `StudioSession.full_export_dict()` downloaded as `pynumbra-studio-session.json`. |
| `/api/explorer/overview` | `case_id` (optional) | `StudioWorkspace.explorer_overview(case_id=...)` (`422` if no imaging cases). |
| `/api/explorer/layer` | `case_id` (optional), `layer` (str), `slice` (optional int) | `StudioWorkspace.explorer_layer_maps(...)` (`422` if tabular-only). |
| `/api/cases/<case_id>/slice` | `plane` (`axial`/`coronal`/`sagittal`, default `axial`), `index` (optional int), `overlay` (optional str), `mask` / `mask_key` (optional str) | `StudioSession.slice_payload(...)` (`404` if unknown `case_id`). |
| `/api/cases/<case_id>/voxel` | `s` (int, req), `r` (int, req), `c` (int, req), `mask` / `mask_key` (optional str) | `StudioSession.voxel_payload(...)` (`404` if unknown `case_id`). |

## HTTP `POST` Routes (15 Handlers)

All `POST` routes accept a UTF-8 JSON object body (max 2 MiB) and return JSON.

| Route | Request Body Fields | Response Summary |
| --- | --- | --- |
| `/api/workspace/preset` | `preset: str` | Switches between built-in presets (`rt_demo`, `brain_rn_multimodal`) and returns updated status. |
| `/api/workspace/scan-dicom` | `path: str`, `recursive: bool = true` | Discovers DICOM series in `path`. |
| `/api/workspace/load-dicom` | `path: str`, `ct_series?: str`, `rtstruct_series?: str`, `rtdose_series?: str`, `seg_series?: str \| null`, `case_id: str = "DICOM_CASE_01"`, `recursive: bool = true`, `append: bool = false`, `patient_id?: str \| null` | Loads and aligns a DICOM case into the active workspace (subject to cumulative `MAX_DICOM_BATCH_CASES` cap when `append: true`). |
| `/api/workspace/load-dicom-batch` | `path: str`, `cases: list[object]`, `recursive: bool = true`, `append: bool = false`, `max_cases?: int \| null` | Batch-loads multiple DICOM cases (bounded cumulatively by `MAX_DICOM_BATCH_CASES` and guarded against concurrent session changes). |
| `/api/workspace/inspect-csv` | `path: str` | Reads CSV header and bounded preview rows (`inspect_csv_header`). |
| `/api/workspace/load-tabular` | `path: str`, `format: str = "auto"`, `time_unit: str = "months"`, `survival_horizon?: float \| null`, `time_col?: str \| null`, `event_col?: str \| null`, `label_col?: str \| null`, `score_col?: str \| null`, `subgroup_col?: str \| null`, `site_col?: str \| null`, `patient_col?: str \| null` | Loads a pseudonymized CSV or cBioPortal JSON cohort and computes analytics/survival payloads. |
| `/api/workspace/export-slicer` | `case_id: str`, `output_dir: str`, `overwrite: bool = false` | Exports a loaded case as NIfTI-1 + `case.manifest.json` via the configured `slicer_exporter` callback. |
| `/api/workspace/load-session` | `path: str` | Validates `path` (non-empty string without null bytes), loads a saved `session.json` directory into the workspace, and applies adapter compatibility checks. |
| `/api/workspace/save-session` | `path: str` | Validates `path` (non-empty string without null bytes), saves the active session to `path`, and returns `{"saved_path": str}` as a path-free session folder label. |
| `/api/workspace/run-model` | `model_key: str`, `case_id?: str \| null` | Runs a registered adapter on the selected case. |
| `/api/workspace/compare-models` | `model_a: str`, `model_b: str`, `case_id?: str \| null` | Compares two registered adapters (predictions + optional CKA). |
| `/api/workspace/evaluate` | `case_ids?: list[str] \| null`, `threshold: float = 0.5` | Evaluates the active model across selected cases. |
| `/api/explorer/ablate-channels` | `case_id?: str \| null`, `layer_name: str`, `channels: list[int]`, `mode: str = "zero"`, `slice?: int \| null` | Live single-case channel ablation (`422` if tabular-only). |
| `/api/explorer/occlude` | `case_id?: str \| null`, `s: int = 0`, `r: int = 0`, `c: int = 0`, `radius: int = 3`, `fill_value: float = -1000.0` | Live spatial region occlusion (`422` if tabular-only). |
| `/api/explorer/multimodal-probe` | `case_id?: str \| null`, `active_modalities: dict[str, bool]` | Live modality-toggle probe (`422` if tabular-only). |

## `StudioSession` Schema `2.0`

`StudioSession.save(directory)` writes `session.json` atomically and writes each
case `.npz` archive atomically via a sibling temporary file + `os.fsync` +
`os.replace`:

```text
<directory>/
├── session.json              # Canonical metadata, analytics, manifests, and case index
└── cases/                    # Created only when len(session.cases) > 0
    └── <case_id>.npz         # Compressed float32/uint8 arrays (image, masks, overlays)
```

`StudioSession.load(directory)` verifies that the root JSON is an object with
`schema == "pynumbra.studio_session"` (`ContractViolationError` otherwise) and
`schema_version in {"1.0", "2.0"}` (`UnsupportedInputError` otherwise).

### Top-Level `session.json` Keys

| Key | Type | Notes |
| --- | --- | --- |
| `schema` | str | `"pynumbra.studio_session"`. |
| `schema_version` | str | `"2.0"`. |
| `title` | str | Display title for the session. |
| `is_synthetic_demo` | bool | `true` for synthetic demo presets; `false` for user-loaded data. |
| `cases` | list[object] | Index of `StudioCaseBundle` summaries referencing `cases/<case_id>.npz` (empty list for tabular-only sessions); persists `axes` (defaulting to `["slice", "row", "column"]` when absent in legacy files) and optional validated pseudonymous `patient_id`. |
| `analytics` | object | Nested analytics payload (see subkeys below). |
| `cohort` | object \| null | Serialized `CohortResult`. |
| `model_spec` | object \| null | Serialized `ModelSpec`. |
| `executed_graph` | object \| null | Serialized `ExecutedGraph`. |
| `channel_diagnostics` | object \| null | Serialized `ChannelDiagnosticsReport`. |
| `channel_ablation` | object \| null | Serialized `ChannelAblationResult`. |
| `checkpoint_comparison` | object \| null | Serialized `CheckpointComparisonResult`. |
| `interventions` | object | Occlusion, attribution, and modality-ablation payloads. |
| `discovery` | object | Failure discovery and reference PCA representation points. |
| `extraction_audit` | object \| null | Serialized `ExtractionAuditResult`. |
| `tabular_cohort` | object \| null | Pseudonymized tabular/multi-omic rows, subgroup stats, `cohort_audit`, `survival_horizon`, `time_unit`, `findings`, and `lineage`. |
| `manifests` | list[object] | Serialized `RunManifest` records. |
| `case_manifests` | list[object] | Serialized `CaseManifest` records. |
| `modality_ablation_meta` | object | Metadata describing modality-ablation execution. |

### `analytics` Subkeys

`calibration`, `classification`, `classification_ci`, `classification_curves`,
`competing_risks`, `decision_curve`, `dose_evaluation`, `dvh_curves`,
`dvh_reference_roi`, `external_validation`, `kaplan_meier`,
`kaplan_meier_at_risk_summary`, `risk_coverage`, `site_survival`,
`stratified_km`, `survival`, `survival_dca`, `survival_endpoints`,
`survival_recalibration`.
