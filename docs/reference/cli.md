# CLI Reference (`pynumbra`)

Authoritative reference for the `pynumbra` command-line interface defined in
`pynumbra.cli.main`. Every subcommand, flag, default, and exit code below is
verified against `pynumbra --help` and each subcommand's `--help`.

## Invocation & Top-Level Flags

```text
pynumbra [-h] [--version] {discover,ct,tcia,rt,studio,report,deid} ...
```

| Flag | Description |
| --- | --- |
| `-h`, `--help` | Show top-level help and exit. |
| `--version` | Show the installed PyNumbra version string and exit. |

## Exit Codes

| Exit Code | Meaning |
| --- | --- |
| `0` | Command succeeded. |
| `2` | Argument/usage error from `argparse` or unhandled command dispatch. |
| `3` | Caught `PyNumbraError` (validation, geometry, metadata, capability, or contract failure); formatted as `error: <message>` on `stderr`. |

## Command Tree

| Command | Summary | `--json` Support |
| --- | --- | --- |
| `pynumbra discover` | Scan a directory or TCIA manifest for DICOM series. | Yes |
| `pynumbra ct inspect` | Validate and summarize a DICOM CT series and optionally export a `CaseManifest`. | Yes |
| `pynumbra ct phantom` | Write a deterministic synthetic DICOM CT phantom series into a directory. | No |
| `pynumbra ct export-nifti` | Load a DICOM CT series and export NIfTI-1 (`.nii` / `.nii.gz`). | No |
| `pynumbra tcia download` | Download DICOM series listed in a local TCIA manifest. | Yes |
| `pynumbra rt inspect-dose` | Validate and summarize a DICOM `RTDOSE` file. | Yes |
| `pynumbra rt inspect-struct` | List structures and contour counts in a DICOM `RTSTRUCT` file. | Yes |
| `pynumbra rt inspect-plan` | Summarize metadata from a DICOM `RTPLAN` file. | Yes |
| `pynumbra rt dvh` | Rasterize an `RTSTRUCT` ROI onto an `RTDOSE` grid and compute a cumulative DVH. | Yes |
| `pynumbra rt export-slicer` | Align a DICOM directory (`CT`/`MR`/`PT` + optional `RTSTRUCT`/`RTDOSE`/`SEG`) and export a NIfTI-1 bundle + `case.manifest.json`. | Yes |
| `pynumbra studio` | Launch or export a localhost PyNumbra Studio session. | Export via `--export-demo` |
| `pynumbra report` | Compile a deterministic `AuditReport`, reporting checklists, and optional privacy-gated publication bundle from serialized JSON artifacts. | Yes (stdout or `--json`) |
| `pynumbra deid` | Run local DICOM PS3.15 Annex E and HIPAA Safe Harbor tabular de-identification with a separated linkage vault and verified `deid_receipt.json`. | Yes (`--json`) |

## Shared TCIA Input Options

The following flags are accepted by `discover`, `ct inspect`, and
`ct export-nifti`:

| Option | Type / Choices | Default | Description |
| --- | --- | --- | --- |
| `--accept-data-policy` / `--no-accept-data-policy` | bool flag | `True` | Accept the TCIA Data Usage Policy when downloading a manifest; pass `--no-accept-data-policy` to block. |
| `--download-dir DOWNLOAD_DIR` | path | `<manifest>_dicom` | Output directory when downloading a manifest. |
| `--credential-file CREDENTIAL_FILE` | path | `None` | Optional TCIA JSON credential file for restricted collections. |
| `--processes PROCESSES` | int | `8` | Parallel download workers when downloading a manifest. |

## `pynumbra discover`

Scan a directory or TCIA manifest (`.tcia`, `.csv`, `.tsv`, `.xlsx`, `.s5cmd`,
`.json`) for DICOM series.

```text
pynumbra discover [-h] [--recursive] [--json] [TCIA input options] directory
```

| Argument / Option | Type | Default | Description |
| --- | --- | --- | --- |
| `directory` | path (positional) | required | Directory containing DICOM files, or a TCIA manifest file. |
| `--recursive` | bool flag | `False` | Recursively scan subdirectories. |
| `--json` | bool flag | `False` | Emit sanitized JSON instead of a text table. |

## `pynumbra ct`

### `pynumbra ct inspect`

Validate and summarize a DICOM CT series (or TCIA manifest) and optionally
write a reproducible `CaseManifest`.

```text
pynumbra ct inspect [-h] [--series SERIES] [--recursive] [--case-id CASE_ID]
                    [--timepoint TIMEPOINT] [--manifest MANIFEST] [--overwrite]
                    [--json] [--position-tolerance-mm POSITION_TOLERANCE_MM]
                    [--orientation-tolerance ORIENTATION_TOLERANCE]
                    [TCIA input options] directory
```

| Argument / Option | Type | Default | Description |
| --- | --- | --- | --- |
| `directory` | path (positional) | required | Directory containing DICOM CT files, or a TCIA manifest file. |
| `--series SERIES` | str | `None` | `SeriesInstanceUID` or `series_key` prefix (`>= 6` hex chars). |
| `--recursive` | bool flag | `False` | Recursively scan subdirectories. |
| `--case-id CASE_ID` | str | `None` | Pseudonymous case identifier for manifest export. |
| `--timepoint TIMEPOINT` | str | `None` | Optional pseudonymous timepoint label (requires `--case-id`). |
| `--manifest MANIFEST` | path | `None` | Output path for the reproducible JSON case manifest. |
| `--overwrite` | bool flag | `False` | Overwrite an existing manifest file. |
| `--json` | bool flag | `False` | Emit sanitized `summary()` payload as JSON. |
| `--position-tolerance-mm` | float | `0.01` | Slice position tolerance in mm. |
| `--orientation-tolerance` | float | `1e-4` | Direction cosine orthonormality/consistency tolerance. |

### `pynumbra ct phantom`

Write a deterministic synthetic DICOM CT phantom series into an empty directory.

```text
pynumbra ct phantom [-h] [--oblique] outdir
```

| Argument / Option | Type | Default | Description |
| --- | --- | --- | --- |
| `outdir` | path (positional) | required | Target directory (created if missing). |
| `--oblique` | bool flag | `False` | Use a double-oblique slice orientation instead of axial identity. |

### `pynumbra ct export-nifti`

Load a DICOM CT series and export it as NIfTI-1 (`.nii` or `.nii.gz`) using the
optional `nifti` extra.

```text
pynumbra ct export-nifti [-h] --out OUT [--series SERIES] [--recursive]
                         [--overwrite] [TCIA input options] directory
```

| Argument / Option | Type | Default | Description |
| --- | --- | --- | --- |
| `directory` | path (positional) | required | Directory or TCIA manifest. |
| `--out OUT` | path | required | Output NIfTI path ending in `.nii` or `.nii.gz`. |
| `--series SERIES` | str | `None` | Series UID or `series_key` prefix. |
| `--recursive` | bool flag | `False` | Scan recursively. |
| `--overwrite` | bool flag | `False` | Overwrite existing output file. |

## `pynumbra tcia`

### `pynumbra tcia download`

Download DICOM series listed in a local TCIA manifest (requires optional `tcia`
extra).

```text
pynumbra tcia download [-h] [--out OUT]
                       [--accept-data-policy | --no-accept-data-policy]
                       [--credential-file CREDENTIAL_FILE]
                       [--processes PROCESSES] [--max-retries MAX_RETRIES]
                       [--no-skip-existing]
                       [--directory-mode {descriptive,classic}]
                       [--progress {auto,plain,terminal}] [--json] manifest
```

| Argument / Option | Type / Choices | Default | Description |
| --- | --- | --- | --- |
| `manifest` | path (positional) | required | Local TCIA manifest file (`.tcia`, `.csv`, `.tsv`, `.xlsx`, `.s5cmd`, `.json`, `.jsonld`). |
| `--out OUT` | path | `<manifest>_dicom` | Output directory for downloaded DICOM files. |
| `--accept-data-policy` / `--no-accept-data-policy` | bool flag | `True` | Accept the TCIA Data Usage Policy. |
| `--credential-file` | path | `None` | Optional TCIA JSON credential file for restricted collections. |
| `--processes` | int | `8` | Parallel download workers. |
| `--max-retries` | int | `3` | Maximum retry attempts per item. |
| `--no-skip-existing` | bool flag | `False` | Re-download files even if already present in `--out`. |
| `--directory-mode` | `{descriptive,classic}` | `descriptive` | Output directory layout. |
| `--progress` | `{auto,plain,terminal}` | `auto` | Progress display mode. |
| `--json` | bool flag | `False` | Emit sanitized JSON download summary. |

## `pynumbra rt`

### `pynumbra rt inspect-dose`

```text
pynumbra rt inspect-dose [-h] [--json] path
```

| Argument / Option | Type | Default | Description |
| --- | --- | --- | --- |
| `path` | path (positional) | required | Path to DICOM `RTDOSE` file. |
| `--json` | bool flag | `False` | Emit sanitized JSON summary. |

### `pynumbra rt inspect-struct`

```text
pynumbra rt inspect-struct [-h] [--json] path
```

| Argument / Option | Type | Default | Description |
| --- | --- | --- | --- |
| `path` | path (positional) | required | Path to DICOM `RTSTRUCT` file. |
| `--json` | bool flag | `False` | Emit sanitized JSON summary. |

### `pynumbra rt inspect-plan`

```text
pynumbra rt inspect-plan [-h] [--json] path
```

| Argument / Option | Type | Default | Description |
| --- | --- | --- | --- |
| `path` | path (positional) | required | Path to DICOM `RTPLAN` file. |
| `--json` | bool flag | `False` | Emit sanitized JSON summary. |

### `pynumbra rt dvh`

Rasterize an `RTSTRUCT` ROI onto an `RTDOSE` grid and compute a cumulative DVH.

```text
pynumbra rt dvh [-h] --dose DOSE --struct STRUCT --roi ROI
                [--bin-width-gy BIN_WIDTH_GY] [--json]
```

| Argument / Option | Type | Default | Description |
| --- | --- | --- | --- |
| `--dose DOSE` | path | required | Path to DICOM `RTDOSE` file. |
| `--struct STRUCT` | path | required | Path to DICOM `RTSTRUCT` file. |
| `--roi ROI` | str | required | Exact ROI name to evaluate. |
| `--bin-width-gy` | float | `0.1` | Dose bin width in Gy. |
| `--json` | bool flag | `False` | Emit sanitized JSON DVH summary. |

### `pynumbra rt export-slicer`

Align a DICOM directory (`CT`/`MR`/`PT` + optional `RTSTRUCT`/`RTDOSE`/`SEG`)
and export a 3D Slicer NIfTI-1 bundle with an identifier-free
`case.manifest.json`.

```text
pynumbra rt export-slicer [-h] --out OUT [--series SERIES]
                          [--rtstruct-series RTSTRUCT_SERIES]
                          [--rtdose-series RTDOSE_SERIES]
                          [--seg-series SEG_SERIES] [--recursive]
                          [--case-id CASE_ID] [--overwrite] [--json] directory
```

| Argument / Option | Type | Default | Description |
| --- | --- | --- | --- |
| `directory` | path (positional) | required | Directory containing DICOM files. |
| `--out OUT` | path | required | Output directory for `.nii.gz` files and `case.manifest.json`. |
| `--series SERIES` | str | `None` | Optional `CT`/`MR`/`PT` series key or UID when multiple exist. |
| `--rtstruct-series` | str | `None` | Optional `RTSTRUCT` series key or UID (or `'none'` to skip). |
| `--rtdose-series` | str | `None` | Optional `RTDOSE` series key or UID (or `'none'` to skip). |
| `--seg-series` | str | `None` | Optional binary DICOM `SEG` series key or UID (or `'none'` to skip auto-loading). |
| `--recursive` | bool flag | `False` | Recursively scan subdirectories. |
| `--case-id` | str | `DICOM_CASE_01` | Pseudonymous `CaseRef` identifier recorded in `case.manifest.json`. |
| `--overwrite` | bool flag | `False` | Overwrite existing exported files in `--out`. |
| `--json` | bool flag | `False` | Emit sanitized JSON export summary (`case_id`, `dose_was_resampled`, `files`, `finding_codes`, `has_dose`, `has_seg`, `modality`, `n_dvhs`, `n_masks`, `shape`, `source_files_sha256`). |

## `pynumbra studio`

Launch or export a local PyNumbra Studio research workbench session. Source
options are mutually exclusive (`--demo` is the default).

```text
pynumbra studio [-h]
                [--demo | --session SESSION | --dicom-dir DICOM_DIR | --cbioportal CBIOPORTAL | --cohort-csv COHORT_CSV]
                [--time-col TIME_COL] [--event-col EVENT_COL]
                [--label-col LABEL_COL] [--score-col SCORE_COL]
                [--subgroup-col SUBGROUP_COL] [--site-col SITE_COL]
                [--patient-col PATIENT_COL] [--time-unit TIME_UNIT]
                [--survival-horizon SURVIVAL_HORIZON] [--series SERIES]
                [--seg-series SEG_SERIES] [--recursive] [--case-id CASE_ID]
                [--export-demo EXPORT_DEMO] [--host HOST] [--port PORT]
                [--open-browser]
```

| Option | Type | Default | Description |
| --- | --- | --- | --- |
| `--demo` | bool flag | default source | Build and use the synthetic Studio demo session. |
| `--session SESSION` | path | `None` | Load an exported Studio session directory (`session.json`). |
| `--dicom-dir DICOM_DIR` | path | `None` | Inspect a DICOM directory (`CT`/`MR`/`PT` + optional `RTSTRUCT`/`RTDOSE`/`SEG`). |
| `--cbioportal CBIOPORTAL` | path | `None` | Load a cBioPortal multi-omic JSON bundle (tabular session). |
| `--cohort-csv COHORT_CSV` | path | `None` | Load a pseudonymized CSV tabular cohort. |
| `--time-col` | str | `None` | Survival follow-up/event time column name (`--cohort-csv`). |
| `--event-col` | str | `None` | Binary `{0, 1}` survival event indicator column name (`--cohort-csv`). |
| `--label-col` | str | `None` | Optional binary `{0, 1}` classification label column (`--cohort-csv`). |
| `--score-col` | str | `None` | Optional finite numeric risk/probability score column (`--cohort-csv`). |
| `--subgroup-col` | str | `None` | Optional subgroup column name (`--cohort-csv`). |
| `--site-col` | str | `None` | Optional source-site column name, kept separate from `subgroup_col` (`--cohort-csv`). |
| `--patient-col` | str | `None` | Optional raw patient grouping column, pseudonymized to `PAT_0000` (`--cohort-csv`). |
| `--time-unit` | str | `months` | Time unit label for survival curves (`--cohort-csv`). |
| `--survival-horizon` | float | `None` | Positive finite survival horizon in `--time-unit` for multi-site survival, survival DCA, and LSO recalibration (default: median observed follow-up). |
| `--series` | str | `None` | Optional `CT`/`MR`/`PT` series key (`--dicom-dir`). |
| `--seg-series` | str | `None` | Optional binary DICOM `SEG` series key or UID, or `'none'` (`--dicom-dir`). |
| `--recursive` | bool flag | `False` | Recursively scan subdirectories (`--dicom-dir`). |
| `--case-id` | str | `DICOM_CASE_01` | Pseudonymous `CaseRef` identifier (`--dicom-dir`). |
| `--export-demo` | path | `None` | Export the session bundle to a directory and exit without serving. |
| `--host` | str | `127.0.0.1` | Loopback host interface to bind when serving Studio (`127.0.0.1`, `localhost`, `::1`, or loopback IP; non-loopback hosts raise `InputError`). |
| `--port` | int | `8765` | Port to bind when serving Studio. |
| `--open-browser` | bool flag | `False` | Open the local Studio URL in the default browser after startup. |

## `pynumbra report`

Compile a deterministic `AuditReport` (`pynumbra.artifacts.report.AuditReport`),
reporting-checklist provenance (across TRIPOD+AI (BMJ 2024), CLAIM 2024,
FUTURE-AI (BMJ 2025), and PROBAST+AI (BMJ 2025)), and an optional
privacy-gated publication bundle (`--publish-bundle`) from serialized JSON
artifacts. When none of `--json`, `--markdown`, `--csv-dir`, or
`--publish-bundle` is given, canonical JSON is written to `stdout`.

```text
pynumbra report [-h] --report-id REPORT_ID --title TITLE
                [--task-type {unspecified,classification,survival,segmentation,dose,multimodal,extraction}]
                [--manifest MANIFEST] [--cohort-audit COHORT_AUDIT]
                [--signal-audit SIGNAL_AUDIT]
                [--external-validation EXTERNAL_VALIDATION]
                [--site-classification SITE_CLASSIFICATION]
                [--site-survival SITE_SURVIVAL]
                [--calibration CALIBRATION]
                [--survival-calibration SURVIVAL_CALIBRATION]
                [--recalibration RECALIBRATION]
                [--decision-curve DECISION_CURVE]
                [--survival-decision-curve SURVIVAL_DECISION_CURVE]
                [--perturbation-stability PERTURBATION_STABILITY]
                [--decision-flip-audit DECISION_FLIP_AUDIT]
                [--attribution-sanity ATTRIBUTION_SANITY]
                [--json JSON_OUT] [--markdown MARKDOWN]
                [--csv-dir CSV_DIR] [--publish-bundle PUBLISH_BUNDLE]
                [--small-cell-k SMALL_CELL_K]
                [--table-formats TABLE_FORMATS]
                [--figure-formats FIGURE_FORMATS]
                [--journal-preset {single_column,double_column}]
                [--deid-receipt DEID_RECEIPT] [--skip-figures]
                [--overwrite]
```

| Option | Type / Choices | Default | Description |
| --- | --- | --- | --- |
| `--report-id REPORT_ID` | str | required | Pseudonymous report identifier matching `^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$`. |
| `--title TITLE` | str | required | Human-readable audit report title. |
| `--task-type` | `{unspecified,classification,survival,segmentation,dose,multimodal,extraction}` | `unspecified` | Declared task type for `not_applicable` checklist gating. |
| `--manifest MANIFEST` | path (repeatable) | `[]` | Path to a serialized `RunManifest` JSON file. |
| `--cohort-audit COHORT_AUDIT` | path | `None` | Path to `CohortAuditResult` JSON file. |
| `--signal-audit SIGNAL_AUDIT` | path | `None` | Path to `SignalAuditResult` JSON file. |
| `--external-validation EXTERNAL_VALIDATION` | path | `None` | Path to `ExternalValidationReport` JSON file. |
| `--site-classification SITE_CLASSIFICATION` | path | `None` | Path to `SiteGeneralizationReport` JSON file. |
| `--site-survival SITE_SURVIVAL` | path | `None` | Path to `SiteSurvivalResult` JSON file. |
| `--calibration CALIBRATION` | path | `None` | Path to `CalibrationResult` JSON file. |
| `--survival-calibration SURVIVAL_CALIBRATION` | path | `None` | Path to `SurvivalCalibrationResult` JSON file. |
| `--recalibration RECALIBRATION` | path | `None` | Path to recalibrator JSON file. |
| `--decision-curve DECISION_CURVE` | path | `None` | Path to `DecisionCurveResult` JSON file. |
| `--survival-decision-curve SURVIVAL_DECISION_CURVE` | path | `None` | Path to `SurvivalDecisionCurveResult` JSON file. |
| `--perturbation-stability PERTURBATION_STABILITY` | path | `None` | Path to `PerturbationStabilityResult` JSON file. |
| `--decision-flip-audit DECISION_FLIP_AUDIT` | path | `None` | Path to `DecisionFlipAuditResult` JSON file. |
| `--attribution-sanity ATTRIBUTION_SANITY` | path | `None` | Path to `AttributionSanityResult` JSON file. |
| `--json JSON_OUT` | path | `None` | Write canonical JSON audit report to this path. |
| `--markdown MARKDOWN` | path | `None` | Write Markdown audit report to this path. |
| `--csv-dir CSV_DIR` | path | `None` | Write RFC-4180 CSV tables into this directory. |
| `--publish-bundle PUBLISH_BUNDLE` | path | `None` | Write a privacy-gated publication bundle (`tables/`, `figures/`, `checklists/`, `report.{md,json}`, `privacy_gate.json`, `run_manifest.json`) to this directory. |
| `--small-cell-k SMALL_CELL_K` | int | `5` | Small-cell suppression threshold (`0` disables; for public synthetic data only). |
| `--table-formats TABLE_FORMATS` | str | `csv,md,tex` | Comma-separated table export formats for `--publish-bundle` (subset of `csv,md,tex,docx`; `docx` requires `pip install "pynumbra[publish]"`). |
| `--figure-formats FIGURE_FORMATS` | str | `svg,pdf,png` | Comma-separated figure export formats for `--publish-bundle` (subset of `svg,pdf,png`). |
| `--journal-preset` | `{single_column,double_column}` | `single_column` | Journal figure width preset for `--publish-bundle`. |
| `--deid-receipt DEID_RECEIPT` | path | `None` | Optional upstream `deid_receipt.json` path for Phase 2 SHA-256 provenance. |
| `--skip-figures` | bool flag | `False` | Skip rendering publication figures in `--publish-bundle` (core-only mode without `matplotlib`; figures require `pip install "pynumbra[publish]"` or `"pynumbra[viz]"`). |
| `--overwrite` | bool flag | `False` | Overwrite existing output files. |

## `pynumbra deid`

Run local DICOM PS3.15 Annex E (`DCM 113100`) and HIPAA Safe Harbor tabular
CSV de-identification using a shared non-hash `PseudonymRegistry`, a strictly
separated linkage vault, and a privacy-verified `deid_receipt.json` that chains
directly into `pynumbra report --publish-bundle --deid-receipt`. At least one
of `--dicom-in` or `--csv-in` is required, and an explicit vault choice
(`--vault-out PATH` or `--no-vault`) is mandatory.

Outputs are staged in a sibling temporary directory and committed atomically
with rollback on failure. `--out`, `--quarantine-dir`, and `--vault-out` must
be strictly separated from one another and from all input paths.

```text
pynumbra deid [-h] [--dicom-in DICOM_IN] [--csv-in CSV_IN] --out OUT
              [--vault-out VAULT_OUT | --no-vault]
              [--vault-format {encrypted,json}]
              [--vault-passphrase-env VAULT_PASSPHRASE_ENV]
              [--quarantine-dir QUARANTINE_DIR]
              [--patient-col PATIENT_COL] [--id-cols ID_COLS]
              [--date-cols DATE_COLS] [--age-col AGE_COL] [--zip-col ZIP_COL]
              [--drop-cols DROP_COLS] [--free-text-cols FREE_TEXT_COLS]
              [--allow-free-text-cols ALLOW_FREE_TEXT_COLS]
              [--date-mode {shift,relative,drop}]
              [--index-date-col INDEX_DATE_COL]
              [--retain-modified-dates] [--retain-patient-characteristics]
              [--retain-device-identity] [--retain-institution-identity]
              [--clean-descriptors] [--pixel-phi-verified]
              [--recursive | --no-recursive] [--seed SEED] [--overwrite]
              [--json]
```

| Option | Type / Choices | Default | Description |
| --- | --- | --- | --- |
| `--dicom-in` | path | `None` | Input directory containing DICOM files. |
| `--csv-in` | path | `None` | Input clinical or omics CSV file (written to `<out>/tabular/table_01.csv`). |
| `--out` | path | required | Clean output workspace directory for scrubbed outputs and `deid_receipt.json`. |
| `--vault-out` | path | `None` | Separated linkage vault file path (must resolve outside `--out`, `--quarantine-dir`, and inputs). Mutually exclusive with `--no-vault`. |
| `--no-vault` | bool flag | `False` | One-way irreversible mode: do not persist a re-identification linkage vault. Mutually exclusive with `--vault-out`. |
| `--vault-format` | `{encrypted,json}` | `encrypted` | Linkage vault format (`encrypted` requires optional `cryptography`, installed via `pip install "pynumbra[deid]"`; `json` emits `vault_unencrypted_json_os_encryption_required`). |
| `--vault-passphrase-env` | str | `None` | Environment variable holding the passphrase for `--vault-format encrypted` (defaults to `PYNUMBRA_VAULT_PASSPHRASE`). |
| `--quarantine-dir` | path | `None` | Optional directory strictly outside `--out` and inputs to receive quarantined DICOM copies. |
| `--patient-col` | str | `None` | CSV column containing raw patient IDs (mapped to `PAT_0001` across modalities). |
| `--id-cols` | str | `""` | Comma-separated additional CSV identifier columns to pseudonymize. |
| `--date-cols` | str | `""` | Comma-separated CSV date columns to shift, make relative, or drop. |
| `--age-col` | str | `None` | CSV numeric age column (ages `> 89` aggregated to `'90+'`). |
| `--zip-col` | str | `None` | CSV US ZIP code column (truncated to 3 digits; 17 restricted prefixes mapped to `'000'`). |
| `--drop-cols` | str | `""` | Comma-separated CSV columns to drop unconditionally. |
| `--free-text-cols` | str | `""` | Comma-separated CSV columns declared as free text. |
| `--allow-free-text-cols` | str | `""` | Comma-separated free-text columns retained with mandatory human-QA warning (`free_text_human_qa_required`). |
| `--date-mode` | `{shift,relative,drop}` | `shift` | Date transformation mode for `--date-cols`. |
| `--index-date-col` | str | `None` | Reference date column when `--date-mode relative`. |
| `--retain-modified-dates` | bool flag | `False` | Enable DICOM CID 7050 `113107` (retain per-patient randomly shifted dates). |
| `--retain-patient-characteristics` | bool flag | `False` | Enable DICOM CID 7050 `113108` (retain sex/size/weight; ages `> 89` mapped to `090Y`). |
| `--retain-device-identity` | bool flag | `False` | Enable DICOM CID 7050 `113109` (retain scanner manufacturer/model/serial/station/software/detector only; does **not** retain institution identity). |
| `--retain-institution-identity` | bool flag | `False` | Enable DICOM CID 7050 `113112` (retain `InstitutionName`, `InstitutionCodeSequence`, and `InstitutionalDepartmentName`). |
| `--clean-descriptors` | bool flag | `False` | Enable DICOM CID 7050 `113105` (retain descriptors passing leak scan). |
| `--pixel-phi-verified` | bool flag | `False` | Attest pixel-level PHI review passed (required before setting `(0012,0062)` to `'YES'`; still stays `'NO'` if no files were written or any file was quarantined). |
| `--recursive` / `--no-recursive` | bool flag | `True` | Recursively scan `--dicom-in` (pass `--no-recursive` to scan top level only). |
| `--seed` | int | `None` | Optional deterministic PRNG seed strictly for reproducible synthetic testing (emits `pseudonym_rng_seeded`). |
| `--overwrite` | bool flag | `False` | Overwrite existing output workspace directory or vault file. |
| `--json` | bool flag | `False` | Emit verified `deid_receipt.json` payload to `stdout`. |

## Privacy Contract for `--json` Outputs

All `--json` outputs emit sanitized summaries and manifests only: raw
`PatientName`, `PatientID`, dates, `InstitutionName`, `ReferringPhysicianName`,
`AccessionNumber`, study/series descriptions, raw file paths, and raw DICOM
UIDs are excluded.
