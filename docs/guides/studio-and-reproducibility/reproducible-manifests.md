# Build Reproducible SHA-256 Run Manifests and Audit Reports

Fingerprint datasets, arrays, splits, and software environments with
deterministic SHA-256 digests, write atomic `RunManifest` JSON artifacts
without wall-clock timestamps, compile publication-grade `AuditReport`
provenance bundles, and map PyNumbra audit outputs to TRIPOD+AI, CLAIM,
FUTURE-AI, and PROBAST+AI reporting workflows.

```{note}
For canonical manifest schemas and hashing rules, see
[Provenance Conventions](../../architecture/provenance-conventions.md) and
[Case Manifest Specification](../../architecture/case-manifest.md).
```

## 1. Fingerprint Inputs, Splits, and Environment

Use `sha256_file`, `sha256_array`, `aggregate_sha256`, and
`software_environment` from `pynumbra.artifacts` together with
`SplitAssignment.digest()` (or `CrossValidationPlan.digest()`).

```python
import tempfile
from pathlib import Path

import numpy as np

from pynumbra.artifacts import (
    aggregate_sha256,
    build_run_manifest,
    sha256_array,
    sha256_file,
    software_environment,
    write_run_manifest,
)
from pynumbra.core import CaseRecord, group_split_cases

with tempfile.TemporaryDirectory() as tmp:
    tmp_path = Path(tmp)
    data_file = tmp_path / "cohort.csv"
    data_file.write_text("id,x,y\n1,0.5,1\n2,1.2,0\n", encoding="utf-8")

    file_digest = sha256_file(data_file)
    arr_digest = sha256_array(np.array([0.5, 1.2], dtype=np.float32))
    combined = aggregate_sha256([file_digest, arr_digest])
    print("file_sha256[:12]:", file_digest[:12], "combined[:12]:", combined[:12])

    records = [
        CaseRecord(case_id=f"C{i:02d}", patient_id=f"P{i:02d}", label=i % 2) for i in range(10)
    ]
    split_digest = group_split_cases(records, seed=42, stratify=True).digest()
    env = software_environment()
    print("env python:", env.get("python"), "pynumbra:", env.get("pynumbra"))
```

Output:

```text
file_sha256[:12]: fcc7c69132d9 combined[:12]: f509270186b1
env python: 3.11.18 pynumbra: 0.1.0
```

## 2. Build and Atomically Write Deterministic `RunManifest` Artifacts

`build_run_manifest` produces an immutable `RunManifest` with no wall-clock
timestamps in canonical JSON: identical inputs, seeds, and parameters yield
identical `cache_key()` digests and byte-identical JSON. `write_run_manifest`
writes atomically via `os.replace`.

```python
with tempfile.TemporaryDirectory() as tmp:
    tmp_path = Path(tmp)
    manifest_a = build_run_manifest(
        run_id="exp_2026_01",
        workflow="multiaxial_survival_audit",
        status="completed",
        seed=42,
        split_digest=split_digest,
        model={"name": "ridge_baseline", "checkpoint_sha256": None},
        parameters={"horizon_months": 18.0, "recalibration": "slope_intercept"},
        input_digests={"cohort_csv": file_digest, "features_array": arr_digest},
        outputs={"c_index": 0.78, "oe_ratio": 0.99},
    )
    manifest_b = build_run_manifest(
        run_id="exp_2026_01",
        workflow="multiaxial_survival_audit",
        status="completed",
        seed=42,
        split_digest=split_digest,
        model={"name": "ridge_baseline", "checkpoint_sha256": None},
        parameters={"horizon_months": 18.0, "recalibration": "slope_intercept"},
        input_digests={"cohort_csv": file_digest, "features_array": arr_digest},
        outputs={"c_index": 0.78, "oe_ratio": 0.99},
    )
    assert manifest_a.cache_key() == manifest_b.cache_key()
    assert manifest_a.to_json() == manifest_b.to_json()
    print("cache_key[:12]:", manifest_a.cache_key()[:12], "deterministic: True")

    out_path = write_run_manifest(manifest_a, tmp_path / "run.manifest.json", overwrite=True)
    print("wrote manifest:", out_path.name, "bytes:", out_path.stat().st_size)
```

Output:

```text
cache_key[:12]: bb04d47f8c56 deterministic: True
wrote manifest: run.manifest.json bytes: 1101
```

## 3. Map PyNumbra Outputs to Reporting Workflows

| Reporting Area | PyNumbra Contract / Output | Relevant Guidelines |
| --- | --- | --- |
| Software, seed, split & weight provenance | `RunManifest`, `CaseManifest`, `SplitAssignment.digest()`, `checkpoint_sha256` | TRIPOD+AI, CLAIM, FUTURE-AI |
| Data quality, missingness & site drift | `CohortAuditResult`, `FeatureTable.missing_fraction_by_feature()`, `audit_feature_signals` | TRIPOD+AI, CLAIM, FUTURE-AI, PROBAST+AI |
| Discrimination & calibration | `ClassificationMetrics`, `CalibrationResult` (O/E, CITL, slope, Brier), `SurvivalCalibrationResult` | TRIPOD+AI, CLAIM, PROBAST+AI |
| Multi-site transportability | `SiteGeneralizationReport`, `SiteSurvivalResult`, `ExternalValidationReport` | TRIPOD+AI, FUTURE-AI, PROBAST+AI |
| Clinical utility & abstention | `DecisionCurveResult`, `SurvivalDecisionCurveResult`, `SelectiveClassificationResult` | TRIPOD+AI, FUTURE-AI |
| Faithfulness & robustness | `AttributionSanityResult`, `ChannelAblationResult`, `DecisionFlipAuditResult` | CLAIM, FUTURE-AI |

## 4. Compile Deterministic `AuditReport` Bundles & Checklists

`build_audit_report` (re-exported from `pynumbra.artifacts`) aggregates live
`.to_dict()` contracts or serialized JSON mappings into an immutable
`AuditReport`, deduplicates and sorts `Finding` records, rejects raw DICOM PHI
keys (`PatientName`, `PatientID`, raw UIDs), and evaluates 26 items across
**TRIPOD+AI (BMJ 2024)**, **CLAIM 2024**, **FUTURE-AI (BMJ 2025)**, and
**PROBAST+AI (BMJ 2025)** using four explicit `ChecklistStatus` states
(`"verified"`, `"failed"`, `"not_applicable"`, `"requires_human_review"`). Missing
evidence or non-machine-verifiable manuscript items stay
`"requires_human_review"` rather than fabricating `"verified"`.

```python
from pynumbra.artifacts import (
    build_audit_report,
    write_audit_report_csv_dir,
    write_audit_report_json,
    write_audit_report_markdown,
)

with tempfile.TemporaryDirectory() as tmp:
    tmp_path = Path(tmp)
    report = build_audit_report(
        report_id="audit_exp_2026_01",
        title="Synthetic Multi-Site Survival Audit",
        task_type="survival",
        run_manifests=[manifest_a],
        survival_calibration={
            "n_samples": 120,
            "n_events": 34,
            "horizon_time": 18.0,
            "oe_ratio": 0.99,
            "ipcw_brier_score": 0.14,
            "bins": [{"bin_index": 0, "n_samples": 40, "n_events_by_horizon": 10}],
        },
    )
    json_path = write_audit_report_json(report, tmp_path / "audit_report.json")
    md_path = write_audit_report_markdown(report, tmp_path / "audit_report.md")
    csv_paths = write_audit_report_csv_dir(report, tmp_path / "csv")
    print("digest[:12]:", report.content_digest()[:12])
    print("checklist_summary:", report.to_dict()["checklist_summary"])
    print("files:", json_path.name, md_path.name, sorted(csv_paths))
```

Output:

```text
digest[:12]: 729e936bd043
checklist_summary: {'verified': 5, 'failed': 0, 'not_applicable': 0, 'requires_human_review': 21}
files: audit_report.json audit_report.md ['checklist.csv', 'findings.csv', 'run_manifests.csv', 'section_summaries.csv', 'survival_calibration_bins.csv']
```

From the command line, compile saved JSON artifacts directly with `pynumbra report`
(see {doc}`../../reference/cli` for all section flags):

```sh
uv run pynumbra report \
  --report-id audit_exp_2026_01 \
  --title "Synthetic Multi-Site Survival Audit" \
  --task-type survival \
  --manifest /tmp/run.manifest.json \
  --survival-calibration /tmp/survival_calibration.json \
  --json /tmp/audit_report.json \
  --markdown /tmp/audit_report.md \
  --csv-dir /tmp/audit_csv
```

## 5. Outbound Privacy Gate, Publication Tables/Figures & Audit Bundles

Before exporting manuscript tables, figures, or supplement bundles, enforce
outbound privacy checks and small-cell suppression (`ADR-0030`):

- **Outbound privacy gate (`pynumbra.artifacts`):** `PrivacyGateConfig`,
  `audit_export_privacy`, and `suppress_small_cells` scan nested JSON payloads,
  tables, captions, axis labels, and emitted UTF-8 text/SVG files for host
  paths, raw DICOM UIDs, ISO calendar dates, email/phone/SSN patterns, raw PHI
  keys, and non-pseudonymous identifiers—failing closed with redacted
  `ContractViolationError` diagnostics under `strict=True`. `suppress_small_cells`
  masks counts `0 < n < k` (default `k = 5`; `0` disables for public synthetic
  data only) as `"<k"`, detects complementary subtraction risks on visible
  marginals (`privacy_complementary_suppression_risk`), and supports iterative
  secondary suppression (`apply_complementary=True`).
- **Publication tables (`pynumbra.artifacts`):** `build_table1_cohort_summary`
  (accepting `FeatureTable`, `CohortAuditResult`, or cohort mappings with
  continuous `median_iqr`/`mean_sd`/`both`, categorical `n (%)`, missingness,
  optional site stratification with max pairwise `|SMD|`, and small-cell
  suppression) and `build_table2_evaluation_summary` (accepting `AuditReport`,
  `SiteGeneralizationReport`, `SiteSurvivalResult`,
  `CohortInstanceSegmentationResult`, or metric mappings) return immutable
  `PublicationTable` objects exported via `export_publication_table` (`.csv`,
  `.md`, LaTeX `booktabs` `.tex`, and optional metadata-stripped `.docx` when
  `python-docx` is installed).
- **Journal-ready figures (`pynumbra.viz`, optional `[viz]` extra):**
  Headless `FigureCanvasAgg` templates (`JOURNAL_PRESETS` for `single_column`
  85 mm and `double_column` 174 mm; Okabe-Ito colorblind-safe palette
  `OKABE_ITO_PALETTE`) include `plot_calibration_publication`,
  `plot_kaplan_meier_publication`, `plot_decision_curve_publication`,
  `plot_risk_coverage_publication`, `plot_signal_audit_dotplot`, and
  `plot_slice_montage_publication`, saved via metadata-stripped deterministic
  `export_publication_figure` (`.svg`, `.pdf`, `.png`).
- **Staged atomic publication bundles (`publish_audit_bundle`):** Stages
  `tables/`, `figures/`, `checklists/`, `report.json`, and `report.md` in a
  temporary directory, runs `audit_export_privacy` across structured payloads
  and emitted text/SVG files, records `privacy_gate.json` and SHA-256 digests
  (including an optional upstream `deid_receipt` hook via
  `load_and_verify_deid_receipt`) in `run_manifest.json`, and commits atomically
  only when the gate passes.

```python
from pynumbra.artifacts import (
    PrivacyGateConfig,
    build_table2_evaluation_summary,
    publish_audit_bundle,
)

with tempfile.TemporaryDirectory() as tmp:
    bundle_dir = Path(tmp) / "published_bundle"
    table2 = build_table2_evaluation_summary(report, small_cell_k=5)
    result = publish_audit_bundle(
        report,
        bundle_dir,
        table2=table2,
        table_formats=("csv", "md", "tex"),
        skip_figures=True,  # core-only mode without matplotlib
        privacy_config=PrivacyGateConfig(small_cell_k=5, strict=True),
    )
    print("bundle passed:", result.privacy_gate.passed, "files:", len(result.files))
```

From the CLI, pass `--publish-bundle` to `pynumbra report` (add `--skip-figures`
in core-only environments without `[viz]`):

```sh
uv run pynumbra report \
  --report-id audit_exp_2026_01 \
  --title "Synthetic Multi-Site Survival Audit" \
  --task-type survival \
  --manifest /tmp/run.manifest.json \
  --survival-calibration /tmp/survival_calibration.json \
  --publish-bundle /tmp/audit_bundle \
  --small-cell-k 5 \
  --table-formats csv,md,tex \
  --figure-formats svg,pdf,png \
  --journal-preset single_column
```

## 6. Upstream Broker-Ready De-Identification & Receipt Chaining

Before analysis or publication, teams operating under honest-broker protocols
can run the local upstream de-identification pipeline (`ADR-0031`) to convert
raw DICOM directories and linked clinical/omics CSV tables into a clean
workspace with a physically separated linkage vault and a privacy-verified
`deid_receipt.json` that chains directly into `pynumbra report --publish-bundle`:

```sh
# 1. Scrub raw DICOM and/or CSV into a clean workspace (one-way or separated vault):
uv run pynumbra deid \
  --dicom-in /path/to/raw_dicom \
  --csv-in /path/to/raw_cohort.csv \
  --patient-col patient_id \
  --date-cols enroll_date \
  --date-mode relative \
  --index-date-col enroll_date \
  --age-col age_years \
  --zip-col zip_code \
  --out /path/to/clean_workspace \
  --vault-out /path/to/broker_only/linkage_vault.enc \
  --quarantine-dir /path/to/broker_only/quarantine

# 2. Chain the verified deid_receipt.json into an ADR-0030 publication bundle:
uv run pynumbra report \
  --report-id audit_exp_2026_01 \
  --title "Synthetic Multi-Site Survival Audit" \
  --publish-bundle /path/to/audit_bundle \
  --deid-receipt /path/to/clean_workspace/deid_receipt.json
```

In Python, pass a shared `PseudonymRegistry` to both
`deidentify_dicom_directory` (`pynumbra.imaging`) and `deidentify_tabular_csv`
(`pynumbra.artifacts`), persist the separated vault via `validate_vault_path`
/ `registry.save_vault(...)` (default AES-256-GCM + scrypt via optional
`cryptography`, explicit opt-in `vault_format="json"`, or one-way mode), and
write the verified `DeidAuditReceipt` via `build_deid_receipt` and
`write_deid_receipt`. Note that software de-identification does not certify
legal anonymization or substitute for an independent institutional honest
broker.

## Common Pitfalls

- **Adding wall-clock timestamps into `parameters` or `outputs`.** Doing so
  breaks deterministic `cache_key()` and byte-identical JSON comparison across
  reruns.
- **Overwriting manifests or reports silently.** `write_run_manifest`,
  `write_audit_report_json`, `write_audit_report_markdown`, and
  `write_audit_report_csv_dir` raise if destination files already exist unless
  `overwrite=True` (or `--overwrite`) is passed explicitly.
- **Embedding raw identifiers or absolute paths.** Keep `input_digests` keyed
  by logical dataset names (e.g., `"cohort_csv"`) with SHA-256 hex digests,
  never raw institutional paths or patient identifiers. `AuditReport` raises
  `ContractViolationError` if raw DICOM PHI keys appear anywhere in inputs.

## Related Documentation

- [Provenance Conventions](../../architecture/provenance-conventions.md)
- [Case Manifest Specification](../../architecture/case-manifest.md)
- [CLI Reference (`pynumbra report`)](../../reference/cli.md)
- [ADR-0028: AuditReport and Reporting-Checklist Provenance](../../adr/0028-audit-report-and-reporting-checklist-provenance.md)
- [ADR-0030: Outbound Privacy Gate, Small-Cell Suppression, and Publication Bundles](../../adr/0030-outbound-privacy-gate-and-publication-bundles.md)
- [ADR-0031: Broker-Ready De-Identification Pipeline and Separated Linkage Vault](../../adr/0031-broker-ready-deidentification-and-linkage-vault.md)
- [Method Card: Outbound Privacy Gate, Publication Tables, and Staged Audit Bundles](../../methods/outbound-privacy-and-publication-bundles.md)
- [Method Card: Broker-Ready De-Identification Pipeline and Separated Linkage Vault](../../methods/broker-ready-deidentification-and-linkage-vault.md)
- [Launch PyNumbra Studio CLI and Manage Sessions](studio-cli-and-sessions.md)
