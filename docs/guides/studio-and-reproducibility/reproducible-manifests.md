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
env python: 3.11.18 pynumbra: 0.1.0.dev0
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
- [Launch PyNumbra Studio CLI and Manage Sessions](studio-cli-and-sessions.md)
