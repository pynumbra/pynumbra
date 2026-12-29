# Run a Pre-Modeling Cohort Integrity Audit

Screen multi-site tabular cohorts for duplicate case IDs, cross-site patient
collisions, collapsed placeholder IDs, site-stratified missingness disparities,
label discordance, prevalence shifts, and numeric covariate shifts before
splitting or training.

```{note}
For the rationale behind pre-modeling cohort auditing and shift diagnostics,
see
[Multiaxial Data, Omics, Radiomics & Shortcuts](../../concepts/04-multiaxial-omics-radiomics-and-shortcuts.md).
```

## 1. Define Rows and Run `audit_cohort_integrity`

Pass a sequence of `CohortRow` instances (or equivalent dictionaries with
required `case_id` and `patient_id` keys). `audit_cohort_integrity` accepts
optional `site_id`, `timepoint`, `label`, `secondary_labels`, and `metadata`
fields and returns an immutable `CohortAuditResult`.

```python
import json

from pynumbra.core import CohortRow, audit_cohort_integrity

rows = [
    # Duplicate case_id
    CohortRow(
        case_id="C001",
        patient_id="P001",
        site_id="site_A",
        timepoint=0,
        label=1,
        secondary_labels={"external_review": 1},
        metadata={"age": 62.0, "biomarker": 10.5},
    ),
    CohortRow(
        case_id="C001",
        patient_id="P001",
        site_id="site_A",
        timepoint=0,
        label=1,
        secondary_labels={"external_review": 0},
        metadata={"age": 62.0, "biomarker": 10.5},
    ),
    # Cross-site patient collision
    CohortRow(
        case_id="C002",
        patient_id="P002",
        site_id="site_A",
        timepoint=0,
        label=1,
        secondary_labels={"external_review": 1},
        metadata={"age": 59.0, "biomarker": 11.2},
    ),
    CohortRow(
        case_id="C003",
        patient_id="P002",
        site_id="site_B",
        timepoint=1,
        label=0,
        secondary_labels={"external_review": 0},
        metadata={"age": 74.0, "biomarker": None},
    ),
    # Collapsed placeholder patient ID
    CohortRow(
        case_id="C004",
        patient_id="UNKNOWN",
        site_id="site_B",
        timepoint=0,
        label=0,
        secondary_labels={"external_review": 0},
        metadata={"age": 72.0, "biomarker": None},
    ),
    CohortRow(
        case_id="C005",
        patient_id="UNKNOWN",
        site_id="site_B",
        timepoint=0,
        label=0,
        secondary_labels={"external_review": 1},
        metadata={"age": 76.0, "biomarker": None},
    ),
]

report = audit_cohort_integrity(
    rows,
    placeholder_ids=("unassigned",),
    max_cases_per_patient_warning=5,
    max_patient_share_warning=0.5,
    max_missingness_gap=0.15,
    max_label_discordance=0.1,
    max_prevalence_spread=0.15,
    max_smd_warning=0.2,
)
```

## 2. Inspect Summary Counts and `Finding` Severities

`Finding.severity` uses the four-level literal
`Literal["info", "warning", "error", "critical"]`. In `audit_cohort_integrity`,
structural collisions emit `"error"` and distributional/quality flags emit
`"warning"`:

```python
print(
    f"rows={report.n_rows}, unique_cases={report.n_unique_cases}, "
    f"unique_patients={report.n_unique_patients}"
)
print("duplicate_case_ids:", report.duplicate_case_ids)
print("cross_site_patient_ids:", report.cross_site_patient_ids)
print("placeholder_patient_id_counts:", dict(report.placeholder_patient_id_counts))
for finding in report.findings:
    print(f"[{finding.severity}] {finding.code}: {finding.message}")
```

Output:

```text
rows=6, unique_cases=5, unique_patients=3
duplicate_case_ids: ('C001',)
cross_site_patient_ids: ('P002',)
placeholder_patient_id_counts: {'unknown': 2}
[error] duplicate_case_ids: Detected 1 duplicated case_id value(s) across 1 extra row(s).
[error] cross_site_patient_collision: Detected 1 patient_id value(s) recorded under more than one distinct site_id.
[warning] placeholder_patient_ids: Detected 2 cohort row(s) using placeholder patient_id values.
[warning] site_missingness_disparity: Site-stratified missingness gap for field 'biomarker' is 1.000 (threshold 0.150).
[warning] label_discordance: Secondary label source 'external_review' disagrees with the primary label on 2/6 compared row(s) (rate 0.333 > threshold 0.100).
[warning] site_prevalence_shift: Maximum cross-site label prevalence spread is 1.000, exceeding threshold 0.150.
[warning] site_covariate_shift: Numeric metadata field 'age' shows cross-site covariate shift (max |SMD| = 8.510; threshold 0.200).
```

## 3. Export Deterministic JSON and Markdown Reports

`to_dict()` produces strict RFC-8259 JSON-compatible values (converting
non-finite floats to `None`), and `to_markdown()` renders a deterministic table
summary plus the findings list.

```python
json_text = json.dumps(report.to_dict(), indent=2, allow_nan=False)
md_text = report.to_markdown()
print("json bytes:", len(json_text), "md lines:", len(md_text.splitlines()))
```

Output:

```text
json bytes: 5471 md lines: 76
```

## 4. Gate Downstream Pipelines on Finding Severity

```python
blocking = [f for f in report.findings if f.severity in ("error", "critical")]
if blocking:
    codes = ", ".join(f.code for f in blocking)
    print(f"Audit blocked splitting due to: {codes}")
```

## Common Pitfalls

- **Treating `to_dict()` output as safe for raw identifiers.** Use
  pseudonymous `case_id` and `patient_id` values in `CohortRow`; never pass raw
  names, MRNs, or unredacted institutional IDs.
- **Custom placeholder tokens omitted.** Default placeholders cover tokens such
  as `"unknown"`, `"na"`, `"n/a"`, `"none"`, `"null"`, `"anon"`, `"anonymous"`,
  `"0"`, and `"0000"`. Add site-specific placeholders via `placeholder_ids=...`.
- **Ignoring `error` findings before calling `leave_site_out_splits`.** A
  `cross_site_patient_collision` causes `leave_site_out_splits` to raise
  `ContractViolationError`.

## Related Documentation

- [Signal Audit, Cohort Integrity & Decision Stability](../../methods/signal-audit-cohort-integrity-and-decision-stability.md)
- [Harmonize Multi-Site Features and Prevent Leakage](harmonize-and-prevent-leakage.md)
