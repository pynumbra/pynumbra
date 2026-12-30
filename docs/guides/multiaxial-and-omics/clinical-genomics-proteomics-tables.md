# Build Clinical, Genomics, and Proteomics Tables

Construct typed, imaging-optional feature matrices and multimodal case records
for clinical covariates, whole-exome sequencing (WES) mutation summaries, and
circulating biomarker or proteomics assays—while preserving missingness as
explicit `np.nan` and pseudonymizing source identifiers.

```{note}
For the scientific motivation behind explicit missingness, shortcut control,
and multiaxial alignment (without repeating it here), see
[Multiaxial Data, Omics, Radiomics & Shortcuts](../../concepts/04-multiaxial-omics-radiomics-and-shortcuts.md).
PyNumbra does not include raw bioinformatics pipelines such as FASTQ/BAM variant
calling.
```

## 1. Construct `FeatureTable` Objects for Non-Imaging Axes

Every tabular axis uses `FeatureTable` with unique `sample_ids`, aligned
`patient_ids`, unique `feature_names`, and a 2D `float64` matrix (`values`).
Record missing measurements as `np.nan` rather than `0.0`.

```python
import numpy as np

from pynumbra.core import CaseRef, FeatureTable, MultimodalCase

sample_ids = ("S01", "S02", "S03", "S04")
patient_ids = ("P01", "P02", "P03", "P04")

clinical = FeatureTable(
    modality="clinical",
    sample_ids=sample_ids,
    patient_ids=patient_ids,
    feature_names=(
        "age_years",
        "performance_status",
        "comorbidity_index",
        "prior_systemic_lines",
    ),
    values=np.array(
        [
            [62.0, 0.0, 1.0, 0.0],
            [71.0, 1.0, 3.0, 2.0],
            [54.0, np.nan, 0.0, 1.0],
            [68.0, 2.0, 2.0, 1.0],
        ],
        dtype=np.float64,
    ),
    units={
        "age_years": "years",
        "performance_status": "score",
        "comorbidity_index": "count",
    },
)

genomics = FeatureTable(
    modality="mutations",
    sample_ids=sample_ids,
    patient_ids=patient_ids,
    feature_names=("GENE_A_mut", "GENE_B_mut", "tmb_mut_per_mb"),
    values=np.array(
        [
            [1.0, 0.0, 8.4],
            [0.0, 1.0, 4.1],
            [np.nan, np.nan, np.nan],  # Unsequenced sample stays NaN
            [1.0, 1.0, 12.6],
        ],
        dtype=np.float64,
    ),
    units={"tmb_mut_per_mb": "mut/Mb"},
)

proteomics = FeatureTable(
    modality="proteomics",
    sample_ids=sample_ids,
    patient_ids=patient_ids,
    feature_names=("marker_alpha", "marker_beta"),
    values=np.array(
        [
            [12.3, 4.5],
            [np.nan, 6.2],
            [9.8, 3.9],
            [15.1, np.nan],
        ],
        dtype=np.float64,
    ),
    units={"marker_alpha": "pg/mL", "marker_beta": "ng/mL"},
)

print("clinical missing:", clinical.missing_fraction_by_feature())
print("genomics missing:", genomics.missing_fraction_by_feature())
print("proteomics summary:", proteomics.summary())
```

Verified output summary:

```text
clinical missing: {'age_years': 0.0, 'performance_status': 0.25, 'comorbidity_index': 0.0, 'prior_systemic_lines': 0.0}
genomics missing: {'GENE_A_mut': 0.25, 'GENE_B_mut': 0.25, 'tmb_mut_per_mb': 0.25}
proteomics summary: {'modality': 'proteomics', 'n_samples': 4, 'n_features': 2, 'missing_fraction': 0.25, 'n_lineage_steps': 0}
```

`FeatureTable.summary()` intentionally omits `sample_ids` and `patient_ids` so
it is safe to log in manifests or reports.

## 2. Pair Available Modalities in `MultimodalCase`

`MultimodalCase` keeps missing modalities explicitly absent rather than
zero-filling them. Pass single-sample tables (`n_samples == 1`) created with
`subset_samples(...)`. No imaging modality is required.

```python
expected = ("clinical", "mutations", "proteomics")
case_incomplete = MultimodalCase(
    case=CaseRef(case_id="CASE_0002", timepoint="baseline"),
    expected_modalities=expected,
    tables={
        "clinical": clinical.subset_samples(("S03",)),
        "proteomics": proteomics.subset_samples(("S03",)),
    },
)
print("present:", case_incomplete.present_modalities)
print("missing:", case_incomplete.missing_modalities)

# Drop a modality cleanly while preserving expected_modalities for ablation
ablated = case_incomplete.with_ablated_modalities(("proteomics",))
print("after ablation:", ablated.present_modalities, "missing:", ablated.missing_modalities)
```

Output:

```text
present: ('clinical', 'proteomics')
missing: ('mutations',)
after ablation: ('clinical',) missing: ('mutations', 'proteomics')
```

When a `MultimodalCase` also holds co-registered 3D `SpatialImage` modalities in
`case.images`, call `case.stack_images(modalities, affine_atol=1e-4)` to
validate matching shape, axis order, coordinate system, and affine alignment
and return a contiguous `(C, slice, row, column)` `float32` array alongside the
shared `SpatialGeometry`.

## 3. Load CSV Cohorts with Sequential Pseudonymization

`load_cohort_csv` uses only the Python standard library `csv` module, replaces
raw row and patient identifiers with sequential `CASE_0000` / `PAT_0000`
pseudonyms, separates `site_col` from biological `subgroup_col`, and leaves
missing feature cells (`""`, `"NA"`, `"null"`, etc.) as `np.nan`.

```python
import tempfile
from pathlib import Path

from pynumbra.imaging import load_cohort_csv

with tempfile.TemporaryDirectory() as tmp:
    csv_path = Path(tmp) / "cohort.csv"
    csv_path.write_text(
        "raw_pid,site,time_mo,event,label,age_years,marker_alpha,comorbidity_index\n"
        "SRC-101,site_A,18.5,1,1,62,12.3,1\n"
        "SRC-101,site_A,24.0,0,0,63,NA,1\n"
        "SRC-202,site_B,11.2,1,1,71,15.8,3\n"
        "SRC-303,site_B,36.0,0,0,54,,0\n",
        encoding="utf-8",
    )
    cohort = load_cohort_csv(
        csv_path,
        patient_col="raw_pid",
        site_col="site",
        time_col="time_mo",
        event_col="event",
        label_col="label",
        time_unit="months",
    )
    print("sample_ids:", cohort.sample_ids)
    print("patient_ids:", cohort.patient_ids)
    print("site_ids:", cohort.site_ids)
    print("missing:", cohort.features.missing_fraction_by_feature())
```

Output:

```text
sample_ids: ('CASE_0000', 'CASE_0001', 'CASE_0002', 'CASE_0003')
patient_ids: ('PAT_0000', 'PAT_0000', 'PAT_0001', 'PAT_0002')
site_ids: ('site_A', 'site_A', 'site_B', 'site_B')
missing: {'age_years': 0.0, 'marker_alpha': 0.5, 'comorbidity_index': 0.0}
```

## 4. Load cBioPortal Multi-Omic JSON Bundles

`load_cbioportal_study_json` builds aligned `clinical`, `mutations`, and
`transcriptomics` `FeatureTable` instances with sequential `PAT_0000`
pseudonyms. Supply `sample_by_patient` in the JSON bundle (or pass
`sequenced_patient_ids=...`) so unprofiled patients receive `np.nan` in
`mutations` instead of being silently treated as wild-type `0.0`.

```python
import json
import tempfile
from pathlib import Path

from pynumbra.imaging import load_cbioportal_study_json

with tempfile.TemporaryDirectory() as tmp:
    json_path = Path(tmp) / "study.json"
    bundle = {
        "study_id": "synthetic_multiomic_study",
        "patient_ids": ["RAW_P1", "RAW_P2", "RAW_P3"],
        "sample_by_patient": {"RAW_P1": "RAW_S1", "RAW_P2": "RAW_S2"},
        "clinical": [
            {"patientId": "RAW_P1", "clinicalAttributeId": "AGE", "value": "61"},
            {"patientId": "RAW_P1", "clinicalAttributeId": "OS_MONTHS", "value": "20.5"},
            {"patientId": "RAW_P1", "clinicalAttributeId": "OS_STATUS", "value": "1:DECEASED"},
            {"patientId": "RAW_P2", "clinicalAttributeId": "AGE", "value": "55"},
            {"patientId": "RAW_P2", "clinicalAttributeId": "OS_MONTHS", "value": "34.0"},
            {"patientId": "RAW_P2", "clinicalAttributeId": "OS_STATUS", "value": "0:LIVING"},
            {"patientId": "RAW_P3", "clinicalAttributeId": "AGE", "value": "69"},
            {"patientId": "RAW_P3", "clinicalAttributeId": "OS_MONTHS", "value": "14.2"},
            {"patientId": "RAW_P3", "clinicalAttributeId": "OS_STATUS", "value": "1:DECEASED"},
        ],
        "mutations": [{"patientId": "RAW_P1", "gene": {"hugoGeneSymbol": "TP53"}}],
        "mrna_zscores": [
            {"patientId": "RAW_P1", "hugoGeneSymbol": "EGFR", "value": 1.25},
            {"patientId": "RAW_P2", "hugoGeneSymbol": "EGFR", "value": -0.4},
        ],
    }
    json_path.write_text(json.dumps(bundle), encoding="utf-8")
    cbio = load_cbioportal_study_json(
        json_path,
        clinical_attributes=("AGE",),
        mutation_genes=("TP53", "PIK3CA"),
        mrna_genes=("EGFR",),
    )
    print("patient_ids:", cbio.patient_ids)
    print("mutations:\n", cbio.mutations.values)
    print("findings:", [(f.severity, f.code) for f in cbio.findings])
```

Output:

```text
patient_ids: ('PAT_0000', 'PAT_0001', 'PAT_0002')
mutations:
 [[ 1.  0.]
 [ 0.  0.]
 [nan nan]]
findings: [('info', 'mutation_panel_coverage_assumed')]
```

## Common Pitfalls

- **Treating unsequenced samples as wild-type `0.0`.** Without
  `sample_by_patient` or `sequenced_patient_ids`, `load_cbioportal_study_json`
  falls back to `0.0` for missing mutation rows and emits an `info` finding
  (`mutation_sampling_unverified`).
- **Passing multi-row tables into `MultimodalCase.tables`.** Each entry must
  have `n_samples == 1`; use `table.subset_samples((sid,))` first.
- **Supplying `inf` or `-inf` in `FeatureTable.values`.** Only finite floats
  and `np.nan` are accepted; infinities raise `ContractViolationError`.
- **Omitting `time_col` or `event_col` individually.** `load_cohort_csv`
  requires both survival columns together or neither.

## Related Documentation

- [Multi-Omic Contracts, Classification & Survival](../../methods/multiomics-classification-and-survival.md)
- [Harmonize Multi-Site Features and Prevent Leakage](harmonize-and-prevent-leakage.md)
- [Run a Pre-Modeling Cohort Integrity Audit](run-cohort-integrity-audit.md)
