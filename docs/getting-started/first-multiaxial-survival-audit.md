# First Multiaxial Survival Audit *(Imaging-Optional)*

Run a complete multi-site oncology cohort and survival audit in Python using **only clinical, genomics, and proteomics data**—zero DICOM files, zero images, and only PyNumbra's core install (`numpy`, `pydicom`).

By the end of this walkthrough you will have:

1. Stored multiaxial features with explicit `np.nan` missingness (`FeatureTable`).
2. Caught hidden data hazards before modeling (`audit_cohort_integrity`).
3. Split a longitudinal multi-site cohort with zero patient leakage (`leave_site_out_splits`).
4. Recalibrated a drifted survival model out of sample (`fit_survival_recalibrator`).
5. Evaluated patient-clustered multi-site survival (`evaluate_site_survival`) and clinical net benefit (`survival_decision_curve_analysis`).

> **Research Use Only (`0.1.0.dev0`):** All data in this tutorial are deterministic synthetic examples.

## Step 1 — Build a Multiaxial Feature Table and Audit Rows

In real multi-center studies, clinical covariates, genomic summaries, and proteomic assays are rarely complete at every site. PyNumbra stores missing entries explicitly as `np.nan` instead of silently turning them into zeros.

```python
import math
import numpy as np

from pynumbra import (
    CaseRecord,
    CohortRow,
    FeatureTable,
    apply_survival_recalibrator,
    audit_cohort_integrity,
    evaluate_horizon_survival_calibration,
    evaluate_site_survival,
    fit_survival_recalibrator,
    leave_site_out_splits,
    survival_decision_curve_analysis,
)

# Combine clinical, genomic, and proteomic features with explicit np.nan missingness
multiaxial = FeatureTable(
    modality="multiaxial_oncology",
    sample_ids=("A1", "A2", "B1", "B2", "C1", "C2"),
    patient_ids=("PAT_A1", "PAT_A2", "PAT_B1", "PAT_B2", "PAT_C1", "PAT_C2"),
    feature_names=(
        "age_years",
        "mutation_burden",
        "circulating_protein_a",
        "circulating_protein_b",
    ),
    values=np.array(
        [
            [50.0, 4.2, 1.2, 3.1],
            [53.0, 6.8, 1.5, 3.4],
            [71.0, 8.1, 1.8, np.nan],
            [69.0, 5.4, 1.6, np.nan],
            [30.0, 2.9, 0.9, 2.0],
            [33.0, 3.5, 1.2, np.nan],
        ]
    ),
    units={
        "age_years": "years",
        "mutation_burden": "mut/Mb",
        "circulating_protein_a": "ng/mL",
        "circulating_protein_b": "ng/mL",
    },
)
print(f"FeatureTable: {multiaxial.n_samples} samples x {multiaxial.n_features} features")
print("Missing fractions:", multiaxial.missing_fraction_by_feature())
```

Verified output:

```text
FeatureTable: 6 samples x 4 features
Missing fractions: {'age_years': 0.0, 'mutation_burden': 0.0, 'circulating_protein_a': 0.0, 'circulating_protein_b': 0.5}
```

## Step 2 — Run a Pre-Modeling Cohort Integrity Audit

Before splitting or fitting any model, check your multi-site metadata table for silent failures. The synthetic 18-row table below intentionally includes a cross-site patient collision (`PAT_A4` at both `SITE_A` and `SITE_C`), a placeholder ID (`unknown`), site-skewed missingness in `circulating_protein_b`, primary-vs-secondary label disagreement, and a large age shift across sites:

```python
def _row(
    case_id: str,
    patient_id: str,
    site_id: str,
    timepoint: str,
    label: str | None,
    secondary_label: str,
    age_years: float,
    circulating_protein_b: float | None,
) -> CohortRow:
    return CohortRow(
        case_id=case_id,
        patient_id=patient_id,
        site_id=site_id,
        timepoint=timepoint,
        label=label,
        secondary_labels={"central_review": secondary_label},
        metadata={
            "age_years": age_years,
            "circulating_protein_b": circulating_protein_b,
        },
    )


cohort_rows = [
    _row("A1", "PAT_A1", "SITE_A", "t0", "POS", "POS", 50.0, 1.2),
    _row("A2", "PAT_A1", "SITE_A", "t1", "POS", "POS", 51.0, 1.4),
    _row("A3", "PAT_A3", "SITE_A", "t0", "NEG", "NEG", 49.0, 1.1),
    _row("A4", "PAT_A4", "SITE_A", "t0", "POS", "POS", 52.0, 1.3),
    _row("A5", "PAT_A5", "SITE_A", "t0", "NEG", "NEG", 48.0, 1.0),
    _row("A6", "PAT_A6", "SITE_A", "t0", "POS", "POS", 53.0, 1.5),
    _row("B1", "PAT_B1", "SITE_B", "t0", "POS", "POS", 71.0, None),
    _row("B2", "PAT_B2", "SITE_B", "t0", "POS", "NEG", 72.0, None),
    _row("B3", "PAT_B3", "SITE_B", "t0", "POS", "POS", 70.0, 1.8),
    _row("B4", "PAT_B4", "SITE_B", "t0", "POS", "POS", 73.0, None),
    _row("B5", "PAT_B5", "SITE_B", "t0", "POS", "POS", 71.5, None),
    _row("B6", "PAT_B6", "SITE_B", "t0", "NEG", "NEG", 69.0, 1.6),
    _row("C1", "PAT_C1", "SITE_C", "t0", "NEG", "NEG", 30.0, 0.9),
    _row("C2", "PAT_C2", "SITE_C", "t0", "POS", "POS", 31.0, 1.0),
    _row("C3", "PAT_C3", "SITE_C", "t0", "NEG", "POS", 29.0, None),
    _row("C4", "PAT_A4", "SITE_C", "t1", "NEG", "NEG", 32.0, 1.1),
    _row("C5", "PAT_C5", "SITE_C", "t0", "NEG", "NEG", 28.0, 0.8),
    _row("C6", "unknown", "SITE_C", "t0", None, "POS", 33.0, 1.2),
]

audit = audit_cohort_integrity(cohort_rows)
print(
    "Rows:",
    audit.n_rows,
    "Unique cases:",
    audit.n_unique_cases,
    "Unique patients:",
    audit.n_unique_patients,
)
print("Cross-site patient IDs:", audit.cross_site_patient_ids)
print("Placeholder IDs:", dict(audit.placeholder_patient_id_counts))
print("Missingness gaps:", {k: round(v, 3) for k, v in audit.missingness_gap_by_field.items()})
review = audit.label_discordance["central_review"]
print(
    f"Label discordance: {review.discordant_count}/{review.n_compared} (kappa={review.cohen_kappa:.3f})"
)
print("Findings:", [(f.code, f.severity) for f in audit.findings])
```

Verified output:

```text
Rows: 18 Unique cases: 18 Unique patients: 16
Cross-site patient IDs: ('PAT_A4',)
Placeholder IDs: {'unknown': 1}
Missingness gaps: {'label': 0.167, 'age_years': 0.0, 'circulating_protein_b': 0.667}
Label discordance: 2/17 (kappa=0.757)
Findings: [('cross_site_patient_collision', 'error'), ('placeholder_patient_ids', 'warning'), ('site_missingness_disparity', 'warning'), ('site_missingness_disparity', 'warning'), ('label_discordance', 'warning'), ('site_prevalence_shift', 'warning'), ('site_covariate_shift', 'warning'), ('site_covariate_shift', 'warning')]
```

Why this matters: a cross-site patient collision (`error` severity) means a naive leave-site-out split would leak the same patient into both training and test folds, and a `0.667` missingness gap lets a model learn *which site* measured the biomarker instead of true biology.

## Step 3 — Split a Clean Multi-Site Survival Cohort by Site

Now simulate a clean 3-site right-censored survival cohort (`180` rows, `150` unique patients; 10 patients per site have two longitudinal visits within the same site). A deliberately shifted source model under-predicts event risk at horizon `TAU = 1.0`:

```python
SEED = 2026
TAU = 1.0
WEIBULL_SHAPE = 1.4
SITE_PARAMS = {
    "SITE_A": (0.00, 0.90),
    "SITE_B": (0.25, 0.90),
    "SITE_C": (-0.20, 0.90),
}
SOURCE_ALPHA, SOURCE_BETA = -0.85, 0.45

site_ids, patient_ids, case_ids = [], [], []
times_list, events_list, risks_list = [], [], []
for site_index, (site_id, (alpha_site, beta)) in enumerate(SITE_PARAMS.items()):
    site_rng = np.random.default_rng(SEED + 100 * (site_index + 1))
    n_patients = 50
    patient_risks = site_rng.normal(0.0, 1.0, size=n_patients)
    row_counter = 0
    for patient_index in range(n_patients):
        x = float(patient_risks[patient_index])
        n_rows = 2 if patient_index < 10 else 1
        for _ in range(n_rows):
            u = float(site_rng.uniform(1e-6, 1.0 - 1e-6))
            event_time = (-math.log(u) / math.exp(alpha_site + beta * x)) ** (1.0 / WEIBULL_SHAPE)
            censor_time = float(site_rng.uniform(0.6, 3.0))
            observed = event_time <= censor_time
            site_ids.append(site_id)
            patient_ids.append(f"{site_id}_PAT_{patient_index:03d}")
            case_ids.append(f"{site_id}_C{row_counter:03d}")
            times_list.append(float(event_time if observed else censor_time))
            events_list.append(bool(observed))
            risks_list.append(x)
            row_counter += 1

times = np.asarray(times_list, dtype=np.float64)
events = np.asarray(events_list, dtype=np.bool_)
risks = np.asarray(risks_list, dtype=np.float64)
site_array = np.asarray(site_ids, dtype=object)
patient_array = np.asarray(patient_ids, dtype=object)
raw_survival = np.exp(-np.exp(SOURCE_ALPHA + SOURCE_BETA * risks) * (TAU**WEIBULL_SHAPE))

records = [
    CaseRecord(case_id=cid, patient_id=pid, site_id=sid)
    for cid, pid, sid in zip(case_ids, patient_ids, site_ids, strict=True)
]
plan = leave_site_out_splits(records)
print(f"Split strategy={plan.strategy} | folds={len(plan.folds)}")
for fold in plan.folds:
    train_pts = {r.patient_id for r in fold.train}
    test_pts = {r.patient_id for r in fold.test}
    assert train_pts.isdisjoint(test_pts)
    print(
        f"  {fold.fold_id}: train={len(fold.train)} rows, "
        f"test={len(fold.test)} rows, shared_patients={len(train_pts & test_pts)}"
    )
```

Verified output:

```text
Split strategy=leave_site_out | folds=3
  site_SITE_A: train=120 rows, test=60 rows, shared_patients=0
  site_SITE_B: train=120 rows, test=60 rows, shared_patients=0
  site_SITE_C: train=120 rows, test=60 rows, shared_patients=0
```

## Step 4 — Fit and Apply Leak-Free `cloglog` Survival Recalibration

In each fold, fit the complementary log-log (`cloglog`) recalibrator **only** on the two training sites, then apply it frozen to the held-out site:

```python
case_to_index = {cid: idx for idx, cid in enumerate(case_ids)}
calibrated_survival = np.full(times.shape, np.nan, dtype=np.float64)

for fold in plan.folds:
    train_idx = np.asarray([case_to_index[rec.case_id] for rec in fold.train], dtype=np.int64)
    test_idx = np.asarray([case_to_index[rec.case_id] for rec in fold.test], dtype=np.int64)
    recalibrator = fit_survival_recalibrator(
        times[train_idx],
        events[train_idx],
        risks[train_idx],
        horizon_time=TAU,
        method="slope_intercept",
    )
    calibrated_survival[test_idx] = apply_survival_recalibrator(recalibrator, risks[test_idx])
    print(
        f"  Fit {fold.fold_id}: n={recalibrator.n_fit_samples}, "
        f"intercept={recalibrator.intercept:+.3f}, slope={recalibrator.slope:.3f}"
    )

raw_cal = evaluate_horizon_survival_calibration(
    times, events, raw_survival, horizon_time=TAU, n_bins=5
)
recal_cal = evaluate_horizon_survival_calibration(
    times, events, calibrated_survival, horizon_time=TAU, n_bins=5
)
print(
    f"Raw source:   O/E={raw_cal.oe_ratio:.3f}, IPCW Brier={raw_cal.ipcw_brier_score:.3f}, "
    f"slope={raw_cal.calibration_slope:.3f}, findings={[f.code for f in raw_cal.findings]}"
)
print(
    f"Recalibrated: O/E={recal_cal.oe_ratio:.3f}, IPCW Brier={recal_cal.ipcw_brier_score:.3f}, "
    f"slope={recal_cal.calibration_slope:.3f}, findings={[f.code for f in recal_cal.findings]}"
)
```

Verified output:

```text
  Fit site_SITE_A: n=120, intercept=+0.074, slope=0.767
  Fit site_SITE_B: n=120, intercept=+0.149, slope=0.616
  Fit site_SITE_C: n=120, intercept=+0.224, slope=0.736
Raw source:   O/E=1.847, IPCW Brier=0.285, slope=1.563, findings=['survival_miscalibration_oe', 'survival_calibration_slope_extreme']
Recalibrated: O/E=1.008, IPCW Brier=0.190, slope=0.937, findings=[]
```

Out-of-sample recalibration brings the observed-to-expected ratio from `1.847` down to `1.008`, lowers IPCW Brier error from `0.285` to `0.190`, moves the calibration slope close to `1.0` (`0.937`), and clears every calibration warning.

## Step 5 — Evaluate Patient-Clustered Multi-Site Survival

Pass `patient_ids=patient_array` so bootstrap confidence intervals resample *patients* rather than treating repeated longitudinal visits as independent samples:

```python
site_report = evaluate_site_survival(
    times,
    events,
    risks,
    site_array,
    patient_ids=patient_array,
    predicted_survival=calibrated_survival,
    horizon_time=TAU,
    n_bootstrap=50,
    seed=SEED,
)
ci = site_report.pooled_c_index_ci
assert ci is not None and site_report.pooled_c_index is not None
print(
    f"Pooled C-index={site_report.pooled_c_index:.3f} (95% CI {ci[0]:.3f}-{ci[1]:.3f}), "
    f"within-site={site_report.weighted_within_site_c_index:.3f}, "
    f"Simpson gap={site_report.simpson_gap:+.3f}"
)
for s in site_report.site_summaries:
    print(
        f"  {s.site_id}: n={s.n_samples}, events={s.n_events}, "
        f"C={s.c_index:.3f}, IPCW AUROC={s.ipcw_auroc:.3f}, "
        f"Brier={s.ipcw_brier_score:.3f}, O/E={s.oe_ratio:.3f}"
    )
```

Verified output:

```text
Pooled C-index=0.683 (95% CI 0.634-0.734), within-site=0.684, Simpson gap=+0.002
  SITE_A: n=60, events=48, C=0.649, IPCW AUROC=0.685, Brier=0.200, O/E=1.159
  SITE_B: n=60, events=51, C=0.715, IPCW AUROC=0.816, Brier=0.173, O/E=0.977
  SITE_C: n=60, events=45, C=0.689, IPCW AUROC=0.738, Brier=0.201, O/E=0.910
```

## Step 6 — Check Clinical Utility with Survival Decision Curves

Decision curve analysis asks whether using the model's risk estimates beats "treat all" or "treat none" across probability thresholds.

> **Common Pitfall:** `survival_decision_curve_analysis` expects predicted **event risk** (`1.0 - calibrated_survival`), **not** survival probability (`calibrated_survival`).

```python
dca = survival_decision_curve_analysis(
    times,
    events,
    1.0 - calibrated_survival,
    horizon_time=TAU,
)
pr = dca.positive_threshold_range
assert pr is not None
print(
    f"Survival DCA (t={dca.horizon_time}): observed_event_risk={dca.observed_event_probability:.3f}, "
    f"positive_range=({pr[0]:.2f}-{pr[1]:.2f}), "
    f"net_interventions_avoided@0.20/0.50="
    f"{dca.net_interventions_avoided_per_100[3]:+.1f}/"
    f"{dca.net_interventions_avoided_per_100[9]:+.1f} per 100"
)
print("DCA findings:", [(f.code, f.severity) for f in dca.findings])
```

Verified output:

```text
Survival DCA (t=1.0): observed_event_risk=0.653, positive_range=(0.05-0.95), net_interventions_avoided@0.20/0.50=-0.3/+5.8 per 100
DCA findings: [('subgroup_insufficient_horizon_followup', 'warning')]
```

The `subgroup_insufficient_horizon_followup` warning is expected in this small synthetic cohort: at the highest threshold (`0.95`), every screen-positive case experienced an early event before `TAU = 1.0`, leaving no screen-positive rows still at risk at the horizon.

## Next Steps and Deeper Theory

- **Interactive notebooks:**
  - {doc}`/_generated/notebooks/14_multi_instance_cohort_and_survival_audit` — full self-contained cohort integrity, multi-site survival, recalibration, and DCA walkthrough.
  - {doc}`/_generated/notebooks/09_multiomics_classification_and_survival` — `FeatureTable`, `MultimodalCase`, classification, survival, and modality ablation.
- **Conceptual background (4-layer chapters):**
  - [Chapter 4: Multiaxial Omics, Radiomics, and Shortcuts](../concepts/04-multiaxial-omics-radiomics-and-shortcuts.md)
  - [Chapter 5: Calibration and Clinical Utility](../concepts/05-calibration-and-utility.md)
  - [Chapter 6: Survival Analysis for AI](../concepts/06-survival-analysis-for-ai.md)
- **No-code exploration:** Launch a synthetic multi-site CSV in [Clinician Tour: PyNumbra Studio](clinician-tour-studio.md).
