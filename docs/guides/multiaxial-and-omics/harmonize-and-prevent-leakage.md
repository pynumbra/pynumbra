# Harmonize Multi-Site Features and Prevent Leakage

Deduplicate identical columns, create zero-leakage patient-grouped and
leave-site-out (LSO) splits, fit Empirical Bayes ComBat on training sites only,
and audit features for site/batch shortcuts before model fitting.

```{note}
For the theory behind cross-validation leakage, Empirical Bayes ComBat, and
label-conditioned site-shortcut detection, see
[Multiaxial Data, Omics, Radiomics & Shortcuts](../../concepts/04-multiaxial-omics-radiomics-and-shortcuts.md).
```

## 1. Deduplicate Identical Features

Exact duplicate columns inflate apparent feature counts and can distort
regularization or feature-importance summaries. Collapse duplicates first with
`FeatureTable.deduplicate_features`, which preserves aligned `NaN` equality and
records a `tabular.deduplicate_features` lineage step.

```python
import numpy as np

from pynumbra.analysis import audit_feature_signals
from pynumbra.core import (
    CaseRecord,
    FeatureTable,
    group_kfold_cases,
    leave_site_out_splits,
    nested_splits,
)

rng = np.random.default_rng(7)
n_per_site = 40
sites = ["site_A"] * n_per_site + ["site_B"] * n_per_site + ["site_C"] * n_per_site
n = len(sites)

patient_ids = [f"PAT_{i:03d}" for i in range(n)]
patient_ids[1] = patient_ids[0]  # Repeated case for same patient inside site_A
sample_ids = [f"CASE_{i:03d}" for i in range(n)]
y = rng.integers(0, 2, size=n)

bio = y * 1.4 + rng.normal(0.0, 0.8, size=n)
bio_dup = bio.copy()
shift = np.array([0.0 if s == "site_A" else (2.5 if s == "site_B" else -1.5) for s in sites])
scale = np.array([1.0 if s == "site_A" else (1.8 if s == "site_B" else 0.7) for s in sites])
assay_shifted = 0.2 * y + shift + scale * rng.normal(0.0, 1.0, size=n)

table = FeatureTable(
    modality="proteomics",
    sample_ids=tuple(sample_ids),
    patient_ids=tuple(patient_ids),
    feature_names=("bio_signal", "bio_signal_dup", "assay_batch"),
    values=np.column_stack([bio, bio_dup, assay_shifted]),
)

dedup_table, dup_groups = table.deduplicate_features(atol=1e-10)
print("duplicate_groups:", dup_groups)
print("kept features:", dedup_table.feature_names)
```

Output:

```text
duplicate_groups: (('bio_signal', 'bio_signal_dup'),)
kept features: ('bio_signal', 'assay_batch')
```

## 2. Build Patient-Grouped and Leave-Site-Out Splits

Construct `CaseRecord` entries and pass them to `group_kfold_cases` or
`leave_site_out_splits`. Both reject duplicate `case_id` values and enforce zero
patient overlap across splits; `leave_site_out_splits` also rejects any
`patient_id` appearing under more than one `site_id`.

```python
records = [
    CaseRecord(
        case_id=sample_ids[i],
        patient_id=patient_ids[i],
        site_id=sites[i],
        label=int(y[i]),
    )
    for i in range(n)
]

kfold = group_kfold_cases(records, n_splits=5, seed=0, stratify=False)
print("kfold digest:", kfold.digest()[:12], "folds:", len(kfold.folds))
assert not (kfold.folds[0].train_patient_ids() & kfold.folds[0].test_patient_ids())

lso = leave_site_out_splits(records)
print("LSO folds:", [(f.fold_id, f.held_out_site, len(f.train), len(f.test)) for f in lso.folds])

nested = nested_splits(records, outer_strategy="leave_site_out", n_inner_splits=4, seed=0)
print(
    "nested digest:",
    nested.digest()[:12],
    "outer folds:",
    len(nested.folds),
    "inner folds:",
    len(nested.folds[0].inner_plan.folds),
)
assert not (nested.folds[0].outer_train_patient_ids() & nested.folds[0].outer_test_patient_ids())
```

Output:

```text
kfold digest: 5331f4035ecc folds: 5
LSO folds: [('site_site_A', 'site_A', 80, 40), ('site_site_B', 'site_B', 80, 40), ('site_site_C', 'site_C', 80, 40)]
nested digest: 908acb4dfabb outer folds: 3 inner folds: 4
```

Use `group_split_cases(...)` with `train_fraction`, `val_fraction`, and
`test_fraction` when you need a single deterministic 3-way split, or
`nested_splits(..., outer_strategy="group_kfold", n_outer_splits=5, n_inner_splits=4)`
when hyperparameter tuning runs inside each outer training split.

## 3. Fit ComBat on Training Sites Only and Apply Out of Sample

Never fit ComBat across pooled train and held-out rows. Fit `combat_harmonize`
on the training subset to obtain frozen `CombatParameters`, then transform
held-out rows from those fitted batches using `apply_combat` (or
`combat_params.transform(...)`).

```python
train_idx = [i for i, s in enumerate(sites) if s in ("site_A", "site_B")]
eval_idx = [i for i, s in enumerate(sites) if s == "site_B"][:10]

train_tbl = dedup_table.subset_samples([sample_ids[i] for i in train_idx])
eval_tbl = dedup_table.subset_samples([sample_ids[i] for i in eval_idx])
train_batches = [sites[i] for i in train_idx]
eval_batches = [sites[i] for i in eval_idx]

train_harm, combat_params = train_tbl.combat_harmonize(train_batches)
eval_harm = eval_tbl.apply_combat(combat_params, eval_batches)
# Equivalent alternative:
eval_harm_alt = combat_params.transform(eval_tbl, eval_batches)
assert np.allclose(eval_harm.values, eval_harm_alt.values)
print("fitted batches:", sorted(combat_params.gamma_star.keys()))
```

Output:

```text
fitted batches: ['site_A', 'site_B']
```

`apply_combat` and `CombatParameters.transform` reject unseen batch labels
(such as `site_C` above) with `ContractViolationError` rather than refitting
on held-out data.

## 4. Check for Site Shortcuts with `audit_feature_signals`

`audit_feature_signals` evaluates within-site binary AUROC, site-stratified
two-sided p-values, canonical-feature Benjamini-Hochberg FDR q-values, and
label-conditioned site separability / Kruskal-Wallis rank effect sizes
(`site_rank_eta2` vs. `label_rank_eta2`) so site prevalence differences are not
confused with scanner or assay shortcuts. It also runs leave-site-out (and
optional pooled patient-grouped K-fold) group evaluations with paired
patient-clustered bootstrap delta AUROC comparisons (`baseline_group`,
`compare_pooled_vs_lso=True`) and detects exact duplicates automatically.

```python
signal_report = audit_feature_signals(
    table,
    y,
    sites,
    feature_groups={
        "bio_only": ("bio_signal", "bio_signal_dup"),
        "all_features": table.feature_names,
    },
    min_site_samples=15,
    min_stratum_samples=10,
    baseline_group="bio_only",
    compare_pooled_vs_lso=True,
    n_inner_splits=5,
    n_bootstrap=200,
    seed=0,
)
for feat in signal_report.feature_reports:
    print(
        f"{feat.feature_name}: within_auroc={feat.within_site_auroc:.3f}, "
        f"p={feat.within_site_p_value:.3e}, q={feat.fdr_q_value:.3e}, "
        f"site_eta2={feat.site_rank_eta2:.3f}, label_eta2={feat.label_rank_eta2:.3f}, "
        f"tier={feat.shortcut_tier}, dup_of={feat.duplicate_of}"
    )
for grp in signal_report.group_reports:
    print(
        f"group={grp.group_name}: unique={grp.n_unique_features}/{grp.n_features}, "
        f"pooled_lso={grp.pooled_lso_auroc:.3f}, pooled_cv={grp.pooled_cv_auroc:.3f}, "
        f"simpson_gap={grp.simpson_gap:.3f}"
    )
for comp in signal_report.group_comparisons:
    print(
        f"cmp={comp.comparison_kind}: {comp.group_a} vs {comp.group_b}, "
        f"delta={comp.delta_auroc:+.3f}, 95%CI=[{comp.ci_low:+.3f}, {comp.ci_high:+.3f}], "
        f"p={comp.two_sided_p_value:.3f}"
    )
print("findings:", [(f.severity, f.code) for f in signal_report.findings])
```

Output:

```text
bio_signal: within_auroc=0.954, p=4.360e-17, q=8.720e-17, site_eta2=0.000, label_eta2=0.594, tier=clean_biological, dup_of=None
bio_signal_dup: within_auroc=0.954, p=4.360e-17, q=8.720e-17, site_eta2=0.000, label_eta2=0.594, tier=clean_biological, dup_of=bio_signal
assay_batch: within_auroc=0.550, p=3.469e-01, q=3.469e-01, site_eta2=0.565, label_eta2=0.000, tier=scanner_shortcut_risk, dup_of=None
group=bio_only: unique=1/2, pooled_lso=0.955, pooled_cv=0.949, simpson_gap=-0.001
group=all_features: unique=2/3, pooled_lso=0.956, pooled_cv=0.946, simpson_gap=-0.002
cmp=lso_vs_pooled_cv: bio_only vs bio_only, delta=+0.006, 95%CI=[-0.001, +0.013], p=0.090
cmp=lso_vs_pooled_cv: all_features vs all_features, delta=+0.010, 95%CI=[+0.002, +0.023], p=0.020
cmp=candidate_vs_baseline: all_features vs bio_only, delta=+0.001, 95%CI=[-0.003, +0.005], p=0.836
findings: [('warning', 'duplicate_features_detected'), ('warning', 'scanner_shortcut_risk'), ('warning', 'site_rank_effect_dominates'), ('info', 'group_comparison_not_significant')]
```

## 5. Compare Candidate Blocks with Leak-Free Stacked Late Fusion

Use `evaluate_stacked_late_fusion` to test whether adding a candidate
`FeatureTable` block improves outer-test discrimination and Brier score over a
`baseline_block` under nested CV. Base scorers are trained strictly on
inner-train splits to fit single-block calibrators and the multi-block
meta-learner (`"logistic"` or `"ridge"`) solely on `outer_train` inner OOF
scores, then all arms are evaluated on identical shared outer-test rows.

```python
from pynumbra.analysis import evaluate_stacked_late_fusion

fusion_report = evaluate_stacked_late_fusion(
    {
        "clinical_bio": FeatureTable(
            modality="clinical",
            sample_ids=tuple(sample_ids),
            patient_ids=tuple(patient_ids),
            feature_names=("bio_signal",),
            values=bio[:, None],
        ),
        "assay_batch": FeatureTable(
            modality="proteomics",
            sample_ids=tuple(sample_ids),
            patient_ids=tuple(patient_ids),
            feature_names=("assay_batch",),
            values=assay_shifted[:, None],
        ),
    },
    y,
    baseline_block="clinical_bio",
    site_ids=sites,
    outer_strategy="leave_site_out",
    n_inner_splits=4,
    n_bootstrap=200,
    seed=0,
)
for arm in fusion_report.model_metrics:
    print(
        f"{arm.model_name}: auroc={arm.auroc:.3f}, auprc={arm.auprc:.3f}, "
        f"brier={arm.brier_score:.3f}, oe={arm.oe_ratio:.3f}"
    )
cmp_a = fusion_report.auroc_comparisons[0]
print(
    f"delta_auroc={cmp_a.delta:+.3f}, 95%CI=[{cmp_a.ci_low:+.3f}, {cmp_a.ci_high:+.3f}], "
    f"p={cmp_a.two_sided_p_value:.3f}"
)
cmp_b = fusion_report.brier_comparisons[0]
print(
    f"delta_brier={cmp_b.delta:+.4f}, 95%CI=[{cmp_b.ci_low:+.4f}, {cmp_b.ci_high:+.4f}], "
    f"p={cmp_b.two_sided_p_value:.3f}"
)
print("findings:", [(f.severity, f.code) for f in fusion_report.findings])
```

Output:

```text
baseline_only: auroc=0.954, auprc=0.964, brier=0.087, oe=1.011
candidate_only:assay_batch: auroc=0.483, auprc=0.522, brier=0.253, oe=1.047
stacked_fusion: auroc=0.953, auprc=0.964, brier=0.087, oe=1.040
delta_auroc=-0.002, 95%CI=[-0.016, +0.007], p=0.726
delta_brier=+0.0001, 95%CI=[-0.0051, +0.0075], p=0.886
findings: [('info', 'fusion_no_significant_auroc_gain'), ('warning', 'fusion_brier_degradation'), ('warning', 'fusion_calibration_drift')]
```

## Common Pitfalls

- **Fitting ComBat globally before splitting.** Pooled fitting leaks test-set
  grand means, variances, and shrinkage priors into training folds. Pass
  `fit_indices=...` on the training rows or split first with `subset_samples`.
- **Passing an unseen site to `apply_combat`.** ComBat cannot adjust a site
  it never saw during fitting; leave-site-out evaluation requires testing
  unharmonized or site-agnostic features on the held-out site.
- **Confusing `raw_site_separability_auroc` with shortcut risk.** Always check
  `conditional_site_separability_auroc`, which conditions on class label `y`.
- **Ignoring cross-site patients.** If the same `patient_id` appears in two
  sites, `leave_site_out_splits` fails loudly with `ContractViolationError`.

## Related Documentation

- [Signal Audit, Cohort Integrity & Decision Stability](../../methods/signal-audit-cohort-integrity-and-decision-stability.md)
- [Model Contracts, Splits & Introspection](../../methods/model-contracts-and-introspection.md)
- [Run a Pre-Modeling Cohort Integrity Audit](run-cohort-integrity-audit.md)
