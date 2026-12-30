# Audit Calibration, Site Drift, and Selective Abstention

Compute TRIPOD+AI binary calibration metrics (O/E, CITL, slope, Brier, ECE),
apply leak-free probability recalibration, evaluate per-site discrimination
and Simpson shifts, and run selective classification curves with retained and
deferred PPV/NPV diagnostics. All workflows are imaging-optional.

```{note}
For the distinction between discrimination, calibration, abstention, and
decision utility, see
[Calibration & Clinical Utility](../../concepts/05-calibration-and-utility.md).
```

## 1. Compute TRIPOD+AI Calibration Metrics

`calibration_metrics` reports `brier_score`, `expected_calibration_error`,
`oe_ratio`, `calibration_intercept` (calibration-in-the-large, CITL), and
`calibration_slope`, and flags `calibration_mean_drift` or
`calibration_slope_misaligned` when outside tolerances.

```python
import numpy as np

from pynumbra.analysis import (
    calibration_metrics,
    fit_probability_recalibrator,
    selective_classification_curve,
)
from pynumbra.evaluation import evaluate_site_classification

rng = np.random.default_rng(42)
n_per_site = 80
sites = np.array(["site_A"] * n_per_site + ["site_B"] * n_per_site + ["site_C"] * n_per_site)

latent = rng.normal(0.0, 1.4, size=len(sites))
true_prob = 1.0 / (1.0 + np.exp(-latent))
y_true = rng.binomial(1, true_prob)

# Deliberately overconfident and shifted upward at site_C
site_shift = np.where(sites == "site_C", 0.9, 0.0)
raw_prob = 1.0 / (1.0 + np.exp(-(1.5 * latent + 0.4 + site_shift)))

cal_raw = calibration_metrics(raw_prob, y_true, n_bins=10)
print(
    f"raw: Brier={cal_raw.brier_score:.3f}, ECE={cal_raw.expected_calibration_error:.3f}, "
    f"O/E={cal_raw.oe_ratio:.3f}, CITL={cal_raw.calibration_intercept:.3f}, "
    f"slope={cal_raw.calibration_slope:.3f}"
)
```

Output:

```text
raw: Brier=0.184, ECE=0.089, O/E=0.848, CITL=-0.573, slope=0.821
```

## 2. Fit and Apply Leak-Free Probability Recalibration

Fit `fit_probability_recalibrator` strictly on development/calibration sites
(`method` is `"intercept"`, `"platt"`, or `"temperature"`), then apply the
frozen recalibrator to held-out data via `.transform(...)`.

```python
cal_mask = np.isin(sites, ["site_A", "site_B"])
test_mask = sites == "site_C"

recal = fit_probability_recalibrator(raw_prob[cal_mask], y_true[cal_mask], method="platt")
test_prob_recal = recal.transform(raw_prob[test_mask])

cal_before_c = calibration_metrics(raw_prob[test_mask], y_true[test_mask], n_bins=8)
cal_after_c = calibration_metrics(test_prob_recal, y_true[test_mask], n_bins=8)
print(
    f"site_C raw:   O/E={cal_before_c.oe_ratio:.3f}, "
    f"CITL={cal_before_c.calibration_intercept:.3f}, Brier={cal_before_c.brier_score:.3f}"
)
print(
    f"site_C recal: O/E={cal_after_c.oe_ratio:.3f}, "
    f"CITL={cal_after_c.calibration_intercept:.3f}, Brier={cal_after_c.brier_score:.3f}"
)
```

Output:

```text
site_C raw:   O/E=0.801, CITL=-0.899, Brier=0.186
site_C recal: O/E=0.892, CITL=-0.390, Brier=0.172
```

## 3. Evaluate Per-Site Discrimination and Calibration Drift

`evaluate_site_classification` compares pooled AUROC against sample-weighted
within-site AUROC to surface Simpson shifts (`pooled_site_simpson_shift`) and
per-site calibration drift (`site_calibration_drift`). Pass `patient_ids` (or
explicit `n_bootstrap`) to compute pooled and per-site AUROC bootstrap
confidence intervals; by default (`allow_patient_overlap=False`), cross-site
`patient_id` overlap raises `ContractViolationError`.

```python
site_rep = evaluate_site_classification(y_true, raw_prob, sites, probabilities_calibrated=True)
print(
    f"pooled_auroc={site_rep.pooled_auroc:.3f}, "
    f"within_site_auroc={site_rep.weighted_within_site_auroc:.3f}, "
    f"simpson_gap={site_rep.simpson_gap:.3f}"
)
for s in site_rep.site_summaries:
    print(
        f"  {s.site_id}: n={s.n_samples}, prev={s.prevalence:.2f}, "
        f"auroc={s.auroc:.3f}, oe={s.oe_ratio:.3f}"
    )
```

Output:

```text
pooled_auroc=0.814, within_site_auroc=0.815, simpson_gap=0.001
  site_A: n=80, prev=0.53, auroc=0.806, oe=0.903
  site_B: n=80, prev=0.42, auroc=0.813, oe=0.847
  site_C: n=80, prev=0.54, auroc=0.827, oe=0.801
```

## 4. Run Selective Classification and Catch Triage Pitfalls

`selective_classification_curve` reports retained/deferred counts, selective
error, PPV, and NPV across coverage levels, and automatically emits
`selective_abstention_uninformative` or `selective_abstention_rule_out_only`
when abstention fails to improve risk or leaves zero positive predictions at
partial coverage.

```python
uncertainties = 1.0 - np.abs(2.0 * raw_prob - 1.0)
sel = selective_classification_curve(
    y_true,
    raw_prob,
    uncertainties=uncertainties,
    threshold=0.5,
    coverages=(0.4, 0.6, 0.8, 1.0),
)
print(f"AURC={sel.aurc:.3f}, findings={[f.code for f in sel.findings]}")
for pt in sel.points:
    print(
        f"  cov={pt.coverage:.1f}: retained={pt.n_retained}, deferred={pt.n_deferred}, "
        f"err={pt.selective_error:.3f}, ppv={pt.ppv:.3f}, npv={pt.npv:.3f}"
    )

# Trigger uninformative and rule-out-only alerts explicitly
sel_uninf = selective_classification_curve(
    y_true, raw_prob, uncertainties=np.abs(2.0 * raw_prob - 1.0), threshold=0.5
)
sel_ruleout = selective_classification_curve(
    y_true, raw_prob, uncertainties=raw_prob.copy(), threshold=0.5, coverages=(0.2, 0.6, 1.0)
)
print("inverted uncertainty findings:", [f.code for f in sel_uninf.findings])
print("rule-out-only findings:", [f.code for f in sel_ruleout.findings])
```

Output:

```text
AURC=0.208, findings=[]
  cov=0.4: retained=96, deferred=144, err=0.156, ppv=0.812, npv=0.926
  cov=0.6: retained=144, deferred=96, err=0.174, ppv=0.771, npv=0.938
  cov=0.8: retained=192, deferred=48, err=0.234, ppv=0.710, npv=0.868
  cov=1.0: retained=240, deferred=0, err=0.275, ppv=0.685, npv=0.784
inverted uncertainty findings: ['selective_abstention_uninformative']
rule-out-only findings: ['selective_abstention_rule_out_only']
```

## Common Pitfalls

- **Passing uncalibrated decision scores as probabilities.** Check
  `probabilities_calibrated` and run `calibration_metrics` before interpreting
  `threshold=0.5` or NPV/PPV values.
- **Fitting `fit_probability_recalibrator` on the test site.** Always fit on a
  held-out development/calibration split; `method` accepts only `"intercept"`,
  `"platt"`, or `"temperature"`.
- **Ignoring `selective_abstention_rule_out_only`.** A model that achieves low
  selective error solely by retaining negative cases yields undefined PPV at
  partial coverage and cannot support rule-in escalation.
- **Reporting only pooled AUROC.** Prevalence shifts across sites can mask or
  inflate pooled discrimination; inspect `simpson_gap` and `site_summaries`.

## Related Documentation

- [Calibration & Clinical Utility](../../concepts/05-calibration-and-utility.md)
- [Attribution, Interventions & Uncertainty](../../methods/attribution-interventions-and-uncertainty.md)
- [Evaluate Multi-Site Survival and Decision Curves](survival-and-dca.md)
