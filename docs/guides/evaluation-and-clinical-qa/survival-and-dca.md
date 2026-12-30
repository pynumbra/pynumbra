# Evaluate Multi-Site Survival and Decision Curves

Audit right-censored survival models across multiple sites, fit and apply
leak-free complementary log-log (`cloglog`) horizon recalibration, inspect
horizon calibration (O/E, CITL, IPCW Brier), and compute survival decision
curve analysis (DCA). All workflows are imaging-optional.

```{note}
For right-censoring, competing risks, Harrell's C, IPCW Brier, `cloglog`
recalibration, and survival net benefit equations, see
[Survival Analysis for AI](../../concepts/06-survival-analysis-for-ai.md).
```

## 1. Evaluate Multi-Site Survival Generalization

`evaluate_site_survival` reports pooled C-index (with bootstrap CIs),
sample-weighted within-site C-index, worst-site C-index, event-rate spread, and
optional horizon IPCW AUROC, Brier score, and O/E ratio when
`predicted_survival` and `horizon_time` are supplied. When `patient_ids` is
supplied, cross-site `patient_id` overlap raises `ContractViolationError` unless
`allow_patient_overlap=True` is explicitly passed.

```python
import numpy as np

from pynumbra.evaluation import (
    apply_survival_recalibrator,
    evaluate_horizon_survival_calibration,
    evaluate_site_survival,
    fit_survival_recalibrator,
    survival_decision_curve_analysis,
)

rng = np.random.default_rng(17)
n_per_site = 120
sites = np.array(["site_A"] * n_per_site + ["site_B"] * n_per_site + ["site_C"] * n_per_site)
n = len(sites)

risk_scores = rng.normal(0.0, 1.0, size=n)
site_hazard_shift = np.where(sites == "site_C", 0.6, 0.0)
rate = 0.04 * np.exp(0.9 * risk_scores + site_hazard_shift)
event_times = rng.exponential(scale=1.0 / rate)
censor_times = rng.uniform(10.0, 48.0, size=n)
times = np.minimum(event_times, censor_times)
events = (event_times <= censor_times).astype(np.int64)
horizon = 18.0

# Deliberately over-optimistic baseline survival predictions S(t_0)
pred_surv_raw = np.clip(np.exp(-0.025 * horizon * np.exp(1.2 * risk_scores)), 1e-4, 1.0 - 1e-4)

site_surv = evaluate_site_survival(
    times,
    events,
    risk_scores,
    sites,
    predicted_survival=pred_surv_raw,
    horizon_time=horizon,
    n_bootstrap=100,
    seed=0,
)
print(
    f"pooled_c={site_surv.pooled_c_index:.3f}, "
    f"within_c={site_surv.weighted_within_site_c_index:.3f}, "
    f"worst_c={site_surv.worst_site_c_index:.3f}, "
    f"event_spread={site_surv.event_rate_spread:.3f}"
)
```

Output:

```text
pooled_c=0.723, within_c=0.723, worst_c=0.694, event_spread=0.125
```

## 2. Fit and Apply Leak-Free `cloglog` Survival Recalibration

Fit `fit_survival_recalibrator` on training sites (`method` is `"intercept"` or
`"slope_intercept"`) and transform held-out predictions with
`apply_survival_recalibrator`. Evaluate horizon calibration before and after
with `evaluate_horizon_survival_calibration`.

```python
train_m = np.isin(sites, ["site_A", "site_B"])
test_m = sites == "site_C"

cal_raw = evaluate_horizon_survival_calibration(
    times[test_m], events[test_m], pred_surv_raw[test_m], horizon_time=horizon, n_bins=5
)
print(
    f"site_C raw cal:   O/E={cal_raw.oe_ratio:.3f}, "
    f"CITL={cal_raw.calibration_in_the_large:.3f}, "
    f"Brier={cal_raw.ipcw_brier_score:.3f}, findings={[f.code for f in cal_raw.findings]}"
)

recal = fit_survival_recalibrator(
    times[train_m],
    events[train_m],
    risk_scores[train_m],
    horizon_time=horizon,
    predicted_survival=pred_surv_raw[train_m],
    method="slope_intercept",
)
pred_surv_recal = apply_survival_recalibrator(
    recal,
    risk_scores[test_m],
    predicted_survival=pred_surv_raw[test_m],
)
cal_recal = evaluate_horizon_survival_calibration(
    times[test_m], events[test_m], pred_surv_recal, horizon_time=horizon, n_bins=5
)
print(
    f"site_C recal cal: O/E={cal_recal.oe_ratio:.3f}, "
    f"CITL={cal_recal.calibration_in_the_large:.3f}, "
    f"Brier={cal_recal.ipcw_brier_score:.3f}, findings={[f.code for f in cal_recal.findings]}"
)
```

Output:

```text
site_C raw cal:   O/E=1.633, CITL=0.241, Brier=0.232, findings=['survival_miscalibration_oe']
site_C recal cal: O/E=1.168, CITL=0.089, Brier=0.177, findings=[]
```

## 3. Compute Survival Decision Curve Analysis

`survival_decision_curve_analysis` evaluates horizon net benefit against
treat-all and treat-none strategies across risk thresholds. Pass **event risk**
`1.0 - S(t_0)`, not survival probability `S(t_0)`.

```python
pred_event_risk = 1.0 - pred_surv_recal
dca = survival_decision_curve_analysis(
    times[test_m],
    events[test_m],
    pred_event_risk,
    horizon_time=horizon,
    thresholds=np.linspace(0.2, 0.8, 7),
)
print(
    f"DCA obs_event_prob={dca.observed_event_probability:.3f}, "
    f"useful_range=[{dca.positive_threshold_min}, {dca.positive_threshold_max}]"
)
print("DCA findings:", [f.code for f in dca.findings])
```

Output:

```text
DCA obs_event_prob=0.621, useful_range=[0.2, 0.8]
DCA findings: ['subgroup_insufficient_horizon_followup']
```

## Common Pitfalls

- **Passing `predicted_survival` to `survival_decision_curve_analysis`.**
  `evaluate_horizon_survival_calibration` expects survival probability $S(t_0)$,
  whereas `survival_decision_curve_analysis` expects **event risk**
  $1 - S(t_0)$.
- **Choosing a `horizon_time` beyond follow-up support.** Late horizons with
  heavy censoring emit `subgroup_insufficient_horizon_followup` or
  `high_censoring_before_horizon` and degrade IPCW stability.
- **Forgetting to match `input_source` at transform time.** If you fit
  `fit_survival_recalibrator` with `predicted_survival=...`, pass
  `predicted_survival=...` to `apply_survival_recalibrator` as well.
- **Ignoring competing risks.** When non-target events prevent observation of
  the primary endpoint, use `evaluate_competing_risks` instead of naive
  `1 - KM`.

## Related Documentation

- [Survival Analysis for AI](../../concepts/06-survival-analysis-for-ai.md)
- [Multi-Omic Contracts, Classification & Survival](../../methods/multiomics-classification-and-survival.md)
- {doc}`/_generated/notebooks/14_multi_instance_cohort_and_survival_audit`
- [Audit Calibration, Site Drift, and Selective Abstention](calibration-and-abstention.md)
