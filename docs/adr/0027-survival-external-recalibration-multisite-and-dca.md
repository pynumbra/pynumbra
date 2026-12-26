# ADR-0027: External Survival Recalibration, Multi-Site Survival Evaluation, and Survival Decision Curve Analysis

- **Status:** Accepted
- **Date:** 2026-12-26

## Context

PyNumbra's right-censored survival evaluation already provided Harrell's C-index,
Kaplan-Meier curves with Greenwood pointwise confidence intervals, and Graf inverse
probability of censoring weighted (IPCW) Brier scores. Binary classification evaluation
(ADR-0023) also provided leak-free post-hoc recalibration, calibration-in-the-large,
calibration slopes, multi-site Simpson-shift auditing with patient-clustered bootstrap
confidence intervals, and Vickers Decision Curve Analysis (DCA). Survival evaluation had
no equivalent external recalibration primitives, horizon calibration summary, multi-site
survival report, or survival-adapted decision curve, so survival models could not be
audited with the same external-validation parity.

## Decision

1. **Add leak-free survival recalibration in `pynumbra.evaluation.survival`:**
   - Add frozen `slots=True` `SurvivalRecalibrator` with method
     `"intercept" | "slope_intercept"`, positive `horizon_time`, symmetric probability
     clipping bound `clip_eps`, fitted parameters, and training provenance (`n_fit_samples`,
     `n_fit_events`, `n_fit_events_by_horizon`, `n_fit_censored_before_horizon`,
     `observed_event_probability`, `converged`, `l2_penalty`, and `input_source`
     (`"risk_scores"` or `"predicted_survival"`)).
   - Use the complementary log-log proportional-hazards parameterization
     `S(t | x) = exp(-exp(alpha + beta * eta(x)))`, where `eta(x)` is the supplied risk
     score or `log(-log(clipped(S_raw(t | x))))` when `predicted_survival` is supplied.
   - `fit_survival_recalibrator` with `method="intercept"` fixes `beta = 1.0` and solves
     `alpha` by damped Newton/bisection so mean predicted event risk equals Kaplan-Meier
     observed event risk at `horizon_time`. `method="slope_intercept"` fits both
     `(alpha, beta)` by damped Newton-Raphson on the IPCW-weighted Bernoulli cloglog
     likelihood at the horizon, with L2-penalty fallback `(1e-8, 1e-4, 1e-2)`. Require at
     least one observed event at or before the horizon, at least one subject followed past
     the horizon, `0 < KM risk < 1`, nonconstant `eta`, finite positive fitted slope, and
     finite inputs; reject degenerate or unidentifiable cases with `InputError`.
   - Use the existing Graf IPCW convention: events with `T_i <= horizon` receive weight
     `1 / G(T_i-)` and subjects with `T_i > horizon` receive weight `1 / G(horizon)`.
   - `fit_survival_recalibrator` records which predictor scale supplied `eta` as
     `input_source`; `apply_survival_recalibrator` requires the same mode and rejects a
     mismatch with `ContractViolationError`.
   - `apply_survival_recalibrator` uses only the frozen parameters and held-out scores or
     predicted survival probabilities; it never reads target times, events, or labels and
     returns survival probabilities strictly in `(0, 1)` after clipping.
2. **Add horizon survival calibration in `pynumbra.evaluation.survival`:**
   - Add frozen `slots=True` `SurvivalCalibrationBin` and `SurvivalCalibrationResult` and
     `evaluate_horizon_survival_calibration`.
   - Report Kaplan-Meier observed event probability, mean predicted event probability,
     O/E ratio, calibration-in-the-large difference and cloglog intercept, IPCW-weighted
     cloglog calibration slope, Graf IPCW Brier score, quantile risk bins comparing mean
     predicted event probability with within-bin Kaplan-Meier observed event probability,
     and structured `Finding` warnings `survival_miscalibration_oe`,
     `survival_calibration_slope_extreme`, and `high_censoring_before_horizon`.
   - Emit `None` for O/E, intercept, or slope when the corresponding quantity is
     undefined (for example zero expected risk, degenerate observed risk, or constant
     predictions), and map non-finite values to `None` in `.to_dict()` for strict
     RFC-8259 JSON.
   - Return `None` for the IPCW Brier score when no horizon outcome is observable (zero
     events at or before `horizon_time` and zero survivors beyond it), and return `None`
     for O/E at such unobservable horizons instead of reporting false `0.0` perfection.
3. **Add multi-site survival evaluation in `pynumbra.evaluation.external`:**
   - Add frozen `slots=True` `SiteSurvivalSummary`, `SiteSurvivalResult`, and
     `evaluate_site_survival` mirroring `evaluate_site_classification`.
   - Report pooled and per-site `n_samples`, `n_events`, crude `event_rate`, Harrell's
     C-index with deterministic patient-clustered percentile bootstrap confidence
     intervals (resampling all rows sharing a `patient_ids` cluster, or treating each row
     as an independent cluster when omitted), and optimal horizon metrics: IPCW
     time-dependent AUROC, Graf IPCW Brier score, and O/E event-risk ratio (the latter two
     when `predicted_survival` is supplied).
   - Report sample-weighted within-site C-index, pooled-versus-within-site gap alias
     `simpson_gap`, worst finite site C-index, cross-site event-rate spread, and findings
     `sparse_event_site`, `site_event_rate_heterogeneity`,
     `pooled_site_simpson_shift`, and `site_insufficient_horizon_followup`.
   - For a site with zero known horizon outcomes (no event at or before `horizon_time` and
     no survivor beyond it), report horizon AUROC, Brier, and O/E as `None`; emit
     `site_insufficient_horizon_followup` whenever a site's maximum follow-up is below
     `horizon_time`.
4. **Add survival-adapted Vickers DCA in `pynumbra.evaluation.decision`:**
   - Add frozen `slots=True` `SurvivalDecisionCurveResult` and
     `survival_decision_curve_analysis` with default thresholds `0.05` through `0.95`
     (19 points) or explicit thresholds strictly inside `(0, 1)`.
   - Use pure-NumPy Kaplan-Meier survival at `horizon_time` overall and among
     screen-positive rows (`predicted_event_risk >= p_t`):
     `NB(p_t) = P(p >= p_t) * ((1 - S_+) - S_+ * p_t / (1 - p_t))`, compared with
     treat-all `(1 - S_KM) - S_KM * p_t / (1 - p_t)` and treat-none `0`.
   - Return frozen arrays, net interventions avoided per 100 rows, the
     `positive_threshold_range` of evaluated thresholds with positive model net benefit,
     and findings `high_censoring_before_horizon`, `model_fails_to_beat_treat_none`,
     `model_fails_to_beat_treat_all`, and `subgroup_insufficient_horizon_followup`.
   - Emit `subgroup_insufficient_horizon_followup` when one or more evaluated thresholds
     select a non-empty screen-positive subgroup whose maximum follow-up is below
     `horizon_time`, where Kaplan-Meier survival has no at-risk support at the horizon.
5. **Preserve layering, determinism, and dependency isolation:**
   - Keep all new math pure NumPy with stdlib `math`/`statistics`; add zero required
     dependencies and no top-level optional imports. Re-export public symbols from
     `pynumbra.evaluation` and `pynumbra`.
   - Vectorize Harrell's C-index in fixed-size row chunks while preserving exact
     event-before-censoring tie semantics, and cache deterministic bootstrap seeds per
     site (`seed + 1000 * (site_index + 1)`).

## Consequences

- Callers can fit survival recalibration on a calibration split and apply it to held-out
  evaluation data without target leakage, then audit horizon calibration, multi-site
  survival performance, and survival decision curves with immutable, JSON-safe reports.
- The intercept-only method corrects baseline hazard shift while preserving ordering;
  the slope-intercept method can additionally correct calibration slope shift and
  preserves C-index invariance under positive-slope monotonic recalibration.
- IPCW-based likelihood, Brier, AUROC, and survival DCA metrics assume independent
  (non-informative) censoring given the evaluated cohort; covariate-dependent censoring
  is not adjusted.
- Multi-site bootstrap intervals reflect patient-cluster sampling variability and are
  deterministic for a fixed seed; small sites remain visible with explicit sparse-event
  findings instead of being dropped.
- Existing binary classification DCA and classification site evaluation remain
  unchanged; all new dataclasses use `slots=True` and strict RFC-8259 `.to_dict()`
  serialization.
- `pyproject.toml` dependencies remain unchanged and no optional package is imported at
  module import time or during these evaluations.

## Alternatives Considered

- **Using external survival libraries (`scikit-survival`, `lifelines`):** Rejected
  because PyNumbra requires pure-NumPy core evaluation with zero new required
  dependencies and no optional imports on the evaluation path.
- **Unweighted Bernoulli recalibration ignoring censoring before the horizon:** Rejected
  because discarding censored rows biases horizon calibration; IPCW weights follow the
  existing Graf Brier conventions already used by `evaluate_survival`.
- **Row-level bootstrap ignoring repeated patients:** Rejected because multiple rows from
  one patient are correlated; patient-clustered resampling prevents underestimating
  confidence-interval width.
- **Reusing binary DCA by thresholding survival at the horizon:** Rejected because
  censored-before-horizon rows would be dropped or mislabeled; Kaplan-Meier net benefit
  retains right-censored follow-up under the independent-censoring assumption.
