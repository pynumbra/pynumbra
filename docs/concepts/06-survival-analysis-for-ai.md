# 6. Survival Analysis for AI

Time-to-event models across clinical covariates, genomic and transcriptomic signatures, proteomic biomarkers, and optional 3D imaging face challenges that ordinary binary classification cannot represent: right-censoring, variable follow-up durations, competing events, and site-specific baseline hazards. This chapter builds intuition for why naive binarization and uncalibrated survival scores fail, walks through a three-site leave-site-out synthetic cohort matching Notebook 14, derives the exact Kaplan–Meier, Aalen–Johansen, IPCW, complementary log-log (`cloglog`), and survival DCA equations, and shows how PyNumbra enforces them.

---

## 1. Clinical Intuition

Imagine evaluating a multi-center prognostic risk model predicting time to recurrence, progression, or mortality. Four silent failures routinely compromise survival evaluations when standard classification habits are carried over to time-to-event data:

1. **Naive horizon binarization corrupts censored patients.** Turning survival into "event by 1 year (`y = 1`) vs. event-free (`y = 0`)" creates an unresolvable error for patients lost to follow-up at 6 months. Dropping early-censored patients biases estimates toward whoever had longer follow-up or earlier events; labeling them event-free systematically underestimates true event risk and distorts both calibration and net clinical benefit.
2. **Competing events inflate naive `1 - KM` incidence estimates.** In oncology cohorts, intercurrent or non-target deaths prevent the target event from ever being observed. Treating competing events as ordinary right-censoring violates independent censoring and causes naive `1 - KM` estimates to overstate cumulative incidence—sometimes summing above `100%` across mutually exclusive causes.
3. **High C-index hides baseline-hazard shifts and repeated-patient correlation.** Just like binary `AUROC`, Harrell's C-index measures *rank ordering only*. A prognostic score transported to a new center can rank patients accurately while severely under- or over-predicting 1-year absolute event probability because baseline hazards and calibration slopes shift between sites. Likewise, row-level bootstrap confidence intervals treat multiple longitudinal biopsies or scans from the same patient as independent observations, producing artificially narrow intervals.
4. **Unobservable horizons fabricate false perfection if left unguarded.** If every patient at a newly onboarded center has follow-up shorter than the target evaluation horizon—or if censoring survival collapses to zero before the horizon—careless metric implementations report `0.0` error or degenerate O/E ratios instead of declaring the horizon unobservable.

Using censoring-aware estimators, competing-risk cumulative incidence, leak-free leave-site-out `cloglog` recalibration, patient-clustered bootstrap intervals, and survival-adapted Decision Curve Analysis keeps prognostic validation faithful to actual patient follow-up.

---

## 2. Concrete Synthetic Example

Follow the exact deterministic **imaging-optional** three-site Weibull survival cohort from Notebook 14 (`SEED = 2026`, `TAU = 1.0` year, Weibull shape `1.4`):

- **Cohort size & correlation:** `180` rows across `150` unique patients (`SITE_A`, `SITE_B`, `SITE_C`; `60` rows per site, where `10` patients per site contribute `2` longitudinal rows).
- **Observed events & follow-up:** `144` observed events (`80.0%`), Kaplan–Meier median survival `0.657` years, `14,685` comparable pairs, and `7.2%` censored before `TAU = 1.0` year.
- **Site baseline shifts:** true site log-hazard intercepts are `0.00` (`SITE_A`), `+0.25` (`SITE_B`), and `-0.20` (`SITE_C`), with shared slope `0.90`.
- **Shifted raw source model:** carries both baseline-hazard drift (`SOURCE_ALPHA = -0.85`) and slope attenuation (`SOURCE_BETA = 0.45`), severely under-predicting 1-year event probability.

### 2.1 Raw vs. Leak-Free Leave-Site-Out (`cloglog`) Recalibration

Using strict `leave_site_out_splits` (each held-out site is recalibrated strictly from the other two training sites via `fit_survival_recalibrator` and applied frozen via `apply_survival_recalibrator`):

- **`fold site_SITE_A`:** intercept-only `a = +0.127`; slope-intercept `a = +0.074`, `b = 0.767` (`l2 = 1e-8`)
- **`fold site_SITE_B`:** intercept-only `a = +0.272`; slope-intercept `a = +0.149`, `b = 0.616` (`l2 = 1e-8`)
- **`fold site_SITE_C`:** intercept-only `a = +0.348`; slope-intercept `a = +0.224`, `b = 0.736` (`l2 = 1e-8`)

| Model Variant (`TAU = 1.0` yr, `n = 180`) | Observed KM Risk | Mean Pred. Risk | O/E Ratio | CITL Diff | Cloglog Intercept | Cloglog Slope | IPCW Brier | Findings |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Raw source model** | `0.653` | `0.354` | **`1.847`** | `+0.299` | `+0.960` | **`1.563`** | `0.2846` | `survival_miscalibration_oe`, `survival_calibration_slope_extreme` |
| **LSO `cloglog` `"intercept"`** | `0.653` | `0.651` | `1.003` | `+0.002` | `+0.007` | **`0.676`** | `0.1925` | `survival_calibration_slope_extreme` |
| **LSO `cloglog` `"slope_intercept"`** | `0.653` | `0.648` | **`1.008`** | `+0.005` | `+0.018` | **`0.937`** | **`0.1903`** | None |

Out-of-sample `slope_intercept` recalibration cuts IPCW Brier score by **`33.1%`** (`0.2846 → 0.1903`), brings O/E from `1.847` to `1.008`, aligns the calibration slope to `0.937`, and clears every calibration warning. Within any single held-out site fold, positive-slope monotone recalibration leaves C-index strictly invariant; across pooled out-of-fold predictions, differing fold intercepts shift pooled `C-index` only slightly (`0.6827` on raw risk scores vs. `0.6779` on pooled fold-recalibrated event risks).

### 2.2 Multi-Site Survival & Patient-Clustered Bootstrap CIs (`evaluate_site_survival`)

Evaluating with `n_bootstrap = 200`, `seed = 2026`, and explicit `patient_ids` clustering:

| Scope / Site | `n` | Events (Rate) | Harrell C-index | 95% Bootstrap CI | IPCW AUROC (`τ = 1.0`) | IPCW Brier (`τ = 1.0`) | O/E (`τ = 1.0`) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Pooled (patient-clustered)** | `180` | `144` (`0.800`) | `0.6827` | **`0.6378 – 0.7287`** *(width `0.0909`)* | `0.7509` | `0.1903` | `1.008` |
| **`SITE_A`** | `60` | `48` (`0.800`) | `0.6487` | `0.5653 – 0.7330` | `0.6847` | `0.2004` | `1.159` |
| **`SITE_B`** | `60` | `51` (`0.850`) | `0.7149` | `0.6383 – 0.7826` | `0.8157` | `0.1725` | `0.977` |
| **`SITE_C`** | `60` | `45` (`0.750`) | `0.6893` | `0.6058 – 0.7668` | `0.7381` | `0.2007` | `0.910` |

Weighted within-site C-index is `0.6843` (`simpson_gap = +0.0016`, `event_rate_spread = 0.100`). Omitting `patient_ids` treats repeated longitudinal rows as independent and narrows the pooled 95% CI to `0.6430 – 0.7192` (width `0.0762`, ~`16%` artificially narrower).

### 2.3 Survival DCA, Unobservable Horizons, and Competing Risks

1. **Vickers Survival DCA (`horizon_time = 1.0`, thresholds `[0.20, 0.40, 0.60, 0.80]`):**

| Strategy | `NB @ 0.20` | `NB @ 0.40` | `NB @ 0.60` | `NB @ 0.80` | Net Interv. Avoided / 100 |
| --- | --- | --- | --- | --- | --- |
| **Treat-all** | `0.5662` | `0.4217` | `0.1325` | `-0.7350` | `0.0` (reference) |
| **Raw source model** | `0.5710` | **`0.2556`** | **`0.0389`** | `0.0222` | `+1.9 /` **`-24.9 / -6.2`** `/ +18.9` |
| **LSO recalibrated (`slope_intercept`)** | `0.5654` | `0.4166` | **`0.2839`** | **`0.1167`** | `-0.3 / -0.8 /` **`+10.1 / +21.3`** |

The uncalibrated raw model's severe under-prediction causes negative interventions avoided (`-24.9` and `-6.2` per 100 patients) relative to treat-all at mid-range thresholds (`0.40`–`0.60`). Across the full default `0.05`–`0.95` grid, the LSO recalibrated model delivers positive net benefit throughout `(0.05, 0.95)` while conservatively emitting `subgroup_insufficient_horizon_followup` at the extreme `0.95` threshold where all screen-positive cases experienced early events before `TAU = 1.0` (matching Notebook 14).

2. **Unobservable horizon under complete early censoring:** When all `6` subjects are right-censored at `[0.4, 0.7, 0.9, 1.1, 1.3, 1.5]` and evaluated at `horizon_time = 2.0`, PyNumbra refuses to emit `0.0` error:
   - `evaluate_horizon_survival_calibration` returns `oe_ratio = None`, `ipcw_brier_score = None`, `calibration_slope = None`, and `high_censoring_before_horizon`.
   - `evaluate_survival` returns `c_index = None`, `ipcw_brier_by_horizon = {2.0: None}`, `no_comparable_pairs`, and `ipcw_horizon_beyond_support`.
3. **Competing risks contrast:** On a compact `10`-subject cohort (`4` target events, `4` competing events, `2` censored; `times = [0.4, 0.6, 0.8, 1.0, 1.2, 1.5, 1.8, 2.0, 2.4, 2.8]`), the exact Aalen–Johansen cumulative incidence function reaches **`0.4333`** (`0.2000` at `t = 1.0`, `0.3000` at `t = 2.0`, `0.4333` at `t = 2.5`), whereas naive `1 - KM` inflates end-of-followup risk to **`0.6850`** (`+0.2517` upward bias), triggering `naive_km_competing_risk_upward_bias`.

---

## 3. Mathematical & Physical Formulation

Let follow-up times $T_i \ge 0$ (in consistent explicit units such as `"months"`, `"days"`, or `"years"`), event indicators $E_i \in \{0, 1\}$ (`1` = observed event, `0` = right-censored), continuous risk scores $r_i \in \mathbb{R}$ (higher = higher hazard), and optional horizon survival predictions $\hat{S}_i(\tau) \in [0, 1]$ at positive horizon $\tau > 0$ be aligned across $i = 1, \dots, N$.

### 3.1 Kaplan–Meier Estimator, Greenwood Variance, and Competing Risks

Following Kaplan & Meier (1958), PyNumbra uses standard **events-before-censoring** tie handling: subjects censored at time $t_k$ remain in the risk set $n_k = \sum_i \mathbb{I}(T_i \ge t_k)$ for events occurring at $t_k$. With $d_k = \sum_i \mathbb{I}(T_i = t_k \land E_i = 1)$:

$$\hat{S}_{\text{KM}}(t) = \prod_{t_k \le t} \left(1 - \frac{d_k}{n_k}\right), \qquad \widehat{\operatorname{Var}}\!\bigl(\hat{S}_{\text{KM}}(t)\bigr) = \hat{S}_{\text{KM}}(t)^2 \sum_{t_k \le t} \frac{d_k}{n_k(n_k - d_k)}$$

Pointwise Wald confidence bounds are clamped to `[0, 1]`; when $d_k = n_k$ ($\hat{S}_{\text{KM}}(t_k) = 0$), the zero-denominator term is skipped so bounds collapse cleanly to `[0.0, 0.0]` without `NaN` or `Inf`. Exact reduced rational tracking determines `median_survival` as the earliest $t$ with $\hat{S}_{\text{KM}}(t) \le 1/2$.

Under competing risks with target event type $e^*$ and competing events $E_i > 0, E_i \ne e^*$, the exact Aalen–Johansen cumulative incidence function (Aalen & Johansen, 1978) weights target hazards by the overall event-free survival immediately prior to $t_k$:

$$\widehat{\text{CIF}}_{e^*}(t) = \sum_{t_k \le t} \hat{S}_{\text{overall}}(t_k^-)\,\frac{d_{k,e^*}}{n_k}, \qquad \hat{S}_{\text{overall}}(t_k) = \hat{S}_{\text{overall}}(t_k^-)\left(1 - \frac{d_{k,\text{all}}}{n_k}\right)$$

By contrast, naive $1 - \prod_{t_k \le t}(1 - d_{k,e^*}/n_k)$ ignores competing event depletion and systematically overstates cumulative incidence.

### 3.2 Tie-Aware Harrell's C-Index

Following Harrell et al. (1982), comparable pairs $\mathcal{P}$ satisfy either $(T_i < T_j \land E_i = 1)$ or $(T_i = T_j \land E_i = 1 \land E_j = 0)$; pairs with simultaneous observed events ($T_i = T_j$ and both observed) are excluded as non-comparable:

$$\hat{C} = \frac{\sum_{(i, j) \in \mathcal{P}} \left[\mathbb{I}(r_i > r_j) + \tfrac{1}{2}\mathbb{I}(r_i = r_j)\right]}{|\mathcal{P}|}$$

Implemented in chunked pure-NumPy blocks (`compute_harrell_c_index`); returns `(0, None)` when $|\mathcal{P}| = 0$.

### 3.3 IPCW Brier Score and IPCW Time-Dependent AUROC

Let $\hat{G}(t) = \hat{P}(C > t)$ be the Kaplan–Meier censoring survival distribution estimated on censoring indicators $1 - E_i$. At horizon $\tau > 0$:

- Observed events at or before horizon ($T_i \le \tau \land E_i = 1$) carry **left-continuous** inverse weight $1 / \hat{G}(T_i^-)$ evaluated strictly prior to $T_i$.
- Known event-free survivors beyond horizon ($T_i > \tau$) carry **right-continuous** inverse weight $1 / \hat{G}(\tau)$ evaluated at $\tau$.
- Subjects censored at $T_i \le \tau$ have unknown horizon status and receive weight `0`.

The Graf et al. (1999) IPCW Brier score and Uno et al. (2007) cumulative/dynamic IPCW time-dependent AUROC are:

$$\widehat{\text{BS}}_{\text{IPCW}}(\tau) = \frac{1}{N} \sum_{i=1}^N \left[\frac{\mathbb{I}(T_i \le \tau \land E_i = 1)}{\hat{G}(T_i^-)}(0 - \hat{S}_i(\tau))^2 + \frac{\mathbb{I}(T_i > \tau)}{\hat{G}(\tau)}(1 - \hat{S}_i(\tau))^2\right]$$

$$\widehat{\text{AUC}}_{\text{IPCW}}(\tau) = \frac{\sum_{i: T_i \le \tau,\,E_i=1} \sum_{j: T_j > \tau} \frac{1}{\hat{G}(T_i^-)}\frac{1}{\hat{G}(\tau)}\left[\mathbb{I}(r_i > r_j) + \tfrac{1}{2}\mathbb{I}(r_i = r_j)\right]}{\left(\sum_{i: T_i \le \tau,\,E_i=1} \frac{1}{\hat{G}(T_i^-)}\right)\left(\sum_{j: T_j > \tau} \frac{1}{\hat{G}(\tau)}\right)}$$

If zero known horizon outcomes exist or any required censoring weight encounters $\hat{G} \le 10^{-12}$, IPCW Brier, IPCW AUROC, and horizon O/E return `None` (`null` in JSON) instead of fabricating `0.0`.

### 3.4 Complementary Log-Log (`cloglog`) External Recalibration & Horizon Calibration

Following Royston & Altman (2013) and McLernon et al. (2023), a proportional-hazards survival model at horizon $\tau$ links the linear predictor $\eta(x)$ to survival probability via the complementary log-log link:

$$S(\tau \mid x) = \exp\!\bigl(-\exp(\alpha + \beta\,\eta(x))\bigr), \qquad P(T \le \tau \mid x) = 1 - S(\tau \mid x)$$

where $\eta(x)$ is either the continuous `risk_scores` or $\ln(-\ln(\operatorname{clip}(S_{\text{raw}}(\tau \mid x), \varepsilon, 1 - \varepsilon)))$ when `predicted_survival` is supplied. PyNumbra records this mode as `input_source` and rejects mismatches at application time (`ContractViolationError`).

- **`method="intercept"`:** Fixes $\beta = 1.0$ and solves for baseline log-cumulative-hazard offset $\alpha$ by damped Newton/bisection so mean predicted event risk equals Kaplan–Meier observed event risk: $\frac{1}{N}\sum_i (1 - \exp(-\exp(\alpha + \eta_i))) = 1 - \hat{S}_{\text{KM}}(\tau)$.
- **`method="slope_intercept"`:** Maximizes the normalized IPCW-weighted Bernoulli `cloglog` log-likelihood over known horizon outcomes $\mathcal{K} = \{i : (T_i \le \tau \land E_i = 1) \lor (T_i > \tau)\}$ with targets $y_i = \mathbb{I}(T_i \le \tau \land E_i = 1)$ and normalized weights $\tilde{w}_i = w_i / \bar{w}$:

$$\ell(\alpha, \beta) = \sum_{i \in \mathcal{K}} \tilde{w}_i \left[y_i \ln\!\bigl(1 - e^{-\exp(\alpha + \beta\eta_i)}\bigr) - (1 - y_i)\exp(\alpha + \beta\eta_i)\right] - \tfrac{1}{2}\lambda\beta^2$$

via damped Newton–Raphson with small L2-penalty fallback $\lambda \in \{10^{-8}, 10^{-4}, 10^{-2}\}$. Fitting requires at least one observed event $\le \tau$, at least one survivor $> \tau$, $0 < 1 - \hat{S}_{\text{KM}}(\tau) < 1$, non-constant $\eta$, and finite positive slope $\beta > 0$.

`evaluate_horizon_survival_calibration` summarizes observed KM event risk $\hat{p}_{\text{KM}}(\tau) = 1 - \hat{S}_{\text{KM}}(\tau)$, mean predicted event risk $\bar{p}_{\text{pred}}$, $\text{O/E} = \hat{p}_{\text{KM}}(\tau) / \bar{p}_{\text{pred}}$, calibration-in-the-large difference $\hat{p}_{\text{KM}}(\tau) - \bar{p}_{\text{pred}}$, `cloglog` intercept, IPCW `cloglog` slope, Graf IPCW Brier score, and quantile risk bins comparing mean predicted vs. within-bin KM observed event probability.

### 3.5 Survival Decision Curve Analysis

Following Vickers et al. (2008), let $\hat{p}_i = 1 - \hat{S}_i(\tau)$ denote predicted event risk at horizon $\tau$, $\mathcal{A}(p_t) = \{i : \hat{p}_i \ge p_t\}$ the screen-positive group at threshold $p_t \in (0, 1)$, $P(\hat{p} \ge p_t) = |\mathcal{A}(p_t)| / N$, and $\hat{S}_+ = \hat{S}_{\text{KM}}(\tau \mid i \in \mathcal{A}(p_t))$:

$$\text{NB}_{\text{model}}(p_t) = P(\hat{p} \ge p_t)\left[(1 - \hat{S}_+) - \hat{S}_+\,\frac{p_t}{1 - p_t}\right]$$

$$\text{NB}_{\text{all}}(p_t) = \bigl(1 - \hat{S}_{\text{KM}}(\tau)\bigr) - \hat{S}_{\text{KM}}(\tau)\,\frac{p_t}{1 - p_t}, \qquad \text{NB}_{\text{none}}(p_t) = 0$$

$$\text{Net Interventions Avoided per 100}(p_t) = 100 \cdot \frac{\text{NB}_{\text{model}}(p_t) - \text{NB}_{\text{all}}(p_t)}{p_t / (1 - p_t)}$$

When zero observations are censored before $\tau$, survival DCA reduces identically to binary DCA (Chapter 05).

### 3.6 Edge Cases, Assumptions & Limitations

- **Independent censoring assumption:** Graf IPCW Brier, IPCW AUROC, IPCW `cloglog` likelihood, and Kaplan–Meier survival DCA assume non-informative (independent) marginal censoring; covariate-dependent censoring is not adjusted.
- **Horizon-specific recalibration:** `SurvivalRecalibrator` models the `cloglog` proportional-hazards link at one stated `horizon_time` rather than estimating full time-varying baseline hazards across all $t$.
- **Repeated-patient bootstrap:** `evaluate_site_survival` resamples entire `patient_ids` clusters with deterministic per-site seeds (`seed + 1000 * (site_index + 1)`). When `patient_ids` is omitted, each row is treated as its own independent cluster. Sparse sites remain visible and emit `sparse_event_site` instead of being silently dropped.
- **Strict predictor-scale safety:** `apply_survival_recalibrator` never reads target times, events, or labels, clips outputs strictly into `(0, 1)`, and enforces exact `input_source` parity with fit time.

### 3.7 Verified Primary References

1. Kaplan, E. L., & Meier, P. (1958). Nonparametric Estimation from Incomplete Observations. *Journal of the American Statistical Association*, 53(282), 457–481. <https://doi.org/10.1080/01621459.1958.10501452>
2. Aalen, O. O., & Johansen, S. (1978). An Empirical Transition Matrix for Non-Homogeneous Markov Chains Based on Censored Observations. *Scandinavian Journal of Statistics*, 5(3), 141–150. <https://www.jstor.org/stable/4615704>
3. Harrell, F. E., Califf, R. M., Pryor, D. B., Lee, K. L., & Rosati, R. A. (1982). Evaluating the Yield of Medical Tests. *JAMA*, 247(18), 2543–2546. <https://doi.org/10.1001/jama.1982.03320430047030>
4. Graf, E., Schmoor, C., Sauerbrei, W., & Schumacher, M. (1999). Assessment and comparison of prognostic classification schemes for survival data. *Statistics in Medicine*, 18(17–18), 2529–2545. <https://doi.org/10.1002/(SICI)1097-0258(19990915/30)18:17/18%3C2529::AID-SIM274%3E3.0.CO;2-5>
5. Uno, H., Cai, T., Tian, L., & Wei, L. J. (2007). Evaluating Prediction Rules for *t*-Year Survivors With Censored Regression Models. *Journal of the American Statistical Association*, 102(478), 527–537. <https://doi.org/10.1198/016214507000000149>
6. Vickers, A. J., Cronin, A. M., Elkin, E. B., & Gonen, M. (2008). Extensions to decision curve analysis, a novel method for evaluating diagnostic tests, prediction models and molecular markers. *BMC Medical Informatics and Decision Making*, 8, Article 53. <https://doi.org/10.1186/1472-6947-8-53>
7. Royston, P., & Altman, D. G. (2013). External validation of a Cox prognostic model: principles and methods. *BMC Medical Research Methodology*, 13, Article 33. <https://doi.org/10.1186/1471-2288-13-33>
8. McLernon, D. J., Giardiello, D., Van Calster, B., Wynants, L., van Geloven, N., van Smeden, M., ... & Steyerberg, E. W. (2023). Assessing Performance and Clinical Usefulness in Prediction Models With Survival Outcomes: Practical Guidance for Cox Proportional Hazards Models. *Annals of Internal Medicine*, 176(1), 105–114. <https://doi.org/10.7326/M22-0844>

---

## 4. How PyNumbra Enforces This

### 4.1 Verified Python API Example

```python
import numpy as np

from pynumbra.core import CaseRecord, leave_site_out_splits
from pynumbra.evaluation import (
    apply_survival_recalibrator,
    compute_kaplan_meier,
    evaluate_competing_risks,
    evaluate_horizon_survival_calibration,
    evaluate_site_survival,
    evaluate_survival,
    fit_survival_recalibrator,
    survival_decision_curve_analysis,
)
from pynumbra.evaluation.survival import compute_harrell_c_index

# 1. Zero-leakage leave-site-out survival recalibration (fit on train sites only)
records = [
    CaseRecord(case_id=cid, patient_id=pid, site_id=sid)
    for cid, pid, sid in zip(case_ids, patient_ids, site_ids, strict=True)
]
plan = leave_site_out_splits(records)
case_to_idx = {cid: idx for idx, cid in enumerate(case_ids)}
cal_surv = np.full(times.shape, np.nan, dtype=np.float64)

for fold in plan.folds:
    tr = np.asarray([case_to_idx[rec.case_id] for rec in fold.train], dtype=np.int64)
    te = np.asarray([case_to_idx[rec.case_id] for rec in fold.test], dtype=np.int64)
    recal = fit_survival_recalibrator(
        times[tr],
        events[tr],
        risks[tr],
        horizon_time=1.0,
        method="slope_intercept",  # or "intercept"
        clip_eps=1e-6,
    )
    cal_surv[te] = apply_survival_recalibrator(recal, risks[te])

# 2. Horizon survival calibration, Harrell's C-index, KM curve & IPCW Brier
horizon_cal = evaluate_horizon_survival_calibration(
    times, events, cal_surv, horizon_time=1.0, n_bins=5
)
n_comparable, c_index = compute_harrell_c_index(times, events, risks)
surv_metrics = evaluate_survival(
    times, events, risks, survival_probs_by_horizon={1.0: cal_surv}
)
km = compute_kaplan_meier(times, events, time_unit="years", ci_level=0.95)

# 3. Competing risks (Aalen-Johansen CIF vs. naive 1 - KM)
cr = evaluate_competing_risks(
    event_times,
    event_types,  # 0=censored, 1=target event, >=2=competing event
    target_event=1,
    horizons=[1.0, 2.0, 2.5],
)

# 4. Multi-site survival evaluation with deterministic patient-clustered bootstrap CIs
site_report = evaluate_site_survival(
    times,
    events,
    risks,
    site_ids,
    patient_ids=patient_ids,
    predicted_survival=cal_surv,
    horizon_time=1.0,
    n_bootstrap=200,
    ci_level=0.95,
    seed=2026,
)

# 5. Vickers survival Decision Curve Analysis (event risk = 1 - predicted survival)
dca = survival_decision_curve_analysis(
    times,
    events,
    1.0 - cal_surv,
    horizon_time=1.0,
    thresholds=[0.20, 0.40, 0.60, 0.80],
)
```

### 4.2 Exceptions and Structured `Finding` Diagnostics

| Mechanism | Symbol / Code | Severity / Type | Trigger |
| --- | --- | --- | --- |
| Exception | `InputError` | Fatal | Negative/non-finite times, non-binary events, out-of-range `[0, 1]` probabilities, insufficient horizon events/survivors or constant `risk_scores` in `fit_survival_recalibrator`, zero censoring survival $\hat{G}$ during IPCW weighting, `< 2` distinct sites in `evaluate_site_survival`, or mismatched `horizon_time` / `predicted_survival` |
| Exception | `ContractViolationError` | Fatal | Non-positive/non-finite `horizon_time`, boolean or string arrays, invalid `ci_level` / `n_bootstrap` / `seed`, mismatched `input_source` in `apply_survival_recalibrator`, cross-site patient leakage in `leave_site_out_splits`, or invalid DCA `thresholds` |
| Exception | `MissingMetadataError` | Fatal | One or more `CaseRecord` entries missing required `site_id` in `leave_site_out_splits` |
| Finding | `km_all_censored` | `warning` | Zero observed events in `compute_kaplan_meier`; survival remains `1.0` and median is `None` |
| Finding | `no_comparable_pairs` | `warning` | Zero comparable pairs in `evaluate_survival`; Harrell's C-index is `None` |
| Finding | `ipcw_horizon_beyond_support` | `warning` | Censoring survival hit zero or zero known outcomes occurred at a horizon; IPCW Brier is `None` |
| Finding | `naive_km_competing_risk_upward_bias` | `info` | Naive `1 - KM` exceeds exact Aalen–Johansen CIF due to competing events |
| Finding | `survival_miscalibration_oe` | `warning` | Horizon O/E event-risk ratio falls outside `[0.80, 1.25]` |
| Finding | `survival_calibration_slope_extreme` | `warning` | Horizon IPCW `cloglog` calibration slope falls outside `[0.70, 1.30]` |
| Finding | `high_censoring_before_horizon` | `warning` | More than `25%` of subjects are censored prior to `horizon_time` |
| Finding | `sparse_event_site` | `warning` | Site observed events fall below `min_site_events` (default `5`) |
| Finding | `site_event_rate_heterogeneity` | `warning` | Cross-site crude event-rate spread meets or exceeds `event_rate_spread_threshold` (`0.15`) |
| Finding | `pooled_site_simpson_shift` | `warning` | `weighted_within_site_c_index - pooled_c_index >= simpson_gap_threshold` (`0.05`) |
| Finding | `site_insufficient_horizon_followup` | `warning` | Site maximum follow-up is below `horizon_time` (no at-risk support at horizon) |
| Finding | `subgroup_insufficient_horizon_followup` | `warning` | Screen-positive subgroup maximum follow-up is below `horizon_time` at one or more DCA thresholds |
| Finding | `model_fails_to_beat_treat_none` | `warning` | Model net benefit is not positive at any evaluated threshold in `survival_decision_curve_analysis` |
| Finding | `model_fails_to_beat_treat_all` | `warning` | Model net benefit does not exceed treat-all at any evaluated threshold |

### 4.3 Studio Boundary & Companion Resources

In **PyNumbra Studio**, imaging-optional CSV and cBioPortal cohorts compute `site_survival`, out-of-sample `survival_recalibration` (`evaluation_mode="leave_site_out_oof"` via `leave_site_out_splits`), and `survival_dca` exclusively in Python on full-row data (with `cases={}` and zero fabricated images). When prerequisites or fold fits are absent, Studio sets the affected payload to `None` and records an explicit skip `Finding` rather than approximating or fabricating survival metrics in JavaScript.

- **Method Cards & ADRs:**
  - [Multi-Omic Contracts, Classification, Survival & Modality Ablation](../methods/multiomics-classification-and-survival.md)
  - [ADR-0023](../adr/0023-multisite-splits-tripod-calibration-triage-and-serialization.md)
  - [ADR-0027](../adr/0027-survival-external-recalibration-multisite-and-dca.md)
- **Interactive Curriculum Notebooks:**
  - {doc}`/_generated/notebooks/09_multiomics_classification_and_survival`
  - {doc}`/_generated/notebooks/14_multi_instance_cohort_and_survival_audit`
