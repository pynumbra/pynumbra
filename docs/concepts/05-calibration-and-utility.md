# 5. Calibration and Clinical Utility

PyNumbra is **imaging-optional**: clinical covariates, genomic and mutation panels, proteomic or circulating biomarker scores, and optional 3D imaging predictors all emit probabilities that clinicians use to decide who gets escalated, observed, or deferred. Ranking patients accurately (`AUROC`, `AUPRC`) does not guarantee that predicted probabilities reflect true absolute event risk or deliver positive net clinical benefit. This chapter builds intuition for why discrimination alone fails in clinical triage, walks through a three-site synthetic cohort comparing raw vs. leak-free recalibrated predictions, selective abstention, and Decision Curve Analysis (DCA), derives the exact formulas, and shows how PyNumbra enforces them.

---

## 1. Clinical Intuition

Imagine a clinical and circulating-biomarker risk model that achieves an `AUROC` around `0.76`–`0.85` at a new medical center. Before wiring its predicted probabilities into screening, referral, or treatment thresholds, four silent failures routinely escape ranking metrics:

1. **Discrimination ignores absolute risk magnitude.** `AUROC` and `AUPRC` depend strictly on *rank order* and remain completely unchanged under arbitrary monotone rescaling. A risk score developed in a high-prevalence referral center can keep the exact same ranking in a lower-prevalence community cohort while systematically doubling every predicted probability—pushing low-risk patients past biopsy, surveillance, or adjuvant-therapy thresholds unnecessarily.
2. **Overconfidence and mean prevalence drift are distinct failures.** A model can hit the right average event rate overall yet emit extreme probabilities pushed too close to `0` and `1` (overconfidence: calibration slope `< 1`), or preserve reasonable spread while missing the baseline event rate entirely (mean drift: observed-to-expected ratio far from `1`). Single-parameter temperature scaling cannot correct baseline prevalence drift, and intercept-only updating cannot fix extreme overconfidence.
3. **Pooled calibration hides site-level drift; test-set recalibration leaks.** Averaging across hospitals with opposing baseline-risk shifts can make pooled calibration appear acceptable while individual sites remain severely miscalibrated. Meanwhile, fitting a post-hoc recalibrator directly on final test-set labels leaks target prevalence and overstates post-recalibration reliability; recalibrators must be fit on a separate calibration/validation split and frozen before held-out evaluation.
4. **Accuracy-only selective abstention hides rule-out-only triage and uninformative uncertainty.** Letting a model abstain on uncertain cases can report near-100% retained accuracy simply by keeping easy low-risk negatives and deferring every single positive prediction (leaving PPV undefined—strictly rule-out triage). Conversely, noisy or poorly aligned uncertainty scores can defer cases no better than random selection, consuming human review capacity without reducing error.

Pairing discrimination with observed-to-expected ratios, calibration-in-the-large intercepts, logistic calibration slopes, leak-free recalibration, per-site calibration checks, PPV/NPV-aware selective abstention, and threshold-specific net benefit closes all four blind spots.

---

## 2. Concrete Synthetic Example

Consider a deterministic **imaging-optional** three-site synthetic oncology cohort (`seed = 2026`, `SITE_A`, `SITE_B`, `SITE_C`) combining clinical and circulating proteomic risk signals with **no imaging required**:

- **Splits:** calibration split `n = 450` (`150` cases per site) and independent held-out evaluation split `n = 450` (`150` cases per site; observed prevalence `30.2%`, `136 / 450` positives).
- **Data-generating risk:** a standardized biomarker/clinical score $x \sim \mathcal{N}(0, 1)$ generates true log-odds $-1.25 + 1.45x + \delta_{\text{site}}$, with site baseline shifts $\delta_A = -0.45$, $\delta_B = 0.00$, and $\delta_C = +0.45$.
- **Shifted raw source model:** trained in a higher-prevalence referral center with overconfident weights, predicting $\operatorname{logit}(\hat{p}_{\text{raw}}) = +0.40 + 2.60x$ (severe upward risk drift and slope attenuation).

### 2.1 Raw vs. Leak-Free Recalibrated Predictions & Decision Curve Utility

Three post-hoc recalibrators are fit **strictly on the `n = 450` calibration split** and applied frozen to the `n = 450` held-out test set:

- **Intercept-only:** `intercept = -2.4302`, `slope = 1.0000`
- **Temperature scaling:** `temperature = 3.7490` (effective `slope = 0.2667`, `intercept = 0.0000`)
- **Platt recalibration (slope + intercept):** `intercept = -1.5990`, `slope = 0.5187`

| Model Variant (Held-Out `n = 450`) | AUROC | O/E Ratio | CITL Intercept | Cal. Slope | Brier | ECE | NB @ `0.30` / `0.50` | Net Interv. Avoided / 100 @ `0.30` / `0.50` | Findings |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Raw source model** | `0.7639` | **`0.553`** | `-1.952` | **`0.448`** | `0.2614` | `0.2442` | `0.0994` / **`-0.0578`** | `+22.4` / `+33.8` *(worse than treat-none @ `0.50`)* | `calibration_mean_drift`, `calibration_slope_misaligned`, `negative_net_benefit_thresholds` |
| **Leak-free intercept-only** | `0.7639` | `1.208` | `+0.478` | **`0.448`** | `0.1897` | `0.1175` | `0.1060` / `+0.0444` | `+24.0` / `+44.0` *(trails treat-all @ `0.10`: `-12.0`)* | `calibration_slope_misaligned` |
| **Leak-free temperature scaling** | `0.7639` | **`0.581`** | `-1.013` | **`1.681`** | `0.2225` | `0.2192` | `0.0403` / **`-0.0578`** | `+8.7` / `+33.8` *(worse than treat-none @ `0.50`)* | `calibration_mean_drift`, `calibration_slope_misaligned`, `negative_net_benefit_thresholds` |
| **Leak-free Platt recalibration** | `0.7639` | **`1.189`** | `+0.310` | **`0.864`** | **`0.1758`** | **`0.0523`** | `0.0987` / **`+0.0422`** | **`+22.3` / `+43.8`** *(beats treat-all @ `0.10`–`0.50`)* | None |

Reference benchmarks on the same held-out test set: `AUPRC = 0.5779` (identical across all four variants), observed prevalence `0.3022`, and treat-all net benefit `NB_all = [0.2247, 0.1278, 0.0032, -0.3956]` at thresholds `[0.10, 0.20, 0.30, 0.50]`. Platt recalibration achieves `NB_model = [0.2306, 0.1622, 0.0987, 0.0422]`, avoiding `+5.3`, `+13.8`, `+22.3`, and `+43.8` unnecessary interventions per 100 patients compared with treating everyone.

Three lessons stand out immediately:

- `AUROC` (`0.7639`) and `AUPRC` (`0.5779`) are completely blind to every calibration failure—from severe over-prediction (`O/E = 0.553`) to extreme overconfidence (`slope = 0.448`).
- **Temperature scaling** softens logits without shifting the mean baseline odds, leaving `O/E = 0.581` and negative net benefit (`-0.0578`) at `p_t = 0.50`.
- **Platt recalibration** repairs both location and spread out of sample, cutting Brier score by `32.7%` (`0.2614 → 0.1758`), cutting ECE by `78.6%` (`0.2442 → 0.0523`), and eliminating all calibration and negative-net-benefit warnings.

### 2.2 Pooled vs. Per-Site Calibration Drift (`evaluate_site_classification`)

Even after pooled Platt recalibration clears all global warnings (`pooled_auroc = 0.7639`, `weighted_within_site_auroc = 0.7631`, `simpson_gap = -0.0009`), evaluating per site exposes residual local drift:

| Site | `n` | Positives (Prev.) | AUROC | O/E Ratio | CITL Intercept | Cal. Slope | Brier | ECE | Finding |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **`SITE_A`** | `150` | `37` (`0.247`) | `0.7503` | `0.962` | `-0.065` | `0.829` | `0.1602` | `0.0532` | — |
| **`SITE_B`** | `150` | `47` (`0.313`) | `0.7451` | `1.210` | `+0.350` | `0.823` | `0.1799` | `0.1030` | — |
| **`SITE_C`** | `150` | `52` (`0.347`) | `0.7938` | **`1.404`** | `+0.621` | `0.991` | `0.1872` | `0.1158` | `site_calibration_drift` |

Because `SITE_A` is well aligned while `SITE_C` has higher baseline risk (`O/E = 1.404`), pooled evaluation (`O/E = 1.189`) masks `SITE_C`'s under-prediction.

### 2.3 Selective Abstention: Informative, Rule-Out-Only, and Uninformative Regimes

Running `selective_classification_curve(..., threshold=0.30, coverages=(0.2, 0.4, 0.6, 0.8, 1.0))` on the held-out Platt-recalibrated predictions shows why retained/deferred PPV, NPV, and deferral alerts matter far more than accuracy alone:

| Regime | Coverage (`ret / def`) | Selective Error | PPV | NPV | Retained Pos. Rate | Deferred Pos. Rate | AURC / Findings |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Pooled, entropy uncertainty** | `0.2` (`90 / 360`) | `0.0444` | `1.000` | `0.955` | `0.067` | `0.361` | `AURC = 0.1748` |
| **Pooled, entropy uncertainty** | `0.6` (`270 / 180`) | `0.1630` | `0.818` | `0.838` | `0.189` | `0.472` | *(none)* |
| **Pooled, entropy uncertainty** | `0.8` (`360 / 90`) | `0.2528` | `0.492` | `0.801` | `0.250` | `0.511` | — |
| **Pooled, entropy uncertainty** | `1.0` (`450 / 0`) | `0.3000` | `0.503` | `0.801` | `0.302` | `None` | — |
| **`SITE_A` (`prev = 0.247`), entropy** | `0.2` (`30 / 120`) | **`0.0000`** | **`None`** | `1.000` | `0.000` | `0.308` | `AURC = 0.1628`; **`selective_abstention_rule_out_only`** (`info`) |
| **Pooled, shuffled random unc. (`seed = 1`)** | `0.2` (`90 / 360`) | **`0.3000`** | `0.444` | `0.810` | — | — | `AURC = 0.3023`; **`selective_abstention_uninformative`** (`warning`) |

On low-prevalence `SITE_A` at `20%` coverage, the headline error drops to `0.0000`, yet `PPV` and `sensitivity` are `None` because every retained case was predicted negative: triage operates strictly as a **rule-out** screen while deferring all positive predictions (`30.8%` observed positive rate among deferred cases). With shuffled random uncertainty (`seed = 1`), `cov = 0.2` error (`0.3000`) fails to improve on full coverage (`0.3000`), triggering `selective_abstention_uninformative`.

---

## 3. Mathematical & Physical Formulation

All binary calibration metrics, recalibrators, and decision curves operate on unitless predicted probabilities $p_i \in [0, 1]$ aligned with binary outcomes $y_i \in \{0, 1\}$ ($i = 1, \dots, N$).

### 3.1 Probability Clipping, Calibration Hierarchy, and Proper Scoring

Following the calibration hierarchy of Steyerberg et al. (2010), Van Calster et al. (2016, 2019), and TRIPOD+AI (Collins et al., 2024), probabilities are symmetrically clipped to $p_i' = \operatorname{clip}(p_i, \varepsilon, 1 - \varepsilon)$ (default $\varepsilon = 10^{-6}$) before computing log-odds:

$$\eta_i = \operatorname{logit}(p_i') = \ln\!\left(\frac{p_i'}{1 - p_i'}\right), \qquad \sigma(z) = \frac{1}{1 + e^{-z}}$$

- **Observed-to-Expected (O/E) ratio:** Measures mean calibration (ideal `1.0`; warning outside `[0.80, 1.25]`):

$$\text{O/E} = \frac{\bar{y}}{\max(\bar{p}, 10^{-12})}, \qquad \bar{y} = \frac{1}{N}\sum_{i=1}^N y_i, \qquad \bar{p} = \frac{1}{N}\sum_{i=1}^N p_i$$

- **Calibration-in-the-Large (CITL) intercept ($a$):** Fixes slope $b = 1$ and solves the score equation $\sum_{i=1}^N \sigma(a + \eta_i) = \sum_{i=1}^N y_i$ via damped Newton–Raphson with a bracketed bisection fallback on `[-30.0, 30.0]` (ideal `0.0`; `a < 0` indicates over-prediction, `a > 0` under-prediction).
- **Logistic calibration slope ($b$):** Fits $P(y_i = 1) = \sigma(a_{\text{2d}} + b\,\eta_i)$ via damped Newton–Raphson with a minimal slope penalty $\lambda = 10^{-8}$ guarding against quasi-complete separation (ideal `1.0`; `b < 1` indicates overconfident/extreme predictions, `b > 1` underconfident/compressed predictions; warning outside `[0.70, 1.30]`).
- **Brier score (Brier, 1950):** Strictly proper quadratic scoring rule combining calibration and refinement:

$$\text{BS} = \frac{1}{N}\sum_{i=1}^N (p_i - y_i)^2$$

- **Equal-width binned ECE and MCE:** Partition `[0, 1]` into $M$ equal-width bins $B_1, \dots, B_M$ (`[0, edge_1]` closed on the left; `(edge_m, edge_{m+1}]` for $m \ge 2$):

$$\text{ECE} = \sum_{m=1}^M \frac{|B_m|}{N}\,|\bar{y}_m - \bar{p}_m|, \qquad \text{MCE} = \max_{m : |B_m| > 0} |\bar{y}_m - \bar{p}_m|$$

For right-censored time-to-event horizons, PyNumbra replaces the logit link with the complementary log-log link $\eta = \ln(-\ln S(\tau))$ and inverse-probability-of-censoring weights (Chapter 06).

### 3.2 Post-Hoc Leak-Free Probability Recalibration

Given a separate calibration/validation split $\mathcal{I}_{\text{cal}}$ containing both classes, `fit_probability_recalibrator` estimates and freezes parameters applied out of sample to held-out logits $\eta$:

- **Intercept-only (`"intercept"`):** $\hat{p}_{\text{cal}} = \sigma(\hat{a} + \eta)$ with fixed slope `1.0` (corrects baseline prevalence drift only).
- **Platt scaling (`"platt"`, Platt, 2000):** $\hat{p}_{\text{cal}} = \sigma(\hat{a} + \hat{b}\,\eta)$ (corrects both mean drift and over-/under-confidence).
- **Temperature scaling (`"temperature"`, Guo et al., 2017):** $\hat{p}_{\text{cal}} = \sigma(\eta / \hat{T})$, optimizing $u = \ln(1/T)$ for strictly positive $\hat{T} > 0$ minimizing binary negative log-likelihood (corrects logit scale/confidence only; does not shift intercept).

Because all three transformations are strictly monotone for positive slope/temperature, they preserve rank ordering (`AUROC` and `AUPRC` remain invariant).

### 3.3 Predictive Uncertainty, Selective Abstention, and AURC

Following Geifman & El-Yaniv (2017), cases are sorted ascending by uncertainty $u_{(1)} \le \dots \le u_{(N)}$. When explicit `uncertainties` are omitted, `selective_classification_curve` defaults to binary Shannon predictive entropy in **nats**:

$$H(p_i) = -\bigl[p_i \ln p_i + (1 - p_i)\ln(1 - p_i)\bigr] \in [0, \ln 2]$$

For ensemble predictions, `ensemble_uncertainty` decomposes total entropy into aleatoric expected entropy and epistemic mutual information: $\text{MI} = H(\mathbb{E}_m[p^{(m)}]) - \mathbb{E}_m[H(p^{(m)})]$.

At each coverage operating point $c \in (0, 1]$, retaining the $k$ lowest-uncertainty cases (`round(c * N)` clamped to `[1, N]` in `selective_classification_curve`; `ceil(c * N)` in `risk_coverage_curve`) defines selective error $r(c) = (\text{FP}_k + \text{FN}_k)/k$, sensitivity, specificity, PPV, NPV, retained positive rate, and deferred positive rate. The **Area Under the Risk-Coverage curve (AURC)** summarizes selective risk by trapezoidal quadrature:

- `selective_classification_curve` normalizes the trapezoidal integral across the evaluated coverage grid by $(c_{\max} - c_{\min})$.
- `risk_coverage_curve` integrates the cumulative selective risk across the full $1/N, 2/N, \dots, 1$ grid.

### 3.4 Decision Curve Analysis (Net Benefit & Net Interventions Avoided)

Following Vickers & Elkin (2006), choosing a probability threshold $p_t \in (0, 1)$ encodes a clinical harm-to-benefit exchange rate equal to the threshold odds $w(p_t) = p_t / (1 - p_t)$ (treating one false positive carries harm equal to $w(p_t)$ times the benefit of treating one true positive):

$$\text{NB}_{\text{model}}(p_t) = \frac{\text{TP}(p_t)}{N} - \frac{\text{FP}(p_t)}{N}\,\frac{p_t}{1 - p_t}$$

$$\text{NB}_{\text{all}}(p_t) = \pi - (1 - \pi)\,\frac{p_t}{1 - p_t}, \qquad \text{NB}_{\text{none}}(p_t) = 0$$

$$\text{Net Interventions Avoided per 100}(p_t) = 100 \cdot \frac{\text{NB}_{\text{model}}(p_t) - \text{NB}_{\text{all}}(p_t)}{p_t / (1 - p_t)}$$

where $\pi = N_+ / N$ is the cohort prevalence. **Why calibration governs clinical utility:** an optimal decision rule under threshold odds $w(p_t)$ intervenes if and only if the *true* posterior probability exceeds $p_t$. When miscalibration shifts predicted probabilities away from true risk, thresholding $\hat{p} \ge p_t$ systematically over- or under-treats and can drive $\text{NB}_{\text{model}}(p_t) < 0$ (worse than treating no one) or below $\text{NB}_{\text{all}}(p_t)$ (worse than treating everyone).

### 3.5 Edge Cases, Serialization & Limitations

- **Single-class and constant-logit regimes:** Single-class cohorts produce `NaN` for CITL intercept and logistic slope (serialized as `null` in strict RFC-8259 JSON via `.to_dict()`) and `None` for AUROC/AUPRC (`single_class_cohort`). Constant-logit inputs return `NaN` slope with `converged=False` and default `temperature=1.0`.
- **Explicit calibration attestation:** `evaluate_classification` defaults to `probabilities_calibrated=False` and appends an `uncalibrated_scores` info finding unless callers explicitly attest that scores are calibrated probabilities.
- **Bin sensitivity of ECE/MCE:** Equal-width binned ECE and MCE depend on `n_bins` and become noisy when bins are sparsely populated. Always pair binned metrics with O/E, CITL, logistic slope, Brier score, and DCA.
- **No substitute for external validation:** Recalibration fitted on one target cohort cannot replace multi-site validation across differing clinical care patterns, assay cutoffs, or prevalence regimes.

### 3.6 Verified Primary References

1. Brier, G. W. (1950). Verification of Forecasts Expressed in Terms of Probability. *Monthly Weather Review*, 78(1), 1–3. <https://doi.org/10.1175/1520-0493(1950)078%3C0001:VOFEIT%3E2.0.CO;2>
2. Platt, J. C. (2000). Probabilistic Outputs for Support Vector Machines and Comparisons to Regularized Likelihood Methods. In A. J. Smola, P. L. Bartlett, B. Schölkopf, & D. Schuurmans (Eds.), *Advances in Large Margin Classifiers* (pp. 61–74). MIT Press.
3. Vickers, A. J., & Elkin, E. B. (2006). Decision Curve Analysis: A Novel Method for Evaluating Prediction Models. *Medical Decision Making*, 26(6), 565–574. <https://doi.org/10.1177/0272989X06295361>
4. Steyerberg, E. W., Vickers, A. J., Cook, N. R., Gerds, T., Gonen, M., Obuchowski, N., Pencina, M. J., & Kattan, M. W. (2010). Assessing the Performance of Prediction Models: A Framework for Traditional and Novel Measures. *Epidemiology*, 21(1), 128–138. <https://doi.org/10.1097/EDE.0b013e3181c30fb2>
5. Van Calster, B., Nieboer, D., Vergouwe, Y., De Cock, B., Pencina, M. J., & Steyerberg, E. W. (2016). A calibration hierarchy for risk models was defined: from utopia to empirical data. *Journal of Clinical Epidemiology*, 74, 167–176. <https://doi.org/10.1016/j.jclinepi.2015.12.005>
6. Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On Calibration of Modern Neural Networks. *Proceedings of the 34th International Conference on Machine Learning (ICML 2017)*, PMLR 70, 1321–1330. <https://proceedings.mlr.press/v70/guo17a.html>
7. Geifman, Y., & El-Yaniv, R. (2017). Selective Classification for Deep Neural Networks. *Advances in Neural Information Processing Systems 30 (NeurIPS 2017)*. <https://proceedings.neurips.cc/paper/2017/hash/093f65e080a295f8076b1c5722a46aa2-Abstract.html>
8. Van Calster, B., McLernon, D. J., van Smeden, M., Wynants, L., & Steyerberg, E. W. (2019). Calibration: the Achilles heel of predictive analytics. *BMC Medicine*, 17, Article 230. <https://doi.org/10.1186/s12916-019-1466-7>
9. Collins, G. S., Moons, K. G. M., Dhiman, P., Riley, R. D., Beam, A. L., Van Calster, B., ... & Logullo, P. (2024). TRIPOD+AI statement: updated guidance for reporting clinical prediction models that use regression or machine learning methods. *BMJ*, 385, e078378. <https://doi.org/10.1136/bmj-2023-078378>

---

## 4. How PyNumbra Enforces This

### 4.1 Verified Python API Example

```python
from pynumbra.analysis import (
    calibration_metrics,
    fit_probability_recalibrator,
    risk_coverage_curve,
    selective_classification_curve,
)
from pynumbra.evaluation import (
    decision_curve_analysis,
    evaluate_classification,
    evaluate_site_classification,
)

# 1. Fit recalibrator strictly on a separate calibration split, then freeze and apply
recalibrator = fit_probability_recalibrator(
    p_cal_raw,
    y_cal,
    method="platt",  # or "intercept", "temperature"
    eps=1e-6,
)
p_test_cal = recalibrator.transform(p_test_raw)

# 2. TRIPOD+AI calibration metrics & reliability bins (raw vs. recalibrated)
raw_cal = calibration_metrics(p_test_raw, y_test, n_bins=10, eps=1e-6)
post_cal = calibration_metrics(p_test_cal, y_test, n_bins=10, eps=1e-6)

# 3. Discrimination & operating-point metrics with explicit calibration attestation
clf = evaluate_classification(
    y_test,
    p_test_cal,
    threshold=0.30,
    probabilities_calibrated=True,
)

# 4. Multi-site discrimination, calibration drift, and Simpson-shift audit
site_report = evaluate_site_classification(
    y_test,
    p_test_cal,
    site_ids=site_test,
    probabilities_calibrated=True,
    min_site_samples=10,
    simpson_gap_threshold=0.05,
    n_bins=10,
    eps=1e-6,
)

# 5. Selective abstention with retained/deferred PPV, NPV, and deferral alerts
selective = selective_classification_curve(
    y_test,
    p_test_cal,
    uncertainties=None,  # defaults to binary Shannon predictive entropy
    threshold=0.30,
    coverages=(0.2, 0.4, 0.6, 0.8, 1.0),
)

# Optional generic risk-coverage curve over arbitrary error/uncertainty arrays
errors = ((p_test_cal >= 0.30).astype(int) != y_test).astype(float)
rc = risk_coverage_curve(uncertainties=1.0 - abs(2.0 * p_test_cal - 1.0), errors=errors)

# 6. Vickers & Elkin Decision Curve Analysis (Net Benefit & interventions avoided)
dca = decision_curve_analysis(
    y_test,
    p_test_cal,
    thresholds=[0.10, 0.20, 0.30, 0.50],
)
```

### 4.2 Exceptions and Structured `Finding` Diagnostics

| Mechanism | Symbol / Code | Severity / Type | Trigger |
| --- | --- | --- | --- |
| Exception | `InputError` | Fatal | Shape/length mismatches, non-binary labels, out-of-range `[0, 1]` probabilities, unsupported recalibration `method`, single-class calibration split in `fit_probability_recalibrator`, invalid `threshold` / `coverages` / `eps`, or `< 2` distinct sites in `evaluate_site_classification` |
| Exception | `ContractViolationError` | Fatal | Non-finite or out-of-range probabilities in `calibration_metrics`, non-positive/boolean `n_bins`, non-binary labels in `calibration_metrics`, boolean scores, invalid DCA `thresholds` outside `(0, 1)`, or invalid `coverages` in `risk_coverage_curve` |
| Finding | `calibration_mean_drift` | `warning` | Observed/Expected ratio falls outside `[0.80, 1.25]` in `calibration_metrics` |
| Finding | `calibration_slope_misaligned` | `warning` | Logistic calibration slope falls outside `[0.70, 1.30]` in `calibration_metrics` |
| Finding | `selective_abstention_rule_out_only` | `info` | Zero positive predictions retained (`PPV` is `None`) at one or more partial coverages `< 1.0` |
| Finding | `selective_abstention_uninformative` | `warning` | Lowest-coverage selective error did not improve over highest-coverage error (`>= err[-1] - 1e-6`) |
| Finding | `single_class_cohort` | `warning` | Only one reference class present in `evaluate_classification`; AUROC/AUPRC set to `None` |
| Finding | `uncalibrated_scores` | `info` | `evaluate_classification` called with `probabilities_calibrated=False` |
| Finding | `site_calibration_drift` | `warning` | Per-site O/E ratio falls outside `[0.80, 1.25]` in `evaluate_site_classification` |
| Finding | `pooled_site_simpson_shift` | `warning` | `weighted_within_site_auroc - pooled_auroc >= simpson_gap_threshold` (`0.05`) |
| Finding | `negative_net_benefit_thresholds` | `warning` | Model achieves negative Net Benefit (`< 0.0`) at one or more thresholds in `decision_curve_analysis` |

### 4.3 Studio Boundary & Companion Resources

In **PyNumbra Studio**, all calibration metrics, recalibration fits, ROC/PR curves, selective-abstention curves, and DCA net-benefit arrays are computed exclusively in Python and serialized as strict RFC-8259 JSON. When an imaging-optional CSV cohort supplies numeric scores outside `[0, 1]`, Studio explicitly skips binary DCA and emits `dca_skipped_scores_out_of_unit_interval` rather than silently rescaling uncalibrated scores.

- **Method Cards & ADRs:**
  - [Attribution, Controlled Interventions & Uncertainty](../methods/attribution-interventions-and-uncertainty.md)
  - [Multi-Omic Contracts, Classification, Survival & Modality Ablation](../methods/multiomics-classification-and-survival.md)
  - [ADR-0023](../adr/0023-multisite-splits-tripod-calibration-triage-and-serialization.md)
- **Interactive Curriculum Notebooks:**
  - {doc}`/_generated/notebooks/08_attribution_interventions_and_uncertainty`
  - {doc}`/_generated/notebooks/09_multiomics_classification_and_survival`
