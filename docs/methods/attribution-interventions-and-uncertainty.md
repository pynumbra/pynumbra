# Scientific Method Card: Attribution, Controlled Interventions, and Uncertainty

## 1. Purpose & Scope

Provide capability-negotiated attribution (`integrated_gradients`), black-box and white-box controlled perturbations (`run_occlusion_intervention`), predictive uncertainty decomposition (`ensemble_uncertainty`), binary calibration (`calibration_metrics`), and selective risk–coverage (`risk_coverage_curve`) tied to explicit `TargetSpec` and `RunManifest` records.

## 2. Algorithm & Equations

### Integrated Gradients (`integrated_gradients`)

Requires `ModelCapability.GRADIENTS`. Integrates input gradients along the straight line from baseline $x_0$ (default zeros) to $x$ using trapezoidal Riemann quadrature over $M$ steps ($\alpha_k = k / M, k=0\dots M$):

$$\text{IG}_i(x; x_0) = (x_i - x_{0,i}) \left[\frac{1}{M}\left(\frac{1}{2}g(x_0)_i + \sum_{k=1}^{M-1} g(x_0 + \alpha_k (x - x_0))_i + \frac{1}{2}g(x)_i\right)\right]$$

where $g(\cdot) = \nabla_x S(\cdot)$ for explicit scalar target $S$. Completeness residual $\Delta_{\text{conv}} = \left|\sum_i \text{IG}_i - (S(x) - S(x_0))\right|$ is checked against `convergence_warn_tol`.

### Controlled Occlusion (`run_occlusion_intervention`)

Requires `ModelCapability.PREDICT` (plus `LOGITS`/`PROBABILITIES` if targeted). Measures $\Delta_{\text{occ}} = S(x_{\text{occ}}) - S(x)$ when masking `occlusion_mask` to `fill_value`, and optionally compares against $K$ equal-cardinality random spatial masks (`matched_random_controls`) preferring disjoint background locations when available.

### Uncertainty & Calibration

- **Shannon Entropy:** $H(p) = -\sum_c p_c \ln p_c$ (or binary $-p\ln p - (1-p)\ln(1-p)$) in **nats**.
- **BALD Epistemic Decomposition:** $\text{MI} = H(\mathbb{E}_m[p^{(m)}]) - \mathbb{E}_m[H(p^{(m)})] \ge 0$.
- **Calibration:** $\text{Brier} = \frac{1}{N}\sum_i (p_i - y_i)^2$, equal-width `n_bins` Expected Calibration Error ($\text{ECE}$) and Max Calibration Error ($\text{MCE}$).

## 3. Parameters & Safeguards

- `integrated_gradients`: fails before allocation on prediction-only adapters (`CapabilityError`); emits `Finding(code="ig_convergence_delta_high")` if completeness residual exceeds `convergence_warn_tol`.
- `run_occlusion_intervention`: explicitly warns in `assumptions` that constant-fill masking can produce out-of-distribution inputs and must be compared against matched random controls.

## 4. Known Limitations

- Attributions and perturbations satisfy numerical sensitivity definitions, **not** clinical causal validity. Always verify models against parameter-randomization sanity checks (Adebayo et al., 2018) and domain-specific clinical controls (Arun et al., 2021).
- Uncertainty is not identical to error; evaluate risk–coverage tradeoffs and calibration on held-out patient-grouped data before relying on uncertainty scores.

## 5. Validation Evidence & References

- `tests/scientific/test_analysis_plugins.py`: closed-form analytic attribution completeness (`< 1e-5`), Adebayo parameter-randomization sanity check, black-box occlusion reproducibility with matched random controls, and exact uncertainty/calibration/AURC identities.
- References:
  - Sundararajan M, Taly A, Yan Q. *Axiomatic Attribution for Deep Networks.* ICML 2017.
  - Adebayo J et al. *Sanity Checks for Saliency Maps.* NeurIPS 2018.
  - Arun N et al. *Assessing the Trustworthiness of Saliency Maps for Localizing Abnormalities in Medical Imaging.* Radiology: Artificial Intelligence 2021;3(6):e200267.
  - Gal Y, Ghahramani Z. *Dropout as a Bayesian Approximation.* ICML 2016 (mutual information / predictive entropy decomposition).
