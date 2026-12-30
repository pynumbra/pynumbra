# Scientific Method Card: Attribution, Controlled Interventions, and Uncertainty

## 1. Purpose & Scope

Provide capability-negotiated attribution (`integrated_gradients`), attribution sanity gates (`compare_attribution_randomization`, `evaluate_deletion_faithfulness`) and ROI attribution localization (`summarize_attribution_by_roi`), black-box and white-box controlled perturbations (`run_occlusion_intervention`), spacing-aware contour/input perturbation QA (`perturb_mask_mm`, `evaluate_perturbation_stability`, `summarize_feature_perturbation_stability`), predictive uncertainty decomposition (`ensemble_uncertainty`), TRIPOD+AI binary calibration (`calibration_metrics`), held-out probability recalibration (`fit_probability_recalibrator`), selective classification/abstention (`selective_classification_curve`), and selective risk–coverage (`risk_coverage_curve`) tied to explicit `TargetSpec` and `RunManifest` records.

## 2. Algorithm & Equations

### Integrated Gradients (`integrated_gradients`)

Requires `ModelCapability.GRADIENTS`. Integrates input gradients along the straight line from baseline $x_0$ (default zeros) to $x$ using trapezoidal Riemann quadrature over $M$ steps ($\alpha_k = k / M, k=0\dots M$):

$$\text{IG}_i(x; x_0) = (x_i - x_{0,i}) \left[\frac{1}{M}\left(\frac{1}{2}g(x_0)_i + \sum_{k=1}^{M-1} g(x_0 + \alpha_k (x - x_0))_i + \frac{1}{2}g(x)_i\right)\right]$$

where $g(\cdot) = \nabla_x S(\cdot)$ for explicit scalar target $S$. Completeness residual $\Delta_{\text{conv}} = \left|\sum_i \text{IG}_i - (S(x) - S(x_0))\right|$ is checked against `convergence_warn_tol`. Both `integrated_gradients` and `IntegratedGradientsPlugin.run` accept single-volume `SpatialImage` / `ndarray` inputs as well as aligned multi-channel `Sequence[SpatialImage]` / `Mapping[str, SpatialImage]` collections, reconstructing per-channel `SpatialImage` inputs at each quadrature step.

### Controlled Occlusion (`run_occlusion_intervention`)

Requires `ModelCapability.PREDICT` (plus `LOGITS`/`PROBABILITIES` if targeted). Measures $\Delta_{\text{occ}} = S(x_{\text{occ}}) - S(x)$ when masking `occlusion_mask` (matching either trailing 3D spatial shape or full input shape) to `fill_value`, and optionally compares against $K$ equal-cardinality random spatial masks (`matched_random_controls`) preferring disjoint background locations when available. `run_occlusion_intervention` and `OcclusionInterventionPlugin.run` accept aligned multi-channel `Sequence[SpatialImage]` / `Mapping[str, SpatialImage]` collections (reconstructing per-channel `SpatialImage` inputs for downstream adapters) and scalar or per-channel `fill_value: float | Sequence[float]` matching the input channel count.

### Attribution Sanity Gates & ROI Localization (`compare_attribution_randomization`, `evaluate_deletion_faithfulness`, `summarize_attribution_by_roi`)

- `compare_attribution_randomization` compares trained vs. weight-randomized attributions with Spearman rank correlation for both signed attribution (`signed_spearman_rho`) and unsigned magnitude (`unsigned_spearman_rho`). It passes signed randomization when `|signed_spearman_rho| <= signed_pass_threshold=0.30` and flags the zero-baseline `|x|` contrast artifact (`unsigned_magnitude_input_artifact`) when the unsigned correlation stays `>= unsigned_artifact_threshold=0.60` despite a passing signed check, or when `unsigned_vs_input_delta_rho` tracks `|input - baseline|`.
- `evaluate_deletion_faithfulness` masks the top-attributed fraction of elements to `baseline` across `fractions` (default `(0.05, 0.10, 0.20)`) and compares the prediction drop against `n_random_trials=5` matched random masks per fraction (deterministic `seed=0`), without mutating caller arrays; it warns `deletion_faithfulness_below_random` when deletion does not outperform random masking.
- `summarize_attribution_by_roi` reports attribution mass fraction, volume enrichment, and per-channel shares for 3D or 4D channel maps over named ROIs (emitting `zero_attribution_map` when the map is all zero).

### Contour & Input Perturbation Stability (`perturb_mask_mm`, `evaluate_perturbation_stability`)

- `perturb_mask_mm` supports `dilate`, `erode`, and `shift` with physical-millimeter geometry spacing: anisotropic Euclidean distance transform (`sampling=mask.geometry.spacing`) for isotropic margins on anisotropic/oblique grids, erosion padding with `False` on all six faces, required `(dz_mm, dy_mm, dx_mm)` shift vector, and non-mutating output with appended lineage. Empty results emit `empty_input_mask`, `erosion_emptied_mask`, or `shift_emptied_mask`; `preserve_non_empty=True` restores the original mask after warning.
- `evaluate_perturbation_stability` compares baseline vs. perturbed score vectors with Spearman `rho`, absolute-agreement ICC(A,1), absolute delta quantiles, and optional binary reclassification at `threshold`; findings `perturbation_rank_instability` (`rho < min_spearman_warning=0.85`) and `perturbation_reclassification_high` (rate `> max_reclassification_warning=0.15`).
- `summarize_feature_perturbation_stability` returns worst-case minimum finite Spearman `rho` per feature across perturbations for direct input to `audit_feature_signals(perturbation_stability=...)`.

### Uncertainty, Calibration & Selective Abstention

- **Shannon Entropy:** $H(p) = -\sum_c p_c \ln p_c$ (or binary $-p\ln p - (1-p)\ln(1-p)$) in **nats**.
- **BALD Epistemic Decomposition:** $\text{MI} = H(\mathbb{E}_m[p^{(m)}]) - \mathbb{E}_m[H(p^{(m)})] \ge 0$.
- **Calibration (`calibration_metrics`):** $\text{Brier} = \frac{1}{N}\sum_i (p_i - y_i)^2$, equal-width `n_bins` Expected Calibration Error ($\text{ECE}$) and Max Calibration Error ($\text{MCE}$), plus TRIPOD+AI observed/expected event-rate ratio $\text{O/E} = \bar{y} / \bar{p}$, calibration-in-the-large intercept, logistic calibration slope (with `eps=1e-6` logit clipping), and convergence status. Findings warn on `calibration_mean_drift` and `calibration_slope_misaligned`.
- **Post-hoc recalibration (`fit_probability_recalibrator`):** Fits a frozen `ProbabilityRecalibrator` with `method` in `{"intercept", "platt", "temperature"}` strictly on a held-out calibration/validation split; apply it to held-out evaluation probabilities without refitting.
- **Selective abstention (`selective_classification_curve`):** Retains lowest-uncertainty cases first (default uncertainty = binary predictive entropy) over `coverages` (default `(0.2, 0.4, 0.6, 0.8, 1.0)`), returning per-coverage accuracy/selective-risk, abstention rate, and trapezoidal AURC, with findings `selective_abstention_rule_out_only` and `selective_abstention_uninformative`.

## 3. Parameters & Safeguards

- `integrated_gradients`: fails before allocation on prediction-only adapters (`CapabilityError`); emits `Finding(code="ig_convergence_delta_high")` if completeness residual exceeds `convergence_warn_tol`.
- `run_occlusion_intervention`: explicitly warns in `assumptions` that constant-fill masking can produce out-of-distribution inputs and must be compared against matched random controls.
- `fit_probability_recalibrator`: requires both classes in the calibration split and must never be fit on the final test set; `evaluate_deletion_faithfulness` requires non-empty deletion fractions strictly in `(0.0, 1.0)`.

## 4. Known Limitations

- Attributions and perturbations satisfy numerical sensitivity definitions, **not** clinical causal validity. Always verify models against parameter-randomization sanity checks (Adebayo et al., 2018) and domain-specific clinical controls (Arun et al., 2021).
- Perturbation QA on synthetic contours quantifies stability under geometric/input shifts and does not substitute for multi-rater contour variability studies.
- Uncertainty is not identical to error; evaluate risk–coverage tradeoffs and calibration on held-out patient-grouped data before relying on uncertainty scores. Recalibration fitted on the evaluation set leaks prevalence and overstates reliability.

## 5. Validation Evidence & References

- `tests/scientific/test_analysis_plugins.py`: closed-form analytic attribution completeness (`< 1e-5`), Adebayo parameter-randomization sanity check, black-box occlusion reproducibility with matched random controls, and exact uncertainty/calibration/AURC identities.
- `tests/unit/test_attribution_sanity.py`: signed vs. unsigned randomization sensitivity, zero-baseline `|x|` artifact detection, deletion-vs-random faithfulness, and ROI attribution localization.
- `tests/unit/test_contour_perturbation_and_preprocessing.py`: anisotropic dilation/erosion/shift in mm, empty-mask handling, perturbation stability metrics, and feature stability summaries.
- `tests/unit/test_calibration_and_abstention.py`: TRIPOD+AI O/E/intercept/slope identities, intercept/Platt/temperature recalibration, selective abstention curves, and validation edges.
- `tests/reference/test_calibration_sklearn_parity.py`: calibration primitives cross-checked against `scikit-learn`.
- References:
  - Sundararajan M, Taly A, Yan Q. *Axiomatic Attribution for Deep Networks.* ICML 2017.
  - Adebayo J et al. *Sanity Checks for Saliency Maps.* NeurIPS 2018.
  - Arun N et al. *Assessing the Trustworthiness of Saliency Maps for Localizing Abnormalities in Medical Imaging.* Radiology: Artificial Intelligence 2021;3(6):e200267.
  - Gal Y, Ghahramani Z. *Dropout as a Bayesian Approximation.* ICML 2016 (mutual information / predictive entropy decomposition).
