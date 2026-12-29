# 7. Interpretability Faithfulness

Post-hoc attribution heatmaps, internal layer maps, and representation-similarity scores apply across **both** imaging and multiaxial tabular/omics models—yet they are among the easiest artifacts in biomedical AI to misread. Visually appealing saliency overlays can reflect raw image edges rather than learned weights, taking absolute values hides zero-baseline input-contrast artifacts, and biased high-dimensional similarity metrics report inflated agreement even on pure noise. This chapter builds intuition for why interpretability requires falsifiable controls, walks through a synthetic 3D CNN and black-box wrapper benchmark, derives the exact Integrated Gradients, randomization, faithfulness, and debiased CKA formulas, and shows how PyNumbra enforces capability-truthful auditing.

---

## 1. Clinical Intuition

Suppose a research team overlays a glowing heatmap on top of a medical scan—or ranks features by importance—to explain a model's prediction. Four silent failures routinely fool both developers and clinicians when explanations are inspected only visually:

1. **Visually convincing edge-detector illusions.** Certain gradient-based saliency methods highlight sharp anatomical boundaries (air–tissue interfaces, bone edges, organ borders) regardless of whether the network's weights were trained on clinical outcomes or replaced with random numbers. Because the map aligns with recognizable anatomy, it creates an illusion of clinical insight without reflecting learned model behavior.
2. **Taking `|IG|` hides zero-baseline input-contrast artifacts.** When Integrated Gradients compares an input scan against an all-zero baseline, every voxel's attribution is scaled by its raw intensity deviation from zero. Taking absolute values discards the sign of the learned gradient, turning the visualization back into a high-contrast proxy of the input scan itself. Even when signed attribution correctly decorrelates after weight randomization, unsigned magnitude stays strongly correlated between trained and completely randomized networks.
3. **Gradients capture local sensitivity, not functional dependence.** Raw or under-integrated gradients can miss nonlinear saturation, depend strongly on the chosen reference baseline, or disagree with actual model behavior under perturbation. Pairing gradients with deletion faithfulness curves, black-box spatial occlusion (benchmarked against size-matched random controls), and controlled internal channel ablation tests whether hiding a region or feature map genuinely moves the prediction.
4. **Fabricating internals on black-box models and biased high-dimensional similarity.** Many biomedical models do not expose gradients or hidden activations (for example, tree ensembles, prediction-only APIs, or tiled sliding-window wrappers). Likewise, comparing internal representations across two checkpoints with biased linear Centered Kernel Alignment (CKA) when feature count far exceeds sample count inflates similarity near `1.0` even for completely independent random matrices. Failing loudly on unsupported capabilities and using unbiased U-statistic estimators prevent fabricated or inflated internal claims.

---

## 2. Concrete Synthetic Example

Consider a deterministic synthetic 3D classifier (`Synthetic3DClassifier`: `conv1 → relu → pool → head`, with an intentionally dead ReLU channel `2` and an unexecuted dynamic branch `unused_branch`) evaluated on a `(6, 12, 12)` volume containing:

- **`Lesion_ROI`** (`64` voxels, `7.41%` volume): strong target signal (`+1.85 ± 0.08`).
- **`Background_Shell`** (`120` voxels, `13.89%` volume): high-contrast anatomy outside the lesion (`-1.40 ± 0.08`).
- **`Mid_Ring`** (`120` voxels, `13.89%` volume): moderate contrast outside the lesion (`+0.65 ± 0.05`).

The same trained network is also wrapped as a prediction-only `CallableModelAdapter` (`PREDICT` + `LOGITS` only) to demonstrate explicit capability negotiation.

### 2.1 Completeness Convergence & Signed vs. Unsigned Adebayo Randomization

Trapezoidal Integrated Gradients (`baseline = 0.0`, `convergence_warn_tol = 0.05`) shows why integration resolution must be audited rather than assumed:

- **`steps = 2`:** `target_delta = 24.1646`, `attribution_sum = 25.7737`, **`convergence_delta = 1.6091`** → triggers **`ig_convergence_delta_high`** (`warning`).
- **`steps = 32`:** `target_delta = 24.1646`, `attribution_sum = 24.1334`, **`convergence_delta = 0.0312`** → clears convergence tolerance (no warnings).

Running `compare_attribution_randomization` under zero baseline exposes both the classic edge-detector failure and the unsigned `|IG|` input-contrast artifact:

| Audit Comparison | Signed Spearman $\rho$ | Unsigned `|attr|` Spearman $\rho$ | `|attr|` vs. `|x - base|` $\rho$ | Passed Signed? (`< 0.30`) | Unsigned Artifact? (`>= 0.60`) | Findings |
| --- | --- | --- | --- | --- | --- | --- |
| **Trained IG vs. Weight-Randomized IG** | **`0.017`** | **`0.798`** | **`0.881`** | **Yes** | **Yes** | `unsigned_magnitude_input_artifact` |
| **Image Edge-Detector Control** | **`0.997`** | `0.997` | `0.273` | **No** | No | `signed_attribution_randomization_failure` |

Notice the trap: inspecting only **unsigned** `|IG|` makes a properly weight-sensitive trained model look `0.798`-correlated with a completely random network because both maps track `|x - 0|` (`rho = 0.881`).

### 2.2 Deletion Faithfulness, ROI Enrichment, and Black-Box Spatial Occlusion

Evaluating `evaluate_deletion_faithfulness` (`baseline = 0.0`, `n_random_trials = 20`, `seed = 0`) separates truly faithful rankings from visually plausible decoys:

| Attribution Map | Top `5%` Drop / Rand (Ratio) | Top `10%` Drop / Rand (Ratio) | Top `20%` Drop / Rand (Ratio) | Findings |
| --- | --- | --- | --- | --- |
| **Trained IG (`steps = 32`)** | `21.668` / `3.036` (**`7.14×`**) | `24.143` / `5.152` (**`4.69×`**) | `24.161` / `9.887` (**`2.44×`**) | None |
| **Background-Shell Decoy Map** | `0.040` / `3.036` (**`0.013×`**) | `0.014` / `5.152` (**`0.003×`**) | `0.367` / `9.887` (**`0.037×`**) | `deletion_faithfulness_below_random` *(all 3 fractions)* |

Summarizing spatial localization (`summarize_attribution_by_roi`) on trained IG confirms concentrated lesion mass:

- **`Lesion_ROI` (`64` voxels, `7.41%` volume):** `95.16%` of absolute attribution mass → **`12.846×` enrichment ratio** (`signed_sum = +23.832`).
- **`Background_Shell` (`120` voxels, `13.89%` volume):** `2.12%` mass → `0.153×` enrichment (`signed_sum = +0.0057`).
- **`Mid_Ring` (`120` voxels, `13.89%` volume):** `2.57%` mass → `0.185×` enrichment (`signed_sum = +0.2944`).

On the prediction-only **`CallableModelAdapter`**, capability-negotiated behavior stays completely truthful:

- **Black-box `run_occlusion_intervention` succeeds:** occluding `Lesion_ROI` (`64` voxels) drops the target by **`-24.0955`** versus matched random control mean `-0.0406` (`delta_vs_control = -24.0549`); occluding `Background_Shell` (`120` voxels) moves the target by only **`-0.0151`** (control mean `-8.4814`, `delta_vs_control = +8.4663`).
- **Unsupported introspection fails loudly:** calling `integrated_gradients`, `trace_executed_graph`, or `diagnose_layer_channels` on the same black-box adapter raises `CapabilityError` immediately instead of approximating gradients or fake activations.

### 2.3 Executed Graph, Channel Ablation, and Biased vs. Debiased Linear CKA

- **Executed graph (`trace_executed_graph`):** records `4` executed leaf nodes and `4` directed tensor edges via runtime forward hooks, flags `fx_traceable = False` (`fx_fallback_to_runtime_hooks`), and catches `unexecuted_modules = ('unused_branch',)` (`unexecuted_branches_detected`).
- **Channel health (`diagnose_layer_channels(..., layers=["relu"])`):** detects channel `2` as dead (`zero_fraction = 1.000`, `dead_channels_detected`).
- **Channel ablation (`run_channel_ablation(..., "relu", target, mode="zero", matched_random_controls=3, seed=0)`):**
  - Channel `0`: `target_delta = -23.2227` (control mean `-0.0221`, `delta_vs_control = -23.2006`)
  - Channel `1`: `target_delta = -7.6424` (control mean `-15.4818`, `delta_vs_control = +7.8394`)
  - Channel `2` (dead): `target_delta = 0.0000` (control mean `-10.2957`, `delta_vs_control = +10.2957`)
  - Channel `3`: `target_delta = -0.0221` (control mean `-15.4818`, `delta_vs_control = +15.4597`)
  - Emits `Finding(code="channel_ablation_single_case")` noting single-case scope.
- **Checkpoint comparison (`compare_model_adapters` vs. shifted checkpoint `synth_3d_cnn_ckpt2`):** `prediction_max_abs_diff = 2.9559`, `target_delta = -2.9559`, `layer_cka = {"conv1": 1.0000, "pool": 0.9990}`, emitting `cka_spatial_subsampled` when spatial positions exceed `max_cka_samples`.
- **High-dimensional finite-sample bias in `linear_cka` (`N = 16` samples, `D = 512` features, `seed = 123`):**

| Paired Representations (`N = 16, D = 512`) | Biased Linear CKA (`debiased=False`) | Debiased Linear CKA (`debiased=True`) |
| --- | --- | --- |
| **Two independent random Gaussian matrices** | **`0.9710`** *(severe high-D inflation)* | **`-0.0332`** *(correctly near `0`)* |
| **Orthogonal rotation $Y = XQ$** | `1.0000` | `1.0000` |

---

## 3. Mathematical & Physical Formulation

### 3.1 Integrated Gradients Path Integral, Quadrature, and Completeness

Following Sundararajan et al. (2017), for a differentiable scalar target $F(\cdot)$ (explicitly specified via `TargetSpec`), input $x$, and baseline $x_0$, Integrated Gradients along the straight-line path $x(\alpha) = x_0 + \alpha (x - x_0)$ is:

$$\text{IG}_i(x; x_0) = (x_i - x_{0,i}) \int_0^1 \frac{\partial F\bigl(x_0 + \alpha (x - x_0)\bigr)}{\partial x_i}\,d\alpha$$

PyNumbra evaluates this integral via trapezoidal Riemann quadrature over $M$ intervals (`steps >= 2`, $\alpha_k = k / M$, endpoint weights $1/2$, interior weights $1$):

$$\widehat{\text{IG}}_i(x; x_0) = (x_i - x_{0,i})\left[\frac{1}{M}\left(\frac{1}{2}g(x_0)_i + \sum_{k=1}^{M-1} g\bigl(x(\alpha_k)\bigr)_i + \frac{1}{2}g(x)_i\right)\right]$$

where $g(\cdot) = \nabla_x F(\cdot)$. Under the **Completeness axiom**, the exact attributions sum to the total prediction change: $\sum_i \text{IG}_i(x; x_0) = F(x) - F(x_0)$. The numerical residual:

$$\Delta_{\text{conv}} = \left|\sum_i \widehat{\text{IG}}_i(x; x_0) - \bigl(F(x) - F(x_0)\bigr)\right|$$

is checked against `convergence_warn_tol` (default `0.05`). Because $\widehat{\text{IG}}_i$ depends directly on $x_0$, changing the reference baseline fundamentally alters which features receive attribution mass.

### 3.2 Parameter Randomization and the Signed vs. Unsigned Magnitude Artifact

Following Adebayo et al. (2018), let $a_{\text{tr}}$ and $a_{\text{rand}}$ denote attributions from the trained and weight-randomized networks on the same input. PyNumbra evaluates tie-aware Spearman rank correlations across three pairs:

$$\rho_{\text{signed}} = \rho_S(a_{\text{tr}}, a_{\text{rand}}), \qquad \rho_{\text{unsigned}} = \rho_S(|a_{\text{tr}}|, |a_{\text{rand}}|), \qquad \rho_{\text{delta}} = \rho_S(|a_{\text{tr}}|, |x - x_0|)$$

- **Why `|IG|` hides randomization sensitivity:** Writing $\widehat{\text{IG}}_i = (x_i - x_{0,i})\,\bar{g}_i$ implies $|\widehat{\text{IG}}_i| = |x_i - x_{0,i}|\,|\bar{g}_i|$. Even if $\bar{g}_{\text{tr}}$ and $\bar{g}_{\text{rand}}$ have completely uncorrelated signs ($\rho_{\text{signed}} \approx 0$), both unsigned maps share the identical input-contrast multiplier $|x_i - x_{0,i}|$. When $x_0 = 0$ on scans with wide intensity range, $\rho_{\text{unsigned}}$ and $\rho_{\text{delta}}$ remain artificially high (`>= 0.60`), triggering `unsigned_magnitude_input_artifact`.

### 3.3 Deletion Faithfulness, ROI Enrichment, Occlusion, and Channel Ablation

- **Deletion faithfulness (Samek et al., 2017):** At each fraction $f \in (0, 1)$, mask the top $k = \max(1, \operatorname{round}(f N))$ elements ranked by $|a_i|$ to `baseline` and compare the absolute prediction drop against the mean drop over `n_random_trials` equal-size random masks:

$$\Delta_{\text{top}}(f) = \bigl|F(x) - F(x_{\text{del}, k})\bigr|, \qquad R(f) = \frac{\Delta_{\text{top}}(f)}{\max\bigl(\bar{\Delta}_{\text{rand}}(f),\, 10^{-12}\bigr)}$$

- **ROI localization and enrichment:** For ROI mask $R \subset \Omega$, absolute attribution mass fraction and volume enrichment ratio are:

$$m_R = \frac{\sum_{v \in R} |a_v|}{\sum_{v \in \Omega} |a_v|}, \qquad E_R = \frac{m_R}{|R| / |\Omega|}$$

  For 4D `(channel, slice, row, column)` maps, per-channel absolute shares sum to `1.0` across channels.
- **Controlled spatial occlusion & channel ablation:** Spatial occlusion replaces masked voxels with `fill_value` and reports $\Delta_{\text{occ}} = S(x_{\text{occ}}) - S(x)$ against size-matched random spatial controls (preferring disjoint background voxels). Channel ablation replaces selected channel slices $S$ in `layer_name` with `0` (`mode="zero"`) or channel spatial mean (`mode="mean"`) under `torch.no_grad()` and reports $\Delta T(S) = T(x \mid \operatorname{do}(A_S)) - T_0$ alongside equal-cardinality random channel controls.

### 3.4 Linear CKA and Debiased U-Statistic HSIC

Given paired representation matrices $X \in \mathbb{R}^{n \times p}$ and $Y \in \mathbb{R}^{n \times q}$ with linear Gram matrices $K = XX^\top$ and $L = YY^\top$, **Centered Kernel Alignment (CKA)** (Kornblith et al., 2019) is:

$$\text{CKA}(K, L) = \frac{\text{HSIC}(K, L)}{\sqrt{\text{HSIC}(K, K)\,\text{HSIC}(L, L)}}$$

With centering matrix $H = I_n - \frac{1}{n}\mathbf{1}\mathbf{1}^\top$, the **biased** estimator $\text{HSIC}_0(K, L) = \frac{1}{(n-1)^2}\operatorname{tr}(K H L H)$ exhibits severe upward bias when $p, q \gg n$. By default (`debiased=True`), PyNumbra uses the **unbiased U-statistic** estimator (Song et al., 2012; Nguyen et al., 2021) over zero-diagonal Gram matrices $\tilde{K}, \tilde{L}$ for $n \ge 4$:

$$\text{HSIC}_1(\tilde{K}, \tilde{L}) = \frac{1}{n(n-3)}\left[\operatorname{tr}(\tilde{K}\tilde{L}) + \frac{(\mathbf{1}^\top \tilde{K}\mathbf{1})(\mathbf{1}^\top \tilde{L}\mathbf{1})}{(n-1)(n-2)} - \frac{2}{n-2}\mathbf{1}^\top \tilde{K}\tilde{L}\mathbf{1}\right]$$

Linear CKA is invariant to orthogonal transformations and isotropic scaling. For volumetric single-case (`B = 1`) activations exceeding `max_cka_samples` (default `512`), deterministic uniform `linspace` subsampling bounds Gram matrix memory and runtime to $O(N^2)$.

### 3.5 Edge Cases and Limitations

- **Sensitivity is not clinical causality:** Passing completeness, randomization, and deletion checks confirms sensitivity to the trained function—never causal biological proof or reliable lesion localization (Arun et al., 2021).
- **Out-of-distribution interventions:** Constant-fill masking and zero/mean channel ablation can push inputs or intermediate tensors off the training manifold; always interpret shifts relative to matched random controls.
- **Degenerate or small-sample CKA:** Debiased CKA requires $n \ge 4$ paired samples and strictly positive self-HSIC; single-volume CKA compares within-volume spatial positions rather than cohort-level patient embeddings.

### 3.6 Verified Primary References

1. Sundararajan, M., Taly, A., & Yan, Q. (2017). Axiomatic Attribution for Deep Networks. *Proceedings of the 34th International Conference on Machine Learning (ICML 2017)*, PMLR 70, 3319–3328. <https://proceedings.mlr.press/v70/sundararajan17a.html>
2. Adebayo, J., Gilmer, J., Muelly, M., Goodfellow, I., Hardt, M., & Kim, B. (2018). Sanity Checks for Saliency Maps. *Advances in Neural Information Processing Systems 31 (NeurIPS 2018)*. <https://proceedings.neurips.cc/paper/2018/hash/294a8ed26c14b5872fdff054df06a6e2-Abstract.html>
3. Arun, N., Gaw, N., Singh, P., Chang, K., Aggarwal, M., Chen, B., Hoebel, K., Gupta, S., Patel, J., Gidwani, M., Adebayo, J., Li, M. D., & Kalpathy-Cramer, J. (2021). Assessing the Trustworthiness of Saliency Maps for Localizing Abnormalities in Medical Imaging. *Radiology: Artificial Intelligence*, 3(6), e200267. <https://doi.org/10.1148/ryai.2021200267>
4. Samek, W., Binder, A., Montavon, G., Lapuschkin, S., & Müller, K.-R. (2017). Evaluating the Visualization of What a Deep Neural Network Has Learned. *IEEE Transactions on Neural Networks and Learning Systems*, 28(11), 2660–2673. <https://doi.org/10.1109/TNNLS.2016.2599820>
5. Kornblith, S., Norouzi, M., Lee, H., & Hinton, G. (2019). Similarity of Neural Network Representations Revisited. *Proceedings of the 36th International Conference on Machine Learning (ICML 2019)*, PMLR 97, 3519–3529. <https://proceedings.mlr.press/v97/kornblith19a.html>
6. Song, L., Smola, A., Gretton, A., Bedo, J., & Borgwardt, K. (2012). Feature Selection via Dependence Maximization. *Journal of Machine Learning Research*, 13(47), 1393–1434. <https://jmlr.org/papers/v13/song12a.html>
7. Nguyen, T., Raghu, M., & Kornblith, S. (2021). Do Wide and Deep Networks Learn the Same Things? Uncovering How Neural Network Representations Vary with Width and Depth. *International Conference on Learning Representations (ICLR 2021)*. <https://openreview.net/forum?id=KJNcAkY8tY4>

---

## 4. How PyNumbra Enforces This

### 4.1 Verified Python API Example

```python
from pynumbra.analysis import (
    compare_attribution_randomization,
    compare_model_adapters,
    diagnose_layer_channels,
    evaluate_deletion_faithfulness,
    integrated_gradients,
    linear_cka,
    run_channel_ablation,
    run_occlusion_intervention,
    summarize_attribution_by_roi,
)
from pynumbra.errors import CapabilityError
from pynumbra.models import (
    CallableModelAdapter,
    ModelTask,
    PyTorchModelAdapter,
    TargetSpec,
    trace_executed_graph,
)

# 1. Wrap a white-box PyTorch model and declare an explicit scalar target
adp_trained = PyTorchModelAdapter(
    trained_module,
    name="synth_3d_cnn_trained",
    task=ModelTask.CLASSIFICATION,
    output_name="risk",
    output_kind="logits",
)
target = TargetSpec(output_name="risk", source="logits", reduction="mean")

# 2. Integrated Gradients with completeness delta diagnostic
ig_res = integrated_gradients(adp_trained, vol_img, target, steps=32, convergence_warn_tol=0.05)

# 3. Signed vs. unsigned Adebayo randomization sanity check
sanity = compare_attribution_randomization(
    ig_res.spatial_map,
    ig_rand_map,
    input_array=vol_img.array,
    baseline=0.0,
    control_name="full_model_randomization",
)

# 4. Deletion faithfulness vs. matched random controls + ROI enrichment
deletion = evaluate_deletion_faithfulness(
    lambda arr: float(adp_trained.predict(arr).logits["risk"].ravel()[0]),
    vol_img.array,
    ig_res.spatial_map,
    fractions=(0.05, 0.10, 0.20),
    baseline=0.0,
    n_random_trials=20,
    seed=0,
)
roi_loc = summarize_attribution_by_roi(
    ig_res.spatial_map,
    {"Lesion_ROI": lesion_mask, "Background_Shell": bg_mask},
)

# 5. Executed graph tracing, dead/saturated channel diagnostics, ablation, and checkpoint CKA
graph = trace_executed_graph(adp_trained, vol_img)
ch_diag = diagnose_layer_channels(adp_trained, vol_img, layers=["relu"])
ch_abl = run_channel_ablation(
    adp_trained,
    vol_img,
    "relu",
    target,
    channels=[0, 1, 2, 3],
    mode="zero",
    matched_random_controls=3,
    seed=0,
)
ckpt_cmp = compare_model_adapters(
    adp_trained, adp_ckpt2, vol_img, output_name="risk", target=target, layers=["conv1", "pool"]
)
cka = linear_cka(features_x, features_y, debiased=True)

# 6. Prediction-only black-box adapter: occlusion works, gradients/hooks fail loudly
bb_adapter = CallableModelAdapter(
    lambda arr: adp_trained.predict(arr).logits["risk"],
    name="blackbox_risk",
    task=ModelTask.CLASSIFICATION,
    output_name="risk",
    output_kind="logits",
    input_axes=("slice", "row", "column"),
)
occ = run_occlusion_intervention(
    bb_adapter, vol_img, target, lesion_mask, fill_value=0.0, matched_random_controls=20, seed=0
)
try:
    integrated_gradients(bb_adapter, vol_img, target)
except CapabilityError:
    pass  # Truthfully rejected: ModelCapability.GRADIENTS is absent
```

### 4.2 Exceptions and Structured `Finding` Diagnostics

| Mechanism | Symbol / Code | Severity / Type | Trigger |
| --- | --- | --- | --- |
| Exception | `CapabilityError` | Fatal | Calling `integrated_gradients` without `GRADIENTS`, or `trace_executed_graph` / `diagnose_layer_channels` / `run_channel_ablation` / layer-CKA `compare_model_adapters` without `ACTIVATIONS` |
| Exception | `ContractViolationError` | Fatal | Invalid `steps < 2`, negative tolerance, non-boolean masks, invalid `mode` / `dead_zero_fraction`, `< 4` samples or degenerate self-HSIC in debiased `linear_cka`, mismatched output shapes in `compare_model_adapters` |
| Exception | `InputError` | Fatal | Shape mismatch in baseline/input/mask, invalid deletion fractions outside `(0, 1)`, unknown `layer_name`, out-of-range channel indices, non-finite model scores |
| Finding | `ig_convergence_delta_high` | `warning` | `|sum(IG) - (F(x) - F(baseline))| > convergence_warn_tol` |
| Finding | `signed_attribution_randomization_failure` | `warning` | `|signed_spearman_rho| >= signed_pass_threshold` (`0.30`) under randomization control |
| Finding | `unsigned_magnitude_input_artifact` | `warning` | Signed check passed while `unsigned_spearman_rho >= unsigned_artifact_threshold` (`0.60`) |
| Finding | `deletion_faithfulness_below_random` | `warning` | Top-attributed deletion drop did not exceed matched random control mean at a fraction |
| Finding | `zero_attribution_map` | `warning` | Total absolute attribution mass is zero in `summarize_attribution_by_roi` |
| Finding | `fx_fallback_to_runtime_hooks` | `info` | `torch.fx.symbolic_trace` failed on dynamic control flow; runtime hooks recorded the true graph |
| Finding | `unexecuted_branches_detected` | `info` | Static leaf modules were skipped during the traced forward pass |
| Finding | `reused_modules_detected` | `info` | One or more submodules ran multiple times (`call_index > 0`) in one forward pass |
| Finding | `dead_channels_detected` | `info` | Channel met `zero_fraction >= dead_zero_fraction` or zero-centered collapse |
| Finding | `saturated_channels_detected` | `warning` | Channel exceeded `saturation_abs_limit` |
| Finding | `channel_axis_unavailable` | `info` | Inspected activation lacked a 2D+ channel axis and was skipped |
| Finding | `channel_ablation_single_case` | `info` | Channel ablation reflects single-case functional sensitivity; aggregate over held-out cases |
| Finding | `cka_spatial_subsampled` | `info` | Single-volume spatial tokens exceeded `max_cka_samples` and were uniformly subsampled |
| Finding | `cka_skipped_insufficient_samples` | `info` | Paired layer sample count `< 4` or mismatched in `compare_model_adapters` |
| Finding | `cka_skipped_degenerate_layer` | `info` | Zero-variance layer features produced undefined self-HSIC and were skipped |

### 4.3 Studio Boundary & Companion Resources

In **PyNumbra Studio**, the **Neural Explorer** and **Models & Provenance** views execute all forward hooks, executed computation graphs, dead/saturated channel diagnostics, controlled channel ablations, spherical occlusions, and debiased linear CKA comparisons exclusively in Python. Prediction-only adapters receive HTTP 422 (`CapabilityError`) rather than fabricated gradients or fake activation maps.

- **Method Cards & ADRs:**
  - [Attribution, Controlled Interventions & Uncertainty](../methods/attribution-interventions-and-uncertainty.md)
  - [Executed Graph Tracing, Channel Ablation & Studio](../methods/executed-graph-channel-ablation-and-studio.md)
  - [ADR-0020](../adr/0020-executed-graph-channel-ablation-and-studio.md)
  - [ADR-0022](../adr/0022-signal-audit-attribution-sanity-and-out-of-sample-combat.md)
  - [ADR-0024](../adr/0024-contour-perturbation-preprocessing-multimodal-radiomics-and-roi-attribution.md)
- **Interactive Curriculum Notebooks:**
  - {doc}`/_generated/notebooks/06_unet3d_activation_capture`
  - {doc}`/_generated/notebooks/08_attribution_interventions_and_uncertainty`
  - {doc}`/_generated/notebooks/13_executed_graph_channel_ablation_and_studio`
