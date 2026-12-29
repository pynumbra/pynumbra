# 3. Segmentation Metrics

Volumetric overlap scores summarize how much two 3D masks agree overall, but a single whole-mask number hides small missed targets, boundary violations near sensitive anatomy, and topology errors. This chapter builds intuition for why Dice alone is clinically incomplete, walks through a concrete multi-instance anisotropic phantom with a `±1–2 mm` contour-perturbation decision flip, derives the exact surface-distance and component-matching math, and shows how PyNumbra enforces these checks explicitly.

---

## 1. Clinical Intuition

Imagine evaluating an automated 3D contouring model that achieves a whole-mask Dice score above `0.95` on a test case. Before concluding the model is ready for downstream analysis, four quiet failures routinely escape whole-mask overlap scores:

1. **Volume domination hides missed small targets.** When a single case contains both large and small targets, the largest structures account for over 90% of the foreground voxels. A model can completely miss every sub-5 mm target and still report an impressive whole-mask Dice score.
2. **Clinically hazardous boundary errors barely move Dice.** A 2–4 mm protrusion into an adjacent organ at risk (OAR) or a focal margin miss changes only a tiny fraction of total volume, yet it violates physical margin tolerances and forces substantial manual re-contouring before a contour is usable.
3. **Merged and split topology errors stay invisible.** Bridging two distinct lesions into one connected component—or fragmenting one lesion into two separated pieces—corrupts lesion counts, diameters, and burden tiers without noticeably lowering whole-mask overlap or surface agreement.
4. **Contour-perturbation decision flips.** Routine `±1–2 mm` inter-observer contour uncertainty can erode small targets out of existence or fuse neighboring components together. When discrete rule-based triage or eligibility tiers consume those masks, small geometric perturbations can silently flip case classifications.

Pairing volumetric overlap with physical surface distances, 1-to-1 connected-component matching, size-bin stratification, and contour-perturbation auditing makes these failure modes visible.

---

## 2. Concrete Synthetic Example

Consider a synthetic anisotropic 3D multi-instance phantom in PyNumbra's canonical `("slice", "row", "column")` axis order:

- **Array shape:** `(16, 26, 24)` (`16` slices, `26` rows, `24` columns)
- **Voxel spacing:** `(2.0, 1.0, 1.0)` mm in LPS world coordinates (`0.002 cc/voxel`)
- **Reference mask:** four disjoint box targets spanning all four default physical size bins (assigned by exact 3D physical Feret diameter `max_diameter_mm`):
  - `R1` (`[10, inf) mm`): `6×6×4` voxels (`144` vox, `0.288 cc`, Feret `11.576 mm`, ESD `8.193 mm`)
  - `R2` (`[5, 10) mm`): `5×4×4` voxels (`80` vox, `0.160 cc`, Feret `9.055 mm`, ESD `6.736 mm`)
  - `R3` (`[3, 5) mm`): `3×2×2` voxels (`12` vox, `0.024 cc`, Feret `4.243 mm`, ESD `3.579 mm`)
  - `R4` (`[0, 3) mm`): `2×2×1` voxels (`4` vox, `0.008 cc`, Feret `2.236 mm`, ESD `2.481 mm`)
- **Total reference burden:** `4` instances, `240` voxels (`0.480 cc`), where `R1 + R2` alone make up **`93.3%`** of the foreground volume.

### 2.1 Whole-Mask vs. Component-Matched Instance Evaluation

| Candidate | Whole-Mask Dice | Whole-Mask SD (`2.0 mm`) | Whole-Mask HD95 | APL | Instance TP / FP / FN | Recall / F1 | Mean Matched Dice | Penalized Instance Dice | Topology Flags |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **A — Miss both `<5 mm` targets** (`R3`, `R4` absent; `R1`, `R2` exact) | `0.9655` | `0.9195` | `0.00 mm` | `36.0 mm` | `2 / 0 / 2` | `0.500` / `0.667` | `1.0000` | **`0.5000`** | None (`[0, 3) mm` & `[3, 5) mm` sensitivity = **`0.00`**) |
| **B — Merge `R3+R4` & split `R1`** (2-row bridge between `R3` & `R4`; 1-slice gap inside `R1`; `R2` exact) | `0.9391` | `1.0000` | `1.00 mm` | — | `3 / 1 / 1` | `0.750` / `0.750` | `0.8056` | **`0.4833`** | `merged_predicted_instances` (`1`), `split_reference_instances` (`1`) |

Two traps jump out immediately:

- In **Candidate A**, whole-mask Dice (`0.9655`) and even whole-mask HD95 (`0.00 mm`, because the missed `<5 mm` targets contain less than 5% of all surface voxels) suggest near-perfect accuracy. Size-stratified instance evaluation exposes `0.00` sensitivity on both `[0, 3) mm` and `[3, 5) mm` targets and drops Penalized Instance Dice to `0.5000`.
- In **Candidate B**, whole-mask Surface Dice at `2.0 mm` is a perfect `1.0000` and HD95 is just `1.00 mm`, yet topology is broken in two places—merging two small targets into one and splitting the largest target across a missing slice—cutting Penalized Instance Dice to `0.4833` and triggering both merge and split warnings.

### 2.2 `±1–2 mm` Contour-Perturbation Decision Flip

Now evaluate the reference mask and its physical-mm perturbed versions (`perturb_mask_mm`) against an ordered first-match `DecisionPolicy` named `"instance_burden_triage"` (`ordered_tiers = ("routine", "watch", "elevated", "high_burden")`):

- **`high_burden`:** `instance_count >= 3` **AND** `total_volume_cc >= 0.45`
- **`elevated`:** `max_instance_diameter_mm >= 8.0` **OR** `total_volume_cc >= 0.30`
- **`watch`:** `instance_count >= 2`
- **Default:** `routine`

| Mask Variant | Instances | Total Volume | Max Feret Diameter | Assigned Tier | Transition | Changed Conditions |
| --- | --- | --- | --- | --- | --- | --- |
| **Reference** | `4` | `0.480 cc` | `11.576 mm` | `high_burden` | `unchanged` | — |
| **Erode `-1.0 mm`** | `2` (`R3`, `R4` vanish) | `0.136 cc` | `10.488 mm` | `elevated` | `deescalated` | `high_burden.instance_count`, `high_burden.total_volume_cc`, `elevated.total_volume_cc` |
| **Erode `-2.0 mm`** | `0` (`erosion_emptied_mask`) | `0.000 cc` | `0.000 mm` | `routine` | `deescalated` | `high_burden.instance_count`, `high_burden.total_volume_cc`, `max_instance_diameter_mm`, `elevated.total_volume_cc`, `watch.instance_count` |
| **Dilate `+2.0 mm`** | `1` (all 4 merged) | `1.496 cc` | `25.397 mm` | `elevated` | `deescalated` | `high_burden.instance_count` (dropped `4 → 1` despite `3.1×` volume increase) |

Even a `±1–2 mm` physical perturbation flips the discrete triage tier downward in every tested direction—showing why contour stability must be audited directly at the decision-policy level, not inferred from mean overlap.

---

## 3. Mathematical & Physical Formulation

All formulas use PyNumbra's canonical `("slice", "row", "column")` axis order with physical world coordinates in **millimeters (mm)** via `SpatialGeometry.index_to_world` and volumes in **milliliters (`mL`, equal to `cc = mm³ / 1000`)**.

### 3.1 Volumetric Dice and Volume Bias

Given aligned binary 3D masks $P, R \in \{0, 1\}^{S \times R \times C}$ with voxel volume $V_{\text{vox}} = |\det(A_{0:3,\,0:3})| / 1000\ \text{mL}$ (Dice, 1945; Taha & Hanbury, 2015):

$$\text{Dice}(P, R) = \frac{2\,|P \cap R|}{|P| + |R|}, \qquad \Delta V = (|P| - |R|)\,V_{\text{vox}}, \qquad \delta V = \frac{V_P - V_R}{V_R}$$

**Analytical volume bias:** For a sphere of radius $R$ with a small uniform outward or inward radial boundary error $\Delta r \ll R$, expanding $V \propto R^3$ yields:

$$\text{Dice} \approx 1 - \frac{3\,|\Delta r|}{2R}$$

A fixed `1.0 mm` boundary error reduces Dice by only `~3%` on a `50 mm` radius organ, but drops Dice by `~50%` on a `3 mm` radius target. Conversely, in a multi-instance mask where one large component dominates $|R|$, missing small components changes $|P \cap R| / (|P| + |R|)$ negligibly.

### 3.2 Face-Area-Weighted Surface Dice, ASD, HD95, Max Hausdorff, and Added Path Length

1. **6-connected boundary extraction (`extract_surface_voxels`):** Identify voxels in $\partial P$ and $\partial R$ with at least one 6-connected background neighbor (treating volume borders as exposed). Given physical voxel spacing $(s_0, s_1, s_2)$ mm, each exposed face perpendicular to axis $k \in \{0, 1, 2\}$ contributes physical area:

$$a_0 = s_1 s_2, \qquad a_1 = s_0 s_2, \qquad a_2 = s_0 s_1 \quad (\text{mm}^2)$$

Summing exposed faces per boundary voxel yields weights $a_p$ and $a_r$.

2. **Bidirectional world-space distances:** Map surface voxel centers to world coordinates (mm) via `geometry.index_to_world` so anisotropic and oblique affines are handled exactly, then compute exact nearest Euclidean distances:

$$d(p, \partial R) = \min_{r \in \partial R} \|p - r\|_2, \qquad d(r, \partial P) = \min_{p \in \partial P} \|r - p\|_2$$

3. **Surface Dice (`surface_dice`):** Following Nikolov et al. (2021), the physical-area-weighted fraction of both surfaces lying within tolerance $\tau \ge 0\ \text{mm}$ is:

$$\text{SD}_\tau(P, R) = \frac{\sum_{p \in \partial P} a_p\,\mathbb{I}\!\left[d(p, \partial R) \le \tau\right] + \sum_{r \in \partial R} a_r\,\mathbb{I}\!\left[d(r, \partial P) \le \tau\right]}{\sum_{p \in \partial P} a_p + \sum_{r \in \partial R} a_r}$$

4. **Mean Surface Distance (`mean_surface_distance_mm` / ASD):** Area-weighted average symmetric surface deviation (mm):

$$\text{ASD}(P, R) = \frac{\sum_{p \in \partial P} a_p\,d(p, \partial R) + \sum_{r \in \partial R} a_r\,d(r, \partial P)}{\sum_{p \in \partial P} a_p + \sum_{r \in \partial R} a_r}$$

5. **HD95 and Max Hausdorff:** On the pooled bidirectional distance vector $D = \{d(p, \partial R) : p \in \partial P\} \cup \{d(r, \partial P) : r \in \partial R\}$:

$$\text{HD95}(P, R) = \operatorname{percentile}_{95}(D), \qquad \text{HD}_{\max}(P, R) = \max(D) \quad (\text{mm})$$

6. **Added Path Length (`added_path_length_mm`):** Following Vaassen et al. (2020), slice-wise exposed 2D reference contour edge lengths $e_r$ (mm) are summed across all reference boundary voxels violating tolerance $\tau$:

$$\text{APL}_\tau(P, R) = \sum_{r \in \partial R} e_r\,\mathbb{I}\!\left[d(r, \partial P) > \tau\right]$$

### 3.3 3D Connected-Component Morphometry and Deterministic 1-to-1 Matching

Following Recommendations from *Metrics Reloaded* (Maier-Hein et al., 2024), multi-instance evaluation decomposes masks into physical objects before scoring:

- **Connected-component labeling (`label_connected_components_3d`):** Uses 6- (face), 18- (face+edge), or 26-connectivity (default `26`). Uses lazy `scipy.ndimage.label` when installed and an exact pure-NumPy flood-fill fallback otherwise. Components are re-indexed deterministically (`1..K`) by descending voxel count, tie-breaking by ascending `(z, y, x)` centroid and flat index.
- **Physical morphometry (`analyze_mask_instances`):** For each component $C$ with surface world points $\partial C$ and volume $V = |C| \cdot |\det(A_{0:3,\,0:3})|$ mm$^3$:
  - **Exact 3D Feret diameter:** $D_{\text{Feret}} = \max_{p, q \in \partial C} \|p - q\|_2$ (mm; convex-hull-reduced when SciPy is installed and $>64$ surface points exist).
  - **Equivalent spherical diameter:** $D_{\text{ESD}} = \left(\frac{6V}{\pi}\right)^{1/3}$ (mm).
  - **Spatial context:** Inter-instance minimum surface-to-surface distance, optional `container_mask` volume fraction, and exact minimum surface-to-surface distance to each mask in `reference_structures` (`0.0` mm on overlap).
- **Merge and split diagnostics (computed before matching):** Form the raw voxel-overlap matrix $O_{ij} = |R_i \cap P_j|$ over retained reference components $R_i$ and predicted components $P_j$:
  - `merged_prediction_count`: predicted components overlapping $\ge 2$ reference components ($\sum_i \mathbb{I}[O_{ij} > 0] \ge 2$).
  - `split_reference_count`: reference components overlapping $\ge 2$ predicted components ($\sum_j \mathbb{I}[O_{ij} > 0] \ge 2$).
- **Candidate matching edges (`match_criterion`, `match_threshold` $\theta$):**
  - `"any_overlap"`: $O_{ij} > 0$
  - `"iou"`: $\text{IoU}_{ij} = O_{ij} / (|R_i| + |P_j| - O_{ij}) \ge \theta$
  - `"dice"`: $\text{Dice}_{ij} = 2O_{ij} / (|R_i| + |P_j|) \ge \theta$
  - `"centroid_distance_mm"`: $\|\mathbf{c}_{R,i} - \mathbf{c}_{P,j}\|_2 \le \theta$ (mm)
- **Deterministic greedy 1-to-1 assignment:** Candidate edges are sorted by ascending `(centroid_distance_mm, ref_id, pred_id)` for centroid matching, or descending `(dice, iou, intersection_voxels)` with ascending `(ref_id, pred_id)` tie-breaks for overlap criteria. Pairs are accepted greedily without reusing any reference or predicted ID.

### 3.4 Matched vs. Penalized Instance Dice, Size-Bin Stratification, and Cohort Pooling

Let $\mathcal{M}$ be the set of matched 1-to-1 pairs, with $\text{TP} = |\mathcal{M}|$, $\text{FP} = N_{\text{pred}} - \text{TP}$, and $\text{FN} = N_{\text{ref}} - \text{TP}$:

$$\overline{\text{DSC}}_{\text{matched}} = \frac{1}{\text{TP}} \sum_{(i, j) \in \mathcal{M}} \text{Dice}(R_i, P_j) \quad (\texttt{None}\text{ if }\text{TP}=0)$$

$$\text{DSC}_{\text{penalized}} = \frac{\sum_{(i, j) \in \mathcal{M}} \text{Dice}(R_i, P_j)}{\text{TP} + \text{FP} + \text{FN}}$$

Every missed target (`FN`) and every false-positive or split fragment (`FP`) increases the denominator of $\text{DSC}_{\text{penalized}}$ while contributing `0` to the numerator. Each matched pair also receives exact physical HD95 (mm) and Surface Dice evaluated on its tight union bounding box at every tolerance in `surface_tolerances_mm` (default `(1.0, 2.0)` mm).

Instances are assigned to non-overlapping half-open physical size bins `[min_mm, max_mm)` (default `((0.0, 3.0), (3.0, 5.0), (5.0, 10.0), (10.0, inf))` mm) using `size_metric` (`"max_diameter_mm"` or `"equivalent_spherical_diameter_mm"`). Across a cohort, `aggregate_cohort_instance_segmentation` pools `TP`, `FP`, and `FN` counts directly (**micro-pooling**) per bin and overall, requiring identical bin definitions across all cases.

### 3.5 Empty-Mask Regimes, Decision-Flip Auditing, and Edge Cases

| Regime | Whole-Mask (`evaluate_segmentation`) | Instance-Level (`evaluate_instance_segmentation`) |
| --- | --- | --- |
| **Both empty** | `dice=1.0`, `surface_dice=1.0`, distances `0.0 mm`, `empty_case_status="both_empty"`, finding `both_masks_empty` (`info`) | `precision=recall=f1_score=penalized_instance_dice=1.0`, finding `both_masks_empty` (`info`) |
| **Prediction empty, reference non-empty** | `dice=0.0`, `surface_dice=0.0`, distances `inf`, `relative_volume_error=-1.0`, `empty_case_status="pred_empty"`, finding `empty_mask_mismatch` (`warning`) | `precision=recall=f1_score=penalized_instance_dice=0.0`, finding `prediction_mask_empty` (`warning`) |
| **Reference empty, prediction non-empty** | `dice=0.0`, `surface_dice=0.0`, distances `inf`, `relative_volume_error=inf`, `empty_case_status="ref_empty"`, finding `empty_mask_mismatch` (`warning`) | `precision=recall=f1_score=penalized_instance_dice=0.0`, finding `reference_mask_empty` (`warning`) |

Additional invariants and limitations:

- **Strict RFC-8259 JSON serialization:** Non-finite metrics (`inf`, `NaN`) serialize to `null` in `SegmentationMetrics.to_dict()`, with affected field names listed in `nonfinite_metrics`. `InstanceMorphometryResult.to_dict()` exports `label_map` as `{shape, dtype, sha256}` metadata only.
- **Fail-closed policy auditing:** In `evaluate_decision_policy` and `audit_decision_flips`, missing, `None`, or non-finite metrics always evaluate to `False` (never silently pass) and are recorded in `missing_metrics`. Repeated metric names across rules are disambiguated as `<tier_name>.<metric>`. Supplying case-level `uncertainties` (higher = less certain) computes `flip_detection_auroc` and `flip_risk_coverage` alongside rank stability (Spearman $\rho$) and absolute agreement $\text{ICC}(A, 1)$ (McGraw & Wong, 1996).
- **Discrete surface voxels vs. subvoxel meshes:** 6-connected boundary voxel centers differ slightly (`<= 1/2` voxel diagonal) from continuous marching-cubes meshes on curved surfaces, but align directly with voxel-based reference Hausdorff filters.
- **Greedy vs. globally optimal matching:** Instance matching is deterministic greedy 1-to-1 assignment rather than Hungarian optimal assignment; always inspect `merged_predicted_instances` and `split_reference_instances` when components sit close together.
- **Cohort size-bin assumptions:** Default physical size bins carry no universal clinical meaning and are fully configurable per study.

### 3.6 Verified Primary References

1. Dice, L. R. (1945). Measures of the Amount of Ecologic Association Between Species. *Ecology*, 26(3), 297–302. <https://doi.org/10.2307/1932409>
2. Taha, A. A., & Hanbury, A. (2015). Metrics for evaluating 3D medical image segmentation: analysis, selection, and tool. *BMC Medical Imaging*, 15, Article 29. <https://doi.org/10.1186/s12880-015-0068-x>
3. Vaassen, F., Hazelaar, C., Vaniqui, A., Gooding, M., van der Heyden, B., Canters, R., & van Elmpt, W. (2020). Evaluation of measures for assessing time-saving of automatic organ-at-risk segmentation in radiotherapy. *Physics and Imaging in Radiation Oncology*, 13, 1–6. <https://doi.org/10.1016/j.phro.2019.12.001>
4. Nikolov, S., Blackwell, S., Zverovitch, A., Mendes, R., Livne, M., De Fauw, J., ... & Ronneberger, O. (2021). Clinically Applicable Segmentation of Head and Neck Anatomy for Radiotherapy: Deep Learning Algorithm Development and Validation Study. *Journal of Medical Internet Research*, 23(7), e26151. <https://doi.org/10.2196/26151>
5. Maier-Hein, L., Reinke, A., Godau, P., Tizabi, M. D., Buettner, F., Christodoulou, E., ... & Jäger, P. F. (2024). Metrics reloaded: recommendations for image analysis validation. *Nature Methods*, 21(2), 195–212. <https://doi.org/10.1038/s41592-023-02151-z>
6. McGraw, K. O., & Wong, S. P. (1996). Forming Inferences About Some Intraclass Correlation Coefficients. *Psychological Methods*, 1(1), 30–46. <https://doi.org/10.1037/1082-989X.1.1.30>

---

## 4. How PyNumbra Enforces This

### 4.1 Verified Python API Example

```python
from pynumbra.analysis import (
    DecisionPolicy,
    DecisionTierRule,
    ThresholdCondition,
    audit_decision_flips,
    evaluate_decision_policy,
    perturb_mask_mm,
)
from pynumbra.core import analyze_mask_instances
from pynumbra.evaluation import (
    aggregate_cohort_instance_segmentation,
    build_error_map,
    evaluate_instance_segmentation,
    evaluate_segmentation,
)

# 1. Whole-mask overlap, physical surface distances, APL, and TN/TP/FP/FN error map
whole = evaluate_segmentation(pred_mask, ref_mask, tolerance_mm=2.0, structure_name="target")
err_map = build_error_map(pred_mask, ref_mask)

# 2. Physical-space 3D connected-component morphometry (optional container & OAR distances)
ref_morph = analyze_mask_instances(
    ref_mask,
    container_mask=container_mask,
    reference_structures={"critical_oar": oar_mask},
    connectivity=26,
    min_voxels=1,
)

# 3. Deterministic 1-to-1 component matching, merge/split flags & size-stratified bins
inst = evaluate_instance_segmentation(
    pred_mask,
    ref_mask,
    connectivity=26,
    match_criterion="any_overlap",
    match_threshold=0.0,
    size_bins_mm=((0.0, 3.0), (3.0, 5.0), (5.0, 10.0), (10.0, float("inf"))),
    size_metric="max_diameter_mm",
    surface_tolerances_mm=(1.0, 2.0),
)

# 4. Micro-pool per-case instance results across a cohort (shared bin structure required)
cohort_inst = aggregate_cohort_instance_segmentation([("CASE_01", inst), ("CASE_02", inst_b)])

# 5. Physical-mm contour perturbation QA & declarative decision-flip auditing
eroded = perturb_mask_mm(ref_mask, mode="erode", radius_mm=1.0)
eroded_morph = analyze_mask_instances(eroded.perturbed_mask)

policy = DecisionPolicy(
    name="instance_burden_triage",
    rules=(
        DecisionTierRule(
            "high_burden",
            (
                ThresholdCondition("instance_count", ">=", 3.0),
                ThresholdCondition("total_volume_cc", ">=", 0.45),
            ),
            logic="all",
        ),
        DecisionTierRule(
            "elevated",
            (
                ThresholdCondition("max_instance_diameter_mm", ">=", 8.0),
                ThresholdCondition("total_volume_cc", ">=", 0.30),
            ),
            logic="any",
        ),
        DecisionTierRule("watch", (ThresholdCondition("instance_count", ">=", 2.0),), logic="all"),
    ),
    default_tier="routine",
    ordered_tiers=("routine", "watch", "elevated", "high_burden"),
)

tier_eval = evaluate_decision_policy(ref_morph, policy)
flip_audit = audit_decision_flips(
    [ref_morph],
    [eroded_morph],
    policy,
    case_ids=["PHANTOM_01"],
)
```

### 4.2 Exceptions and Structured `Finding` Diagnostics

| Mechanism | Symbol / Code | Severity / Type | Trigger |
| --- | --- | --- | --- |
| Exception | `GeometryError` | Fatal | Shape, axis, coordinate-system, or affine mismatch (`> 1e-4` mm) between prediction, reference, container, or reference structure masks |
| Exception | `ContractViolationError` | Fatal | Non-boolean or non-`"mask"` `SpatialImage`, passing `spacing_mm` with `SpatialImage` inputs, invalid `DecisionPolicy` / `ThresholdCondition` definitions |
| Exception | `InputError` | Fatal | Invalid `connectivity`, `min_voxels < 1`, overlapping/empty `size_bins_mm`, duplicate `surface_tolerances_mm`, mismatched cohort bin definitions, empty `reference_structures` mask, or empty sequence in `audit_decision_flips` |
| Finding | `both_masks_empty` | `info` | Both prediction and reference masks are empty (`evaluate_segmentation` and `evaluate_instance_segmentation`) |
| Finding | `empty_mask_mismatch` | `warning` | Exactly one mask is empty in `evaluate_segmentation`; surface distances become `inf` |
| Finding | `empty_instance_mask` | `warning` | Mask passed to `analyze_mask_instances` contains zero foreground voxels |
| Finding | `instances_filtered_below_min_voxels` | `warning` | One or more components had fewer than `min_voxels` voxels and were excluded |
| Finding | `empty_container_mask` | `warning` | `container_mask` is empty; `container_volume_fraction` is undefined |
| Finding | `instances_outside_container_mask` | `warning` | Retained instance voxels lie outside `container_mask` |
| Finding | `merged_predicted_instances` | `warning` | One or more predicted components overlap `>= 2` reference components |
| Finding | `split_reference_instances` | `warning` | One or more reference components overlap `>= 2` predicted components |
| Finding | `reference_mask_empty` | `warning` | Reference instance mask is empty while prediction is non-empty |
| Finding | `prediction_mask_empty` | `warning` | Prediction instance mask is empty while reference is non-empty |
| Finding | `cohort_reference_empty` | `warning` | Pooled cohort reference instance count is zero while predictions are non-empty |
| Finding | `cohort_prediction_empty` | `warning` | Pooled cohort prediction instance count is zero while references are non-empty |
| Finding | `empty_input_mask` | `warning` | Empty mask passed to `perturb_mask_mm` (returned unchanged) |
| Finding | `erosion_emptied_mask` | `warning` | Physical erosion removed all foreground voxels |
| Finding | `shift_emptied_mask` | `warning` | Physical translation moved the mask completely outside the volume |
| Finding | `perturbation_rank_instability` | `warning` | Spearman $\rho$ between baseline and perturbed scores fell below `min_spearman_warning` (`0.85`) |
| Finding | `perturbation_reclassification_high` | `warning` | Threshold reclassification rate met or exceeded `max_reclassification_warning` (`0.15`) |
| Finding | `high_decision_flip_rate` | `warning` | Tier flip rate exceeded `max_flip_rate_warning` (`0.10`) in `audit_decision_flips` |
| Finding | `missing_policy_metrics` | `warning` | One or more policy metrics were missing/`None`/non-finite and evaluated to `False` |
| Finding | `weak_uncertainty_flip_detection` | `warning` | Uncertainty `flip_detection_auroc` fell below `min_flip_auroc_warning` (`0.65`) |

### 4.3 Studio Boundary & Companion Resources

In **PyNumbra Studio**, all overlap metrics, physical surface distances, connected-component summaries, and `TN/TP/FP/FN` error maps are computed exclusively in Python; the frontend renders pre-computed overlays and structured `Finding` badges without re-implementing metric calculations in JavaScript.

- **Method Cards & ADRs:**
  - [Segmentation Metrics & Cohort Evaluation](../methods/segmentation-metrics-and-cohort-evaluation.md)
  - [Signal Auditing, Cohort Integrity & Decision Stability](../methods/signal-audit-cohort-integrity-and-decision-stability.md)
  - [Radiobiology, Multi-Modality & Clinical QA](../methods/radiobiology-multimodality-and-clinical-qa.md)
  - [ADR-0024](../adr/0024-contour-perturbation-preprocessing-multimodal-radiomics-and-roi-attribution.md)
  - [ADR-0025](../adr/0025-multi-instance-morphometry-decision-flip-audit-and-external-seg-adapters.md)
- **Interactive Curriculum Notebooks:**
  - {doc}`/_generated/notebooks/07_segmentation_metrics_and_cohort_evaluation`
  - {doc}`/_generated/notebooks/14_multi_instance_cohort_and_survival_audit`
