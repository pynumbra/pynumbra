# Audit Decision Flips Under Perturbation

Define declarative tier rules with `DecisionPolicy`, measure escalation and
de-escalation flips between reference and candidate metrics, evaluate whether
uncertainty scores predict flips (`flip_detection_auroc`, `flip_risk_coverage`),
and optionally chain directly with `perturb_mask_mm` and
`analyze_mask_instances`.

```{note}
For the motivation behind decision-stability auditing alongside continuous
metrics, see
[Signal Audit, Cohort Integrity & Decision Stability](../../methods/signal-audit-cohort-integrity-and-decision-stability.md).
```

## 1. Define a Declarative `DecisionPolicy`

Combine `ThresholdCondition` (operators `"<"`, `"<="`, `">"`, `">="`, `"=="`)
inside `DecisionTierRule` (`logic="all"` or `"any"`). Supply `ordered_tiers`
from lowest to highest severity so flips are classified as `"escalated"` or
`"deescalated"`.

```python
import numpy as np

from pynumbra.analysis import (
    DecisionPolicy,
    DecisionTierRule,
    ThresholdCondition,
    audit_decision_flips,
    evaluate_decision_policy,
    perturb_mask_mm,
)
from pynumbra.core import SpatialGeometry, SpatialImage, analyze_mask_instances

policy = DecisionPolicy(
    name="triage_policy_v1",
    ordered_tiers=("low", "intermediate", "high"),
    default_tier="low",
    rules=(
        DecisionTierRule(
            tier_name="high",
            logic="any",
            conditions=(
                ThresholdCondition(metric="risk_score", op=">=", value=0.70),
                ThresholdCondition(metric="total_volume_cc", op=">=", value=2.5),
            ),
        ),
        DecisionTierRule(
            tier_name="intermediate",
            logic="all",
            conditions=(ThresholdCondition(metric="risk_score", op=">=", value=0.40),),
        ),
    ),
)

single_eval = evaluate_decision_policy({"risk_score": 0.45, "total_volume_cc": 1.2}, policy)
print("tier:", single_eval.tier, "margins:", dict(single_eval.condition_margins))
```

Output:

```text
tier: intermediate margins: {'high.risk_score': -0.24999999999999994, 'total_volume_cc': -1.3, 'intermediate.risk_score': 0.04999999999999999}
```

## 2. Audit Cohort Flips and Uncertainty Detection

Pass paired sequences of metric mappings (or `InstanceMorphometryResult`
objects) plus optional per-case `uncertainties`. `audit_decision_flips`
computes flip rate, directional escalation/de-escalation counts, per-condition
flip counts, `flip_detection_auroc`, and `flip_risk_coverage`.

```python
ref_metrics = [
    {"risk_score": 0.36, "total_volume_cc": 0.8},  # low -> intermediate (escalated)
    {"risk_score": 0.72, "total_volume_cc": 1.5},  # high -> intermediate (deescalated)
    {"risk_score": 0.15, "total_volume_cc": 0.4},  # low -> low
    {"risk_score": 0.85, "total_volume_cc": 3.0},  # high -> high
    {"risk_score": 0.55, "total_volume_cc": 1.2},  # intermediate -> intermediate
    {"risk_score": 0.68, "total_volume_cc": 2.4},  # intermediate -> high (escalated)
]
cand_metrics = [
    {"risk_score": 0.42, "total_volume_cc": 0.9},
    {"risk_score": 0.66, "total_volume_cc": 1.4},
    {"risk_score": 0.18, "total_volume_cc": 0.4},
    {"risk_score": 0.82, "total_volume_cc": 2.9},
    {"risk_score": 0.53, "total_volume_cc": 1.2},
    {"risk_score": 0.71, "total_volume_cc": 2.6},
]
uncertainties = [0.78, 0.85, 0.12, 0.10, 0.25, 0.91]

flip_audit = audit_decision_flips(
    ref_metrics,
    cand_metrics,
    policy,
    case_ids=[f"CASE_{i:02d}" for i in range(len(ref_metrics))],
    uncertainties=uncertainties,
    coverages=(0.5, 0.75, 1.0),
)
print(
    f"flip_count={flip_audit.flip_count}/{flip_audit.n_cases} ({flip_audit.flip_rate:.1%}), "
    f"escalated={flip_audit.escalation_count}, deescalated={flip_audit.deescalation_count}"
)
print(
    f"flip_detection_auroc={flip_audit.flip_detection_auroc:.3f}, "
    f"aurc={flip_audit.flip_risk_coverage.aurc if flip_audit.flip_risk_coverage else None:.3f}"
)
print("condition_flip_counts:", dict(flip_audit.condition_flip_counts))
print("findings:", [f.code for f in flip_audit.findings])
```

Output:

```text
flip_count=3/6 (50.0%), escalated=2, deescalated=1
flip_detection_auroc=1.000, aurc=0.150
condition_flip_counts: {'high.risk_score': 2, 'total_volume_cc': 1, 'intermediate.risk_score': 1}
findings: ['high_decision_flip_rate']
```

## 3. Optional Imaging Chain: `perturb_mask_mm` → `analyze_mask_instances`

`audit_decision_flips` accepts `InstanceMorphometryResult` objects directly,
letting you test whether a spacing-aware `±2 mm` contour margin changes a
downstream tier assignment:

```python
geom = SpatialGeometry(
    shape=(16, 32, 32),
    affine=np.diag([2.0, 1.0, 1.0, 1.0]),
    axes=("slice", "row", "column"),
    coordinate_system="LPS",
)
mask_arr = np.zeros(geom.shape, dtype=np.bool_)
mask_arr[5:10, 10:20, 10:20] = True  # 500 voxels * 2 mm^3 = 1.0 cc
mask_img = SpatialImage(array=mask_arr, geometry=geom, intensity_unit="mask")

dilated = perturb_mask_mm(mask_img, mode="dilate", radius_mm=2.0).perturbed_mask
ref_morph = analyze_mask_instances(mask_img)
pert_morph = analyze_mask_instances(dilated)

vol_policy = DecisionPolicy(
    name="volume_tier",
    ordered_tiers=("small", "large"),
    default_tier="small",
    rules=(
        DecisionTierRule(
            tier_name="large",
            conditions=(ThresholdCondition(metric="total_volume_cc", op=">=", value=2.0),),
        ),
    ),
)
img_flip = audit_decision_flips([ref_morph], [pert_morph], vol_policy, case_ids=("SYNTH_01",))
rec = img_flip.case_records[0]
print(
    f"contour perturbation: {ref_morph.total_volume_cc:.3f} -> {pert_morph.total_volume_cc:.3f} cc, "
    f"tier={rec.reference_tier} -> {rec.candidate_tier} ({rec.direction})"
)
```

Output:

```text
contour perturbation: 1.000 -> 2.240 cc, tier=small -> large (escalated)
```

## Common Pitfalls

- **Omitting `ordered_tiers`.** Without `ordered_tiers`, flips are reported as
  `"changed"` instead of directional `"escalated"` / `"deescalated"`.
- **Rule ordering shadowing.** `DecisionPolicy` evaluates `rules` in order and
  returns the first matching tier; place higher-severity rules before lower
  ones.
- **Missing metric keys in one cohort.** Missing metrics emit
  `missing_policy_metrics` and evaluate as `None` (neither `True` nor `False`),
  which can silently drop cases to `default_tier`.

## Related Documentation

- [Signal Audit, Cohort Integrity & Decision Stability](../../methods/signal-audit-cohort-integrity-and-decision-stability.md)
- [Extract Instances and Stress-Test Contours](../imaging-and-rt/segmentation-instances-and-contour-qa.md)
