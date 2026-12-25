# SPDX-License-Identifier: Apache-2.0
"""Declarative decision-policy evaluation and decision-flip / abstention auditing.

Evaluates how often model metrics or perturbed masks flip discrete rule-based
tiers, which threshold conditions caused flips, and whether case-level
uncertainty flags flips. All thresholds and metrics are unitless or in the
units of the supplied metric dictionaries.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Literal, cast

import numpy as np

from pynumbra.analysis.uncertainty import RiskCoverageResult, risk_coverage_curve
from pynumbra.core._metrics import tie_aware_auroc
from pynumbra.core.findings import Finding
from pynumbra.core.instances import InstanceMorphometryResult
from pynumbra.errors import ContractViolationError, InputError

__all__ = [
    "CaseFlipRecord",
    "DecisionEvaluation",
    "DecisionFlipAuditResult",
    "DecisionPolicy",
    "DecisionTierRule",
    "ThresholdCondition",
    "audit_decision_flips",
    "evaluate_decision_policy",
]

ThresholdOp = Literal["<", "<=", ">", ">=", "=="]
FlipDirection = Literal["unchanged", "escalated", "deescalated", "changed"]
RuleLogic = Literal["all", "any"]

_VALID_OPS = ("<", "<=", ">", ">=", "==")


def _coerce_finite_contract(value: Any, name: str) -> float:
    if isinstance(value, bool | np.bool_) or not isinstance(
        value, int | float | np.integer | np.floating
    ):
        raise ContractViolationError(f"{name} must be a finite number, got {value!r}.")
    raw = cast(int | float | np.integer | np.floating, value)
    result = float(raw.item() if isinstance(raw, np.generic) else raw)
    if not math.isfinite(result):
        raise ContractViolationError(f"{name} must be finite, got {value!r}.")
    return result


def _coerce_unit_interval_option(value: Any, name: str) -> float:
    if isinstance(value, bool | np.bool_) or not isinstance(
        value, int | float | np.integer | np.floating
    ):
        raise InputError(f"{name} must be a finite number in [0, 1], got {value!r}.")
    raw = cast(int | float | np.integer | np.floating, value)
    result = float(raw.item() if isinstance(raw, np.generic) else raw)
    if not math.isfinite(result) or not (0.0 <= result <= 1.0):
        raise InputError(f"{name} must be a finite number in [0, 1], got {value!r}.")
    return result


def _json_float(value: float | None) -> float | None:
    if value is None:
        return None
    return float(value) if math.isfinite(value) else None


@dataclass(frozen=True, slots=True)
class ThresholdCondition:
    """Single threshold comparison on a named scalar metric.

    Parameters
    ----------
    metric : str
        Non-empty metric key looked up in the supplied metric mapping.
    op : Literal["<", "<=", ">", ">=", "=="]
        Comparison operator applied as ``observed <op> value``.
    value : float
        Finite threshold value in the metric's units.
    """

    metric: str
    op: ThresholdOp
    value: float

    def __post_init__(self) -> None:
        """Validate metric name, operator, and finite threshold value."""
        if type(self.metric) is not str or not self.metric.strip():
            raise ContractViolationError("ThresholdCondition.metric must be a non-empty string.")
        if self.op not in _VALID_OPS:
            raise ContractViolationError(
                f"Unsupported ThresholdCondition.op: {self.op!r}; expected one of {_VALID_OPS}."
            )
        object.__setattr__(self, "value", _coerce_finite_contract(self.value, "value"))

    def evaluate(self, observed: float | None) -> tuple[bool | None, float | None]:
        """Evaluate the condition and return ``(passed, signed_margin)``.

        Missing observations (``None`` or non-finite values) return
        ``(None, None)``. Signed margins are positive when comfortably passing
        and negative when failing: ``value - observed`` for ``<``/``<=``,
        ``observed - value`` for ``>``/``>=``, and ``-abs(observed - value)`` for
        ``==``.

        Parameters
        ----------
        observed : float | None
            Observed metric value, or ``None`` when unavailable.

        Returns
        -------
        tuple[bool | None, float | None]
            Pass/fail outcome and signed margin in metric units.
        """
        if observed is None:
            return (None, None)
        raw: Any = observed
        if isinstance(raw, bool | np.bool_) or not isinstance(
            raw, int | float | np.integer | np.floating
        ):
            raise ContractViolationError(
                f"Observed value must be numeric or None, got {type(observed).__name__}."
            )
        obs_val = float(raw.item() if isinstance(raw, np.generic) else raw)
        if not math.isfinite(obs_val):
            return (None, None)
        passed: bool
        margin: float
        if self.op == "<":
            passed = obs_val < self.value
            margin = self.value - obs_val
        elif self.op == "<=":
            passed = obs_val <= self.value
            margin = self.value - obs_val
        elif self.op == ">":
            passed = obs_val > self.value
            margin = obs_val - self.value
        elif self.op == ">=":
            passed = obs_val >= self.value
            margin = obs_val - self.value
        else:
            passed = obs_val == self.value
            margin = -abs(obs_val - self.value)
        return (bool(passed), float(margin))


@dataclass(frozen=True, slots=True)
class DecisionTierRule:
    """Named decision tier matched from a conjunction or disjunction of conditions.

    Parameters
    ----------
    tier_name : str
        Non-empty tier identifier.
    conditions : tuple[ThresholdCondition, ...]
        Non-empty unique-metric threshold conditions.
    logic : Literal["all", "any"], optional
        ``"all"`` requires every condition; ``"any"`` requires one. Defaults to ``"all"``.
    """

    tier_name: str
    conditions: tuple[ThresholdCondition, ...]
    logic: RuleLogic = "all"

    def __post_init__(self) -> None:
        """Validate tier name, non-empty unique conditions, and rule logic."""
        if type(self.tier_name) is not str or not self.tier_name.strip():
            raise ContractViolationError("DecisionTierRule.tier_name must be a non-empty string.")
        conditions = tuple(self.conditions)
        if not conditions:
            raise ContractViolationError("DecisionTierRule.conditions must not be empty.")
        seen_metrics: set[str] = set()
        for condition in conditions:
            if not isinstance(cast(Any, condition), ThresholdCondition):
                raise ContractViolationError(
                    "DecisionTierRule.conditions entries must be ThresholdCondition instances."
                )
            if condition.metric in seen_metrics:
                raise ContractViolationError(
                    f"DecisionTierRule {self.tier_name!r} repeats metric {condition.metric!r}."
                )
            seen_metrics.add(condition.metric)
        object.__setattr__(self, "conditions", conditions)
        if self.logic not in ("all", "any"):
            raise ContractViolationError(
                f"DecisionTierRule.logic must be 'all' or 'any', got {self.logic!r}."
            )


@dataclass(frozen=True, slots=True)
class DecisionPolicy:
    """Ordered first-match decision policy mapping scalar metrics to discrete tiers.

    Parameters
    ----------
    name : str
        Non-empty policy identifier recorded in audit results.
    rules : tuple[DecisionTierRule, ...]
        Ordered rules; the first matching rule determines the assigned tier.
    default_tier : str
        Tier assigned when no rule matches.
    ordered_tiers : tuple[str, ...], optional
        Optional ordered tier sequence from lowest to highest severity. When
        provided, every rule tier and ``default_tier`` must appear in it and
        tier transitions are classified as escalations or de-escalations.
    """

    name: str
    rules: tuple[DecisionTierRule, ...]
    default_tier: str
    ordered_tiers: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Validate policy name, unique rule tiers, and ordered-tier coverage."""
        if type(self.name) is not str or not self.name.strip():
            raise ContractViolationError("DecisionPolicy.name must be a non-empty string.")
        rules = tuple(self.rules)
        seen_tiers: set[str] = set()
        for rule in rules:
            if not isinstance(cast(Any, rule), DecisionTierRule):
                raise ContractViolationError(
                    "DecisionPolicy.rules entries must be DecisionTierRule instances."
                )
            if rule.tier_name in seen_tiers:
                raise ContractViolationError(
                    f"DecisionPolicy rule tier_name {rule.tier_name!r} is duplicated."
                )
            seen_tiers.add(rule.tier_name)
        object.__setattr__(self, "rules", rules)
        if type(self.default_tier) is not str or not self.default_tier.strip():
            raise ContractViolationError("DecisionPolicy.default_tier must be a non-empty string.")
        ordered = tuple(self.ordered_tiers)
        if ordered:
            for tier in ordered:
                if type(tier) is not str or not tier.strip():
                    raise ContractViolationError(
                        "DecisionPolicy.ordered_tiers entries must be non-empty strings."
                    )
            if len(set(ordered)) != len(ordered):
                raise ContractViolationError("DecisionPolicy.ordered_tiers must be unique.")
            missing = sorted((seen_tiers | {self.default_tier}) - set(ordered))
            if missing:
                raise ContractViolationError(
                    f"DecisionPolicy.ordered_tiers is missing tier(s): {missing}."
                )
        object.__setattr__(self, "ordered_tiers", ordered)


def _condition_keys(policy: DecisionPolicy) -> list[list[str]]:
    """Return unique per-condition keys, disambiguated by tier when metrics repeat."""
    metric_counts: dict[str, int] = {}
    for rule in policy.rules:
        for condition in rule.conditions:
            metric_counts[condition.metric] = metric_counts.get(condition.metric, 0) + 1
    keys_by_rule: list[list[str]] = []
    for rule in policy.rules:
        rule_keys: list[str] = []
        for condition in rule.conditions:
            if metric_counts[condition.metric] == 1:
                rule_keys.append(condition.metric)
            else:
                rule_keys.append(f"{rule.tier_name}.{condition.metric}")
        keys_by_rule.append(rule_keys)
    return keys_by_rule


@dataclass(frozen=True, slots=True)
class DecisionEvaluation:
    """Outcome of evaluating a decision policy on one metric mapping.

    Parameters
    ----------
    tier : str
        Assigned tier (matched rule tier or ``default_tier``).
    matched_rule_index : int | None
        Zero-based index of the first matching rule, or ``None`` for the default tier.
    condition_outcomes : Mapping[str, bool | None]
        Read-only per-condition truth values keyed by metric name (or
        ``"<tier>.<metric>"`` when a metric appears in several rules). Missing
        metrics evaluate to ``False``.
    condition_margins : Mapping[str, float | None]
        Read-only signed margins in metric units (``None`` for missing metrics).
    missing_metrics : tuple[str, ...]
        Sorted unique metric names that were absent, ``None``, or non-finite.
    """

    tier: str
    matched_rule_index: int | None
    condition_outcomes: Mapping[str, bool | None]
    condition_margins: Mapping[str, float | None]
    missing_metrics: tuple[str, ...]

    def __post_init__(self) -> None:
        """Validate tier, rule index, and freeze condition mappings."""
        if type(self.tier) is not str or not self.tier.strip():
            raise ContractViolationError("DecisionEvaluation.tier must be a non-empty string.")
        if self.matched_rule_index is not None and (
            isinstance(self.matched_rule_index, bool)
            or type(self.matched_rule_index) is not int
            or self.matched_rule_index < 0
        ):
            raise ContractViolationError(
                "DecisionEvaluation.matched_rule_index must be a non-negative int or None."
            )
        frozen_outcomes: dict[str, bool | None] = {}
        for key, value in self.condition_outcomes.items():
            if type(key) is not str or not key.strip():
                raise ContractViolationError(
                    "DecisionEvaluation.condition_outcomes keys must be non-empty strings."
                )
            if value is None:
                frozen_outcomes[key] = None
            else:
                frozen_outcomes[key] = bool(value)
        object.__setattr__(self, "condition_outcomes", MappingProxyType(frozen_outcomes))
        frozen_margins: dict[str, float | None] = {}
        for key, value in self.condition_margins.items():
            if type(key) is not str or not key.strip():
                raise ContractViolationError(
                    "DecisionEvaluation.condition_margins keys must be non-empty strings."
                )
            if value is None:
                frozen_margins[key] = None
            else:
                margin = _coerce_finite_contract(
                    value, "DecisionEvaluation.condition_margins value"
                )
                frozen_margins[key] = margin
        object.__setattr__(self, "condition_margins", MappingProxyType(frozen_margins))
        missing = tuple(self.missing_metrics)
        for name in missing:
            if type(name) is not str or not name.strip():
                raise ContractViolationError(
                    "DecisionEvaluation.missing_metrics entries must be non-empty strings."
                )
        object.__setattr__(self, "missing_metrics", missing)

    def to_dict(self) -> dict[str, Any]:
        """Serialize the evaluation to a strict JSON-safe dictionary."""
        return {
            "tier": self.tier,
            "matched_rule_index": self.matched_rule_index,
            "condition_outcomes": {
                key: (None if value is None else bool(value))
                for key, value in self.condition_outcomes.items()
            },
            "condition_margins": {
                key: _json_float(value) for key, value in self.condition_margins.items()
            },
            "missing_metrics": list(self.missing_metrics),
        }


def _metric_lookup(metrics: Mapping[str, Any], name: str) -> float | None:
    raw: Any = metrics.get(name)
    if raw is None:
        return None
    if isinstance(raw, bool | np.bool_):
        raise ContractViolationError(f"Metric {name!r} must be a finite number or None, got bool.")
    if not isinstance(raw, int | float | np.integer | np.floating):
        raise ContractViolationError(
            f"Metric {name!r} must be a finite number or None, got {type(raw).__name__}."
        )
    value = float(cast(int | float, raw))
    if not math.isfinite(value):
        return None
    return value


def evaluate_decision_policy(
    metrics: Mapping[str, float | None] | InstanceMorphometryResult,
    policy: DecisionPolicy,
) -> DecisionEvaluation:
    """Evaluate a declarative decision policy on scalar metrics.

    Missing, ``None``, or non-finite metrics evaluate to ``False`` (never
    silently pass) and are recorded in ``missing_metrics``.

    Parameters
    ----------
    metrics : Mapping[str, float | None] | InstanceMorphometryResult
        Scalar metrics mapping or a morphometry result (converted through
        :meth:`InstanceMorphometryResult.to_metric_dict`).
    policy : DecisionPolicy
        Ordered first-match decision policy.

    Returns
    -------
    DecisionEvaluation
        Assigned tier, matched rule index, condition outcomes, signed margins,
        and missing metric names.
    """
    if isinstance(metrics, InstanceMorphometryResult):
        metric_map: Mapping[str, Any] = metrics.to_metric_dict()
    elif isinstance(cast(Any, metrics), Mapping):
        metric_map = cast(Mapping[str, Any], metrics)
    else:
        raise ContractViolationError(
            "metrics must be a Mapping[str, float | None] or InstanceMorphometryResult."
        )
    if not isinstance(cast(Any, policy), DecisionPolicy):
        raise ContractViolationError("policy must be a DecisionPolicy instance.")

    keys_by_rule = _condition_keys(policy)
    outcomes: dict[str, bool | None] = {}
    margins: dict[str, float | None] = {}
    missing: set[str] = set()
    for rule, rule_keys in zip(policy.rules, keys_by_rule, strict=True):
        for condition, key in zip(rule.conditions, rule_keys, strict=True):
            observed = _metric_lookup(metric_map, condition.metric)
            if observed is None:
                outcomes[key] = False
                margins[key] = None
                missing.add(condition.metric)
                continue
            passed, margin = condition.evaluate(observed)
            outcomes[key] = bool(passed)
            margins[key] = margin if margin is not None and math.isfinite(margin) else None

    tier = policy.default_tier
    matched_rule_index: int | None = None
    for idx, rule in enumerate(policy.rules):
        rule_outcomes = [outcomes[key] is True for key in keys_by_rule[idx]]
        matched = all(rule_outcomes) if rule.logic == "all" else any(rule_outcomes)
        if matched:
            tier = rule.tier_name
            matched_rule_index = idx
            break

    return DecisionEvaluation(
        tier=tier,
        matched_rule_index=matched_rule_index,
        condition_outcomes=MappingProxyType(outcomes),
        condition_margins=MappingProxyType(margins),
        missing_metrics=tuple(sorted(missing)),
    )


@dataclass(frozen=True, slots=True)
class CaseFlipRecord:
    """Per-case tier comparison between reference and candidate metrics.

    Parameters
    ----------
    case_id : str
        Non-empty case identifier.
    reference_tier, candidate_tier : str
        Tiers assigned under reference and candidate metrics.
    flipped : bool
        ``True`` when the tiers differ.
    direction : Literal["unchanged", "escalated", "deescalated", "changed"]
        ``"unchanged"`` for identical tiers; ``"escalated"``/``"deescalated"``
        when ``ordered_tiers`` is defined; otherwise ``"changed"``.
    changed_conditions : tuple[str, ...]
        Condition keys whose truth value differs between reference and candidate.
    uncertainty : float | None
        Optional finite case-level uncertainty score.
    """

    case_id: str
    reference_tier: str
    candidate_tier: str
    flipped: bool
    direction: FlipDirection
    changed_conditions: tuple[str, ...]
    uncertainty: float | None

    def __post_init__(self) -> None:
        """Validate tier transition consistency and changed-condition names."""
        if type(self.case_id) is not str or not self.case_id.strip():
            raise ContractViolationError("CaseFlipRecord.case_id must be a non-empty string.")
        for attr in ("reference_tier", "candidate_tier"):
            val = getattr(self, attr)
            if type(val) is not str or not val.strip():
                raise ContractViolationError(f"CaseFlipRecord.{attr} must be a non-empty string.")
        if self.flipped != (self.reference_tier != self.candidate_tier):
            raise ContractViolationError(
                "CaseFlipRecord.flipped must equal (reference_tier != candidate_tier)."
            )
        if self.direction not in ("unchanged", "escalated", "deescalated", "changed"):
            raise ContractViolationError(
                f"Unsupported CaseFlipRecord.direction: {self.direction!r}."
            )
        if not self.flipped and self.direction != "unchanged":
            raise ContractViolationError(
                "CaseFlipRecord.direction must be 'unchanged' when flipped is False."
            )
        if self.flipped and self.direction == "unchanged":
            raise ContractViolationError(
                "CaseFlipRecord.direction must not be 'unchanged' when flipped is True."
            )
        conditions = tuple(self.changed_conditions)
        for name in conditions:
            if type(name) is not str or not name.strip():
                raise ContractViolationError(
                    "CaseFlipRecord.changed_conditions entries must be non-empty strings."
                )
        object.__setattr__(self, "changed_conditions", conditions)
        if self.uncertainty is not None:
            object.__setattr__(
                self,
                "uncertainty",
                _coerce_finite_contract(self.uncertainty, "CaseFlipRecord.uncertainty"),
            )

    def to_dict(self) -> dict[str, Any]:
        """Serialize the case flip record to a strict JSON-safe dictionary."""
        return {
            "case_id": self.case_id,
            "reference_tier": self.reference_tier,
            "candidate_tier": self.candidate_tier,
            "flipped": bool(self.flipped),
            "direction": self.direction,
            "changed_conditions": list(self.changed_conditions),
            "uncertainty": _json_float(self.uncertainty),
        }


@dataclass(frozen=True, slots=True)
class DecisionFlipAuditResult:
    """Cohort-level decision-flip audit with optional uncertainty diagnostics.

    Rates are fractions of the audited cases in ``[0, 1]``. ``escalation_rate``
    and ``deescalation_rate`` are defined only when the policy declares
    ``ordered_tiers``. ``flip_detection_auroc`` measures how well higher
    uncertainty separates flipped from non-flipped cases.
    """

    policy_name: str
    n_cases: int
    flip_count: int
    flip_rate: float
    escalation_count: int
    escalation_rate: float | None
    deescalation_count: int
    deescalation_rate: float | None
    tier_confusion: Mapping[str, Mapping[str, int]]
    condition_flip_counts: Mapping[str, int]
    case_records: tuple[CaseFlipRecord, ...]
    flip_detection_auroc: float | None
    flip_risk_coverage: RiskCoverageResult | None
    findings: tuple[Finding, ...]

    def __post_init__(self) -> None:
        """Validate audit invariants and freeze nested mappings and tuples."""
        if type(self.policy_name) is not str or not self.policy_name.strip():
            raise ContractViolationError(
                "DecisionFlipAuditResult.policy_name must be a non-empty string."
            )
        if isinstance(self.n_cases, bool) or type(self.n_cases) is not int or self.n_cases < 1:
            raise ContractViolationError("DecisionFlipAuditResult.n_cases must be >= 1.")
        if (
            isinstance(self.flip_count, bool)
            or type(self.flip_count) is not int
            or not (0 <= self.flip_count <= self.n_cases)
        ):
            raise ContractViolationError(
                "DecisionFlipAuditResult.flip_count must lie in [0, n_cases]."
            )
        object.__setattr__(self, "flip_rate", _coerce_finite_contract(self.flip_rate, "flip_rate"))
        for attr in ("escalation_count", "deescalation_count"):
            val = getattr(self, attr)
            if isinstance(val, bool) or type(val) is not int or val < 0:
                raise ContractViolationError(
                    f"DecisionFlipAuditResult.{attr} must be a non-negative integer."
                )
        for attr in ("escalation_rate", "deescalation_rate"):
            val = getattr(self, attr)
            if val is not None:
                rate = _coerce_finite_contract(val, attr)
                if not (0.0 <= rate <= 1.0):
                    raise ContractViolationError(
                        f"DecisionFlipAuditResult.{attr} must lie in [0, 1]."
                    )
                object.__setattr__(self, attr, rate)
        frozen_confusion: dict[str, Mapping[str, int]] = {}
        for ref_tier, row in self.tier_confusion.items():
            if type(ref_tier) is not str or not ref_tier.strip():
                raise ContractViolationError(
                    "DecisionFlipAuditResult.tier_confusion keys must be non-empty strings."
                )
            frozen_row: dict[str, int] = {}
            for cand_tier, count in row.items():
                if type(cand_tier) is not str or not cand_tier.strip():
                    raise ContractViolationError(
                        "DecisionFlipAuditResult.tier_confusion column keys must be non-empty."
                    )
                if isinstance(count, bool) or type(count) is not int or count < 0:
                    raise ContractViolationError(
                        "DecisionFlipAuditResult.tier_confusion counts must be non-negative ints."
                    )
                frozen_row[cand_tier] = count
            frozen_confusion[ref_tier] = MappingProxyType(frozen_row)
        object.__setattr__(self, "tier_confusion", MappingProxyType(frozen_confusion))
        frozen_flips: dict[str, int] = {}
        for key, count in self.condition_flip_counts.items():
            if type(key) is not str or not key.strip():
                raise ContractViolationError(
                    "DecisionFlipAuditResult.condition_flip_counts keys must be non-empty."
                )
            if isinstance(count, bool) or type(count) is not int or count < 0:
                raise ContractViolationError(
                    "DecisionFlipAuditResult.condition_flip_counts values must be >= 0."
                )
            frozen_flips[key] = count
        object.__setattr__(self, "condition_flip_counts", MappingProxyType(frozen_flips))
        object.__setattr__(self, "case_records", tuple(self.case_records))
        if self.flip_detection_auroc is not None:
            auroc = _coerce_finite_contract(self.flip_detection_auroc, "flip_detection_auroc")
            if not (0.0 <= auroc <= 1.0):
                raise ContractViolationError(
                    "DecisionFlipAuditResult.flip_detection_auroc must lie in [0, 1]."
                )
            object.__setattr__(self, "flip_detection_auroc", auroc)
        if self.flip_risk_coverage is not None and not isinstance(
            cast(Any, self.flip_risk_coverage), RiskCoverageResult
        ):
            raise ContractViolationError(
                "DecisionFlipAuditResult.flip_risk_coverage must be a RiskCoverageResult or None."
            )
        object.__setattr__(self, "findings", tuple(self.findings))

    def to_dict(self) -> dict[str, Any]:
        """Serialize the audit result to a strict JSON-safe dictionary."""
        return {
            "policy_name": self.policy_name,
            "n_cases": int(self.n_cases),
            "flip_count": int(self.flip_count),
            "flip_rate": float(self.flip_rate),
            "escalation_count": int(self.escalation_count),
            "escalation_rate": _json_float(self.escalation_rate),
            "deescalation_count": int(self.deescalation_count),
            "deescalation_rate": _json_float(self.deescalation_rate),
            "tier_confusion": {
                ref_tier: {cand: int(count) for cand, count in row.items()}
                for ref_tier, row in self.tier_confusion.items()
            },
            "condition_flip_counts": {
                key: int(count) for key, count in self.condition_flip_counts.items()
            },
            "case_records": [record.to_dict() for record in self.case_records],
            "flip_detection_auroc": _json_float(self.flip_detection_auroc),
            "flip_risk_coverage": (
                self.flip_risk_coverage.to_dict() if self.flip_risk_coverage is not None else None
            ),
            "findings": [finding.to_dict() for finding in self.findings],
        }


def audit_decision_flips(
    reference_metrics: Sequence[Mapping[str, float | None] | InstanceMorphometryResult],
    candidate_metrics: Sequence[Mapping[str, float | None] | InstanceMorphometryResult],
    policy: DecisionPolicy,
    *,
    case_ids: Sequence[str] | None = None,
    uncertainties: Sequence[float] | None = None,
    coverages: Sequence[float] = (0.2, 0.4, 0.6, 0.8, 1.0),
    max_flip_rate_warning: float = 0.10,
    min_flip_auroc_warning: float = 0.65,
) -> DecisionFlipAuditResult:
    """Audit tier flips between reference and candidate metrics under a policy.

    Parameters
    ----------
    reference_metrics, candidate_metrics : Sequence
        Non-empty equal-length sequences of per-case scalar metric mappings
        (``Mapping[str, float | None]``) or ``InstanceMorphometryResult`` values
        for the reference and candidate condition.
    policy : DecisionPolicy
        Declarative ordered first-match decision policy.
    case_ids : Sequence[str] | None, optional
        Optional unique-length case identifiers; defaults to ``"case_0000"``, ...
    uncertainties : Sequence[float] | None, optional
        Optional finite case-level uncertainty scores (higher = less certain).
        When supplied, computes ``flip_detection_auroc`` (when both flipped and
        non-flipped cases exist) and ``flip_risk_coverage`` on flip errors.
    coverages : Sequence[float], optional
        Coverage operating points in ``(0, 1]`` for ``flip_risk_coverage``.
        Defaults to ``(0.2, 0.4, 0.6, 0.8, 1.0)``.
    max_flip_rate_warning : float, optional
        Flip-rate threshold above which ``high_decision_flip_rate`` is emitted.
        Defaults to ``0.10``.
    min_flip_auroc_warning : float, optional
        AUROC threshold below which ``weak_uncertainty_flip_detection`` is
        emitted. Defaults to ``0.65``.

    Returns
    -------
    DecisionFlipAuditResult
        Flip counts and rates, tier confusion, condition flip counts, case
        records, optional uncertainty diagnostics, and findings.
    """
    if not isinstance(cast(Any, policy), DecisionPolicy):
        raise ContractViolationError("policy must be a DecisionPolicy instance.")
    refs = list(reference_metrics)
    cands = list(candidate_metrics)
    n_cases = len(refs)
    if n_cases == 0:
        raise InputError("reference_metrics must contain at least one case.")
    if len(cands) != n_cases:
        raise InputError(
            f"reference_metrics ({n_cases}) and candidate_metrics ({len(cands)}) "
            "must have equal length."
        )

    max_flip_rate = _coerce_unit_interval_option(max_flip_rate_warning, "max_flip_rate_warning")
    min_flip_auroc = _coerce_unit_interval_option(min_flip_auroc_warning, "min_flip_auroc_warning")

    if case_ids is None:
        ids = tuple(f"case_{idx:04d}" for idx in range(n_cases))
    else:
        ids = tuple(case_ids)
        if len(ids) != n_cases:
            raise InputError(
                f"case_ids length ({len(ids)}) must match reference_metrics ({n_cases})."
            )
        for case_id in ids:
            if type(case_id) is not str or not case_id.strip():
                raise InputError("case_ids entries must be non-empty strings.")

    uncertainty_values: tuple[float, ...] | None = None
    if uncertainties is not None:
        raw_uncert = list(uncertainties)
        if len(raw_uncert) != n_cases:
            raise InputError(
                f"uncertainties length ({len(raw_uncert)}) must match reference_metrics "
                f"({n_cases})."
            )
        converted: list[float] = []
        for entry in raw_uncert:
            raw_entry: Any = entry
            if isinstance(raw_entry, bool | np.bool_) or not isinstance(
                raw_entry, int | float | np.integer | np.floating
            ):
                raise InputError(f"uncertainties must contain finite numbers, got {entry!r}.")
            val = float(cast(int | float, raw_entry))
            if not math.isfinite(val):
                raise InputError(f"uncertainties must be finite, got {entry!r}.")
            converted.append(val)
        uncertainty_values = tuple(converted)

    keys_by_rule = _condition_keys(policy)
    all_keys = [key for rule_keys in keys_by_rule for key in rule_keys]
    condition_flip_counts: dict[str, int] = {key: 0 for key in all_keys}
    tier_confusion: dict[str, dict[str, int]] = {}
    records: list[CaseFlipRecord] = []
    flip_count = 0
    escalation_count = 0
    deescalation_count = 0
    missing_seen: set[str] = set()

    for idx in range(n_cases):
        ref_eval = evaluate_decision_policy(refs[idx], policy)
        cand_eval = evaluate_decision_policy(cands[idx], policy)
        missing_seen.update(ref_eval.missing_metrics)
        missing_seen.update(cand_eval.missing_metrics)
        ref_tier = ref_eval.tier
        cand_tier = cand_eval.tier
        flipped = ref_tier != cand_tier
        direction: FlipDirection
        if not flipped:
            direction = "unchanged"
        elif policy.ordered_tiers:
            ref_pos = policy.ordered_tiers.index(ref_tier)
            cand_pos = policy.ordered_tiers.index(cand_tier)
            direction = "escalated" if cand_pos > ref_pos else "deescalated"
        else:
            direction = "changed"
        changed: list[str] = []
        for key in all_keys:
            if ref_eval.condition_outcomes.get(key) != cand_eval.condition_outcomes.get(key):
                changed.append(key)
        changed_tuple = tuple(changed)
        if flipped:
            flip_count += 1
            if direction == "escalated":
                escalation_count += 1
            elif direction == "deescalated":
                deescalation_count += 1
            for key in changed_tuple:
                condition_flip_counts[key] += 1
        tier_confusion.setdefault(ref_tier, {})
        tier_confusion[ref_tier][cand_tier] = tier_confusion[ref_tier].get(cand_tier, 0) + 1
        records.append(
            CaseFlipRecord(
                case_id=ids[idx],
                reference_tier=ref_tier,
                candidate_tier=cand_tier,
                flipped=flipped,
                direction=direction,
                changed_conditions=changed_tuple,
                uncertainty=(uncertainty_values[idx] if uncertainty_values is not None else None),
            )
        )

    flip_auroc: float | None = None
    risk_coverage: RiskCoverageResult | None = None
    if uncertainty_values is not None:
        error_vec = np.array([1 if record.flipped else 0 for record in records], dtype=np.int64)
        score_vec = np.asarray(uncertainty_values, dtype=np.float64)
        n_flipped = int(np.sum(error_vec))
        if 0 < n_flipped < n_cases:
            flip_auroc = float(tie_aware_auroc(error_vec, score_vec))
        risk_coverage = risk_coverage_curve(
            score_vec, error_vec.astype(np.float64), coverages=coverages
        )

    flip_rate = flip_count / n_cases
    findings: list[Finding] = []
    if flip_rate > max_flip_rate:
        findings.append(
            Finding(
                code="high_decision_flip_rate",
                severity="warning",
                message=(
                    f"Decision flip rate {flip_rate:.3f} ({flip_count}/{n_cases}) exceeds "
                    f"warning threshold {max_flip_rate:.3f} under policy {policy.name!r}."
                ),
            )
        )
    if missing_seen:
        findings.append(
            Finding(
                code="missing_policy_metrics",
                severity="warning",
                message=(
                    f"Policy {policy.name!r} metrics missing in one or more cases: "
                    f"{', '.join(sorted(missing_seen))}; missing conditions evaluate to False."
                ),
            )
        )
    if flip_auroc is not None and flip_auroc < min_flip_auroc:
        findings.append(
            Finding(
                code="weak_uncertainty_flip_detection",
                severity="warning",
                message=(
                    f"Uncertainty flip-detection AUROC {flip_auroc:.3f} is below warning "
                    f"threshold {min_flip_auroc:.3f} under policy {policy.name!r}."
                ),
            )
        )

    escalation_rate = (escalation_count / n_cases) if policy.ordered_tiers else None
    deescalation_rate = (deescalation_count / n_cases) if policy.ordered_tiers else None
    frozen_confusion = MappingProxyType(
        {ref_tier: MappingProxyType(dict(row)) for ref_tier, row in tier_confusion.items()}
    )
    return DecisionFlipAuditResult(
        policy_name=policy.name,
        n_cases=n_cases,
        flip_count=flip_count,
        flip_rate=float(flip_rate),
        escalation_count=escalation_count,
        escalation_rate=escalation_rate,
        deescalation_count=deescalation_count,
        deescalation_rate=deescalation_rate,
        tier_confusion=frozen_confusion,
        condition_flip_counts=MappingProxyType(condition_flip_counts),
        case_records=tuple(records),
        flip_detection_auroc=flip_auroc,
        flip_risk_coverage=risk_coverage,
        findings=tuple(findings),
    )
