# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import itertools
import json
from dataclasses import replace
from types import MappingProxyType
from typing import Any

import numpy as np
import pytest

from pynumbra.analysis import (
    CaseFlipRecord,
    DecisionEvaluation,
    DecisionFlipAuditResult,
    DecisionPolicy,
    DecisionTierRule,
    ThresholdCondition,
    audit_decision_flips,
    evaluate_decision_policy,
)
from pynumbra.analysis.interventions import perturb_mask_mm
from pynumbra.analysis.uncertainty import RiskCoverageResult
from pynumbra.core import SpatialGeometry, SpatialImage, analyze_mask_instances
from pynumbra.errors import ContractViolationError, InputError


def _audit_policy() -> DecisionPolicy:
    return DecisionPolicy(
        name="triage_policy",
        rules=(
            DecisionTierRule(
                "critical",
                (
                    ThresholdCondition("primary_metric", ">=", 8.0),
                    ThresholdCondition("volume_cc", ">=", 10.0),
                ),
                logic="all",
            ),
            DecisionTierRule(
                "elevated",
                (ThresholdCondition("secondary_metric", ">=", 5.0),),
                logic="all",
            ),
            DecisionTierRule(
                "watch",
                (ThresholdCondition("count_metric", "==", 2.0),),
                logic="all",
            ),
        ),
        default_tier="routine",
        ordered_tiers=("routine", "watch", "elevated", "critical"),
    )


def _case(
    primary: float,
    volume: float,
    secondary: float,
    count: float,
) -> dict[str, float | None]:
    return {
        "primary_metric": primary,
        "volume_cc": volume,
        "secondary_metric": secondary,
        "count_metric": count,
    }


def _audit_cases() -> tuple[list[dict[str, float | None]], list[dict[str, float | None]]]:
    refs = [
        _case(9.0, 12.0, 1.0, 0.0),
        _case(1.0, 1.0, 1.0, 0.0),
        _case(1.0, 1.0, 1.0, 2.0),
        _case(9.0, 12.0, 1.0, 0.0),
        _case(1.0, 1.0, 1.0, 0.0),
    ]
    cands = [
        _case(9.0, 4.0, 1.0, 0.0),
        _case(1.0, 1.0, 6.0, 0.0),
        _case(9.0, 11.0, 1.0, 2.0),
        _case(9.0, 12.0, 1.0, 0.0),
        _case(9.0, 12.0, 1.0, 0.0),
    ]
    return refs, cands


def _evaluate_mask(arr: np.ndarray, geom: SpatialGeometry) -> SpatialImage:
    return SpatialImage(array=arr, geometry=geom, intensity_unit="mask")


def test_threshold_condition_operators_and_margins() -> None:
    cases: list[tuple[str, float, float, bool, float]] = [
        ("<", 5.0, 3.0, True, 2.0),
        ("<", 5.0, 5.0, False, 0.0),
        ("<", 5.0, 7.0, False, -2.0),
        ("<=", 5.0, 5.0, True, 0.0),
        ("<=", 5.0, 6.0, False, -1.0),
        (">", 5.0, 6.0, True, 1.0),
        (">", 5.0, 5.0, False, 0.0),
        (">", 5.0, 4.0, False, -1.0),
        (">=", 5.0, 5.0, True, 0.0),
        (">=", 5.0, 4.0, False, -1.0),
        ("==", 5.0, 5.0, True, 0.0),
        ("==", 5.0, 6.0, False, -1.0),
        ("==", 5.0, 3.0, False, -2.0),
    ]
    for op, value, observed, expected_passed, expected_margin in cases:
        condition = ThresholdCondition("metric", op, value)  # type: ignore[arg-type]
        passed, margin = condition.evaluate(observed)
        assert passed is expected_passed
        assert margin == pytest.approx(expected_margin)

    condition = ThresholdCondition("metric", ">=", 2.0)
    assert condition.evaluate(3) == (True, 1.0)
    passed_np, margin_np = condition.evaluate(np.float64(1.5))
    assert passed_np is False
    assert margin_np == pytest.approx(-0.5)
    assert condition.evaluate(None) == (None, None)
    for nonfinite in (float("nan"), float("inf"), float("-inf")):
        assert condition.evaluate(nonfinite) == (None, None)
    with pytest.raises(ContractViolationError):
        condition.evaluate(True)
    with pytest.raises(ContractViolationError):
        condition.evaluate("3")  # type: ignore[arg-type]
    with pytest.raises(ContractViolationError):
        condition.evaluate([3])  # type: ignore[arg-type]

    assert ThresholdCondition("x", ">=", 2).value == 2.0
    assert ThresholdCondition("x", ">=", np.int64(2)).value == 2.0  # type: ignore[arg-type]
    with pytest.raises(ContractViolationError):
        ThresholdCondition("", ">", 1.0)
    with pytest.raises(ContractViolationError):
        ThresholdCondition("   ", ">", 1.0)
    with pytest.raises(ContractViolationError):
        ThresholdCondition(1, ">", 1.0)  # type: ignore[arg-type]
    with pytest.raises(ContractViolationError):
        ThresholdCondition("x", "!=", 1.0)  # type: ignore[arg-type]
    for bad_value in (float("nan"), float("inf"), True, "1.0"):
        with pytest.raises(ContractViolationError):
            ThresholdCondition("x", ">", bad_value)  # type: ignore[arg-type]


def test_rule_and_policy_validation() -> None:
    first = ThresholdCondition("a", ">=", 1.0)
    second = ThresholdCondition("b", ">=", 1.0)
    all_rule = DecisionTierRule("high", (first,), logic="all")
    assert all_rule.conditions == (first,)
    any_rule = DecisionTierRule("either", (first, second), logic="any")
    assert any_rule.logic == "any"
    with pytest.raises(ContractViolationError):
        DecisionTierRule("", (first,))
    with pytest.raises(ContractViolationError):
        DecisionTierRule("high", ())
    with pytest.raises(ContractViolationError):
        DecisionTierRule("high", ("not a condition",))  # type: ignore[arg-type]
    with pytest.raises(ContractViolationError):
        DecisionTierRule("high", (first, ThresholdCondition("a", "<", 5.0)))
    with pytest.raises(ContractViolationError):
        DecisionTierRule("high", (first,), logic="xor")  # type: ignore[arg-type]

    policy = DecisionPolicy(
        "p", (all_rule, any_rule), "low", ordered_tiers=("low", "high", "either")
    )
    assert policy.rules == (all_rule, any_rule)
    assert policy.ordered_tiers == ("low", "high", "either")
    unordered = DecisionPolicy("p2", (all_rule,), "low")
    assert unordered.ordered_tiers == ()
    with pytest.raises(ContractViolationError):
        DecisionPolicy("", (), "low")
    with pytest.raises(ContractViolationError):
        DecisionPolicy("p", ("not a rule",), "low")  # type: ignore[arg-type]
    with pytest.raises(ContractViolationError):
        DecisionPolicy("p", (all_rule, DecisionTierRule("high", (second,))), "low")
    with pytest.raises(ContractViolationError):
        DecisionPolicy("p", (all_rule,), "")
    with pytest.raises(ContractViolationError):
        DecisionPolicy("p", (all_rule,), "low", ordered_tiers=("low", ""))
    with pytest.raises(ContractViolationError):
        DecisionPolicy("p", (all_rule,), "low", ordered_tiers=("low", "low", "high"))
    with pytest.raises(ContractViolationError):
        DecisionPolicy("p", (all_rule,), "low", ordered_tiers=("high",))
    with pytest.raises(ContractViolationError):
        DecisionPolicy("p", (all_rule,), "default", ordered_tiers=("high", "other"))


def test_evaluate_decision_policy_tiers_margins_and_missing() -> None:
    duplicate_policy = DecisionPolicy(
        name="dup_policy",
        rules=(
            DecisionTierRule(
                "high",
                (
                    ThresholdCondition("score", ">=", 8.0),
                    ThresholdCondition("bulk", ">=", 10.0),
                ),
                logic="all",
            ),
            DecisionTierRule("mid", (ThresholdCondition("score", ">=", 5.0),), logic="all"),
        ),
        default_tier="low",
        ordered_tiers=("low", "mid", "high"),
    )

    top = evaluate_decision_policy({"score": 9, "bulk": 12, "ignored": 5}, duplicate_policy)
    assert top.tier == "high"
    assert top.matched_rule_index == 0
    assert isinstance(top.condition_outcomes, MappingProxyType)
    assert isinstance(top.condition_margins, MappingProxyType)
    assert dict(top.condition_outcomes) == {"high.score": True, "bulk": True, "mid.score": True}
    assert dict(top.condition_margins) == pytest.approx(
        {"high.score": 1.0, "bulk": 2.0, "mid.score": 4.0}
    )
    assert top.missing_metrics == ()

    middle = evaluate_decision_policy({"score": 6.0, "bulk": 1.0}, duplicate_policy)
    assert middle.tier == "mid"
    assert middle.matched_rule_index == 1
    assert dict(middle.condition_outcomes) == {
        "high.score": False,
        "bulk": False,
        "mid.score": True,
    }
    assert dict(middle.condition_margins) == pytest.approx(
        {"high.score": -2.0, "bulk": -9.0, "mid.score": 1.0}
    )

    missing_score = evaluate_decision_policy({"score": None, "bulk": 12.0}, duplicate_policy)
    assert missing_score.tier == "low"
    assert missing_score.matched_rule_index is None
    assert dict(missing_score.condition_outcomes) == {
        "high.score": False,
        "bulk": True,
        "mid.score": False,
    }
    assert missing_score.condition_margins["high.score"] is None
    assert missing_score.condition_margins["mid.score"] is None
    assert missing_score.condition_margins["bulk"] == pytest.approx(2.0)
    assert missing_score.missing_metrics == ("score",)
    for nonfinite in (float("nan"), float("inf")):
        same = evaluate_decision_policy({"score": nonfinite, "bulk": 12.0}, duplicate_policy)
        assert same.tier == "low"
        assert same.missing_metrics == ("score",)

    missing_bulk = evaluate_decision_policy({"score": 9.0}, duplicate_policy)
    assert missing_bulk.tier == "mid"
    assert missing_bulk.matched_rule_index == 1
    assert missing_bulk.missing_metrics == ("bulk",)
    assert missing_bulk.condition_outcomes["bulk"] is False

    nothing = evaluate_decision_policy({}, duplicate_policy)
    assert nothing.tier == "low"
    assert nothing.matched_rule_index is None
    assert nothing.missing_metrics == ("bulk", "score")
    assert all(value is None for value in nothing.condition_margins.values())

    json.dumps(top.to_dict(), allow_nan=False)
    missing_payload = json.loads(json.dumps(missing_score.to_dict(), allow_nan=False))
    assert missing_payload["condition_margins"]["high.score"] is None
    assert missing_payload["missing_metrics"] == ["score"]

    for bad_metrics in (
        {"score": True, "bulk": 12.0},
        {"score": "9", "bulk": 12.0},
        {"score": [9], "bulk": 12.0},
    ):
        with pytest.raises(ContractViolationError):
            evaluate_decision_policy(bad_metrics, duplicate_policy)  # type: ignore[arg-type]
    with pytest.raises(ContractViolationError):
        evaluate_decision_policy([("score", 9)], duplicate_policy)  # type: ignore[arg-type]
    with pytest.raises(ContractViolationError):
        evaluate_decision_policy({"score": 9}, object())  # type: ignore[arg-type]

    any_policy = DecisionPolicy(
        name="any_policy",
        rules=(
            DecisionTierRule(
                "flag",
                (
                    ThresholdCondition("a", ">", 1.0),
                    ThresholdCondition("b", ">", 1.0),
                ),
                logic="any",
            ),
        ),
        default_tier="none",
    )
    flagged = evaluate_decision_policy({"a": 0.5, "b": 2.0}, any_policy)
    assert flagged.tier == "flag"
    assert flagged.matched_rule_index == 0
    assert dict(flagged.condition_outcomes) == {"a": False, "b": True}
    assert dict(flagged.condition_margins) == pytest.approx({"a": -0.5, "b": 1.0})
    not_flagged = evaluate_decision_policy({"a": 0.5, "b": 0.5}, any_policy)
    assert not_flagged.tier == "none"
    assert not_flagged.matched_rule_index is None
    assert dict(not_flagged.condition_outcomes) == {"a": False, "b": False}
    missing_b = evaluate_decision_policy({"a": 0.5}, any_policy)
    assert missing_b.tier == "none"
    assert dict(missing_b.condition_outcomes) == {"a": False, "b": False}
    assert missing_b.condition_margins["b"] is None
    assert missing_b.missing_metrics == ("b",)

    empty_policy = DecisionPolicy("empty", (), "only")
    default = evaluate_decision_policy({}, empty_policy)
    assert default.tier == "only"
    assert default.matched_rule_index is None
    assert dict(default.condition_outcomes) == {}
    assert dict(default.condition_margins) == {}
    assert default.missing_metrics == ()
    json.dumps(default.to_dict(), allow_nan=False)

    geom = SpatialGeometry(shape=(6, 9, 9), affine=np.eye(4))
    arr = np.zeros((6, 9, 9), dtype=np.bool_)
    arr[1:3, 1:3, 1:3] = True
    arr[1:3, 6:8, 6:8] = True
    morph = analyze_mask_instances(_evaluate_mask(arr, geom))
    assert morph.instance_count == 2
    morph_policy = DecisionPolicy(
        name="morph_policy",
        rules=(
            DecisionTierRule(
                "multi",
                (
                    ThresholdCondition("instance_count", ">=", 2.0),
                    ThresholdCondition("total_volume_cc", ">", 0.01),
                ),
                logic="all",
            ),
        ),
        default_tier="single",
        ordered_tiers=("single", "multi"),
    )
    morph_eval = evaluate_decision_policy(morph, morph_policy)
    assert morph_eval.tier == "multi"
    assert morph_eval.matched_rule_index == 0
    assert dict(morph_eval.condition_outcomes) == {
        "instance_count": True,
        "total_volume_cc": True,
    }
    assert morph_eval.condition_margins["instance_count"] == pytest.approx(0.0)
    assert morph_eval.condition_margins["total_volume_cc"] == pytest.approx(0.006)


def test_decision_evaluation_and_case_flip_record_validation() -> None:
    valid_eval = DecisionEvaluation(
        tier="high",
        matched_rule_index=0,
        condition_outcomes={"a": True, "b": None},
        condition_margins={"a": 1.0, "b": None},
        missing_metrics=("b",),
    )
    assert isinstance(valid_eval.condition_outcomes, MappingProxyType)
    payload = json.loads(json.dumps(valid_eval.to_dict(), allow_nan=False))
    assert payload["condition_outcomes"] == {"a": True, "b": None}
    assert payload["condition_margins"] == {"a": 1.0, "b": None}
    assert payload["missing_metrics"] == ["b"]
    invalid_eval: list[dict[str, Any]] = [
        {"tier": ""},
        {"matched_rule_index": -1},
        {"matched_rule_index": True},
        {"matched_rule_index": 1.5},
        {"condition_outcomes": {"": True}},
        {"condition_outcomes": {1: True}},
        {"condition_margins": {"": 1.0}},
        {"condition_margins": {"a": float("nan")}},
        {"condition_margins": {"a": float("inf")}},
        {"condition_margins": {"a": True}},
        {"missing_metrics": ("",)},
        {"missing_metrics": (1,)},
    ]
    for override in invalid_eval:
        with pytest.raises(ContractViolationError):
            replace(valid_eval, **override)
    default_eval = replace(valid_eval, matched_rule_index=None)
    assert default_eval.to_dict()["matched_rule_index"] is None

    unchanged = CaseFlipRecord("case_1", "low", "low", False, "unchanged", (), None)
    assert unchanged.to_dict() == {
        "case_id": "case_1",
        "reference_tier": "low",
        "candidate_tier": "low",
        "flipped": False,
        "direction": "unchanged",
        "changed_conditions": [],
        "uncertainty": None,
    }
    flipped = CaseFlipRecord("case_2", "low", "high", True, "escalated", ("score",), 0.4)
    assert isinstance(flipped.changed_conditions, tuple)
    flipped_payload = json.loads(json.dumps(flipped.to_dict(), allow_nan=False))
    assert flipped_payload["changed_conditions"] == ["score"]
    assert flipped_payload["uncertainty"] == pytest.approx(0.4)

    invalid_flips: list[dict[str, Any]] = [
        {"case_id": ""},
        {"case_id": "   "},
        {"case_id": 1},
        {"reference_tier": ""},
        {"candidate_tier": ""},
        {"flipped": False},
        {"direction": "unchanged"},
        {"direction": "sideways"},
        {"changed_conditions": ("",)},
        {"changed_conditions": (1,)},
        {"uncertainty": float("nan")},
        {"uncertainty": float("inf")},
        {"uncertainty": True},
        {"uncertainty": "0.4"},
    ]
    for override in invalid_flips:
        with pytest.raises(ContractViolationError):
            replace(flipped, **override)
    with pytest.raises(ContractViolationError):
        replace(unchanged, direction="changed")
    with pytest.raises(ContractViolationError):
        replace(unchanged, flipped=True)
    with pytest.raises(ContractViolationError):
        replace(unchanged, candidate_tier="high")
    bounded = CaseFlipRecord("case_3", "low", "high", True, "changed", (), None)
    assert bounded.to_dict()["direction"] == "changed"


def test_audit_decision_flips_full_ordered_policy() -> None:
    policy = _audit_policy()
    refs, cands = _audit_cases()
    result = audit_decision_flips(
        refs,
        cands,
        policy,
        case_ids=["c1", "c2", "c3", "c4", "c5"],
        uncertainties=[0.9, 0.8, 0.3, 0.1, 0.7],
    )
    assert isinstance(result, DecisionFlipAuditResult)
    assert result.policy_name == "triage_policy"
    assert result.n_cases == 5
    assert result.flip_count == 4
    assert result.flip_rate == pytest.approx(0.8)
    assert result.escalation_count == 3
    assert result.escalation_rate == pytest.approx(0.6)
    assert result.deescalation_count == 1
    assert result.deescalation_rate == pytest.approx(0.2)
    confusion = {tier: dict(row) for tier, row in result.tier_confusion.items()}
    assert confusion == {
        "critical": {"routine": 1, "critical": 1},
        "routine": {"elevated": 1, "critical": 1},
        "watch": {"critical": 1},
    }
    assert dict(result.condition_flip_counts) == {
        "primary_metric": 2,
        "volume_cc": 3,
        "secondary_metric": 1,
        "count_metric": 0,
    }
    assert result.flip_detection_auroc == pytest.approx(1.0)
    coverage = result.flip_risk_coverage
    assert isinstance(coverage, RiskCoverageResult)
    assert coverage.coverages == (0.2, 0.4, 0.6, 0.8, 1.0)
    expected_risks = (0.0, 0.5, 2.0 / 3.0, 0.75, 0.8)
    assert coverage.risks == pytest.approx(expected_risks)
    assert coverage.n_samples == 5
    expected_aurc = sum(
        0.5 * (low + high) * 0.2 for low, high in itertools.pairwise(expected_risks)
    )
    assert coverage.aurc == pytest.approx(expected_aurc)

    records = result.case_records
    assert [record.case_id for record in records] == ["c1", "c2", "c3", "c4", "c5"]
    assert [record.reference_tier for record in records] == [
        "critical",
        "routine",
        "watch",
        "critical",
        "routine",
    ]
    assert [record.candidate_tier for record in records] == [
        "routine",
        "elevated",
        "critical",
        "critical",
        "critical",
    ]
    assert [record.flipped for record in records] == [True, True, True, False, True]
    assert [record.direction for record in records] == [
        "deescalated",
        "escalated",
        "escalated",
        "unchanged",
        "escalated",
    ]
    assert records[0].changed_conditions == ("volume_cc",)
    assert records[1].changed_conditions == ("secondary_metric",)
    assert records[2].changed_conditions == ("primary_metric", "volume_cc")
    assert records[3].changed_conditions == ()
    assert records[4].changed_conditions == ("primary_metric", "volume_cc")
    assert [record.uncertainty for record in records] == pytest.approx([0.9, 0.8, 0.3, 0.1, 0.7])
    assert [finding.code for finding in result.findings] == ["high_decision_flip_rate"]
    assert result.findings[0].severity == "warning"

    payload = json.loads(json.dumps(result.to_dict(), allow_nan=False))
    assert payload["flip_rate"] == pytest.approx(0.8)
    assert payload["tier_confusion"]["critical"] == {"routine": 1, "critical": 1}
    assert payload["flip_risk_coverage"]["n_samples"] == 5
    assert payload["flip_detection_auroc"] == pytest.approx(1.0)
    assert payload["case_records"][0]["changed_conditions"] == ["volume_cc"]


def test_audit_unordered_policy_default_ids_and_optional_fields() -> None:
    policy = _audit_policy()
    unordered = DecisionPolicy("unordered", policy.rules, "routine")
    refs, cands = _audit_cases()
    result = audit_decision_flips(refs, cands, unordered)
    assert result.policy_name == "unordered"
    assert [record.case_id for record in result.case_records] == [
        "case_0000",
        "case_0001",
        "case_0002",
        "case_0003",
        "case_0004",
    ]
    assert result.flip_count == 4
    assert result.flip_rate == pytest.approx(0.8)
    assert result.escalation_count == 0
    assert result.escalation_rate is None
    assert result.deescalation_count == 0
    assert result.deescalation_rate is None
    assert [record.direction for record in result.case_records] == [
        "changed",
        "changed",
        "changed",
        "unchanged",
        "changed",
    ]
    assert result.flip_detection_auroc is None
    assert result.flip_risk_coverage is None
    assert all(record.uncertainty is None for record in result.case_records)
    payload = json.loads(json.dumps(result.to_dict(), allow_nan=False))
    assert payload["escalation_rate"] is None
    assert payload["deescalation_rate"] is None
    assert payload["flip_detection_auroc"] is None
    assert payload["flip_risk_coverage"] is None


def test_audit_findings_and_uncertainty_edge_cases() -> None:
    policy = _audit_policy()
    refs, cands = _audit_cases()

    weak = audit_decision_flips(refs, cands, policy, uncertainties=[0.05, 0.1, 0.2, 0.9, 0.15])
    assert weak.flip_detection_auroc == pytest.approx(0.0)
    assert sorted(finding.code for finding in weak.findings) == [
        "high_decision_flip_rate",
        "weak_uncertainty_flip_detection",
    ]
    assert weak.flip_risk_coverage is not None
    assert weak.flip_risk_coverage.risks == pytest.approx((1.0, 1.0, 1.0, 1.0, 0.8))
    assert weak.flip_risk_coverage.aurc == pytest.approx(0.78)

    all_flipped = audit_decision_flips(refs[:2], cands[:2], policy, uncertainties=[0.9, 0.8])
    assert all_flipped.flip_count == 2
    assert all_flipped.flip_rate == 1.0
    assert all_flipped.flip_detection_auroc is None
    assert all_flipped.flip_risk_coverage is not None
    assert all_flipped.flip_risk_coverage.risks == pytest.approx((1.0, 1.0, 1.0, 1.0, 1.0))
    assert [finding.code for finding in all_flipped.findings] == ["high_decision_flip_rate"]

    no_flips = audit_decision_flips(refs[:2], refs[:2], policy, uncertainties=[0.9, 0.1])
    assert no_flips.flip_count == 0
    assert no_flips.flip_rate == 0.0
    assert no_flips.flip_detection_auroc is None
    assert no_flips.flip_risk_coverage is not None
    assert no_flips.flip_risk_coverage.risks == pytest.approx((0.0, 0.0, 0.0, 0.0, 0.0))
    assert no_flips.findings == ()

    missing_refs: list[dict[str, float | None]] = [
        {"primary_metric": 9.0, "volume_cc": 12.0, "count_metric": 0.0},
        {"primary_metric": 9.0, "volume_cc": 12.0, "count_metric": 0.0},
    ]
    missing_cands: list[dict[str, float | None]] = [
        {"primary_metric": 9.0, "volume_cc": 12.0, "count_metric": 0.0},
        {"primary_metric": 1.0, "volume_cc": 1.0, "count_metric": 0.0},
    ]
    missing = audit_decision_flips(missing_refs, missing_cands, policy)
    assert missing.flip_count == 1
    assert missing.flip_rate == pytest.approx(0.5)
    assert sorted(finding.code for finding in missing.findings) == [
        "high_decision_flip_rate",
        "missing_policy_metrics",
    ]
    missing_finding = next(
        finding for finding in missing.findings if finding.code == "missing_policy_metrics"
    )
    assert "secondary_metric" in missing_finding.message
    assert missing.case_records[1].direction == "deescalated"
    assert missing.case_records[1].changed_conditions == ("primary_metric", "volume_cc")

    boundary = audit_decision_flips(
        refs,
        cands,
        policy,
        uncertainties=[0.9, 0.8, 0.3, 0.1, 0.7],
        max_flip_rate_warning=0.8,
        min_flip_auroc_warning=1.0,
    )
    assert boundary.findings == ()

    custom_cov = audit_decision_flips(
        refs,
        cands,
        policy,
        uncertainties=[0.9, 0.8, 0.3, 0.1, 0.7],
        coverages=(0.5, 1.0),
    )
    assert custom_cov.flip_risk_coverage is not None
    assert custom_cov.flip_risk_coverage.coverages == (0.5, 1.0)
    assert custom_cov.flip_risk_coverage.risks == pytest.approx((2.0 / 3.0, 0.8))


def test_audit_input_validation() -> None:
    policy = _audit_policy()
    refs, cands = _audit_cases()
    with pytest.raises(ContractViolationError):
        audit_decision_flips(refs, cands, object())  # type: ignore[arg-type]
    with pytest.raises(InputError):
        audit_decision_flips([], [], policy)
    with pytest.raises(InputError):
        audit_decision_flips(refs, cands[:2], policy)
    with pytest.raises(InputError):
        audit_decision_flips(refs, cands, policy, case_ids=["a"])
    with pytest.raises(InputError):
        audit_decision_flips(refs, cands, policy, case_ids=["a", "b", "c", "d", ""])
    with pytest.raises(InputError):
        audit_decision_flips(refs, cands, policy, case_ids=["a", "b", "c", "d", 5])  # type: ignore[list-item]
    with pytest.raises(InputError):
        audit_decision_flips(refs, cands, policy, uncertainties=[0.1, 0.2])
    for bad_uncertainty in (
        [float("nan")] * 5,
        [float("inf")] * 5,
        [True] * 5,
        ["0.1"] * 5,
    ):
        with pytest.raises(InputError):
            audit_decision_flips(refs, cands, policy, uncertainties=bad_uncertainty)  # type: ignore[arg-type]
    for bad_option in (-0.1, 1.1, float("nan"), float("inf"), True, "0.5"):
        with pytest.raises(InputError):
            audit_decision_flips(refs, cands, policy, max_flip_rate_warning=bad_option)  # type: ignore[arg-type]
        with pytest.raises(InputError):
            audit_decision_flips(refs, cands, policy, min_flip_auroc_warning=bad_option)  # type: ignore[arg-type]
    good_uncertainties = [0.1, 0.2, 0.3, 0.4, 0.5]
    with pytest.raises(ContractViolationError):
        audit_decision_flips(
            refs, cands, policy, uncertainties=good_uncertainties, coverages=(0.0,)
        )
    with pytest.raises(ContractViolationError):
        audit_decision_flips(refs, cands, policy, uncertainties=good_uncertainties, coverages=())
    with pytest.raises(ContractViolationError):
        audit_decision_flips([object()], [object()], policy)  # type: ignore[list-item]


def test_audit_result_dataclass_validation() -> None:
    policy = _audit_policy()
    refs, cands = _audit_cases()
    valid = audit_decision_flips(
        refs,
        cands,
        policy,
        case_ids=["c1", "c2", "c3", "c4", "c5"],
        uncertainties=[0.9, 0.8, 0.3, 0.1, 0.7],
    )
    invalid_audit: list[dict[str, Any]] = [
        {"policy_name": ""},
        {"n_cases": 0},
        {"n_cases": True},
        {"n_cases": 1.5},
        {"flip_count": -1},
        {"flip_count": 6},
        {"flip_count": True},
        {"flip_rate": float("nan")},
        {"flip_rate": float("inf")},
        {"flip_rate": True},
        {"escalation_count": -1},
        {"escalation_count": True},
        {"deescalation_count": -1},
        {"escalation_rate": -0.1},
        {"escalation_rate": 1.5},
        {"escalation_rate": float("nan")},
        {"escalation_rate": True},
        {"deescalation_rate": -0.1},
        {"deescalation_rate": 1.2},
        {"deescalation_rate": float("inf")},
        {"tier_confusion": {"": {"a": 1}}},
        {"tier_confusion": {"a": {"": 1}}},
        {"tier_confusion": {"a": {"b": -1}}},
        {"tier_confusion": {"a": {"b": True}}},
        {"condition_flip_counts": {"": 1}},
        {"condition_flip_counts": {"a": -1}},
        {"condition_flip_counts": {"a": True}},
        {"flip_detection_auroc": -0.1},
        {"flip_detection_auroc": 1.1},
        {"flip_detection_auroc": float("nan")},
        {"flip_detection_auroc": True},
        {"flip_risk_coverage": object()},
    ]
    for override in invalid_audit:
        with pytest.raises(ContractViolationError):
            replace(valid, **override)

    stripped = replace(
        valid,
        escalation_rate=None,
        deescalation_rate=None,
        flip_detection_auroc=None,
        flip_risk_coverage=None,
        findings=(),
        case_records=(),
        tier_confusion={},
        condition_flip_counts={},
    )
    assert isinstance(stripped.tier_confusion, MappingProxyType)
    assert stripped.case_records == ()
    payload = json.loads(json.dumps(stripped.to_dict(), allow_nan=False))
    assert payload["escalation_rate"] is None
    assert payload["case_records"] == []
    assert payload["flip_risk_coverage"] is None
    assert payload["findings"] == []

    custom = replace(valid, tier_confusion={"critical": {"critical": 2}})
    assert custom.to_dict()["tier_confusion"] == {"critical": {"critical": 2}}
    assert custom.to_dict()["flip_count"] == 4


def test_end_to_end_perturb_mask_to_decision_flip_audit() -> None:
    geom = SpatialGeometry(shape=(7, 15, 15), affine=np.diag([3.0, 1.0, 1.0, 1.0]))
    arr = np.zeros((7, 15, 15), dtype=np.bool_)
    arr[3, 3:5, 3:5] = True
    arr[3, 9:11, 3:5] = True
    mask = _evaluate_mask(arr, geom)

    baseline_result = analyze_mask_instances(mask)
    assert baseline_result.instance_count == 2
    assert baseline_result.total_volume_cc == pytest.approx(8 * 3.0 / 1000.0)

    dilated = perturb_mask_mm(mask, mode="dilate", radius_mm=2.0)
    assert dilated.mode == "dilate"
    assert dilated.perturbed_mask.geometry.shape == geom.shape
    candidate_result = analyze_mask_instances(dilated.perturbed_mask)
    assert candidate_result.instance_count == 1

    policy = DecisionPolicy(
        name="component_policy",
        rules=(
            DecisionTierRule(
                "multi_instance",
                (ThresholdCondition("instance_count", ">=", 2.0),),
                logic="all",
            ),
        ),
        default_tier="single_instance",
        ordered_tiers=("single_instance", "multi_instance"),
    )
    audit = audit_decision_flips(
        [baseline_result],
        [candidate_result],
        policy,
        case_ids=["case_001"],
        uncertainties=[0.8],
    )
    assert audit.n_cases == 1
    assert audit.flip_count == 1
    assert audit.flip_rate == 1.0
    assert audit.escalation_count == 0
    assert audit.deescalation_count == 1
    assert audit.escalation_rate == 0.0
    assert audit.deescalation_rate == 1.0
    assert audit.flip_detection_auroc is None
    assert audit.flip_risk_coverage is not None
    record = audit.case_records[0]
    assert record.reference_tier == "multi_instance"
    assert record.candidate_tier == "single_instance"
    assert record.direction == "deescalated"
    assert record.changed_conditions == ("instance_count",)
    assert record.uncertainty == pytest.approx(0.8)
    assert "high_decision_flip_rate" in [finding.code for finding in audit.findings]
    payload = json.loads(json.dumps(audit.to_dict(), allow_nan=False))
    assert payload["flip_rate"] == 1.0
