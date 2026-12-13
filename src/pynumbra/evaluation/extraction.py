# SPDX-License-Identifier: Apache-2.0
"""Evidence-grounded structured extraction auditing and citation verification."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from pynumbra.core.findings import Finding
from pynumbra.core.text import ClaimValue, ClinicalDocument, ExtractedClaim, ExtractionRecord
from pynumbra.errors import ContractViolationError, InputError

__all__ = [
    "ExtractionAuditResult",
    "FieldAuditMetrics",
    "evaluate_structured_extraction",
]


@dataclass(frozen=True)
class FieldAuditMetrics:
    """Per-field accuracy, abstention, and citation-grounding statistics.

    Attributes
    ----------
    field_name : str
        Evaluated structured field name.
    weight : float
        Non-negative severity weight assigned to this field.
    n_cases : int
        Total evaluated cases containing this field in reference annotations.
    n_answered : int
        Number of cases where the model provided a non-abstained claim.
    n_abstained : int
        Number of cases where the model explicitly abstained or omitted the field.
    n_correct : int
        Total cases matching reference ground truth (answered match or valid abstention).
    n_verified_grounded : int
        Non-abstained claims with at least one verified span and zero hallucinated spans.
    n_unsupported : int
        Non-abstained claims with zero verified supporting spans.
    n_spans_total : int
        Total evidence spans cited across cases for this field.
    n_spans_hallucinated : int
        Cited spans referencing unknown documents or failing character-span verification.
    accuracy : float
        Overall exact accuracy (``n_correct / n_cases``).
    selective_accuracy : float | None
        Accuracy among answered claims, or ``None`` if ``n_answered == 0``.
    abstention_rate : float
        Fraction of cases abstained (``n_abstained / n_cases``).
    grounding_rate : float | None
        Fraction of answered claims that are strictly evidence-grounded.
    hallucination_rate : float | None
        Fraction of cited spans failing verification, or ``None`` if ``n_spans_total == 0``.
    """

    field_name: str
    weight: float
    n_cases: int
    n_answered: int
    n_abstained: int
    n_correct: int
    n_verified_grounded: int
    n_unsupported: int
    n_spans_total: int
    n_spans_hallucinated: int
    accuracy: float
    selective_accuracy: float | None
    abstention_rate: float
    grounding_rate: float | None
    hallucination_rate: float | None

    def to_dict(self) -> dict[str, Any]:
        """Serialize field audit metrics to a strict JSON dictionary."""
        return {
            "field_name": self.field_name,
            "weight": self.weight,
            "n_cases": self.n_cases,
            "n_answered": self.n_answered,
            "n_abstained": self.n_abstained,
            "n_correct": self.n_correct,
            "n_verified_grounded": self.n_verified_grounded,
            "n_unsupported": self.n_unsupported,
            "n_spans_total": self.n_spans_total,
            "n_spans_hallucinated": self.n_spans_hallucinated,
            "accuracy": self.accuracy,
            "selective_accuracy": self.selective_accuracy,
            "abstention_rate": self.abstention_rate,
            "grounding_rate": self.grounding_rate,
            "hallucination_rate": self.hallucination_rate,
        }


@dataclass(frozen=True)
class ExtractionAuditResult:
    """Cohort-level extraction accuracy and citation-provenance audit summary."""

    n_records: int
    n_claims_evaluated: int
    exact_accuracy: float
    severity_weighted_accuracy: float
    selective_accuracy: float | None
    abstention_rate: float
    evidence_grounding_rate: float | None
    unsupported_claim_rate: float | None
    hallucinated_citation_rate: float | None
    field_metrics: Mapping[str, FieldAuditMetrics]
    findings: tuple[Finding, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize cohort extraction audit metrics and findings without raw text."""
        return {
            "n_records": self.n_records,
            "n_claims_evaluated": self.n_claims_evaluated,
            "exact_accuracy": self.exact_accuracy,
            "severity_weighted_accuracy": self.severity_weighted_accuracy,
            "selective_accuracy": self.selective_accuracy,
            "abstention_rate": self.abstention_rate,
            "evidence_grounding_rate": self.evidence_grounding_rate,
            "unsupported_claim_rate": self.unsupported_claim_rate,
            "hallucinated_citation_rate": self.hallucinated_citation_rate,
            "field_metrics": {k: v.to_dict() for k, v in sorted(self.field_metrics.items())},
            "findings": [f.to_dict() for f in self.findings],
        }


def _values_match(
    predicted: ClaimValue,
    expected: ClaimValue,
    *,
    case_insensitive_strings: bool,
) -> bool:
    if predicted is None or expected is None:
        return predicted is None and expected is None
    if isinstance(predicted, bool) or isinstance(expected, bool):
        return isinstance(predicted, bool) and isinstance(expected, bool) and predicted == expected
    if isinstance(predicted, (int, float)) and isinstance(expected, (int, float)):
        return math.isclose(float(predicted), float(expected), rel_tol=1e-6, abs_tol=1e-6)
    if isinstance(predicted, str) and isinstance(expected, str):
        p_norm = predicted.strip()
        e_norm = expected.strip()
        if case_insensitive_strings:
            return p_norm.lower() == e_norm.lower()
        return p_norm == e_norm
    return False


def evaluate_structured_extraction(
    predictions: Sequence[ExtractionRecord],
    references: Mapping[str, Mapping[str, ClaimValue]],
    documents: Mapping[str, ClinicalDocument],
    *,
    field_weights: Mapping[str, float] | None = None,
    normalize_whitespace: bool = False,
    case_insensitive_strings: bool = True,
) -> ExtractionAuditResult:
    """Audit structured NLP/LLM extractions for accuracy, weights, and span provenance.

    Every cited :class:`~pynumbra.core.text.EvidenceSpan` is verified directly against
    the character offsets and optional quote in ``documents``. Spans do **not** verify
    whether unverified free-text chain-of-thought rationales are causally faithful.

    Parameters
    ----------
    predictions : Sequence[ExtractionRecord]
        Case-level extraction predictions.
    references : Mapping[str, Mapping[str, ClaimValue]]
        Ground-truth values keyed by ``case.case_id -> field_name``.
    documents : Mapping[str, ClinicalDocument]
        Source clinical documents keyed by ``doc_id`` for citation verification.
    field_weights : Mapping[str, float] | None, optional
        Optional positive severity weight per field (default ``1.0``).
    normalize_whitespace : bool, optional
        If ``True``, collapse internal whitespace runs when matching span quotes.
    case_insensitive_strings : bool, optional
        If ``True``, compare string claim values case-insensitively after stripping.

    Returns
    -------
    ExtractionAuditResult
        Per-field and overall accuracy, abstention, grounding, and hallucination rates.
    """
    records = list(predictions)
    if not records:
        raise InputError("predictions must contain at least one ExtractionRecord.")

    seen_cases: set[str] = set()
    for rec in records:
        if rec.case.case_id in seen_cases:
            raise ContractViolationError(
                f"Duplicate ExtractionRecord for case_id {rec.case.case_id!r}."
            )
        seen_cases.add(rec.case.case_id)
        if rec.case.case_id not in references:
            raise InputError(f"Missing reference annotation for case_id {rec.case.case_id!r}.")

    weights: dict[str, float] = {}
    if field_weights is not None:
        for fname, w_val in field_weights.items():
            if isinstance(w_val, bool) or not math.isfinite(w_val) or w_val <= 0.0:
                raise ContractViolationError(
                    f"field_weights[{fname!r}] must be finite and > 0, got {w_val}."
                )
            weights[fname] = float(w_val)

    per_field_counts: dict[str, dict[str, int]] = {}
    for rec in records:
        ref_fields = references[rec.case.case_id]
        if not ref_fields:
            raise InputError(f"Reference fields empty for case_id {rec.case.case_id!r}.")
        pred_map: Mapping[str, ExtractedClaim] = rec.claim_map()
        for fname, ref_val in ref_fields.items():
            bucket = per_field_counts.setdefault(
                fname,
                {
                    "n_cases": 0,
                    "n_answered": 0,
                    "n_abstained": 0,
                    "n_correct": 0,
                    "n_answered_correct": 0,
                    "n_verified_grounded": 0,
                    "n_unsupported": 0,
                    "n_spans_total": 0,
                    "n_spans_hallucinated": 0,
                },
            )
            bucket["n_cases"] += 1
            claim = pred_map.get(fname)

            n_verified_spans = 0
            n_bad_spans = 0
            if claim is not None:
                for span in claim.evidence:
                    bucket["n_spans_total"] += 1
                    doc = documents.get(span.doc_id)
                    if doc is not None and span.verify_against(
                        doc, normalize_whitespace=normalize_whitespace
                    ):
                        n_verified_spans += 1
                    else:
                        n_bad_spans += 1
                        bucket["n_spans_hallucinated"] += 1

            is_abstained = claim is None or claim.abstained
            if is_abstained:
                bucket["n_abstained"] += 1
                if ref_val is None:
                    bucket["n_correct"] += 1
            else:
                assert claim is not None
                bucket["n_answered"] += 1
                if _values_match(
                    claim.value,
                    ref_val,
                    case_insensitive_strings=case_insensitive_strings,
                ):
                    bucket["n_correct"] += 1
                    bucket["n_answered_correct"] += 1
                if n_verified_spans >= 1 and n_bad_spans == 0:
                    bucket["n_verified_grounded"] += 1
                elif n_verified_spans == 0:
                    bucket["n_unsupported"] += 1

    field_results: dict[str, FieldAuditMetrics] = {}
    total_claims = 0
    total_answered = 0
    total_answered_correct = 0
    total_abstained = 0
    total_correct = 0
    total_grounded = 0
    total_unsupported = 0
    total_spans = 0
    total_bad_spans = 0
    weighted_correct = 0.0
    total_weight = 0.0

    for fname in sorted(per_field_counts):
        b = per_field_counts[fname]
        w = weights.get(fname, 1.0)
        n_c = b["n_cases"]
        n_a = b["n_answered"]
        n_ab = b["n_abstained"]
        n_ok = b["n_correct"]
        n_ans_ok = b["n_answered_correct"]
        n_vg = b["n_verified_grounded"]
        n_un = b["n_unsupported"]
        n_sp = b["n_spans_total"]
        n_bad = b["n_spans_hallucinated"]

        field_results[fname] = FieldAuditMetrics(
            field_name=fname,
            weight=w,
            n_cases=n_c,
            n_answered=n_a,
            n_abstained=n_ab,
            n_correct=n_ok,
            n_verified_grounded=n_vg,
            n_unsupported=n_un,
            n_spans_total=n_sp,
            n_spans_hallucinated=n_bad,
            accuracy=n_ok / n_c,
            selective_accuracy=(n_ans_ok / n_a) if n_a > 0 else None,
            abstention_rate=n_ab / n_c,
            grounding_rate=(n_vg / n_a) if n_a > 0 else None,
            hallucination_rate=(n_bad / n_sp) if n_sp > 0 else None,
        )
        total_claims += n_c
        total_answered += n_a
        total_answered_correct += n_ans_ok
        total_abstained += n_ab
        total_correct += n_ok
        total_grounded += n_vg
        total_unsupported += n_un
        total_spans += n_sp
        total_bad_spans += n_bad
        weighted_correct += w * n_ok
        total_weight += w * n_c

    halluc_rate = (total_bad_spans / total_spans) if total_spans > 0 else None
    findings: list[Finding] = [
        Finding(
            code="reasoning_not_verified",
            severity="info",
            message=(
                "Evidence-span verification confirms character provenance against source "
                "documents only; it does not verify causal clinical reasoning faithfulness."
            ),
        )
    ]
    if halluc_rate is not None and halluc_rate > 0.0:
        findings.append(
            Finding(
                code="hallucinated_citations_detected",
                severity="warning",
                message=(
                    f"{total_bad_spans} of {total_spans} cited evidence spans failed "
                    "document/offset verification."
                ),
            )
        )

    return ExtractionAuditResult(
        n_records=len(records),
        n_claims_evaluated=total_claims,
        exact_accuracy=total_correct / total_claims,
        severity_weighted_accuracy=weighted_correct / total_weight,
        selective_accuracy=(
            (total_answered_correct / total_answered) if total_answered > 0 else None
        ),
        abstention_rate=total_abstained / total_claims,
        evidence_grounding_rate=(total_grounded / total_answered) if total_answered > 0 else None,
        unsupported_claim_rate=(total_unsupported / total_answered) if total_answered > 0 else None,
        hallucinated_citation_rate=halluc_rate,
        field_metrics=MappingProxyType(field_results),
        findings=tuple(findings),
    )
