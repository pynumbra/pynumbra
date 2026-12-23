# SPDX-License-Identifier: Apache-2.0
"""Evidence-grounded structured extraction auditing and citation verification."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from pynumbra.core.findings import Finding
from pynumbra.core.text import ClaimValue, ClinicalDocument, ExtractedClaim, ExtractionRecord
from pynumbra.errors import ContractViolationError, InputError

__all__ = [
    "ClaimProvenanceRow",
    "ExtractionAuditResult",
    "FieldAuditMetrics",
    "InterRaterResult",
    "compute_inter_rater_agreement",
    "evaluate_structured_extraction",
]


@dataclass(frozen=True)
class ClaimProvenanceRow:
    """Privacy-safe per-claim provenance audit record without raw document or quote text."""

    case_id: str
    doc_id: str | None
    field_name: str
    exact_match: bool
    abstained: bool
    span_status: str
    start: int | None
    end: int | None
    doc_sha256: str | None
    expected_is_null: bool | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize per-claim provenance row to a JSON-safe dictionary."""
        return {
            "case_id": self.case_id,
            "doc_id": self.doc_id,
            "field_name": self.field_name,
            "exact_match": self.exact_match,
            "abstained": self.abstained,
            "span_status": self.span_status,
            "start": self.start,
            "end": self.end,
            "doc_sha256": self.doc_sha256,
            "expected_is_null": self.expected_is_null,
        }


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
        Total cited spans failing document/offset verification (sum of
        ``n_spans_offset_mismatch + n_spans_ungrounded``; retained for backward compatibility).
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
    n_spans_offset_mismatch : int, optional
        Cited spans pointing to a known document whose character offsets/quote did not match.
    n_spans_ungrounded : int, optional
        Cited spans referencing an unknown/missing document (ungrounded citation).
    offset_mismatch_rate : float | None, optional
        Fraction of cited spans with ``offset_mismatch``, or ``None`` if ``n_spans_total == 0``.
    ungrounded_rate : float | None, optional
        Fraction of cited spans with missing/unknown document, or ``None`` if
        ``n_spans_total == 0``.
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
    n_spans_offset_mismatch: int = 0
    n_spans_ungrounded: int = 0
    offset_mismatch_rate: float | None = None
    ungrounded_rate: float | None = None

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
            "n_spans_offset_mismatch": self.n_spans_offset_mismatch,
            "n_spans_ungrounded": self.n_spans_ungrounded,
            "accuracy": self.accuracy,
            "selective_accuracy": self.selective_accuracy,
            "abstention_rate": self.abstention_rate,
            "grounding_rate": self.grounding_rate,
            "hallucination_rate": self.hallucination_rate,
            "offset_mismatch_rate": self.offset_mismatch_rate,
            "ungrounded_rate": self.ungrounded_rate,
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
    claim_audits: tuple[ClaimProvenanceRow, ...] = ()
    offset_mismatch_rate: float | None = None
    ungrounded_citation_rate: float | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize cohort extraction audit metrics and findings without raw text."""
        n_answered = sum(v.n_answered for v in self.field_metrics.values())
        n_abstained = sum(v.n_abstained for v in self.field_metrics.values())
        n_verified_grounded = sum(v.n_verified_grounded for v in self.field_metrics.values())
        n_spans_total = sum(v.n_spans_total for v in self.field_metrics.values())
        n_spans_hallucinated = sum(v.n_spans_hallucinated for v in self.field_metrics.values())
        n_spans_offset_mismatch = sum(
            v.n_spans_offset_mismatch for v in self.field_metrics.values()
        )
        n_spans_ungrounded = sum(v.n_spans_ungrounded for v in self.field_metrics.values())
        return {
            "n_records": self.n_records,
            "n_claims_evaluated": self.n_claims_evaluated,
            "n_answered": n_answered,
            "n_abstained": n_abstained,
            "n_verified_grounded": n_verified_grounded,
            "n_spans_total": n_spans_total,
            "n_spans_hallucinated": n_spans_hallucinated,
            "n_spans_offset_mismatch": n_spans_offset_mismatch,
            "n_spans_ungrounded": n_spans_ungrounded,
            "exact_accuracy": self.exact_accuracy,
            "severity_weighted_accuracy": self.severity_weighted_accuracy,
            "selective_accuracy": self.selective_accuracy,
            "abstention_rate": self.abstention_rate,
            "evidence_grounding_rate": self.evidence_grounding_rate,
            "unsupported_claim_rate": self.unsupported_claim_rate,
            "hallucinated_citation_rate": self.hallucinated_citation_rate,
            "offset_mismatch_rate": self.offset_mismatch_rate,
            "ungrounded_citation_rate": self.ungrounded_citation_rate,
            "field_metrics": {k: v.to_dict() for k, v in sorted(self.field_metrics.items())},
            "claim_audits": [row.to_dict() for row in self.claim_audits],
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
    claim_audit_rows: list[ClaimProvenanceRow] = []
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
                    "n_spans_offset_mismatch": 0,
                    "n_spans_ungrounded": 0,
                },
            )
            bucket["n_cases"] += 1
            claim = pred_map.get(fname)

            n_verified_spans = 0
            n_bad_spans = 0
            span_records: list[tuple[str | None, str, int | None, int | None, str | None]] = []
            if claim is not None:
                for span in claim.evidence:
                    bucket["n_spans_total"] += 1
                    doc = documents.get(span.doc_id)
                    if doc is None:
                        n_bad_spans += 1
                        bucket["n_spans_hallucinated"] += 1
                        bucket["n_spans_ungrounded"] += 1
                        span_records.append(
                            (span.doc_id, "doc_missing", span.start, span.end, None)
                        )
                    elif span.verify_against(doc, normalize_whitespace=normalize_whitespace):
                        n_verified_spans += 1
                        span_records.append(
                            (
                                span.doc_id,
                                "exact_substring",
                                span.start,
                                span.end,
                                doc.text_sha256,
                            )
                        )
                    else:
                        n_bad_spans += 1
                        bucket["n_spans_hallucinated"] += 1
                        bucket["n_spans_offset_mismatch"] += 1
                        span_records.append(
                            (
                                span.doc_id,
                                "offset_mismatch",
                                span.start,
                                span.end,
                                doc.text_sha256,
                            )
                        )

            is_abstained = claim is None or claim.abstained
            if is_abstained:
                bucket["n_abstained"] += 1
                is_exact = ref_val is None
                if is_exact:
                    bucket["n_correct"] += 1
            else:
                assert claim is not None
                bucket["n_answered"] += 1
                is_exact = _values_match(
                    claim.value,
                    ref_val,
                    case_insensitive_strings=case_insensitive_strings,
                )
                if is_exact:
                    bucket["n_correct"] += 1
                    bucket["n_answered_correct"] += 1
                if n_verified_spans >= 1 and n_bad_spans == 0:
                    bucket["n_verified_grounded"] += 1
                elif n_verified_spans == 0:
                    bucket["n_unsupported"] += 1

            expected_null = ref_val is None
            if span_records:
                for doc_id, s_status, s_start, s_end, doc_hash in span_records:
                    claim_audit_rows.append(
                        ClaimProvenanceRow(
                            case_id=rec.case.case_id,
                            doc_id=doc_id,
                            field_name=fname,
                            exact_match=is_exact,
                            abstained=is_abstained,
                            span_status=s_status,
                            start=s_start,
                            end=s_end,
                            doc_sha256=doc_hash,
                            expected_is_null=expected_null,
                        )
                    )
            else:
                claim_audit_rows.append(
                    ClaimProvenanceRow(
                        case_id=rec.case.case_id,
                        doc_id=None,
                        field_name=fname,
                        exact_match=is_exact,
                        abstained=is_abstained,
                        span_status="abstained" if is_abstained else "no_evidence",
                        start=None,
                        end=None,
                        doc_sha256=None,
                        expected_is_null=expected_null,
                    )
                )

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
    total_offset_mismatch = 0
    total_ungrounded = 0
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
        n_off = b["n_spans_offset_mismatch"]
        n_ung = b["n_spans_ungrounded"]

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
            n_spans_offset_mismatch=n_off,
            n_spans_ungrounded=n_ung,
            offset_mismatch_rate=(n_off / n_sp) if n_sp > 0 else None,
            ungrounded_rate=(n_ung / n_sp) if n_sp > 0 else None,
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
        total_offset_mismatch += n_off
        total_ungrounded += n_ung
        weighted_correct += w * n_ok
        total_weight += w * n_c

    halluc_rate = (total_bad_spans / total_spans) if total_spans > 0 else None
    offset_mismatch_rate = (total_offset_mismatch / total_spans) if total_spans > 0 else None
    ungrounded_rate = (total_ungrounded / total_spans) if total_spans > 0 else None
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
    if total_ungrounded > 0:
        findings.append(
            Finding(
                code="ungrounded_citations_detected",
                severity="warning",
                message=(
                    f"{total_ungrounded} of {total_spans} cited evidence spans referenced "
                    "unknown/missing documents (ungrounded citation)."
                ),
            )
        )
    if total_offset_mismatch > 0:
        findings.append(
            Finding(
                code="span_offset_mismatch_detected",
                severity="warning",
                message=(
                    f"{total_offset_mismatch} of {total_spans} cited evidence spans matched "
                    "a known document ID but failed exact character-offset/quote verification."
                ),
            )
        )
    if halluc_rate is not None and halluc_rate > 0.0:
        findings.append(
            Finding(
                code="hallucinated_citations_detected",
                severity="warning",
                message=(
                    f"{total_bad_spans} of {total_spans} cited evidence spans failed "
                    f"document/offset verification ({total_ungrounded} ungrounded/missing doc, "
                    f"{total_offset_mismatch} offset mismatch)."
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
        claim_audits=tuple(claim_audit_rows),
        offset_mismatch_rate=offset_mismatch_rate,
        ungrounded_citation_rate=ungrounded_rate,
    )


@dataclass(frozen=True)
class InterRaterResult:
    """Cohen's kappa inter-rater reliability with optional patient-clustered bootstrap CIs."""

    n_items: int
    n_patients: int | None
    weighting: Literal["none", "linear", "quadratic"]
    categories: tuple[Any, ...]
    kappa: float
    observed_agreement: float
    expected_agreement: float
    confusion_matrix: NDArray[np.int64]
    ci_low: float | None = None
    ci_high: float | None = None
    ci_level: float = 0.95

    def __post_init__(self) -> None:
        """Freeze confusion matrix."""
        mat = np.array(self.confusion_matrix, dtype=np.int64, copy=True)
        mat.flags.writeable = False
        object.__setattr__(self, "confusion_matrix", mat)

    def to_dict(self) -> dict[str, Any]:
        """Serialize inter-rater agreement metrics to a JSON-compatible dictionary."""
        return {
            "n_items": self.n_items,
            "n_patients": self.n_patients,
            "weighting": self.weighting,
            "categories": [str(c) for c in self.categories],
            "kappa": self.kappa,
            "observed_agreement": self.observed_agreement,
            "expected_agreement": self.expected_agreement,
            "confusion_matrix": self.confusion_matrix.tolist(),
            "ci_low": self.ci_low,
            "ci_high": self.ci_high,
            "ci_level": self.ci_level,
        }


def _compute_kappa_from_indices(
    idx_a: NDArray[np.int64],
    idx_b: NDArray[np.int64],
    n_cat: int,
    weighting: Literal["none", "linear", "quadratic"],
) -> tuple[float, float, float, NDArray[np.int64]]:
    conf = np.zeros((n_cat, n_cat), dtype=np.int64)
    np.add.at(conf, (idx_a, idx_b), 1)
    n = float(idx_a.size)
    p_obs_mat = conf.astype(np.float64) / n
    hist_a = np.sum(p_obs_mat, axis=1)
    hist_b = np.sum(p_obs_mat, axis=0)
    p_exp_mat = np.outer(hist_a, hist_b)

    if weighting == "none":
        po = float(np.trace(p_obs_mat))
        pe = float(np.trace(p_exp_mat))
        kappa = (po - pe) / (1.0 - pe) if (1.0 - pe) > 1e-12 else 1.0
        return kappa, po, pe, conf

    ii, jj = np.meshgrid(np.arange(n_cat), np.arange(n_cat), indexing="ij")
    denom_k = max(n_cat - 1, 1)
    if weighting == "linear":
        disagree = np.abs(ii - jj) / float(denom_k)
    else:
        disagree = ((ii - jj) ** 2) / float(denom_k**2)

    d_obs = float(np.sum(disagree * p_obs_mat))
    d_exp = float(np.sum(disagree * p_exp_mat))
    kappa = 1.0 - (d_obs / d_exp) if d_exp > 1e-12 else 1.0
    return kappa, 1.0 - d_obs, 1.0 - d_exp, conf


def compute_inter_rater_agreement(
    rater_a: Sequence[Any],
    rater_b: Sequence[Any],
    *,
    weighting: Literal["none", "linear", "quadratic"] = "none",
    categories: Sequence[Any] | None = None,
    patient_ids: Sequence[str] | None = None,
    ci_level: float = 0.95,
    n_bootstrap: int = 0,
    seed: int = 0,
) -> InterRaterResult:
    """Compute unweighted, linear-weighted, or quadratic-weighted Cohen's kappa.

    Supports patient-clustered bootstrap confidence intervals when ``n_bootstrap > 0``
    and ``patient_ids`` are supplied.
    """
    a_list = list(rater_a)
    b_list = list(rater_b)
    if not a_list or len(a_list) != len(b_list):
        raise InputError("rater_a and rater_b must be non-empty sequences of equal length.")
    if weighting not in ("none", "linear", "quadratic"):
        raise ContractViolationError(
            f"weighting must be 'none', 'linear', or 'quadratic', got {weighting!r}."
        )
    if type(n_bootstrap) is bool or n_bootstrap < 0:
        raise ContractViolationError("n_bootstrap must be a non-negative integer.")
    if not math.isfinite(ci_level) or ci_level <= 0.0 or ci_level >= 1.0:
        raise ContractViolationError(f"ci_level must be in (0, 1), got {ci_level}.")

    if categories is None:
        cats = tuple(sorted(set(a_list) | set(b_list), key=lambda x: (type(x).__name__, str(x))))
    else:
        cats = tuple(categories)
        if len(set(cats)) != len(cats) or not cats:
            raise ContractViolationError("categories must be non-empty and unique.")
    cat_to_idx = {c: i for i, c in enumerate(cats)}
    for item in (*a_list, *b_list):
        if item not in cat_to_idx:
            raise ContractViolationError(f"Rating {item!r} not in specified categories {cats!r}.")

    idx_a = np.array([cat_to_idx[x] for x in a_list], dtype=np.int64)
    idx_b = np.array([cat_to_idx[x] for x in b_list], dtype=np.int64)
    n_cat = len(cats)
    if n_cat == 1:
        conf_1 = np.array([[len(a_list)]], dtype=np.int64)
        return InterRaterResult(
            n_items=len(a_list),
            n_patients=len(set(patient_ids)) if patient_ids is not None else None,
            weighting=weighting,
            categories=cats,
            kappa=1.0,
            observed_agreement=1.0,
            expected_agreement=1.0,
            confusion_matrix=conf_1,
            ci_low=1.0 if n_bootstrap > 0 else None,
            ci_high=1.0 if n_bootstrap > 0 else None,
            ci_level=ci_level,
        )

    kappa, po, pe, conf = _compute_kappa_from_indices(idx_a, idx_b, n_cat, weighting)

    n_patients: int | None = None
    ci_low: float | None = None
    ci_high: float | None = None
    if patient_ids is not None:
        p_list = list(patient_ids)
        if len(p_list) != len(a_list):
            raise InputError("patient_ids length must match rater_a/rater_b length.")
        by_pat: dict[str, list[int]] = defaultdict(list)
        for i, pid in enumerate(p_list):
            by_pat[str(pid)].append(i)
        clusters = [np.array(by_pat[pid], dtype=np.int64) for pid in sorted(by_pat)]
        n_patients = len(clusters)
    else:
        clusters = [np.array([i], dtype=np.int64) for i in range(len(a_list))]

    if n_bootstrap > 0:
        rng = np.random.default_rng(seed)
        n_cl = len(clusters)
        boot_vals = np.empty(n_bootstrap, dtype=np.float64)
        for b_idx in range(n_bootstrap):
            sampled = rng.integers(0, n_cl, size=n_cl)
            sel = np.concatenate([clusters[int(ci)] for ci in sampled])
            bk, _, _, _ = _compute_kappa_from_indices(idx_a[sel], idx_b[sel], n_cat, weighting)
            boot_vals[b_idx] = bk
        alpha = 1.0 - ci_level
        ci_low = float(np.percentile(boot_vals, 100.0 * (alpha / 2.0)))
        ci_high = float(np.percentile(boot_vals, 100.0 * (1.0 - alpha / 2.0)))

    return InterRaterResult(
        n_items=len(a_list),
        n_patients=n_patients,
        weighting=weighting,
        categories=cats,
        kappa=kappa,
        observed_agreement=po,
        expected_agreement=pe,
        confusion_matrix=conf,
        ci_low=ci_low,
        ci_high=ci_high,
        ci_level=ci_level,
    )
