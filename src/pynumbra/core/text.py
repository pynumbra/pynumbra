# SPDX-License-Identifier: Apache-2.0
"""Framework-independent clinical text and evidence-span provenance contracts."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, cast

from pynumbra.core.identity import CaseRef, validate_identifier
from pynumbra.errors import ContractViolationError, InputError

__all__ = [
    "ClaimValue",
    "ClinicalDocument",
    "EvidenceSpan",
    "ExtractedClaim",
    "ExtractionRecord",
]

ClaimValue = str | int | float | bool | None


def _require_non_empty_str(name: str, value: object) -> str:
    if type(value) is not str or not value.strip():
        raise ContractViolationError(f"{name} must be a non-empty string.")
    return value


def _require_plain_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ContractViolationError(f"{name} must be an integer, got {type(value).__name__}.")
    return int(value)


def _normalize_ws(text: str) -> str:
    return " ".join(text.split())


@dataclass(frozen=True)
class ClinicalDocument:
    """In-memory clinical text document with SHA-256 identity and safe summaries.

    Raw document text stays strictly inside memory and is never emitted by
    :meth:`to_summary_dict`.

    Parameters
    ----------
    doc_id : str
        Pseudonymous document identifier matching the PyNumbra ID pattern.
    text : str
        Full clinical text content in UTF-8 character coordinates (0-indexed).
    case : CaseRef | None, optional
        Optional pseudonymous case reference associated with this document.
    document_type : str, optional
        Non-empty document category (e.g., ``"pathology_report"``, ``"consult_note"``).
    section_offsets : Mapping[str, tuple[int, int]], optional
        Named character intervals ``(start, end)`` within ``text`` with
        ``0 <= start <= end <= len(text)``.
    metadata : Mapping[str, Any], optional
        Arbitrary non-identifying structural metadata stored immutably.
    """

    doc_id: str
    text: str
    case: CaseRef | None = None
    document_type: str = "clinical_note"
    section_offsets: Mapping[str, tuple[int, int]] = field(
        default_factory=lambda: MappingProxyType({})
    )
    metadata: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        """Validate identifiers, character bounds, and freeze metadata containers."""
        validate_identifier("doc_id", self.doc_id)
        if type(self.text) is not str:
            raise ContractViolationError("ClinicalDocument.text must be a str.")
        _require_non_empty_str("document_type", self.document_type)

        n_chars = len(self.text)
        frozen_sections: dict[str, tuple[int, int]] = {}
        for sec_name, bounds in self.section_offsets.items():
            _require_non_empty_str("section_offsets key", sec_name)
            if len(bounds) != 2:
                raise ContractViolationError(
                    f"section_offsets[{sec_name!r}] must be a (start, end) pair."
                )
            start = _require_plain_int(f"section_offsets[{sec_name!r}][0]", bounds[0])
            end = _require_plain_int(f"section_offsets[{sec_name!r}][1]", bounds[1])
            if not (0 <= start <= end <= n_chars):
                raise ContractViolationError(
                    f"section_offsets[{sec_name!r}]={(start, end)} out of bounds "
                    f"for text length {n_chars}."
                )
            frozen_sections[sec_name] = (start, end)
        object.__setattr__(self, "section_offsets", MappingProxyType(frozen_sections))
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))

    @property
    def text_sha256(self) -> str:
        """Return the lowercase SHA-256 hex digest of UTF-8 encoded document text."""
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()

    def slice_span(self, start: int, end: int) -> str:
        """Return ``text[start:end]`` after validating non-empty character bounds."""
        s = _require_plain_int("start", start)
        e = _require_plain_int("end", end)
        if not (0 <= s < e <= len(self.text)):
            raise InputError(
                f"Character span ({s}, {e}) invalid for document {self.doc_id!r} "
                f"(length={len(self.text)})."
            )
        return self.text[s:e]

    def to_summary_dict(self) -> dict[str, Any]:
        """Return a privacy-preserving summary dictionary without raw clinical text."""
        return {
            "doc_id": self.doc_id,
            "document_type": self.document_type,
            "char_count": len(self.text),
            "text_sha256": self.text_sha256,
            "section_names": sorted(self.section_offsets.keys()),
            "case": self.case.to_dict() if self.case is not None else None,
        }


@dataclass(frozen=True)
class EvidenceSpan:
    """Character-offset citation grounding a claim back to a :class:`ClinicalDocument`.

    Parameters
    ----------
    doc_id : str
        Pseudonymous identifier of the cited source document.
    start : int
        Inclusive 0-based start character index.
    end : int
        Exclusive 0-based end character index (``0 <= start < end``).
    quoted_text : str | None, optional
        Exact substring expected at ``text[start:end]``. Kept out of summary exports.
    retrieval_score : float | None, optional
        Optional finite retriever relevance score associated with this span.
    retrieval_rank : int | None, optional
        Optional 1-indexed retrieval rank (``>= 1``).
    """

    doc_id: str
    start: int
    end: int
    quoted_text: str | None = None
    retrieval_score: float | None = None
    retrieval_rank: int | None = None

    def __post_init__(self) -> None:
        """Validate character span bounds and optional retrieval provenance fields."""
        validate_identifier("doc_id", self.doc_id)
        start = _require_plain_int("start", self.start)
        end = _require_plain_int("end", self.end)
        if not (0 <= start < end):
            raise ContractViolationError(
                f"EvidenceSpan must satisfy 0 <= start < end, got ({start}, {end})."
            )
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)
        if self.quoted_text is not None and type(self.quoted_text) is not str:
            raise ContractViolationError("EvidenceSpan.quoted_text must be a str when provided.")
        if self.retrieval_score is not None:
            if isinstance(self.retrieval_score, bool) or not math.isfinite(self.retrieval_score):
                raise ContractViolationError("EvidenceSpan.retrieval_score must be finite.")
            object.__setattr__(self, "retrieval_score", float(self.retrieval_score))
        if self.retrieval_rank is not None:
            rank = _require_plain_int("retrieval_rank", self.retrieval_rank)
            if rank < 1:
                raise ContractViolationError(f"retrieval_rank must be >= 1, got {rank}.")
            object.__setattr__(self, "retrieval_rank", rank)

    def verify_against(
        self,
        document: ClinicalDocument,
        *,
        normalize_whitespace: bool = False,
    ) -> bool:
        """Verify whether this span points cleanly to ``document`` and matches its quote."""
        if document.doc_id != self.doc_id:
            return False
        if self.end > len(document.text):
            return False
        if self.quoted_text is None:
            return True
        observed = document.text[self.start : self.end]
        if normalize_whitespace:
            return _normalize_ws(observed) == _normalize_ws(self.quoted_text)
        return observed == self.quoted_text

    def to_summary_dict(self) -> dict[str, Any]:
        """Return non-identifying span provenance without emitting raw quoted text."""
        quote_sha = (
            hashlib.sha256(self.quoted_text.encode("utf-8")).hexdigest()
            if self.quoted_text is not None
            else None
        )
        return {
            "doc_id": self.doc_id,
            "start": self.start,
            "end": self.end,
            "span_length": self.end - self.start,
            "has_quote": self.quoted_text is not None,
            "quote_sha256": quote_sha,
            "retrieval_score": self.retrieval_score,
            "retrieval_rank": self.retrieval_rank,
        }


@dataclass(frozen=True)
class ExtractedClaim:
    """Structured clinical field claim paired with optional grounded evidence spans.

    Parameters
    ----------
    field_name : str
        Canonical structured target field name (e.g., ``"tnm_t_stage"``).
    value : str | int | float | bool | None
        Extracted claim value (must be ``None`` when ``abstained=True``).
    evidence : tuple[EvidenceSpan, ...], optional
        Character-offset citations supporting the claim.
    confidence : float | None, optional
        Model-reported confidence inside ``[0.0, 1.0]``.
    abstained : bool, optional
        Explicit abstention flag when source evidence is missing or ambiguous.
    ontology_code : str | None, optional
        Optional standardized terminology identifier (e.g., SNOMED CT or AJCC code).
    ontology_system : str | None, optional
        Optional ontology system name paired with ``ontology_code``.
    rationale_unverified : str | None, optional
        Optional free-text model rationale stored strictly as unverified diagnostic data
        and never emitted by :meth:`to_summary_dict`.
    """

    field_name: str
    value: ClaimValue
    evidence: tuple[EvidenceSpan, ...] = ()
    confidence: float | None = None
    abstained: bool = False
    ontology_code: str | None = None
    ontology_system: str | None = None
    rationale_unverified: str | None = None

    def __post_init__(self) -> None:
        """Validate field name, abstention consistency, confidence bounds, and numeric value."""
        _require_non_empty_str("field_name", self.field_name)
        if type(self.abstained) is not bool:
            raise ContractViolationError("ExtractedClaim.abstained must be a bool.")
        if self.abstained and self.value is not None:
            raise ContractViolationError("ExtractedClaim with abstained=True must have value=None.")
        if isinstance(self.value, float) and not math.isfinite(self.value):
            raise ContractViolationError("ExtractedClaim float value must be finite.")

        evidence_tuple = tuple(self.evidence)
        for item in evidence_tuple:
            if not isinstance(cast(object, item), EvidenceSpan):
                raise ContractViolationError("All evidence entries must be EvidenceSpan instances.")
        object.__setattr__(self, "evidence", evidence_tuple)

        if self.confidence is not None:
            if (
                isinstance(self.confidence, bool)
                or not math.isfinite(self.confidence)
                or not (0.0 <= float(self.confidence) <= 1.0)
            ):
                raise ContractViolationError(
                    "ExtractedClaim.confidence must be finite within [0.0, 1.0]."
                )
            object.__setattr__(self, "confidence", float(self.confidence))

        if self.ontology_code is not None:
            _require_non_empty_str("ontology_code", self.ontology_code)
        if self.ontology_system is not None:
            _require_non_empty_str("ontology_system", self.ontology_system)

    def to_summary_dict(self) -> dict[str, Any]:
        """Serialize non-sensitive claim metadata without free-text quotes or rationales."""
        return {
            "field_name": self.field_name,
            "abstained": self.abstained,
            "confidence": self.confidence,
            "n_evidence_spans": len(self.evidence),
            "ontology_system": self.ontology_system,
            "ontology_code": self.ontology_code,
            "has_unverified_rationale": self.rationale_unverified is not None,
        }


@dataclass(frozen=True)
class ExtractionRecord:
    """Case-level collection of structured NLP/LLM claims paired with retrieval hashes.

    Parameters
    ----------
    case : CaseRef
        Pseudonymous research case identifier.
    claims : tuple[ExtractedClaim, ...]
        Extracted claims with unique ``field_name`` entries per case.
    model_name : str
        Identifier of the extraction model or pipeline.
    prompt_sha256 : str | None, optional
        Optional SHA-256 digest of the prompt template used for extraction.
    retrieval_corpus_sha256 : str | None, optional
        Optional SHA-256 digest of the retrieval corpus index version.
    """

    case: CaseRef
    claims: tuple[ExtractedClaim, ...]
    model_name: str
    prompt_sha256: str | None = None
    retrieval_corpus_sha256: str | None = None

    def __post_init__(self) -> None:
        """Validate model name and ensure unique claim field names per case."""
        _require_non_empty_str("model_name", self.model_name)
        claims_tuple = tuple(self.claims)
        seen: set[str] = set()
        for claim in claims_tuple:
            if not isinstance(cast(object, claim), ExtractedClaim):
                raise ContractViolationError("All claims must be ExtractedClaim instances.")
            if claim.field_name in seen:
                raise ContractViolationError(
                    f"Duplicate claim field_name {claim.field_name!r} "
                    f"in case {self.case.case_id!r}."
                )
            seen.add(claim.field_name)
        object.__setattr__(self, "claims", claims_tuple)

    def claim_map(self) -> Mapping[str, ExtractedClaim]:
        """Return an immutable mapping from ``field_name`` to :class:`ExtractedClaim`."""
        return MappingProxyType({claim.field_name: claim for claim in self.claims})

    def to_summary_dict(self) -> dict[str, Any]:
        """Return identifier-free, text-free provenance summary of extracted claims."""
        return {
            "case": self.case.to_dict(),
            "model_name": self.model_name,
            "prompt_sha256": self.prompt_sha256,
            "retrieval_corpus_sha256": self.retrieval_corpus_sha256,
            "n_claims": len(self.claims),
            "claims": [claim.to_summary_dict() for claim in self.claims],
        }
