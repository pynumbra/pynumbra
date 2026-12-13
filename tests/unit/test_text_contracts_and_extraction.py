# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import json
import math

import pytest

from pynumbra import (
    CaseRef,
    ClinicalDocument,
    EvidenceSpan,
    ExtractedClaim,
    ExtractionRecord,
    evaluate_structured_extraction,
)
from pynumbra.errors import ContractViolationError, InputError


def test_clinical_document_and_evidence_span_privacy_and_verification() -> None:
    note = (
        "HISTORY: Stage IIIA NSCLC adenocarcinoma of RUL.\n"
        "IMPRESSION: P16 negative; EGFR   exon 19 positive."
    )
    marker = "P16 negative"
    s0 = note.index(marker)
    s1 = s0 + len(marker)

    doc = ClinicalDocument(
        doc_id="DOC-001",
        text=note,
        case=CaseRef(case_id="PAT-001"),
        document_type="pathology_report",
        section_offsets={
            "HISTORY": (0, note.index("\n")),
            "IMPRESSION": (note.index("\n") + 1, len(note)),
        },
    )
    assert doc.slice_span(s0, s1) == marker

    span_exact = EvidenceSpan(
        doc_id="DOC-001",
        start=s0,
        end=s1,
        quoted_text=marker,
        retrieval_score=0.92,
        retrieval_rank=1,
    )
    assert span_exact.verify_against(doc)
    assert not span_exact.verify_against(
        ClinicalDocument(doc_id="DOC-OTHER", text=note),
    )

    # Whitespace normalization handles PDF/OCR spacing runs cleanly
    ws_marker = "EGFR   exon 19 positive"
    w0 = note.index(ws_marker)
    w1 = w0 + len(ws_marker)
    span_ws = EvidenceSpan(doc_id="DOC-001", start=w0, end=w1, quoted_text="EGFR exon 19 positive")
    assert not span_ws.verify_against(doc, normalize_whitespace=False)
    assert span_ws.verify_against(doc, normalize_whitespace=True)

    # Raw text, quoted_text, and rationale_unverified must NEVER leak into summaries
    claim = ExtractedClaim(
        field_name="p16_status",
        value="negative",
        evidence=(span_exact,),
        confidence=0.95,
        ontology_code="441004008",
        ontology_system="SNOMED-CT",
        rationale_unverified="SECRET_CHAIN_OF_THOUGHT_RATIONALE",
    )
    rec = ExtractionRecord(
        case=CaseRef(case_id="PAT-001"),
        claims=(claim,),
        model_name="clinical-extractor-v1",
        prompt_sha256="a" * 64,
    )
    exported = json.dumps(
        {
            "doc": doc.to_summary_dict(),
            "span": span_exact.to_summary_dict(),
            "rec": rec.to_summary_dict(),
        }
    )
    assert "NSCLC adenocarcinoma" not in exported
    assert "P16 negative" not in exported
    assert "SECRET_CHAIN_OF_THOUGHT_RATIONALE" not in exported
    assert doc.text_sha256 in exported


def test_text_contracts_reject_invalid_inputs() -> None:
    doc = ClinicalDocument(doc_id="DOC-1", text="Short note.")
    with pytest.raises(InputError, match="Character span"):
        doc.slice_span(0, 999)
    with pytest.raises(ContractViolationError, match="out of bounds"):
        ClinicalDocument(doc_id="DOC-1", text="abc", section_offsets={"HPI": (0, 10)})
    with pytest.raises(ContractViolationError, match="EvidenceSpan must satisfy"):
        EvidenceSpan(doc_id="DOC-1", start=5, end=5)
    with pytest.raises(ContractViolationError, match="retrieval_rank"):
        EvidenceSpan(doc_id="DOC-1", start=0, end=3, retrieval_rank=0)
    with pytest.raises(ContractViolationError, match="abstained=True"):
        ExtractedClaim(field_name="stage", value="III", abstained=True)
    with pytest.raises(ContractViolationError, match="finite"):
        ExtractedClaim(field_name="score", value=math.nan)
    with pytest.raises(ContractViolationError, match="confidence"):
        ExtractedClaim(field_name="stage", value="III", confidence=1.2)
    with pytest.raises(ContractViolationError, match="Duplicate claim"):
        ExtractionRecord(
            case=CaseRef(case_id="PAT-1"),
            claims=(
                ExtractedClaim(field_name="stage", value="III"),
                ExtractedClaim(field_name="stage", value="II"),
            ),
            model_name="m",
        )


def test_evaluate_structured_extraction_grounding_weights_abstention_and_hallucination() -> None:
    doc1 = ClinicalDocument(
        doc_id="D1",
        text="Diagnosis: Glioblastoma, IDH-wildtype. MGMT promoter methylated. Dose 60.0 Gy.",
    )
    doc2 = ClinicalDocument(
        doc_id="D2",
        text="Diagnosis: Meningioma. MGMT status not reported in note. Dose 54 Gy.",
    )
    docs = {"D1": doc1, "D2": doc2}

    d1_id = "Glioblastoma"
    d1_dose = "60.0 Gy"
    rec1 = ExtractionRecord(
        case=CaseRef(case_id="C1"),
        model_name="llm-auditor",
        claims=(
            # Correct + verified span
            ExtractedClaim(
                field_name="histology",
                value="glioblastoma",
                evidence=(
                    EvidenceSpan(
                        doc_id="D1",
                        start=doc1.text.index(d1_id),
                        end=doc1.text.index(d1_id) + len(d1_id),
                        quoted_text=d1_id,
                    ),
                ),
            ),
            # Correct numeric value, NO evidence -> unsupported
            ExtractedClaim(field_name="rx_dose_gy", value=60.0),
            # Wrong value with hallucinated span (bad offset/quote)
            ExtractedClaim(
                field_name="mgmt_methylated",
                value=False,
                evidence=(EvidenceSpan(doc_id="D1", start=0, end=5, quoted_text="FAKE!"),),
            ),
        ),
    )

    m_str = "Meningioma"
    rec2 = ExtractionRecord(
        case=CaseRef(case_id="C2"),
        model_name="llm-auditor",
        claims=(
            ExtractedClaim(
                field_name="histology",
                value="Meningioma",
                evidence=(
                    EvidenceSpan(
                        doc_id="D2",
                        start=doc2.text.index(m_str),
                        end=doc2.text.index(m_str) + len(m_str),
                        quoted_text=m_str,
                    ),
                ),
            ),
            # Numeric match (54 == 54.0) + missing document ID span -> hallucinated citation
            ExtractedClaim(
                field_name="rx_dose_gy",
                value=54.0,
                evidence=(EvidenceSpan(doc_id="D_MISSING", start=0, end=4),),
            ),
            # Valid abstention where reference is None
            ExtractedClaim(field_name="mgmt_methylated", value=None, abstained=True),
        ),
    )

    refs = {
        "C1": {"histology": "Glioblastoma", "rx_dose_gy": 60.0, "mgmt_methylated": True},
        "C2": {"histology": "Meningioma", "rx_dose_gy": 54.0, "mgmt_methylated": None},
    }
    audit = evaluate_structured_extraction(
        [rec1, rec2],
        refs,
        docs,
        field_weights={"histology": 3.0, "rx_dose_gy": 2.0, "mgmt_methylated": 1.0},
    )

    # Exact matches: C1 hist, C1 dose, C2 hist, C2 dose, C2 mgmt abstained=None -> 5/6
    assert math.isclose(audit.exact_accuracy, 5.0 / 6.0, rel_tol=1e-9)
    # Severity-weighted: (3 + 2 + 3 + 2 + 1) / (2 * (3 + 2 + 1)) = 11 / 12
    assert math.isclose(audit.severity_weighted_accuracy, 11.0 / 12.0, rel_tol=1e-9)
    # Answered claims: 5 answered (C2 mgmt abstained), 4 correct -> 0.8
    assert audit.selective_accuracy is not None
    assert math.isclose(audit.selective_accuracy, 4.0 / 5.0, rel_tol=1e-9)
    assert math.isclose(audit.abstention_rate, 1.0 / 6.0, rel_tol=1e-9)
    # Verified grounded answered claims: C1 histology + C2 histology = 2 / 5
    assert audit.evidence_grounding_rate is not None
    assert math.isclose(audit.evidence_grounding_rate, 2.0 / 5.0, rel_tol=1e-9)
    # Total spans = 4 (D1 hist OK, D1 mgmt bad, D2 hist OK, D2 dose bad doc_id) -> 2/4 bad
    assert audit.hallucinated_citation_rate is not None
    assert math.isclose(audit.hallucinated_citation_rate, 0.5, rel_tol=1e-9)

    finding_codes = {f.code for f in audit.findings}
    assert "reasoning_not_verified" in finding_codes
    assert "hallucinated_citations_detected" in finding_codes
    # Serialization emits no raw note text
    dumped = json.dumps(audit.to_dict(), allow_nan=False)
    assert "Glioblastoma" not in dumped
    assert d1_dose not in dumped

    # Input validation
    with pytest.raises(InputError, match="Missing reference"):
        evaluate_structured_extraction([rec1], {"OTHER": {"a": 1}}, docs)
    with pytest.raises(ContractViolationError, match="field_weights"):
        evaluate_structured_extraction(
            [rec1], {"C1": refs["C1"]}, docs, field_weights={"histology": -1.0}
        )
