# 8. Clinical NLP and Evidence Grounding

Clinical text extraction is a first-class, **imaging-optional** axis in PyNumbra. Pathology reports, radiology narratives, oncology consult notes, and longitudinal treatment histories contain essential phenotypes—biomarker status, surgical margin state, nodal uncertainty, and treatment response—that integrate directly with tabular clinical, genomic, and proteomic cohorts via shared pseudonymous `CaseRef` and `MultimodalCase` contracts without requiring any imaging. Because free-text notes are full of negations, temporal qualifiers, ambiguity, and ungrounded model hallucinations, every extracted claim requires programmatic character-offset evidence verification, severity-weighted omission scoring, and strict in-memory privacy isolation.

---

## 1. Clinical Intuition

Imagine extracting structured clinical variables from narrative oncology reports to assemble a multi-center research cohort. Four silent failures break naive binary extractors and unchecked LLM pipelines:

1. **Negation and historical/temporal mentions fool keyword matching.** Clinical notes routinely state *"no residual tumor at inked margins"* or *"history of resected primary mass 4 years ago; currently no evidence of distant metastasis."* Naive positive-token matchers flip negated or historical mentions into active present findings, contaminating cohort labels silently.
2. **Mixed and indeterminate states break forced binary schemas.** Real pathology, radiology, and consult notes frequently record genuinely equivocal findings (*"equivocal 9 mm regional lymph node, indeterminate for nodal involvement"*), discordant responses (*"mixed treatment response"*), or pending assays (*"molecular biomarker panel pending and result not yet available"*). Forcing every note into `positive` or `negative` manufactures false certainty instead of preserving explicit `"indeterminate"` / `"mixed"` values or abstaining cleanly (`abstained = True`).
3. **Plausible ungrounded LLM claims and fabricated citations.** Generative models frequently output a plausible-looking label with zero supporting evidence, cite a non-existent document identifier, shift character offsets onto the wrong sentence, or emit persuasive free-text chain-of-thought rationales that do not match the actual source text. Without programmatic character-offset verification against the source document, citation hallucinations pass casual review undetected.
4. **Silent omissions on high-stakes fields are often riskier than low-stakes false positives.** Unweighted accuracy treats silently dropping a critical actionable biomarker or distant-metastasis flag as equal to misclassifying a low-severity equivocal finding. Worse, selective accuracy measured only over *answered* claims can hit `100%` while quietly omitting high-weight clinical facts into abstention.

---

## 2. Concrete Synthetic Example

Consider an **imaging-optional** synthetic benchmark of `4` de-identified oncology documents (`DOC_001`–`DOC_004`, zero imaging required, `8` evaluated case–field pairs across `5` clinical fields):

- **`DOC_001` (`CASE_001`, pathology report):** actionable biomarker positive; surgical margins negative (*"no residual tumor at inked margins"*).
- **`DOC_002` (`CASE_002`, radiology report):** history of resected primary mass 4 years ago; currently *"no evidence of distant metastasis"*; regional node explicitly *"indeterminate for nodal involvement"*.
- **`DOC_003` (`CASE_003`, consult note):** *"Mixed treatment response observed"* (index lesion decreased while one satellite focus enlarged); molecular biomarker panel pending (`reference = None`, expecting abstention).
- **`DOC_004` (`CASE_004`, pathology addendum):** *"Biomarker assay positive for actionable alteration"*; *"Positive deep surgical margin noted"*.

Assign explicit positive clinical severity weights: `biomarker_status = 5.0`, `distant_metastasis = 5.0`, `margin_status = 3.0`, `nodal_status = 2.0`, and `response_status = 2.0` (total weight across the `8` evaluated case–field pairs = `30.0`).

### 2.1 Grounded Abstaining vs. Naive Ungrounded vs. Omission-Severity Tradeoff

Running `evaluate_structured_extraction` compares four extractor behaviors on the identical 4-case benchmark:

| Extractor Variant (`n = 4` cases, `8` fields) | Exact Acc. | Severity-Wtd Acc. | Selective Acc. | Abstention Rate | Grounding Rate | Unsupported Rate | Hallucinated Citation Rate | Findings |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Grounded abstaining extractor** | **`1.0000`** (`8/8`) | **`1.0000`** (`30/30`) | `1.0000` (`7/7`) | `0.1250` (`1/8`) | **`1.0000`** (`7/7`) | `0.0000` (`0/7`) | **`0.0000`** (`0/7`) | `reasoning_not_verified` |
| **Naive ungrounded binary LLM** | `0.3750` (`3/8`) | `0.4333` (`13/30`) | `0.4286` (`3/7`) | `0.1250` (`1/8`) | `0.4286` (`3/7`) | **`0.5714`** (`4/7`) | **`0.4000`** (`2/5`) | `reasoning_not_verified`, `hallucinated_citations_detected` |
| **Critical silent omission** *(omits `CASE_004` biomarker, `w=5`)* | **`0.8750`** (`7/8`) | **`0.8333`** (`25/30`) | **`1.0000`** (`6/6`) | `0.2500` (`2/8`) | `1.0000` (`6/6`) | `0.0000` (`0/6`) | `0.0000` (`0/6`) | `reasoning_not_verified` |
| **Low-severity FP** *(wrong `CASE_002` node, `w=2`)* | **`0.8750`** (`7/8`) | **`0.9333`** (`28/30`) | `0.8571` (`6/7`) | `0.1250` (`1/8`) | `1.0000` (`7/7`) | `0.0000` (`0/7`) | `0.0000` (`0/7`) | `reasoning_not_verified` |

Two lessons stand out immediately:

- **Silent omission hides behind selective accuracy:** `Critical silent omission` and `Low-severity FP` tie on unweighted `exact_accuracy = 0.8750` (`7/8`), and `Critical silent omission` even reports a deceptive `selective_accuracy = 1.0000` (`6/6`). Yet `severity_weighted_accuracy` drops **10.0 percentage points** (`0.9333 → 0.8333`) because silently omitting a weight-`5.0` actionable biomarker costs far more than misclassifying a weight-`2.0` equivocal lymph node.
- **Correct values without verified spans remain unsupported:** in the naive LLM run, `CASE_001.biomarker_status` matches ground truth (`"positive"`) yet carries zero evidence spans (`unsupported_claim_rate = 0.5714`).

### 2.2 Per-Claim Provenance Audit (`ClaimProvenanceRow`) & Dual-Rater Agreement

Every call to `evaluate_structured_extraction` emits privacy-safe `claim_audits` rows containing pseudonymous IDs, character indices, verification status, and SHA-256 document hashes—**never** raw note text or quoted phrases:

| Case | Field | Exact Match | Abstained | `span_status` | Span `[start:end]` | Failure Mode Captured |
| --- | --- | --- | --- | --- | --- | --- |
| `CASE_001` | `biomarker_status` | `True` | `False` | `no_evidence` | `None` | Right label, ungrounded claim |
| `CASE_001` | `margin_status` | `False` | `False` | `offset_mismatch` | `[10:40]` | Negation flip + wrong character offset |
| `CASE_002` | `distant_metastasis` | `True` | `False` | `exact_substring` | `[72:105]` | Correctly handled negation + valid span |
| `CASE_002` | `nodal_status` | `False` | `False` | `doc_missing` | `[0:20]` | Forced binary + hallucinated `DOC_999` |
| `CASE_003` | `response_status` | `False` | `False` | `exact_substring` | `[82:110]` | Forced binary on `"mixed"` note (valid quote, wrong label) |
| `CASE_003` | `biomarker_status` | `False` | `False` | `no_evidence` | `None` | Failed to abstain on pending assay |
| `CASE_004` | `biomarker_status` | `False` | `True` | `abstained` | `None` | Silent omission of critical biomarker (`w=5`) |
| `CASE_004` | `margin_status` | `True` | `False` | `exact_substring` | `[72:101]` | Exact match + verified quote |

When building reference annotations with two human reviewers across `12` notes from `6` patients (`2` notes per patient) over ordered categories `["absent", "indeterminate", "mixed", "present"]`, `compute_inter_rater_agreement(..., patient_ids=pat_ids, n_bootstrap=500, seed=42)` gives:

- **Unweighted Cohen's $\kappa$:** `0.5385` (`observed = 0.6667`, `expected = 0.2778`, patient-clustered 95% CI `[0.2174, 0.7647]`).
- **Linear-weighted Cohen's $\kappa$:** `0.7600` (`observed = 0.8889`, `expected = 0.5370`, patient-clustered 95% CI `[0.5412, 0.8744]`), granting partial credit for adjacent disagreements (`absent ↔ indeterminate`, `mixed ↔ present`) while preserving full penalty for extreme reversals.

---

## 3. Mathematical & Physical Formulation

### 3.1 Character-Offset Evidence Span Grounding and Exact Verification

Let a source document be $D = (d_{\text{id}}, T)$ where $T$ is a UTF-8 string of length $|T|$ code points, and let an evidence citation be $s = (d_{\text{id}}, a, b, q)$ with integer offsets $0 \le a < b$ and optional quote string $q$. The strict verification predicate is:

$$V(s, D) = \mathbf{1}[s.d_{\text{id}} = D.d_{\text{id}}] \cdot \mathbf{1}[b \le |T|] \cdot \mathbf{1}\bigl[q = \varnothing \lor \phi(T[a:b]) = \phi(q)\bigr]$$

where $\phi$ is either the identity map (`normalize_whitespace=False`) or whitespace-run collapse (`" ".join(x.split())` when `normalize_whitespace=True`). Unlike softer token-overlap metrics (e.g., token F1 or IoU), strict character-offset verification guarantees that every cited span resolves unambiguously to the exact source substring; token-overlap metrics can be layered separately when evaluating fuzzy span extraction.

### 3.2 Accuracy, Severity-Weighted Omission Scoring, Abstention, and Grounding Rates

Across $M$ evaluated case–field pairs $i \in \{1, \dots, M\}$ with positive severity weights $w_i > 0$, let $a_i \in \{0, 1\}$ indicate abstention or omission (`claim is None or claim.abstained`), let $\mathcal{A} = \{i : a_i = 0\}$ denote answered claims, and let correctness $c_i \in \{0, 1\}$ equal $\mathbf{1}[y_i = \text{None}]$ when $a_i = 1$ or exact value match (case-insensitive trimmed strings; numeric tolerance `1e-6`) when $a_i = 0$:

$$\text{Acc}_{\text{exact}} = \frac{1}{M}\sum_{i=1}^M c_i, \qquad \text{Acc}_{\text{weighted}} = \frac{\sum_{i=1}^M w_i c_i}{\sum_{i=1}^M w_i}$$

$$\text{Acc}_{\text{selective}} = \frac{\sum_{i \in \mathcal{A}} c_i}{|\mathcal{A}|}, \qquad \text{Abstention Rate} = 1 - \frac{|\mathcal{A}|}{M}$$

For each answered claim $i \in \mathcal{A}$, let $n_{\text{ver}, i}$ be the count of cited spans passing $V(s, D)$ and $n_{\text{bad}, i}$ be the count failing (unknown `doc_id` or offset/quote mismatch). Across all cited spans $\mathcal{S}$:

$$\text{Grounding Rate} = \frac{|\{i \in \mathcal{A} : n_{\text{ver}, i} \ge 1 \land n_{\text{bad}, i} = 0\}|}{|\mathcal{A}|}, \qquad \text{Unsupported Rate} = \frac{|\{i \in \mathcal{A} : n_{\text{ver}, i} = 0\}|}{|\mathcal{A}|}$$

$$\text{Hallucinated Citation Rate} = \frac{\sum_{s \in \mathcal{S}} \mathbf{1}\bigl[\neg V(s, \mathcal{D})\bigr]}{|\mathcal{S}|}$$

On binary clinical concepts, precision $= \text{TP}/(\text{TP}+\text{FP})$, recall $= \text{TP}/(\text{TP}+\text{FN})$, and $F_1 = 2\,\text{TP}/(2\,\text{TP}+\text{FP}+\text{FN})$ weight all errors uniformly unless paired with explicit omission severity weights $w_i$ and abstention tracking.

### 3.3 Inter-Rater Reliability (Unweighted and Weighted Cohen's $\kappa$)

Following Cohen (1960, 1968), for $K$ categories with observed joint proportion matrix $p_{rc}$ and independence-expected matrix $e_{rc} = p_{r\cdot} p_{\cdot c}$:

$$\kappa = 1 - \frac{\sum_{r=1}^K \sum_{c=1}^K \omega_{rc}\,p_{rc}}{\sum_{r=1}^K \sum_{c=1}^K \omega_{rc}\,e_{rc}}$$

with disagreement weights:

- **Unweighted:** $\omega_{rc} = \mathbf{1}[r \neq c]$.
- **Linear-weighted:** $\omega_{rc} = |r - c| / (K - 1)$.
- **Quadratic-weighted:** $\omega_{rc} = (r - c)^2 / (K - 1)^2$.

When `patient_ids` are supplied, bootstrap confidence intervals resample entire *patients* rather than individual notes so within-patient correlation is preserved.

### 3.4 Privacy-Preserving Provenance and Edge Cases

- **Strict in-memory text isolation:** `ClinicalDocument.text`, `EvidenceSpan.quoted_text`, and `ExtractedClaim.rationale_unverified` are never emitted by `to_summary_dict()` or `ExtractionAuditResult.to_dict()`. Only pseudonymous identifiers, character lengths/offsets, and SHA-256 digests (`text_sha256`, `quote_sha256`, `prompt_sha256`, `retrieval_corpus_sha256`) cross export boundaries.
- **Provenance does not verify reasoning:** Verified character offsets prove only that the cited quote exists in the source note—never that an LLM's free-text rationale causally determined its extracted value (Turpin et al., 2023). PyNumbra emits `Finding(code="reasoning_not_verified")` unconditionally on every audit.
- **Edge cases:** `abstained=True` requires `value=None`; all-abstained cohorts return `None` for `selective_accuracy`, `evidence_grounding_rate`, and `unsupported_claim_rate`; zero-span cohorts return `None` for `hallucinated_citation_rate`; single-category inter-rater cohorts return $\kappa = 1.0$.

### 3.5 Verified Primary References

1. Chapman, W. W., Bridewell, W., Hanbury, P., Cooper, G. F., & Buchanan, B. G. (2001). A simple algorithm for identifying negated findings and diseases in discharge summaries. *Journal of Biomedical Informatics*, 34(5), 301–310. <https://doi.org/10.1006/jbin.2001.1029>
2. Harkema, H., Dowling, J. N., Thornblade, T., & Chapman, W. W. (2009). ConText: An algorithm for determining negation, experiencer, and temporal status from clinical reports. *Journal of Biomedical Informatics*, 42(5), 839–851. <https://doi.org/10.1016/j.jbi.2009.05.002>
3. Uzuner, Ö., South, B. R., Shen, S., & DuVall, S. L. (2011). 2010 i2b2/VA challenge on concepts, assertions, and relations in clinical text. *Journal of the American Medical Informatics Association*, 18(5), 552–556. <https://doi.org/10.1136/amiajnl-2011-000203>
4. Liu, N. F., Zhang, T., & Liang, P. (2023). Evaluating Verifiability in Generative Search Engines. *Findings of the Association for Computational Linguistics: EMNLP 2023*, 7001–7025. <https://doi.org/10.18653/v1/2023.findings-emnlp.467>
5. Turpin, M., Michael, J., Perez, E., & Bowman, S. R. (2023). Language Models Don't Always Say What They Think: Unfaithful Explanations in Chain-of-Thought Prompting. *Advances in Neural Information Processing Systems 36 (NeurIPS 2023)*. <https://doi.org/10.48550/arXiv.2305.04388>
6. Cohen, J. (1960). A coefficient of agreement for nominal scales. *Educational and Psychological Measurement*, 20(1), 37–46. <https://doi.org/10.1177/001316446002000104>
7. Cohen, J. (1968). Weighted kappa: Nominal scale agreement with provision for scaled disagreement or partial credit. *Psychological Bulletin*, 70(4), 213–220. <https://doi.org/10.1037/h0026256>

---

## 4. How PyNumbra Enforces This

### 4.1 Verified Python API Example

```python
from pynumbra.core import (
    CaseRef,
    ClinicalDocument,
    EvidenceSpan,
    ExtractedClaim,
    ExtractionRecord,
)
from pynumbra.evaluation import (
    compute_inter_rater_agreement,
    evaluate_structured_extraction,
)

# 1. Construct an imaging-optional in-memory document (raw text excluded from summaries)
doc = ClinicalDocument(
    doc_id="DOC_001",
    text="PATHOLOGY REPORT: Biomarker assay positive. No residual tumor at inked margins.",
    case=CaseRef(case_id="CASE_001"),
    document_type="pathology_report",
)
span = EvidenceSpan(doc_id="DOC_001", start=18, end=42, quoted_text="Biomarker assay positive")
assert span.verify_against(doc)
safe_doc_meta = doc.to_summary_dict()  # Contains doc_id, char_count, and text_sha256 only

# 2. Record grounded claims and explicit abstentions (value=None when abstained=True)
pred = ExtractionRecord(
    case=CaseRef(case_id="CASE_001"),
    model_name="grounded_extractor_v1",
    claims=(
        ExtractedClaim("biomarker_status", "positive", evidence=(span,), confidence=0.96),
        ExtractedClaim("margin_status", None, abstained=True, confidence=0.85),
    ),
)

# 3. Audit accuracy, omission severity weights, abstention, and citation grounding
audit = evaluate_structured_extraction(
    [pred],
    references={"CASE_001": {"biomarker_status": "positive", "margin_status": None}},
    documents={"DOC_001": doc},
    field_weights={"biomarker_status": 5.0, "margin_status": 3.0},
    normalize_whitespace=False,
    case_insensitive_strings=True,
)
audit_json = audit.to_dict()  # Privacy-safe ClaimProvenanceRow entries + KPI denominators

# 4. Quantify human annotation agreement with patient-clustered bootstrap CIs
ira = compute_inter_rater_agreement(
    rater_a,
    rater_b,
    weighting="linear",
    categories=["absent", "indeterminate", "mixed", "present"],
    patient_ids=patient_ids,
    ci_level=0.95,
    n_bootstrap=500,
    seed=42,
)
```

Extracted structured claims join cleanly into `FeatureTable` and `MultimodalCase` cohorts alongside clinical, genomic, and proteomic features—with zero imaging requirement.

### 4.2 Exceptions and Structured `Finding` Diagnostics

| Mechanism | Symbol / Code | Severity / Type | Trigger |
| --- | --- | --- | --- |
| Exception | `ContractViolationError` | Fatal | Invalid `doc_id` identifier, out-of-bounds `section_offsets`, invalid `EvidenceSpan` (`start >= end`), `abstained=True` with non-`None` `value`, non-finite claim value, `confidence` outside `[0, 1]`, duplicate `field_name` in `ExtractionRecord`, duplicate `case_id` in `evaluate_structured_extraction`, non-positive `field_weights`, invalid `weighting`/`categories`/`ci_level` |
| Exception | `InputError` | Fatal | `slice_span` out of bounds, empty `predictions`, missing reference entry for a `case_id`, empty reference fields, mismatched `rater_a`/`rater_b`/`patient_ids` lengths |
| Finding | `reasoning_not_verified` | `info` | Unconditionally emitted by `evaluate_structured_extraction`: span verification confirms character provenance only, not causal reasoning faithfulness |
| Finding | `hallucinated_citations_detected` | `warning` | Emitted whenever one or more cited evidence spans fail document lookup or offset/quote verification |

### 4.3 Studio Boundary, Offline Privacy & Companion Resources

PyNumbra runs strictly offline with **zero PHI egress**: core extraction contracts make no external LLM API calls, keep raw note text and quoted strings solely in memory, and never emit raw clinical text into manifests or JSON exports. In **PyNumbra Studio**, the **Discovery & NLP** view displays privacy-safe `ClaimProvenanceRow` audit records (`case_id`, `doc_id`, `field_name`, `exact_match`, `abstained`, `span_status`, `[start:end]`, `doc_sha256`) and KPI denominators computed exclusively in Python, presenting a graceful empty state when a tabular-only cohort carries no NLP audit records.

- **Method Card & ADR:**
  - [Clinical NLP Provenance Auditing, Representation Geometry & Failure Discovery](../methods/clinical-nlp-representation-and-failure-discovery.md)
  - [ADR-0019](../adr/0019-clinical-nlp-representation-and-failure-discovery.md)
- **Interactive Curriculum Notebook:**
  - {doc}`/_generated/notebooks/12_clinical_nlp_representation_and_failure_discovery`
