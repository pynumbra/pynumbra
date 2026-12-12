# Scientific Method Documentation

Every implemented scientific ingestion, transformation, evaluation, or analysis method in PyNumbra must have a concise method card in `docs/methods/` covering:

1. **Purpose & Scope** — Mathematical goal, supported inputs, and explicit exclusions.
2. **Algorithm & Equations** — Exact formulas, coordinate conventions, and units.
3. **Parameters & Tolerances** — Defaults and scientific justification.
4. **Rejection Conditions & Findings** — What fails loudly vs. what raises non-fatal warnings.
5. **Known Limitations** — Assumptions that can break on real-world clinical cohorts.
6. **Validation Evidence & References** — Analytical tests, reference-oracle parity, and DICOM/literature citations.
