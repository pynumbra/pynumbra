# ADR-0021: Multi-Modality DICOM/SEG Ingestion, Radiobiology, Clinical QA Analytics, and Optional `[viz]` Extra

- **Status:** Accepted
- **Date:** 2026-12-14

## Context

Validating PyNumbra against real public collections (`Vestibular-Schwannoma-SEG`, `NSCLC-Radiomics`, `Pancreatic-CT-CBCT-SEG`, and `cBioPortal` multi-omics) and end-to-end biomedical AI workflows surfaced recurring general-purpose gaps:

1. `load_ct_series` intentionally rejects `MR`/`PT` series, leaving researchers without validated non-CT DICOM loaders, `SEG` binary mask loaders, or modality-agnostic `align_rt_volume`.
2. Core analytics lacked pure-NumPy radiobiology (`BED`/`EQD2`, multi-course EQD2 accumulation, declarative DVH constraints), AAPM TG-263 ROI auditing, DVF image warping, IBSI-aligned 3D radiomics + leakage-free ComBat harmonization, and hierarchical multi-lesion patient stratification.
3. Evaluation lacked 3D Gamma pass-rate QA, segmentation Added Path Length (APL), Vickers & Elkin Decision Curve Analysis, Aalen–Johansen competing-risks cumulative incidence, and patient-clustered Cohen's kappa inter-rater agreement.
4. Notebook workflows repeatedly needed lightweight orthogonal slice, DVH, and decision-curve plotting without importing `matplotlib` into `core/`.

## Decision

1. **Keep `core/` pure NumPy + stdlib:** Implement `radiobiology.py`, `nomenclature.py`, `radiomics.py`, `warp_image_dvf` (`resampling.py`), `FeatureTable.combat_harmonize` (`tabular.py`), and `CaseRecord.lesion_id` / `patient_stratify_labels` (`splits.py`) without any `scipy`, `pydicom`, or UI dependencies.
2. **Keep `imaging/` explicit about modality semantics:** Add `load_mr_series`, `load_pet_series`, `load_cbct_series`, `load_dicom_seg`, `align_rt_volume`, and public-corpus dataset parsers (`load_cbioportal_study_json`, `load_openkbp_case_csv`) while preserving `load_ct_series` and `align_rt_case` backward compatibility. Never fabricate Hounsfield Units for MR or SUVs for PET.
3. **Extend `evaluation/` with clinical QA and utility metrics:** Add `compute_gamma_index` (`dose.py`), `added_path_length_mm` (`segmentation.py`), `decision_curve_analysis` (`decision.py`), `evaluate_competing_risks` (`survival.py`), and `compute_inter_rater_agreement` (`extraction.py`).
4. **Add lazy `viz` optional extra (`matplotlib>=3.8`):** Place plotting helpers in `src/pynumbra/viz/plotting.py` using `importlib.import_module("matplotlib.pyplot")` lazily inside functions only, raising `UnsupportedInputError` when absent. `matplotlib` uses a permissive PSF/BSD-compatible license and never enters `core/` or `tests/unit/test_architecture.py` allowed imports for core layers.

## Consequences

- Multi-modality DICOM/RT/SEG workflows, radiobiological dose conversions, clinical utility curves, and inter-rater audits run out of the box on CPU with deterministic JSON serialization and `ProcessingStep` lineage.
- `core` runtime dependencies remain strictly `numpy` and `pydicom`.
- Future extensions (e.g., `highdicom` for fractional/DICOM-RT SEG export or `PyRadiomics` adapters) remain cleanly pluggable without breaking core contracts.

## Alternatives Considered

- **Requiring `scipy`, `PyRadiomics`, or `matplotlib` in core dependencies:** Rejected per ADR-0002 to keep the base wheel minimal and free of heavy compiled or GUI dependencies.
- **Silently coercing MR/PET into `load_ct_series`:** Rejected per scientific integrity rules; modality-specific units and caveats must remain explicit.

## Open Questions

- Evaluate optional `pylibjpeg` / `python-gdcm` decoder extras for compressed transfer syntaxes in public TCIA collections.
