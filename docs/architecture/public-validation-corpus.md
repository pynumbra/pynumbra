# Public Validation Corpus

To verify PyNumbra against eclectic, real-world clinical imaging, radiotherapy, and multi-omic data **without ever committing patient data, DICOM files, or model weights to Git**, the repository includes a reproducible local validation harness:

- Script: [`scripts/fetch_and_validate_public_corpus.py`](../../scripts/fetch_and_validate_public_corpus.py)
- Local storage: `data/public_validation/` (covered by `data/` in `.gitignore` and never tracked by Git)

## Why Real-World Public Data Matters

Synthetic DICOM phantoms verify exact mathematical ground truth and analytical limits cleanly, but real multi-center archives expose empirical edge cases that pure synthetic data miss:

1. Out-of-order `InstanceNumber` vs. physical slice coordinate positions.
2. Mixed modalities inside a single patient/study folder (`CT`, `MR`, `RTSTRUCT`, `RTDOSE`, `RTPLAN`, `SEG`, `SR`).
3. Subtle `FrameOfReferenceUID`, gantry/slice-spacing jitter, compressed transfer syntaxes, or `RescaleType` variations.
4. Real `RTSTRUCT` contour geometry (open/nested polygons, non-uniform slice correspondence) and `RTDOSE` scaling/summation headers.
5. Real de-identified clinical and genomic cohort tables (`TP53`, `PIK3CA`, `CDKN2A`, `NOTCH1`, survival endpoints, explicit missingness and `sample_by_patient` profiling boundaries) exercised by `load_cbioportal_study_json`, and pseudonymized CSV cohorts (optional site and survival columns) exercised by `load_cohort_csv` and PyNumbra Studio.

## Selected Public De-Identified Sources

All sources below are publicly accessible without restricted credentials and are downloaded on demand by `scripts/fetch_and_validate_public_corpus.py`:

| Dataset / Source | Modalities Included | What It Exercises in PyNumbra |
| --- | --- | --- |
| **TCIA `Pancreatic-CT-CBCT-SEG`** | `CT` + `RTSTRUCT` + `RTDOSE` | Series discovery, paired CT + RTSTRUCT + RTDOSE loading, `align_rt_case`, physical DVH computation, identifier-free `CaseManifest` check |
| **TCIA `Vestibular-Schwannoma-SEG`** | `MR` + `RTSTRUCT` + `RTDOSE` + `RTPLAN` | Multi-modality `load_mr_series` ingestion, clean CT-loader rejection of `MR` (`UnsupportedInputError`), `FrameOfReferenceUID` mismatch safeguard on `RTDOSE`, and sanitized `RTPLAN` metadata inspection |
| **TCIA `NSCLC-Radiomics`** | `CT` + `RTSTRUCT` + `SEG` | Lung CT discovery & loading alongside `RTSTRUCT` and binary `load_dicom_seg` mask alignment |
| **cBioPortal Public TCGA (`hnsc_tcga`)** | Clinical attributes + somatic mutations + mRNA z-scores (JSON) | `load_cbioportal_study_json` pseudonymization, `sample_by_patient`-aware missingness (preventing silent wild-type zero-imputation), overall & subgroup-stratified KM curves (`OS` / `DFS`), cohort integrity audit & multi-site survival/survival DCA/leave-site-out recalibration views (schema 2.0), and Studio Tab 1/4/5/6 verification |

## Running Locally

```sh
uv run python scripts/fetch_and_validate_public_corpus.py
```

Pass `--force` to re-download cached series. The script reports exact series counts, geometry/DVH results, privacy checks on exported manifests, and any real-world DICOM/RT edge cases encountered without suppressing exceptions.

> **Privacy Reminder:** Never commit anything under `data/`, never attach downloaded files in PRs/issues, and never upload downloaded data to unauthorized third-party services.
