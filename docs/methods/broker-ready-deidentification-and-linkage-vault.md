# Scientific Method Card: Broker-Ready De-Identification Pipeline and Separated Linkage Vault

- **Artifacts module:** `pynumbra.artifacts.deid` (`DEID_DISCLAIMER`, `DEID_RECEIPT_SCHEMA`, `DEID_RECEIPT_SCHEMA_VERSION`, `DICOM_CID_7050_MEANINGS`, `HIPAA_LOW_POPULATION_ZIP3_PREFIXES`, `DeidPolicy`, `TabularDeidConfig`, `QuarantinedItem`, `TabularDeidResult`, `DeidAuditReceipt`, `VaultFormat`, `PseudonymRegistry`, `validate_vault_path`, `deidentify_tabular_csv`, `build_deid_receipt`, `write_deid_receipt`)
- **Imaging module (`pydicom`-isolated):** `pynumbra.imaging.deid` (`DicomDeidResult`, `deidentify_dicom_directory`)
- **CLI:** `pynumbra deid` (chains directly into `pynumbra report --publish-bundle --deid-receipt`)
- **ADR:** [ADR-0031](../adr/0031-broker-ready-deidentification-and-linkage-vault.md)

## 1. Purpose & Scope

Provide a local, fail-closed, cross-modal upstream de-identification pipeline that converts raw DICOM imaging directories and linked clinical/omics CSV tables into a clean, pseudonymized research workspace with a physically separated linkage vault and a privacy-verified `deid_receipt.json` provenance artifact.

This pipeline is imaging-optional: tabular CSV cohorts can be scrubbed independently without `pydicom`, and both axes share a single `PseudonymRegistry` so cohort joins, longitudinal intervals, and DICOM UID back-references remain coherent across modalities.

Explicit exclusions and non-certification framing:

- Outputs are **pseudonymized/de-identified** per the DICOM PS3.15 Basic Application Level Confidentiality Profile with named Part 16 CID 7050 options and HIPAA Safe Harbor tabular transforms.
- This software does **not** certify legal anonymization, does **not** inspect arbitrary pixel arrays for burned-in text on conventional imaging modalities, and does **not** substitute for the organizational separation of an institutional honest broker.

## 2. Algorithms & Safeguards

- **Non-Hash Cross-Modal Pseudonyms (`PseudonymRegistry`):**
  - Generates sequential random pseudonyms (`PAT_0001`, `CASE_0001`, `ID_0001`), per-patient random date offsets (default `date_shift_min_days=-365` to `date_shift_max_days=-1`), and `2.25.<128-bit random int>` DICOM UID remappings using `secrets.SystemRandom` (or an explicit `seed` strictly for reproducible synthetic testing). Raw identifiers are never hashed to derive pseudonyms or offsets (per HIPAA 45 CFR 164.514(c)).
  - Randomizes patient assignment order so sequential labels do not correlate with sorted raw IDs.
- **Separated Linkage Vault (`validate_vault_path`, `PseudonymRegistry.save_vault`):**
  - Resolves symlinks and `..` traversal segments and rejects (`ContractViolationError`) any vault path equal to, inside, or overlapping `output_dir`, `input_dirs`, or `quarantine_dir`.
  - Enforces POSIX `0o600` file permissions and supports:
    - `vault_format="encrypted"` (default): AES-256-GCM with scrypt key derivation via lazily imported optional `cryptography` (fails loudly if absent or passphrase missing).
    - `vault_format="json"`: explicit opt-in plaintext JSON with `0o600` permissions and mandatory `vault_unencrypted_json_os_encryption_required` warning.
    - `vault_path=None` (`--no-vault`): irreversible one-way mode emitting `vault_not_persisted_one_way`.
- **HIPAA Safe Harbor Tabular Scrubber (`deidentify_tabular_csv`):**
  - Maps `patient_col`, `case_col`, and `id_cols` via the shared `PseudonymRegistry`.
  - Aggregates numeric ages `> 89` to `"90+"`.
  - Truncates US ZIP codes to 3 digits and maps all 17 HIPAA low-population Census prefixes (`HIPAA_LOW_POPULATION_ZIP3_PREFIXES`) to `"000"`.
  - Transforms `date_cols` via `date_mode="shift"` (per-patient random offset), `"relative"` (integer days from `index_date_col`), or `"drop"`.
  - Fails closed on unhandled free-text or suspected PHI columns unless explicitly listed in `drop_cols` or `allow_free_text_cols` (emitting `free_text_human_qa_required`).
  - Scans the scrubbed table for residual raw identifiers, ZIPs, unshifted per-row dates, host paths, UIDs, and contact patterns before atomic write.
- **DICOM PS3.15 Annex E Scrubber & Coherent UID Graph (`deidentify_dicom_directory`):**
  - Applies the Basic Application Level Confidentiality Profile (`DCM 113100`) recursively across top-level tags and nested sequences and records exact Part 16 CID 7050 codes in `(0012,0064) De-identification Method Code Sequence`:
    - `113100` — Basic Application Confidentiality Profile (always applied)
    - `113105` — Clean Descriptors Option (`clean_descriptors=True`)
    - `113107` — Retain Longitudinal Temporal Information Modified Dates Option (`retain_modified_dates=True`)
    - `113108` — Retain Patient Characteristics Option (`retain_patient_characteristics=True`; ages `> 89` aggregated to `090Y`)
    - `113109` — Retain Device Identity Option (`retain_device_identity=True`; scanner manufacturer/model/serial/station/software/detector only)
    - `113111` — Retain Safe Private Option (`retain_safe_private=True`; requires non-empty `safe_private_allowlist`)
    - `113112` — Retain Institution Identity Option (`retain_institution_identity=True`; `InstitutionName`, `InstitutionCodeSequence`, `InstitutionalDepartmentName` kept separate from `113109`)
  - Scrubs identifying `file_meta` attributes, removes PS3.15 Annex E `X` tags (including `OriginalAttributesSequence`, review tags in group `300E`, `ResponsiblePerson`/`ResponsibleOrganization`, `ClinicalTrial*`, and `ConsultingPhysician*`), and strips non-allowlisted odd-group private tags (`>= 0x0009`), `60xx` overlay groups, and `50xx` curve groups by default.
  - Consistently remaps primary and nested RT/SEG UID back-references via the shared `PseudonymRegistry` while preserving pixel arrays, `RescaleSlope`/`RescaleIntercept`, `DoseGridScaling`, `GridFrameOffsetVector`, and physical geometry attributes.
  - Scopes instances missing `PatientID` per `StudyInstanceUID` (`dicom_missing_patient_id_scoped_to_study`).
- **Truthful `(0012,0062)` Semantics & Fail-Closed Quarantine:**
  - `(0012,0062) Patient Identity Removed` remains `"NO"` on header-only passes, empty runs (`n_files_written == 0`), or any run with quarantined files; it is set to `"YES"` only when `pixel_phi_verified=True` is explicitly attested, at least one file was written, **and** zero files were quarantined.
  - Automatically quarantines `SC`, `US`, `DOC`, high-risk SOP classes, unreadable/corrupt DICOM files, and instances with `(0028,0301) BurnedInAnnotation = 'YES'` (or absent on high-risk modalities), excluding them from the clean output directory and recording only path-free SHA-256 digests and reason codes in `QuarantinedItem` (optionally copying to a separated `quarantine_dir`).
  - Emits `facial_anatomy_defacing_review_required` when head/neck or facial anatomical descriptors are detected.
- **Privacy-Gated Receipt & ADR-0030 Chaining (`build_deid_receipt`, `write_deid_receipt`):**
  - Verifies `DeidAuditReceipt` through `audit_export_privacy` before atomic RFC-8259 JSON write (`allow_nan=False`), guaranteeing direct compatibility with `load_and_verify_deid_receipt` and `pynumbra report --publish-bundle --deid-receipt`.
  - `pynumbra deid` stages outputs in a sibling temp directory and performs a two-phase atomic commit with rollback for both `--out` and `--vault-out`.

## 3. Parameters & Tolerances

- `DeidPolicy` defaults: `profile="PS3.15_AnnexE_Basic"`, `policy_version="1.0.0"`, all CID 7050 retention options `False`, `pixel_phi_verified=False`, `strip_private_tags=True`, `strip_overlays=True`, `strip_curves=True`, `date_shift_min_days=-365`, `date_shift_max_days=-1`, `quarantine_high_risk_modalities=("SC", "US", "DOC")`, `check_facial_anatomy=True`.
- `TabularDeidConfig` defaults: `date_mode="shift"`, optional `patient_col`/`case_col`/`id_cols`/`date_cols`/`age_col`/`zip_col`/`drop_cols`/`free_text_cols`/`allow_free_text_cols`/`index_date_col`.
- `pynumbra deid` requires an explicit vault decision (`--vault-out PATH` or `--no-vault`), defaults `--vault-format` to `"encrypted"` (passphrase read from `--vault-passphrase-env`, defaulting to `PYNUMBRA_VAULT_PASSPHRASE`), and defaults `--recursive` to `True` (`--no-recursive` scans top level only).

## 4. Rejection Conditions & Findings

- Hard rejections raise `ContractViolationError`, `InputError`, or `UnsupportedInputError`:
  - Overlapping or co-located `--vault-out`, `--out`, `--quarantine-dir`, or input paths.
  - Missing explicit vault choice (`--vault-out` or `--no-vault`), missing encrypted passphrase environment variable, or missing optional `cryptography` when `vault_format="encrypted"`.
  - Unhandled free-text or suspected PHI columns in CSV inputs, or residual canary/PHI leaks detected before receipt or CSV commit.
- Non-fatal structured `Finding` codes:
  - `artifacts/deid.py`: `vault_unencrypted_json_os_encryption_required` (`warning`), `free_text_human_qa_required` (`warning`), `tabular_shifted_dates_retained` (`info`), `pseudonym_rng_seeded` (`info`), `vault_not_persisted_one_way` (`info`), `dicom_patient_identity_removed_no` (`info`).
  - `imaging/deid.py`: `dicom_missing_patient_id_scoped_to_study` (`warning`), `dicom_high_risk_files_quarantined` (`warning`), `facial_anatomy_defacing_review_required` (`warning`), `dicom_safe_private_retained` (`info`), `dicom_modified_dates_retained` (`info`).

## 5. Known Limitations

- Header-only scrubbing cannot detect arbitrary burned-in pixel PHI on conventional imaging modalities; human or dedicated OCR review is required before attesting `pixel_phi_verified=True`.
- `date_mode="shift"` and DICOM `113107` retain calendar-shaped dates to preserve intra-patient intervals; confirm whether `date_mode="relative"` or `"drop"` is required under your governance protocol.
- Encrypted vault persistence requires installing the optional `cryptography` package separately.
- Plaintext JSON vaults (`vault_format="json"`) rely on POSIX `0o600` permissions and OS-level full-disk encryption managed by the honest broker.
- Free-text allowlisting (`allow_free_text_cols`) does not perform automated NLP redaction; manual human QA is mandatory.

## 6. Validation Evidence & References

- Unit tests covering contracts, `PseudonymRegistry`, vault separation/encryption, HIPAA Safe Harbor tabular transforms, DICOM PS3.15 Annex E scrubbing, UID-graph coherence, quarantine, and `(0012,0062)` truthfulness in `tests/unit/test_deid.py`.
- End-to-end CLI tests (atomic staging, rollback, explicit vault requirement, and `pynumbra report --publish-bundle --deid-receipt` chaining) in `tests/integration/test_deid_cli.py`.
- Architecture layering enforcement in `tests/unit/test_architecture.py` (`pydicom` isolated inside `imaging/deid.py`; `cryptography` lazily imported in `artifacts/deid.py`).
- Standards referenced: DICOM PS3.15 Annex E (Basic Application Level Confidentiality Profile) and Part 16 CID 7050; HIPAA Privacy Rule De-identification Standard, 45 CFR 164.514(b)–(c).
