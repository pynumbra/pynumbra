# ADR-0031: Broker-Ready De-Identification Pipeline and Separated Linkage Vault

- **Status:** Accepted
- **Date:** 2026-12-31

## Context

Phase 1 of PyNumbra's privacy-to-publication pipeline (ADR-0030) introduced a fail-closed outbound privacy gate, small-cell suppression, deterministic publication tables, metadata-stripped figures, and staged publication bundles with an optional `deid_receipt` SHA-256 hook. Research teams working under IRB-approved honest-broker protocols also need a local, reproducible **upstream** de-identification step (`pynumbra deid`) that converts raw DICOM imaging and linked clinical/omics CSV tables into a clean workspace before analysis and publication.

Without a principled upstream scrubber, five concrete failure modes occur repeatedly:

1. **Cross-modal linkage breakage:** Scrubbing imaging and tabular files independently assigns incompatible patient IDs or date shifts, breaking downstream cohort joins and longitudinal intervals.
2. **Re-identification via deterministic hashing:** Deriving pseudonyms or date shifts by hashing raw MRNs or patient IDs violates HIPAA 45 CFR 164.514(c) because dictionaries of candidate MRNs enable trivial linkage attacks.
3. **Co-located linkage vaults:** Saving the re-identification key inside the clean research output directory (or source input directory) defeats physical separation between the honest broker and the research workspace.
4. **Silent UID-graph corruption and burned-in pixel PHI:** Naive DICOM stripping breaks RTSTRUCT/RTDOSE/SEG back-references, silently discards geometry/scaling attributes, or falsely stamps `(0012,0062) Patient Identity Removed = 'YES'` on a header-only pass while passing high-risk modalities (`SC`, `US`, `DOC`) containing burned-in text.
5. **Overstated compliance claims:** Software tools cannot certify legal anonymization or substitute for the organizational separation of an institutional honest broker.

## Decision

1. **Shared Cross-Modal `PseudonymRegistry` and Separated Linkage Vault (`src/pynumbra/artifacts/deid.py`):**
   - Keep `artifacts/deid.py` strictly free of `pydicom` and static optional dependencies (`cryptography` is imported lazily via `importlib.import_module` only when `vault_format='encrypted'`).
   - Implement frozen `slots=True` contracts: `DeidPolicy`, `TabularDeidConfig`, `QuarantinedItem`, `TabularDeidResult`, and `DeidAuditReceipt` (with strict RFC-8259 `allow_nan=False` JSON, `.to_markdown()`, static literal `Finding` codes, and exact schema compatibility with ADR-0030's `load_and_verify_deid_receipt`).
   - `PseudonymRegistry` generates random sequential non-hash pseudonyms (`PAT_0001`, `CASE_0001`, `ID_0001`), per-patient random date offsets (default `-365..-1` days; sampled via `secrets.SystemRandom` unless an explicit `seed` is passed strictly for reproducible synthetic tests), and consistent `2.25.<128-bit random int>` DICOM UID remappings (never derived by hashing raw identifiers per HIPAA 45 CFR 164.514(c)).
   - `validate_vault_path` resolves symlinks and `..` traversal segments and refuses (`ContractViolationError`) any vault path resolving inside or equal to `output_dir`, `input_dirs`, or `quarantine_dir`.
   - Vault persistence enforces POSIX `0o600` file permissions and supports:
     - `vault_format="encrypted"` (default): AES-256-GCM with scrypt key derivation via lazily imported optional `cryptography` (requires passphrase/key; fails loudly when absent, zero custom crypto primitives).
     - `vault_format="json"`: explicit opt-in plaintext JSON with `0o600` permissions and a mandatory `vault_unencrypted_json_os_encryption_required` warning finding.
     - `vault_path=None` (`--no-vault`): irreversible one-way mode emitting `vault_not_persisted_one_way`.

2. **HIPAA Safe Harbor Tabular Scrubber (`src/pynumbra/artifacts/deid.py`):**
   - `deidentify_tabular_csv(...)` maps `patient_col`/`case_col`/`id_cols` via the shared `PseudonymRegistry`, aggregates ages `> 89` to `"90+"`, truncates 5-digit (or ZIP+4 / 3-digit) US ZIP codes to 3 digits while mapping all 17 HIPAA low-population Census prefixes (`036, 059, 063, 102, 203, 556, 692, 790, 821, 823, 830, 831, 878, 879, 884, 890, 893`) to `"000"`, transforms dates via `"shift"` (per-patient random offset), `"relative"` (integer days from index date), or `"drop"`, and fails closed on unhandled free-text or suspected PHI columns unless explicitly dropped or allowed (with mandatory `free_text_human_qa_required` warning finding).
   - Verifies zero raw patient IDs, raw ZIPs, unshifted per-row dates, host paths, UIDs, or contact patterns remain before atomic write.

3. **DICOM PS3.15 Annex E Scrubber & Coherent UID Graph (`src/pynumbra/imaging/deid.py`):**
   - Isolates all `pydicom` usage inside `imaging/deid.py`.
   - Applies the Basic Application Level Confidentiality Profile (`DCM 113100`) recursively across top-level tags and nested sequences, writing exact applied Part 16 CID 7050 codes into `(0012,0064) De-identification Method Code Sequence`:
     - `113100` Basic Application Confidentiality Profile (always applied)
     - `113105` Clean Descriptors Option (`clean_descriptors=True`)
     - `113107` Retain Longitudinal Temporal Information Modified Dates Option (`retain_modified_dates=True`)
     - `113108` Retain Patient Characteristics Option (`retain_patient_characteristics=True`; ages `> 89` aggregated to `090Y`)
     - `113109` Retain Device Identity Option (`retain_device_identity=True`; scanner manufacturer/model/serial/station/software/detector only)
     - `113111` Retain Safe Private Option (`retain_safe_private=True`, requires explicit non-empty `safe_private_allowlist`)
     - `113112` Retain Institution Identity Option (`retain_institution_identity=True`; `InstitutionName`, `InstitutionCodeSequence`, `InstitutionalDepartmentName` kept separate from `113109`)
   - Scrubs and verifies `file_meta` identifying fields (`SourceApplicationEntityTitle`, `PrivateInformation`, `PrivateInformationCreatorUID`), removes PS3.15 Annex E X tags including `OriginalAttributesSequence`, review tags in group `300E` (`ReviewDate`, `ReviewTime`, `ReviewerName`, preserving `RTPlanGeometry` in `300A`), `ResponsiblePerson`/`ResponsibleOrganization`, `ClinicalTrial*`, `ConsultingPhysician*`, and `IssuerOfPatientIDQualifiersSequence`, and strips all non-allowlisted odd-group private tags (`>= 0x0009`), `60xx` overlay groups, and `50xx` curve groups by default.
   - Consistently remaps `StudyInstanceUID`, `SeriesInstanceUID`, `SOPInstanceUID`, `FrameOfReferenceUID`, `MediaStorageSOPInstanceUID`, `IrradiationEventUID`, `DoseReferenceUID`, `RelatedFrameOfReferenceUID`, and all nested RT/SEG back-references (`ReferencedSOPInstanceUID`, `ReferencedFrameOfReferenceUID`, `ContourImageSequence`, `ReferencedRTPlanSequence`, `ReferencedSeriesSequence`, `ReferencedStudySequence`, `ReferencedStructureSetSequence`, `ReferencedDoseSequence`, `DerivationImageSequence`, `SourceImageSequence`) via the shared `PseudonymRegistry` while preserving pixel data, `RescaleSlope`/`RescaleIntercept`, `DoseGridScaling`, `GridFrameOffsetVector`, and physical geometry attributes.
   - Scopes missing `PatientID` per `StudyInstanceUID` (with `dicom_missing_patient_id_scoped_to_study` warning) and randomizes patient pseudonym assignment order via the registry RNG so sequential `PAT_0001..PAT_000N` labels do not correlate with sorted raw IDs.

4. **Truthful `(0012,0062)` Semantics and Fail-Closed Pixel Quarantine (`src/pynumbra/imaging/deid.py`):**
   - `(0012,0062) Patient Identity Removed` is **never** set to `"YES"` on a header-only pass, on an empty run (`n_files_written == 0`), or when any file was quarantined. It remains `"NO"` (with explicit `DeidentificationMethod` text without mid-code truncation) unless `pixel_phi_verified=True` is explicitly attested, at least one file was emitted, **and** zero files were quarantined.
   - Automatically quarantines any `SC`, `US`, `DOC`, high-risk SOP class UID, unreadable/corrupt `.dcm` or `DICM`-preamble file, or instance with `(0028,0301) BurnedInAnnotation = 'YES'` (or absent on high-risk modalities), excluding it from the clean output workspace and recording only its path-free SHA-256 digest and reason code in `deid_receipt.json` (optionally copying to a separated `quarantine_dir` validated outside `output_dir` and `input_dir`, cleaning up newly copied files on Pass 2 failure).
   - Emits `facial_anatomy_defacing_review_required` when head/neck or facial anatomical descriptors are detected.

5. **Verified Receipt, ADR-0030 Chain, and `pynumbra deid` CLI (`src/pynumbra/cli/main.py`):**
   - `build_deid_receipt(...)` / `write_deid_receipt(...)` run ADR-0030's `audit_export_privacy` fail-closed over `deid_receipt.json` before atomic write, guaranteeing compatibility with `pynumbra report --publish-bundle --deid-receipt` without raw paths, raw MRNs, raw dates, or raw UIDs.
   - `pynumbra deid` requires an explicit vault decision (`--vault-out` or `--no-vault`), stages outputs in a sibling temp directory, rolls back newly written vault files on failure, and commits atomically.

## Honest Broker & Non-Certification Framing

- Running `pynumbra deid` produces **pseudonymized/de-identified** outputs per the DICOM PS3.15 Basic Application Level Confidentiality Profile with named CID 7050 options and HIPAA Safe Harbor tabular transforms.
- This software does **not** certify anonymization, does **not** detect arbitrary burned-in pixel PHI on conventional imaging modalities, and does **not** satisfy IRB, HIPAA, or GDPR honest-broker requirements on its own.
- An institutional honest broker is an **organizational role independent of the research team** responsible for vault custody, pixel/free-text QA, and legal release authorization.

## Consequences

- **Positive:**
  - Zero new required runtime dependencies and zero `pyproject.toml` or `uv.lock` changes.
  - Strict package layering preserved (`pydicom` isolated in `imaging/deid.py`, `cryptography` lazily imported in `artifacts/deid.py`).
  - Seamless cross-modal linkage across DICOM CT/RTSTRUCT/RTDOSE/SEG and clinical CSV tables via one shared `PseudonymRegistry`.
  - Direct provenance chaining from `pynumbra deid` into `pynumbra report --publish-bundle --deid-receipt`.
- **Negative:**
  - Encrypted vault persistence requires installing the optional `cryptography` package separately.
  - Header-only scrubbing cannot inspect arbitrary pixel arrays for burned-in text; human or dedicated OCR pixel review remains necessary before attesting `pixel_phi_verified=True`.
  - `date_mode="shift"` retains calendar-shaped dates to preserve longitudinal intervals and should be reviewed against institutional Limited Data Set vs. Safe Harbor policies (`date_mode="relative"` or `"drop"` removes dates completely).

## Alternatives Considered

- **Deterministic HMAC/SHA-256 pseudonyms derived from raw MRNs:** Rejected because HIPAA 45 CFR 164.514(c) prohibits re-identification codes derived from information related to the individual.
- **Custom/hand-rolled encryption for linkage vaults:** Rejected in favor of optional `cryptography` AES-256-GCM + scrypt, explicit opt-in plaintext JSON with OS full-disk encryption caveat, or one-way mode.
- **Co-locating `vault.json` inside `output_dir` for convenience:** Rejected to enforce physical separation between the honest broker's linkage key and the research team's clean workspace.

## Addendum (Optional Extra and Real-Dependency Verification)

`cryptography` is now declared as the optional `deid` extra (`pip install "pynumbra[deid]"`); core `[project].dependencies` are unchanged and the import remains lazy. `tests/unit/test_deid.py` exercises real AES-256-GCM + scrypt vaults (round-trip, wrong passphrase, ciphertext and tag tampering, `0o600` permissions, zero plaintext identifiers), closing `UR-001`.
