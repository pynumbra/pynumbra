# Case Manifest Specification

`pynumbra.artifacts.manifest.CaseManifest` provides a deterministic, privacy-conscious JSON record (`schema = "pynumbra.case_manifest"`, `schema_version = "0.1.0"`) for ingested cases.

## Top-Level Schema

| Key | Description |
| --- | --- |
| `schema` | Fixed identifier `"pynumbra.case_manifest"` |
| `schema_version` | Semantic schema version (`"0.1.0"`) |
| `case` | `CaseRef` dictionary (`case_id`, `timepoint`, `lesion_id`) or `null` |
| `inputs` | Input kind (`"dicom_series"`), modality, file count, aggregate `source_files_sha256`, `identifiers_included: false` |
| `outputs` | Canonical array digest (`pixel_data_sha256`) and sanitized `CTSeries.summary()` (geometry, HU statistics, acquisition parameters) |
| `processing` | Ordered `ProcessingStep` lineage and `GeometryTolerance` parameters |
| `environment` | `pynumbra`, Python, `numpy`, `pydicom` versions and OS/machine architecture |
| `findings` | Structured informational/warning diagnostics (`code`, `severity`, `message`) |
| `limitations` | Explicit research-use-only and privacy boundary statements |

## Determinism & Atomic Writes

- Manifests intentionally omit wall-clock timestamps, hostnames, user names, and local filesystem paths so identical inputs in the same software environment produce byte-identical JSON (`sort_keys=True, indent=2, ensure_ascii=True, allow_nan=False`).
- `write_manifest()` writes UTF-8 with `\n` line endings to a sibling temporary file, fsyncs, and replaces the target atomically via `os.replace()`, refusing to overwrite existing files unless `overwrite=True`.

## Privacy Model

- **Identifier exclusion:** Patient names, IDs, dates, institution/physician/operator names, descriptions, filenames, and DICOM UIDs (`StudyInstanceUID`, `SeriesInstanceUID`, `SOPInstanceUID`, `FrameOfReferenceUID`) are never serialized into `CaseManifest`.
- **Pseudonymous, not anonymous:** Input and output SHA-256 digests allow reproducible linkage by anyone who already possesses the source files. Manifests do not de-identify source DICOMs; for unlinked public sharing, keyed HMAC linkage or separate de-identification is required.
