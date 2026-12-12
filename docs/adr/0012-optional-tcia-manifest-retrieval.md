# ADR-0012: Optional TCIA Manifest Retrieval (`tcia` Extra)

- **Status:** Accepted
- **Date:** 2026-12-11

## Context

Public radiology cohorts from The Cancer Imaging Archive (TCIA) are distributed as `.tcia` manifest files requiring TCIA Data Retriever (TDR) to fetch DICOM series. Requiring users to install and run a separate desktop application creates workflow friction, yet bundling the ~91 MB platform-specific Go binary (`tcia-data-retriever`) as a mandatory core dependency would violate ADR-0002 (minimal core) and lack Linux ARM64 wheels.

## Decision

Add `tcia-data-retriever>=0.1` (`Apache-2.0`, zero Python dependencies) as an optional extra (`[project.optional-dependencies] tcia`) imported lazily inside `pynumbra.imaging.tcia`. Expose `download_tcia_manifest` and `pynumbra tcia download`, and allow `pynumbra discover` / `pynumbra ct inspect` to accept all TDR-supported manifest files (`.tcia`, `.csv`, `.tsv`, `.xlsx`, `.s5cmd`, `.json`, `.jsonld`) directly. Because acquiring a manifest from TCIA already requires accepting TCIA's Data Usage Policies, `--accept-data-policy` defaults to `True` (with `--no-accept-data-policy` available to block transfers) and the download directory defaults to `<manifest_dir>/<manifest_stem>_dicom` when `--download-dir` / `--out` is omitted.

## Consequences

- Core installs remain lightweight (`numpy`, `pydicom`) and platform-independent.
- Users with `uv sync --extra tcia` (or `pip install "pynumbra[tcia]"`) can run `pynumbra discover cohort.tcia` or `pynumbra ct inspect cohort.tcia` in a single command.
- Strict offline/non-network environments can pass `--no-accept-data-policy` to block transfers explicitly.

## Alternatives Considered

- Adding `tcia-data-retriever` to required `dependencies`: rejected due to ~91 MB binary wheel footprint and missing Linux ARM64/sdist artifacts.
- Reimplementing TCIA HTTP download protocols in Python: rejected per ADR-0005 (reuse official Apache-2.0 transfer core, including v2 XML manifests and controlled-access auth).

## Open Questions

- Revisit if `tcia-data-retriever` adds Linux ARM64 wheels or if additional public archive adapters (e.g., IDC) are introduced.
