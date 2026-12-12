# ADR-0005: Reuse vs. Custom Implementation for DICOM CT Loading

- **Status:** Accepted
- **Date:** 2026-12-11

## Context

Pure-Python DICOM Part-10 parsing and pixel decoding are complex, whereas geometric slice-stack validation benefits from strict, transparent domain checks.

## Decision

Reuse `pydicom` for Part-10 parsing, transfer syntax handling, and pixel decoding; implement pure-NumPy slice orientation, normal-projection sorting, uniform-collinearity validation, and HU rescaling in `pynumbra.imaging`, cross-validated against `SimpleITK.ImageSeriesReader`.

## Consequences

- Avoids reimplementing DICOM binary parsing while keeping strict explicit error semantics (`MissingMetadataError`, `GeometryError`, `UnsupportedInputError`).
- Compressed syntaxes and multiframe Enhanced CT remain explicitly unsupported until optional decoders/adapters are added.

## Alternatives Considered

- Wrapping SimpleITK directly as a required dependency; rejected to keep core lightweight and preserve exact domain error reporting.

## Open Questions

- Evaluate `pylibjpeg-openjpeg` / `python-gdcm` optional extras for compressed DICOMs in a future spike.
