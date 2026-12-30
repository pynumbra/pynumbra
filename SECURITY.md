# Security Policy

## Reporting a Vulnerability

Please report security vulnerabilities privately rather than opening a public GitHub issue.

- **Preferred channel:** GitHub Private Vulnerability Reporting on `pynumbra/pynumbra` (Security tab → *Report a vulnerability*; maintainer must enable this repository setting).
- **Never include patient data (PHI), private clinical files, or institutional credentials** in security reports. Synthetic minimal reproductions only.

## Security Scope

PyNumbra processes external medical imaging files and constructs local research manifests. Security-relevant areas include:

- **Malformed or adversarial DICOM inputs** causing crashes, unbounded memory allocation, or unhandled exceptions during header/pixel parsing.
- **Path handling and file writes** (path traversal, symlink surprises, unsafe overwrites — manifest writes use atomic temp-file replacement and refuse overwrites by default).
- **Unsafe deserialization** (PyNumbra does not unpickle untrusted model checkpoints or arbitrary serialized objects in its core).
- **Identifier leakage** (accidental exposure of patient tags, study/series UIDs, or local file paths in sanitized summaries, CLI outputs, or manifests).

## Supported Versions

PyNumbra is in its initial `0.1.x` alpha release series (`0.1.0`). Security fixes target the `main` branch and are included in subsequent `0.1.x` patch releases.
