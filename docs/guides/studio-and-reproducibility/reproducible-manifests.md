# Build Reproducible SHA-256 Run Manifests

Fingerprint datasets, arrays, splits, and software environments with
deterministic SHA-256 digests, write atomic `RunManifest` JSON artifacts
without wall-clock timestamps, and map PyNumbra audit outputs to TRIPOD+AI,
CLAIM, and FUTURE-AI reporting workflows.

```{note}
For canonical manifest schemas and hashing rules, see
[Provenance Conventions](../../architecture/provenance-conventions.md) and
[Case Manifest Specification](../../architecture/case-manifest.md).
```

## 1. Fingerprint Inputs, Splits, and Environment

Use `sha256_file`, `sha256_array`, `aggregate_sha256`, and
`software_environment` from `pynumbra.artifacts` together with
`SplitAssignment.digest()` (or `CrossValidationPlan.digest()`).

```python
import tempfile
from pathlib import Path

import numpy as np

from pynumbra.artifacts import (
    aggregate_sha256,
    build_run_manifest,
    sha256_array,
    sha256_file,
    software_environment,
    write_run_manifest,
)
from pynumbra.core import CaseRecord, group_split_cases

with tempfile.TemporaryDirectory() as tmp:
    tmp_path = Path(tmp)
    data_file = tmp_path / "cohort.csv"
    data_file.write_text("id,x,y\n1,0.5,1\n2,1.2,0\n", encoding="utf-8")

    file_digest = sha256_file(data_file)
    arr_digest = sha256_array(np.array([0.5, 1.2], dtype=np.float32))
    combined = aggregate_sha256([file_digest, arr_digest])
    print("file_sha256[:12]:", file_digest[:12], "combined[:12]:", combined[:12])

    records = [
        CaseRecord(case_id=f"C{i:02d}", patient_id=f"P{i:02d}", label=i % 2)
        for i in range(10)
    ]
    split_digest = group_split_cases(records, seed=42, stratify=True).digest()
    env = software_environment()
    print("env python:", env.get("python"), "pynumbra:", env.get("pynumbra"))
```

Output:

```text
file_sha256[:12]: fcc7c69132d9 combined[:12]: f509270186b1
env python: 3.11.18 pynumbra: 0.1.0.dev0
```

## 2. Build and Atomically Write Deterministic `RunManifest` Artifacts

`build_run_manifest` produces an immutable `RunManifest` with no wall-clock
timestamps in canonical JSON: identical inputs, seeds, and parameters yield
identical `cache_key()` digests and byte-identical JSON. `write_run_manifest`
writes atomically via `os.replace`.

```python
with tempfile.TemporaryDirectory() as tmp:
    tmp_path = Path(tmp)
    manifest_a = build_run_manifest(
        run_id="exp_2026_01",
        workflow="multiaxial_survival_audit",
        status="completed",
        seed=42,
        split_digest=split_digest,
        model={"name": "ridge_baseline", "checkpoint_sha256": None},
        parameters={"horizon_months": 18.0, "recalibration": "slope_intercept"},
        input_digests={"cohort_csv": file_digest, "features_array": arr_digest},
        outputs={"c_index": 0.78, "oe_ratio": 0.99},
    )
    manifest_b = build_run_manifest(
        run_id="exp_2026_01",
        workflow="multiaxial_survival_audit",
        status="completed",
        seed=42,
        split_digest=split_digest,
        model={"name": "ridge_baseline", "checkpoint_sha256": None},
        parameters={"horizon_months": 18.0, "recalibration": "slope_intercept"},
        input_digests={"cohort_csv": file_digest, "features_array": arr_digest},
        outputs={"c_index": 0.78, "oe_ratio": 0.99},
    )
    assert manifest_a.cache_key() == manifest_b.cache_key()
    assert manifest_a.to_json() == manifest_b.to_json()
    print("cache_key[:12]:", manifest_a.cache_key()[:12], "deterministic: True")

    out_path = write_run_manifest(manifest_a, tmp_path / "run.manifest.json", overwrite=True)
    print("wrote manifest:", out_path.name, "bytes:", out_path.stat().st_size)
```

Output:

```text
cache_key[:12]: bb04d47f8c56 deterministic: True
wrote manifest: run.manifest.json bytes: 1101
```

## 3. Map PyNumbra Outputs to Reporting Workflows

| Reporting Area | PyNumbra Contract / Output | Relevant Guidelines |
| --- | --- | --- |
| Software, seed, split & weight provenance | `RunManifest`, `CaseManifest`, `SplitAssignment.digest()`, `checkpoint_sha256` | TRIPOD+AI, CLAIM, FUTURE-AI |
| Data quality, missingness & site drift | `CohortAuditResult`, `FeatureTable.missing_fraction_by_feature()`, `audit_feature_signals` | TRIPOD+AI, CLAIM, FUTURE-AI |
| Discrimination & calibration | `ClassificationMetrics`, `CalibrationResult` (O/E, CITL, slope, Brier), `SurvivalCalibrationResult` | TRIPOD+AI, CLAIM |
| Multi-site transportability | `SiteGeneralizationReport`, `SiteSurvivalResult`, `ExternalValidationReport` | TRIPOD+AI, FUTURE-AI |
| Clinical utility & abstention | `DecisionCurveResult`, `SurvivalDecisionCurveResult`, `SelectiveClassificationResult` | TRIPOD+AI, FUTURE-AI |
| Faithfulness & robustness | `AttributionSanityResult`, `ChannelAblationResult`, `DecisionFlipAuditResult` | CLAIM, FUTURE-AI |

## Common Pitfalls

- **Adding wall-clock timestamps into `parameters` or `outputs`.** Doing so
  breaks deterministic `cache_key()` and byte-identical JSON comparison across
  reruns.
- **Overwriting manifests silently.** `write_run_manifest` raises if the target
  exists unless `overwrite=True` is passed explicitly.
- **Embedding raw identifiers or absolute paths.** Keep `input_digests` keyed
  by logical dataset names (e.g., `"cohort_csv"`) with SHA-256 hex digests,
  never raw institutional paths or patient identifiers.

## Related Documentation

- [Provenance Conventions](../../architecture/provenance-conventions.md)
- [Case Manifest Specification](../../architecture/case-manifest.md)
- [Launch PyNumbra Studio CLI and Manage Sessions](studio-cli-and-sessions.md)
