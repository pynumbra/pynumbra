# Launch PyNumbra Studio CLI and Manage Sessions

Launch or export PyNumbra Studio sessions from the CLI or Python—supporting
synthetic presets, imaging-optional tabular/multi-omic cohorts, and optional
DICOM directories—while keeping all traffic localhost-only with zero PHI
egress.

```{note}
For an interactive first walkthrough of the Studio UI, see
[Clinician Tour of PyNumbra Studio](../../getting-started/clinician-tour-studio.md).
```

## 1. Verified `pynumbra studio` CLI Flags

Sources are mutually exclusive:

- `--demo` — self-contained synthetic demo session (default).
- `--session DIR` — reload a previously exported session directory (`session.json`).
- `--cohort-csv CSV` — load a pseudonymized tabular CSV cohort.
- `--cbioportal JSON` — load a cBioPortal multi-omic JSON bundle.
- `--dicom-dir DIR` — inspect a DICOM directory (CT/MR/PT + optional RTSTRUCT/RTDOSE/SEG).

Key tabular/multi-omic options:

- `--patient-col`, `--site-col`, `--subgroup-col`, `--label-col`, `--score-col`
- `--time-col`, `--event-col`, `--time-unit` (default: `months`)
- `--survival-horizon` — positive finite horizon in `--time-unit` for multi-site survival, survival DCA, and leave-site-out recalibration

Key DICOM options: `--series`, `--seg-series`, `--recursive`, `--case-id`.

Server/export options: `--export-demo DIR` (export and exit without serving),
`--host` (default: `127.0.0.1`; loopback-only addresses such as `127.0.0.1`, `localhost`, or `::1`), `--port` (default: `8765`), `--open-browser`.

## 2. Export Synthetic and Tabular Sessions Non-Interactively

```sh
# 1. Export the synthetic demo session
uv run --no-sync pynumbra studio --demo \
  --export-demo /tmp/pynumbra_guides_6b_check/demo_session

# 2. Export a multi-site tabular survival session with explicit horizon
uv run --no-sync pynumbra studio \
  --cohort-csv /tmp/pynumbra_guides_6b_check/studio_cohort.csv \
  --patient-col raw_pid \
  --site-col site \
  --time-col time_mo \
  --event-col event \
  --score-col risk \
  --survival-horizon 12.0 \
  --export-demo /tmp/pynumbra_guides_6b_check/tabular_session
```

Verified CLI output:

```text
Exported PyNumbra Studio session to /tmp/pynumbra_guides_6b_check/demo_session/session.json
Exported PyNumbra Studio session to /tmp/pynumbra_guides_6b_check/tabular_session/session.json
```

## 3. Save, Reload, and Inspect `schema_version: "2.0"` Sessions in Python

```python
import json
from pathlib import Path

from pynumbra.studio import StudioSession, build_demo_session, create_studio_server

# Save and reload a synthetic session
demo_dir = Path("/tmp/pynumbra_guides_6b_check/demo_session_py")
session = build_demo_session()
session.save(demo_dir)

meta = json.loads((demo_dir / "session.json").read_text(encoding="utf-8"))
print("session schema_version:", meta["schema_version"], "n_cases:", len(meta["cases"]))

reloaded = StudioSession.load(demo_dir)
print("reloaded n_cases:", len(reloaded.cases), "is_synthetic_demo:", reloaded.is_synthetic_demo)

# Construct a localhost-only server (ephemeral port, closed immediately)
server = create_studio_server(reloaded, host="127.0.0.1", port=0)
print("bound host:", server.server_address[0], "port > 0:", server.server_address[1] > 0)
server.server_close()

# Inspect the CLI-exported tabular session
tab_dir = Path("/tmp/pynumbra_guides_6b_check/tabular_session")
tab_meta = json.loads((tab_dir / "session.json").read_text(encoding="utf-8"))
print("tabular schema_version:", tab_meta["schema_version"], "n_cases:", len(tab_meta["cases"]))
print("tabular has site_survival:", tab_meta["analytics"].get("site_survival") is not None)
print("tabular has survival_dca:", tab_meta["analytics"].get("survival_dca") is not None)
print("tabular survival_horizon:", tab_meta["tabular_cohort"].get("survival_horizon"))
```

Output:

```text
session schema_version: 2.0 n_cases: 6
reloaded n_cases: 6 is_synthetic_demo: True
bound host: 127.0.0.1 port > 0: True
tabular schema_version: 2.0 n_cases: 0
tabular has site_survival: True
tabular has survival_dca: True
tabular survival_horizon: 12.0
```

## 4. Localhost Security & Zero-PHI-Egress Boundaries

- **Loopback-only binding enforced:** `pynumbra studio` and
  `create_studio_server` default to `127.0.0.1` using Python's stdlib
  `ThreadingHTTPServer` (supporting IPv6 `::1` as well) and strictly reject
  non-loopback hosts with `InputError` (CLI exit code `3`).
- **DNS-rebinding, CSRF, and header hardening:** `GET`/`POST` handlers
  validate `Host`, `Origin`, and `Sec-Fetch-Site: cross-site` (`403 Forbidden`),
  require `Content-Type: application/json` on `POST` routes (`415`), emit
  `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, and a restrictive
  offline `Content-Security-Policy` on all responses, and return path-free
  folder labels and sanitized error messages on `save-session`/`load-session`.
- **Zero external network calls:** All HTML, JS, CSS, and font assets are
  bundled offline inside `pynumbra/studio/_static/`; no telemetry or cloud
  requests are emitted.
- **Asset path-traversal protection:** Requests under `/assets/...` reject
  `..`, backslashes, null bytes, and percent-encoded traversal sequences, and
  enforce containment inside `_static`.
- **Pseudonymous session exports:** Tabular CSV loaders replace raw patient
  and row IDs with sequential `PAT_0000` / `CASE_0000` pseudonyms before
  serializing `session.json`, and `StudioCaseBundle.patient_id` persists
  validated pseudonymous patient IDs across session save/load round-trips.

## Common Pitfalls

- **Forgetting `--patient-col` when a CSV has a string ID column.** Otherwise
  `load_cohort_csv` treats the ID column as a numeric feature and raises
  `Non-numeric value in feature column`.
- **Passing `--horizon` instead of `--survival-horizon`.** The verified CLI
  flag is `--survival-horizon`.
- **Passing `--host 0.0.0.0` or another non-loopback address.**
  `create_studio_server` refuses non-loopback hosts with `InputError` (CLI
  exit code `3`); use `127.0.0.1`, `localhost`, or `::1`.
- **Expecting `cases` to be populated in tabular-only sessions.** Tabular and
  multi-omic sessions have `n_cases == 0` and store their payloads under
  `tabular_cohort` and `analytics`.

## Related Documentation

- [Clinician Tour of PyNumbra Studio](../../getting-started/clinician-tour-studio.md)
- [Executed Graph, Channel Ablation & Studio](../../methods/executed-graph-channel-ablation-and-studio.md)
- {doc}`/_generated/notebooks/13_executed_graph_channel_ablation_and_studio`
- [Build Reproducible SHA-256 Run Manifests](reproducible-manifests.md)
