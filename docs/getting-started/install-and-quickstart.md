# Install and Quickstart

In about two minutes you will install PyNumbra, confirm the command-line tool works, inspect a synthetic CT phantom, and run a 10-line imaging-optional Python check.

> **Research Use Only (`0.1.0`):** PyNumbra is alpha research software. It is **not** a medical device, clinical diagnostic tool, or treatment planning system.

## Prerequisites

- **Python 3.11 or newer** (tested on Python 3.11–3.15).
- **`pip`** or **[`uv`](https://docs.astral.sh/uv/)** (recommended). (Git is only needed if installing from source.)

## Step 1 — Install Core PyNumbra

PyNumbra's core runtime depends on only two packages: `numpy>=2.0` and `pydicom>=3.0`. **PyNumbra Studio** (the local browser workbench) is also included in the core install and runs with zero extra web-framework dependencies via Python's built-in HTTP server.

### Option A: From PyPI (Recommended)

```sh
pip install pynumbra
# or with uv:
uv add pynumbra
```

### Option B: From Source Using `uv`

```sh
git clone https://github.com/pynumbra/pynumbra.git
cd pynumbra
uv sync --no-dev
```

*(If you plan to run tests or linters as well, run `uv sync` without `--no-dev`.)*

### Option C: From Source Using `pip`

```sh
git clone https://github.com/pynumbra/pynumbra.git
cd pynumbra
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

## Step 2 — Choose Optional Extras (If You Need Them)

Most tutorials in this section work with the **core** install alone. Add optional extras from `pyproject.toml` only when you need a specific framework or interchange format:

| Extra | Packages | Unlocks |
| --- | --- | --- |
| `torch` | `torch>=2.4` | `PyTorchModelAdapter`, `weights_only=True` checkpoint loading, Studio live neural hooks |
| `monai` | `monai>=1.4`, `torch>=2.4,<2.16` | `MonaiSlidingWindowAdapter` for tiled 3D sliding-window inference |
| `nifti` | `nibabel>=5.0` | NIfTI-1 I/O (`save_nifti`, `load_nifti`) and 3D Slicer export (`ct export-nifti`, `rt export-slicer`) |
| `sklearn` | `scikit-learn>=1.5` | `ScikitLearnModelAdapter` for tabular and multi-omic estimators |
| `viz` | `matplotlib>=3.8` | Lazy plotting helpers (`plot_orthogonal_slices`, `plot_dvh_curves`, `plot_decision_curve`) and headless publication figures (`export_publication_figure`, `plot_calibration_publication`, `plot_kaplan_meier_publication`, `plot_decision_curve_publication`, `plot_risk_coverage_publication`, `plot_signal_audit_dotplot`, `plot_slice_montage_publication`) |
| `tcia` | `tcia-data-retriever>=0.1` | `.tcia` manifest downloads via `pynumbra tcia download` |
| `deid` | `cryptography>=49.0` | AES-256-GCM + scrypt encrypted linkage vaults for `pynumbra deid` (`--vault-format encrypted`, the default) |
| `publish` | `matplotlib>=3.8`, `python-docx>=1.1` | Publication figures and metadata-stripped `.docx` tables for `pynumbra report --publish-bundle` |

Combine any extras you need:

```sh
# With uv (examples: tabular/plotting, or deep learning/NIfTI)
uv sync --extra sklearn --extra viz
uv sync --extra torch --extra nifti

# With pip
pip install -e ".[sklearn,viz]"
pip install -e ".[torch,nifti]"

# From PyPI: de-identification vault encryption and/or publication exports
pip install "pynumbra[deid]"
pip install "pynumbra[publish]"
pip install "pynumbra[deid,publish]"
```

## Step 3 — Run a 2-Minute Verification Check

If you installed with `uv`, prefix commands with `uv run`. If you activated a `pip` virtual environment, run `pynumbra` and `python` directly.

### 1. Check the Installed Version

```sh
uv run pynumbra --version
```

Expected output:

```text
pynumbra 0.1.0
```

### 2. Run a Synthetic Phantom CLI Check

Generate a tiny deterministic synthetic DICOM CT phantom in a temporary directory, discover it, and export an identifier-free manifest (no patient data or downloads required):

```sh
uv run pynumbra ct phantom /tmp/pynumbra_quickstart_ct
uv run pynumbra discover /tmp/pynumbra_quickstart_ct
uv run pynumbra ct inspect /tmp/pynumbra_quickstart_ct \
  --case-id QUICK-001 \
  --manifest /tmp/pynumbra_quickstart_case.manifest.json
```

Expected output (abbreviated directory path may differ):

```text
Wrote 24 synthetic CT DICOM slices to /tmp/pynumbra_quickstart_ct
KEY            MOD       INST       SHAPE  SOP CLASS
----------------------------------------------------
27345a31cd6a   CT          24       48x40  CT Image Storage
Skipped files: none
PyNumbra CT Series Summary (research use only)
  Modality / SOP : CT / CT Image Storage
  Shape (S,R,C)  : (24, 48, 40) axes=('slice', 'row', 'column')
  Spacing (mm)   : [2.5, 0.8, 0.6]
  Extent (mm)    : [60.0, 38.4, 24.0]
  Origin (mm)    : [-20.0, -15.0, -30.0] (LPS)
  Orientation    : SPL (max obliquity 0.000 deg)
  Intensity (HU) : min=-1000.00, p01=-1000.00, p50=-1000.00, p99=1000.00, max=1000.00, mean=-690.62, std=494.18
  TransferSyntax : 1.2.840.10008.1.2.1
  Findings: none
```

### 3. Run a 10-Line Imaging-Optional Python Smoke Test

This check uses only core `pynumbra` and `numpy`—no imaging files required—to confirm tabular missingness is tracked explicitly as `np.nan`:

```python
import numpy as np
import pynumbra
from pynumbra import FeatureTable

table = FeatureTable(
    modality="clinical_assay",
    sample_ids=("S1", "S2", "S3"),
    patient_ids=("PAT_0001", "PAT_0002", "PAT_0003"),
    feature_names=("age_years", "circulating_protein_a"),
    values=np.array([[61.0, 1.4], [54.0, np.nan], [68.0, 2.1]]),
    units={"age_years": "years", "circulating_protein_a": "ng/mL"},
)
print(f"PyNumbra {pynumbra.__version__} | shape=({table.n_samples}, {table.n_features})")
print("Missing fractions:", table.missing_fraction_by_feature())
```

Expected output:

```text
PyNumbra 0.1.0 | shape=(3, 2)
Missing fractions: {'age_years': 0.0, 'circulating_protein_a': 0.3333333333333333}
```

## Choose Your Next Tutorial

Pick the walkthrough that matches your role:

- **Clinicians & Physician-Scientists *(no code)*:** [Clinician Tour: PyNumbra Studio](clinician-tour-studio.md) — launch the local browser workbench on built-in synthetic presets.
- **Translational & Multi-Omics Researchers *(imaging-optional)*:** [First Multiaxial Survival Audit](first-multiaxial-survival-audit.md) — audit a clinical/genomics/proteomics cohort, run leave-site-out survival recalibration, and check clinical utility with survival decision curves.
- **Imaging & Radiation Oncology Researchers *(Python + CLI)*:** [First Imaging & Segmentation Audit](first-imaging-audit.md) — inspect anisotropic CT geometry, run size-stratified instance evaluation, and stress-test `±2 mm` contour sensitivity.
