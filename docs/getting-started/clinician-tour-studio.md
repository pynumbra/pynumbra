# Clinician Tour: PyNumbra Studio

Explore PyNumbra interactively in your web browser without writing code, preparing patient data, or installing extra web libraries. This tour uses built-in synthetic presets so you can safely learn every screen in minutes.

> **Offline-First & Localhost-Only Privacy:** PyNumbra Studio runs strictly on your own computer using Python's built-in HTTP server bound to `127.0.0.1:8765` by default (`--host`, `--port`). All web assets are bundled locally—there are **no** external CDN requests, **no** telemetry, **no** cloud LLM calls, and **no** external PHI egress. Every survival calculation, cohort audit, and slice view executes in local Python; the browser only displays pre-computed results. Saved sessions enforce pseudonymous identifiers, reject pickled uploads (no HTTP model-upload route exists), and validate file paths on reload (`allow_pickle=False`).

> **Research Use Only (`0.1.0.dev0`):** PyNumbra Studio is research software, not a medical device or treatment planning system.

## Step 1 — Launch Studio Locally

From your installed PyNumbra directory, run:

```sh
uv run pynumbra studio --demo --open-browser
```

*(If you installed with `pip`, omit `uv run`.)*

Passing `--demo` is also the default when no data-source flag is given. Studio starts a local server at `http://127.0.0.1:8765/` and opens it in your browser. Press `Ctrl+C` in the terminal whenever you want to stop it.

If port `8765` is busy, choose another local port:

```sh
uv run pynumbra studio --demo --host 127.0.0.1 --port 8766 --open-browser
```

Take a quick look at the **top bar**:

- **Section breadcrumb** (left) showing the active view and active model (or `Tabular mode` when no images are loaded).
- **Findings pill** (`N findings`) — opens the findings drawer with every warning, skip reason, or data-quality alert in plain text.
- **Research Use Only** badge.
- **+ Load Data** — switches synthetic presets, loads a CSV cohort, scans a local DICOM folder, or saves/loads a session.
- **Light / Dark theme toggle** and **Export JSON** — downloads the complete pre-computed session snapshot as `pynumbra-studio-session.json`.

## Step 2 — Explore and Switch Built-In Synthetic Presets

Studio opens on **`RT Thoracic Phantom (Synthetic)`** (`rt_demo`), a 6-case synthetic workbench (`DEMO_01`–`DEMO_06`) combining CT, contours, dose grids, and a companion clinical/RNA-seq cohort.

To switch presets:

1. Click **+ Load Data** in the top bar.
2. Stay on the **Presets** tab.
3. Review the two built-in synthetic presets:
   - **`RT Thoracic Phantom (Synthetic)`** (`rt_demo`) — 6-case synthetic CT/RTSTRUCT/RTDOSE + clinical/RNA-seq cohort.
   - **`Multimodal Phantom (Synthetic)`** (`multimodal_demo`) — 6 synthetic cases (`MM_01`–`MM_06`) with 4-branch multi-modality fusion (`mod_a`/`mod_b`/`mod_c`/`clinical`) and dual heads.
4. Click a preset to load it without restarting the server.

### Optional: Launch in Imaging-Optional Tabular Mode

If your project has **no imaging files**, generate a deterministic synthetic multi-site CSV cohort and launch Studio directly on it:

```sh
uv run python examples/generate_multisite_cohort_csv.py --out /tmp/multisite_cohort.csv
uv run pynumbra studio --cohort-csv /tmp/multisite_cohort.csv \
  --patient-col patient_id --site-col site --subgroup-col stage \
  --time-col os_months --event-col os_event --label-col label \
  --score-col score --time-unit months --survival-horizon 24 \
  --open-browser
```

You can also load a CSV or cBioPortal JSON file inside Studio via **+ Load Data** → **CSV Cohort**. In tabular mode, **3-View MPR** and **Neural Explorer** show a `No imaging` badge and stay inactive instead of inventing placeholder images.

## Step 3 — Inspect `Cohort & Integrity`

Click **Cohort & Integrity** in the left sidebar. This view helps you verify *whether your dataset is trustworthy before believing any model score*:

- **Cohort Evaluation Summary** — overall and subgroup performance metrics with patient-clustered intervals.
- **Integrity Audit & Missingness** *(populated on tabular cohorts and multi-site audits)* — checks for repeated or colliding patient IDs, site-skewed missingness, label discordance, and cross-site covariate shifts.
- **Sortable Sample Table** *(tabular mode)* — filter by subgroup, outcome, or missingness; missing values stay explicitly labeled and sort last.
- **Structured Findings** — highlights any caveats such as missing columns, skipped metrics, or site disparities directly alongside the summary cards.

## Step 4 — Inspect `Survival & Analytics`

Click **Survival & Analytics** in the left sidebar. Use the five tabs along the top of the panel to walk from high-level performance to decision-making value:

1. **Overview** — headline survival, classification, and external-validation cards. On built-in presets, cards display a **`SYNTHETIC DEMO`** badge so simulated metrics are never confused with real patient studies.
2. **Survival & KM** — Kaplan–Meier survival curves paired with an at-risk summary table (and stratified curves when subgroups are available).
3. **Multi-Site & Recalibration** — compares raw vs. leave-site-out recalibrated survival metrics across sites.
4. **Decision Curves** — separates binary classification decision curves from Vickers survival decision curves so you can check net clinical benefit across risk thresholds.
5. **Classification & Dose** — ROC and Precision–Recall curves, calibration reliability checks, and (when imaging/dose data are loaded) cumulative DVH views.

## Step 5 — Inspect `3-View MPR` *(Optional Imaging Axis)*

When an imaging preset or DICOM study is loaded, click **3-View MPR** in the left sidebar:

- **Synchronized Orthogonal Planes** — browse **Axial**, **Coronal**, and **Sagittal** views with explicit `L/R/A/P/S/I` orientation labels and true physical aspect ratios.
- **Linked Crosshair** — click any voxel to synchronize all three planes and read its physical world coordinates in millimeters (LPS).
- **Window Presets** — switch quickly between **Soft Tissue (40/400)**, **Lung (-600/1500)**, **Bone (300/1500)**, and **Brain (40/80)** HU windows.
- **Masks & Overlays** — toggle reference masks, predicted masks, error maps, or dose overlays when present.
- **Optional 3D Slicer Export** — if the `[nifti]` extra is installed, export the current aligned case as a NIfTI-1 bundle directly from the viewer (overwrite defaults to off).

## Step 6 — Save and Reload a Session Offline

Save your workspace so you can revisit or share the same deterministic synthetic bundle later:

### From the Browser UI

- Open **Models & Provenance** → **Session Persistence (Local Disk)** (or **+ Load Data** → **Session Save/Load**).
- Enter a local directory path (for example, `/tmp/pynumbra_studio_demo`).
- Click **Save** (or **Save Session**) to write `session.json` and compressed `.npz` arrays to disk.
- Later, enter the same folder path and click **Load** (or **Load Session**).
- For a single portable snapshot file, click **Export JSON** in the top bar.

### From the Command Line (No Browser Required)

Export a session offline and reload it later in one command:

```sh
uv run pynumbra studio --export-demo /tmp/pynumbra_studio_demo
uv run pynumbra studio --session /tmp/pynumbra_studio_demo --open-browser
```

Verified export output:

```text
Exported PyNumbra Studio session to /tmp/pynumbra_studio_demo/session.json
```

Reloading `/tmp/pynumbra_studio_demo` restores the exact 6-case `RT Thoracic Phantom (Synthetic)` bundle (`DEMO_01`–`DEMO_06`) in Python and in the browser.

## Where to Go Next

- **Go hands-on without imaging:** [First Multiaxial Survival Audit](first-multiaxial-survival-audit.md).
- **Go hands-on with synthetic CT and masks:** [First Imaging & Segmentation Audit](first-imaging-audit.md).
- **Build intuition (no equations required):** read Layers 1–2 of [Chapter 4: Multiaxial Omics, Radiomics, and Shortcuts](../concepts/04-multiaxial-omics-radiomics-and-shortcuts.md), [Chapter 5: Calibration and Clinical Utility](../concepts/05-calibration-and-utility.md), and [Chapter 6: Survival Analysis for AI](../concepts/06-survival-analysis-for-ai.md).
- **Explore interactive Studio code:** {doc}`/_generated/notebooks/13_executed_graph_channel_ablation_and_studio`.
