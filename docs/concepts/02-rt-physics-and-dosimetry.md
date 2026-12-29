# 2. RT Physics and Dosimetry

Radiotherapy physics is a specialized, **imaging-optional** axis within PyNumbra: structure contours (`RTSTRUCT`), 3D physical dose grids (`RTDOSE`), plan fractionation metadata (`RTPLAN`), Dose-Volume Histograms (DVHs), and Linear-Quadratic radiobiology (`BED`/`EQD2`) obey strict physical and biological laws. Treating them as plain 3D arrays or summing raw physical Gray across schedules introduces silent, clinically severe errors. This chapter builds intuition for why RT objects require dedicated physics-aware handling, walks through a synthetic CT + `RTSTRUCT` + `RTDOSE` phantom, derives the exact rasterization, DVH, LQ, and Gamma formulations, and shows how PyNumbra enforces them.

---

## 1. Clinical Intuition

Imagine auditing a radiotherapy plan or evaluating an AI dose-prediction model across multiple treatment centers. Four quiet failures happen routinely when structure contours, dose grids, and fractionation schedules are treated like generic images or raw totals:

1. **Contour holes and ring geometries.** A target volume that wraps around a spared central organ or air cavity is stored in DICOM `RTSTRUCT` as two concentric closed polygons on the same slice—an outer boundary and an inner cutout. A naive polygon filler paints the entire outer boundary solid, swallowing the spared low-dose cavity into the target, inflating target volume, and fabricating severe target under-dosage.
2. **Dose-grid misalignment and unit scaling.** `RTDOSE` distributions are typically computed on coarser grids (2–3 mm) than planning CT scans (0.5–1 mm) and store unsigned integer counts scaled by a per-file multiplier rather than floating-point Gray. Indexing a coarse dose array directly with a high-resolution CT mask—or treating a relative percentage dose grid as absolute Gray—silently compares mismatched anatomical locations or meaningless units.
3. **Differential vs. cumulative DVHs and spatial blind spots.** A differential DVH shows how much volume sits inside each narrow dose bin, while a cumulative DVH shows how much volume receives *at least* a given dose threshold (yielding summary points such as `D95`, `D98`, `D50`, `D2`, and `V57`). Even a complete cumulative DVH discards *where* hot and cold spots sit in 3D space. Likewise, agreement between a predicted and reference dose grid (low mean absolute error or high 3%/3 mm Gamma pass rate) never establishes that a plan is physically deliverable or clinically safe.
4. **Biological non-equivalence of equal physical doses and inconsistent ROI names.** Delivering 60 Gy in 30 conventional daily fractions (2 Gy per fraction) produces a fundamentally different biological effect than delivering 60 Gy in 5 hypofractionated fractions (12 Gy per fraction). Late-responding normal organs are far more sensitive to large doses per fraction than rapidly dividing tumor cells, so adding raw physical Gray across courses misrepresents toxicity risk. Compounding this, inconsistent multi-center structure names—such as lowercase variations, abbreviations, or bare paired-organ names lacking left/right laterality—silently drop organs from cohort evaluations or swap left and right structures.

Explicit geometry matching, even-odd ring rasterization, unit-checked scaling, radiobiological conversion, and strict nomenclature auditing prevent every one of these silent failures.

---

## 2. Concrete Synthetic Example

Consider a deterministic synthetic CT + `RTSTRUCT` + `RTDOSE` phantom in PyNumbra's canonical `("slice", "row", "column")` axis order and LPS coordinates (mm), sharing `FrameOfReferenceUID = "FOR_SYNTH_02"`:

- **CT reference grid (`ct_geom`):** shape `(10, 40, 40)`, spacing `(2.0, 1.0, 1.0)` mm (`voxel volume = 2.0 mm³ = 0.002 cc`).
- **Coarser `RTDOSE` grid (`dose_geom`):** shape `(10, 20, 20)`, spacing `(2.0, 2.0, 2.0)` mm (`voxel volume = 8.0 mm³ = 0.008 cc`). The synthetic dose distribution forms a sculpted ~61–62 Gy target ring plateau surrounding a spared central cavity (~26 Gy), with smooth falloff into an adjacent `SpinalCord` organ at risk (`Dmax = 43.07 Gy`).
- **Grid-mismatch guard:** passing the `(10, 20, 20)` `RTDOSE` grid directly to `compute_dvh` with a `(10, 40, 40)` CT-grid mask raises `GeometryError` rather than silently mis-indexing voxels. Explicit trilinear resampling (`resample_image(rtdose_img, ct_geom, interpolation="linear")`) aligns the dose grid onto the CT frame first.
- **`RTSTRUCT` contours on slices `k = 2..7` (`6` slices):**
  - `PTV_60` (DICOM XOR ring): outer square `[9.5, 29.5] × [9.5, 29.5]` mm paired with inner cutout `[15.5, 23.5] × [15.5, 23.5]` mm (`2016` voxels = `4.032 cc`).
  - `PTV_60_FILLED` (naive outer-only fill): outer square without hole subtraction (`2400` voxels = `4.800 cc`).
  - `SpinalCord` (OAR): `[31.5, 36.5] × [16.5, 22.5]` mm (`180` voxels = `0.360 cc`).

### 2.1 Cumulative DVH: DICOM XOR Ring vs. Naive Filled Polygon & Constraint Evaluation

| ROI Variant | Voxels | Volume (cc) | Min (Gy) | `D98` (Gy) | `D95` (Gy) | `D50` (Gy) | Mean (Gy) | `D2` / Max (Gy) | `V57Gy` (%) | `V60Gy` (%) | Constraint Result |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **`PTV_60` (XOR ring)** | `2016` | `4.032` | `54.23` | `54.23` | **`58.07`** | `61.84` | `61.31` | `61.99` / `61.99` | **`95.8%`** | `94.9%` | `D95 >= 57.0`: **PASS** (`+1.07 Gy`) |
| **`PTV_60` (naive filled)** | `2400` | `4.800` | `26.01` | `26.16` | **`28.56`** | `61.74` | `57.50` | `61.99` / `61.99` | **`80.5%`** | `79.8%` | `D95 >= 57.0`: **FAIL** (`-28.44 Gy`) |
| **`SpinalCord` (OAR)** | `180` | `0.360` | `14.24` | `14.24` | `14.24` | `17.89` | `24.35` | `43.07` / `43.07` | `0.0%` | `0.0%` | `Dmax <= 45.0`: **PASS** (`+1.93 Gy`) |

Failing to apply XOR even-odd hole semantics pulls `384` spared central cavity voxels (`0.768 cc`) into the target mask, artificially collapsing `D95` by `29.51 Gy` (`58.07 → 28.56 Gy`) and flipping a passing target-coverage check into a dramatic false failure (`-28.44 Gy` margin).

### 2.2 Physical Dose vs. BED / EQD2 Across Fractionation Regimens

Comparing the identical `60.00 Gy` total physical dose delivered in `30` fractions (`2.00 Gy/fx`) versus `5` fractions (`12.00 Gy/fx`) highlights how steeply hypofractionation amplifies late-responding normal-tissue effect relative to tumor effect:

| Regimen & Tissue ($\alpha/\beta$) | Physical Dose (Gy) | Dose / Fx (Gy) | BED (`BED_Gy`) | EQD2 (`EQD2_Gy`) | Volumetric `SpinalCord` `Dmax` / `Dmean` (`EQD2_Gy`, $\alpha/\beta = 3$) |
| --- | --- | --- | --- | --- | --- |
| `30 fx` — Early / Tumor ($\alpha/\beta = 10\text{ Gy}$) | `60.00` | `2.00` | `72.00` | `60.00` | — |
| `5 fx` — Early / Tumor ($\alpha/\beta = 10\text{ Gy}$) | `60.00` | `12.00` | **`132.00`** | **`110.00`** | — |
| `30 fx` — Late / OAR ($\alpha/\beta = 3\text{ Gy}$) | `60.00` | `2.00` | `100.00` | `60.00` | **`38.20`** / `19.36` *(physical `43.07` / `24.35` Gy)* |
| `5 fx` — Late / OAR ($\alpha/\beta = 3\text{ Gy}$) | `60.00` | `12.00` | **`300.00`** | **`180.00`** | **`100.03`** / `43.12` *(2.3× physical `Dmax`)* |

When two co-registered courses are delivered sequentially—for example, `75%` of the spatial dose distribution in `25` fractions plus a `25%` boost in `3` fractions ($\alpha/\beta = 3\text{ Gy}$)—`accumulate_eqd2_doses` converts each course to `EQD2_Gy` *before* summing voxelwise, yielding `SpinalCord Dmax = 41.91 EQD2_Gy` and `PTV_60 mean = 69.38 EQD2_Gy` (versus raw physical `43.07 Gy` and `61.31 Gy`).

### 2.3 Dose Prediction Comparison, 3D Gamma QA, and TG-263 Audit

Shifting the aligned reference dose grid by `+2 mm` along the column axis and adding `+1.5 Gy` globally yields the following metrics:

- **`evaluate_dose_prediction`:** `global_mae_gy = 5.262 Gy`, `global_rmse_gy = 8.676 Gy`, composite `dvh_score_gy = 1.412 Gy`, `PTV_60 d95_error_gy = -2.339 Gy`, `SpinalCord dmax_error_gy = +1.500 Gy` — accompanied by `Finding(code="deliverability_not_inferred")`.
- **`compute_gamma_index(dd_pct=3.0, dta_mm=3.0, dose_threshold_pct=10.0)`:** `pass_rate = 0.7844` (`78.44%`), `mean_gamma = 0.787`, `p95_gamma = 1.046`, `max_gamma = 1.046` across `n_evaluated_voxels = 15210`.
- **`audit_tg263_names(["PTV_60", "spinal cord", "Parotid", "Lt_Parotid"])`:** reports `1/4` compliant, `3/4` non-compliant (`tg263_noncompliant_rois`), and `1` ambiguous (`tg263_ambiguous_rois`):
  - `"PTV_60"` → compliant (`suggested_name = "PTV_60"`).
  - `"spinal cord"` → non-compliant (`suggested_name = "SpinalCord"`).
  - `"Lt_Parotid"` → non-compliant (`suggested_name = "Parotid_L"`).
  - `"Parotid"` → non-compliant and ambiguous (`suggested_name = None`, refusing silent laterality inference).

---

## 3. Mathematical & Physical Formulation

All spatial coordinates follow PyNumbra's canonical `("slice", "row", "column")` voxel axis order $(k, j, i)$ with world coordinates in millimeters (`mm`), physical doses in Gray (`"Gy"`), radiobiological doses in `"BED_Gy"` / `"EQD2_Gy"`, and volumes in cubic centimeters (`"cc"`, where `1 cc = 1000 mm³`).

### 3.1 Even-Odd XOR Polygon Rasterization (DICOM PS3.3 C.8.8.6.1)

For each `CLOSED_PLANAR` contour $P_m$ stored as LPS vertex coordinates $\mathbf{p} \in \mathbb{R}^3$ (mm), vertices are converted to continuous grid indices via $A^{-1}$ (applying the LPS $\leftrightarrow$ RAS basis flip first if the reference geometry is `"RAS"`). Co-planarity requires $\max |k - \operatorname{round}(\bar{k})| \le \tau_{\text{slice}}$ (default `0.1` slices) and matching `FrameOfReferenceUID`. On slice plane $k$, each polygon is rasterized by horizontal even-odd ray casting at integer voxel centers $(j, i)$, and multiple contours $\mathcal{C}_k$ assigned to the same slice combine via bitwise XOR:

$$M_k(j, i) = \bigoplus_{m \in \mathcal{C}_k} \mathbf{1}\bigl[(j, i) \in P_m\bigr]$$

Under XOR parity, any interior hole polygon nested inside an outer polygon flips voxels inside the cavity from `1` back to `0`.

### 3.2 `RTDOSE` Physical Scaling and Frame-Offset Mapping (DICOM PS3.3 C.8.8.3)

Raw unsigned 16-bit or 32-bit multi-frame pixels $P_{\text{raw}}$ are converted to physical Gray (`float32`) using positive `DoseGridScaling` (`3004,000E`) strictly when `DoseUnits == "GY"`:

$$D_{\text{Gy}}[k, j, i] = \text{DoseGridScaling} \cdot P_{\text{raw}}[\pi(k), j, i]$$

Frame positions along the right-handed slice normal $\mathbf{n} = \mathbf{X} \times \mathbf{Y}$ are reconstructed from `ImagePositionPatient` $\mathbf{p}_0$ and relative `GridFrameOffsetVector` (`3004,000C`) entries $g_m$ satisfying $|g_0| \le \varepsilon_p$ (legacy non-zero absolute-$z$ offsets are rejected):

$$\mathbf{p}_m = \mathbf{p}_0 + g_m\,\mathbf{n}$$

The permutation $\pi$ stably sorts frames ascending along $\mathbf{n}$ and verifies uniform collinear spacing within `GeometryTolerance.position_mm` (default `0.01 mm`), emitting `rtdose_frames_reordered` when sorting changed frame order.

### 3.3 Differential vs. Cumulative DVH Integration and ICRU Endpoints

Given co-registered `dose` (`"Gy"`) and boolean `mask` (`"mask"`) sharing shape, coordinate system, and affine within `affine_atol` (`1e-4`), the voxel volume is $V_{\text{vox}} = |\det(A_{0:3,\,0:3})| / 1000\ \text{cc}$ and total ROI volume is $V_{\text{ROI}} = N_{\text{mask}} V_{\text{vox}}$.

Letting $h(u) = \frac{1}{N_{\text{mask}}}\sum_{v \in M} \delta(u - D_v)$ represent the differential dose-volume density (fraction of volume per unit dose), the **cumulative DVH** is its complementary survival integral:

$$V_{\text{cum}}(d) = \int_d^\infty h(u)\,du = \frac{1}{N_{\text{mask}}} \sum_{v \in M} \mathbf{1}[D_v \ge d]$$

Exact summary endpoints follow ICRU Report 83 conventions over the sorted ROI voxel doses $\{D_{(1)}, \dots, D_{(N_{\text{mask}})}\}$:

- **Dose at volume ($D_x$):** Linear quantile interpolation at $q = 1 - x / 100$ (e.g., near-minimum $D_{98}$, coverage $D_{95}$, median $D_{50}$, near-maximum $D_2$).
- **Volume at dose ($V_d$):** Fraction (percentage in `[0, 100]` when `relative=True`, or absolute `cc` when `relative=False`) of active voxels with $D_v \ge d$.

### 3.4 Linear-Quadratic (LQ) Radiobiology: BED, EQD2, and Multi-Course Accumulation

Following Fowler (1989, 2010), for total physical dose $D \ge 0$ (Gy) delivered in $n \ge 1$ equal fractions of dose per fraction $d = D / n$ to a tissue characterized by $\alpha/\beta > 0$ (Gy):

$$\text{BED} = D\left(1 + \frac{d}{\alpha/\beta}\right) = D\left(1 + \frac{D / n}{\alpha/\beta}\right)$$

$$\text{EQD2} = \frac{\text{BED}}{1 + \frac{2}{\alpha/\beta}} = D\,\frac{d + \alpha/\beta}{2 + \alpha/\beta}$$

For $C$ co-registered courses $(D_c, n_c, (\alpha/\beta)_c)$ sharing identical 3D geometry within `affine_atol`, voxelwise multi-course accumulation sums equivalent 2-Gy-per-fraction doses rather than raw physical Gray:

$$\text{EQD2}_{\text{total}}(\mathbf{x}) = \sum_{c=1}^{C} \text{EQD2}_c(\mathbf{x})$$

### 3.5 Dose-Prediction Evaluation, 3D Gamma Index, and AAPM TG-263 Nomenclature

- **Dose-prediction errors (`evaluate_dose_prediction`):** Signed difference map $\Delta D(\mathbf{x}) = D_{\text{pred}}(\mathbf{x}) - D_{\text{ref}}(\mathbf{x})$ (Gy), global and ROI-wise MAE, RMSE, and bias, plus composite `dvh_score_gy` equal to the mean of $\frac{1}{3}(|\Delta D_{\text{mean}}| + |\Delta D_{95}| + |\Delta D_2|)$ across all non-empty ROIs.
- **3D Gamma Index (Low et al., 1998):** For every reference voxel $\mathbf{r}$ satisfying $D_{\text{ref}}(\mathbf{r}) \ge (\tau_{\text{dose}}/100)\max D_{\text{ref}}$:

$$\gamma(\mathbf{r}) = \min_{\mathbf{p} \in \mathcal{N}(\mathbf{r})} \sqrt{\frac{\|\mathbf{p} - \mathbf{r}\|_2^2}{\Delta d^2} + \frac{\bigl(D_{\text{pred}}(\mathbf{p}) - D_{\text{ref}}(\mathbf{r})\bigr)^2}{\Delta D^2}}$$

  where $\|\mathbf{p} - \mathbf{r}\|_2$ is physical Euclidean distance in LPS mm, $\Delta d$ is `dta_mm`, and $\Delta D = (\texttt{dd\_pct}/100)\cdot D_{\text{norm}}$ (global $\max D_{\text{ref}}$ when `local_normalization=False`, or local $D_{\text{ref}}(\mathbf{r})$ when `True`). The pass rate is the fraction of evaluated voxels with $\gamma(\mathbf{r}) \le 1.0$.
- **AAPM TG-263 nomenclature (Mayo et al., 2018):** Standardizes target prefixes (`GTV`, `CTV`, `ITV`, `PTV`), canonical OAR names (e.g., `SpinalCord`, `Brainstem`), planning-risk suffixes (`_PRVnn`), and paired-organ laterality suffixes (`_L`, `_R`). Ambiguous names lacking required laterality or compartment qualifiers are flagged rather than guessed.

### 3.6 Edge Cases and Known Limitations

- **No implicit resampling:** `compute_dvh`, `accumulate_eqd2_doses`, `evaluate_dose_prediction`, and `compute_gamma_index` all reject mismatched shapes, coordinate systems, or affines (`affine_atol = 1e-4`).
- **Voxel-center rasterization:** Exact for grid-aligned contours; very small structures on coarse dose grids may exhibit partial-volume discretization sensitivity.
- **LQ model assumptions:** Standard BED/EQD2 omits incomplete inter-fraction repair, overall treatment time/repopulation corrections, and ongoing scientific debate regarding LQ extrapolation at extreme doses per fraction (`> 10–12 Gy/fx`).
- **Integer-offset Gamma search:** Searches discrete voxel offsets inside `dta_mm * search_radius_factor` without sub-voxel dose interpolation.
- **Research use only:** DVH agreement, Gamma pass rates, and `RTPLAN` metadata inspection never establish physical treatment-plan deliverability or clinical safety.

### 3.7 Verified Primary References

1. **NEMA DICOM Standard PS3.3** — Information Object Definitions:
   - [C.8.8.3 RT Dose Module](https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_C.8.8.3.html) (`DoseUnits` `3004,0002`, `GridFrameOffsetVector` `3004,000C`, `DoseGridScaling` `3004,000E`).
   - [C.8.8.6 ROI Contour Module](https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_C.8.8.6.html) (`ROIContourSequence` `3006,0039`, `ContourGeometricType` `3006,0042`, `ContourData` `3006,0050`).
2. Fowler, J. F. (1989). The linear-quadratic formula and progress in fractionated radiotherapy. *The British Journal of Radiology*, 62(740), 679–694. <https://doi.org/10.1259/0007-1285-62-740-679>
3. Fowler, J. F. (2010). 21 years of Biologically Effective Dose. *The British Journal of Radiology*, 83(991), 554–568. <https://doi.org/10.1259/bjr/31372149>
4. Low, D. A., Harms, W. B., Mutic, S., & Purdy, J. A. (1998). A technique for the quantitative evaluation of dose distributions. *Medical Physics*, 25(5), 656–661. <https://doi.org/10.1118/1.598248>
5. International Commission on Radiation Units and Measurements (ICRU). (2010). *ICRU Report 83: Prescribing, Recording, and Reporting Photon-Beam Intensity-Modulated Radiation Therapy (IMRT).* *Journal of the ICRU*, 10(1). <https://doi.org/10.1093/jicru/ndq001>
6. Mayo, C. S., Moran, J. M., Bosch, W., Xiao, Y., McNutt, T., Popple, R., ... & Michalski, J. (2018). American Association of Physicists in Medicine Task Group 263: Standardizing Nomenclatures in Radiation Oncology. *International Journal of Radiation Oncology, Biology, Physics*, 100(4), 1057–1066. <https://doi.org/10.1016/j.ijrobp.2017.12.013>

---

## 4. How PyNumbra Enforces This

### 4.1 Verified Python API Example

```python
from pynumbra.core import (
    DoseConstraint,
    accumulate_eqd2_doses,
    audit_tg263_names,
    compute_bed,
    compute_dvh,
    compute_eqd2,
    evaluate_dose_constraints,
    map_roi_names,
    resample_image,
)
from pynumbra.evaluation import (
    build_dose_difference_map,
    compute_gamma_index,
    evaluate_dose_prediction,
)
from pynumbra.imaging import load_ct_series, load_rtdose, load_rtplan, load_rtstruct

# 1. Load validated CT, RTSTRUCT, RTDOSE, and read-only RTPLAN metadata
ct = load_ct_series("path/to/ct_dir")
rtstruct = load_rtstruct("path/to/rtstruct.dcm")
rtdose = load_rtdose("path/to/rtdose.dcm")
rtplan = load_rtplan("path/to/rtplan.dcm")

# 2. Rasterize with FrameOfReferenceUID check & XOR hole semantics, align dose explicitly
ptv_mask = rtstruct.rasterize("PTV_60", ct.image.geometry, require_frame_of_reference_match=True)
cord_mask = rtstruct.rasterize(
    "SpinalCord", ct.image.geometry, require_frame_of_reference_match=True
)
dose_on_ct = resample_image(rtdose.image, ct.image.geometry, interpolation="linear")

# 3. Audit AAPM TG-263 ROI names and explicitly map with lineage tracking
tg_audit = audit_tg263_names(["PTV_60", "spinal cord", "Parotid", "Lt_Parotid"])
mapped_masks = map_roi_names({"spinal cord": cord_mask}, {"spinal cord": "SpinalCord"})

# 4. Analytical cumulative DVH and declarative constraint checks
dvh_ptv = compute_dvh(dose_on_ct, ptv_mask, roi_name="PTV_60", bin_width_gy=0.1)
dvh_cord = compute_dvh(dose_on_ct, mapped_masks["SpinalCord"], roi_name="SpinalCord")
checks = evaluate_dose_constraints(
    {"PTV_60": dvh_ptv, "SpinalCord": dvh_cord},
    [
        DoseConstraint("PTV_60", "d95", ">=", 57.0, description="Target coverage D95 >= 57 Gy"),
        DoseConstraint("SpinalCord", "dmax", "<=", 45.0, description="Cord Dmax <= 45 Gy"),
    ],
)

# 5. Linear-Quadratic BED / EQD2 (scalar or volumetric) and multi-course accumulation
bed_60_30 = compute_bed(60.0, n_fractions=30, alpha_beta=3.0)
eqd2_30_vol = compute_eqd2(dose_on_ct, n_fractions=30, alpha_beta=3.0)
eqd2_total = accumulate_eqd2_doses([(dose_course1, 25, 3.0), (dose_course2, 3, 3.0)])

# 6. Dose-prediction evaluation, signed difference map, and 3D Gamma QA
diff_map = build_dose_difference_map(pred_dose, dose_on_ct)
dose_eval = evaluate_dose_prediction(pred_dose, dose_on_ct, rois={"PTV_60": ptv_mask})
gamma = compute_gamma_index(
    pred_dose,
    dose_on_ct,
    dd_pct=3.0,
    dta_mm=3.0,
    dose_threshold_pct=10.0,
    local_normalization=False,
)
```

### 4.2 Exceptions and Structured `Finding` Diagnostics

| Mechanism | Symbol / Code | Severity / Type | Trigger |
| --- | --- | --- | --- |
| Exception | `GeometryError` | Fatal | `< 2` `RTDOSE` frames, mismatched `GridFrameOffsetVector` length, `FrameOfReferenceUID` mismatch or non-coplanar contours in `rasterize`, mismatched dose/mask grids in `compute_dvh`, `accumulate_eqd2_doses`, `evaluate_dose_prediction`, or `compute_gamma_index` |
| Exception | `ContractViolationError` | Fatal | Non-`"Gy"` dose units, non-boolean/`"mask"` masks, empty ROI mask, invalid `n_fractions`/`alpha_beta`, negative dose in BED/EQD2, invalid `DoseConstraint` syntax, unmapped keys with `require_all_mapped=True`, duplicate target name in `map_roi_names`, invalid Gamma tolerances |
| Exception | `MissingMetadataError` | Fatal | Missing required DICOM-RT tags (`DoseGridScaling`, `GridFrameOffsetVector`, `StructureSetROISequence`, `FrameOfReferenceUID`, `TransferSyntaxUID`) |
| Exception | `UnsupportedInputError` | Fatal | Non-`"GY"` `DoseUnits`, non-zero initial `GridFrameOffsetVector` (legacy absolute-$z$ mode), unsupported `BitsAllocated`/`PixelRepresentation`/`TransferSyntaxUID`, non-`CLOSED_PLANAR` contour geometry, wrong `Modality`/`SOPClassUID` |
| Exception | `InputError` | Fatal | Missing file, non-positive `DoseGridScaling`, missing ROI name in `get_structure`, non-finite dose values, empty `body_mask` |
| Finding | `rtdose_frames_reordered` | `info` | `RTDOSE` frames were reordered to ascend along the slice normal |
| Finding | `multiple_frames_of_reference` | `warning` | `RTSTRUCT` references multiple `FrameOfReferenceUID` values across ROIs |
| Finding | `multiple_fraction_groups` | `info` | `RTPLAN` contains multiple fraction groups; summary reports the first group only |
| Finding | `tg263_noncompliant_rois` | `warning` | One or more ROI names do not match canonical AAPM TG-263 conventions |
| Finding | `tg263_ambiguous_rois` | `warning` | One or more paired/compartment ROI names lack unambiguous laterality or qualifier |
| Finding | `negative_predicted_dose` | `warning` | Predicted dose grid contains negative values (`< -1e-4 Gy`) |
| Finding | `empty_roi_skipped` | `warning` | Empty ROI mask skipped during DVH error aggregation in `evaluate_dose_prediction` |
| Finding | `deliverability_not_inferred` | `info` | Unconditionally emitted by `evaluate_dose_prediction` and `compute_gamma_index` |
| Finding | `zero_reference_dose` | `warning` | Reference dose maximum is `<= 0.0 Gy` in `compute_gamma_index`; pass rate set to `0.0` |

### 4.3 Studio Boundary & Companion Resources

In **PyNumbra Studio**, all cumulative DVHs, dose-grid overlays, `RTPLAN` read-only metadata summaries, and 3D Slicer NIfTI-1 exports (`export_for_slicer`) are computed exclusively in Python; browser JavaScript renders pre-computed curves and orthogonal slices without re-implementing dosimetric math.

- **Method Cards & ADRs:**
  - [DICOM-RT Loading & Analytical DVH](../methods/dicom-rt-and-dvh.md)
  - [Radiobiology, Multi-Modality Ingestion, DVF Warping & Clinical QA](../methods/radiobiology-multimodality-and-clinical-qa.md)
  - [Dose Prediction Evaluation & Longitudinal Registration QC](../methods/dose-prediction-and-longitudinal-qc.md)
  - [ADR-0021](../adr/0021-multimodality-radiobiology-clinical-qa-and-viz.md)
- **Interactive Curriculum Notebooks:**
  - {doc}`/_generated/notebooks/02_dicom_rt_and_dvh`
  - {doc}`/_generated/notebooks/04_slicer_interchange_and_rt_pipeline`
  - {doc}`/_generated/notebooks/11_dose_evaluation_and_longitudinal_qc`
