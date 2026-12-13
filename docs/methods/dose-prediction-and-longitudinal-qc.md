# Scientific Method Card: Dose Prediction Evaluation & Longitudinal Registration QC

## 1. Purpose & Scope

Provide grid-verified 3D dose-prediction error maps and DVH error metrics (`build_dose_difference_map`, `evaluate_dose_prediction`), chronological longitudinal timepoint contracts (`TimepointRecord`, `LongitudinalSeries`), deformable Jacobian & landmark/ROI registration QC (`compute_displacement_jacobian`, `evaluate_registration_qc`), and QC-gated longitudinal change analysis (`evaluate_longitudinal_change`).

## 2. Algorithms & Equations

### Dose Prediction & DVH Error (`evaluate_dose_prediction`)

Given predicted dose $D_{\text{pred}}$ and reference dose $D_{\text{ref}}$ (Gy) sharing identical `SpatialGeometry`:

- **Signed voxel difference map:** $\Delta D(x) = D_{\text{pred}}(x) - D_{\text{ref}}(x)$
- **ROI & body errors:** $\text{MAE} = \frac{1}{|M|}\sum_{x\in M} |\Delta D(x)|$, $\text{RMSE} = \sqrt{\frac{1}{|M|}\sum_{x\in M}\Delta D(x)^2}$, $\text{Bias} = \frac{1}{|M|}\sum_{x\in M}\Delta D(x)$
- **Composite DVH endpoint score:** mean over non-empty ROIs of $\frac{1}{3}(|\Delta D_{\text{mean}}| + |\Delta D_{95}| + |\Delta D_{2}|)$.

### Deformation Jacobian (`compute_displacement_jacobian`)

For a grid-aligned 3D displacement vector field $\mathbf{u}(x) = (u_s, u_r, u_c)$ in millimeters with voxel spacing $(h_s, h_r, h_c)$:

$$J_{a,b}(x) = \delta_{ab} + \frac{\partial u_a}{\partial x_b}, \qquad \det J(x) \le 0 \implies \text{local topological folding.}$$

### Registration QC & Longitudinal Change (`evaluate_registration_qc`, `evaluate_longitudinal_change`)

- Evaluates Euclidean landmark Target Registration Error (TRE in mm), aligned ROI Dice, and Jacobian folding fraction against explicit thresholds (`max_tre_threshold_mm`, `min_roi_dice`, `max_folding_fraction`).
- `evaluate_longitudinal_change` enforces `registration_qc_passed is True` by default (`GeometryError` on failure/unverified status), resamples follow-up masks (nearest-neighbor) and follow-up dose (linear) into baseline LPS space, and quantifies volume deltas (`cc`), LPS centroid shifts (`mm`), inter-timepoint Dice, and DVH shifts (`Gy`).

## 3. Known Limitations

- Dose agreement metrics assess numerical distribution fidelity only and do **not** establish treatment-plan deliverability, leaf-sequencing feasibility, or clinical safety.
- Longitudinal centroid shift assumes unimodal connected ROIs; fragmented/multi-focal structures should pair centroid shifts with Dice/Hausdorff overlap.

## 4. Validation Evidence & References

- `tests/scientific/test_dose_and_longitudinal.py`: analytical uniform-shift dose/DVH errors (`2.0 Gy`), constant-shift ($\det J = 1$), anisotropic linear scaling ($\det J = 1.62$), axis-inversion folding ($\det J = -1$), TRE/Dice QC pass/fail gates, and rigid-transform longitudinal alignment parity (`Dice = 1.0`).
- References:
  - Brock, K. K., et al. (2017). *Use of image registration and fusion algorithms and techniques in radiotherapy: Report of the AAPM Radiation Therapy Committee Task Group No. 132.* Medical Physics.
  - Babier, A., et al. (2021). *OpenKBP: The open-access knowledge-based planning grand challenge.* Medical Physics.
