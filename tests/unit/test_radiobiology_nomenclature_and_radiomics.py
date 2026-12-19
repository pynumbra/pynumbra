# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import math

import numpy as np
import pytest

from pynumbra.core import (
    CaseRecord,
    DoseConstraint,
    FeatureTable,
    SpatialGeometry,
    SpatialImage,
    accumulate_eqd2_doses,
    audit_tg263_names,
    compute_bed,
    compute_dvh,
    compute_eqd2,
    evaluate_dose_constraints,
    extract_radiomics_features,
    group_split_cases,
    map_roi_names,
)
from pynumbra.errors import ContractViolationError, GeometryError, InputError


def test_radiobiology_analytical_bed_eqd2_and_accumulation() -> None:
    # Analytical: 70 Gy / 35 fx (2 Gy/fx) with ab=10 -> BED = 70*(1+0.2) = 84.0, EQD2 = 70.0
    assert compute_bed(70.0, n_fractions=35, alpha_beta=10.0) == pytest.approx(84.0)
    assert compute_eqd2(70.0, n_fractions=35, alpha_beta=10.0) == pytest.approx(70.0)

    # Analytical CNS SRS: 18 Gy / 1 fx with ab=2 -> BED = 18*(1+9) = 180.0, EQD2 = 180/2 = 90.0
    assert compute_bed(18.0, n_fractions=1, alpha_beta=2.0) == pytest.approx(180.0)
    assert compute_eqd2(18.0, n_fractions=1, alpha_beta=2.0) == pytest.approx(90.0)

    geom = SpatialGeometry(shape=(4, 4, 4), affine=np.diag([2.0, 2.0, 2.0, 1.0]))
    d1 = SpatialImage(
        array=np.full((4, 4, 4), 30.0, dtype=np.float32), geometry=geom, intensity_unit="Gy"
    )
    d2 = SpatialImage(
        array=np.full((4, 4, 4), 18.0, dtype=np.float32), geometry=geom, intensity_unit="Gy"
    )

    bed_img = compute_bed(d1, n_fractions=15, alpha_beta=10.0)
    assert bed_img.intensity_unit == "BED_Gy"
    assert float(bed_img.array[0, 0, 0]) == pytest.approx(36.0)
    assert bed_img.lineage[-1].name == "radiobiology.bed"

    eqd2_img = compute_eqd2(d2, n_fractions=1, alpha_beta=2.0)
    assert eqd2_img.intensity_unit == "EQD2_Gy"
    assert float(eqd2_img.array[0, 0, 0]) == pytest.approx(90.0)

    acc = accumulate_eqd2_doses([(d1, 15, 2.0), (d2, 1, 2.0)])
    # d1: 30*(1+2/2)/(1+2/2) = 30.0 Gy; d2: 90.0 Gy -> total = 120.0 Gy
    assert acc.intensity_unit == "EQD2_Gy"
    assert float(acc.array[0, 0, 0]) == pytest.approx(120.0)
    assert acc.lineage[-1].name == "radiobiology.accumulate_eqd2"


def test_radiobiology_constraints_and_rejections() -> None:
    geom = SpatialGeometry(shape=(4, 4, 4), affine=np.diag([10.0, 10.0, 10.0, 1.0]))  # 1 cc/voxel
    dose_arr = np.zeros((4, 4, 4), dtype=np.float32)
    dose_arr[:, :, :2] = 60.0
    dose_arr[:, :, 2:] = 20.0
    dose = SpatialImage(array=dose_arr, geometry=geom, intensity_unit="Gy")
    mask = SpatialImage(array=np.ones((4, 4, 4), dtype=bool), geometry=geom, intensity_unit="mask")
    dvh = compute_dvh(dose, mask, roi_name="PTV", bin_width_gy=1.0)

    constraints = [
        DoseConstraint("PTV", "dmean", ">=", 35.0, description="Mean >= 35 Gy"),
        DoseConstraint("PTV", "dmax", "<=", 65.0),
        DoseConstraint("PTV", "dmin", ">", 15.0),
        DoseConstraint("PTV", "d98", ">=", 20.0),
        DoseConstraint("PTV", "d95", ">=", 20.0),
        DoseConstraint("PTV", "d50", ">=", 20.0),
        DoseConstraint("PTV", "d2", "<", 65.0),
        DoseConstraint("PTV", "d_at_pct", ">=", 55.0, threshold=40.0),
        DoseConstraint("PTV", "v_at_gy_pct", "<=", 60.0, threshold=30.0),
        DoseConstraint("PTV", "v_at_gy_cc", "<=", 35.0, threshold=30.0),
        DoseConstraint("SpinalCord", "dmax", "<=", 45.0),
    ]
    evals = evaluate_dose_constraints({"PTV": dvh}, constraints)
    assert all(ev.passed is True for ev in evals[:-1])
    assert evals[-1].status == "missing_roi"
    assert evals[-1].passed is None
    assert evals[0].to_dict()["unit"] == "Gy"
    assert evals[8].to_dict()["unit"] == "%"
    assert evals[9].to_dict()["unit"] == "cc"

    with pytest.raises(ContractViolationError, match="n_fractions"):
        compute_bed(10.0, n_fractions=0, alpha_beta=10.0)
    with pytest.raises(ContractViolationError, match="n_fractions"):
        compute_bed(10.0, n_fractions=True, alpha_beta=10.0)  # type: ignore[arg-type]
    with pytest.raises(ContractViolationError, match="alpha_beta"):
        compute_bed(10.0, n_fractions=5, alpha_beta=-2.0)
    with pytest.raises(ContractViolationError, match="dose"):
        compute_bed(-5.0, n_fractions=5, alpha_beta=10.0)
    with pytest.raises(ContractViolationError, match="threshold"):
        DoseConstraint("PTV", "v_at_gy_pct", "<=", 30.0)
    with pytest.raises(ContractViolationError, match="does not accept threshold"):
        DoseConstraint("PTV", "dmean", "<=", 30.0, threshold=10.0)
    with pytest.raises(ContractViolationError, match="at least one course"):
        accumulate_eqd2_doses([])
    geom2 = SpatialGeometry(shape=(2, 4, 4), affine=np.diag([2.0, 2.0, 2.0, 1.0]))
    d_bad = SpatialImage(
        array=np.ones((2, 4, 4), dtype=np.float32), geometry=geom2, intensity_unit="Gy"
    )
    d_ok = SpatialImage(
        array=np.ones((4, 4, 4), dtype=np.float32), geometry=geom, intensity_unit="Gy"
    )
    with pytest.raises(GeometryError, match="shape"):
        accumulate_eqd2_doses([(d_ok, 1, 2.0), (d_bad, 1, 2.0)])
    with pytest.raises(InputError, match="non-finite"):
        compute_bed(
            SpatialImage(
                array=np.full((4, 4, 4), np.nan, dtype=np.float32),
                geometry=geom,
                intensity_unit="Gy",
            ),
            n_fractions=1,
            alpha_beta=10.0,
        )


def test_tg263_nomenclature_audit_and_roi_mapping() -> None:
    audit = audit_tg263_names(
        [
            "Lung_L",
            "LUNG_R",
            "Spinal-Cord",
            "Bowel_sm_CBCT",
            "Stomach_duo_CBCT",
            "gtv-3",
            "Cochlea",
            "Brainstem",
            "UnknownWidget",
        ]
    )
    by_raw = {e.raw_name: e for e in audit.entries}
    assert by_raw["Lung_L"].compliant is True
    assert by_raw["Brainstem"].compliant is True
    assert by_raw["LUNG_R"].suggested_name == "Lung_R"
    assert by_raw["Spinal-Cord"].suggested_name == "SpinalCord"
    assert by_raw["Bowel_sm_CBCT"].suggested_name == "Bowel_Small"
    assert by_raw["Stomach_duo_CBCT"].suggested_name == "Stomach"
    assert by_raw["gtv-3"].suggested_name == "GTV_3"
    assert by_raw["Cochlea"].ambiguous is True
    assert by_raw["Cochlea"].suggested_name is None
    assert by_raw["UnknownWidget"].suggested_name is None
    assert audit.n_ambiguous >= 1
    assert any(f.code == "tg263_ambiguous_rois" for f in audit.findings)
    assert audit.to_dict()["n_total"] == 9

    more_audit = audit_tg263_names(
        [
            "brainstem_prv",
            "Brainstem",
            "Optic Chiasm",
            "Oesophagus",
            "Duodenum",
            "Bowel_Large",
            "Bowel",
            "Heart",
            "Liver",
            "Bladder",
            "Rectum",
            "Larynx",
            "Mandible",
            "Body",
            "Lungs",
            "Optic Nerve Left",
            "Optic Nerve",
            "Parotid",
            "ptv-5000",
        ]
    )
    more_map = {e.raw_name: e for e in more_audit.entries}
    assert more_map["Optic Chiasm"].suggested_name == "OpticChiasm"
    assert more_map["Oesophagus"].suggested_name == "Esophagus"
    assert more_map["Bowel"].ambiguous is True
    assert more_map["Optic Nerve Left"].suggested_name == "OpticNrv_L"
    assert more_map["Optic Nerve"].ambiguous is True
    assert more_map["Parotid"].ambiguous is True
    assert more_map["Lungs"].suggested_name == "Lungs"
    assert more_map["Body"].suggested_name == "External"
    assert more_map["ptv-5000"].suggested_name == "PTV_5000"

    with pytest.raises(ContractViolationError, match="at least one ROI"):
        audit_tg263_names([])
    with pytest.raises(ContractViolationError, match="non-empty strings"):
        audit_tg263_names(["  "])

    geom = SpatialGeometry(shape=(2, 2, 2), affine=np.eye(4))
    m1 = SpatialImage(array=np.ones((2, 2, 2), dtype=bool), geometry=geom, intensity_unit="mask")
    mapped = map_roi_names({"LUNG_R": m1, "Brainstem": m1}, {"LUNG_R": "Lung_R"})
    assert set(mapped.keys()) == {"Lung_R", "Brainstem"}
    assert mapped["Lung_R"].lineage[-1].name == "nomenclature.map_roi_name"

    with pytest.raises(ContractViolationError, match="require_all_mapped"):
        map_roi_names(
            {"LUNG_R": m1, "Brainstem": m1}, {"LUNG_R": "Lung_R"}, require_all_mapped=True
        )
    with pytest.raises(ContractViolationError, match="collision"):
        map_roi_names({"A": m1, "B": m1}, {"A": "Lung_L", "B": "Lung_L"})


def test_pure_numpy_radiomics_analytical_and_combat_harmonization() -> None:
    # 2x3x4 mm box at spacing (2.0, 2.0, 2.0) -> 24 voxels * 8 mm^3 = 192 mm^3 = 0.192 cc
    # Physical dimensions: 4 mm x 6 mm x 8 mm -> surface area = 2*(4*6 + 4*8 + 6*8) = 208 mm^2
    geom = SpatialGeometry(shape=(6, 7, 8), affine=np.diag([2.0, 2.0, 2.0, 1.0]))
    hu = np.full((6, 7, 8), -1000.0, dtype=np.float32)
    mask_arr = np.zeros((6, 7, 8), dtype=bool)
    mask_arr[1:3, 2:5, 2:6] = True
    # Alternating values 0 and 50 HU inside ROI
    roi_vals = np.zeros((2, 3, 4), dtype=np.float32)
    roi_vals[:, :, 1::2] = 50.0
    hu[1:3, 2:5, 2:6] = roi_vals

    img = SpatialImage(array=hu, geometry=geom, intensity_unit="HU")
    mask = SpatialImage(array=mask_arr, geometry=geom, intensity_unit="mask")
    res = extract_radiomics_features(img, mask, roi_name="TestBox", bin_width=25.0)
    assert res.features["shape_volume_cc"] == pytest.approx(0.192)
    assert res.features["shape_surface_area_mm2"] == pytest.approx(208.0)
    expected_sph = (math.pi ** (1.0 / 3.0)) * ((6.0 * 192.0) ** (2.0 / 3.0)) / 208.0
    assert res.features["shape_sphericity"] == pytest.approx(expected_sph)
    assert res.features["fo_mean"] == pytest.approx(25.0)
    assert res.features["fo_std"] == pytest.approx(25.0)
    assert res.features["fo_entropy"] == pytest.approx(1.0)
    assert res.units["fo_mean"] == "HU"
    tbl = res.to_feature_table(sample_id="S1", patient_id="P1")
    assert tbl.modality == "radiomics"
    assert tbl.n_features == 18
    assert res.to_dict()["voxel_count"] == 24

    # Leakage-free ComBat harmonization with NaNs preserved
    rng = np.random.default_rng(11)
    n = 40
    batches = ["A" if i % 2 == 0 else "B" for i in range(n)]
    x_sig = rng.normal(0.0, 1.0, size=(n, 3))
    x_raw = x_sig.copy()
    for i, b in enumerate(batches):
        if b == "B":
            x_raw[i] = x_raw[i] * 2.0 + np.array([4.0, -3.0, 2.0])
    x_raw[3, 1] = np.nan
    x_raw[31, 1] = np.nan

    ft = FeatureTable(
        modality="radiomics",
        sample_ids=tuple(f"S{i:02d}" for i in range(n)),
        patient_ids=tuple(f"P{i:02d}" for i in range(n)),
        feature_names=("f0", "f1", "f2"),
        values=x_raw,
    )
    train_tbl = ft.subset_samples(ft.sample_ids[:24])
    test_tbl = ft.subset_samples(ft.sample_ids[24:])
    tr_harm, params = train_tbl.combat_harmonize(batches[:24])
    te_harm, _ = test_tbl.combat_harmonize(batches[24:], parameters=params)
    assert np.isnan(tr_harm.values[3, 1])
    assert np.isnan(te_harm.values[31 - 24, 1])

    te_b_arr = np.array(batches[24:])
    raw_gap = float(
        np.mean(
            np.abs(
                np.nanmean(test_tbl.values[te_b_arr == "B"], axis=0)
                - np.nanmean(test_tbl.values[te_b_arr == "A"], axis=0)
            )
        )
    )
    harm_gap = float(
        np.mean(
            np.abs(
                np.nanmean(te_harm.values[te_b_arr == "B"], axis=0)
                - np.nanmean(te_harm.values[te_b_arr == "A"], axis=0)
            )
        )
    )
    assert harm_gap < 0.4 * raw_gap
    assert params.to_dict()["batches"] == ["A", "B"]

    with pytest.raises(ContractViolationError, match="Unseen batch"):
        test_tbl.combat_harmonize(["C"] * test_tbl.n_samples, parameters=params)
    with pytest.raises(ContractViolationError, match="not both"):
        ft.combat_harmonize(batches, fit_indices=[0, 1], parameters=params)

    # Fit using fit_indices directly & exercise validation guards
    harm_idx, p_idx = ft.combat_harmonize(batches, fit_indices=list(range(24)))
    assert harm_idx.lineage[-1].name == "tabular.combat_harmonize"
    assert p_idx.to_dict()["batches"] == ["A", "B"]
    with pytest.raises(ContractViolationError, match="batches length"):
        ft.combat_harmonize(["A"])
    with pytest.raises(ContractViolationError, match="fit_indices must not be empty"):
        ft.combat_harmonize(batches, fit_indices=[])
    with pytest.raises(ContractViolationError, match="out of bounds"):
        ft.combat_harmonize(batches, fit_indices=[999])
    with pytest.raises(ContractViolationError, match="at least 2 finite"):
        ft.combat_harmonize(batches, fit_indices=[0, 1])

    # Radiomics contract & edge-case tests (constant ROI, invalid params, mismatched geometry)
    const_img = SpatialImage(
        array=np.full((6, 7, 8), 10.0, dtype=np.float32),
        geometry=geom,
        intensity_unit="HU",
    )
    const_rad = extract_radiomics_features(const_img, mask)
    assert const_rad.features["glcm_contrast"] == pytest.approx(0.0)
    assert const_rad.features["fo_skewness"] == pytest.approx(0.0)
    with pytest.raises(ContractViolationError, match="bool SpatialImage"):
        extract_radiomics_features(img, img)
    with pytest.raises(ContractViolationError, match="bin_width"):
        extract_radiomics_features(img, mask, bin_width=-1.0)
    with pytest.raises(ContractViolationError, match="max_glcm_levels"):
        extract_radiomics_features(img, mask, max_glcm_levels=1)
    bad_geom = SpatialGeometry(shape=(2, 2, 2), affine=np.eye(4))
    with pytest.raises(GeometryError, match="shape/axes"):
        extract_radiomics_features(
            img,
            SpatialImage(
                array=np.ones((2, 2, 2), dtype=bool), geometry=bad_geom, intensity_unit="mask"
            ),
        )
    tiny_mask = np.zeros((6, 7, 8), dtype=bool)
    tiny_mask[1, 1, 1] = True
    with pytest.raises(ContractViolationError, match="at least 2 active voxels"):
        extract_radiomics_features(
            img,
            SpatialImage(array=tiny_mask, geometry=geom, intensity_unit="mask"),
        )
    nan_arr = hu.copy()
    nan_arr[1, 2, 2] = np.nan
    with pytest.raises(InputError, match="non-finite"):
        extract_radiomics_features(
            SpatialImage(array=nan_arr, geometry=geom, intensity_unit="HU"), mask
        )


def test_hierarchical_multilesion_splits() -> None:
    records = []
    pat_labels = {}
    for p in range(12):
        pid = f"PAT_{p:02d}"
        pat_labels[pid] = "high_burden" if p < 6 else "low_burden"
        for les in range(2):
            records.append(
                CaseRecord(
                    case_id=f"{pid}_L{les}",
                    patient_id=pid,
                    label=les,  # mixed lesion-level labels inside the SAME patient!
                    lesion_id=f"L{les}",
                )
            )
    assert records[0].to_dict()["lesion_id"] == "L0"

    # Default stratify=True rejects mixed per-patient lesion labels
    with pytest.raises(ContractViolationError, match="consistent label per patient"):
        group_split_cases(records, stratify=True)

    # Explicit patient_stratify_labels enables patient-level stratification while grouping lesions
    split = group_split_cases(
        records,
        train_fraction=0.5,
        val_fraction=0.25,
        test_fraction=0.25,
        seed=5,
        stratify=True,
        patient_stratify_labels=pat_labels,
    )
    assert split.patient_ids("train").isdisjoint(split.patient_ids("test"))
    assert len(split.train) == 12
    assert len(split.val) == 8
    assert len(split.test) == 4
    with pytest.raises(ContractViolationError, match="only be provided when stratify=True"):
        group_split_cases(records, stratify=False, patient_stratify_labels=pat_labels)
