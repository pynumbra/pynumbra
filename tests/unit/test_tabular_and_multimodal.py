# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import json

import numpy as np
import pytest

from pynumbra import (
    CaseRef,
    CombatParameters,
    FeatureTable,
    MultimodalCase,
    SpatialGeometry,
    SpatialImage,
)
from pynumbra.errors import ContractViolationError


def _dummy_image(shape: tuple[int, int, int] = (2, 4, 4)) -> SpatialImage:
    affine = np.array(
        [
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [2.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    geom = SpatialGeometry(shape=shape, affine=affine)
    return SpatialImage(array=np.zeros(shape, dtype=np.float32), geometry=geom, intensity_unit="HU")


def test_feature_table_missingness_subset_and_leakage_free_standardization() -> None:
    raw = np.array(
        [
            [10.0, 2.0, 5.0],
            [20.0, np.nan, 5.0],
            [30.0, 6.0, 5.0],
            [1000.0, 100.0, 5.0],  # Held-out outlier row must NOT affect training fit!
        ],
        dtype=np.float64,
    )
    table = FeatureTable(
        modality="clinical",
        sample_ids=("S1", "S2", "S3", "S4"),
        patient_ids=("P1", "P2", "P3", "P4"),
        feature_names=("age", "biomarker", "constant"),
        values=raw,
        units={"age": "years"},
    )
    assert table.n_samples == 4
    assert table.n_features == 3
    assert table.values.flags.writeable is False
    assert table.missing_fraction_by_feature() == {"age": 0.0, "biomarker": 0.25, "constant": 0.0}

    std_table, mean, std = table.standardize(fit_indices=(0, 1, 2))
    # Training rows: age=[10, 20, 30] -> mean=20, std=sqrt(200/3); biomarker=[2, 6] -> mean=4, std=2
    assert mean[0] == pytest.approx(20.0)
    assert std[0] == pytest.approx(np.sqrt(200.0 / 3.0))
    assert mean[1] == pytest.approx(4.0)
    assert std[1] == pytest.approx(2.0)
    assert mean[2] == pytest.approx(5.0)
    assert std[2] == pytest.approx(0.0)

    # Missing biomarker on S2 stays NaN (never silently zero-imputed)
    assert np.isnan(std_table.values[1, 1])
    # Constant observed feature becomes 0.0 without NaN division error
    assert np.allclose(std_table.values[:, 2], 0.0)
    # Apply saved train params independently to held-out row
    reapplied, _, _ = table.subset_samples(("S4",)).standardize(mean=mean, std=std)
    assert reapplied.values[0, 0] == pytest.approx((1000.0 - 20.0) / np.sqrt(200.0 / 3.0))
    assert std_table.lineage[-1].parameters["zero_variance_features"] == ["constant"]

    selected = std_table.select_features(("constant", "age"))
    assert selected.feature_names == ("constant", "age")
    assert std_table.missing_mask().shape == (4, 3)
    assert bool(std_table.missing_mask()[1, 1])
    summary = selected.summary()
    assert "S1" not in str(summary)
    assert "P1" not in str(summary)


def test_feature_table_rejects_invalid_inputs() -> None:
    with pytest.raises(ContractViolationError, match="non-empty string"):
        FeatureTable(
            modality=" ",
            sample_ids=("S1",),
            patient_ids=("P1",),
            feature_names=("f",),
            values=np.array([[1.0]]),
        )
    with pytest.raises(ContractViolationError, match="patient_ids length"):
        FeatureTable(
            modality="clinical",
            sample_ids=("S1", "S2"),
            patient_ids=("P1",),
            feature_names=("f",),
            values=np.array([[1.0], [2.0]]),
        )
    with pytest.raises(ContractViolationError, match="must have shape"):
        FeatureTable(
            modality="clinical",
            sample_ids=("S1",),
            patient_ids=("P1",),
            feature_names=("f",),
            values=np.array([1.0]),
        )
    with pytest.raises(ContractViolationError, match="unknown feature"):
        FeatureTable(
            modality="clinical",
            sample_ids=("S1",),
            patient_ids=("P1",),
            feature_names=("f",),
            values=np.array([[1.0]]),
            units={"other": "mm"},
        )
    with pytest.raises(ContractViolationError, match="infinite"):
        FeatureTable(
            modality="mutations",
            sample_ids=("S1",),
            patient_ids=("P1",),
            feature_names=("TP53",),
            values=np.array([[np.inf]], dtype=np.float64),
        )

    table = FeatureTable(
        modality="mutations",
        sample_ids=("S1", "S2"),
        patient_ids=("P1", "P2"),
        feature_names=("TP53", "PIK3CA"),
        values=np.array([[np.nan, 1.0], [1.0, 0.0]], dtype=np.float64),
    )
    with pytest.raises(ContractViolationError, match="zero observed values"):
        table.standardize(fit_indices=(0,))
    with pytest.raises(ContractViolationError, match="not both"):
        table.standardize(fit_indices=(0,), mean=[0.0, 0.0], std=[1.0, 1.0])
    with pytest.raises(ContractViolationError, match="provided together"):
        table.standardize(mean=[0.0, 0.0])
    with pytest.raises(ContractViolationError, match="must have shape"):
        table.standardize(mean=[0.0], std=[1.0])
    with pytest.raises(ContractViolationError, match="non-negative"):
        table.standardize(mean=[0.0, 0.0], std=[1.0, -0.5])
    with pytest.raises(ContractViolationError, match="out of bounds"):
        table.standardize(fit_indices=(5,))
    with pytest.raises(ContractViolationError, match="must not be empty"):
        table.standardize(fit_indices=())
    with pytest.raises(ContractViolationError, match="Unknown sample_id"):
        table.subset_samples(("UNKNOWN",))
    with pytest.raises(ContractViolationError, match="Unknown feature"):
        table.select_features(("UNKNOWN",))


def test_multimodal_case_first_class_missingness_and_ablation() -> None:
    ct = _dummy_image()
    clin = FeatureTable(
        modality="clinical",
        sample_ids=("S1",),
        patient_ids=("P1",),
        feature_names=("age",),
        values=np.array([[65.0]], dtype=np.float64),
    )
    case = MultimodalCase(
        case=CaseRef(case_id="CASE-001"),
        expected_modalities=("ct", "clinical", "transcriptomics"),
        images={"ct": ct},
        tables={"clinical": clin},
    )
    assert case.present_modalities == ("ct", "clinical")
    assert case.missing_modalities == ("transcriptomics",)
    assert case.has_modality("ct")
    assert not case.has_modality("transcriptomics")

    dropped = case.with_ablated_modalities(("ct",))
    assert dropped.present_modalities == ("clinical",)
    assert dropped.missing_modalities == ("ct", "transcriptomics")
    assert dropped.summary()["image_shapes"] == {}

    two_sample_table = FeatureTable(
        modality="clinical",
        sample_ids=("S1", "S2"),
        patient_ids=("P1", "P2"),
        feature_names=("age",),
        values=np.array([[65.0], [70.0]], dtype=np.float64),
    )
    with pytest.raises(ContractViolationError, match="exactly 1 sample"):
        MultimodalCase(
            case=CaseRef(case_id="CASE-001"),
            expected_modalities=("clinical",),
            tables={"clinical": two_sample_table},
        )
    with pytest.raises(ContractViolationError, match="expected_modalities"):
        MultimodalCase(
            case=CaseRef(case_id="CASE-001"),
            expected_modalities=("clinical",),
            images={"ct": ct},
        )
    with pytest.raises(ContractViolationError, match="both images and tables"):
        MultimodalCase(
            case=CaseRef(case_id="CASE-001"),
            expected_modalities=("ct",),
            images={"ct": ct},
            tables={"ct": clin},
        )
    with pytest.raises(ContractViolationError, match="unknown modalities"):
        case.with_ablated_modalities(("pet",))


def test_out_of_sample_combat_transform_and_parameter_validation() -> None:
    rng = np.random.default_rng(21)
    n_train = 30
    n_test = 16
    n_total = n_train + n_test
    batches = ["SiteA" if i % 2 == 0 else "SiteB" for i in range(n_total)]
    vals = rng.normal(0.0, 1.0, size=(n_total, 3))
    for i, b in enumerate(batches):
        if b == "SiteB":
            vals[i] = vals[i] * 2.5 + np.array([5.0, -4.0, 3.0])
    vals[2, 1] = np.nan
    vals[n_train + 3, 2] = np.nan

    full = FeatureTable(
        modality="radiomics",
        sample_ids=tuple(f"S{i:03d}" for i in range(n_total)),
        patient_ids=tuple(f"P{i:03d}" for i in range(n_total)),
        feature_names=("f0", "f1", "f2"),
        values=vals,
        units={"f0": "HU", "f2": "mm"},
    )
    train_tbl = full.subset_samples(full.sample_ids[:n_train])
    test_tbl = full.subset_samples(full.sample_ids[n_train:])

    _, params = train_tbl.combat_harmonize(batches[:n_train])
    params_snapshot = json.dumps(params.to_dict(), allow_nan=False)

    # All three out-of-sample apply entry points must agree bit-for-bit.
    via_harmonize, _ = test_tbl.combat_harmonize(batches[n_train:], parameters=params)
    via_apply = test_tbl.apply_combat(params, batches[n_train:])
    via_transform = params.transform(test_tbl, batches[n_train:])

    np.testing.assert_allclose(via_apply.values, via_harmonize.values, equal_nan=True)
    np.testing.assert_allclose(via_transform.values, via_harmonize.values, equal_nan=True)
    assert np.isnan(via_transform.values[3, 2])
    assert dict(via_transform.units) == {"f0": "HU", "f2": "mm"}
    assert via_transform.lineage[-1].name == "tabular.combat_harmonize"
    assert json.dumps(params.to_dict(), allow_nan=False) == params_snapshot

    # Extreme held-out perturbations must never alter fitted parameters.
    extreme_vals = test_tbl.values.copy()
    extreme_vals[0, 0] = 1e6
    extreme_tbl = FeatureTable(
        modality="radiomics",
        sample_ids=test_tbl.sample_ids,
        patient_ids=test_tbl.patient_ids,
        feature_names=test_tbl.feature_names,
        values=extreme_vals,
    )
    _ = params.transform(extreme_tbl, batches[n_train:])
    assert json.dumps(params.to_dict(), allow_nan=False) == params_snapshot

    # Unseen batches and mismatched features fail loudly.
    with pytest.raises(ContractViolationError, match="Unseen batch"):
        test_tbl.apply_combat(params, ["SiteC"] * n_test)
    with pytest.raises(ContractViolationError, match="Unseen batch"):
        params.transform(test_tbl, ["SiteC"] * n_test)
    with pytest.raises(ContractViolationError, match="do not match"):
        params.transform(test_tbl.select_features(("f2", "f1", "f0")), batches[n_train:])
    with pytest.raises(ContractViolationError, match="requires a FeatureTable"):
        params.transform(test_tbl.values, batches[n_train:])  # type: ignore[arg-type]
    with pytest.raises(ContractViolationError, match="CombatParameters"):
        test_tbl.apply_combat(object(), batches[n_train:])  # type: ignore[arg-type]

    # CombatParameters invariant checks.
    with pytest.raises(ContractViolationError, match="strictly positive"):
        CombatParameters(
            feature_names=("f0",),
            grand_mean=np.array([0.0]),
            pooled_std=np.array([0.0]),
            gamma_star={"A": np.array([0.0])},
            delta_star={"A": np.array([1.0])},
        )
    with pytest.raises(ContractViolationError, match="identical batch keys"):
        CombatParameters(
            feature_names=("f0",),
            grand_mean=np.array([0.0]),
            pooled_std=np.array([1.0]),
            gamma_star={"A": np.array([0.0])},
            delta_star={"B": np.array([1.0])},
        )
    with pytest.raises(ContractViolationError, match="strictly positive"):
        CombatParameters(
            feature_names=("f0",),
            grand_mean=np.array([0.0]),
            pooled_std=np.array([1.0]),
            gamma_star={"A": np.array([0.0])},
            delta_star={"A": np.array([-0.5])},
        )


def test_feature_table_deduplicate_features_preserves_units_and_lineage() -> None:
    vals = np.array(
        [
            [1.0, 2.0, 1.0, 1.0 + 1e-12, 9.0],
            [np.nan, 4.0, 2.0, np.nan, 8.0],
            [3.0, 6.0, 3.0, 3.0, 7.0],
        ],
        dtype=np.float64,
    )
    tbl = FeatureTable(
        modality="radiomics",
        sample_ids=("S1", "S2", "S3"),
        patient_ids=("P1", "P2", "P3"),
        feature_names=("shape_a", "intensity_b", "shape_misaligned_nan", "shape_dup", "other"),
        values=vals,
        units={"shape_a": "mm3", "shape_dup": "mm3", "other": "HU"},
    )
    dedup, groups = tbl.deduplicate_features(atol=1e-10)
    assert groups == (("shape_a", "shape_dup"),)
    assert dedup.feature_names == ("shape_a", "intensity_b", "shape_misaligned_nan", "other")
    assert dict(dedup.units) == {"shape_a": "mm3", "other": "HU"}
    assert dedup.values.flags.writeable is False
    assert np.isnan(dedup.values[1, 0])
    step = dedup.lineage[-1]
    assert step.name == "tabular.deduplicate_features"
    assert step.parameters["n_features_before"] == 5
    assert step.parameters["n_features_after"] == 4
    assert step.parameters["n_duplicate_groups"] == 1
    assert step.parameters["dropped_features"] == ["shape_dup"]

    # Calling again yields no duplicate groups and retains columns unchanged.
    dedup2, groups2 = dedup.deduplicate_features()
    assert groups2 == ()
    assert dedup2.feature_names == dedup.feature_names

    with pytest.raises(ContractViolationError, match="atol"):
        tbl.deduplicate_features(atol=-1e-5)
    with pytest.raises(ContractViolationError, match="atol"):
        tbl.deduplicate_features(atol=False)  # type: ignore[arg-type]
