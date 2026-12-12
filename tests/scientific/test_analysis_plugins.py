# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from pynumbra.analysis import (
    AnalysisRequest,
    IntegratedGradientsPlugin,
    OcclusionInterventionPlugin,
    calibration_metrics,
    ensemble_uncertainty,
    integrated_gradients,
    predictive_entropy,
    risk_coverage_curve,
    run_occlusion_intervention,
)
from pynumbra.core import CaseRef, SpatialGeometry, SpatialImage
from pynumbra.errors import CapabilityError, ContractViolationError, InputError
from pynumbra.models import CallableModelAdapter, ModelTask, PyTorchModelAdapter, TargetSpec


def _make_spatial_volume(shape: tuple[int, int, int] = (4, 6, 6)) -> SpatialImage:
    rng = np.random.default_rng(17)
    arr = rng.normal(loc=0.5, scale=0.4, size=shape).astype(np.float32)
    geom = SpatialGeometry(shape=shape, affine=np.diag([2.0, 1.5, 1.5, 1.0]))
    return SpatialImage(array=arr, geometry=geom, intensity_unit="HU")


def test_callable_adapter_capability_rejection_and_occlusion_controls() -> None:
    vol = _make_spatial_volume()

    # Deterministic spatial sensitivity: model scores 2.0 * mean over box + 0.5 * bias
    black_box = CallableModelAdapter(
        lambda x: 2.0 * x + 0.5,
        name="blackbox_linear",
        task=ModelTask.REGRESSION,
        output_name="score_map",
        output_kind="continuous_maps",
    )
    target = TargetSpec(output_name="score_map", source="continuous_maps", reduction="sum")

    # Integrated Gradients fails loudly before allocation because gradients are unsupported
    with pytest.raises(CapabilityError, match="gradients"):
        integrated_gradients(black_box, vol, target)

    # Occlusion intervention succeeds cleanly with matched random controls
    mask = np.zeros(vol.array.shape, dtype=bool)
    mask[1:3, 2:4, 2:4] = True
    res1 = run_occlusion_intervention(
        black_box,
        vol,
        target,
        mask,
        fill_value=0.0,
        matched_random_controls=5,
        seed=99,
        case_ref=CaseRef(case_id="case_occ"),
    )
    res2 = OcclusionInterventionPlugin().run(
        black_box,
        vol,
        AnalysisRequest(
            method="intervention.occlusion",
            target=target,
            parameters={"fill_value": 0.0, "matched_random_controls": 5},
            seed=99,
            case_ref=CaseRef(case_id="case_occ"),
        ),
        occlusion_mask=mask,
    )

    expected_delta = -2.0 * float(np.sum(vol.array[mask]))
    assert res1.metrics["target_delta"] == pytest.approx(expected_delta, abs=1e-4)
    assert res1.metrics["control_delta_mean"] == pytest.approx(res2.metrics["control_delta_mean"])
    assert "delta_vs_control" in res1.metrics
    assert res1.to_summary_dict()["spatial_map_sha256"] is None

    # ROI-masked and voxel-level target reductions work on occlusion too
    roi_target = TargetSpec(
        output_name="score_map",
        source="continuous_maps",
        reduction="mean",
        roi_mask=mask,
        roi_source="ground_truth",
    )
    occ_roi = run_occlusion_intervention(black_box, vol, roi_target, mask, fill_value=0.0)
    assert occ_roi.metrics["occluded_target"] == pytest.approx(0.5)

    vox_target = TargetSpec(
        output_name="score_map",
        source="continuous_maps",
        reduction="voxel",
        voxel_index=(1, 2, 2),
    )
    occ_vox = run_occlusion_intervention(black_box, vol, vox_target, mask, fill_value=0.0)
    assert occ_vox.metrics["occluded_target"] == pytest.approx(0.5)

    # Validation edge cases on occlusion intervention
    with pytest.raises(CapabilityError, match="probabilities"):
        run_occlusion_intervention(
            black_box,
            vol,
            TargetSpec(output_name="score_map", source="probabilities"),
            mask,
        )
    with pytest.raises(ContractViolationError, match="at least one True"):
        run_occlusion_intervention(black_box, vol, target, np.zeros_like(mask))
    with pytest.raises(InputError, match="incompatible"):
        run_occlusion_intervention(black_box, vol, target, np.ones((2, 2, 2), dtype=bool))
    with pytest.raises(ContractViolationError, match="occlusion_mask"):
        OcclusionInterventionPlugin().run(
            black_box,
            vol,
            AnalysisRequest(method="intervention.occlusion", target=target),
        )


def test_uncertainty_calibration_and_risk_coverage_math() -> None:
    # Binary entropy: p = 0.5 -> ln(2); p = 0.0 -> ~0
    ent_bin = predictive_entropy(np.array([0.0, 0.5, 1.0]), class_axis=None)
    assert ent_bin[0] == pytest.approx(0.0, abs=1e-6)
    assert ent_bin[1] == pytest.approx(np.log(2.0), abs=1e-6)

    # Identical ensemble members -> epistemic MI == 0
    p_identical = np.array([[0.8, 0.2], [0.5, 0.5]], dtype=np.float32)
    ens_same = ensemble_uncertainty([p_identical, p_identical], class_axis=1)
    np.testing.assert_allclose(ens_same.mutual_information, 0.0, atol=1e-6)

    # Maximally disagreeing members: [1, 0] vs [0, 1] -> H(mean)=ln(2), E[H]=0 -> MI=ln(2)
    m_a = np.array([[1.0, 0.0]], dtype=np.float32)
    m_b = np.array([[0.0, 1.0]], dtype=np.float32)
    ens_diff = ensemble_uncertainty([m_a, m_b], class_axis=1)
    assert ens_diff.mutual_information[0] == pytest.approx(np.log(2.0), abs=1e-5)

    # Calibration: exact Brier/ECE check
    cal = calibration_metrics(np.array([0.1, 0.1, 0.9, 0.9]), np.array([0, 0, 1, 1]), n_bins=5)
    assert cal.brier_score == pytest.approx(0.01, abs=1e-6)
    assert cal.expected_calibration_error == pytest.approx(0.10, abs=1e-6)
    assert cal.prevalence == pytest.approx(0.5)

    # Risk-coverage: lowest uncertainty has 0 errors, highest uncertainty has all errors
    rc = risk_coverage_curve(
        uncertainties=np.array([0.1, 0.2, 0.8, 0.9]),
        errors=np.array([0.0, 0.0, 1.0, 1.0]),
        coverages=(0.5, 1.0),
    )
    assert rc.risks == pytest.approx((0.0, 0.5))
    assert rc.aurc < 0.5

    with pytest.raises(ContractViolationError, match=">= 2 ensemble"):
        ensemble_uncertainty([p_identical])
    with pytest.raises(ContractViolationError, match=r"\[0, 1\]"):
        predictive_entropy(np.array([-0.5, 1.5]), class_axis=None)
    with pytest.raises(InputError, match="equal length"):
        calibration_metrics(np.array([0.2, 0.8]), np.array([0]))


def test_integrated_gradients_analytic_completeness_and_adebayo_sanity_check() -> None:
    torch = pytest.importorskip("torch")
    nn = torch.nn

    class Quadratic3D(nn.Module):
        def __init__(self, weights: np.ndarray) -> None:
            super().__init__()
            self.register_buffer("w", torch.tensor(weights, dtype=torch.float32))

        def forward(self, x: Any) -> Any:
            return self.w * (x * x)

    vol = _make_spatial_volume((4, 5, 5))
    weights = (
        np.arange(1, 1 + vol.array.size, dtype=np.float32).reshape(1, 1, *vol.array.shape) * 0.05
    )
    quad_adapter = PyTorchModelAdapter(
        Quadratic3D(weights),
        name="analytic_quad",
        task=ModelTask.REGRESSION,
        output_name="out",
        output_kind="continuous_maps",
    )
    target_quad = TargetSpec(output_name="out", source="continuous_maps", reduction="sum")

    ig_res = integrated_gradients(
        quad_adapter, vol, target_quad, steps=16, convergence_warn_tol=1e-3
    )
    # Exact IG for w * x^2 from baseline 0 is w * x^2
    expected_ig = weights[0, 0] * (vol.array**2)
    assert ig_res.spatial_map is not None
    np.testing.assert_allclose(ig_res.spatial_map, expected_ig, atol=1e-4)
    assert ig_res.metrics["convergence_delta"] < 1e-4
    assert ig_res.warnings == ()

    # Parameter randomization sanity check (Adebayo et al., 2018) on a 3D Conv network
    torch.manual_seed(7)
    conv_net = nn.Sequential(
        nn.Conv3d(1, 2, kernel_size=3, padding=1), nn.ReLU(), nn.Conv3d(2, 2, kernel_size=1)
    )
    seg_adapter = PyTorchModelAdapter(
        conv_net,
        name="conv3d_seg",
        task=ModelTask.SEGMENTATION,
        output_name="seg",
        output_kind="logits",
    )
    seg_target = TargetSpec(output_name="seg", source="logits", class_index=1, reduction="sum")
    req = AnalysisRequest(
        method="attribution.integrated_gradients",
        target=seg_target,
        parameters={"steps": 8},
    )
    plugin = IntegratedGradientsPlugin()
    ig_trained = plugin.run(seg_adapter, vol, req)

    # Randomize parameters independently and confirm attribution shifts substantially
    torch.manual_seed(12345)
    with torch.no_grad():
        for param in conv_net.parameters():
            nn.init.normal_(param, mean=0.0, std=1.0)
    ig_randomized = plugin.run(seg_adapter, vol, req)

    assert ig_trained.spatial_map is not None
    assert ig_randomized.spatial_map is not None
    v1 = ig_trained.spatial_map.ravel().astype(np.float64)
    v2 = ig_randomized.spatial_map.ravel().astype(np.float64)
    cos_sim = float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)))
    assert abs(cos_sim) < 0.85

    # Controlled occlusion on PyTorch adapter also works identically
    occ_mask = np.zeros(vol.array.shape, dtype=bool)
    occ_mask[1:3, 1:4, 1:4] = True
    occ_res = run_occlusion_intervention(
        seg_adapter, vol, seg_target, occ_mask, matched_random_controls=3, seed=5
    )
    assert occ_res.metrics["occluded_voxels"] == float(np.count_nonzero(occ_mask))

    # Custom baseline and tight convergence warning path in IG
    ig_warn = integrated_gradients(
        seg_adapter,
        vol.array[np.newaxis, np.newaxis, ...],
        seg_target,
        baseline=np.zeros((1, 1, *vol.array.shape), dtype=np.float32),
        steps=2,
        convergence_warn_tol=0.0,
    )
    assert any(f.code == "ig_convergence_delta_high" for f in ig_warn.warnings)
