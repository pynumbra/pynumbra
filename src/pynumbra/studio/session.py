# SPDX-License-Identifier: Apache-2.0
"""Serializable PyNumbra Studio session state consuming core engine artifacts."""

from __future__ import annotations

import importlib
import importlib.util
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal, cast

import numpy as np

from pynumbra.analysis.channels import (
    ChannelAblationResult,
    ChannelDiagnosticsReport,
    diagnose_layer_channels,
    run_channel_ablation,
)
from pynumbra.analysis.comparison import CheckpointComparisonResult, compare_model_adapters
from pynumbra.artifacts.manifest import write_json_atomic
from pynumbra.artifacts.run_manifest import RunManifest, build_run_manifest
from pynumbra.core.findings import Finding
from pynumbra.core.geometry import SpatialGeometry
from pynumbra.core.identity import CaseRef, validate_identifier
from pynumbra.core.image import SpatialImage
from pynumbra.errors import ContractViolationError, InputError
from pynumbra.evaluation.cohort import CaseMetricRecord, CohortResult, aggregate_cohort_metrics
from pynumbra.evaluation.segmentation import build_error_map, evaluate_segmentation
from pynumbra.models.callable import CallableModelAdapter
from pynumbra.models.contracts import ModelSpec, ModelTask, TargetSpec
from pynumbra.models.graph import ExecutedGraph, trace_executed_graph

__all__ = [
    "StudioCaseBundle",
    "StudioSession",
    "build_demo_session",
]

PlaneName = Literal["axial", "coronal", "sagittal"]


def _downsample_2d(arr: np.ndarray, *, max_dim: int = 160) -> tuple[np.ndarray, int]:
    stride = 1
    while max(arr.shape) // stride > max_dim:
        stride *= 2
    if stride > 1:
        return arr[::stride, ::stride], stride
    return arr, 1


def _extract_plane(arr3d: np.ndarray, plane: PlaneName, index: int) -> np.ndarray:
    if plane == "axial":
        return arr3d[index, :, :]
    if plane == "coronal":
        return arr3d[:, index, :]
    if plane == "sagittal":
        return arr3d[:, :, index]
    raise ContractViolationError(f"Unsupported slice plane {plane!r}.")


@dataclass(frozen=True)
class StudioCaseBundle:
    """Single pseudonymous case payload displayed in PyNumbra Studio."""

    case_id: str
    image: SpatialImage
    reference_mask: SpatialImage | None = None
    prediction_mask: SpatialImage | None = None
    error_map: SpatialImage | None = None
    overlay_map: SpatialImage | None = None
    overlay_label: str = ""
    subgroup: str | None = None
    metrics: Mapping[str, float | None] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        """Validate identifiers, shapes, and freeze metric mapping."""
        validate_identifier("case_id", self.case_id)
        ref_shape = self.image.geometry.shape
        for label, extra in (
            ("reference_mask", self.reference_mask),
            ("prediction_mask", self.prediction_mask),
            ("error_map", self.error_map),
            ("overlay_map", self.overlay_map),
        ):
            if extra is not None and extra.geometry.shape != ref_shape:
                raise ContractViolationError(
                    f"StudioCaseBundle {label} shape {extra.geometry.shape} != image {ref_shape}."
                )
        object.__setattr__(self, "metrics", MappingProxyType(dict(self.metrics)))

    def to_summary_dict(self) -> dict[str, Any]:
        """Serialize non-array case metadata and metrics for overview responses."""
        return {
            "case_id": self.case_id,
            "shape": list(self.image.geometry.shape),
            "spacing_mm": [float(x) for x in self.image.geometry.spacing],
            "coordinate_system": self.image.geometry.coordinate_system,
            "intensity_unit": self.image.intensity_unit,
            "subgroup": self.subgroup,
            "metrics": dict(self.metrics),
            "has_reference_mask": self.reference_mask is not None,
            "has_prediction_mask": self.prediction_mask is not None,
            "has_error_map": self.error_map is not None,
            "has_overlay_map": self.overlay_map is not None,
            "overlay_label": self.overlay_label,
        }


@dataclass(frozen=True)
class StudioSession:
    """Read-only workspace bundle powering PyNumbra Studio HTTP endpoints and offline saves."""

    title: str
    cases: Mapping[str, StudioCaseBundle]
    cohort: CohortResult | None = None
    model_spec: ModelSpec | None = None
    executed_graph: ExecutedGraph | None = None
    channel_diagnostics: ChannelDiagnosticsReport | None = None
    channel_ablation: ChannelAblationResult | None = None
    checkpoint_comparison: CheckpointComparisonResult | None = None
    manifests: tuple[RunManifest, ...] = ()
    _cached_sections: Mapping[str, Any] = field(
        default_factory=lambda: MappingProxyType({}), repr=False
    )

    def __post_init__(self) -> None:
        """Freeze session mappings and verify non-empty case dictionary."""
        if not self.title.strip():
            raise ContractViolationError("StudioSession.title must be non-empty.")
        if not self.cases:
            raise InputError("StudioSession must contain at least one StudioCaseBundle.")
        object.__setattr__(self, "cases", MappingProxyType(dict(self.cases)))
        object.__setattr__(self, "_cached_sections", MappingProxyType(dict(self._cached_sections)))

    def cohort_payload(self) -> dict[str, Any] | None:
        """Return serialized cohort evaluation payload, if present."""
        if self.cohort is not None:
            return self.cohort.to_dict()
        return self._cached_sections.get("cohort")

    def model_spec_payload(self) -> dict[str, Any] | None:
        """Return serialized model contract metadata, if present."""
        if self.model_spec is not None:
            return self.model_spec.to_dict()
        return self._cached_sections.get("model_spec")

    def graph_payload(self) -> dict[str, Any] | None:
        """Return serialized executed graph payload with Mermaid text, if present."""
        if self.executed_graph is not None:
            out = self.executed_graph.to_dict()
            out["mermaid"] = self.executed_graph.to_mermaid()
            return out
        return self._cached_sections.get("executed_graph")

    def channels_payload(self) -> dict[str, Any]:
        """Return serialized channel diagnostics and ablation payloads."""
        diag = (
            self.channel_diagnostics.to_dict()
            if self.channel_diagnostics is not None
            else self._cached_sections.get("channel_diagnostics")
        )
        abl = (
            self.channel_ablation.to_dict()
            if self.channel_ablation is not None
            else self._cached_sections.get("channel_ablation")
        )
        return {"diagnostics": diag, "ablation": abl}

    def comparison_payload(self) -> dict[str, Any] | None:
        """Return serialized checkpoint comparison payload, if present."""
        if self.checkpoint_comparison is not None:
            return self.checkpoint_comparison.to_dict()
        return self._cached_sections.get("checkpoint_comparison")

    def manifests_payload(self) -> list[dict[str, Any]]:
        """Return serialized reproducible run manifests."""
        if self.manifests:
            return [m.to_dict() for m in self.manifests]
        cached = self._cached_sections.get("manifests")
        return list(cast(list[dict[str, Any]], cached)) if isinstance(cached, list) else []

    def overview_dict(self) -> dict[str, Any]:
        """Return workspace summary consumed by the Studio navigation header and tabs."""
        return {
            "title": self.title,
            "n_cases": len(self.cases),
            "cases": [self.cases[cid].to_summary_dict() for cid in sorted(self.cases)],
            "model_spec": self.model_spec_payload(),
            "has_cohort": self.cohort_payload() is not None,
            "has_graph": self.graph_payload() is not None,
            "has_channels": any(v is not None for v in self.channels_payload().values()),
            "has_comparison": self.comparison_payload() is not None,
            "n_manifests": len(self.manifests_payload()),
        }

    def slice_payload(
        self,
        case_id: str,
        *,
        plane: PlaneName = "axial",
        index: int | None = None,
    ) -> dict[str, Any]:
        """Extract one 2D orthogonal slice with aligned contours, error map, and overlay."""
        if case_id not in self.cases:
            raise InputError(f"Unknown case_id {case_id!r}.")
        bundle = self.cases[case_id]
        axis_map = {"axial": 0, "coronal": 1, "sagittal": 2}
        if plane not in axis_map:
            raise InputError(f"Unsupported plane {plane!r}; choose axial, coronal, or sagittal.")
        axis = axis_map[plane]
        dim_size = bundle.image.geometry.shape[axis]
        k = dim_size // 2 if index is None else index
        if not (0 <= k < dim_size):
            raise InputError(f"Slice index {k} out of bounds [0, {dim_size}) for plane {plane!r}.")

        img_2d, stride = _downsample_2d(_extract_plane(bundle.image.array, plane, k))
        img_rounded = np.round(img_2d.astype(np.float64), 3).tolist()
        v_min = float(np.min(bundle.image.array))
        v_max = float(np.max(bundle.image.array))

        def _opt_2d(sp: SpatialImage | None, *, integer: bool = False) -> list[list[Any]] | None:
            if sp is None:
                return None
            sl = _extract_plane(sp.array, plane, k)
            if stride > 1:
                sl = sl[::stride, ::stride]
            if integer:
                return sl.astype(np.int64).tolist()
            return np.round(sl.astype(np.float64), 4).tolist()

        sp_3 = bundle.image.geometry.spacing
        if plane == "axial":
            px_aspect = float(sp_3[1] / sp_3[2])
        elif plane == "coronal":
            px_aspect = float(sp_3[0] / sp_3[2])
        else:
            px_aspect = float(sp_3[0] / sp_3[1])

        overlay_2d = _opt_2d(bundle.overlay_map)
        ov_min = float(np.min(bundle.overlay_map.array)) if bundle.overlay_map is not None else None
        ov_max = float(np.max(bundle.overlay_map.array)) if bundle.overlay_map is not None else None

        return {
            "case_id": case_id,
            "plane": plane,
            "index": k,
            "max_index": dim_size - 1,
            "height": int(img_2d.shape[0]),
            "width": int(img_2d.shape[1]),
            "pixel_aspect": px_aspect,
            "intensity_unit": bundle.image.intensity_unit,
            "volume_min": v_min,
            "volume_max": v_max,
            "image": img_rounded,
            "reference_mask": _opt_2d(bundle.reference_mask, integer=True),
            "prediction_mask": _opt_2d(bundle.prediction_mask, integer=True),
            "error_map": _opt_2d(bundle.error_map, integer=True),
            "overlay_map": overlay_2d,
            "overlay_label": bundle.overlay_label,
            "overlay_min": ov_min,
            "overlay_max": ov_max,
        }

    def save(self, directory: str | Path) -> Path:
        """Persist session metadata and compressed numeric case arrays cleanly to disk."""
        out_dir = Path(directory)
        out_dir.mkdir(parents=True, exist_ok=True)
        arrays_dir = out_dir / "cases"
        arrays_dir.mkdir(exist_ok=True)

        case_entries: list[dict[str, Any]] = []
        for cid in sorted(self.cases):
            b = self.cases[cid]
            arr_file = f"cases/{cid}.npz"
            npz_kwargs: dict[str, Any] = {"image": np.asarray(b.image.array, dtype=np.float32)}
            if b.reference_mask is not None:
                npz_kwargs["reference_mask"] = np.asarray(b.reference_mask.array, dtype=np.uint8)
            if b.prediction_mask is not None:
                npz_kwargs["prediction_mask"] = np.asarray(b.prediction_mask.array, dtype=np.uint8)
            if b.error_map is not None:
                npz_kwargs["error_map"] = np.asarray(b.error_map.array, dtype=np.uint8)
            if b.overlay_map is not None:
                npz_kwargs["overlay_map"] = np.asarray(b.overlay_map.array, dtype=np.float32)
            np.savez_compressed(out_dir / arr_file, **npz_kwargs)
            case_entries.append(
                {
                    **b.to_summary_dict(),
                    "affine": b.image.geometry.affine.tolist(),
                    "overlay_unit": b.overlay_map.intensity_unit
                    if b.overlay_map
                    else "attribution",
                    "array_file": arr_file,
                }
            )

        payload = {
            "schema": "pynumbra.studio_session",
            "schema_version": "1.0",
            "title": self.title,
            "cases": case_entries,
            "cohort": self.cohort_payload(),
            "model_spec": self.model_spec_payload(),
            "executed_graph": self.graph_payload(),
            "channel_diagnostics": self.channels_payload()["diagnostics"],
            "channel_ablation": self.channels_payload()["ablation"],
            "checkpoint_comparison": self.comparison_payload(),
            "manifests": self.manifests_payload(),
        }
        session_path = out_dir / "session.json"
        write_json_atomic(
            json.dumps(payload, sort_keys=True, indent=2, ensure_ascii=True, allow_nan=False)
            + "\n",
            session_path,
            overwrite=True,
        )
        return session_path

    @classmethod
    def load(cls, directory: str | Path) -> StudioSession:
        """Reload a persisted PyNumbra Studio bundle from ``directory``."""
        root = Path(directory)
        session_file = root / "session.json" if root.is_dir() else root
        base_dir = session_file.parent
        raw = json.loads(session_file.read_text(encoding="utf-8"))

        cases: dict[str, StudioCaseBundle] = {}
        for item in raw["cases"]:
            shape_list = [int(x) for x in item["shape"]]
            if len(shape_list) != 3:
                raise ContractViolationError(
                    f"Expected 3D shape in Studio session, got {shape_list}."
                )
            geom = SpatialGeometry(
                shape=(shape_list[0], shape_list[1], shape_list[2]),
                affine=np.asarray(item["affine"], dtype=np.float64),
                coordinate_system=item["coordinate_system"],
            )
            with np.load(base_dir / item["array_file"]) as npz:
                img = SpatialImage(
                    array=np.asarray(npz["image"], dtype=np.float32),
                    geometry=geom,
                    intensity_unit=item["intensity_unit"],
                )
                ref_m = (
                    SpatialImage(
                        array=np.asarray(npz["reference_mask"], dtype=np.bool_),
                        geometry=geom,
                        intensity_unit="mask",
                    )
                    if "reference_mask" in npz
                    else None
                )
                pred_m = (
                    SpatialImage(
                        array=np.asarray(npz["prediction_mask"], dtype=np.bool_),
                        geometry=geom,
                        intensity_unit="mask",
                    )
                    if "prediction_mask" in npz
                    else None
                )
                err_m = (
                    SpatialImage(
                        array=np.asarray(npz["error_map"], dtype=np.uint8),
                        geometry=geom,
                        intensity_unit="error_code",
                    )
                    if "error_map" in npz
                    else None
                )
                ov_m = (
                    SpatialImage(
                        array=np.asarray(npz["overlay_map"], dtype=np.float32),
                        geometry=geom,
                        intensity_unit=item.get("overlay_unit", "attribution"),
                    )
                    if "overlay_map" in npz
                    else None
                )
            cases[item["case_id"]] = StudioCaseBundle(
                case_id=item["case_id"],
                image=img,
                reference_mask=ref_m,
                prediction_mask=pred_m,
                error_map=err_m,
                overlay_map=ov_m,
                overlay_label=item.get("overlay_label", ""),
                subgroup=item.get("subgroup"),
                metrics=item.get("metrics", {}),
            )

        cached = {
            k: raw.get(k)
            for k in (
                "cohort",
                "model_spec",
                "executed_graph",
                "channel_diagnostics",
                "channel_ablation",
                "checkpoint_comparison",
                "manifests",
            )
            if raw.get(k) is not None
        }
        return cls(title=raw["title"], cases=cases, _cached_sections=cached)


def build_demo_session() -> StudioSession:
    """Construct a deterministic offline multi-case demo session for PyNumbra Studio."""
    rng = np.random.default_rng(2026)
    shape = (12, 32, 32)
    affine = np.diag([2.5, 1.5, 1.5, 1.0])
    geom = SpatialGeometry(shape=shape, affine=affine, coordinate_system="LPS")
    zz, yy, xx = np.meshgrid(
        np.arange(shape[0], dtype=np.float32),
        np.arange(shape[1], dtype=np.float32),
        np.arange(shape[2], dtype=np.float32),
        indexing="ij",
    )

    cases: dict[str, StudioCaseBundle] = {}
    cohort_recs: list[CaseMetricRecord] = []
    specs = [
        ("DEMO_01", "pat_01", "scanner_a", 0.0, 4.5, 0.0),
        ("DEMO_02", "pat_02", "scanner_a", 0.5, 4.5, 0.5),
        ("DEMO_03", "pat_03", "scanner_b", 1.8, 3.8, -1.0),
        ("DEMO_04", "pat_04", "scanner_b", 0.2, 4.2, 0.3),
    ]
    for cid, pid, subgroup, shift_x, rad, shift_z in specs:
        ct_arr = rng.normal(-20.0, 12.0, size=shape).astype(np.float32)
        gt_mask = ((zz - 6.0) ** 2 + (yy - 16.0) ** 2 + (xx - 16.0) ** 2) <= 4.5**2
        ct_arr[gt_mask] += 180.0
        pred_mask = (
            (zz - (6.0 + shift_z)) ** 2 + (yy - 16.0) ** 2 + (xx - (16.0 + shift_x)) ** 2
        ) <= rad**2
        ct_img = SpatialImage(array=ct_arr, geometry=geom, intensity_unit="HU")
        ref_img = SpatialImage(array=gt_mask, geometry=geom, intensity_unit="mask")
        pred_img = SpatialImage(array=pred_mask, geometry=geom, intensity_unit="mask")
        err_img = build_error_map(pred_img, ref_img)
        seg = evaluate_segmentation(pred_img, ref_img, structure_name="target")
        ov_arr = (ct_arr / 200.0).astype(np.float32)
        ov_img = SpatialImage(array=ov_arr, geometry=geom, intensity_unit="norm_score")
        metrics = {
            "dice": float(seg.dice or 0.0),
            "surface_dice": float(seg.surface_dice or 0.0),
            "hd95_mm": float(seg.hd95_mm or 0.0),
        }
        cases[cid] = StudioCaseBundle(
            case_id=cid,
            image=ct_img,
            reference_mask=ref_img,
            prediction_mask=pred_img,
            error_map=err_img,
            overlay_map=ov_img,
            overlay_label="Normalized Intensity",
            subgroup=subgroup,
            metrics=metrics,
        )
        cohort_recs.append(
            CaseMetricRecord(
                case_ref=CaseRef(case_id=cid, timepoint="tp0"),
                patient_id=pid,
                metrics=metrics,
                subgroup=subgroup,
            )
        )

    cohort = aggregate_cohort_metrics(cohort_recs, n_bootstrap=200, seed=42)
    sample_img = cases["DEMO_01"].image
    sample_gt = cases["DEMO_01"].reference_mask
    assert sample_gt is not None

    executed_graph: ExecutedGraph | None = None
    ch_diag: ChannelDiagnosticsReport | None = None
    ch_abl: ChannelAblationResult | None = None
    model_spec: ModelSpec
    findings: list[Finding] = []

    if importlib.util.find_spec("torch") is not None:
        torch = importlib.import_module("torch")
        nn = importlib.import_module("torch.nn")
        from pynumbra.models.pytorch import PyTorchModelAdapter

        nn_base: type[Any] = nn.Module

        class _DemoStudioNet(nn_base):
            def __init__(self, shift_bias: float = 0.0) -> None:
                super().__init__()  # pyright: ignore[reportUnknownMemberType]  # lazy torch.nn.Module base
                self.stem = nn.Conv3d(1, 4, kernel_size=3, padding=1)
                self.relu = nn.ReLU()
                self.head = nn.Conv3d(4, 2, kernel_size=1)
                self.unused_aux = nn.Conv3d(4, 4, kernel_size=1)
                with torch.no_grad():
                    self.stem.weight.fill_(0.02)
                    self.stem.bias.copy_(torch.tensor([0.2, 0.1, -50.0, 0.15 + shift_bias]))
                    self.head.weight.zero_()
                    self.head.weight[1, 0] = 0.4
                    self.head.weight[1, 3] = 0.2
                    self.head.bias.copy_(torch.tensor([0.0, -0.3]))

            def forward(self, x: Any) -> Any:
                h = self.relu(self.stem(x))
                return self.head(h)

        torch.manual_seed(0)
        adp_a = PyTorchModelAdapter(
            _DemoStudioNet(shift_bias=0.0),
            name="demo_segnet_ckpt_25",
            task=ModelTask.SEGMENTATION,
            output_name="seg",
            class_names=("bg", "target"),
            apply_softmax=True,
        )
        adp_b = PyTorchModelAdapter(
            _DemoStudioNet(shift_bias=0.25),
            name="demo_segnet_ckpt_05",
            task=ModelTask.SEGMENTATION,
            output_name="seg",
            class_names=("bg", "target"),
            apply_softmax=True,
        )
        model_spec = adp_a.spec
        executed_graph = trace_executed_graph(adp_a, sample_img)
        ch_diag = diagnose_layer_channels(adp_a, sample_img, layers=["relu", "head"])
        tgt = TargetSpec(
            output_name="seg",
            source="probabilities",
            class_index=1,
            reduction="mean",
            roi_mask=sample_gt.array,
            roi_source="ground_truth",
        )
        ch_abl = run_channel_ablation(
            adp_a, sample_img, "relu", tgt, matched_random_controls=2, seed=42
        )
        comparison = compare_model_adapters(
            adp_a, adp_b, sample_img, output_name="seg", target=tgt, layers=["relu", "head"]
        )
    else:
        base_a = CallableModelAdapter(
            lambda a: a > 60.0,
            name="demo_hu_thresh_60",
            task=ModelTask.SEGMENTATION,
            output_name="seg",
            output_kind="masks",
        )
        base_b = CallableModelAdapter(
            lambda a: a > 90.0,
            name="demo_hu_thresh_90",
            task=ModelTask.SEGMENTATION,
            output_name="seg",
            output_kind="masks",
        )
        model_spec = base_a.spec
        comparison = compare_model_adapters(base_a, base_b, sample_img, output_name="seg")
        findings.append(
            Finding(
                code="torch_optional_unavailable",
                severity="info",
                message="Install `pynumbra[torch]` to populate executed graph & channel panels.",
            )
        )

    manifest = build_run_manifest(
        run_id="studio_demo_01",
        workflow="studio.demo",
        status="completed",
        seed=42,
        model=model_spec.to_dict(),
        parameters={"n_cases": len(cases)},
        outputs={
            "mean_dice": cohort.overall["dice"].mean,
            "checkpoint_diff": comparison.prediction_max_abs_diff,
        },
        findings=tuple(findings),
    )
    return StudioSession(
        title="PyNumbra Studio — Synthetic RT Demo",
        cases=cases,
        cohort=cohort,
        model_spec=model_spec,
        executed_graph=executed_graph,
        channel_diagnostics=ch_diag,
        channel_ablation=ch_abl,
        checkpoint_comparison=comparison,
        manifests=(manifest,),
    )
