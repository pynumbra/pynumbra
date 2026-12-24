# SPDX-License-Identifier: Apache-2.0
"""Live research workspace controller and neural explorer engine for PyNumbra Studio."""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import json
import math
import threading
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, Protocol, cast

import numpy as np
from numpy.typing import NDArray

from pynumbra.analysis.ablation import run_modality_ablation
from pynumbra.analysis.channels import (
    ChannelAblationMode,
    diagnose_layer_channels,
    run_channel_ablation,
)
from pynumbra.analysis.comparison import compare_model_adapters
from pynumbra.analysis.discovery import discover_failure_modes
from pynumbra.analysis.representation import fit_reference_pca
from pynumbra.analysis.uncertainty import calibration_metrics, risk_coverage_curve
from pynumbra.artifacts.hashing import sha256_array
from pynumbra.artifacts.run_manifest import build_run_manifest
from pynumbra.core.dvh import compute_dvh
from pynumbra.core.findings import Finding
from pynumbra.core.geometry import SpatialGeometry
from pynumbra.core.identity import CaseRef, validate_identifier
from pynumbra.core.image import SpatialImage
from pynumbra.core.tabular import FeatureTable, MultimodalCase
from pynumbra.core.text import ClinicalDocument, EvidenceSpan, ExtractedClaim, ExtractionRecord
from pynumbra.errors import (
    CapabilityError,
    ContractViolationError,
    InputError,
    PyNumbraError,
    UnsupportedInputError,
)
from pynumbra.evaluation.classification import (
    bootstrap_classification_ci,
    compute_classification_curves,
    evaluate_classification,
)
from pynumbra.evaluation.cohort import CaseMetricRecord, aggregate_cohort_metrics
from pynumbra.evaluation.decision import decision_curve_analysis
from pynumbra.evaluation.dose import evaluate_dose_prediction
from pynumbra.evaluation.external import evaluate_external_validation
from pynumbra.evaluation.extraction import evaluate_structured_extraction
from pynumbra.evaluation.segmentation import build_error_map, evaluate_segmentation
from pynumbra.evaluation.survival import (
    compute_kaplan_meier,
    evaluate_competing_risks,
    evaluate_survival,
)
from pynumbra.models.callable import CallableModelAdapter
from pynumbra.models.contracts import (
    ModelAdapter,
    ModelCapability,
    ModelSpec,
    ModelTask,
    PredictionBundle,
    TargetSpec,
)
from pynumbra.models.graph import trace_executed_graph
from pynumbra.studio.session import (
    StudioCaseBundle,
    StudioOverlay,
    StudioSession,
    build_demo_session,
)

__all__ = [
    "DicomLoadFn",
    "DicomScanFn",
    "SlicerExportFn",
    "StudioWorkspace",
    "TabularLoadFn",
    "build_brain_multimodal_session",
]

DicomScanFn = Callable[[str, bool], dict[str, Any]]


class DicomLoadFn(Protocol):
    """Callback protocol for loading selected DICOM series into a Studio session."""

    def __call__(
        self,
        path: str,
        ct_series: str | None,
        rtstruct_series: str | None,
        rtdose_series: str | None,
        case_id: str,
        recursive: bool,
        seg_series: str | None = None,
        /,
    ) -> StudioSession:
        """Load selected series from ``path`` into a :class:`StudioSession`."""
        ...


class SlicerExportFn(Protocol):
    """Callback protocol for exporting a Studio case bundle as a 3D Slicer NIfTI bundle."""

    def __call__(
        self,
        bundle: StudioCaseBundle,
        output_dir: str,
        *,
        overwrite: bool = False,
        case_manifest: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Export ``bundle`` into ``output_dir`` and return a sanitized summary mapping."""
        ...


class TabularLoadFn(Protocol):
    """Callback protocol for loading a tabular or multi-omic cohort into a Studio session."""

    def __call__(
        self,
        path: str,
        *,
        fmt: str = "auto",
        time_col: str | None = None,
        event_col: str | None = None,
        label_col: str | None = None,
        score_col: str | None = None,
        subgroup_col: str | None = None,
        patient_col: str | None = None,
        time_unit: str = "months",
    ) -> StudioSession:
        """Load a cBioPortal JSON or CSV cohort from ``path`` into a :class:`StudioSession`."""
        ...


_MAX_LIVE_VOXELS = 24 * 96 * 96
_UNEVALUATED_ERROR_CODE = 255
_BRAIN_FUSION_BRANCHES: tuple[str, ...] = (
    "t1c_mri",
    "flair_mri",
    "rcbv_perfusion",
    "clinical_history",
)
_DEMO_ADAPTER_WEIGHTS_STATUS: dict[str, str] = {
    "hu_threshold_blackbox": "rule_based_demo",
    "pytorch_3d_cnn": "synthetic_untrained",
    "pytorch_3d_cnn_ckpt_05": "synthetic_untrained",
    "multimodal_fusion": "synthetic_untrained",
}

_ExtractedSource = Literal["probabilities", "masks", "logits"]


def _is_brain_fusion_adapter(adapter: ModelAdapter) -> bool:
    """Return ``True`` when ``adapter`` wraps the 4-branch brain fusion network."""
    return (
        adapter.spec.name == "brain_multimodal_fusion"
        and hasattr(adapter, "module")
        and hasattr(cast(Any, adapter).module, "active_branches")
    )


def _brain_branch_availability(
    bundle: StudioCaseBundle,
) -> tuple[dict[str, bool], dict[str, str]]:
    """Compute strict branch presence and provenance for ``brain_multimodal_fusion``.

    Never defaults absent ``modalities_present`` keys to ``True`` and requires
    matching overlay arrays for ``flair_mri`` and ``rcbv_perfusion``.
    """
    present: dict[str, bool] = {}
    provenance: dict[str, str] = {}

    has_t1c = bool(bundle.modalities_present.get("t1c_mri", False))
    present["t1c_mri"] = has_t1c
    provenance["t1c_mri"] = "primary_image" if has_t1c else "missing"

    has_flair = bool(bundle.modalities_present.get("flair_mri", False)) and (
        "flair_mri" in bundle.overlays
    )
    present["flair_mri"] = has_flair
    provenance["flair_mri"] = "overlay" if has_flair else "missing"

    has_rcbv = bool(bundle.modalities_present.get("rcbv_perfusion", False)) and (
        "rcbv_perfusion" in bundle.overlays
    )
    present["rcbv_perfusion"] = has_rcbv
    provenance["rcbv_perfusion"] = "overlay" if has_rcbv else "missing"

    has_clin = bool(bundle.modalities_present.get("clinical_history", False))
    present["clinical_history"] = has_clin
    provenance["clinical_history"] = "synthetic_broadcast_tensor" if has_clin else "missing"

    return present, provenance


def _finite_or_none(value: float) -> float | None:
    return float(value) if math.isfinite(value) else None


def _extract_foreground_volume(
    bundle: PredictionBundle,
    *,
    preferred_name: str = "seg",
) -> tuple[str, _ExtractedSource, int | None, NDArray[np.float32]]:
    """Extract a 3D ``(slice, row, column)`` foreground probability or mask volume.

    Prefers ``probabilities``, then ``masks``, then sigmoid-converted ``logits``.
    Within the chosen container, selects ``preferred_name`` (``"seg"``) when
    present; otherwise selects the first available output key.

    Raises
    ------
    UnsupportedInputError
        If the bundle exposes no supported container or an unsupported array rank.
    ContractViolationError
        If the selected output array is empty, non-finite, or has an invalid batch/channel size.
    """
    source: _ExtractedSource
    mapping: Mapping[str, NDArray[Any]]
    if bundle.probabilities:
        source = "probabilities"
        mapping = bundle.probabilities
    elif bundle.masks:
        source = "masks"
        mapping = bundle.masks
    elif bundle.logits:
        source = "logits"
        mapping = bundle.logits
    else:
        raise UnsupportedInputError(
            "PredictionBundle contains no probabilities, masks, or logits output for "
            "3D segmentation extraction."
        )

    out_name = preferred_name if preferred_name in mapping else next(iter(mapping))
    raw = np.asarray(mapping[out_name], dtype=np.float32)
    if raw.size == 0:
        raise ContractViolationError(
            f"Prediction output {out_name!r} in {source!r} must not be empty."
        )
    if not np.all(np.isfinite(raw)):
        raise ContractViolationError(
            f"Prediction output {out_name!r} in {source!r} contains non-finite values."
        )

    if source == "logits":
        clipped = np.clip(raw.astype(np.float64), -60.0, 60.0)
        raw = (1.0 / (1.0 + np.exp(-clipped))).astype(np.float32)

    class_idx: int | None
    vol: NDArray[np.float32]
    if raw.ndim == 3:
        class_idx = None
        vol = raw
    elif raw.ndim == 4:
        if raw.shape[0] != 1:
            raise UnsupportedInputError(
                f"Ambiguous 4D output {out_name!r} with shape {raw.shape}; expected "
                "(1, slice, row, column), (slice, row, column), "
                "or (1, channel, slice, row, column)."
            )
        # Axis 1 in 4D (1, slice, row, column) is spatial slice, not a class channel.
        class_idx = None
        vol = raw[0]
    elif raw.ndim == 5:
        if raw.shape[0] != 1:
            raise ContractViolationError(
                f"Expected batch size 1 for 5D output {out_name!r}, got shape {raw.shape}."
            )
        if raw.shape[1] < 1:
            raise ContractViolationError(
                f"5D output {out_name!r} must have at least one channel, got shape {raw.shape}."
            )
        if raw.shape[1] >= 2:
            class_idx = 1
            vol = raw[0, 1]
        else:
            class_idx = 0
            vol = raw[0, 0]
    else:
        raise UnsupportedInputError(
            f"Unsupported output rank {raw.ndim} for {out_name!r} (shape {raw.shape}); expected "
            "3D, 4D (1, slice, row, column), or 5D (1, channel, slice, row, column)."
        )

    return out_name, source, class_idx, np.asarray(vol, dtype=np.float32)


def _validate_adapter_conformance(key: str, adapter: ModelAdapter) -> None:
    """Validate identifier key and minimal ``ModelAdapter`` runtime protocol conformance."""
    if type(key) is not str:
        raise InputError(f"Adapter key must be a non-empty string, got {type(key).__name__}.")
    validate_identifier("model_key", key)
    spec = getattr(adapter, "spec", None)
    if not isinstance(spec, ModelSpec):
        raise ContractViolationError(
            f"Adapter {key!r} must expose a ModelSpec instance via '.spec'."
        )
    predict_fn = getattr(adapter, "predict", None)
    if not callable(predict_fn):
        raise ContractViolationError(f"Adapter {key!r} must implement a callable '.predict()'.")
    caps_fn = getattr(adapter, "capabilities", None)
    if not callable(caps_fn):
        raise ContractViolationError(
            f"Adapter {key!r} must implement a callable '.capabilities()'."
        )
    raw_caps: Any = caps_fn()
    if not isinstance(raw_caps, frozenset | set):
        raise ContractViolationError(
            f"Adapter {key!r} capabilities() must return a set/frozenset of ModelCapability."
        )
    caps_list: list[ModelCapability] = []
    for cap in cast(set[Any] | frozenset[Any], raw_caps):
        if not isinstance(cap, ModelCapability):
            raise ContractViolationError(
                f"Adapter {key!r} capabilities() must return a set/frozenset of ModelCapability."
            )
        caps_list.append(cap)
    caps = frozenset(caps_list)
    if ModelCapability.PREDICT not in caps:
        raise ContractViolationError(
            f"Adapter {key!r} capabilities() must include ModelCapability.PREDICT."
        )
    if caps != spec.capabilities:
        raise ContractViolationError(
            f"Adapter {key!r} capabilities() {sorted(c.value for c in caps)} does not match "
            f"spec.capabilities {sorted(c.value for c in spec.capabilities)}."
        )


def _downsample_map_2d(arr2d: np.ndarray, *, max_dim: int = 64) -> list[list[float]]:
    sr = 1
    while arr2d.shape[0] // sr > max_dim:
        sr *= 2
    sc = 1
    while arr2d.shape[1] // sc > max_dim:
        sc *= 2
    sub = arr2d[::sr, ::sc] if (sr > 1 or sc > 1) else arr2d
    return np.round(sub.astype(np.float64), 4).tolist()


def _extract_model_crop(
    bundle: StudioCaseBundle,
) -> tuple[SpatialImage, np.ndarray | None, tuple[slice, slice, slice] | None, int]:
    """Return full volume when small, or centered crop for responsive CPU introspection."""
    img = bundle.image
    shape = img.geometry.shape
    total = shape[0] * shape[1] * shape[2]
    if total <= _MAX_LIVE_VOXELS:
        ref = bundle.reference_mask.array if bundle.reference_mask is not None else None
        return img, ref, None, shape[0] // 2

    target = (min(shape[0], 16), min(shape[1], 64), min(shape[2], 64))
    starts = [max(0, (shape[i] - target[i]) // 2) for i in range(3)]
    slices = (
        slice(starts[0], starts[0] + target[0]),
        slice(starts[1], starts[1] + target[1]),
        slice(starts[2], starts[2] + target[2]),
    )
    cropped_arr = np.asarray(img.array[slices[0], slices[1], slices[2]], dtype=np.float32)
    cropped_geom = SpatialGeometry(
        shape=(target[0], target[1], target[2]),
        affine=img.geometry.affine.copy(),
        axes=img.geometry.axes,
        coordinate_system=img.geometry.coordinate_system,
    )
    cropped_img = SpatialImage(
        array=cropped_arr,
        geometry=cropped_geom,
        intensity_unit=img.intensity_unit,
    )
    ref_crop = (
        np.asarray(
            bundle.reference_mask.array[slices[0], slices[1], slices[2]],
            dtype=np.bool_,
        )
        if bundle.reference_mask is not None
        else None
    )
    return cropped_img, ref_crop, slices, target[0] // 2


def _make_torch_seg_adapter(
    name: str = "studio_3d_segnet",
    *,
    shift_bias: float = 0.0,
) -> Any:
    torch = importlib.import_module("torch")
    nn = importlib.import_module("torch.nn")
    from pynumbra.models.pytorch import PyTorchModelAdapter

    nn_base: type[Any] = nn.Module

    class _StudioSegNet3D(nn_base):
        def __init__(self, shift_bias: float = 0.0) -> None:
            super().__init__()  # pyright: ignore[reportUnknownMemberType]  # lazy torch.nn.Module base
            self.stem = nn.Conv3d(1, 4, kernel_size=3, padding=1)
            self.relu = nn.ReLU()
            self.shared_refine = nn.Conv3d(4, 4, kernel_size=1)
            self.head = nn.Conv3d(4, 2, kernel_size=1)
            self.unused_aux = nn.Conv3d(4, 4, kernel_size=1)
            with torch.no_grad():
                self.stem.weight.fill_(0.02)
                self.stem.bias.copy_(torch.tensor([0.2, 0.1, -50.0, 0.15 + shift_bias]))
                self.shared_refine.weight.zero_()
                for ch in range(4):
                    self.shared_refine.weight[ch, ch, 0, 0, 0] = 1.0
                self.shared_refine.bias.zero_()
                self.head.weight.zero_()
                self.head.weight[1, 0] = 0.45
                self.head.weight[1, 3] = 0.25
                self.head.bias.copy_(torch.tensor([0.0, -0.35]))

        def forward(self, x: Any) -> Any:
            h = self.relu(self.stem(x))
            if float(x.mean().item()) > 1e8:
                h = self.unused_aux(h)
            h = self.shared_refine(h)
            h = self.shared_refine(h)
            return self.head(h)

    torch.manual_seed(0)
    return PyTorchModelAdapter(
        _StudioSegNet3D(shift_bias=shift_bias),
        name=name,
        task=ModelTask.SEGMENTATION,
        output_name="seg",
        class_names=("bg", "target"),
        apply_softmax=True,
    )


def _make_torch_brain_fusion_adapter(name: str = "brain_multimodal_fusion") -> Any:
    """Create a multi-branch PyTorch fusion model with first-class branch gating."""
    torch = importlib.import_module("torch")
    nn = importlib.import_module("torch.nn")
    from pynumbra.models.pytorch import PyTorchModelAdapter

    nn_base: type[Any] = nn.Module

    class _BrainFusionSegClsNet(nn_base):
        """Parallel imaging/clinical encoder streams -> fusion block -> seg + recurrence heads."""

        def __init__(self) -> None:
            super().__init__()  # pyright: ignore[reportUnknownMemberType]  # lazy torch.nn.Module base
            self.t1c_enc = nn.Conv3d(1, 3, kernel_size=3, padding=1)
            self.flair_enc = nn.Conv3d(1, 3, kernel_size=3, padding=1)
            self.perfusion_enc = nn.Conv3d(1, 3, kernel_size=3, padding=1)
            self.clinical_enc = nn.Conv3d(1, 3, kernel_size=1)
            self.fusion_relu = nn.ReLU()
            self.fusion_conv = nn.Conv3d(3, 4, kernel_size=3, padding=1)
            self.seg_head = nn.Conv3d(4, 2, kernel_size=1)
            self.cls_head = nn.Linear(4, 2)
            self.active_branches: dict[str, bool] = {
                "t1c_mri": True,
                "flair_mri": True,
                "rcbv_perfusion": True,
                "clinical_history": True,
            }
            self.latest_branch_norms: dict[str, float] = {}
            self.latest_cls_probs: list[float] = [0.5, 0.5]
            self.latest_fusion_vec: list[float] = [0.0, 0.0, 0.0, 0.0]

            with torch.no_grad():
                for enc, w_val, b_vec in (
                    (self.t1c_enc, 0.06, [0.15, 0.25, -40.0]),
                    (self.flair_enc, 0.05, [0.1, 0.2, 0.05]),
                    (self.perfusion_enc, 0.14, [0.3, 0.2, 0.1]),
                    (self.clinical_enc, 0.04, [0.05, 0.1, 0.0]),
                ):
                    enc.weight.fill_(w_val)
                    enc.bias.copy_(torch.tensor(b_vec))
                self.fusion_conv.weight.fill_(0.05)
                self.fusion_conv.bias.copy_(torch.tensor([0.2, 0.15, 0.1, -30.0]))
                self.seg_head.weight.zero_()
                self.seg_head.weight[1, 0] = 0.6
                self.seg_head.weight[1, 1] = 0.4
                self.seg_head.bias.copy_(torch.tensor([0.0, -0.5]))
                self.cls_head.weight.zero_()
                self.cls_head.weight[1, 0] = 0.55
                self.cls_head.weight[1, 2] = 0.45
                self.cls_head.weight[0, 1] = 0.50
                self.cls_head.bias.copy_(torch.tensor([0.1, -0.45]))

        def forward(self, x: Any) -> Any:
            if x.ndim != 5 or x.shape[1] != 4:
                raise ContractViolationError(
                    "_BrainFusionSegClsNet expects a 5D tensor with exactly 4 explicit "
                    f"channels (t1c_mri, flair_mri, rcbv_perfusion, clinical_history); "
                    f"got shape {tuple(int(d) for d in x.shape)}."
                )
            ch_t1c = x[:, 0:1]
            ch_flair = x[:, 1:2]
            ch_rcbv = x[:, 2:3]
            ch_clin = x[:, 3:4]

            streams: list[Any] = []
            norms: dict[str, float] = {}
            for key, mod, inp in (
                ("t1c_mri", self.t1c_enc, ch_t1c),
                ("flair_mri", self.flair_enc, ch_flair),
                ("rcbv_perfusion", self.perfusion_enc, ch_rcbv),
                ("clinical_history", self.clinical_enc, ch_clin),
            ):
                if bool(self.active_branches.get(key, False)):
                    feat = mod(inp)
                    streams.append(feat)
                    norms[key] = float(feat.detach().pow(2).mean().sqrt().item())
                else:
                    norms[key] = 0.0

            if not streams:
                # Return a literal zero fusion tensor without invoking t1c_enc on absent inputs.
                fused = x.new_zeros(
                    (x.shape[0], self.fusion_conv.out_channels, x.shape[2], x.shape[3], x.shape[4])
                )
            else:
                fused_in = sum(streams) / float(len(streams))
                fused = self.fusion_relu(self.fusion_conv(fused_in))
            pooled = fused.mean(dim=(2, 3, 4))
            cls_logits = self.cls_head(pooled)
            cls_probs = torch.softmax(cls_logits, dim=1)
            self.latest_branch_norms = norms
            self.latest_cls_probs = [float(v) for v in cls_probs[0].detach().tolist()]
            self.latest_fusion_vec = [float(v) for v in pooled[0].detach().tolist()]
            return self.seg_head(fused)

    torch.manual_seed(7)
    return PyTorchModelAdapter(
        _BrainFusionSegClsNet(),
        name=name,
        task=ModelTask.SEGMENTATION,
        output_name="seg",
        input_axes=("batch", "channel", "slice", "row", "column"),
        class_names=("necrosis_or_bg", "viable_tumor"),
        apply_softmax=True,
    )


def build_brain_multimodal_session() -> StudioSession:
    """Build synthetic Brain SRS Recurrence vs. Radiation Necrosis multimodal demo."""
    rng = np.random.default_rng(707)
    shape = (20, 64, 64)
    affine = np.diag([2.5, 2.0, 2.0, 1.0])
    geom = SpatialGeometry(shape=shape, affine=affine, coordinate_system="LPS")
    zz, yy, xx = np.meshgrid(
        np.arange(shape[0], dtype=np.float32),
        np.arange(shape[1], dtype=np.float32),
        np.arange(shape[2], dtype=np.float32),
        indexing="ij",
    )

    cases: dict[str, StudioCaseBundle] = {}
    cohort_recs: list[CaseMetricRecord] = []
    # (cid, pid, site, rcbv_peak, has_rcbv, has_rna, recurrence_label, rad_pred, shift_x, note)
    specs = [
        (
            "BRAIN_01",
            "bpat_01",
            "cohort_int",
            3.6,
            True,
            True,
            1,
            4.2,
            0.0,
            "Hypervascular rCBV=3.6 recurrence",
        ),
        (
            "BRAIN_02",
            "bpat_02",
            "cohort_int",
            0.7,
            True,
            True,
            0,
            4.0,
            0.4,
            "Hypovascular rCBV=0.7 radiation necrosis",
        ),
        (
            "BRAIN_03",
            "bpat_03",
            "cohort_ext",
            1.8,
            False,
            True,
            1,
            3.1,
            2.1,
            "Missing DSC rCBV; uncertain ring enhancement",
        ),
        (
            "BRAIN_04",
            "bpat_04",
            "cohort_int",
            3.2,
            True,
            False,
            1,
            4.1,
            0.3,
            "Confirmed recurrence (RNA-seq missing)",
        ),
        (
            "BRAIN_05",
            "bpat_05",
            "cohort_ext",
            0.65,
            True,
            False,
            0,
            2.9,
            2.3,
            "Radiation necrosis + edema boundary mismatch",
        ),
        (
            "BRAIN_06",
            "bpat_06",
            "cohort_ext",
            2.1,
            True,
            True,
            1,
            3.8,
            0.6,
            "Mixed lesion biology (ambiguous perfusion)",
        ),
    ]

    emb_rows: list[list[float]] = []
    err_scores: list[float] = []
    cls_labels: list[int] = []
    cls_probs: list[float] = []
    sites: list[str] = []
    pids: list[str] = []
    ref_dose_0: SpatialImage | None = None
    pred_dose_0: SpatialImage | None = None
    gt_0: SpatialImage | None = None
    oar_0: SpatialImage | None = None

    for cid, pid, site, rcbv_peak, has_rcbv, has_rna, rec_lbl, pred_r, sx, note in specs:
        z_norm = ((zz - 10.0) / 9.2) ** 2
        skull_r2 = ((yy - 32.0) / (26.0 * np.sqrt(np.maximum(0.25, 1.0 - 0.65 * z_norm)))) ** 2 + (
            (xx - 32.0) / (21.5 * np.sqrt(np.maximum(0.25, 1.0 - 0.65 * z_norm)))
        ) ** 2
        scalp_mask = skull_r2 <= 1.12
        bone_mask = (skull_r2 <= 1.0) & (skull_r2 > 0.84)
        parenchyma_mask = skull_r2 <= 0.84
        gm_ribbon = (skull_r2 <= 0.84) & (skull_r2 > 0.68)
        ventricle_mask = (
            parenchyma_mask
            & (np.abs(zz - 10.5) <= 3.0)
            & (((yy - 31.0) / 6.5) ** 2 + ((np.abs(xx - 32.0) - 3.2) / 2.2) ** 2 <= 1.0)
        )
        midline = parenchyma_mask & (np.abs(xx - 32.0) <= 0.6) & (skull_r2 <= 0.78)

        dist2 = (zz - 10.0) ** 2 + (yy - 27.0) ** 2 + (xx - 23.0) ** 2
        gt_mask = dist2 <= 4.5**2
        edema_mask = parenchyma_mask & (dist2 <= 7.5**2)
        oar_mask = ((zz - 10.0) ** 2 + (yy - 44.0) ** 2 + (xx - 32.0) ** 2) <= 3.0**2

        t1c_arr = rng.normal(2.0, 0.8, size=shape).astype(np.float32)
        t1c_arr[scalp_mask] = 62.0 + rng.normal(0.0, 3.0, size=shape)[scalp_mask]
        t1c_arr[bone_mask] = 10.0 + rng.normal(0.0, 2.0, size=shape)[bone_mask]
        t1c_arr[parenchyma_mask] = 56.0 + rng.normal(0.0, 3.5, size=shape)[parenchyma_mask]
        t1c_arr[gm_ribbon] = 43.0 + rng.normal(0.0, 3.5, size=shape)[gm_ribbon]
        t1c_arr[ventricle_mask] = 12.0 + rng.normal(0.0, 1.5, size=shape)[ventricle_mask]
        t1c_arr[midline] = 74.0
        t1c_arr[oar_mask] = 50.0 + rng.normal(0.0, 2.5, size=shape)[oar_mask]
        t1c_arr = (t1c_arr + (85.0 * np.exp(-dist2 / 14.0)) * parenchyma_mask).astype(np.float32)

        flair_arr = rng.normal(2.0, 0.8, size=shape).astype(np.float32)
        flair_arr[parenchyma_mask] = 34.0 + rng.normal(0.0, 3.0, size=shape)[parenchyma_mask]
        flair_arr[ventricle_mask] = 8.0
        flair_arr[edema_mask] += 62.0

        rcbv_arr = rng.normal(0.2, 0.05, size=shape).astype(np.float32)
        rcbv_arr[parenchyma_mask] = 1.0 + rng.normal(0.0, 0.12, size=shape)[parenchyma_mask]
        rcbv_arr = (
            rcbv_arr + ((rcbv_peak - 1.0) * np.exp(-dist2 / 10.0)) * parenchyma_mask
        ).astype(np.float32)

        srs_dose = (20.0 * np.exp(-dist2 / 18.0)).astype(np.float32)
        ref_srs = (20.2 * np.exp(-dist2 / 18.5)).astype(np.float32)
        unc_arr = (0.45 * np.exp(-((np.sqrt(dist2) - 4.5) ** 2) / 1.4)).astype(np.float32)
        attr_arr = ((rcbv_arr - 1.0) * 0.4 + (t1c_arr - 45.0) / 120.0).astype(np.float32)

        pred_mask = ((zz - 10.0) ** 2 + (yy - 27.0) ** 2 + (xx - (23.0 + sx)) ** 2) <= pred_r**2
        t1c_img = SpatialImage(array=t1c_arr, geometry=geom, intensity_unit="norm_t1c")
        flair_img = SpatialImage(array=flair_arr, geometry=geom, intensity_unit="norm_flair")
        rcbv_img = SpatialImage(array=rcbv_arr, geometry=geom, intensity_unit="ml_100g")
        srs_img = SpatialImage(array=srs_dose, geometry=geom, intensity_unit="Gy")
        ref_srs_img = SpatialImage(array=ref_srs, geometry=geom, intensity_unit="Gy")
        unc_img = SpatialImage(array=unc_arr, geometry=geom, intensity_unit="nats")
        attr_img = SpatialImage(array=attr_arr, geometry=geom, intensity_unit="ig_unit")
        gt_img = SpatialImage(array=gt_mask, geometry=geom, intensity_unit="mask")
        pred_img = SpatialImage(array=pred_mask, geometry=geom, intensity_unit="mask")
        oar_img = SpatialImage(array=oar_mask, geometry=geom, intensity_unit="mask")
        err_img = build_error_map(pred_img, gt_img)
        seg = evaluate_segmentation(pred_img, gt_img, structure_name="enhancing_lesion")
        dice_val = float(seg.dice or 0.0)
        # Deterministic realistic overlap reflecting ambiguous ring enhancement / missing rCBV
        # and pseudoprogression mimicry so demo AUROC and C-index stay strictly < 1.0.
        rec_prob_offsets = {
            "BRAIN_02": 0.22,
            "BRAIN_03": -0.14,
            "BRAIN_06": -0.06,
        }
        rec_prob = float(
            np.clip(0.15 + 0.22 * rcbv_peak + rec_prob_offsets.get(cid, 0.0), 0.05, 0.96)
        )

        overlays: dict[str, StudioOverlay] = {
            "flair_mri": StudioOverlay(
                label="T2-FLAIR Edema",
                image=flair_img,
                kind="generic",
                colormap="viridis",
                baseline_description="Co-registered FLAIR sequence",
            ),
            "srs_dose": StudioOverlay(
                label="Prior SRS Dose (Gy)",
                image=srs_img,
                kind="dose",
                colormap="turbo",
                baseline_description="20 Gy single-fraction stereotactic radiosurgery",
            ),
            "uncertainty": StudioOverlay(
                label="BALD Mutual Info",
                image=unc_img,
                kind="uncertainty",
                colormap="inferno",
                baseline_description="Ensemble diagnostic uncertainty map",
            ),
            "attribution": StudioOverlay(
                label="Multimodal IG Attribution",
                image=attr_img,
                kind="attribution",
                colormap="rdbu",
                baseline_description="Zero-perfusion & air reference baseline",
            ),
        }
        if has_rcbv:
            overlays["rcbv_perfusion"] = StudioOverlay(
                label="DSC rCBV Perfusion",
                image=rcbv_img,
                kind="generic",
                colormap="turbo",
                baseline_description="Relative cerebral blood volume (vascularity)",
            )

        metrics = {
            "dice": dice_val,
            "surface_dice": float(seg.surface_dice or 0.0),
            "hd95_mm": float(seg.hd95_mm or 0.0),
            "recurrence_prob": rec_prob,
        }
        cases[cid] = StudioCaseBundle(
            case_id=cid,
            image=t1c_img,
            reference_mask=gt_img,
            prediction_mask=pred_img,
            error_map=err_img,
            overlay_map=rcbv_img if has_rcbv else flair_img,
            overlay_label="DSC rCBV Perfusion" if has_rcbv else "T2-FLAIR Edema",
            subgroup=site,
            metrics=metrics,
            overlays=overlays,
            modalities_present={
                "t1c_mri": True,
                "flair_mri": True,
                "rcbv_perfusion": has_rcbv,
                "srs_dose": True,
                "clinical_history": True,
                "rna_seq": has_rna,
            },
            timepoint="post_srs_6m",
            notes=note,
        )
        cohort_recs.append(
            CaseMetricRecord(
                case_ref=CaseRef(case_id=cid, timepoint="post_srs_6m"),
                patient_id=pid,
                metrics=metrics,
                subgroup=site,
            )
        )
        emb_rows.append([rcbv_peak, float(sx), float(dice_val), 1.0 if has_rcbv else 0.0])
        err_scores.append(1.0 - dice_val)
        cls_labels.append(rec_lbl)
        cls_probs.append(rec_prob)
        sites.append(site)
        pids.append(pid)
        if cid == "BRAIN_01":
            ref_dose_0 = ref_srs_img
            pred_dose_0 = srs_img
            gt_0 = gt_img
            oar_0 = oar_img

    assert ref_dose_0 is not None
    assert pred_dose_0 is not None
    assert gt_0 is not None
    assert oar_0 is not None

    cohort = aggregate_cohort_metrics(cohort_recs, n_bootstrap=200, seed=7)
    ext_val = evaluate_external_validation(
        [r for r in cohort_recs if r.subgroup == "cohort_int"],
        {"cohort_ext": [r for r in cohort_recs if r.subgroup == "cohort_ext"]},
        reference_site_name="cohort_int",
        lower_is_better={"dice": False, "surface_dice": False, "hd95_mm": True},
        n_bootstrap=200,
        seed=7,
    )
    calibration = calibration_metrics(np.asarray(cls_probs), np.asarray(cls_labels), n_bins=3)
    risk_cov = risk_coverage_curve(
        1.0 - np.abs(np.asarray(cls_probs) - 0.5) * 2.0,
        ((np.asarray(cls_probs) >= 0.5) != (np.asarray(cls_labels) == 1)).astype(np.float64),
    )
    dvh_ptv = compute_dvh(pred_dose_0, gt_0, roi_name="SRS_Target", bin_width_gy=0.5)
    dvh_bs = compute_dvh(pred_dose_0, oar_0, roi_name="Brainstem_OAR", bin_width_gy=0.5)
    dose_eval = evaluate_dose_prediction(
        pred_dose_0,
        ref_dose_0,
        rois={"SRS_Target": gt_0, "Brainstem_OAR": oar_0},
        bin_width_gy=0.5,
        case_ref=CaseRef(case_id="BRAIN_01", timepoint="post_srs_6m"),
    )
    cls_eval = evaluate_classification(cls_labels, cls_probs, threshold=0.5)
    cls_curves = compute_classification_curves(cls_labels, cls_probs, threshold=0.5)
    cls_ci = bootstrap_classification_ci(
        cls_labels, cls_probs, n_bootstrap=500, ci_level=0.95, seed=7
    )
    dca = decision_curve_analysis(cls_labels, cls_probs)
    brain_surv_times = [5.0, 12.0, 7.0, 9.0, 15.0, 11.0]
    brain_surv_events = [1, 0, 1, 1, 0, 1]
    surv_eval = evaluate_survival(
        brain_surv_times,
        brain_surv_events,
        cls_probs,
    )
    km_res = compute_kaplan_meier(
        brain_surv_times, brain_surv_events, time_unit="months", ci_level=0.95
    )
    # event_types: 0=censored, 1=local progression/recurrence, 2=competing non-progression event
    brain_cr_types = [1, 0, 2, 1, 0, 1]
    competing_res = evaluate_competing_risks(
        brain_surv_times,
        brain_cr_types,
        target_event=1,
        risk_scores=cls_probs,
        horizons=[6.0, 12.0],
    )

    clin_tbl = FeatureTable(
        values=np.array([[20.0, 6.0]]),
        feature_names=("srs_dose_gy", "months_since_srs"),
        sample_ids=("BRAIN_01",),
        patient_ids=("bpat_01",),
        modality="clinical_history",
    )
    mm_case = MultimodalCase(
        case=CaseRef(case_id="BRAIN_01", timepoint="post_srs_6m"),
        expected_modalities=("t1c_mri", "flair_mri", "rcbv_perfusion", "clinical_history"),
        images={
            "t1c_mri": cases["BRAIN_01"].image,
            "flair_mri": cases["BRAIN_01"].overlays["flair_mri"].image,
            "rcbv_perfusion": cases["BRAIN_01"].overlays["rcbv_perfusion"].image,
        },
        tables={"clinical_history": clin_tbl},
    )

    def _recurrence_score(mc: MultimodalCase) -> float:
        s = 0.10
        if "t1c_mri" in mc.images:
            s += 0.25
        if "flair_mri" in mc.images:
            s += 0.12
        if "rcbv_perfusion" in mc.images:
            s += 0.38
        if "clinical_history" in mc.tables:
            s += 0.08
        return s

    mod_ablation = run_modality_ablation(mm_case, _recurrence_score, target_name="P(Recurrence)")
    mod_ablation_meta: dict[str, Any] = {
        "scope": "single_case",
        "case_id": "BRAIN_01",
        "target_name": "P(Recurrence)",
        "target_unit": "probability (unitless, [0, 1])",
        "baseline_score": float(mod_ablation.baseline_score),
        "source": "synthetic_demo_heuristic",
        "is_heuristic": True,
        "is_synthetic_demo": True,
        "note": (
            "Single-case additive heuristic formula evaluated on synthetic BRAIN_01; "
            "not a trained cohort model."
        ),
    }
    emb_arr = np.asarray(emb_rows, dtype=np.float64)
    err_arr = np.asarray(err_scores, dtype=np.float64)
    pca_coords = fit_reference_pca(emb_arr[:4], n_components=2).transform(emb_arr)
    rep_pts = tuple(
        {
            "case_id": specs[i][0],
            "subgroup": specs[i][2],
            "x": round(float(pca_coords[i, 0]), 4),
            "y": round(float(pca_coords[i, 1]), 4),
            "dice": float(1.0 - err_arr[i]),
            "error_score": float(err_arr[i]),
        }
        for i in range(len(specs))
    )
    fail_disc = discover_failure_modes(
        [s[0] for s in specs],
        pids,
        emb_arr,
        err_arr,
        metadata_factors={"site": sites},
        n_clusters=2,
        n_resamples=30,
        n_permutations=50,
        seed=7,
    )
    note_text = (
        "MRI Brain 6mo post-SRS: nodular T1c enhancement with elevated rCBV 3.6 favors "
        "tumor recurrence."
    )
    span_start = note_text.index("tumor recurrence")
    doc = ClinicalDocument(
        doc_id="BRAIN_NOTE_01",
        text=note_text,
        case=CaseRef(case_id="BRAIN_01"),
        document_type="neuroradiology_report",
    )
    nlp_audit = evaluate_structured_extraction(
        predictions=[
            ExtractionRecord(
                case=CaseRef(case_id="BRAIN_01"),
                claims=(
                    ExtractedClaim(
                        field_name="impression",
                        value="tumor recurrence",
                        evidence=(
                            EvidenceSpan(
                                doc_id="BRAIN_NOTE_01",
                                start=span_start,
                                end=span_start + len("tumor recurrence"),
                                quoted_text="tumor recurrence",
                            ),
                        ),
                        confidence=0.93,
                        rationale_unverified="Elevated rCBV 3.6 cited in impression.",
                    ),
                ),
                model_name="brain_nlp_extractor",
            )
        ],
        references={"BRAIN_01": {"impression": "tumor recurrence"}},
        documents={"BRAIN_NOTE_01": doc},
    )

    executed_graph = None
    ch_diag = None
    ch_abl = None
    comparison = None
    if importlib.util.find_spec("torch") is not None:
        adp = _make_torch_brain_fusion_adapter()
        adp_b = _make_torch_brain_fusion_adapter(name="brain_fusion_no_rcbv")
        adp_b.module.active_branches["rcbv_perfusion"] = False
        b1 = cases["BRAIN_01"]
        stacked = np.stack(
            [
                b1.image.array,
                b1.overlays["flair_mri"].image.array,
                b1.overlays["rcbv_perfusion"].image.array,
                np.ones_like(b1.image.array) * 0.5,
            ],
            axis=0,
        )
        executed_graph = trace_executed_graph(adp, stacked)
        ch_diag = diagnose_layer_channels(adp, stacked, layers=["fusion_conv", "seg_head"])
        tgt = TargetSpec(
            output_name="seg",
            source="probabilities",
            class_index=1,
            reduction="mean",
            roi_mask=gt_0.array,
            roi_source="ground_truth",
        )
        ch_abl = run_channel_ablation(
            adp, stacked, "fusion_conv", tgt, matched_random_controls=2, seed=7
        )
        comparison = compare_model_adapters(
            adp, adp_b, stacked, output_name="seg", target=tgt, layers=["fusion_conv"]
        )
        model_spec = adp.spec
    else:
        b_a = CallableModelAdapter(
            lambda a: a > 60.0,
            name="brain_thresh_a",
            task=ModelTask.SEGMENTATION,
            output_name="seg",
            output_kind="masks",
        )
        b_b = CallableModelAdapter(
            lambda a: a > 80.0,
            name="brain_thresh_b",
            task=ModelTask.SEGMENTATION,
            output_name="seg",
            output_kind="masks",
        )
        model_spec = b_a.spec
        comparison = compare_model_adapters(b_a, b_b, cases["BRAIN_01"].image, output_name="seg")

    manifest = build_run_manifest(
        run_id="studio_brain_multimodal_01",
        workflow="studio.brain_rn_multimodal",
        status="completed",
        seed=7,
        model=model_spec.to_dict(),
        parameters={"n_cases": len(cases), "task": "lesion_seg_plus_recurrence_vs_necrosis"},
        outputs={
            "mean_dice": cohort.overall["dice"].mean,
            "auroc": cls_eval.auroc,
        },
    )
    return StudioSession(
        title="PyNumbra Studio — Brain SRS Recurrence vs. Necrosis (Synthetic Phantom)",
        cases=cases,
        cohort=cohort,
        model_spec=model_spec,
        executed_graph=executed_graph,
        channel_diagnostics=ch_diag,
        channel_ablation=ch_abl,
        checkpoint_comparison=comparison,
        manifests=(manifest,),
        calibration=calibration,
        risk_coverage=risk_cov,
        dvh_curves={"SRS_Target": dvh_ptv, "Brainstem_OAR": dvh_bs},
        dose_evaluation=dose_eval,
        classification=cls_eval,
        classification_curves=cls_curves,
        classification_ci=cls_ci,
        survival=surv_eval,
        kaplan_meier=km_res,
        competing_risks=competing_res,
        decision_curve=dca,
        external_validation=ext_val,
        modality_ablation=mod_ablation,
        failure_discovery=fail_disc,
        representation_points=rep_pts,
        extraction_audit=nlp_audit,
        is_synthetic_demo=True,
        modality_ablation_meta=mod_ablation_meta,
    )


class StudioWorkspace:
    """Thread-safe live workbench controller backing PyNumbra Studio interactive routes."""

    def __init__(
        self,
        session: StudioSession,
        *,
        preset_key: str = "custom",
        dicom_scanner: DicomScanFn | None = None,
        dicom_loader: DicomLoadFn | None = None,
        slicer_exporter: SlicerExportFn | None = None,
        tabular_loader: TabularLoadFn | None = None,
        adapters: Mapping[str, ModelAdapter] | None = None,
        default_model_key: str | None = None,
        include_demo_adapters: bool = True,
    ) -> None:
        self._lock = threading.RLock()
        self._session = session
        self._preset_key = preset_key
        self._dicom_scanner = dicom_scanner
        self._dicom_loader = dicom_loader
        self._slicer_exporter = slicer_exporter
        self._tabular_loader = tabular_loader
        self._has_torch = importlib.util.find_spec("torch") is not None
        self._has_nifti = importlib.util.find_spec("nibabel") is not None
        self._adapters: dict[str, ModelAdapter] = {}
        self._adapter_meta: dict[str, tuple[bool, str]] = {}
        self._active_model_key: str = ""
        self._patient_ids_by_case: dict[str, str] = {}
        self._active_modalities_by_case: dict[str, dict[str, bool]] = {}
        self._sync_patient_ids(self._session, reset=True)

        if include_demo_adapters:
            self._init_adapters()

        if adapters is not None:
            for key, adp in adapters.items():
                self.register_adapter(key, adp, weights_status="external_registered")

        if not self._adapters:
            raise InputError(
                "StudioWorkspace requires at least one registered model adapter when "
                "include_demo_adapters=False."
            )

        if default_model_key is not None:
            if default_model_key not in self._adapters:
                raise InputError(
                    f"Unknown default_model_key {default_model_key!r}; "
                    f"available keys: {sorted(self._adapters)}."
                )
            self._active_model_key = default_model_key
        elif preset_key == "brain_rn_multimodal" and "multimodal_fusion" in self._adapters:
            self._active_model_key = "multimodal_fusion"
        elif adapters and not include_demo_adapters:
            self._active_model_key = next(iter(adapters))
        elif "pytorch_3d_cnn" in self._adapters:
            self._active_model_key = "pytorch_3d_cnn"
        elif "hu_threshold_blackbox" in self._adapters:
            self._active_model_key = "hu_threshold_blackbox"
        else:
            self._active_model_key = sorted(self._adapters)[0]

    def _init_adapters(self) -> None:
        self._adapters["hu_threshold_blackbox"] = CallableModelAdapter(
            lambda a: (a > 60.0).astype(np.bool_),
            name="hu_threshold_blackbox",
            task=ModelTask.SEGMENTATION,
            output_name="seg",
            output_kind="masks",
        )
        self._adapter_meta["hu_threshold_blackbox"] = (
            True,
            _DEMO_ADAPTER_WEIGHTS_STATUS["hu_threshold_blackbox"],
        )
        if self._has_torch:
            self._adapters["pytorch_3d_cnn"] = _make_torch_seg_adapter(
                name="studio_3d_segnet", shift_bias=0.0
            )
            self._adapter_meta["pytorch_3d_cnn"] = (
                True,
                _DEMO_ADAPTER_WEIGHTS_STATUS["pytorch_3d_cnn"],
            )
            self._adapters["pytorch_3d_cnn_ckpt_05"] = _make_torch_seg_adapter(
                name="studio_3d_segnet_ckpt_05", shift_bias=-0.12
            )
            self._adapter_meta["pytorch_3d_cnn_ckpt_05"] = (
                True,
                _DEMO_ADAPTER_WEIGHTS_STATUS["pytorch_3d_cnn_ckpt_05"],
            )
            self._adapters["multimodal_fusion"] = _make_torch_brain_fusion_adapter()
            self._adapter_meta["multimodal_fusion"] = (
                True,
                _DEMO_ADAPTER_WEIGHTS_STATUS["multimodal_fusion"],
            )

    def register_adapter(
        self,
        key: str,
        adapter: ModelAdapter,
        *,
        weights_status: str = "external_registered",
        set_active: bool = False,
    ) -> dict[str, Any]:
        """Register an external :class:`~pynumbra.models.contracts.ModelAdapter`.

        Parameters
        ----------
        key : str
            Pseudonymous identifier matching ``^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$``.
        adapter : ModelAdapter
            Adapter instance exposing ``spec`` (:class:`ModelSpec`), callable
            ``capabilities()``, and callable ``predict()``.
        weights_status : str, optional
            Explicit provenance label (e.g., ``"external_registered"`` or
            ``"trained_local"``). Must be non-empty.
        set_active : bool, optional
            When ``True``, immediately activate ``key``. Defaults to ``False``.

        Returns
        -------
        dict[str, Any]
            Path-free registered adapter summary matching ``status_dict()`` entries.
        """
        _validate_adapter_conformance(key, adapter)
        if type(weights_status) is not str or not weights_status.strip():
            raise ContractViolationError("weights_status must be a non-empty string.")
        status_clean = weights_status.strip()
        with self._lock:
            self._adapters[key] = adapter
            self._adapter_meta[key] = (False, status_clean)
            if set_active:
                self._active_model_key = key
            return {
                "key": key,
                "name": adapter.spec.name,
                "framework": adapter.spec.framework,
                "capabilities": sorted(c.value for c in adapter.capabilities()),
                "is_demo_adapter": False,
                "weights_status": status_clean,
                "checkpoint_sha256": adapter.spec.checkpoint_sha256,
            }

    def _sync_patient_ids(self, session: StudioSession, *, reset: bool = False) -> None:
        """Synchronize workspace-level ``case_id -> patient_id`` clustering metadata."""
        if reset:
            self._patient_ids_by_case = {}
        if session.cohort is not None:
            for rec in (*session.cohort.records, *session.cohort.excluded_records):
                self._patient_ids_by_case[rec.case_ref.case_id] = rec.patient_id

    @property
    def session(self) -> StudioSession:
        """Return the currently loaded ``StudioSession``."""
        with self._lock:
            return self._session

    @property
    def active_adapter(self) -> ModelAdapter:
        """Return the currently active model adapter."""
        with self._lock:
            return self._adapters[self._active_model_key]

    def status_dict(self) -> dict[str, Any]:
        """Return workspace configuration, available presets, models, and local data hints."""
        with self._lock:
            data_hints: list[str] = []
            tabular_hints: list[str] = []
            pub_dir = Path("data/public_validation")
            if pub_dir.is_dir():
                data_hints = sorted(
                    str(p)
                    for p in pub_dir.iterdir()
                    if p.is_dir() and next(p.rglob("*.dcm"), None) is not None
                )[:6]
                tabular_hints = sorted(
                    str(p)
                    for p in pub_dir.rglob("*")
                    if p.is_file()
                    and p.suffix.lower() in {".json", ".csv"}
                    and not p.name.startswith(".")
                )[:8]
            return {
                "preset_key": self._preset_key,
                "available_presets": [
                    {
                        "key": "rt_demo",
                        "label": "RT Thoracic Phantom (Synthetic)",
                        "description": (
                            "6-case synthetic CT/RTSTRUCT/RTDOSE + clinical/RNA-seq cohort"
                        ),
                    },
                    {
                        "key": "brain_rn_multimodal",
                        "label": "Brain SRS Multimodal Phantom (Synthetic)",
                        "description": "Synthetic T1c/FLAIR/rCBV/Clinical fusion + dual heads",
                    },
                ],
                "active_model_key": self._active_model_key,
                "available_models": [
                    {
                        "key": k,
                        "name": adp.spec.name,
                        "framework": adp.spec.framework,
                        "capabilities": sorted(c.value for c in adp.capabilities()),
                        "is_demo_adapter": meta[0],
                        "weights_status": meta[1],
                        "checkpoint_sha256": adp.spec.checkpoint_sha256,
                        "is_multimodal": _is_brain_fusion_adapter(adp),
                        "output_names": list(adp.spec.output_names),
                    }
                    for k, adp in sorted(self._adapters.items())
                    for meta in (self._adapter_meta.get(k, (False, "external_registered")),)
                ],
                "can_scan_dicom": self._dicom_scanner is not None
                and self._dicom_loader is not None,
                "can_export_slicer": self._slicer_exporter is not None,
                "can_load_tabular": self._tabular_loader is not None,
                "has_torch": self._has_torch,
                "has_nifti": self._has_nifti,
                "local_data_hints": data_hints,
                "local_tabular_hints": tabular_hints,
            }

    def switch_preset(self, preset_key: str) -> dict[str, Any]:
        """Rebuild and activate a built-in synthetic research workspace."""
        with self._lock:
            if preset_key == "rt_demo":
                self._session = build_demo_session()
                self._preset_key = "rt_demo"
                self._active_modalities_by_case.clear()
                self._sync_patient_ids(self._session, reset=True)
                if "pytorch_3d_cnn" in self._adapters:
                    self._active_model_key = "pytorch_3d_cnn"
            elif preset_key == "brain_rn_multimodal":
                self._session = build_brain_multimodal_session()
                self._preset_key = "brain_rn_multimodal"
                self._active_modalities_by_case.clear()
                self._sync_patient_ids(self._session, reset=True)
                if "multimodal_fusion" in self._adapters:
                    self._active_model_key = "multimodal_fusion"
            else:
                raise InputError(f"Unknown Studio preset {preset_key!r}.")
            return self.status_dict()

    def scan_dicom_directory(self, path: str, *, recursive: bool = True) -> dict[str, Any]:
        """Delegate DICOM folder scanning to the injected imaging scanner callback."""
        if self._dicom_scanner is None:
            raise CapabilityError(
                "dicom_scanner",
                "studio_workspace",
                "Local DICOM scanning unavailable unless Studio runs via `pynumbra studio`.",
            )
        return self._dicom_scanner(path, recursive)

    def load_dicom_directory(
        self,
        path: str,
        *,
        ct_series: str | None = None,
        rtstruct_series: str | None = None,
        rtdose_series: str | None = None,
        seg_series: str | None = None,
        case_id: str = "DICOM_CASE_01",
        recursive: bool = True,
        append: bool = False,
        patient_id: str | None = None,
    ) -> dict[str, Any]:
        """Load selected DICOM series (CT/MR/PT + optional RTSTRUCT/RTDOSE/SEG) into Studio.

        Parameters
        ----------
        path : str
            Directory containing DICOM files.
        ct_series, rtstruct_series, rtdose_series, seg_series : str | None, optional
            Optional series keys or UIDs (pass ``"none"`` to skip RT/SEG series).
        case_id : str, optional
            Pseudonymous case identifier validated against PyNumbra's ID pattern.
        recursive : bool, optional
            Whether to scan subdirectories recursively. Defaults to ``True``.
        append : bool, optional
            When ``True``, merge the loaded case into the active session cohort
            (disambiguating DVH curve keys as ``"<case_id>:<roi>"`` and clearing
            stale cohort/single-case analysis sections) rather than replacing it.
            Duplicate ``case_id`` values fail loudly with :class:`InputError`.
        patient_id : str | None, optional
            Optional pseudonymous patient cluster identifier stored for subsequent
            patient-clustered bootstrapping in :meth:`evaluate_active_model`.
            Defaults to ``case_id`` when omitted or empty.
        """
        if self._dicom_loader is None:
            raise CapabilityError(
                "dicom_loader",
                "studio_workspace",
                "Local DICOM loading unavailable unless Studio runs via `pynumbra studio`.",
            )
        validate_identifier("case_id", case_id)
        resolved_pid: str | None = None
        if patient_id is not None:
            stripped_pid = patient_id.strip()
            if stripped_pid:
                resolved_pid = validate_identifier("patient_id", stripped_pid)
        if append:
            with self._lock:
                if case_id in self._session.cases:
                    raise InputError(
                        f"Duplicate case_id {case_id!r} already exists in the current cohort."
                    )
        if seg_series is None:
            new_sess = self._dicom_loader(
                path, ct_series, rtstruct_series, rtdose_series, case_id, recursive
            )
        else:
            new_sess = self._dicom_loader(
                path, ct_series, rtstruct_series, rtdose_series, case_id, recursive, seg_series
            )
        with self._lock:
            if not append:
                self._session = new_sess
                self._preset_key = "dicom_study"
                self._active_modalities_by_case.clear()
                self._sync_patient_ids(self._session, reset=True)
                for new_cid in new_sess.cases:
                    self._patient_ids_by_case[new_cid] = (
                        resolved_pid if resolved_pid is not None else new_cid
                    )
                overview = self._session.overview_dict()
                active_adp = self._adapters[self._active_model_key]
                if _is_brain_fusion_adapter(active_adp):
                    all_incompat = bool(new_sess.cases) and all(
                        not any(_brain_branch_availability(b)[0].values())
                        for b in new_sess.cases.values()
                    )
                    if all_incompat:
                        prev_key = self._active_model_key
                        first_bundle = next(iter(new_sess.cases.values()))
                        mods_present = sorted(
                            k for k, ok in first_bundle.modalities_present.items() if ok
                        )
                        is_non_hu = any(m in {"mr", "pt", "pet"} for m in mods_present) or (
                            first_bundle.image.intensity_unit.upper() != "HU"
                        )
                        fallback_key: str | None = None
                        if "pytorch_3d_cnn" in self._adapters:
                            fallback_key = "pytorch_3d_cnn"
                        elif "hu_threshold_blackbox" in self._adapters:
                            fallback_key = "hu_threshold_blackbox"
                        else:
                            for cand_key in sorted(self._adapters):
                                if not _is_brain_fusion_adapter(self._adapters[cand_key]):
                                    fallback_key = cand_key
                                    break
                        mod_desc = ", ".join(m.upper() for m in mods_present) or (
                            first_bundle.image.intensity_unit or "single-modality"
                        )
                        if fallback_key is not None:
                            self._active_model_key = fallback_key
                            hu_note = (
                                " Note: hu_threshold_blackbox assumes CT HU units (>60 HU) "
                                "and is for software-wiring verification only on non-HU scans."
                                if fallback_key == "hu_threshold_blackbox" and is_non_hu
                                else ""
                            )
                            reason = (
                                f"Active adapter {prev_key!r} requires brain fusion branches "
                                f"absent on {mod_desc} DICOM study; switched automatically to "
                                f"{fallback_key!r}.{hu_note}"
                            )
                            overview["adapter_switch"] = {
                                "previous_model_key": prev_key,
                                "active_model_key": fallback_key,
                                "reason": reason,
                                "non_hu_warning": bool(
                                    fallback_key == "hu_threshold_blackbox" and is_non_hu
                                ),
                            }
                            overview["findings"] = [
                                *overview.get("findings", []),
                                Finding(
                                    code="adapter_auto_switched_incompatible_modalities",
                                    severity="warning" if is_non_hu else "info",
                                    message=reason,
                                ).to_dict(),
                            ]
                        else:
                            warn_msg = (
                                f"Active adapter {prev_key!r} requires brain fusion branches "
                                f"absent on {mod_desc} DICOM study, and no compatible "
                                "single-modality adapter is registered."
                            )
                            overview["adapter_compatibility_warning"] = warn_msg
                            overview["findings"] = [
                                *overview.get("findings", []),
                                Finding(
                                    code="adapter_incompatible_no_fallback",
                                    severity="warning",
                                    message=warn_msg,
                                ).to_dict(),
                            ]
                return overview

            existing = self._session
            for new_cid in new_sess.cases:
                if new_cid in existing.cases:
                    raise InputError(
                        f"Duplicate case_id {new_cid!r} already exists in the current cohort."
                    )

            merged_cases = {**existing.cases, **new_sess.cases}
            cached_sections: dict[str, Any] = {}
            existing_cached_analytics_raw = existing._cached_sections.get("analytics")  # pyright: ignore[reportPrivateUsage]  # internal studio merge
            existing_cached_analytics: dict[str, Any] = (
                dict(cast(Mapping[str, Any], existing_cached_analytics_raw))
                if isinstance(existing_cached_analytics_raw, Mapping)
                else {}
            )
            preserved_keys: tuple[str, ...] = (
                ("stratified_km", "survival_endpoints", "kaplan_meier")
                if existing.tabular_cohort is not None and existing.kaplan_meier is None
                else ("stratified_km", "survival_endpoints")
            )
            preserved_tabular_analytics = {
                k: existing_cached_analytics[k]
                for k in preserved_keys
                if existing_cached_analytics.get(k)
            }

            existing_has_live_dvhs = bool(existing.dvh_curves)
            existing_cached_dvhs_raw: object = (
                None if existing_has_live_dvhs else existing.analytics_payload().get("dvh_curves")
            )
            existing_cached_dvhs: dict[str, Any] = (
                dict(cast(Mapping[str, Any], existing_cached_dvhs_raw))
                if isinstance(existing_cached_dvhs_raw, Mapping)
                else {}
            )
            use_cached_dvhs = (not existing_has_live_dvhs) and bool(existing_cached_dvhs)

            def _prefix_dvh_keys(
                source: Mapping[str, Any],
                cases_map: Mapping[str, StudioCaseBundle],
                *,
                fallback_cid: str | None = None,
                existing_keys: Mapping[str, Any] | None = None,
            ) -> dict[str, Any]:
                prefixed: dict[str, Any] = {}
                if len(cases_map) == 1:
                    only_cid = next(iter(cases_map))
                    prefix = f"{only_cid}:"
                    for roi, val in source.items():
                        key = roi if roi.startswith(prefix) else f"{prefix}{roi}"
                        prefixed[key] = val
                elif fallback_cid is not None and existing_keys is not None:
                    for roi, val in source.items():
                        key = roi if roi not in existing_keys else f"{fallback_cid}:{roi}"
                        prefixed[key] = val
                else:
                    prefixed.update(source)
                return prefixed

            merged_live_dvhs: dict[str, Any] = {}
            if use_cached_dvhs:
                merged_cached_dvhs = _prefix_dvh_keys(existing_cached_dvhs, existing.cases)
                raw_new_dvh: object = new_sess.analytics_payload().get("dvh_curves")
                new_dvh_src: Mapping[str, Any] = (
                    cast(Mapping[str, Any], raw_new_dvh) if isinstance(raw_new_dvh, Mapping) else {}
                )
                merged_cached_dvhs.update(
                    _prefix_dvh_keys(
                        new_dvh_src,
                        new_sess.cases,
                        fallback_cid=case_id,
                        existing_keys=merged_cached_dvhs,
                    )
                )
                merged_analytics: dict[str, Any] = {
                    **preserved_tabular_analytics,
                    "dvh_curves": merged_cached_dvhs,
                }
                cached_sections["analytics"] = merged_analytics
            else:
                if preserved_tabular_analytics:
                    cached_sections["analytics"] = preserved_tabular_analytics
                merged_live_dvhs = _prefix_dvh_keys(existing.dvh_curves, existing.cases)
                merged_live_dvhs.update(
                    _prefix_dvh_keys(
                        new_sess.dvh_curves,
                        new_sess.cases,
                        fallback_cid=case_id,
                        existing_keys=merged_live_dvhs,
                    )
                )

            existing_cached_manifests = [] if existing.manifests else existing.manifests_payload()
            if existing_cached_manifests:
                merged_manifests: tuple[Any, ...] = ()
                cached_sections["manifests"] = [
                    *existing_cached_manifests,
                    *new_sess.manifests_payload(),
                ]
            else:
                merged_manifests = (*existing.manifests, *new_sess.manifests)

            existing_cached_case_manifests = (
                [] if existing.case_manifests else existing.case_manifests_payload()
            )
            if existing_cached_case_manifests:
                merged_case_manifests: tuple[Any, ...] = ()
                cached_sections["case_manifests"] = [
                    *existing_cached_case_manifests,
                    *new_sess.case_manifests_payload(),
                ]
            else:
                merged_case_manifests = (*existing.case_manifests, *new_sess.case_manifests)

            self._sync_patient_ids(existing, reset=False)
            for new_cid in new_sess.cases:
                self._patient_ids_by_case[new_cid] = (
                    resolved_pid if resolved_pid is not None else new_cid
                )

            self._session = StudioSession(
                title=f"PyNumbra Studio — DICOM Cohort ({len(merged_cases)} cases)",
                cases=merged_cases,
                cohort=None,
                model_spec=None,
                executed_graph=None,
                channel_diagnostics=None,
                channel_ablation=None,
                checkpoint_comparison=None,
                manifests=merged_manifests,
                calibration=None,
                risk_coverage=None,
                dvh_curves=merged_live_dvhs,
                dose_evaluation=None,
                classification=None,
                classification_curves=None,
                classification_ci=None,
                survival=None,
                kaplan_meier=(
                    existing.kaplan_meier if existing.tabular_cohort is not None else None
                ),
                competing_risks=None,
                decision_curve=None,
                external_validation=None,
                occlusion_result=None,
                attribution_result=None,
                modality_ablation=None,
                failure_discovery=None,
                representation_points=(),
                extraction_audit=None,
                case_manifests=merged_case_manifests,
                is_synthetic_demo=False,
                modality_ablation_meta={},
                tabular_cohort=existing.tabular_cohort,
                stratified_km=existing.stratified_km,
                survival_endpoints=existing.survival_endpoints,
                _cached_sections=cached_sections,
            )
            self._preset_key = "dicom_study"
            return self._session.overview_dict()

    def load_tabular_cohort(
        self,
        path: str,
        *,
        fmt: str = "auto",
        time_col: str | None = None,
        event_col: str | None = None,
        label_col: str | None = None,
        score_col: str | None = None,
        subgroup_col: str | None = None,
        patient_col: str | None = None,
        time_unit: str = "months",
    ) -> dict[str, Any]:
        """Delegate tabular / multi-omic cohort loading to the injected callback."""
        if self._tabular_loader is None:
            raise CapabilityError(
                "tabular_loader",
                "studio_workspace",
                "Tabular/multi-omic cohort loading unavailable unless Studio runs via "
                "`pynumbra studio`.",
            )
        if type(path) is not str or not path.strip():
            raise InputError("path must be a non-empty string.")
        if type(fmt) is not str or fmt.strip().lower() not in {"auto", "cbioportal", "csv"}:
            raise InputError(f"Unsupported tabular format {fmt!r}; choose auto, cbioportal, csv.")
        if type(time_unit) is not str or not time_unit.strip():
            raise InputError("time_unit must be a non-empty string.")

        def _norm_opt_col(name: str, value: str | None) -> str | None:
            if value is None:
                return None
            if type(value) is not str:
                raise InputError(f"{name} must be a string or None.")
            stripped = value.strip()
            return stripped or None

        new_sess = self._tabular_loader(
            path.strip(),
            fmt=fmt.strip().lower(),
            time_col=_norm_opt_col("time_col", time_col),
            event_col=_norm_opt_col("event_col", event_col),
            label_col=_norm_opt_col("label_col", label_col),
            score_col=_norm_opt_col("score_col", score_col),
            subgroup_col=_norm_opt_col("subgroup_col", subgroup_col),
            patient_col=_norm_opt_col("patient_col", patient_col),
            time_unit=time_unit.strip(),
        )
        with self._lock:
            self._session = new_sess
            self._preset_key = "tabular_cohort"
            self._active_modalities_by_case.clear()
            self._sync_patient_ids(self._session, reset=True)
            return self._session.overview_dict()

    def _require_imaging_case(self, case_id: str | None) -> str:
        """Validate that the active session contains spatial imaging volumes and pick a case."""
        if not self._session.cases:
            raise CapabilityError(
                "imaging_cases",
                "studio_workspace",
                "Active session contains no spatial imaging volumes (tabular / multi-omic "
                "session only). Load a DICOM directory or synthetic preset to use imaging "
                "and Neural Explorer routes.",
            )
        cid = case_id if case_id else sorted(self._session.cases)[0]
        if cid not in self._session.cases:
            raise InputError(f"Unknown case_id {cid!r}.")
        return cid

    def export_case_for_slicer(
        self,
        case_id: str,
        output_dir: str,
        *,
        overwrite: bool = False,
    ) -> dict[str, Any]:
        """Export a single case from the active session as a 3D Slicer NIfTI-1 bundle.

        Delegates NIfTI serialization to the injected ``slicer_exporter`` callback so
        ``pynumbra.studio`` remains completely free of ``imaging/`` and ``pydicom`` imports.
        """
        if type(case_id) is not str or not case_id.strip():
            raise InputError("case_id must be a non-empty string.")
        if type(output_dir) is not str or not output_dir.strip():
            raise InputError("output_dir must be a non-empty string.")
        with self._lock:
            if not self._session.cases:
                raise CapabilityError(
                    "imaging_cases",
                    "studio_workspace",
                    "Active session contains no spatial imaging volumes for 3D Slicer export.",
                )
            if case_id not in self._session.cases:
                raise InputError(f"Unknown case_id {case_id!r}.")
            bundle = self._session.cases[case_id]
            case_manifest_dict: Mapping[str, Any] | None = None
            for cm in self._session.case_manifests_payload():
                case_obj: object = cm.get("case")
                if (
                    isinstance(case_obj, Mapping)
                    and cast(Mapping[str, object], case_obj).get("case_id") == case_id
                ):
                    case_manifest_dict = cm
                    break
            exporter = self._slicer_exporter
        if exporter is None:
            raise CapabilityError(
                "slicer_exporter",
                "studio_workspace",
                "3D Slicer NIfTI export unavailable unless Studio runs via `pynumbra studio` "
                "with the optional 'nifti' extra.",
            )
        return exporter(
            bundle,
            output_dir.strip(),
            overwrite=bool(overwrite),
            case_manifest=case_manifest_dict,
        )

    def load_session_directory(self, path: str) -> dict[str, Any]:
        """Load a previously exported ``StudioSession`` directory."""
        loaded = StudioSession.load(path)
        with self._lock:
            self._session = loaded
            self._preset_key = "saved_session"
            self._active_modalities_by_case.clear()
            self._sync_patient_ids(self._session, reset=True)
            return self._session.overview_dict()

    def save_session_directory(self, path: str) -> str:
        """Persist the active ``StudioSession`` bundle to disk."""
        with self._lock:
            saved = self._session.save(path)
            return str(saved)

    def browse_local_directory(self, path: str | None = None) -> dict[str, Any]:
        """List local subdirectories and quick-jump bookmarks for the UI folder picker."""
        cwd = Path.cwd().resolve()
        home = Path.home().resolve()
        target = cwd if path is None or not str(path).strip() else Path(path).expanduser().resolve()
        if target.is_file():
            target = target.parent
        if not target.is_dir():
            raise InputError(f"Directory does not exist: {path!r}")

        bookmarks: list[dict[str, str]] = []
        candidates = (
            ("Workspace", cwd),
            ("Public Validation Data", (cwd / "data" / "public_validation").resolve()),
            ("Downloads", (home / "Downloads").resolve()),
            ("Home", home),
        )
        seen_bm: set[str] = set()
        for label, bm_path in candidates:
            s_bm = str(bm_path)
            if bm_path.is_dir() and s_bm not in seen_bm:
                bookmarks.append({"label": label, "path": s_bm})
                seen_bm.add(s_bm)

        entries: list[dict[str, Any]] = []
        n_files_here = 0
        for child in sorted(target.iterdir(), key=lambda p: p.name.lower()):
            if child.name.startswith("."):
                continue
            try:
                if child.is_dir():
                    entries.append(
                        {
                            "name": child.name,
                            "path": str(child),
                            "has_session_json": (child / "session.json").is_file(),
                        }
                    )
                elif child.is_file():
                    n_files_here += 1
            except OSError:
                continue
            if len(entries) >= 200:
                break

        parent_str = str(target.parent) if target.parent != target else None
        return {
            "current_path": str(target),
            "parent_path": parent_str,
            "bookmarks": bookmarks,
            "entries": entries,
            "n_files_here": n_files_here,
            "has_session_json": (target / "session.json").is_file(),
        }

    def _require_multimodal_case_compatible(
        self,
        case_id: str,
        bundle: StudioCaseBundle,
        adapter: ModelAdapter,
    ) -> dict[str, bool] | None:
        """Raise :class:`CapabilityError` when a fusion adapter has zero present branches."""
        if not _is_brain_fusion_adapter(adapter):
            return None
        branch_present, _ = _brain_branch_availability(bundle)
        if not any(branch_present.values()):
            raise CapabilityError(
                "multimodal_branches",
                adapter.spec.name,
                f"Case {case_id!r} has zero compatible brain fusion modalities present "
                f"({list(_BRAIN_FUSION_BRANCHES)}); switch to a compatible single-modality "
                "adapter to run inference or probing.",
            )
        return branch_present

    def _effective_active_modalities(
        self, case_id: str, bundle: StudioCaseBundle
    ) -> dict[str, bool]:
        """Return persisted user-toggled branches clamped to strictly present modalities."""
        branch_present, _ = _brain_branch_availability(bundle)
        stored = self._active_modalities_by_case.get(case_id)
        if stored is None:
            return dict(branch_present)
        return {k: bool(branch_present[k] and stored.get(k, False)) for k in _BRAIN_FUSION_BRANCHES}

    def _model_input_with_slices(
        self,
        bundle: StudioCaseBundle,
        adapter: ModelAdapter,
        *,
        active_modalities: Mapping[str, bool] | None = None,
        override_img: SpatialImage | None = None,
    ) -> tuple[
        SpatialImage | NDArray[np.float32],
        SpatialGeometry,
        NDArray[Any] | None,
        tuple[slice, slice, slice] | None,
        int,
        bool,
        tuple[int, int, int],
    ]:
        crop_img, ref_crop, crop_slices, mid_s = _extract_model_crop(bundle)
        if override_img is not None:
            crop_img = (
                override_img
                if crop_slices is None
                else SpatialImage(
                    array=np.asarray(
                        override_img.array[crop_slices[0], crop_slices[1], crop_slices[2]],
                        dtype=np.float32,
                    ),
                    geometry=crop_img.geometry,
                    intensity_unit=override_img.intensity_unit,
                )
            )
        if _is_brain_fusion_adapter(adapter):
            mod = cast(Any, adapter).module
            branch_present, _ = _brain_branch_availability(bundle)
            if active_modalities is not None:
                mod.active_branches = {
                    k: bool(branch_present[k] and active_modalities.get(k, False))
                    for k in _BRAIN_FUSION_BRANCHES
                }
            else:
                mod.active_branches = self._effective_active_modalities(bundle.case_id, bundle)

            zero_slot = np.zeros_like(crop_img.array, dtype=np.float32)

            def _ov_arr(key: str) -> NDArray[np.float32]:
                if not branch_present[key] or key not in bundle.overlays:
                    return np.zeros_like(crop_img.array, dtype=np.float32)
                full = bundle.overlays[key].image.array
                if crop_slices is not None:
                    full = full[crop_slices[0], crop_slices[1], crop_slices[2]]
                return np.asarray(full, dtype=np.float32)

            t1c_slot = (
                np.asarray(crop_img.array, dtype=np.float32)
                if branch_present["t1c_mri"]
                else zero_slot
            )
            clin_slot = (
                np.ones_like(crop_img.array, dtype=np.float32) * 0.5
                if branch_present["clinical_history"]
                else np.zeros_like(crop_img.array, dtype=np.float32)
            )
            stacked = np.stack(
                [
                    t1c_slot,
                    _ov_arr("flair_mri"),
                    _ov_arr("rcbv_perfusion"),
                    clin_slot,
                ],
                axis=0,
            )
            return (
                stacked,
                crop_img.geometry,
                ref_crop,
                crop_slices,
                mid_s,
                crop_slices is not None,
                crop_img.geometry.shape,
            )
        return (
            crop_img,
            crop_img.geometry,
            ref_crop,
            crop_slices,
            mid_s,
            crop_slices is not None,
            crop_img.geometry.shape,
        )

    def _model_input_for_case(
        self,
        bundle: StudioCaseBundle,
        adapter: ModelAdapter,
        *,
        active_modalities: Mapping[str, bool] | None = None,
        override_img: SpatialImage | None = None,
    ) -> tuple[
        SpatialImage | NDArray[np.float32],
        SpatialGeometry,
        NDArray[Any] | None,
        int,
        bool,
        tuple[int, int, int],
    ]:
        model_in, geom, ref_crop, _slices, mid_s, was_cropped, crop_shape = (
            self._model_input_with_slices(
                bundle,
                adapter,
                active_modalities=active_modalities,
                override_img=override_img,
            )
        )
        return model_in, geom, ref_crop, mid_s, was_cropped, crop_shape

    def _replace_session_analysis(
        self,
        *,
        case_id: str,
        model_spec: Any,
        executed_graph: Any,
        ch_diag: Any,
    ) -> None:
        s = self._session
        preserved_cache = {
            k: v
            for k, v in s._cached_sections.items()  # pyright: ignore[reportPrivateUsage]  # internal studio copy
            if k not in {"model_spec", "executed_graph", "channel_diagnostics"}
        }
        self._session = StudioSession(
            title=s.title,
            cases=s.cases,
            cohort=s.cohort,
            model_spec=model_spec,
            executed_graph=executed_graph,
            channel_diagnostics=ch_diag,
            channel_ablation=s.channel_ablation,
            checkpoint_comparison=s.checkpoint_comparison,
            manifests=s.manifests,
            calibration=s.calibration,
            risk_coverage=s.risk_coverage,
            dvh_curves=s.dvh_curves,
            dose_evaluation=s.dose_evaluation,
            classification=s.classification,
            classification_curves=s.classification_curves,
            classification_ci=s.classification_ci,
            survival=s.survival,
            kaplan_meier=s.kaplan_meier,
            competing_risks=s.competing_risks,
            decision_curve=s.decision_curve,
            external_validation=s.external_validation,
            occlusion_result=s.occlusion_result,
            attribution_result=s.attribution_result,
            modality_ablation=s.modality_ablation,
            failure_discovery=s.failure_discovery,
            representation_points=s.representation_points,
            extraction_audit=s.extraction_audit,
            case_manifests=s.case_manifests,
            is_synthetic_demo=s.is_synthetic_demo,
            modality_ablation_meta=s.modality_ablation_meta,
            tabular_cohort=s.tabular_cohort,
            stratified_km=s.stratified_km,
            survival_endpoints=s.survival_endpoints,
            _cached_sections=preserved_cache,
        )

    def evaluate_active_model(
        self,
        *,
        case_ids: Sequence[str] | None = None,
        threshold: float = 0.5,
    ) -> dict[str, Any]:
        """Evaluate the active adapter across cases and append a deterministic ``RunManifest``.

        Updates ``prediction_mask``, ``error_map``, ``metrics``, ``session.cohort``,
        and ``session.manifests`` without fabricating metrics for missing reference
        masks or labeling unevaluated cropped-exterior voxels as true negatives.

        Parameters
        ----------
        case_ids : Sequence[str] | None, optional
            Optional subset of loaded pseudonymous case identifiers. Evaluates all
            loaded cases when ``None``.
        threshold : float, optional
            Binary foreground threshold in ``[0.0, 1.0]`` applied to probability
            or sigmoid-converted logit outputs. Defaults to ``0.5``.

        Returns
        -------
        dict[str, Any]
            Path-free evaluation summary including ``evaluation_scope``,
            per-case scopes, updated cohort summary, findings, and ``RunManifest``.
        """
        thr = float(threshold)
        if isinstance(threshold, bool) or not math.isfinite(thr) or not (0.0 <= thr <= 1.0):
            raise ContractViolationError(
                f"threshold must be a finite float in [0.0, 1.0], got {threshold!r}."
            )

        with self._lock:
            s = self._session
            if not s.cases:
                raise CapabilityError(
                    "imaging_cases",
                    "studio_workspace",
                    "Active session contains no spatial imaging volumes (tabular / multi-omic "
                    "session only); imaging model evaluation is unavailable.",
                )
            adapter = self.active_adapter
            if case_ids is None:
                target_ids = sorted(s.cases)
            else:
                if not case_ids:
                    raise InputError("case_ids must be non-empty when provided.")
                unknown = [cid for cid in case_ids if cid not in s.cases]
                if unknown:
                    raise InputError(f"Unknown case_id(s): {', '.join(unknown)}.")
                target_ids = sorted(dict.fromkeys(case_ids))

            self._sync_patient_ids(s, reset=False)

            updated_cases: dict[str, StudioCaseBundle] = dict(s.cases)
            cohort_records: list[CaseMetricRecord] = []
            findings: list[Finding] = []
            input_digests: dict[str, str] = {}
            output_digests: dict[str, str] = {}
            case_scopes: dict[str, str] = {}
            effective_modalities_by_case: dict[str, dict[str, bool]] = {}
            output_names_seen: set[str] = set()
            evaluated_full = 0
            evaluated_cropped = 0
            missing_ref = 0

            for cid in target_ids:
                bundle = s.cases[cid]
                eff_mods: dict[str, bool] | None = None
                if self._require_multimodal_case_compatible(cid, bundle, adapter) is not None:
                    eff_mods = self._effective_active_modalities(cid, bundle)
                    effective_modalities_by_case[cid] = {
                        k: eff_mods[k] for k in _BRAIN_FUSION_BRANCHES
                    }
                model_in, crop_geom, ref_crop, crop_slices, _mid_s, was_cropped, crop_shape = (
                    self._model_input_with_slices(bundle, adapter, active_modalities=eff_mods)
                )
                case_ref = CaseRef(case_id=cid, timepoint=bundle.timepoint)
                pred_bundle = adapter.predict(model_in, case_ref=case_ref)
                out_name, out_source, _cls_idx, prob_vol = _extract_foreground_volume(pred_bundle)
                output_names_seen.add(out_name)

                if prob_vol.shape != crop_shape:
                    raise ContractViolationError(
                        f"Adapter output {out_name!r} shape {prob_vol.shape} does not match "
                        f"expected model input shape {crop_shape} for case {cid!r}."
                    )

                pred_crop_bool = (
                    np.asarray(prob_vol > 0.5, dtype=np.bool_)
                    if out_source == "masks"
                    else np.asarray(prob_vol >= thr, dtype=np.bool_)
                )

                full_shape = bundle.image.geometry.shape
                if was_cropped:
                    if crop_slices is None:
                        raise ContractViolationError(
                            f"Internal crop state missing slices for case {cid!r}."
                        )
                    full_pred_arr = np.zeros(full_shape, dtype=np.bool_)
                    full_pred_arr[crop_slices[0], crop_slices[1], crop_slices[2]] = pred_crop_bool
                else:
                    full_pred_arr = pred_crop_bool

                pred_full_img = SpatialImage(
                    array=full_pred_arr,
                    geometry=bundle.image.geometry,
                    intensity_unit="mask",
                )
                input_digests[f"case:{cid}:image"] = sha256_array(bundle.image.array)
                output_digests[f"case:{cid}:prediction_mask"] = sha256_array(full_pred_arr)

                err_img: SpatialImage | None = None
                new_metrics: dict[str, float | None] = {}

                if bundle.reference_mask is None:
                    missing_ref += 1
                    case_scopes[cid] = "prediction_only"
                    findings.append(
                        Finding(
                            code="missing_reference_mask",
                            severity="warning",
                            message=(
                                f"Case {cid!r} has no reference_mask; prediction_mask updated "
                                "without fabricating segmentation metrics."
                            ),
                        )
                    )
                else:
                    input_digests[f"case:{cid}:reference_mask"] = sha256_array(
                        bundle.reference_mask.array
                    )
                    structure_name = bundle.reference_mask_key or "target"
                    if was_cropped:
                        assert crop_slices is not None
                        assert ref_crop is not None
                        pred_crop_img = SpatialImage(
                            array=pred_crop_bool,
                            geometry=crop_geom,
                            intensity_unit="mask",
                        )
                        ref_crop_img = SpatialImage(
                            array=np.asarray(ref_crop, dtype=np.bool_),
                            geometry=crop_geom,
                            intensity_unit="mask",
                        )
                        seg = evaluate_segmentation(
                            pred_crop_img,
                            ref_crop_img,
                            structure_name=structure_name,
                            case_ref=case_ref,
                        )
                        err_crop = build_error_map(pred_crop_img, ref_crop_img)
                        # Exterior voxels outside the evaluated patch are marked 255
                        # (unevaluated) rather than 0 (true negative).
                        full_err_arr = np.full(full_shape, _UNEVALUATED_ERROR_CODE, dtype=np.uint8)
                        full_err_arr[crop_slices[0], crop_slices[1], crop_slices[2]] = np.asarray(
                            err_crop.array, dtype=np.uint8
                        )
                        err_img = SpatialImage(
                            array=full_err_arr,
                            geometry=bundle.image.geometry,
                            intensity_unit="error_code",
                        )
                        evaluated_cropped += 1
                        case_scopes[cid] = "cropped_patch"
                        findings.append(
                            Finding(
                                code="evaluation_cropped_patch",
                                severity="warning",
                                message=(
                                    f"Case {cid!r} exceeds the live CPU voxel budget; metrics "
                                    f"computed on centered patch {list(crop_shape)} only "
                                    f"(exterior voxels marked {_UNEVALUATED_ERROR_CODE} in "
                                    "error_map)."
                                ),
                            )
                        )
                    else:
                        seg = evaluate_segmentation(
                            pred_full_img,
                            bundle.reference_mask,
                            structure_name=structure_name,
                            case_ref=case_ref,
                        )
                        err_img = build_error_map(pred_full_img, bundle.reference_mask)
                        evaluated_full += 1
                        case_scopes[cid] = "full_volume"

                    findings.extend(seg.findings)
                    new_metrics = {
                        "dice": _finite_or_none(seg.dice),
                        "surface_dice": _finite_or_none(seg.surface_dice),
                        "hd95_mm": _finite_or_none(seg.hd95_mm),
                    }
                    cohort_records.append(
                        CaseMetricRecord(
                            case_ref=case_ref,
                            patient_id=self._patient_ids_by_case.get(cid, cid),
                            metrics=new_metrics,
                            subgroup=bundle.subgroup,
                        )
                    )

                updated_cases[cid] = StudioCaseBundle(
                    case_id=bundle.case_id,
                    image=bundle.image,
                    reference_mask=bundle.reference_mask,
                    prediction_mask=pred_full_img,
                    error_map=err_img,
                    overlay_map=bundle.overlay_map,
                    overlay_label=bundle.overlay_label,
                    subgroup=bundle.subgroup,
                    metrics=new_metrics,
                    overlays=bundle.overlays,
                    modalities_present=bundle.modalities_present,
                    timepoint=bundle.timepoint,
                    notes=bundle.notes,
                    reference_masks=bundle.reference_masks,
                    reference_mask_key=bundle.reference_mask_key,
                )

            if evaluated_full > 0 and evaluated_cropped > 0:
                overall_scope = "mixed"
            elif evaluated_cropped > 0:
                overall_scope = "cropped_patch"
            elif evaluated_full > 0:
                overall_scope = "full_volume"
            else:
                overall_scope = "none"

            new_cohort = (
                aggregate_cohort_metrics(cohort_records, n_bootstrap=200, seed=0)
                if cohort_records
                else None
            )
            if new_cohort is not None:
                findings.extend(new_cohort.findings)

            model_dict = adapter.spec.to_dict()
            params: dict[str, Any] = {
                "model_key": self._active_model_key,
                "output_names": sorted(output_names_seen),
                "threshold": thr,
                "requested_case_ids": target_ids,
            }
            if effective_modalities_by_case:
                params["active_modalities_by_case"] = dict(
                    sorted(effective_modalities_by_case.items())
                )
            sorted_inputs = dict(sorted(input_digests.items()))
            sorted_outputs = dict(sorted(output_digests.items()))
            digest_seed = json.dumps(
                {
                    "model": model_dict,
                    "parameters": params,
                    "input_digests": sorted_inputs,
                },
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
            short_hash = hashlib.sha256(digest_seed).hexdigest()[:8]
            run_id = f"studio_eval_{len(s.manifests) + 1:02d}_{short_hash}"

            manifest_outputs: dict[str, Any] = {
                "evaluation_scope": overall_scope,
                "n_requested": len(target_ids),
                "n_evaluated_full": evaluated_full,
                "n_evaluated_cropped": evaluated_cropped,
                "n_missing_reference": missing_ref,
                "case_scopes": dict(sorted(case_scopes.items())),
                "mean_dice": (
                    new_cohort.overall["dice"].mean
                    if new_cohort is not None and "dice" in new_cohort.overall
                    else None
                ),
                "mean_surface_dice": (
                    new_cohort.overall["surface_dice"].mean
                    if new_cohort is not None and "surface_dice" in new_cohort.overall
                    else None
                ),
                "mean_hd95_mm": (
                    new_cohort.overall["hd95_mm"].mean
                    if new_cohort is not None and "hd95_mm" in new_cohort.overall
                    else None
                ),
                "output_digests": sorted_outputs,
            }
            manifest = build_run_manifest(
                run_id=run_id,
                workflow="studio.evaluate_cohort",
                status="completed" if cohort_records else "empty",
                seed=0,
                model=model_dict,
                parameters=params,
                input_digests=sorted_inputs,
                outputs=manifest_outputs,
                findings=tuple(findings),
            )
            preserved_cache = {
                k: v
                for k, v in s._cached_sections.items()  # pyright: ignore[reportPrivateUsage]  # internal studio copy
                if k not in {"cohort", "model_spec", "manifests"}
            }
            self._session = StudioSession(
                title=s.title,
                cases=updated_cases,
                cohort=new_cohort,
                model_spec=adapter.spec,
                executed_graph=s.executed_graph,
                channel_diagnostics=s.channel_diagnostics,
                channel_ablation=s.channel_ablation,
                checkpoint_comparison=s.checkpoint_comparison,
                manifests=(*s.manifests, manifest),
                calibration=s.calibration,
                risk_coverage=s.risk_coverage,
                dvh_curves=s.dvh_curves,
                dose_evaluation=s.dose_evaluation,
                classification=s.classification,
                classification_curves=s.classification_curves,
                classification_ci=s.classification_ci,
                survival=s.survival,
                kaplan_meier=s.kaplan_meier,
                competing_risks=s.competing_risks,
                decision_curve=s.decision_curve,
                external_validation=s.external_validation,
                occlusion_result=s.occlusion_result,
                attribution_result=s.attribution_result,
                modality_ablation=s.modality_ablation,
                failure_discovery=s.failure_discovery,
                representation_points=s.representation_points,
                extraction_audit=s.extraction_audit,
                case_manifests=s.case_manifests,
                is_synthetic_demo=s.is_synthetic_demo,
                modality_ablation_meta=s.modality_ablation_meta,
                tabular_cohort=s.tabular_cohort,
                stratified_km=s.stratified_km,
                survival_endpoints=s.survival_endpoints,
                _cached_sections=preserved_cache,
            )
            return {
                "model_key": self._active_model_key,
                "model_spec": model_dict,
                "evaluation_scope": overall_scope,
                "n_requested": len(target_ids),
                "n_evaluated_full": evaluated_full,
                "n_evaluated_cropped": evaluated_cropped,
                "n_missing_reference": missing_ref,
                "case_scopes": dict(sorted(case_scopes.items())),
                "cohort": new_cohort.to_dict() if new_cohort is not None else None,
                "manifest": manifest.to_dict(),
                "findings": [f.to_dict() for f in findings],
                "overview": self._session.overview_dict(),
            }

    def run_model_on_case(self, model_key: str, *, case_id: str | None = None) -> dict[str, Any]:
        """Select ``model_key``, execute inference & introspection, and return overview."""
        with self._lock:
            if model_key not in self._adapters:
                raise InputError(f"Unknown model key {model_key!r}.")
            cid = self._require_imaging_case(case_id)
            self._active_model_key = model_key
            return self.explorer_overview(case_id=cid)

    def compare_adapters(
        self,
        model_a_key: str,
        model_b_key: str,
        *,
        case_id: str | None = None,
        max_cka_samples: int = 512,
    ) -> dict[str, Any]:
        """Compare two registered model adapters using :func:`compare_model_adapters`."""
        with self._lock:
            if model_a_key not in self._adapters:
                raise InputError(f"Unknown model_a key {model_a_key!r}.")
            if model_b_key not in self._adapters:
                raise InputError(f"Unknown model_b key {model_b_key!r}.")
            cid = self._require_imaging_case(case_id)
            bundle = self._session.cases[cid]
            adapter_a = self._adapters[model_a_key]
            adapter_b = self._adapters[model_b_key]
            is_mm_a = _is_brain_fusion_adapter(adapter_a)
            is_mm_b = _is_brain_fusion_adapter(adapter_b)
            if is_mm_a != is_mm_b:
                raise CapabilityError(
                    "compatible_model_input",
                    f"{model_a_key}_vs_{model_b_key}",
                    f"Cannot compare {model_a_key!r} and {model_b_key!r}: one adapter expects "
                    "a 4-branch multimodal tensor (4, S, R, C) while the other expects a "
                    "single-channel 3D volume (S, R, C). Select adapters with matching input "
                    "contracts.",
                )
            eff_mods = self._effective_active_modalities(cid, bundle)
            model_in, _geom, _ref, _mid_s, was_cropped, crop_shape = self._model_input_for_case(
                bundle, adapter_a, active_modalities=eff_mods
            )

            def _safe_predict(adp: ModelAdapter, key: str) -> PredictionBundle:
                try:
                    return adp.predict(model_in)
                except RuntimeError as exc:
                    raise ContractViolationError(
                        f"Adapter {key!r} failed on the shared comparison input: {exc}"
                    ) from exc

            pred_a_probe = _safe_predict(adapter_a, model_a_key)
            pred_b_probe = _safe_predict(adapter_b, model_b_key)

            # Verify a compatible shared output bucket/name/shape before running graph tracing.
            # Order matches pynumbra.analysis.comparison._select_shared_output.
            output_buckets = ("probabilities", "logits", "continuous_maps", "masks")
            shared_output_found = False
            for src_bucket in output_buckets:
                map_a: Mapping[str, Any] = getattr(pred_a_probe, src_bucket)
                map_b: Mapping[str, Any] = getattr(pred_b_probe, src_bucket)
                for out_nm in sorted(set(map_a) & set(map_b)):
                    shape_a = np.asarray(map_a[out_nm]).shape
                    shape_b = np.asarray(map_b[out_nm]).shape
                    if shape_a != shape_b:
                        raise ContractViolationError(
                            f"Shared output {out_nm!r} in {src_bucket!r} has incompatible shapes: "
                            f"{model_a_key!r} {shape_a} vs {model_b_key!r} {shape_b}."
                        )
                    shared_output_found = True
                    break
                if shared_output_found:
                    break
            if not shared_output_found:

                def _describe_outputs(pred: PredictionBundle) -> str:
                    parts = [
                        f"{b}={sorted(getattr(pred, b))}"
                        for b in output_buckets
                        if getattr(pred, b)
                    ]
                    return ", ".join(parts) if parts else "none"

                raise ContractViolationError(
                    f"No compatible shared output bucket between {model_a_key!r} "
                    f"({_describe_outputs(pred_a_probe)}) and {model_b_key!r} "
                    f"({_describe_outputs(pred_b_probe)}). Compare adapters that emit the same "
                    "output bucket (e.g., probabilities vs probabilities) and output name."
                )

            # Determine shared 5D/activation layer names only when both expose ACTIVATIONS.
            both_act = (
                ModelCapability.ACTIVATIONS in adapter_a.capabilities()
                and ModelCapability.ACTIVATIONS in adapter_b.capabilities()
            )
            shared_layers: tuple[str, ...] | None = None
            extra_findings: list[Finding] = []
            if both_act:
                try:
                    ex_a = trace_executed_graph(adapter_a, model_in)
                    ex_b = trace_executed_graph(adapter_b, model_in)
                except RuntimeError as exc:
                    raise ContractViolationError(
                        f"Graph tracing failed during model comparison: {exc}"
                    ) from exc
                names_a = [n.module_name for n in ex_a.nodes if n.output_shapes]
                names_b = {n.module_name for n in ex_b.nodes if n.output_shapes}
                common = tuple(dict.fromkeys(nm for nm in names_a if nm in names_b))
                if common:
                    shared_layers = common
                else:
                    extra_findings.append(
                        Finding(
                            code="cka_skipped_no_shared_layers",
                            severity="info",
                            message=(
                                "No shared layer names found across executed graphs; "
                                "compared predictions only without layer CKA."
                            ),
                        )
                    )
            else:
                extra_findings.append(
                    Finding(
                        code="cka_skipped_missing_activations",
                        severity="info",
                        message=(
                            "At least one selected adapter lacks ACTIVATIONS capability; "
                            "compared predictions only without layer CKA."
                        ),
                    )
                )

            # Build a default TargetSpec on the first shared differentiable output so
            # Tab 7 reports numeric target_scalar_a/b and target_delta.
            default_target: TargetSpec | None = None
            for src_bucket in ("probabilities", "logits", "continuous_maps"):
                map_a = getattr(pred_a_probe, src_bucket)
                map_b = getattr(pred_b_probe, src_bucket)
                shared_out = sorted(set(map_a) & set(map_b))
                if shared_out:
                    out_nm = shared_out[0]
                    arr_p = np.asarray(map_a[out_nm])
                    cls_idx = 1 if (arr_p.ndim >= 4 and arr_p.shape[1] >= 2) else None
                    default_target = TargetSpec(
                        output_name=out_nm,
                        source=src_bucket,
                        class_index=cls_idx,
                        reduction="mean",
                    )
                    break

            class _CachedPredictAdapter:
                """Reuse the already-computed PredictionBundle to avoid duplicate forward passes."""

                def __init__(self, inner: ModelAdapter, cached: PredictionBundle) -> None:
                    self._inner = inner
                    self._cached = cached
                    self.spec = inner.spec

                def capabilities(self) -> frozenset[ModelCapability]:
                    return self._inner.capabilities()

                def predict(self, image: Any) -> PredictionBundle:
                    _ = image
                    return self._cached

                def inspect(self, *args: Any, **kwargs: Any) -> Any:
                    return self._inner.inspect(*args, **kwargs)

            try:
                cmp_res = compare_model_adapters(
                    cast(ModelAdapter, _CachedPredictAdapter(adapter_a, pred_a_probe)),
                    cast(ModelAdapter, _CachedPredictAdapter(adapter_b, pred_b_probe)),
                    model_in,
                    target=default_target,
                    layers=shared_layers,
                    max_cka_samples=max_cka_samples,
                )
            except RuntimeError as exc:
                raise ContractViolationError(
                    f"Model comparison failed for {model_a_key!r} vs {model_b_key!r}: {exc}"
                ) from exc
            out = cmp_res.to_dict()
            out["model_a_key"] = model_a_key
            out["model_b_key"] = model_b_key
            out["case_id"] = cid
            out["was_cropped"] = was_cropped
            out["crop_shape"] = list(crop_shape)
            out["max_cka_samples"] = max_cka_samples
            out["findings"] = [
                *out.get("findings", []),
                *(f.to_dict() for f in extra_findings),
            ]
            return out

    def explorer_overview(self, *, case_id: str | None = None) -> dict[str, Any]:
        """Inspect active model architecture streams, executed graph, and slice baseline."""
        with self._lock:
            cid = self._require_imaging_case(case_id)
            bundle = self._session.cases[cid]
            adapter = self.active_adapter
            is_mm = _is_brain_fusion_adapter(adapter)
            branch_present, branch_provenance = _brain_branch_availability(bundle)
            compatible = any(branch_present.values()) if is_mm else True
            if is_mm and not compatible:
                crop_img, _ref, _crop_slices, mid_s = _extract_model_crop(bundle)
                crop_shape = crop_img.geometry.shape
                was_cropped = crop_shape != bundle.image.geometry.shape
                self._replace_session_analysis(
                    case_id=cid,
                    model_spec=adapter.spec,
                    executed_graph=None,
                    ch_diag=None,
                )
                return {
                    "case_id": cid,
                    "model_key": self._active_model_key,
                    "model_spec": adapter.spec.to_dict(),
                    "is_multimodal": self._active_model_key == "multimodal_fusion" or is_mm,
                    "modalities_present": dict(sorted(bundle.modalities_present.items())),
                    "branch_present": branch_present,
                    "branch_provenance": branch_provenance,
                    "branch_simulated": {
                        k: branch_provenance[k] == "synthetic_broadcast_tensor"
                        for k in _BRAIN_FUSION_BRANCHES
                    },
                    "compatible_with_case": False,
                    "active_branches": {k: False for k in _BRAIN_FUSION_BRANCHES},
                    "branch_norms": {k: 0.0 for k in _BRAIN_FUSION_BRANCHES},
                    "cls_probs": None,
                    "crop_shape": list(crop_shape),
                    "was_cropped": was_cropped,
                    "slice_index": mid_s,
                    "max_slice_index": crop_shape[0] - 1,
                    "input_slice": _downsample_map_2d(
                        np.asarray(crop_img.array[mid_s], dtype=np.float32)
                    ),
                    "baseline_prob_slice": None,
                    "baseline_mean_prob": None,
                    "executed_graph": None,
                    "layers": [],
                }
            eff_mods = self._effective_active_modalities(cid, bundle)
            model_in, _geom, _ref, mid_s, was_cropped, crop_shape = self._model_input_for_case(
                bundle, adapter, active_modalities=eff_mods
            )
            pred = adapter.predict(model_in)
            _out_name, _out_source, _cls_idx, prob_vol = _extract_foreground_volume(pred)
            img_arr = np.asarray(
                model_in[0] if isinstance(model_in, np.ndarray) else model_in.array,
                dtype=np.float32,
            )

            layers_meta: list[dict[str, Any]] = []
            graph_dict: dict[str, Any] | None = None
            cls_probs: list[float] | None = None
            branch_norms: dict[str, float] | None = None
            if ModelCapability.ACTIVATIONS in adapter.capabilities():
                ex = trace_executed_graph(adapter, model_in)
                graph_dict = ex.to_dict()
                graph_dict["mermaid"] = ex.to_mermaid()
                for n in ex.nodes:
                    out_shape = list(n.output_shapes[0]) if n.output_shapes else []
                    layers_meta.append(
                        {
                            "node_id": n.node_id,
                            "layer_name": n.module_name,
                            "module_type": n.module_type,
                            "call_index": n.call_index,
                            "param_count": n.param_count,
                            "output_shape": out_shape,
                            "n_channels": out_shape[1] if len(out_shape) >= 2 else 0,
                        }
                    )
                diag_layers = tuple(
                    dict.fromkeys(
                        n.module_name
                        for n in ex.nodes
                        if n.output_shapes and len(n.output_shapes[0]) >= 5
                    )
                )[:4]
                if not diag_layers and ex.nodes:
                    diag_layers = (ex.nodes[-1].module_name,)
                diag = (
                    diagnose_layer_channels(adapter, model_in, layers=diag_layers)
                    if diag_layers
                    else None
                )
                self._replace_session_analysis(
                    case_id=cid,
                    model_spec=adapter.spec,
                    executed_graph=ex,
                    ch_diag=diag,
                )
                mod = getattr(adapter, "module", None)
                if mod is not None and hasattr(mod, "latest_cls_probs"):
                    cls_probs = list(mod.latest_cls_probs)
                    branch_norms = dict(mod.latest_branch_norms)
            else:
                self._replace_session_analysis(
                    case_id=cid,
                    model_spec=adapter.spec,
                    executed_graph=None,
                    ch_diag=None,
                )

            mod_obj = getattr(adapter, "module", None)
            active_branches = (
                dict(mod_obj.active_branches)
                if mod_obj is not None and hasattr(mod_obj, "active_branches")
                else None
            )
            return {
                "case_id": cid,
                "model_key": self._active_model_key,
                "model_spec": adapter.spec.to_dict(),
                "is_multimodal": self._active_model_key == "multimodal_fusion" or is_mm,
                "modalities_present": dict(sorted(bundle.modalities_present.items())),
                "branch_present": branch_present if is_mm else None,
                "branch_provenance": branch_provenance if is_mm else None,
                "branch_simulated": (
                    {
                        k: branch_provenance[k] == "synthetic_broadcast_tensor"
                        for k in _BRAIN_FUSION_BRANCHES
                    }
                    if is_mm
                    else None
                ),
                "compatible_with_case": any(branch_present.values()) if is_mm else True,
                "active_branches": active_branches,
                "branch_norms": branch_norms,
                "cls_probs": cls_probs,
                "crop_shape": list(crop_shape),
                "was_cropped": was_cropped,
                "slice_index": mid_s,
                "max_slice_index": crop_shape[0] - 1,
                "input_slice": _downsample_map_2d(img_arr[mid_s]),
                "baseline_prob_slice": _downsample_map_2d(prob_vol[mid_s]),
                "baseline_mean_prob": float(np.mean(prob_vol)),
                "executed_graph": graph_dict,
                "layers": layers_meta,
            }

    def explorer_layer_maps(
        self,
        case_id: str,
        layer_name: str,
        *,
        slice_index: int | None = None,
        max_channels: int = 16,
    ) -> dict[str, Any]:
        """Extract actual per-channel 2D activation maps from ``layer_name`` at ``slice_index``."""
        with self._lock:
            case_id = self._require_imaging_case(case_id)
            adapter = self.active_adapter
            if ModelCapability.ACTIVATIONS not in adapter.capabilities():
                raise CapabilityError(
                    "activations",
                    adapter.spec.name,
                    f"Model {adapter.spec.name!r} does not support layer activation inspection.",
                )
            bundle = self._session.cases[case_id]
            self._require_multimodal_case_compatible(case_id, bundle, adapter)
            eff_mods = self._effective_active_modalities(case_id, bundle)
            model_in, _geom, _ref, mid_s, _, crop_shape = self._model_input_for_case(
                bundle, adapter, active_modalities=eff_mods
            )
            insp = adapter.inspect(model_in, layers=[layer_name], retain_arrays=True)
            if not insp.activations or insp.activations[0].array is None:
                raise InputError(f"Layer {layer_name!r} yielded no retained activation tensor.")
            act_arr = np.asarray(insp.activations[0].array, dtype=np.float32)
            diag_report = diagnose_layer_channels(adapter, model_in, layers=[layer_name])
            ch_diags = diag_report.layers[0].channels if diag_report.layers else ()

            k = mid_s if slice_index is None else slice_index
            if not (0 <= k < crop_shape[0]):
                raise InputError(f"slice_index {k} out of bounds [0, {crop_shape[0]}).")

            n_ch = min(int(act_arr.shape[1]), max_channels) if act_arr.ndim >= 2 else 0
            maps: list[dict[str, Any]] = []
            for c_idx in range(n_ch):
                cd = ch_diags[c_idx] if c_idx < len(ch_diags) else None
                if act_arr.ndim == 5:
                    sl2d = _downsample_map_2d(act_arr[0, c_idx, min(k, act_arr.shape[2] - 1)])
                elif act_arr.ndim == 2:
                    sl2d = [[float(act_arr[0, c_idx])]]
                else:
                    sl_1ch: NDArray[np.float64] = np.asarray(act_arr[0, c_idx], dtype=np.float64)
                    sl2d = [[float(np.mean(sl_1ch))]]
                sl_mean = float(np.mean(np.asarray(sl2d, dtype=np.float64)))
                maps.append(
                    {
                        "channel_index": c_idx,
                        "mean": cd.mean if cd else sl_mean,
                        "std": cd.std if cd else 0.0,
                        "zero_fraction": cd.zero_fraction if cd else 0.0,
                        "is_dead": cd.is_dead if cd else False,
                        "is_saturated": cd.is_saturated if cd else False,
                        "slice_map": sl2d,
                    }
                )
            return {
                "case_id": case_id,
                "layer_name": layer_name,
                "slice_index": k,
                "shape": list(act_arr.shape),
                "global_min": float(np.min(act_arr)),
                "global_max": float(np.max(act_arr)),
                "channels": maps,
            }

    def explorer_ablate_channels(
        self,
        case_id: str,
        *,
        layer_name: str,
        channels: Sequence[int],
        mode: ChannelAblationMode = "zero",
        slice_index: int | None = None,
    ) -> dict[str, Any]:
        """Run live channel ablation via PyTorch forward hook and return prediction delta maps."""
        with self._lock:
            case_id = self._require_imaging_case(case_id)
            adapter = self.active_adapter
            if ModelCapability.ACTIVATIONS not in adapter.capabilities():
                raise CapabilityError(
                    "activations",
                    adapter.spec.name,
                    f"Model {adapter.spec.name!r} does not support channel ablation.",
                )
            if not channels:
                raise InputError("Select at least one channel to ablate.")
            bundle = self._session.cases[case_id]
            self._require_multimodal_case_compatible(case_id, bundle, adapter)
            eff_mods = self._effective_active_modalities(case_id, bundle)
            model_in, _geom, _ref, mid_s, _, crop_shape = self._model_input_for_case(
                bundle, adapter, active_modalities=eff_mods
            )
            k = mid_s if slice_index is None else slice_index
            if not (0 <= k < crop_shape[0]):
                raise InputError(f"slice_index {k} out of bounds [0, {crop_shape[0]}).")

            base_bundle = adapter.predict(model_in)
            out_name, out_source, class_idx, base_prob = _extract_foreground_volume(base_bundle)
            if out_source == "masks":
                raise UnsupportedInputError(
                    f"Model {adapter.spec.name!r} exposes only boolean masks and cannot be "
                    "targeted by scalar channel ablation."
                )
            raw_out_arr = np.asarray(getattr(base_bundle, out_source)[out_name])
            if raw_out_arr.ndim == 4 and class_idx is None:
                raise UnsupportedInputError(
                    f"Channel ablation requires an explicit channel axis; output {out_name!r} "
                    f"has channel-less 4D shape {raw_out_arr.shape}."
                )

            target = TargetSpec(
                output_name=out_name,
                source=out_source,
                class_index=class_idx,
                reduction="mean",
            )
            ch_group = tuple(sorted({int(c) for c in channels}))
            abl_res = run_channel_ablation(
                adapter,
                model_in,
                layer_name,
                target,
                channels=(ch_group,),
                mode=mode,
                matched_random_controls=2,
                seed=42,
            )

            # Capture the ablated 2D prediction slice using a temporary non-mutating hook.
            torch = importlib.import_module("torch")
            submod = dict(cast(Any, adapter).module.named_modules())[layer_name]

            def _hook(_mod: Any, _inp: tuple[Any, ...], out: Any) -> Any:
                if isinstance(out, torch.Tensor) and out.ndim >= 2:
                    cloned = out.clone()
                    if mode == "zero":
                        cloned[:, list(ch_group)] = 0.0
                    else:
                        dims = (0, *range(2, cloned.ndim))
                        cloned[:, list(ch_group)] = cloned[:, list(ch_group)].mean(
                            dim=dims, keepdim=True
                        )
                    return cloned
                return out

            handle = submod.register_forward_hook(_hook)
            try:
                abl_bundle = adapter.predict(model_in)
            finally:
                handle.remove()

            _abl_name, _abl_src, _abl_cls, abl_prob = _extract_foreground_volume(
                abl_bundle, preferred_name=out_name
            )
            diff_2d = abl_prob[k] - base_prob[k]
            entry = abl_res.entries[0]
            return {
                "case_id": case_id,
                "layer_name": layer_name,
                "channels": list(ch_group),
                "mode": mode,
                "slice_index": k,
                "target_source": out_source,
                "slice_source": "probabilities",
                "baseline_scalar": entry.ablated_scalar - entry.target_delta,
                "intervened_scalar": entry.ablated_scalar,
                "target_delta": entry.target_delta,
                "control_delta_mean": entry.control_delta_mean,
                "delta_vs_control": entry.delta_vs_control,
                "baseline_prob_slice": _downsample_map_2d(base_prob[k]),
                "intervened_prob_slice": _downsample_map_2d(abl_prob[k]),
                "diff_slice": _downsample_map_2d(diff_2d),
            }

    def explorer_occlude_region(
        self,
        case_id: str,
        *,
        s: int,
        r: int,
        c: int,
        radius: int = 3,
        fill_value: float = -1000.0,
    ) -> dict[str, Any]:
        """Run a localized 3D spherical input occlusion intervention and return slice deltas.

        Parameters
        ----------
        case_id : str
            Identifier of the loaded Studio case.
        s, r, c : int
            Occlusion sphere center in ``(slice, row, column)`` voxel indices. When
            ``was_cropped=True`` (volumes exceeding the live CPU voxel budget), these
            coordinates refer to cropped model-input coordinates and are clamped to
            ``[0, crop_shape[i] - 1]``.
        radius : int, optional
            Sphere radius in voxels (must lie in ``[1, 24]``), by default ``3``.
        fill_value : float, optional
            Replacement intensity inside the sphere in the active image's intensity units
            (default ``-1000.0``, e.g., air in HU).
        """
        with self._lock:
            case_id = self._require_imaging_case(case_id)
            if radius < 1 or radius > 24:
                raise ContractViolationError(f"Occlusion radius must be in [1, 24], got {radius}.")
            bundle = self._session.cases[case_id]
            adapter = self.active_adapter
            self._require_multimodal_case_compatible(case_id, bundle, adapter)
            eff_mods = self._effective_active_modalities(case_id, bundle)
            model_in, geom, _ref, _, _was_cropped, crop_shape = self._model_input_for_case(
                bundle, adapter, active_modalities=eff_mods
            )
            ks = min(crop_shape[0] - 1, max(0, s))
            kr = min(crop_shape[1] - 1, max(0, r))
            kc = min(crop_shape[2] - 1, max(0, c))

            zz, yy, xx = np.meshgrid(
                np.arange(crop_shape[0], dtype=np.float32),
                np.arange(crop_shape[1], dtype=np.float32),
                np.arange(crop_shape[2], dtype=np.float32),
                indexing="ij",
            )
            mask = ((zz - ks) ** 2 + (yy - kr) ** 2 + (xx - kc) ** 2) <= float(radius) ** 2

            base_bundle = adapter.predict(model_in)
            out_name, _base_src, _base_cls, base_prob = _extract_foreground_volume(base_bundle)
            if base_prob.shape != crop_shape:
                raise ContractViolationError(
                    f"Adapter output {out_name!r} shape {base_prob.shape} does not match "
                    f"input shape {crop_shape}."
                )

            occ_in: SpatialImage | NDArray[np.float32]
            if isinstance(model_in, np.ndarray):
                occ_arr_np = np.array(model_in, dtype=np.float32, copy=True)
                occ_arr_np[:, mask] = float(fill_value)
                occ_in = occ_arr_np
                occ_slice_arr = occ_arr_np[0, ks]
            else:
                occ_arr = np.asarray(model_in.array, dtype=np.float32).copy()
                occ_arr[mask] = float(fill_value)
                occ_in = SpatialImage(
                    array=occ_arr,
                    geometry=geom,
                    intensity_unit=model_in.intensity_unit,
                )
                occ_slice_arr = occ_arr[ks]

            occ_bundle = adapter.predict(occ_in)
            _occ_name, _occ_src, _occ_cls, occ_prob = _extract_foreground_volume(
                occ_bundle, preferred_name=out_name
            )
            if occ_prob.shape != crop_shape:
                raise ContractViolationError(
                    f"Occluded output shape {occ_prob.shape} does not match input shape "
                    f"{crop_shape}."
                )

            b_scalar = float(np.mean(base_prob))
            o_scalar = float(np.mean(occ_prob))
            return {
                "case_id": case_id,
                "center": [ks, kr, kc],
                "radius": radius,
                "fill_value": fill_value,
                "baseline_scalar": b_scalar,
                "intervened_scalar": o_scalar,
                "target_delta": o_scalar - b_scalar,
                "occluded_input_slice": _downsample_map_2d(occ_slice_arr),
                "baseline_prob_slice": _downsample_map_2d(base_prob[ks]),
                "intervened_prob_slice": _downsample_map_2d(occ_prob[ks]),
                "diff_slice": _downsample_map_2d(occ_prob[ks] - base_prob[ks]),
            }

    def explorer_multimodal_probe(
        self,
        case_id: str,
        *,
        active_modalities: Mapping[str, bool],
    ) -> dict[str, Any]:
        """Toggle multimodal encoder branches live to probe fusion & dual-head response."""
        with self._lock:
            case_id = self._require_imaging_case(case_id)
            adapter = self.active_adapter
            if ModelCapability.ACTIVATIONS not in adapter.capabilities() or not hasattr(
                getattr(adapter, "module", None), "active_branches"
            ):
                raise CapabilityError(
                    "multimodal_branches",
                    adapter.spec.name,
                    "Switch to `multimodal_fusion` model in Tab 1 to probe multimodal branches.",
                )
            bundle = self._session.cases[case_id]
            branch_present = self._require_multimodal_case_compatible(case_id, bundle, adapter)
            assert branch_present is not None

            for raw_k, raw_v in cast(Mapping[Any, Any], active_modalities).items():
                if not isinstance(raw_k, str):
                    raise InputError("Keys in active_modalities must be strings.")
                if not isinstance(raw_v, bool):
                    raise InputError(
                        f"active_modalities[{raw_k!r}] must be a bool, got {type(raw_v).__name__}."
                    )

            unknown_branches = sorted(set(active_modalities) - set(_BRAIN_FUSION_BRANCHES))
            if unknown_branches:
                raise InputError(
                    f"Unknown multimodal branch(es) {unknown_branches}; expected subset of "
                    f"{list(_BRAIN_FUSION_BRANCHES)}."
                )

            current = self._effective_active_modalities(case_id, bundle)
            requested: dict[str, bool] = {}
            for k in _BRAIN_FUSION_BRANCHES:
                if k in active_modalities:
                    want_on = active_modalities[k]
                    if want_on and not branch_present[k]:
                        raise InputError(
                            f"Cannot enable absent modality branch {k!r} for case {case_id!r}."
                        )
                    requested[k] = want_on
                else:
                    requested[k] = bool(current[k] and branch_present[k])

            full_in, _g, _r, mid_s, _, _ = self._model_input_for_case(
                bundle, adapter, active_modalities=branch_present
            )
            full_pred = adapter.predict(full_in)
            mod = cast(Any, adapter).module
            full_vec = np.asarray(mod.latest_fusion_vec, dtype=np.float64)
            full_cls = [float(v) for v in mod.latest_cls_probs]
            full_name, _full_src, _full_cls, full_prob32 = _extract_foreground_volume(full_pred)
            full_prob: NDArray[np.float64] = np.asarray(full_prob32, dtype=np.float64)

            sub_in, _, _, _, _, _ = self._model_input_for_case(
                bundle, adapter, active_modalities=requested
            )
            sub_pred = adapter.predict(sub_in)
            sub_vec = np.asarray(mod.latest_fusion_vec, dtype=np.float64)
            sub_cls = [float(v) for v in mod.latest_cls_probs]
            sub_norms = {str(k): float(v) for k, v in mod.latest_branch_norms.items()}
            _sub_name, _sub_src, _sub_cls, sub_prob32 = _extract_foreground_volume(
                sub_pred, preferred_name=full_name
            )
            sub_prob: NDArray[np.float64] = np.asarray(sub_prob32, dtype=np.float64)
            diff_vol: NDArray[np.float64] = sub_prob - full_prob
            self._active_modalities_by_case[case_id] = dict(mod.active_branches)

            return {
                "case_id": case_id,
                "active_branches": dict(mod.active_branches),
                "branch_norms": sub_norms,
                "fusion_l2_shift": float(np.linalg.norm(sub_vec - full_vec)),
                "baseline_recurrence_prob": float(full_cls[1]),
                "intervened_recurrence_prob": float(sub_cls[1]),
                "recurrence_prob_delta": float(sub_cls[1] - full_cls[1]),
                "baseline_mean_seg_prob": float(np.mean(full_prob)),
                "intervened_mean_seg_prob": float(np.mean(sub_prob)),
                "seg_prob_delta": float(np.mean(diff_vol)),
                "slice_index": mid_s,
                "baseline_prob_slice": _downsample_map_2d(full_prob[mid_s]),
                "intervened_prob_slice": _downsample_map_2d(sub_prob[mid_s]),
                "diff_slice": _downsample_map_2d(sub_prob[mid_s] - full_prob[mid_s]),
            }

    @staticmethod
    def _stratified_split_indices(
        y_arr: NDArray[np.int64],
        *,
        patient_ids: Sequence[str] | None = None,
        seed: int = 42,
    ) -> tuple[NDArray[np.int64], NDArray[np.int64]] | None:
        """Return deterministic patient-grouped (fit_idx, eval_idx) arrays for binary labels."""
        if patient_ids is not None:
            from pynumbra.core.splits import CaseRecord, group_split_cases

            if len(patient_ids) != int(y_arr.size):
                return None
            if (
                len({str(p) for p in patient_ids}) < 4
                or int(np.count_nonzero(y_arr == 1)) < 4
                or int(np.count_nonzero(y_arr == 0)) < 4
            ):
                return None
            by_pat: dict[str, list[int]] = {}
            for i, pid in enumerate(patient_ids):
                by_pat.setdefault(str(pid), []).append(int(y_arr[i]))
            p_labels: dict[str, int] = {
                pid: (1 if sum(ys) * 2 >= len(ys) else 0) for pid, ys in by_pat.items()
            }
            can_stratify = len(set(p_labels.values())) >= 2
            records = [
                CaseRecord(
                    case_id=f"R_{i:04d}", patient_id=str(patient_ids[i]), label=int(y_arr[i])
                )
                for i in range(int(y_arr.size))
            ]
            sa = group_split_cases(
                records,
                train_fraction=0.5,
                val_fraction=0.0,
                test_fraction=0.5,
                seed=seed,
                stratify=can_stratify,
                patient_stratify_labels=(p_labels if can_stratify else None),
            )
            fit_idx = np.sort(np.asarray([int(r.case_id[2:]) for r in sa.train], dtype=np.int64))
            ev_idx = np.sort(np.asarray([int(r.case_id[2:]) for r in sa.test], dtype=np.int64))
            fit_pats = {str(patient_ids[int(i)]) for i in fit_idx}
            ev_pats = {str(patient_ids[int(i)]) for i in ev_idx}
            if (
                len(fit_pats) < 2
                or len(ev_pats) < 2
                or np.unique(y_arr[fit_idx]).size < 2
                or np.unique(y_arr[ev_idx]).size < 2
            ):
                return None
            return fit_idx, ev_idx

        pos = np.flatnonzero(y_arr == 1)
        neg = np.flatnonzero(y_arr == 0)
        if pos.size < 4 or neg.size < 4:
            return None
        rng_s = np.random.default_rng(seed)
        pos_perm = rng_s.permutation(pos)
        neg_perm = rng_s.permutation(neg)
        p_cut = pos_perm.size // 2
        n_cut = neg_perm.size // 2
        fit_idx = np.sort(np.concatenate([pos_perm[:p_cut], neg_perm[:n_cut]]))
        ev_idx = np.sort(np.concatenate([pos_perm[p_cut:], neg_perm[n_cut:]]))
        return fit_idx, ev_idx

    def _compute_tabular_reliability_panels(
        self,
        audit_data: Mapping[str, Any],
        *,
        panel_sources: dict[str, str],
        unavailable_reasons: dict[str, str],
    ) -> dict[str, Any]:
        """Compute real audit panels from a pseudonymized tabular cohort payload."""
        from pynumbra.analysis.signal_audit import audit_feature_signals
        from pynumbra.analysis.uncertainty import (
            calibration_metrics,
            fit_probability_recalibrator,
            selective_classification_curve,
        )
        from pynumbra.evaluation.cohort_integrity import audit_cohort_integrity
        from pynumbra.evaluation.decision import evaluate_survival_decision_curve
        from pynumbra.evaluation.survival import (
            compute_integrated_brier_score,
            evaluate_site_survival,
            evaluate_survival_calibration,
            fit_survival_recalibrator,
        )

        out: dict[str, Any] = {
            "signal_audit": None,
            "calibration_tripod": None,
            "selective_classification": None,
            "cohort_integrity": None,
            "survival_parity": None,
        }

        raw_pids = audit_data.get("patient_ids")
        if not isinstance(raw_pids, list) or not raw_pids:
            unavailable_reasons["cohort_integrity"] = (
                "Not computed for loaded real session: missing pseudonymized patient_ids."
            )
            return out
        patient_ids = [str(p) for p in cast(list[Any], raw_pids)]
        n_rows = len(patient_ids)

        raw_sites = audit_data.get("site_ids")
        has_real_sites = False
        site_ids: list[str] | None = None
        if isinstance(raw_sites, list) and len(cast(list[Any], raw_sites)) == n_rows:
            site_ids = [
                str(s).strip() if s is not None and str(s).strip() else "MISSING"
                for s in cast(list[Any], raw_sites)
            ]
            has_real_sites = len(set(site_ids)) >= 2

        raw_fnames = audit_data.get("feature_names")
        raw_fvals = audit_data.get("feature_values")
        feat_names: list[str] = []
        feat_map: dict[str, list[float | None]] = {}
        feat_matrix: NDArray[np.float64] | None = None
        if (
            isinstance(raw_fnames, list)
            and isinstance(raw_fvals, list)
            and len(cast(list[Any], raw_fvals)) == n_rows
        ):
            feat_names = [str(fn) for fn in cast(list[Any], raw_fnames)]
            rows_f: list[list[float]] = []
            for fn in feat_names:
                feat_map[fn] = []
            valid_matrix = bool(feat_names)
            for row in cast(list[Any], raw_fvals):
                if not isinstance(row, list) or len(cast(list[Any], row)) != len(feat_names):
                    valid_matrix = False
                    break
                parsed_row: list[float] = []
                for j, cell in enumerate(cast(list[Any], row)):
                    if cell is None or isinstance(cell, bool):
                        feat_map[feat_names[j]].append(None)
                        parsed_row.append(float("nan"))
                    elif isinstance(cell, (int, float)) and math.isfinite(float(cell)):
                        fval = float(cell)
                        feat_map[feat_names[j]].append(fval)
                        parsed_row.append(fval)
                    else:
                        feat_map[feat_names[j]].append(None)
                        parsed_row.append(float("nan"))
                rows_f.append(parsed_row)
            if valid_matrix and rows_f:
                feat_matrix = np.asarray(rows_f, dtype=np.float64)

        raw_labels = audit_data.get("labels")
        labels_list: list[int | None] | None = None
        y_int_arr: NDArray[np.int64] | None = None
        has_binary_both = False
        if isinstance(raw_labels, list) and len(cast(list[Any], raw_labels)) == n_rows:
            parsed_l: list[int | None] = []
            all_valid_bin = True
            for lv in cast(list[Any], raw_labels):
                if lv is None:
                    parsed_l.append(None)
                    all_valid_bin = False
                elif isinstance(lv, bool) or (
                    isinstance(lv, (int, float)) and math.isfinite(float(lv)) and lv in (0, 1)
                ):
                    parsed_l.append(int(lv))
                else:
                    parsed_l.append(None)
                    all_valid_bin = False
            labels_list = parsed_l
            if all_valid_bin:
                y_int_arr = np.asarray([int(v or 0) for v in parsed_l], dtype=np.int64)
                has_binary_both = bool(np.unique(y_int_arr).size == 2)

        raw_scores = audit_data.get("scores")
        scores_arr: NDArray[np.float64] | None = None
        scores_in_unit = False
        if isinstance(raw_scores, list) and len(cast(list[Any], raw_scores)) == n_rows:
            s_vals: list[float] = []
            ok_s = True
            for sv in cast(list[Any], raw_scores):
                if (
                    isinstance(sv, bool)
                    or not isinstance(sv, (int, float))
                    or not math.isfinite(float(sv))
                ):
                    ok_s = False
                    break
                s_vals.append(float(sv))
            if ok_s:
                scores_arr = np.asarray(s_vals, dtype=np.float64)
                scores_in_unit = bool(np.all((scores_arr >= 0.0) & (scores_arr <= 1.0)))

        # Real cohort integrity audit
        try:
            coh_labels: list[int] | None = (
                [int(v) for v in y_int_arr.tolist()] if y_int_arr is not None else None
            )
            coh_rep = audit_cohort_integrity(
                patient_ids=patient_ids,
                site_ids=site_ids,
                features=feat_map if feat_map else None,
                labels=coh_labels,
            )
            out["cohort_integrity"] = coh_rep.to_dict()
            panel_sources["cohort_integrity"] = "session_data"
        except PyNumbraError as exc:
            unavailable_reasons["cohort_integrity"] = f"Could not run cohort integrity: {exc}"

        # Real signal audit (requires binary labels with both classes, >=2 sites, numeric features)
        if (
            y_int_arr is not None
            and has_binary_both
            and has_real_sites
            and site_ids is not None
            and feat_matrix is not None
        ):
            try:
                sig_tbl = FeatureTable(
                    values=feat_matrix,
                    feature_names=tuple(feat_names),
                    sample_ids=tuple(f"CASE_{i:04d}" for i in range(n_rows)),
                    patient_ids=tuple(patient_ids),
                    modality="tabular_session",
                )
                sig_res = audit_feature_signals(
                    sig_tbl,
                    y_int_arr,
                    site_ids,
                    feature_groups={"all": sig_tbl.feature_names},
                    min_site_samples=max(2, min(15, n_rows // 4)),
                    min_stratum_samples=max(2, min(10, n_rows // 8)),
                    n_bootstrap=400,
                    seed=42,
                )
                out["signal_audit"] = sig_res.to_dict()
                panel_sources["signal_audit"] = "session_data"
            except PyNumbraError as exc:
                unavailable_reasons["signal_audit"] = f"Signal audit unavailable: {exc}"
        else:
            missing_sig: list[str] = []
            if labels_list is None or not has_binary_both:
                missing_sig.append("binary label_col (both 0 and 1)")
            if not has_real_sites:
                missing_sig.append("subgroup/site column with >= 2 values")
            if feat_matrix is None:
                missing_sig.append("numeric feature columns")
            unavailable_reasons["signal_audit"] = (
                "Not computed for loaded real session: requires " + ", ".join(missing_sig) + "."
            )

        # Real calibration & selective classification (requires binary labels + scores in [0, 1])
        if y_int_arr is not None and has_binary_both and scores_arr is not None and scores_in_unit:
            split = self._stratified_split_indices(y_int_arr, patient_ids=patient_ids, seed=42)
            if split is not None:
                fit_idx, ev_idx = split
                try:
                    raw_cal = calibration_metrics(
                        scores_arr[ev_idx],
                        y_int_arr[ev_idx],
                        n_bins=min(4, max(2, int(ev_idx.size // 4))),
                    )
                    recal = fit_probability_recalibrator(
                        scores_arr[fit_idx], y_int_arr[fit_idx], method="platt"
                    )
                    post_p = recal.transform(scores_arr[ev_idx])
                    post_cal = calibration_metrics(
                        post_p, y_int_arr[ev_idx], n_bins=min(4, max(2, int(ev_idx.size // 4)))
                    )
                    unc_sel = 1.0 - np.abs(post_p - 0.5) * 2.0
                    sel_res = selective_classification_curve(
                        y_int_arr[ev_idx],
                        post_p,
                        uncertainties=unc_sel,
                        coverages=(1.0, 0.75, 0.5),
                    )
                    out["calibration_tripod"] = {
                        "raw": raw_cal.to_dict(),
                        "recalibrator": recal.to_dict(),
                        "recalibrated": post_cal.to_dict(),
                        "split_mode": "patient_grouped_50_50_seed_42",
                    }
                    out["selective_classification"] = sel_res.to_dict()
                    panel_sources["calibration_tripod"] = "session_data"
                    panel_sources["selective_classification"] = "session_data"
                except PyNumbraError as exc:
                    unavailable_reasons["calibration_tripod"] = (
                        f"Calibration audit unavailable: {exc}"
                    )
                    unavailable_reasons["selective_classification"] = (
                        f"Selective classification unavailable: {exc}"
                    )
            else:
                msg = (
                    "Not computed for loaded real session: insufficient unique patients or "
                    "binary classes for patient-grouped out-of-sample recalibration split."
                )
                unavailable_reasons["calibration_tripod"] = msg
                unavailable_reasons["selective_classification"] = msg
        else:
            msg_cal = (
                "Not computed for loaded real session: requires binary label_col (0/1) "
                "and probability score_col in [0, 1]."
            )
            unavailable_reasons["calibration_tripod"] = msg_cal
            unavailable_reasons["selective_classification"] = msg_cal

        # Real survival parity (requires event_times, event_observed, and explicit
        # horizon-labeled survival probabilities; never fabricates horizons or converts
        # unlabeled binary scores into survival probabilities).
        raw_times = audit_data.get("event_times")
        raw_events = audit_data.get("event_observed")
        raw_surv_map = audit_data.get("survival_probs_by_horizon")
        if (
            isinstance(raw_times, list)
            and isinstance(raw_events, list)
            and len(cast(list[Any], raw_times)) == n_rows
            and len(cast(list[Any], raw_events)) == n_rows
            and isinstance(raw_surv_map, Mapping)
            and len(cast(Mapping[Any, Any], raw_surv_map)) >= 1
        ):
            try:
                t_arr = np.asarray([float(v) for v in cast(list[Any], raw_times)], dtype=np.float64)
                e_arr = np.asarray([int(v) for v in cast(list[Any], raw_events)], dtype=np.int64)
                parsed_horizons: dict[float, NDArray[np.float64]] = {}
                for h_raw, p_raw in cast(Mapping[Any, Any], raw_surv_map).items():
                    h_val = float(h_raw)
                    if not math.isfinite(h_val) or h_val <= 0.0:
                        raise InputError(f"Invalid survival horizon {h_raw!r}; must be finite > 0.")
                    if not isinstance(p_raw, list) or len(cast(list[Any], p_raw)) != n_rows:
                        raise InputError(
                            f"Survival probabilities for horizon {h_raw!r} must align with n_rows."
                        )
                    p_arr = np.asarray([float(v) for v in cast(list[Any], p_raw)], dtype=np.float64)
                    if not bool(np.all(np.isfinite(p_arr) & (p_arr >= 0.0) & (p_arr <= 1.0))):
                        raise InputError(
                            f"Survival probabilities for horizon {h_raw!r} must lie in [0, 1]."
                        )
                    parsed_horizons[h_val] = p_arr
                sorted_h = sorted(parsed_horizons.keys())
                valid_s = np.isfinite(t_arr) & (t_arr >= 0.0) & np.isin(e_arr, [0, 1])
                if (
                    int(np.count_nonzero(valid_s)) >= 10
                    and int(np.count_nonzero(e_arr[valid_s])) >= 2
                ):
                    idx_v = np.flatnonzero(valid_s)
                    tv = t_arr[idx_v]
                    ev = e_arr[idx_v]
                    pids_v = [patient_ids[int(i)] for i in idx_v]
                    horizon = sorted_h[len(sorted_h) // 2]
                    sv_primary = parsed_horizons[horizon][idx_v]
                    horizons_v = {h: parsed_horizons[h][idx_v] for h in sorted_h}
                    rv = (
                        scores_arr[idx_v]
                        if scores_arr is not None
                        else np.clip(1.0 - sv_primary, 0.0, 1.0)
                    )
                    s_split = self._stratified_split_indices(ev, patient_ids=pids_v, seed=42)
                    if s_split is not None:
                        sf_idx, se_idx = s_split
                        s_recal = fit_survival_recalibrator(
                            tv[sf_idx],
                            ev[sf_idx],
                            sv_primary[sf_idx],
                            horizon,
                            method="slope_intercept",
                        )
                        sv_ev_cal = s_recal.transform(sv_primary[se_idx])
                        surv_raw = evaluate_survival_calibration(
                            tv[se_idx], ev[se_idx], sv_primary[se_idx], horizon, n_bins=3
                        )
                        surv_post = evaluate_survival_calibration(
                            tv[se_idx], ev[se_idx], sv_ev_cal, horizon, n_bins=3
                        )
                        ibs_payload: dict[str, Any] | None = None
                        if len(sorted_h) >= 2:
                            ibs_raw = compute_integrated_brier_score(
                                tv[se_idx],
                                ev[se_idx],
                                {h: horizons_v[h][se_idx] for h in sorted_h},
                            )
                            ibs_payload = ibs_raw.to_dict()
                        site_surv_payload: dict[str, Any] | None = None
                        if has_real_sites and site_ids is not None:
                            sites_v = [site_ids[int(i)] for i in idx_v]
                            site_surv = evaluate_site_survival(
                                tv,
                                ev,
                                rv,
                                sites_v,
                                patient_ids=pids_v,
                                survival_probs_by_horizon=horizons_v,
                                n_bootstrap=80,
                                seed=42,
                            )
                            site_surv_payload = site_surv.to_dict()
                        surv_dca = evaluate_survival_decision_curve(
                            tv[se_idx], ev[se_idx], 1.0 - sv_ev_cal, horizon
                        )
                        out["survival_parity"] = {
                            "horizon": horizon,
                            "split_mode": "patient_grouped_50_50_seed_42",
                            "calibration_raw": surv_raw.to_dict(),
                            "recalibrator": s_recal.to_dict(),
                            "calibration_recalibrated": surv_post.to_dict(),
                            "ibs_raw": ibs_payload,
                            "site_survival": site_surv_payload,
                            "survival_dca": surv_dca.to_dict(),
                        }
                        panel_sources["survival_parity"] = "session_data"
                    else:
                        unavailable_reasons["survival_parity"] = (
                            "Not computed for loaded real session: insufficient unique patients "
                            "or events/censored cases for patient-grouped survival recalibration "
                            "split."
                        )
                else:
                    unavailable_reasons["survival_parity"] = (
                        "Not computed for loaded real session: requires >= 10 valid survival "
                        "rows with >= 2 events."
                    )
            except (PyNumbraError, ValueError, TypeError) as exc:
                unavailable_reasons["survival_parity"] = f"Survival parity unavailable: {exc}"
        else:
            unavailable_reasons["survival_parity"] = (
                "Not computed for loaded real session: requires explicit horizon-labeled "
                "survival probabilities (no binary score -> survival conversion or synthetic "
                "horizon fabrication)."
            )

        return out

    def reliability_audit_payload(
        self,
        *,
        include_demo_examples: bool = False,
    ) -> dict[str, Any]:
        """Compute live ADR-0021/0022/0023/0024 and UC-004/005/006 audit payloads in Python.

        All calculations run strictly in the Python engine (zero frontend math).
        Real sessions compute only panels backed by actual loaded session data and mark
        unlinked panels explicitly unavailable instead of substituting synthetic fixtures.
        Synthetic reference fixtures are emitted only on built-in synthetic demos or when
        ``include_demo_examples=True`` is explicitly requested, and every fixture-backed
        panel is disclosed via ``fixture_backed_panels`` and ``is_synthetic_demo``.
        """
        from pynumbra.analysis.attribution import (
            compare_attribution_randomization,
            compare_faithfulness_baselines,
            summarize_attribution_by_roi,
        )
        from pynumbra.analysis.interventions import (
            evaluate_perturbation_stability,
            perturb_mask_mm,
        )
        from pynumbra.analysis.signal_audit import audit_feature_signals
        from pynumbra.analysis.uncertainty import (
            calibration_metrics,
            fit_probability_recalibrator,
            selective_classification_curve,
        )
        from pynumbra.core.nomenclature import audit_tg263_names
        from pynumbra.core.radiobiology import compute_bed, compute_eqd2
        from pynumbra.evaluation.cohort_integrity import audit_cohort_integrity
        from pynumbra.evaluation.decision import evaluate_survival_decision_curve
        from pynumbra.evaluation.dose import compute_gamma_index
        from pynumbra.evaluation.survival import (
            compute_integrated_brier_score,
            evaluate_site_survival,
            evaluate_survival_calibration,
            fit_survival_recalibrator,
        )

        with self._lock:
            session = self._session
            is_demo = bool(session.is_synthetic_demo)
            dvh_names = sorted(session.dvh_curves.keys())
            all_bundles = list(session.cases.values())
            first_bundle = all_bundles[0] if all_bundles else None
            tabular_cohort = session.tabular_payload()

        use_fixtures = is_demo or include_demo_examples
        panel_sources: dict[str, str] = {}
        unavailable_reasons: dict[str, str] = {}
        fixture_backed_panels: list[str] = []

        signal_audit_dict: dict[str, Any] | None = None
        calibration_tripod_dict: dict[str, Any] | None = None
        selective_cls_dict: dict[str, Any] | None = None
        attr_sanity_dict: dict[str, Any] | None = None
        faith_baselines_dict: dict[str, Any] | None = None
        roi_attr_dict: dict[str, Any] | None = None
        survival_parity_dict: dict[str, Any] | None = None
        cohort_integrity_dict: dict[str, Any] | None = None

        # On real tabular sessions, always compute real cohort-backed panels first
        # (even when include_demo_examples=True, only unavailable panels are filled with fixtures).
        if not is_demo and tabular_cohort is not None:
            raw_audit_data = tabular_cohort.get("audit_data")
            if isinstance(raw_audit_data, Mapping):
                tab_res = self._compute_tabular_reliability_panels(
                    cast(Mapping[str, Any], raw_audit_data),
                    panel_sources=panel_sources,
                    unavailable_reasons=unavailable_reasons,
                )
                signal_audit_dict = tab_res["signal_audit"]
                calibration_tripod_dict = tab_res["calibration_tripod"]
                selective_cls_dict = tab_res["selective_classification"]
                cohort_integrity_dict = tab_res["cohort_integrity"]
                survival_parity_dict = tab_res["survival_parity"]
            else:
                msg_no_audit = (
                    "Not computed for loaded real session: cohort lacks embedded audit_data."
                )
                for p_key in (
                    "signal_audit",
                    "calibration_tripod",
                    "selective_classification",
                    "cohort_integrity",
                    "survival_parity",
                ):
                    unavailable_reasons[p_key] = msg_no_audit
            unavailable_reasons["attribution_sanity"] = (
                "Not computed for loaded real tabular session (requires model attributions)."
            )
            unavailable_reasons["faithfulness_baselines"] = (
                "Not computed for loaded real tabular session (requires model attributions)."
            )
            unavailable_reasons["roi_attribution"] = (
                "Not computed for loaded real tabular session (requires spatial masks)."
            )

        if use_fixtures:
            # 1. ADR-0022 Label-conditioned signal audit (synthetic multi-site demo with BH-FDR)
            if signal_audit_dict is None:
                rng = np.random.default_rng(42)
                n_sig = 80
                sites_sig = np.array(["site_a"] * 40 + ["site_b"] * 40)
                y_sig = np.array([0] * 20 + [1] * 20 + [0] * 20 + [1] * 20, dtype=np.int64)
                bio = y_sig * 1.45 + rng.normal(0.0, 0.75, size=n_sig)
                shortcut = (sites_sig == "site_b").astype(np.float64) * 2.4 + rng.normal(
                    0.0, 0.55, size=n_sig
                )
                null_f = rng.normal(0.0, 1.0, size=n_sig)
                sig_tbl = FeatureTable(
                    values=np.column_stack([bio, shortcut, null_f]),
                    feature_names=("bio_signal", "scanner_shift", "null_noise"),
                    sample_ids=tuple(f"S_{i:03d}" for i in range(n_sig)),
                    patient_ids=tuple(f"P_{i:03d}" for i in range(n_sig)),
                    modality="synthetic_demo",
                )
                sig_res = audit_feature_signals(
                    sig_tbl,
                    y_sig,
                    sites_sig,
                    feature_groups={"all": sig_tbl.feature_names},
                    n_bootstrap=400,
                    seed=42,
                )
                signal_audit_dict = sig_res.to_dict()
                panel_sources["signal_audit"] = "synthetic_reference_fixture"
                fixture_backed_panels.append("signal_audit")
                unavailable_reasons.pop("signal_audit", None)

            # 2. ADR-0023 TRIPOD+AI calibration (O/E, CITL, slope, raw vs recal) + abstention
            if calibration_tripod_dict is None or selective_cls_dict is None:
                cal_fit_p = np.array(
                    [0.12, 0.19, 0.28, 0.41, 0.56, 0.68, 0.77, 0.88, 0.22, 0.64, 0.82, 0.91]
                )
                cal_fit_y = np.array([0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 1, 1], dtype=np.int64)
                cal_ev_p = np.array(
                    [0.15, 0.27, 0.39, 0.52, 0.63, 0.74, 0.85, 0.93, 0.33, 0.48, 0.71, 0.89]
                )
                cal_ev_y = np.array([0, 0, 0, 1, 0, 1, 1, 1, 0, 0, 1, 1], dtype=np.int64)
                raw_cal = calibration_metrics(cal_ev_p, cal_ev_y, n_bins=4)
                recal = fit_probability_recalibrator(cal_fit_p, cal_fit_y, method="platt")
                post_p = recal.transform(cal_ev_p)
                post_cal = calibration_metrics(post_p, cal_ev_y, n_bins=4)
                unc_sel = 1.0 - np.abs(post_p - 0.5) * 2.0
                sel_res = selective_classification_curve(
                    cal_ev_y, post_p, uncertainties=unc_sel, coverages=(1.0, 0.75, 0.5)
                )
                if calibration_tripod_dict is None:
                    calibration_tripod_dict = {
                        "raw": raw_cal.to_dict(),
                        "recalibrator": recal.to_dict(),
                        "recalibrated": post_cal.to_dict(),
                    }
                    panel_sources["calibration_tripod"] = "synthetic_reference_fixture"
                    fixture_backed_panels.append("calibration_tripod")
                    unavailable_reasons.pop("calibration_tripod", None)
                if selective_cls_dict is None:
                    selective_cls_dict = sel_res.to_dict()
                    panel_sources["selective_classification"] = "synthetic_reference_fixture"
                    fixture_backed_panels.append("selective_classification")
                    unavailable_reasons.pop("selective_classification", None)

            # 3. ADR-0024 Attribution sanity + deletion/insertion baseline sensitivity + ROI
            if attr_sanity_dict is None or faith_baselines_dict is None or roi_attr_dict is None:
                g_rng = np.random.default_rng(7)
                x_toy = g_rng.normal(0.0, 1.0, size=(8, 8, 8)).astype(np.float32)
                w_toy = np.zeros_like(x_toy)
                w_toy[2:6, 2:6, 2:6] = 1.0
                attr_trained = (w_toy * x_toy).astype(np.float64)
                attr_rand = (g_rng.normal(0.0, 0.1, size=x_toy.shape)).astype(np.float64)
                attr_sanity = compare_attribution_randomization(
                    attr_trained, attr_rand, input_array=x_toy, control_name="cascading_demo"
                )
                faith_cmp = compare_faithfulness_baselines(
                    lambda arr: float(np.sum(arr * w_toy)),
                    x_toy,
                    attr_trained,
                    baselines=("zero", "mean", "noise", "blur"),
                    fractions=(0.10, 0.25, 0.50),
                    n_random_trials=4,
                    seed=7,
                )
                roi_mask = w_toy > 0.5
                roi_attr = summarize_attribution_by_roi(
                    attr_trained, {"target_roi": roi_mask, "background": ~roi_mask}
                )
                if attr_sanity_dict is None:
                    attr_sanity_dict = attr_sanity.to_dict()
                    panel_sources["attribution_sanity"] = "synthetic_reference_fixture"
                    fixture_backed_panels.append("attribution_sanity")
                    unavailable_reasons.pop("attribution_sanity", None)
                if faith_baselines_dict is None:
                    faith_baselines_dict = faith_cmp.to_dict()
                    panel_sources["faithfulness_baselines"] = "synthetic_reference_fixture"
                    fixture_backed_panels.append("faithfulness_baselines")
                    unavailable_reasons.pop("faithfulness_baselines", None)
                if roi_attr_dict is None:
                    roi_attr_dict = roi_attr.to_dict()
                    panel_sources["roi_attribution"] = "synthetic_reference_fixture"
                    fixture_backed_panels.append("roi_attribution")
                    unavailable_reasons.pop("roi_attribution", None)

            # 6. UC-005 Survival external recalibration, IBS, multi-site survival & horizon DCA
            if survival_parity_dict is None:
                s_t_fit = np.array(
                    [4.0, 7.0, 10.0, 14.0, 16.0, 20.0, 22.0, 26.0, 28.0, 32.0, 36.0, 40.0]
                )
                s_e_fit = np.array([1, 1, 1, 0, 1, 1, 0, 1, 0, 0, 0, 0], dtype=np.int64)
                s_p_fit_24 = np.array(
                    [0.22, 0.30, 0.38, 0.45, 0.50, 0.55, 0.62, 0.70, 0.76, 0.82, 0.88, 0.92]
                )
                s_t_ev = np.array(
                    [5.0, 8.0, 11.0, 13.0, 17.0, 19.0, 23.0, 25.0, 29.0, 33.0, 37.0, 41.0]
                )
                s_e_ev = np.array([1, 1, 0, 1, 1, 0, 1, 0, 0, 1, 0, 0], dtype=np.int64)
                s_p_ev_12 = np.clip(s_p_fit_24 + 0.14, 0.05, 0.98)
                s_p_ev_24 = np.clip(s_p_fit_24 + 0.08, 0.05, 0.95)
                s_sites = ["site_a"] * 6 + ["site_b"] * 6
                s_recal = fit_survival_recalibrator(
                    s_t_fit, s_e_fit, s_p_fit_24, 24.0, method="slope_intercept"
                )
                s_p_ev_24_cal = s_recal.transform(s_p_ev_24)
                surv_cal_raw = evaluate_survival_calibration(
                    s_t_ev, s_e_ev, s_p_ev_24, 24.0, n_bins=3
                )
                surv_cal_post = evaluate_survival_calibration(
                    s_t_ev, s_e_ev, s_p_ev_24_cal, 24.0, n_bins=3
                )
                ibs_raw = compute_integrated_brier_score(
                    s_t_ev, s_e_ev, {12.0: s_p_ev_12, 24.0: s_p_ev_24}
                )
                site_surv = evaluate_site_survival(
                    s_t_ev,
                    s_e_ev,
                    1.0 - s_p_ev_24,
                    s_sites,
                    survival_probs_by_horizon={12.0: s_p_ev_12, 24.0: s_p_ev_24},
                    n_bootstrap=80,
                    seed=42,
                )
                surv_dca = evaluate_survival_decision_curve(
                    s_t_ev, s_e_ev, 1.0 - s_p_ev_24_cal, 24.0
                )
                survival_parity_dict = {
                    "horizon": 24.0,
                    "calibration_raw": surv_cal_raw.to_dict(),
                    "recalibrator": s_recal.to_dict(),
                    "calibration_recalibrated": surv_cal_post.to_dict(),
                    "ibs_raw": ibs_raw.to_dict(),
                    "site_survival": site_surv.to_dict(),
                    "survival_dca": surv_dca.to_dict(),
                }
                panel_sources["survival_parity"] = "synthetic_reference_fixture"
                fixture_backed_panels.append("survival_parity")
                unavailable_reasons.pop("survival_parity", None)

            # 7. UC-004 Pre-modeling cohort integrity audit (synthetic fixture)
            if cohort_integrity_dict is None:
                coh_int = audit_cohort_integrity(
                    patient_ids=["P01", "P02", "P03", "P04", "P05", "P06"],
                    site_ids=["site_a", "site_a", "site_a", "site_b", "site_b", "site_b"],
                    timepoints=["tp0", "tp0", "tp0", "tp0", "tp0", "tp0"],
                    features={
                        "age_yr": [62.0, 66.0, 64.0, 72.0, 74.0, 70.0],
                        "biomarker_a": [1.2, 1.5, 1.1, None, None, 2.3],
                    },
                    labels=[0, 0, 1, 1, 1, 1],
                    label_sources={
                        "registry": [0, 0, 1, 1, 1, 0],
                        "pathology": [0, 0, 1, 1, 1, 1],
                    },
                )
                cohort_integrity_dict = coh_int.to_dict()
                panel_sources["cohort_integrity"] = "synthetic_reference_fixture"
                fixture_backed_panels.append("cohort_integrity")
                unavailable_reasons.pop("cohort_integrity", None)
        elif tabular_cohort is None:
            # Real imaging session without linked tabular CSV / fixtures
            for p_key, reason in (
                (
                    "signal_audit",
                    "Not computed for loaded real session: requires multi-site tabular features.",
                ),
                (
                    "calibration_tripod",
                    "Not computed for loaded real session: requires cohort labels & probabilities.",
                ),
                (
                    "selective_classification",
                    "Not computed for loaded real session: requires cohort labels & probabilities.",
                ),
                (
                    "attribution_sanity",
                    "Not computed for loaded real session: run model attribution audit externally.",
                ),
                (
                    "faithfulness_baselines",
                    "Not computed for loaded real session: run faithfulness audit externally.",
                ),
                (
                    "roi_attribution",
                    "Not computed for loaded real session: run ROI attribution audit externally.",
                ),
                (
                    "cohort_integrity",
                    "Not computed for loaded real session: link a tabular cohort CSV.",
                ),
                (
                    "survival_parity",
                    "Not computed for loaded real session: requires survival cohort & risk scores.",
                ),
            ):
                unavailable_reasons[p_key] = reason

        # 4. ADR-0024 Contour perturbation stability in physical mm (always session-derived)
        pert_summary: dict[str, Any] | None = None
        case_with_mask = next((b for b in all_bundles if b.reference_mask is not None), None)
        if case_with_mask is not None and case_with_mask.reference_mask is not None:
            ref_m = case_with_mask.reference_mask
            spacing_mm = ref_m.geometry.spacing
            dil_vol_list: list[float] = []
            base_vol_list: list[float] = []
            for b in all_bundles:
                if b.reference_mask is not None:
                    base_vol_list.append(float(np.count_nonzero(b.reference_mask.array)))
                    dil_res = perturb_mask_mm(b.reference_mask, mode="dilate", radius_mm=2.0)
                    dil_vol_list.append(float(np.count_nonzero(dil_res.perturbed_mask.array)))
            if len(base_vol_list) >= 2:
                stab = evaluate_perturbation_stability(
                    np.asarray(base_vol_list, dtype=np.float64),
                    np.asarray(dil_vol_list, dtype=np.float64),
                    perturbation_name="dilate_2mm",
                )
                zero_var = bool(float(np.std(np.asarray(base_vol_list, dtype=np.float64))) <= 1e-12)
                pert_summary = {
                    "case_id": case_with_mask.case_id,
                    "n_cases": len(base_vol_list),
                    "spacing_mm": list(spacing_mm),
                    "perturbation_name": "dilate_2mm",
                    "stability": stab.to_dict(),
                    "zero_variance": zero_var,
                    "baseline_voxel_range": [min(base_vol_list), max(base_vol_list)],
                    "is_synthetic_demo": is_demo,
                }
            else:
                dil_single = perturb_mask_mm(ref_m, mode="dilate", radius_mm=2.0)
                ero_single = perturb_mask_mm(ref_m, mode="erode", radius_mm=2.0)
                b_vox = int(np.count_nonzero(ref_m.array))
                d_vox = int(np.count_nonzero(dil_single.perturbed_mask.array))
                e_vox = int(np.count_nonzero(ero_single.perturbed_mask.array))
                pert_summary = {
                    "case_id": case_with_mask.case_id,
                    "n_cases": 1,
                    "spacing_mm": list(spacing_mm),
                    "perturbation_name": "dilate_2mm/erode_2mm",
                    "baseline_voxels": b_vox,
                    "dilated_voxels": d_vox,
                    "eroded_voxels": e_vox,
                    "dilate_delta": d_vox - b_vox,
                    "erode_delta": e_vox - b_vox,
                    "mean_abs_delta": float((abs(d_vox - b_vox) + abs(e_vox - b_vox)) / 2.0),
                    "zero_variance": False,
                    "stability": None,
                    "is_synthetic_demo": is_demo,
                }
            panel_sources["perturbation_qa"] = (
                "synthetic_demo_session" if is_demo else "session_data"
            )
        else:
            unavailable_reasons["perturbation_qa"] = "No ROI mask loaded in session."

        # 5. ADR-0021 RT QA (TG-263 ROI audit, RTPLAN-derived BED/EQD2, Gamma QA fallback)
        tg263_rois = (
            dvh_names
            if dvh_names
            else (
                sorted(first_bundle.reference_masks.keys())
                if first_bundle is not None and first_bundle.reference_masks
                else []
            )
        )
        tg263_payload = audit_tg263_names(tg263_rois).to_dict() if tg263_rois else None
        if tg263_payload is not None:
            panel_sources["tg263"] = "synthetic_demo_session" if is_demo else "session_data"
        else:
            unavailable_reasons["tg263"] = "No ROI names loaded in session."

        plan_bundle = next(
            (
                b
                for b in all_bundles
                if b.rtplan_summary is not None
                and isinstance(b.rtplan_summary.get("prescription_dose_gy"), (int, float))
                and not isinstance(b.rtplan_summary.get("prescription_dose_gy"), bool)
                and math.isfinite(float(b.rtplan_summary["prescription_dose_gy"]))
                and float(b.rtplan_summary["prescription_dose_gy"]) > 0.0
                and isinstance(b.rtplan_summary.get("n_fractions"), int)
                and not isinstance(b.rtplan_summary.get("n_fractions"), bool)
                and int(b.rtplan_summary["n_fractions"]) >= 1
            ),
            None,
        )
        radiobio_payload: dict[str, Any] | None = None
        if plan_bundle is not None and plan_bundle.rtplan_summary is not None:
            rx_gy = float(plan_bundle.rtplan_summary["prescription_dose_gy"])
            n_fx = int(plan_bundle.rtplan_summary["n_fractions"])
            radiobio_payload = {
                "case_id": plan_bundle.case_id,
                "rx_total_gy": rx_gy,
                "n_fractions": n_fx,
                "dose_per_fx_gy": rx_gy / n_fx,
                "bed_tumor_ab10_gy": float(compute_bed(rx_gy, n_fractions=n_fx, alpha_beta=10.0)),
                "eqd2_tumor_ab10_gy": float(compute_eqd2(rx_gy, n_fractions=n_fx, alpha_beta=10.0)),
                "bed_oar_ab3_gy": float(compute_bed(rx_gy, n_fractions=n_fx, alpha_beta=3.0)),
                "eqd2_oar_ab3_gy": float(compute_eqd2(rx_gy, n_fractions=n_fx, alpha_beta=3.0)),
                "source": "rtplan",
                "label": "Derived from RTPLAN (research only)",
                "is_reference_schedule": False,
            }
            panel_sources["radiobiology"] = "session_rtplan"
        elif use_fixtures:
            radiobio_payload = {
                "rx_total_gy": 60.0,
                "n_fractions": 30,
                "dose_per_fx_gy": 2.0,
                "bed_tumor_ab10_gy": float(compute_bed(60.0, n_fractions=30, alpha_beta=10.0)),
                "eqd2_tumor_ab10_gy": float(compute_eqd2(60.0, n_fractions=30, alpha_beta=10.0)),
                "bed_oar_ab3_gy": float(compute_bed(60.0, n_fractions=30, alpha_beta=3.0)),
                "eqd2_oar_ab3_gy": float(compute_eqd2(60.0, n_fractions=30, alpha_beta=3.0)),
                "source": "static_reference_example",
                "label": "Static 60 Gy / 30 fx Example",
                "is_reference_schedule": True,
            }
            panel_sources["radiobiology"] = "synthetic_reference_fixture"
            fixture_backed_panels.append("radiobiology")
        else:
            unavailable_reasons["radiobiology"] = (
                "Not computed for loaded real session: no RTPLAN prescription dose/fraction count."
            )

        gamma_payload: dict[str, Any] | None = None
        gamma_fallback_reason: str | None = None
        if first_bundle is not None:
            pred_ov = first_bundle.overlays.get("pred_dose")
            ref_ov = first_bundle.overlays.get("ref_dose")
            if pred_ov is not None and ref_ov is not None:
                try:
                    g_res = compute_gamma_index(
                        pred_ov.image,
                        ref_ov.image,
                        dd_pct=3.0,
                        dta_mm=3.0,
                        dose_threshold_pct=10.0,
                    )
                    gamma_payload = {
                        "case_id": first_bundle.case_id,
                        "criterion": "3%/3mm",
                        "pass_rate": g_res.pass_rate,
                        "mean_gamma": g_res.mean_gamma,
                        "max_gamma": g_res.max_gamma,
                        "n_evaluated": g_res.n_evaluated_voxels,
                        "fallback_reason": None,
                    }
                    panel_sources["gamma_qa"] = "session_data"
                except PyNumbraError:
                    gamma_fallback_reason = (
                        "3D Gamma unavailable: failed to compute on ref + pred dose overlays."
                    )
            elif session.dose_evaluation is not None:
                de = session.dose_evaluation.to_dict()
                gamma_fallback_reason = "3D Gamma unavailable: requires ref + pred dose overlays."
                gamma_payload = {
                    "case_id": first_bundle.case_id,
                    "criterion": "dose_eval_summary",
                    "mae_gy": de.get("global_mae_gy"),
                    "rmse_gy": de.get("global_rmse_gy"),
                    "bias_gy": de.get("global_bias_gy"),
                    "dvh_score_gy": de.get("dvh_score_gy"),
                    "pass_rate": None,
                    "n_evaluated": None,
                    "fallback_reason": gamma_fallback_reason,
                }
                panel_sources["gamma_qa"] = "synthetic_demo_session" if is_demo else "session_data"
            else:
                gamma_fallback_reason = "3D Gamma unavailable: requires ref + pred dose overlays."
                unavailable_reasons["gamma_qa"] = gamma_fallback_reason
        else:
            gamma_fallback_reason = "3D Gamma unavailable: requires ref + pred dose overlays."
            unavailable_reasons["gamma_qa"] = gamma_fallback_reason

        rel_findings: list[Finding] = []
        truncation_meta: dict[str, Any] = {
            "rows_truncated": False,
            "features_truncated": False,
            "n_rows_total": None,
            "n_rows_audited": None,
            "n_features_total": None,
            "n_features_audited": None,
        }
        if not is_demo and tabular_cohort is not None:
            raw_ad_meta = tabular_cohort.get("audit_data")
            if isinstance(raw_ad_meta, Mapping):
                ad_m = cast(Mapping[str, Any], raw_ad_meta)
                rows_trunc = bool(ad_m.get("rows_truncated", False))
                feats_trunc = bool(ad_m.get("features_truncated", False))
                truncation_meta = {
                    "rows_truncated": rows_trunc,
                    "features_truncated": feats_trunc,
                    "n_rows_total": ad_m.get("n_rows_total"),
                    "n_rows_audited": ad_m.get("n_rows_audited"),
                    "n_features_total": ad_m.get("n_features_total"),
                    "n_features_audited": ad_m.get("n_features_audited"),
                }
                if rows_trunc or feats_trunc:
                    trunc_parts: list[str] = []
                    if rows_trunc:
                        trunc_parts.append(
                            f"rows truncated to {ad_m.get('n_rows_audited')} of "
                            f"{ad_m.get('n_rows_total')}"
                        )
                    if feats_trunc:
                        trunc_parts.append(
                            f"features truncated to {ad_m.get('n_features_audited')} of "
                            f"{ad_m.get('n_features_total')}"
                        )
                    trunc_finding = Finding(
                        code="audit_data_truncated",
                        severity="warning",
                        message=(
                            "Embedded Studio tabular audit_data is a prefix subset "
                            f"({'; '.join(trunc_parts)}). Run full-cohort "
                            "'pynumbra audit cohort --csv' for complete TRIPOD-9a verification."
                        ),
                    )
                    rel_findings.append(trunc_finding)

        has_fixtures = bool(fixture_backed_panels)
        if has_fixtures and not is_demo:
            disclosure = (
                "SYNTHETIC REFERENCE FIXTURE examples enabled alongside real session data. "
                "Panels marked 'SYNTHETIC REFERENCE FIXTURE' are computed on deterministic "
                "toy arrays — never real patient metrics."
            )
        elif has_fixtures:
            disclosure = (
                "SYNTHETIC REFERENCE FIXTURE mode: Signal audit, TRIPOD+AI calibration, "
                "attribution sanity, survival parity, and cohort integrity cards run live in "
                "Python on deterministic synthetic reference fixtures."
            )
        else:
            disclosure = (
                "Real session mode: only panels backed by loaded session data are computed; "
                "unlinked audits remain explicitly unavailable (no synthetic fixtures substituted)."
            )
        if rel_findings:
            disclosure = f"{disclosure} WARNING: {rel_findings[0].message}"

        return {
            "is_synthetic_demo": has_fixtures,
            "has_synthetic_fixtures": has_fixtures,
            "session_is_synthetic_demo": is_demo,
            "fixture_backed_panels": fixture_backed_panels,
            "panel_sources": panel_sources,
            "unavailable_reasons": unavailable_reasons,
            "truncation": truncation_meta,
            "findings": [f.to_dict() for f in rel_findings],
            "disclosure": disclosure,
            "signal_audit": signal_audit_dict,
            "calibration_tripod": calibration_tripod_dict,
            "selective_classification": selective_cls_dict,
            "attribution_sanity": attr_sanity_dict,
            "faithfulness_baselines": faith_baselines_dict,
            "roi_attribution": roi_attr_dict,
            "perturbation_qa": pert_summary,
            "cohort_integrity": cohort_integrity_dict,
            "survival_parity": survival_parity_dict,
            "rt_qa": {
                "tg263": tg263_payload,
                "radiobiology": radiobio_payload,
                "gamma_qa": gamma_payload,
                "gamma_fallback_reason": gamma_fallback_reason,
            },
        }

    def audit_report_payload(
        self,
        *,
        reliability: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Compile a deterministic, identifier-free TRIPOD+AI/CLAIM/FUTURE-AI AuditReport.

        Never spoofs real-session (``is_synthetic_demo=False``) checklist items or metrics
        with hardcoded synthetic demo fixtures. Real sessions report only checks backed by
        actual session data and leave unrun audits explicitly ``"unverified"``.
        """
        from pynumbra.artifacts.audit_report import AuditMetricRow, build_audit_report

        with self._lock:
            session = self._session
            manifests = session.manifests_payload()
            cohort = session.cohort_payload()
            analytics = session.analytics_payload()
            is_demo = bool(session.is_synthetic_demo)
            has_ref_masks = any(b.reference_mask is not None for b in session.cases.values())
            title = f"PyNumbra Studio Audit Report ({self._preset_key})"

        run_digests = [
            str(m["cache_key"])
            for m in manifests
            if isinstance(m.get("cache_key"), str) and len(str(m["cache_key"])) == 64
        ]
        has_model_eval_manifest = any(
            any(
                tok in str(m.get("workflow", "")).lower()
                for tok in ("eval", "model", "predict", "seg")
            )
            for m in manifests
            if isinstance(m.get("cache_key"), str) and len(str(m["cache_key"])) == 64
        )
        metrics: list[AuditMetricRow] = []
        raw_overall: Any = cohort.get("overall", {}) if cohort is not None else {}
        if isinstance(raw_overall, dict):
            overall_map = cast(dict[str, Any], raw_overall)
            for m_name, summary in sorted(overall_map.items()):
                if isinstance(summary, dict):
                    sm = cast(dict[str, Any], summary)
                    metrics.append(
                        AuditMetricRow(
                            scope="cohort_overall",
                            metric_name=str(m_name),
                            value=cast(float | None, sm.get("mean")),
                            ci_low=cast(float | None, sm.get("ci_low")),
                            ci_high=cast(float | None, sm.get("ci_high")),
                            n_samples=cast(int | None, sm.get("n_cases")),
                        )
                    )

        findings: list[Finding] = []
        raw_cohort_findings: Any = cohort.get("findings", []) if cohort is not None else []
        if isinstance(raw_cohort_findings, list):
            for raw_f in cast(list[Any], raw_cohort_findings):
                if isinstance(raw_f, dict):
                    fd = cast(dict[str, Any], raw_f)
                    if fd.get("code") and fd.get("message"):
                        sev: Literal["info", "warning"] = (
                            "warning" if str(fd.get("severity", "info")) == "warning" else "info"
                        )
                        findings.append(
                            Finding(
                                code=str(fd["code"]),
                                severity=sev,
                                message=str(fd["message"]),
                            )
                        )

        has_cal = analytics.get("calibration") is not None
        has_dca = analytics.get("decision_curve") is not None
        has_ext = analytics.get("external_validation") is not None

        if is_demo:
            rel = dict(reliability) if reliability is not None else self.reliability_audit_payload()
            cal_raw = rel["calibration_tripod"]["raw"]
            cal_post = rel["calibration_tripod"]["recalibrated"]
            metrics.append(
                AuditMetricRow(
                    scope="synthetic_tripod",
                    metric_name="raw_oe_ratio",
                    value=cal_raw.get("oe_ratio"),
                    n_samples=cal_raw.get("n_samples"),
                    notes="Standalone synthetic demo fixture",
                )
            )
            metrics.append(
                AuditMetricRow(
                    scope="synthetic_tripod",
                    metric_name="recalibrated_oe_ratio",
                    value=cal_post.get("oe_ratio"),
                    n_samples=cal_post.get("n_samples"),
                    notes="Standalone synthetic demo fixture (Platt)",
                )
            )
            surv_p = rel["survival_parity"]
            metrics.append(
                AuditMetricRow(
                    scope="synthetic_survival",
                    metric_name="ibs_raw",
                    value=surv_p["ibs_raw"].get("ibs"),
                    n_samples=surv_p["site_survival"].get("n_samples"),
                    notes="Standalone synthetic demo fixture (horizons 12, 24)",
                )
            )
            for src in (rel["signal_audit"], rel["cohort_integrity"]):
                for raw_f in src.get("findings", []):
                    if isinstance(raw_f, dict):
                        f_dict = cast(dict[str, Any], raw_f)
                        if f_dict.get("code") and f_dict.get("message"):
                            sev2: Literal["info", "warning"] = (
                                "warning"
                                if str(f_dict.get("severity", "info")) == "warning"
                                else "info"
                            )
                            findings.append(
                                Finding(
                                    code=str(f_dict["code"]),
                                    severity=sev2,
                                    message=str(f_dict["message"]),
                                )
                            )
            report = build_audit_report(
                report_title=title,
                run_manifest_digests=run_digests,
                split_digest_sha256=None,
                data_integrity_digest_sha256=rel["cohort_integrity"].get("input_digest_sha256"),
                metrics=metrics,
                findings=findings,
                has_calibration=True,
                has_recalibration=True,
                has_site_stratified=bool(surv_p["site_survival"].get("by_site")),
                has_signal_audit=True,
                has_attribution_sanity=True,
                has_perturbation_qa=rel["perturbation_qa"] is not None,
                has_decision_curve=has_dca,
                is_synthetic_demo=True,
                has_model_eval_manifest=has_model_eval_manifest,
                metadata={"preset_key": self._preset_key},
            )
        else:
            # Real session: strictly report active-session evidence; never spoof demo audits.
            real_integrity_digest: str | None = None
            real_has_cal = has_cal
            real_has_recal = False
            real_has_site = has_ext
            real_has_sig = False
            real_has_pert = False
            real_meta: dict[str, Any] = {
                "preset_key": self._preset_key,
                "has_reference_masks": has_ref_masks,
            }
            with self._lock:
                real_tab_payload = self._session.tabular_payload()
            rows_truncated = False
            feats_truncated = False
            trunc_source: Mapping[str, Any] | None = None
            if real_tab_payload is not None and isinstance(
                real_tab_payload.get("audit_data"), Mapping
            ):
                trunc_source = cast(Mapping[str, Any], real_tab_payload["audit_data"])
            elif reliability is not None and isinstance(reliability.get("truncation"), Mapping):
                trunc_source = cast(Mapping[str, Any], reliability["truncation"])
            if trunc_source is not None:
                rows_truncated = bool(trunc_source.get("rows_truncated", False))
                feats_truncated = bool(trunc_source.get("features_truncated", False))
                if rows_truncated or feats_truncated:
                    real_meta["rows_truncated"] = rows_truncated
                    real_meta["features_truncated"] = feats_truncated
                    real_meta["n_rows_total"] = trunc_source.get("n_rows_total")
                    real_meta["n_rows_audited"] = trunc_source.get("n_rows_audited")
                    real_meta["n_features_total"] = trunc_source.get("n_features_total")
                    real_meta["n_features_audited"] = trunc_source.get("n_features_audited")
                    t_parts: list[str] = []
                    if rows_truncated:
                        t_parts.append(
                            f"rows truncated to {trunc_source.get('n_rows_audited')} of "
                            f"{trunc_source.get('n_rows_total')}"
                        )
                    if feats_truncated:
                        t_parts.append(
                            f"features truncated to {trunc_source.get('n_features_audited')} of "
                            f"{trunc_source.get('n_features_total')}"
                        )
                    findings.append(
                        Finding(
                            code="audit_data_truncated",
                            severity="warning",
                            message=(
                                "Embedded Studio tabular audit_data is a prefix subset "
                                f"({'; '.join(t_parts)}). Run full-cohort "
                                "'pynumbra audit cohort --csv' for complete TRIPOD-9a verification."
                            ),
                        )
                    )
            if reliability is not None and not reliability.get("has_synthetic_fixtures", False):
                sources_map = reliability.get("panel_sources")
                if isinstance(sources_map, Mapping):
                    smap = cast(Mapping[str, Any], sources_map)
                    ci_rel = reliability.get("cohort_integrity")
                    if (
                        not rows_truncated
                        and smap.get("cohort_integrity") == "session_data"
                        and isinstance(ci_rel, Mapping)
                    ):
                        real_integrity_digest = cast(
                            str | None,
                            cast(Mapping[str, Any], ci_rel).get("input_digest_sha256"),
                        )
                    if smap.get("signal_audit") == "session_data":
                        real_has_sig = True
                    if smap.get("calibration_tripod") == "session_data":
                        real_has_cal = True
                        real_has_recal = True
                    if smap.get("survival_parity") == "session_data":
                        sp_rel = reliability.get("survival_parity")
                        if isinstance(sp_rel, Mapping):
                            ss_rel = cast(Mapping[str, Any], sp_rel).get("site_survival")
                            if isinstance(ss_rel, Mapping) and cast(Mapping[str, Any], ss_rel).get(
                                "by_site"
                            ):
                                real_has_site = True
                    if smap.get("perturbation_qa") == "session_data":
                        real_has_pert = True
            report = build_audit_report(
                report_title=title,
                run_manifest_digests=run_digests,
                split_digest_sha256=None,
                data_integrity_digest_sha256=real_integrity_digest,
                metrics=metrics,
                findings=findings,
                has_calibration=real_has_cal,
                has_recalibration=real_has_recal,
                has_site_stratified=real_has_site,
                has_signal_audit=real_has_sig,
                has_attribution_sanity=False,
                has_perturbation_qa=real_has_pert,
                has_decision_curve=has_dca,
                is_synthetic_demo=False,
                has_model_eval_manifest=has_model_eval_manifest,
                metadata=real_meta,
            )

        return {
            "report": report.to_dict(),
            "markdown": report.to_markdown(),
            "csv": report.to_csv(),
        }
