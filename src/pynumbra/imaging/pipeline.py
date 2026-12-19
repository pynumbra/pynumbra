# SPDX-License-Identifier: Apache-2.0
"""Reusable DICOM-RT alignment pipeline and 3D Slicer export bundle."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from pynumbra.artifacts.environment import software_environment
from pynumbra.artifacts.hashing import sha256_array
from pynumbra.artifacts.manifest import CaseManifest, write_manifest
from pynumbra.core.dvh import DVHResult, compute_dvh
from pynumbra.core.findings import Finding
from pynumbra.core.identity import CaseRef
from pynumbra.core.image import SpatialImage
from pynumbra.core.resampling import resample_image
from pynumbra.errors import GeometryError
from pynumbra.imaging.ct import CTSeries
from pynumbra.imaging.dicom_series import DicomVolumeSeries
from pynumbra.imaging.nifti import save_nifti
from pynumbra.imaging.rt import RTDose, RTStruct
from pynumbra.imaging.seg import DicomSegmentation

__all__ = [
    "AlignedRTCase",
    "AlignedRTVolume",
    "align_rt_case",
    "align_rt_volume",
    "export_for_slicer",
]

_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _safe_roi_slug(name: str) -> str:
    slug = _SAFE_FILENAME_RE.sub("_", name.strip()).strip("_")
    return slug or "roi"


def _grids_match(a: SpatialImage, b: SpatialImage, *, atol: float = 1e-4) -> bool:
    return (
        a.geometry.shape == b.geometry.shape
        and a.geometry.coordinate_system == b.geometry.coordinate_system
        and bool(np.allclose(a.geometry.affine, b.geometry.affine, atol=atol, rtol=0.0))
    )


@dataclass(frozen=True, eq=False)
class AlignedRTCase:
    """Co-registered CT, rasterized RTSTRUCT masks, aligned RTDOSE, and DVHs.

    All spatial images inside an ``AlignedRTCase`` share the exact same
    reference grid (the planning CT's :class:`~pynumbra.core.geometry.SpatialGeometry`).
    """

    ct: CTSeries
    masks: dict[str, SpatialImage]
    dose: SpatialImage | None
    dvhs: dict[str, DVHResult]
    findings: tuple[Finding, ...]
    dose_was_resampled: bool = False

    def build_manifest(self, case: CaseRef | None = None) -> CaseManifest:
        """Build a deterministic, identifier-free :class:`CaseManifest` for the aligned case."""
        findings = list(self.findings)
        if case is None:
            findings.append(
                Finding(
                    code="no_case_id",
                    message="No pseudonymous CaseRef provided; manifest is unlinked.",
                    severity="warning",
                )
            )

        outputs: dict[str, Any] = {
            "ct": {
                "pixel_data_sha256": sha256_array(self.ct.image.array),
                "summary": self.ct.summary(),
            },
            "masks": {
                name: {
                    "pixel_data_sha256": sha256_array(mask.array),
                    "voxel_count": int(np.count_nonzero(mask.array)),
                }
                for name, mask in sorted(self.masks.items())
            },
        }
        if self.dose is not None:
            outputs["dose"] = {
                "pixel_data_sha256": sha256_array(self.dose.array),
                "resampled_to_ct_grid": self.dose_was_resampled,
                "unit": self.dose.intensity_unit,
            }
        if self.dvhs:
            outputs["dvhs"] = {name: dvh.to_dict() for name, dvh in sorted(self.dvhs.items())}

        lineage_steps: list[dict[str, Any]] = [s.to_dict() for s in self.ct.image.lineage]
        if self.dose is not None:
            lineage_steps.extend(s.to_dict() for s in self.dose.lineage)

        return CaseManifest(
            case=case,
            inputs={
                "kind": "aligned_rt_case",
                "ct_source_files_sha256": self.ct.source_files_sha256,
                "n_masks": len(self.masks),
                "has_dose": self.dose is not None,
                "identifiers_included": False,
            },
            outputs=outputs,
            processing={"steps": lineage_steps},
            environment=software_environment(),
            findings=tuple(findings),
            limitations=(
                "Research use only; not cleared or validated for clinical treatment planning.",
                "Resampled RTDOSE grids use trilinear interpolation and are approximate inverses.",
                (
                    "Manifests are pseudonymous, not anonymous; "
                    "no DICOM de-identification is performed."
                ),
            ),
        )


def align_rt_case(
    ct: CTSeries,
    *,
    rtstruct: RTStruct | None = None,
    rtdose: RTDose | None = None,
    dicom_seg: DicomSegmentation | None = None,
    rois: Sequence[str] | None = None,
    bin_width_gy: float = 0.1,
) -> AlignedRTCase:
    """Align CT, optional RTSTRUCT/SEG contours, and optional RTDOSE onto the CT voxel grid.

    Parameters
    ----------
    ct : CTSeries
        Reference planning CT series defining the canonical target grid.
    rtstruct : RTStruct | None, optional
        Co-registered structure set sharing ``FrameOfReferenceUID`` with ``ct``.
    rtdose : RTDose | None, optional
        3D dose volume sharing ``FrameOfReferenceUID`` with ``ct``. If its grid
        differs from ``ct``, it is linearly resampled onto ``ct.image.geometry``
        with full transform lineage recorded.
    dicom_seg : DicomSegmentation | None, optional
        Optional DICOM ``SEG`` masks aligned onto ``ct.image.geometry``.
    rois : Sequence[str] | None, optional
        Subset of ROI names to rasterize. Defaults to all structures in ``rtstruct``.
    bin_width_gy : float, optional
        Dose bin width (Gy) for DVH calculation when masks and ``rtdose``
        are provided. Defaults to ``0.1``.

    Returns
    -------
    AlignedRTCase
        Co-registered CT, masks, aligned dose, analytical DVHs, and findings.
    """
    ct_geom = ct.image.geometry
    findings: list[Finding] = list(ct.findings)

    masks: dict[str, SpatialImage] = {}
    if rtstruct is not None:
        findings.extend(rtstruct.findings)
        selected_rois = list(rtstruct.structure_names) if rois is None else list(rois)
        for name in selected_rois:
            masks[name] = rtstruct.rasterize(name, ct_geom)

    if dicom_seg is not None:
        findings.extend(dicom_seg.findings)
        if (
            ct_geom.frame_of_reference_uid is not None
            and ct_geom.frame_of_reference_uid != dicom_seg.frame_of_reference_uid
        ):
            raise GeometryError(
                "DICOM SEG FrameOfReferenceUID does not match CT FrameOfReferenceUID."
            )
        seg_names = (
            list(dicom_seg.masks.keys())
            if rois is None
            else [r for r in rois if r in dicom_seg.masks]
        )
        for name in seg_names:
            seg_mask = dicom_seg.masks[name]
            if not _grids_match(seg_mask, ct.image):
                seg_mask = resample_image(
                    seg_mask, ct_geom, interpolation="nearest", fill_value=0.0
                )
            key = name if name not in masks else f"{name}_SEG"
            masks[key] = seg_mask

    aligned_dose: SpatialImage | None = None
    dose_was_resampled = False
    if rtdose is not None:
        findings.extend(rtdose.findings)
        if (
            ct_geom.frame_of_reference_uid is not None
            and rtdose.image.geometry.frame_of_reference_uid is not None
            and ct_geom.frame_of_reference_uid != rtdose.image.geometry.frame_of_reference_uid
        ):
            raise GeometryError(
                "RTDOSE FrameOfReferenceUID does not match CT FrameOfReferenceUID; "
                "explicit registration is required before alignment."
            )
        if _grids_match(rtdose.image, ct.image):
            aligned_dose = rtdose.image
        else:
            aligned_dose = resample_image(
                rtdose.image,
                ct_geom,
                interpolation="linear",
                fill_value=0.0,
            )
            dose_was_resampled = True
            findings.append(
                Finding(
                    code="rtdose_resampled_to_ct_grid",
                    message=(
                        "RTDOSE grid differed from CT grid and was linearly resampled "
                        "onto the CT voxel grid."
                    ),
                    severity="info",
                )
            )

    dvhs: dict[str, DVHResult] = {}
    if aligned_dose is not None:
        for name, mask in masks.items():
            if int(np.count_nonzero(mask.array)) > 0:
                dvhs[name] = compute_dvh(
                    aligned_dose,
                    mask,
                    roi_name=name,
                    bin_width_gy=bin_width_gy,
                )

    return AlignedRTCase(
        ct=ct,
        masks=masks,
        dose=aligned_dose,
        dvhs=dvhs,
        findings=tuple(findings),
        dose_was_resampled=dose_was_resampled,
    )


@dataclass(frozen=True, eq=False)
class AlignedRTVolume:
    """Modality-agnostic co-registered reference volume, masks, aligned dose, and DVHs."""

    reference: SpatialImage
    modality: str
    masks: dict[str, SpatialImage]
    dose: SpatialImage | None
    dvhs: dict[str, DVHResult]
    findings: tuple[Finding, ...]
    dose_was_resampled: bool = False
    source_files_sha256: str | None = None

    def build_manifest(self, case: CaseRef | None = None) -> CaseManifest:
        """Build a deterministic, identifier-free :class:`CaseManifest` for the aligned volume."""
        findings = list(self.findings)
        if case is None:
            findings.append(
                Finding(
                    code="no_case_id",
                    message="No pseudonymous CaseRef provided; manifest is unlinked.",
                    severity="warning",
                )
            )
        outputs: dict[str, Any] = {
            "reference": {
                "modality": self.modality,
                "intensity_unit": self.reference.intensity_unit,
                "pixel_data_sha256": sha256_array(self.reference.array),
                "geometry": self.reference.geometry.to_dict(),
            },
            "masks": {
                name: {
                    "pixel_data_sha256": sha256_array(mask.array),
                    "voxel_count": int(np.count_nonzero(mask.array)),
                }
                for name, mask in sorted(self.masks.items())
            },
        }
        if self.dose is not None:
            outputs["dose"] = {
                "pixel_data_sha256": sha256_array(self.dose.array),
                "resampled_to_reference_grid": self.dose_was_resampled,
                "unit": self.dose.intensity_unit,
            }
        if self.dvhs:
            outputs["dvhs"] = {name: dvh.to_dict() for name, dvh in sorted(self.dvhs.items())}

        lineage_steps: list[dict[str, Any]] = [s.to_dict() for s in self.reference.lineage]
        if self.dose is not None:
            lineage_steps.extend(s.to_dict() for s in self.dose.lineage)

        return CaseManifest(
            case=case,
            inputs={
                "kind": "aligned_rt_volume",
                "modality": self.modality,
                "source_files_sha256": self.source_files_sha256,
                "n_masks": len(self.masks),
                "has_dose": self.dose is not None,
                "identifiers_included": False,
            },
            outputs=outputs,
            processing={"steps": lineage_steps},
            environment=software_environment(),
            findings=tuple(findings),
            limitations=(
                "Research use only; not cleared or validated for clinical treatment planning.",
                "Resampled RTDOSE grids use trilinear interpolation and are approximate inverses.",
                (
                    "Manifests are pseudonymous, not anonymous; "
                    "no DICOM de-identification is performed."
                ),
            ),
        )


def align_rt_volume(
    reference: DicomVolumeSeries | CTSeries | SpatialImage,
    *,
    modality: str | None = None,
    rtstruct: RTStruct | None = None,
    rtdose: RTDose | None = None,
    dicom_seg: DicomSegmentation | None = None,
    rois: Sequence[str] | None = None,
    bin_width_gy: float = 0.1,
) -> AlignedRTVolume:
    """Align CT, MR, PET, or generic ``SpatialImage`` with ``RTSTRUCT``, ``SEG``, and ``RTDOSE``."""
    if isinstance(reference, CTSeries):
        ref_img = reference.image
        mod = modality or reference.series.modality
        findings = list(reference.findings)
        src_sha: str | None = reference.source_files_sha256
    elif isinstance(reference, DicomVolumeSeries):
        ref_img = reference.image
        mod = modality or reference.modality
        findings = list(reference.findings)
        src_sha = reference.source_files_sha256
    else:
        ref_img = reference
        mod = modality or reference.intensity_unit
        findings = []
        src_sha = None

    ref_geom = ref_img.geometry
    masks: dict[str, SpatialImage] = {}
    if rtstruct is not None:
        findings.extend(rtstruct.findings)
        selected_rois = list(rtstruct.structure_names) if rois is None else list(rois)
        for name in selected_rois:
            masks[name] = rtstruct.rasterize(name, ref_geom)

    if dicom_seg is not None:
        findings.extend(dicom_seg.findings)
        if (
            ref_geom.frame_of_reference_uid is not None
            and ref_geom.frame_of_reference_uid != dicom_seg.frame_of_reference_uid
        ):
            raise GeometryError(
                "DICOM SEG FrameOfReferenceUID does not match reference FrameOfReferenceUID."
            )
        seg_names = (
            list(dicom_seg.masks.keys())
            if rois is None
            else [r for r in rois if r in dicom_seg.masks]
        )
        for name in seg_names:
            seg_mask = dicom_seg.masks[name]
            if not _grids_match(seg_mask, ref_img):
                seg_mask = resample_image(
                    seg_mask, ref_geom, interpolation="nearest", fill_value=0.0
                )
            key = name if name not in masks else f"{name}_SEG"
            masks[key] = seg_mask

    aligned_dose: SpatialImage | None = None
    dose_was_resampled = False
    if rtdose is not None:
        findings.extend(rtdose.findings)
        if (
            ref_geom.frame_of_reference_uid is not None
            and rtdose.image.geometry.frame_of_reference_uid is not None
            and ref_geom.frame_of_reference_uid != rtdose.image.geometry.frame_of_reference_uid
        ):
            raise GeometryError(
                "RTDOSE FrameOfReferenceUID does not match reference FrameOfReferenceUID."
            )
        if _grids_match(rtdose.image, ref_img):
            aligned_dose = rtdose.image
        else:
            aligned_dose = resample_image(
                rtdose.image, ref_geom, interpolation="linear", fill_value=0.0
            )
            dose_was_resampled = True
            findings.append(
                Finding(
                    code="rtdose_resampled_to_reference_grid",
                    message="RTDOSE grid differed and was linearly resampled onto reference grid.",
                    severity="info",
                )
            )

    dvhs: dict[str, DVHResult] = {}
    if aligned_dose is not None:
        for name, mask in masks.items():
            if int(np.count_nonzero(mask.array)) > 0:
                dvhs[name] = compute_dvh(
                    aligned_dose, mask, roi_name=name, bin_width_gy=bin_width_gy
                )

    return AlignedRTVolume(
        reference=ref_img,
        modality=mod,
        masks=masks,
        dose=aligned_dose,
        dvhs=dvhs,
        findings=tuple(findings),
        dose_was_resampled=dose_was_resampled,
        source_files_sha256=src_sha,
    )


def export_for_slicer(
    aligned: AlignedRTCase | AlignedRTVolume,
    output_dir: str | Path,
    *,
    case: CaseRef | None = None,
    overwrite: bool = False,
) -> dict[str, Path]:
    """Export an :class:`AlignedRTCase` or :class:`AlignedRTVolume` as NIfTI-1 + manifest."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}

    if isinstance(aligned, AlignedRTCase):
        written["ct"] = save_nifti(aligned.ct.image, out / "ct.nii.gz", overwrite=overwrite)
    else:
        mod_slug = _safe_roi_slug(aligned.modality).lower() or "image"
        written[mod_slug] = save_nifti(
            aligned.reference, out / f"{mod_slug}.nii.gz", overwrite=overwrite
        )

    if aligned.dose is not None:
        written["dose"] = save_nifti(aligned.dose, out / "dose.nii.gz", overwrite=overwrite)
    for name, mask in sorted(aligned.masks.items()):
        slug = _safe_roi_slug(name)
        written[f"mask:{name}"] = save_nifti(mask, out / f"mask_{slug}.nii.gz", overwrite=overwrite)

    manifest = aligned.build_manifest(case=case)
    written["manifest"] = write_manifest(manifest, out / "case.manifest.json", overwrite=overwrite)
    return written
