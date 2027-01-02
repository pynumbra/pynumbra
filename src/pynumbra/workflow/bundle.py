# SPDX-License-Identifier: Apache-2.0
"""Unified inspection and fail-closed publication bundle handle (ADR-0032)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

from pynumbra.analysis.decision_stability import DecisionFlipAuditResult
from pynumbra.analysis.fusion import StackedFusionResult
from pynumbra.analysis.interventions import PerturbationStabilityResult
from pynumbra.analysis.signal_audit import SignalAuditResult
from pynumbra.analysis.uncertainty import (
    CalibrationResult,
    ProbabilityRecalibrator,
    SelectiveClassificationResult,
)
from pynumbra.artifacts.privacy_gate import PrivacyGateConfig, audit_export_privacy
from pynumbra.artifacts.publish import FigureRendererFn, PublishedBundleResult, publish_audit_bundle
from pynumbra.artifacts.report import AuditReport
from pynumbra.artifacts.run_manifest import RunManifest
from pynumbra.artifacts.tables import (
    PublicationTable,
    build_table1_cohort_summary,
    build_table2_evaluation_summary,
)
from pynumbra.core.cohort_audit import CohortAuditResult
from pynumbra.core.findings import Finding
from pynumbra.errors import ContractViolationError
from pynumbra.evaluation.classification import ClassificationCI, ClassificationMetrics
from pynumbra.evaluation.decision import DecisionCurveResult, SurvivalDecisionCurveResult
from pynumbra.evaluation.external import SiteGeneralizationReport, SiteSurvivalResult
from pynumbra.evaluation.survival import (
    KaplanMeierResult,
    SurvivalCalibrationResult,
    SurvivalMetrics,
    SurvivalRecalibrator,
)

__all__ = ["AuditBundle", "render_audit_report_figures"]


def _normalize_risk_coverage_payload(payload: Mapping[str, Any]) -> Mapping[str, Any]:
    """Adapt ``SelectiveClassificationResult`` dicts into ``RiskCoverageResult`` schema."""
    raw_points = payload.get("points")
    if (
        raw_points is not None
        and "coverages" not in payload
        and "aurc" in payload
        and isinstance(raw_points, Sequence)
        and not isinstance(raw_points, str | bytes)
    ):
        pts = list(cast(Sequence[Any], raw_points))
        if all(
            isinstance(pt, Mapping) and "coverage" in pt and "selective_error" in pt for pt in pts
        ):
            typed_pts = [cast(Mapping[str, Any], pt) for pt in pts]
            return {
                "coverages": [float(pt["coverage"]) for pt in typed_pts],
                "risks": [float(pt["selective_error"]) for pt in typed_pts],
                "aurc": float(payload["aurc"]),
                "n_samples": int(payload.get("n_samples", 0)),
            }
    return payload


def render_audit_report_figures(
    figures_dir: Path,
    report: AuditReport,
    context: Mapping[str, Any],
) -> dict[str, Path]:
    """Render journal-ready publication figures for sections present in ``report``.

    Shared bridge between :class:`AuditBundle.publish`, :func:`publish_audit_bundle`,
    and the ``pynumbra report`` CLI so ``artifacts/`` remains decoupled from ``viz/``.

    Parameters
    ----------
    figures_dir : pathlib.Path
        Destination directory for rendered figures.
    report : AuditReport
        Compiled audit report whose present sections determine which figures emit.
    context : Mapping[str, Any]
        Renderer options: ``figure_formats``, ``journal_preset``, ``small_cell_k``,
        and optional ``privacy_config``.

    Returns
    -------
    dict[str, pathlib.Path]
        Mapping from ``"<stem>.<ext>"`` to each emitted figure file path.
    """
    from pynumbra.viz.publication import (
        plot_calibration_publication,
        plot_decision_curve_publication,
        plot_risk_coverage_publication,
        plot_signal_audit_dotplot,
    )

    formats = tuple(context.get("figure_formats", ("svg", "pdf", "png")))
    preset = str(context.get("journal_preset", "single_column"))
    small_cell_k = int(context.get("small_cell_k", 5))
    raw_privacy_cfg = context.get("privacy_config")
    privacy_cfg = raw_privacy_cfg if isinstance(raw_privacy_cfg, PrivacyGateConfig) else None

    def _privacy_checker(texts: Sequence[str]) -> None:
        audit_export_privacy(
            strings=texts,
            config=privacy_cfg,
            strict=privacy_cfg.strict if privacy_cfg is not None else True,
        )

    written: dict[str, Path] = {}

    if "calibration" in report.sections:
        plot_calibration_publication(
            report.sections["calibration"],
            preset=preset,
            small_cell_k=small_cell_k,
            privacy_checker=_privacy_checker,
            output_dir=figures_dir,
            name="calibration",
            formats=formats,
            overwrite=True,
        )
        for fmt in formats:
            written[f"calibration.{fmt}"] = figures_dir / f"calibration.{fmt}"
    if "survival_calibration" in report.sections:
        plot_calibration_publication(
            report.sections["survival_calibration"],
            preset=preset,
            small_cell_k=small_cell_k,
            privacy_checker=_privacy_checker,
            output_dir=figures_dir,
            name="survival_calibration",
            formats=formats,
            overwrite=True,
        )
        for fmt in formats:
            written[f"survival_calibration.{fmt}"] = figures_dir / f"survival_calibration.{fmt}"
    if "decision_curve" in report.sections:
        plot_decision_curve_publication(
            report.sections["decision_curve"],
            preset=preset,
            privacy_checker=_privacy_checker,
            output_dir=figures_dir,
            name="decision_curve",
            formats=formats,
            overwrite=True,
        )
        for fmt in formats:
            written[f"decision_curve.{fmt}"] = figures_dir / f"decision_curve.{fmt}"
    if "survival_decision_curve" in report.sections:
        plot_decision_curve_publication(
            report.sections["survival_decision_curve"],
            preset=preset,
            privacy_checker=_privacy_checker,
            output_dir=figures_dir,
            name="survival_decision_curve",
            formats=formats,
            overwrite=True,
        )
        for fmt in formats:
            written[f"survival_decision_curve.{fmt}"] = (
                figures_dir / f"survival_decision_curve.{fmt}"
            )
    if "signal_audit" in report.sections and report.sections["signal_audit"].get("feature_reports"):
        plot_signal_audit_dotplot(
            report.sections["signal_audit"],
            preset=preset,
            privacy_checker=_privacy_checker,
            output_dir=figures_dir,
            name="signal_audit",
            formats=formats,
            overwrite=True,
        )
        for fmt in formats:
            written[f"signal_audit.{fmt}"] = figures_dir / f"signal_audit.{fmt}"
    risk_cov_payload = report.sections.get("risk_coverage")
    if risk_cov_payload is None and "selective_classification" in report.sections:
        risk_cov_payload = report.sections["selective_classification"]
    if risk_cov_payload is not None:
        plot_risk_coverage_publication(
            _normalize_risk_coverage_payload(risk_cov_payload),
            preset=preset,
            privacy_checker=_privacy_checker,
            output_dir=figures_dir,
            name="risk_coverage",
            formats=formats,
            overwrite=True,
        )
        for fmt in formats:
            written[f"risk_coverage.{fmt}"] = figures_dir / f"risk_coverage.{fmt}"
    return written


@dataclass(frozen=True)
class AuditBundle:
    """Immutable inspection and fail-closed publication handle produced by :class:`AuditWorkflow`.

    Exposes every underlying Tier-1/Tier-2 dataclass as a direct typed attribute
    so callers never have to unpack serialized dictionaries.
    """

    report: AuditReport
    run_manifest: RunManifest
    findings: tuple[Finding, ...]
    cohort_audit: CohortAuditResult | None = None
    signal_audit: SignalAuditResult | None = None
    classification: ClassificationMetrics | None = None
    classification_ci: ClassificationCI | None = None
    calibration: CalibrationResult | None = None
    recalibration: Mapping[str, ProbabilityRecalibrator] | None = None
    site_classification: SiteGeneralizationReport | None = None
    late_fusion: StackedFusionResult | None = None
    survival: SurvivalMetrics | None = None
    kaplan_meier: KaplanMeierResult | None = None
    survival_recalibrators: Mapping[str, SurvivalRecalibrator] | None = None
    survival_calibration: SurvivalCalibrationResult | None = None
    site_survival: SiteSurvivalResult | None = None
    decision_curve: DecisionCurveResult | None = None
    survival_decision_curve: SurvivalDecisionCurveResult | None = None
    selective_classification: SelectiveClassificationResult | None = None
    perturbation_stability: Mapping[str, PerturbationStabilityResult] | None = None
    decision_flips: DecisionFlipAuditResult | None = None
    oof_classification_scores: NDArray[np.float64] | None = None
    oof_recalibrated_survival: NDArray[np.float64] | None = None

    def __post_init__(self) -> None:
        """Freeze mapping and array attributes to enforce immutability."""
        object.__setattr__(self, "findings", tuple(self.findings))
        for map_attr in ("recalibration", "survival_recalibrators", "perturbation_stability"):
            raw = getattr(self, map_attr)
            if raw is not None:
                object.__setattr__(self, map_attr, MappingProxyType(dict(raw)))
        for arr_attr in ("oof_classification_scores", "oof_recalibrated_survival"):
            raw_arr = getattr(self, arr_attr)
            if raw_arr is not None:
                frozen = np.array(raw_arr, dtype=np.float64, copy=True)
                frozen.flags.writeable = False
                object.__setattr__(self, arr_attr, frozen)

    def table1(self, *, small_cell_k: int = 5) -> PublicationTable:
        """Build a small-cell-suppressed Table 1 cohort summary from ``report``."""
        if "cohort_audit" not in self.report.sections:
            raise ContractViolationError(
                "table1() requires a cohort_audit section; call AuditWorkflow.audit_cohort() first."
            )
        return build_table1_cohort_summary(
            self.report.sections["cohort_audit"],
            small_cell_k=small_cell_k,
        )

    def table2(self, *, small_cell_k: int = 5) -> PublicationTable:
        """Build a small-cell-suppressed Table 2 evaluation summary from ``report``."""
        return build_table2_evaluation_summary(self.report, small_cell_k=small_cell_k)

    def publish(
        self,
        output_dir: str | Path,
        *,
        small_cell_k: int | None = None,
        privacy_config: PrivacyGateConfig | None = None,
        journal_preset: str = "double_column",
        figure_formats: Sequence[str] = ("pdf", "svg", "png"),
        table_formats: Sequence[str] = ("csv", "md", "tex"),
        skip_figures: bool = False,
        figure_renderer: FigureRendererFn | None = None,
        deid_receipt: str | Path | Mapping[str, Any] | None = None,
        extra_tables: Mapping[str, PublicationTable] | None = None,
        overwrite: bool = False,
    ) -> PublishedBundleResult:
        """Publish a staged, privacy-gated bundle delegating to :func:`publish_audit_bundle`."""
        resolved_renderer: FigureRendererFn | None
        if figure_renderer is not None:
            resolved_renderer = figure_renderer
        elif skip_figures:
            resolved_renderer = None
        else:
            resolved_renderer = render_audit_report_figures
        return publish_audit_bundle(
            self.report,
            output_dir,
            small_cell_k=small_cell_k,
            privacy_config=privacy_config,
            journal_preset=journal_preset,
            figure_formats=figure_formats,
            table_formats=table_formats,
            skip_figures=skip_figures,
            figure_renderer=resolved_renderer,
            deid_receipt=deid_receipt,
            extra_tables=extra_tables,
            overwrite=overwrite,
        )
