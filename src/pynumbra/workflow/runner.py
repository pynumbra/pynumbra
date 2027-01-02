# SPDX-License-Identifier: Apache-2.0
"""Fluent, leakage-safe Tier-3 workflow runner for tabular, classification, and survival audits."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Any, Literal, cast

import numpy as np
from numpy.typing import NDArray

from pynumbra.analysis.decision_stability import (
    DecisionFlipAuditResult,
    DecisionPolicy,
    audit_decision_flips,
)
from pynumbra.analysis.fusion import MetaLearner, StackedFusionResult, evaluate_stacked_late_fusion
from pynumbra.analysis.interventions import (
    PerturbationStabilityResult,
    evaluate_perturbation_stability,
)
from pynumbra.analysis.signal_audit import FitPredictFn, SignalAuditResult, audit_feature_signals
from pynumbra.analysis.uncertainty import (
    CalibrationResult,
    ProbabilityRecalibrator,
    RecalibrationMethod,
    RiskCoverageResult,
    SelectiveClassificationResult,
    calibration_metrics,
    fit_probability_recalibrator,
    selective_classification_curve,
)
from pynumbra.artifacts.report import build_audit_report
from pynumbra.artifacts.run_manifest import build_run_manifest
from pynumbra.core._metrics import sigmoid
from pynumbra.core.cohort_audit import CohortAuditResult
from pynumbra.core.findings import Finding
from pynumbra.core.instances import InstanceMorphometryResult
from pynumbra.core.splits import (
    CrossValidationFold,
    CrossValidationPlan,
    NestedSplitFold,
    NestedSplitPlan,
    SplitAssignment,
)
from pynumbra.core.tabular import FeatureTable
from pynumbra.errors import ContractViolationError, InputError
from pynumbra.evaluation.classification import (
    ClassificationCI,
    ClassificationMetrics,
    bootstrap_classification_ci,
    evaluate_classification,
)
from pynumbra.evaluation.decision import (
    DecisionCurveResult,
    SurvivalDecisionCurveResult,
    decision_curve_analysis,
    survival_decision_curve_analysis,
)
from pynumbra.evaluation.external import (
    SiteGeneralizationReport,
    SiteSurvivalResult,
    evaluate_site_classification,
    evaluate_site_survival,
)
from pynumbra.evaluation.survival import (
    KaplanMeierResult,
    SurvivalCalibrationResult,
    SurvivalMetrics,
    SurvivalRecalibrationMethod,
    SurvivalRecalibrator,
    apply_survival_recalibrator,
    compute_kaplan_meier,
    evaluate_horizon_survival_calibration,
    evaluate_survival,
    fit_survival_recalibrator,
    validate_survival_horizon_time,
    validate_survival_probabilities,
    validate_survival_scores,
    validate_survival_time_events,
)
from pynumbra.models.contracts import ModelAdapter
from pynumbra.workflow.bundle import AuditBundle
from pynumbra.workflow.cohort import CohortDataset

__all__ = ["AuditWorkflow", "run_oof_survival_recalibration"]

ClassificationRecalibrateMode = Literal["none", "oof_intercept", "oof_platt", "oof_temperature"]
SurvivalRecalibrateMode = Literal["none", "oof_intercept", "oof_slope_intercept"]
ScoreScale = Literal["auto", "probabilities", "logits"]


def _empty_provenance() -> Mapping[str, Any]:
    return MappingProxyType({})


def _plan_case_ids(
    plan: SplitAssignment | CrossValidationPlan | NestedSplitPlan,
) -> set[str]:
    ids: set[str] = set()
    if isinstance(plan, SplitAssignment):
        for split_recs in (plan.train, plan.val, plan.test):
            ids.update(r.case_id for r in split_recs)
    elif isinstance(plan, CrossValidationPlan):
        for fold in plan.folds:
            ids.update(r.case_id for r in fold.train)
            ids.update(r.case_id for r in fold.test)
    else:
        for nfold in plan.folds:
            ids.update(r.case_id for r in nfold.outer_train)
            ids.update(r.case_id for r in nfold.outer_test)
            for in_fold in nfold.inner_plan.folds:
                ids.update(r.case_id for r in in_fold.train)
                ids.update(r.case_id for r in in_fold.test)
    return ids


def _validate_plan_alignment(
    plan: SplitAssignment | CrossValidationPlan | NestedSplitPlan,
    sample_ids: Sequence[str],
) -> None:
    known = set(sample_ids)
    missing = _plan_case_ids(plan) - known
    if missing:
        raise ContractViolationError(
            f"Split plan references {len(missing)} case_id(s) not present in sample_ids; "
            "rebuild the plan after subsetting."
        )


_CLS_RECAL_METHODS: dict[str, RecalibrationMethod] = {
    "oof_intercept": "intercept",
    "oof_platt": "platt",
    "oof_temperature": "temperature",
}
_SURV_RECAL_METHODS: dict[str, SurvivalRecalibrationMethod] = {
    "oof_intercept": "intercept",
    "oof_slope_intercept": "slope_intercept",
}


def _iter_outer_folds(
    plan: CrossValidationPlan | NestedSplitPlan,
) -> list[tuple[str, tuple[str, ...], tuple[str, ...], NestedSplitFold | None]]:
    out: list[tuple[str, tuple[str, ...], tuple[str, ...], NestedSplitFold | None]] = []
    if isinstance(plan, CrossValidationPlan):
        for fold in plan.folds:
            assert isinstance(fold, CrossValidationFold)
            out.append(
                (
                    fold.fold_id,
                    tuple(r.case_id for r in fold.train),
                    tuple(r.case_id for r in fold.test),
                    None,
                )
            )
    else:
        for nfold in plan.folds:
            assert isinstance(nfold, NestedSplitFold)
            out.append(
                (
                    nfold.fold_id,
                    tuple(r.case_id for r in nfold.outer_train),
                    tuple(r.case_id for r in nfold.outer_test),
                    nfold,
                )
            )
    return out


def run_oof_survival_recalibration(
    times: Sequence[float] | NDArray[Any],
    events: Sequence[int] | Sequence[bool] | NDArray[Any],
    risk_scores: Sequence[float] | NDArray[Any],
    *,
    plan: CrossValidationPlan | NestedSplitPlan,
    sample_ids: Sequence[str],
    horizon_time: float,
    predicted_survival: Sequence[float] | NDArray[Any] | None = None,
    method: SurvivalRecalibrationMethod = "slope_intercept",
    clip_eps: float = 1e-6,
) -> tuple[NDArray[np.float64], dict[str, SurvivalRecalibrator], dict[str, NDArray[np.int64]]]:
    """Run strictly out-of-sample survival recalibration across cross-validation folds.

    Shared helper used by both :meth:`AuditWorkflow.evaluate_survival` and the
    ``pynumbra`` CLI so recalibration logic exists in a single tested location.

    Parameters
    ----------
    times : array_like
        1D non-negative finite follow-up times aligned with ``sample_ids``.
    events : array_like
        1D binary event indicators aligned with ``sample_ids``.
    risk_scores : array_like
        1D finite risk scores where higher indicates higher hazard.
    plan : CrossValidationPlan | NestedSplitPlan
        Validated cross-validation plan partitioning ``sample_ids``.
    sample_ids : Sequence[str]
        Ordered sample identifiers aligned row-for-row with the survival arrays.
    horizon_time : float
        Positive finite evaluation horizon in the same unit as ``times``.
    predicted_survival : array_like | None, optional
        Optional 1D predicted survival probabilities at ``horizon_time``.
    method : Literal["intercept", "slope_intercept"], optional
        Recalibration method passed to :func:`fit_survival_recalibrator`.
    clip_eps : float, optional
        Symmetrical probability clipping bound strictly in ``(0, 0.5)``.

    Returns
    -------
    tuple[numpy.ndarray, dict[str, SurvivalRecalibrator], dict[str, numpy.ndarray]]
        ``(oof_recalibrated_survival, recalibrators_by_fold_id, test_indices_by_fold_id)``.
    """
    if not isinstance(cast(Any, plan), CrossValidationPlan | NestedSplitPlan):
        raise ContractViolationError(
            "run_oof_survival_recalibration requires a CrossValidationPlan or NestedSplitPlan."
        )
    tau = validate_survival_horizon_time(horizon_time)
    times_arr, events_arr = validate_survival_time_events(times, events)
    n_samples = int(times_arr.size)
    if len(sample_ids) != n_samples:
        raise InputError(
            f"sample_ids length ({len(sample_ids)}) must match survival array length ({n_samples})."
        )
    risks = validate_survival_scores(risk_scores, name="risk_scores", expected_size=n_samples)
    pred_surv: NDArray[np.float64] | None = None
    if predicted_survival is not None:
        pred_surv = validate_survival_probabilities(predicted_survival, expected_size=n_samples)

    idx_by_case = {sid: i for i, sid in enumerate(sample_ids)}
    if len(idx_by_case) != n_samples:
        raise ContractViolationError("sample_ids must contain unique case identifiers.")
    _validate_plan_alignment(plan, sample_ids)
    oof = np.full(n_samples, np.nan, dtype=np.float64)
    recalibrators: dict[str, SurvivalRecalibrator] = {}
    test_indices: dict[str, NDArray[np.int64]] = {}

    for fold_id, train_ids, test_ids, _nested in _iter_outer_folds(plan):
        train_idx = np.asarray([idx_by_case[cid] for cid in train_ids], dtype=np.int64)
        test_idx = np.asarray([idx_by_case[cid] for cid in test_ids], dtype=np.int64)
        recal = fit_survival_recalibrator(
            times_arr[train_idx],
            events_arr[train_idx],
            risks[train_idx],
            horizon_time=tau,
            predicted_survival=(pred_surv[train_idx] if pred_surv is not None else None),
            method=method,
            clip_eps=clip_eps,
        )
        oof[test_idx] = apply_survival_recalibrator(
            recal,
            risks[test_idx],
            predicted_survival=(pred_surv[test_idx] if pred_surv is not None else None),
        )
        recalibrators[fold_id] = recal
        test_indices[fold_id] = test_idx

    if not bool(np.all(np.isfinite(oof))):
        raise InputError(
            "Cross-validation folds did not cover every row with an out-of-sample prediction."
        )
    return oof, recalibrators, test_indices


def _in_unit_interval(values: NDArray[np.float64]) -> bool:
    return bool(np.all(np.isfinite(values)) and np.all((values >= 0.0) & (values <= 1.0)))


def _fold_combat_matrices(
    table: FeatureTable,
    site_ids: Sequence[str],
    train_idx: NDArray[np.int64],
    val_idx: NDArray[np.int64],
    *,
    n_iter: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Fit ComBat strictly on ``train_idx`` and transform ``val_idx`` without mutating ``table``."""
    tr_ids = [table.sample_ids[int(i)] for i in train_idx.tolist()]
    va_ids = [table.sample_ids[int(i)] for i in val_idx.tolist()]
    tr_sites = [site_ids[int(i)] for i in train_idx.tolist()]
    va_sites = [site_ids[int(i)] for i in val_idx.tolist()]
    tr_sub = table.subset_samples(tr_ids)
    va_sub = table.subset_samples(va_ids)
    tr_harm, params = tr_sub.combat_harmonize(tr_sites, n_iter=n_iter)
    va_harm = params.transform(va_sub, va_sites)
    return (
        np.asarray(tr_harm.values, dtype=np.float64),
        np.asarray(va_harm.values, dtype=np.float64),
    )


def _extract_adapter_scores(
    adapter: ModelAdapter, table: FeatureTable
) -> tuple[NDArray[np.float64], Literal["probabilities", "logits"]]:
    bundle = adapter.predict(table.values)
    if bundle.probabilities:
        name = next(iter(bundle.probabilities))
        arr = np.asarray(bundle.probabilities[name], dtype=np.float64)
        source_scale: Literal["probabilities", "logits"] = "probabilities"
    elif bundle.logits:
        name = next(iter(bundle.logits))
        arr = np.asarray(bundle.logits[name], dtype=np.float64)
        source_scale = "logits"
    else:
        raise ContractViolationError(
            "ModelAdapter.predict(table) returned neither probabilities nor logits."
        )
    if arr.ndim == 2 and arr.shape[1] == 2:
        return np.asarray(arr[:, 1], dtype=np.float64), source_scale
    if arr.ndim == 2 and arr.shape[1] == 1:
        return np.asarray(arr[:, 0], dtype=np.float64), source_scale
    if arr.ndim == 1:
        return arr, source_scale
    raise ContractViolationError(
        f"Expected 1D or (N, 1)/(N, 2) adapter output, got shape {arr.shape}."
    )


def _dedupe_findings(findings: Sequence[Finding]) -> tuple[Finding, ...]:
    out: list[Finding] = []
    seen: set[tuple[str, str, str]] = set()
    for finding in findings:
        key = (finding.code, finding.severity, finding.message)
        if key not in seen:
            seen.add(key)
            out.append(finding)
    return tuple(out)


@dataclass(frozen=True)
class _WorkflowState:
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
    survival_risk_scores: NDArray[np.float64] | None = None
    findings: tuple[Finding, ...] = ()
    provenance: Mapping[str, Any] = field(default_factory=_empty_provenance)


class AuditWorkflow:
    """Fluent, immutable-snapshot Tier-3 orchestrator over a :class:`CohortDataset`.

    Every stage delegates directly to existing Tier-1/Tier-2 PyNumbra functions,
    threading ``patient_id``, ``site_id``, ``seed``, and ``split_digest``
    automatically and recording explicit provenance in :class:`RunManifest`.

    Parameters
    ----------
    cohort : CohortDataset
        Aligned immutable cohort container.
    plan : SplitAssignment | CrossValidationPlan | NestedSplitPlan | None, optional
        Optional validated split or cross-validation plan.
    seed : int, optional
        Non-negative deterministic PRNG seed (default ``0``).
    workflow_name : str, optional
        Workflow identifier recorded in :class:`RunManifest` (default ``"cohort_audit"``).
    """

    def __init__(
        self,
        cohort: CohortDataset,
        *,
        plan: SplitAssignment | CrossValidationPlan | NestedSplitPlan | None = None,
        seed: int = 0,
        workflow_name: str = "cohort_audit",
        _state: _WorkflowState | None = None,
    ) -> None:
        if not isinstance(cast(Any, cohort), CohortDataset):
            raise ContractViolationError("AuditWorkflow requires a CohortDataset instance.")
        if plan is not None and not isinstance(
            cast(Any, plan), SplitAssignment | CrossValidationPlan | NestedSplitPlan
        ):
            raise ContractViolationError(
                "plan must be SplitAssignment, CrossValidationPlan, NestedSplitPlan, or None."
            )
        if isinstance(seed, bool) or type(seed) is not int or seed < 0:
            raise ContractViolationError(f"seed must be a non-negative integer, got {seed!r}.")
        if type(workflow_name) is not str or not workflow_name.strip():
            raise ContractViolationError("workflow_name must be a non-empty string.")
        if plan is not None and _state is None:
            _validate_plan_alignment(plan, cohort.sample_ids)
        self.cohort = cohort
        self.plan = plan
        self.seed = seed
        self.workflow_name = workflow_name.strip()
        if _state is None:
            self._state = _WorkflowState(
                findings=tuple(cohort.findings),
                provenance=dict(cohort.provenance),
            )
        else:
            self._state = _state

    def _clone(self, **updates: Any) -> AuditWorkflow:
        return AuditWorkflow(
            self.cohort,
            plan=self.plan,
            seed=self.seed,
            workflow_name=self.workflow_name,
            _state=replace(self._state, **updates),
        )

    def audit_cohort(
        self,
        *,
        placeholder_ids: Sequence[str] | None = None,
        max_cases_per_patient_warning: int = 5,
        max_patient_share_warning: float = 0.5,
        max_missingness_gap: float = 0.15,
        max_label_discordance: float = 0.1,
        max_prevalence_spread: float = 0.15,
        max_smd_warning: float = 0.2,
        max_metadata_columns: int = 32,
    ) -> AuditWorkflow:
        """Run pre-modeling cohort integrity auditing via :meth:`CohortDataset.audit_integrity`."""
        result = self.cohort.audit_integrity(
            placeholder_ids=placeholder_ids,
            max_cases_per_patient_warning=max_cases_per_patient_warning,
            max_patient_share_warning=max_patient_share_warning,
            max_missingness_gap=max_missingness_gap,
            max_label_discordance=max_label_discordance,
            max_prevalence_spread=max_prevalence_spread,
            max_smd_warning=max_smd_warning,
            max_metadata_columns=max_metadata_columns,
        )
        return self._clone(
            cohort_audit=result,
            findings=_dedupe_findings((*self._state.findings, *result.findings)),
            provenance={
                **self._state.provenance,
                "missingness_policy": "preserved_until_fold_scorer",
            },
        )

    def audit_signals(
        self,
        *,
        feature_groups: Mapping[str, Sequence[str]] | None = None,
        perturbation_stability: Mapping[str, float] | None = None,
        fit_predict_fn: FitPredictFn | None = None,
        baseline_group: str | None = None,
        compare_pooled_vs_lso: bool = False,
        n_inner_splits: int = 5,
        min_site_samples: int = 15,
        min_stratum_samples: int = 10,
        moderate_shift_threshold: float = 0.65,
        shortcut_risk_threshold: float = 0.75,
        simpson_gap_threshold: float = 0.05,
        deduplicate_group_features: bool = True,
        n_bootstrap: int = 1000,
        ci_level: float = 0.95,
    ) -> AuditWorkflow:
        """Run label-conditioned feature signal vs. site-shortcut audit on raw ``cohort.table``."""
        if self.cohort.labels is None:
            raise ContractViolationError("audit_signals requires CohortDataset.labels.")
        if self.cohort.site_ids is None:
            raise ContractViolationError("audit_signals requires CohortDataset.site_ids.")
        groups: Mapping[str, Sequence[str]] | None
        if feature_groups is not None:
            groups = feature_groups
        elif self.cohort.blocks:
            groups = {name: blk.feature_names for name, blk in self.cohort.blocks.items()}
        else:
            groups = None

        result = audit_feature_signals(
            self.cohort.table,
            self.cohort.labels,
            self.cohort.site_ids,
            feature_groups=groups,
            perturbation_stability=perturbation_stability,
            fit_predict_fn=fit_predict_fn,
            min_site_samples=min_site_samples,
            min_stratum_samples=min_stratum_samples,
            moderate_shift_threshold=moderate_shift_threshold,
            shortcut_risk_threshold=shortcut_risk_threshold,
            simpson_gap_threshold=simpson_gap_threshold,
            deduplicate_group_features=deduplicate_group_features,
            baseline_group=baseline_group,
            compare_pooled_vs_lso=compare_pooled_vs_lso,
            n_inner_splits=n_inner_splits,
            patient_ids=self.cohort.patient_ids,
            n_bootstrap=n_bootstrap,
            ci_level=ci_level,
            seed=self.seed,
        )
        return self._clone(
            signal_audit=result,
            findings=_dedupe_findings((*self._state.findings, *result.findings)),
            provenance={
                **self._state.provenance,
                "signal_audit_feature_source": "raw_cohort_table",
            },
        )

    def evaluate_classification(
        self,
        *,
        scores: Sequence[float] | NDArray[Any] | None = None,
        fit_predict_fn: FitPredictFn | None = None,
        adapter: ModelAdapter | None = None,
        threshold: float = 0.5,
        probabilities_calibrated: bool | None = None,
        score_scale: ScoreScale = "auto",
        recalibrate: ClassificationRecalibrateMode = "none",
        combat_harmonize: bool = False,
        combat_n_iter: int = 15,
        dca_thresholds: Sequence[float] | NDArray[Any] | None = None,
        abstention_coverages: Sequence[float] = (0.2, 0.4, 0.6, 0.8, 1.0),
        n_bootstrap: int = 1000,
        ci_level: float = 0.95,
        min_site_samples: int = 10,
        simpson_gap_threshold: float = 0.05,
        n_bins: int = 10,
    ) -> AuditWorkflow:
        """Evaluate binary classification with leak-free ComBat, nested recalibration, and DCA.

        Enforces:
        - ``combat_harmonize=True`` fits ComBat strictly inside each fold's training
          indices (leaving ``self.cohort.table`` untouched for ``audit_signals``).
        - ``fit_predict_fn`` paired with ``recalibrate != "none"`` **requires** a
          :class:`NestedSplitPlan` so recalibrators fit strictly on inner-CV OOF
          predictions rather than in-sample training predictions.
        - ``score_scale`` (``"auto"``, ``"probabilities"``, or ``"logits"``) controls
          the probability link consistently across inner and outer folds and honors
          ``PredictionBundle.probabilities`` vs ``PredictionBundle.logits``.
        """
        if self.cohort.labels is None:
            raise ContractViolationError("evaluate_classification requires CohortDataset.labels.")
        provided_sources = sum(x is not None for x in (scores, fit_predict_fn, adapter))
        if provided_sources != 1:
            raise ContractViolationError(
                "Supply exactly one of scores, fit_predict_fn, or adapter."
            )
        if score_scale not in ("auto", "probabilities", "logits"):
            raise ContractViolationError(
                f"Unsupported score_scale {score_scale!r}; expected one of "
                "('auto', 'probabilities', 'logits')."
            )
        if probabilities_calibrated is not None and type(probabilities_calibrated) is not bool:
            raise InputError(
                "probabilities_calibrated must be a bool or None, got "
                f"{probabilities_calibrated!r}."
            )
        if recalibrate not in ("none", "oof_intercept", "oof_platt", "oof_temperature"):
            raise ContractViolationError(
                f"Unsupported recalibrate mode {recalibrate!r}; expected one of "
                "('none', 'oof_intercept', 'oof_platt', 'oof_temperature')."
            )
        if type(combat_harmonize) is not bool:
            raise ContractViolationError("combat_harmonize must be a boolean.")

        y = np.asarray(self.cohort.labels, dtype=np.int64)
        n_samples = int(y.size)
        idx_by_case = {cid: i for i, cid in enumerate(self.cohort.sample_ids)}
        new_prov = dict(self._state.provenance)
        new_findings: list[Finding] = list(self._state.findings)
        recal_models: dict[str, ProbabilityRecalibrator] | None = None

        if combat_harmonize:
            if fit_predict_fn is None:
                raise ContractViolationError(
                    "combat_harmonize=True requires fit_predict_fn so harmonization runs per fold."
                )
            if self.cohort.site_ids is None:
                raise ContractViolationError(
                    "combat_harmonize=True requires CohortDataset.site_ids."
                )
            if not isinstance(self.plan, CrossValidationPlan | NestedSplitPlan):
                raise ContractViolationError(
                    "combat_harmonize=True requires a CrossValidationPlan or NestedSplitPlan."
                )
            new_prov["combat_fit_scope"] = "oof_train_folds"
            new_prov["combat_n_iter"] = combat_n_iter

        if fit_predict_fn is not None:
            if recalibrate != "none":
                if not isinstance(self.plan, NestedSplitPlan):
                    raise ContractViolationError(
                        "fit_predict_fn with recalibrate != 'none' requires a NestedSplitPlan "
                        "so recalibrators are fitted strictly on inner-CV OOF predictions."
                    )
                recal_method = _CLS_RECAL_METHODS[recalibrate]
                oof_eval = np.full(n_samples, np.nan, dtype=np.float64)
                recal_models = {}
                inferred_link_modes: set[bool] = set()
                for fold_id, tr_ids, te_ids, nfold in _iter_outer_folds(self.plan):
                    assert nfold is not None
                    outer_tr_idx = np.asarray([idx_by_case[c] for c in tr_ids], dtype=np.int64)
                    outer_te_idx = np.asarray([idx_by_case[c] for c in te_ids], dtype=np.int64)
                    local_pos = {int(g): pos for pos, g in enumerate(outer_tr_idx.tolist())}
                    inner_oof = np.full(outer_tr_idx.size, np.nan, dtype=np.float64)
                    for in_fold in nfold.inner_plan.folds:
                        in_tr = np.asarray(
                            [idx_by_case[r.case_id] for r in in_fold.train], dtype=np.int64
                        )
                        in_va = np.asarray(
                            [idx_by_case[r.case_id] for r in in_fold.test], dtype=np.int64
                        )
                        if combat_harmonize:
                            assert self.cohort.site_ids is not None
                            x_tr, x_va = _fold_combat_matrices(
                                self.cohort.table,
                                self.cohort.site_ids,
                                in_tr,
                                in_va,
                                n_iter=combat_n_iter,
                            )
                        else:
                            x_tr = self.cohort.table.values[in_tr]
                            x_va = self.cohort.table.values[in_va]
                        preds_in = np.asarray(
                            fit_predict_fn(x_tr, y[in_tr], x_va), dtype=np.float64
                        )
                        for g_idx, val in zip(in_va.tolist(), preds_in.tolist(), strict=True):
                            inner_oof[local_pos[g_idx]] = val

                    if not bool(np.all(np.isfinite(inner_oof))):
                        raise InputError(
                            "Inner cross-validation folds did not produce finite scores."
                        )
                    if score_scale == "logits":
                        use_sigmoid = True
                    elif score_scale == "probabilities":
                        use_sigmoid = False
                        if not _in_unit_interval(inner_oof):
                            raise InputError(
                                "score_scale='probabilities' requires all inner OOF scores to "
                                "lie in [0.0, 1.0]."
                            )
                    else:
                        use_sigmoid = not _in_unit_interval(inner_oof)
                        inferred_link_modes.add(use_sigmoid)
                        if len(inferred_link_modes) > 1:
                            raise ContractViolationError(
                                "Outer folds inferred conflicting score_scale link modes under "
                                "score_scale='auto'; pass score_scale='logits' or "
                                "score_scale='probabilities' explicitly."
                            )

                    inner_probs = (
                        np.asarray(sigmoid(inner_oof), dtype=np.float64)
                        if use_sigmoid
                        else np.asarray(inner_oof, dtype=np.float64)
                    )
                    recal = fit_probability_recalibrator(
                        inner_probs, y[outer_tr_idx], method=recal_method
                    )
                    recal_models[fold_id] = recal
                    if combat_harmonize:
                        assert self.cohort.site_ids is not None
                        x_otr, x_ote = _fold_combat_matrices(
                            self.cohort.table,
                            self.cohort.site_ids,
                            outer_tr_idx,
                            outer_te_idx,
                            n_iter=combat_n_iter,
                        )
                    else:
                        x_otr = self.cohort.table.values[outer_tr_idx]
                        x_ote = self.cohort.table.values[outer_te_idx]
                    outer_raw = np.asarray(
                        fit_predict_fn(x_otr, y[outer_tr_idx], x_ote), dtype=np.float64
                    )
                    if not bool(np.all(np.isfinite(outer_raw))):
                        raise InputError(
                            "Outer cross-validation fold did not produce finite scores."
                        )
                    if use_sigmoid:
                        outer_probs = np.asarray(sigmoid(outer_raw), dtype=np.float64)
                    else:
                        if not _in_unit_interval(outer_raw):
                            raise InputError(
                                "Outer fold scores fell outside [0.0, 1.0] under probability "
                                "link; pass score_scale='logits' if fit_predict_fn returns "
                                "unbounded logits."
                            )
                        outer_probs = np.asarray(outer_raw, dtype=np.float64)
                    oof_eval[outer_te_idx] = recal.transform(outer_probs)
                eval_scores = oof_eval
                is_calibrated = (
                    True if probabilities_calibrated is None else probabilities_calibrated
                )
                new_prov["score_scale"] = score_scale
                new_prov["recalibration_fit_scope"] = "oof_train_folds"
                new_prov["recalibration_method"] = recal_method
                new_prov["recalibration_source"] = "inner_cv_oof"
            else:
                if not isinstance(self.plan, CrossValidationPlan | NestedSplitPlan):
                    raise ContractViolationError(
                        "fit_predict_fn requires a CrossValidationPlan or NestedSplitPlan."
                    )
                oof_raw = np.full(n_samples, np.nan, dtype=np.float64)
                for _fold_id, tr_ids, te_ids, _nfold in _iter_outer_folds(self.plan):
                    tr_idx = np.asarray([idx_by_case[c] for c in tr_ids], dtype=np.int64)
                    te_idx = np.asarray([idx_by_case[c] for c in te_ids], dtype=np.int64)
                    if combat_harmonize:
                        assert self.cohort.site_ids is not None
                        x_tr, x_te = _fold_combat_matrices(
                            self.cohort.table,
                            self.cohort.site_ids,
                            tr_idx,
                            te_idx,
                            n_iter=combat_n_iter,
                        )
                    else:
                        x_tr = self.cohort.table.values[tr_idx]
                        x_te = self.cohort.table.values[te_idx]
                    oof_raw[te_idx] = np.asarray(
                        fit_predict_fn(x_tr, y[tr_idx], x_te), dtype=np.float64
                    )
                if not bool(np.all(np.isfinite(oof_raw))):
                    raise InputError(
                        "Cross-validation folds did not produce finite scores for all rows."
                    )
                if score_scale == "probabilities" and not _in_unit_interval(oof_raw):
                    raise InputError(
                        "score_scale='probabilities' requires all scores to lie in [0.0, 1.0]."
                    )
                eval_scores = oof_raw
                if probabilities_calibrated is not None:
                    is_calibrated = probabilities_calibrated
                elif score_scale == "logits":
                    is_calibrated = False
                elif score_scale == "probabilities":
                    is_calibrated = True
                else:
                    is_calibrated = _in_unit_interval(eval_scores)
                if is_calibrated and not _in_unit_interval(eval_scores):
                    raise InputError(
                        "probabilities_calibrated=True requires all scores to lie in [0.0, 1.0]."
                    )
                new_prov["score_scale"] = score_scale
        else:
            adapter_scale: Literal["probabilities", "logits"] | None = None
            if scores is not None:
                raw_vec = np.asarray(scores, dtype=np.float64)
            else:
                raw_vec, adapter_scale = _extract_adapter_scores(
                    cast(ModelAdapter, adapter), self.cohort.table
                )
            if raw_vec.ndim != 1 or raw_vec.size != n_samples:
                raise InputError(
                    f"scores must be a 1D array of length {n_samples}, got shape {raw_vec.shape}."
                )
            if not bool(np.all(np.isfinite(raw_vec))):
                raise InputError("scores must contain only finite values.")

            effective_scale: ScoreScale = (
                adapter_scale
                if (score_scale == "auto" and adapter_scale is not None)
                else score_scale
            )
            if recalibrate != "none":
                if not isinstance(self.plan, CrossValidationPlan | NestedSplitPlan):
                    raise ContractViolationError(
                        "recalibrate != 'none' requires a CrossValidationPlan or NestedSplitPlan."
                    )
                recal_method = _CLS_RECAL_METHODS[recalibrate]
                if effective_scale == "logits":
                    probs_in = np.asarray(sigmoid(raw_vec), dtype=np.float64)
                elif effective_scale == "probabilities":
                    if not _in_unit_interval(raw_vec):
                        raise InputError(
                            "score_scale='probabilities' requires all scores to lie in [0.0, 1.0]."
                        )
                    probs_in = np.asarray(raw_vec, dtype=np.float64)
                else:
                    probs_in = (
                        np.asarray(raw_vec, dtype=np.float64)
                        if _in_unit_interval(raw_vec)
                        else np.asarray(sigmoid(raw_vec), dtype=np.float64)
                    )
                oof_cal = np.full(n_samples, np.nan, dtype=np.float64)
                recal_models = {}
                for fold_id, tr_ids, te_ids, _nfold in _iter_outer_folds(self.plan):
                    tr_idx = np.asarray([idx_by_case[c] for c in tr_ids], dtype=np.int64)
                    te_idx = np.asarray([idx_by_case[c] for c in te_ids], dtype=np.int64)
                    recal = fit_probability_recalibrator(
                        probs_in[tr_idx], y[tr_idx], method=recal_method
                    )
                    recal_models[fold_id] = recal
                    oof_cal[te_idx] = recal.transform(probs_in[te_idx])
                eval_scores = oof_cal
                is_calibrated = (
                    True if probabilities_calibrated is None else probabilities_calibrated
                )
                new_prov["score_scale"] = effective_scale
                new_prov["recalibration_fit_scope"] = "oof_train_folds"
                new_prov["recalibration_method"] = recal_method
                new_prov["recalibration_source"] = "precomputed_oof_scores"
            else:
                if effective_scale == "probabilities" and not _in_unit_interval(raw_vec):
                    raise InputError(
                        "score_scale='probabilities' requires all scores to lie in [0.0, 1.0]."
                    )
                eval_scores = raw_vec
                if probabilities_calibrated is not None:
                    is_calibrated = probabilities_calibrated
                elif effective_scale == "logits":
                    is_calibrated = False
                elif effective_scale == "probabilities":
                    is_calibrated = True
                else:
                    is_calibrated = _in_unit_interval(eval_scores)
                if is_calibrated and not _in_unit_interval(eval_scores):
                    raise InputError(
                        "probabilities_calibrated=True requires all scores to lie in [0.0, 1.0]."
                    )
                new_prov["score_scale"] = effective_scale

        if not bool(np.all(np.isfinite(eval_scores))):
            raise InputError("Cross-validation folds did not produce finite scores for all rows.")

        cls_metrics = evaluate_classification(
            y, eval_scores, threshold=threshold, probabilities_calibrated=is_calibrated
        )
        cls_ci = bootstrap_classification_ci(
            y,
            eval_scores,
            patient_ids=self.cohort.patient_ids,
            n_bootstrap=n_bootstrap,
            ci_level=ci_level,
            seed=self.seed,
        )
        new_findings.extend(cls_metrics.findings)
        new_findings.extend(cls_ci.findings)

        cal_res: CalibrationResult | None = None
        dca_res: DecisionCurveResult | None = None
        sel_res: SelectiveClassificationResult | None = None
        if is_calibrated:
            cal_res = calibration_metrics(eval_scores, y, n_bins=n_bins)
            dca_res = decision_curve_analysis(y, eval_scores, thresholds=dca_thresholds)
            sel_res = selective_classification_curve(
                y, eval_scores, threshold=threshold, coverages=abstention_coverages
            )
            new_findings.extend(cal_res.findings)
            new_findings.extend(dca_res.findings)
            new_findings.extend(sel_res.findings)

        site_cls: SiteGeneralizationReport | None = None
        if self.cohort.site_ids is not None and len(set(self.cohort.site_ids)) >= 2:
            site_cls = evaluate_site_classification(
                y,
                eval_scores,
                self.cohort.site_ids,
                patient_ids=self.cohort.patient_ids,
                n_bootstrap=n_bootstrap,
                ci_level=ci_level,
                seed=self.seed,
                probabilities_calibrated=is_calibrated,
                min_site_samples=min_site_samples,
                simpson_gap_threshold=simpson_gap_threshold,
                n_bins=n_bins,
            )
            new_findings.extend(site_cls.findings)

        return self._clone(
            classification=cls_metrics,
            classification_ci=cls_ci,
            calibration=cal_res,
            recalibration=recal_models,
            site_classification=site_cls,
            decision_curve=dca_res,
            selective_classification=sel_res,
            oof_classification_scores=eval_scores,
            findings=_dedupe_findings(new_findings),
            provenance=new_prov,
        )

    def evaluate_late_fusion(
        self,
        *,
        baseline_block: str,
        block_names: Sequence[str] | None = None,
        fit_predict_fn: FitPredictFn | None = None,
        meta_learner: MetaLearner = "logistic",
        meta_alpha: float = 1.0,
        outer_strategy: Literal["leave_site_out", "group_kfold"] = "leave_site_out",
        n_outer_splits: int = 5,
        n_inner_splits: int = 5,
        stratify: bool = False,
        n_bootstrap: int = 1000,
        ci_level: float = 0.95,
    ) -> AuditWorkflow:
        """Delegate stacked multi-block late fusion to :func:`evaluate_stacked_late_fusion`."""
        if self.cohort.labels is None:
            raise ContractViolationError("evaluate_late_fusion requires CohortDataset.labels.")
        if self.plan is not None and not isinstance(self.plan, NestedSplitPlan):
            raise ContractViolationError(
                "evaluate_late_fusion requires plan to be a NestedSplitPlan or None "
                f"(got {type(self.plan).__name__})."
            )
        if block_names is not None:
            if isinstance(block_names, str | bytes):
                raise InputError("block_names must be a sequence of block names, not a string.")
            missing_blocks = [name for name in block_names if name not in self.cohort.blocks]
            if missing_blocks:
                raise InputError(
                    f"Unknown block_names {missing_blocks!r}; available blocks: "
                    f"{sorted(self.cohort.blocks)}."
                )
            selected = {name: self.cohort.blocks[name] for name in block_names}
        else:
            selected = dict(self.cohort.blocks)
        if len(selected) < 2:
            raise ContractViolationError(
                "evaluate_late_fusion requires at least two aligned feature blocks."
            )
        if baseline_block not in selected:
            raise ContractViolationError(
                f"baseline_block {baseline_block!r} is not among selected blocks "
                f"{sorted(selected)}."
            )
        split_plan = self.plan
        result = evaluate_stacked_late_fusion(
            selected,
            self.cohort.labels,
            baseline_block=baseline_block,
            split_plan=split_plan,
            site_ids=self.cohort.site_ids,
            outer_strategy=outer_strategy,
            n_outer_splits=n_outer_splits,
            n_inner_splits=n_inner_splits,
            stratify=stratify,
            fit_predict_fn=fit_predict_fn,
            meta_learner=meta_learner,
            meta_alpha=meta_alpha,
            n_bootstrap=n_bootstrap,
            ci_level=ci_level,
            seed=self.seed,
        )
        return self._clone(
            late_fusion=result,
            findings=_dedupe_findings((*self._state.findings, *result.findings)),
        )

    def evaluate_survival(
        self,
        *,
        risk_scores: Sequence[float] | NDArray[Any],
        predicted_survival: Sequence[float] | NDArray[Any] | None = None,
        horizon_time: float | Literal["median_event_time"] | None = None,
        recalibrate: SurvivalRecalibrateMode = "none",
        dca_thresholds: Sequence[float] | NDArray[Any] | None = None,
        n_bootstrap: int = 1000,
        ci_level: float = 0.95,
        n_bins: int = 5,
        min_site_events: int = 5,
        clip_eps: float = 1e-6,
    ) -> AuditWorkflow:
        """Evaluate right-censored survival discrimination, OOF recalibration, and horizon DCA.

        By default, ``horizon_time`` must be an explicit numeric ``float`` whenever
        ``predicted_survival`` or ``recalibrate != "none"`` is requested. Passing
        ``horizon_time="median_event_time"`` explicitly opts in to computing the
        median observed event time, records ``horizon_source="median_event_time"``,
        and emits ``survival_horizon_inferred_median_event_time`` (``info``).
        """
        if self.cohort.event_times is None or self.cohort.event_observed is None:
            raise ContractViolationError(
                "evaluate_survival requires CohortDataset.event_times and event_observed."
            )
        if recalibrate not in ("none", "oof_intercept", "oof_slope_intercept"):
            raise ContractViolationError(f"Unsupported survival recalibrate mode {recalibrate!r}.")
        times = self.cohort.event_times
        events = self.cohort.event_observed
        n_samples = int(times.size)
        risks = validate_survival_scores(risk_scores, name="risk_scores", expected_size=n_samples)
        pred_surv: NDArray[np.float64] | None = None
        if predicted_survival is not None:
            pred_surv = validate_survival_probabilities(predicted_survival, expected_size=n_samples)

        new_findings: list[Finding] = list(self._state.findings)
        new_prov: dict[str, Any] = dict(self._state.provenance)

        resolved_horizon: float | None
        if horizon_time is None:
            if pred_surv is not None or recalibrate != "none":
                raise ContractViolationError(
                    "horizon_time must be an explicit positive float (or opt-in "
                    "'median_event_time') when predicted_survival or recalibrate != 'none'."
                )
            resolved_horizon = None
            new_prov["horizon_source"] = "none"
        elif horizon_time == "median_event_time":
            event_only = times[events]
            if event_only.size == 0:
                raise InputError(
                    "Cannot infer horizon_time='median_event_time' with zero observed events."
                )
            resolved_horizon = validate_survival_horizon_time(float(np.median(event_only)))
            new_prov["horizon_source"] = "median_event_time"
            new_prov["horizon_time"] = resolved_horizon
            new_findings.append(
                Finding(
                    code="survival_horizon_inferred_median_event_time",
                    severity="info",
                    message=(
                        f"horizon_time was inferred as median observed event time "
                        f"({resolved_horizon:.4g} {self.cohort.time_unit})."
                    ),
                )
            )
        else:
            resolved_horizon = validate_survival_horizon_time(horizon_time)
            new_prov["horizon_source"] = "explicit"
            new_prov["horizon_time"] = resolved_horizon

        recal_models: dict[str, SurvivalRecalibrator] | None = None
        effective_surv = pred_surv
        if recalibrate != "none":
            if not isinstance(self.plan, CrossValidationPlan | NestedSplitPlan):
                raise ContractViolationError(
                    "recalibrate != 'none' requires a CrossValidationPlan or NestedSplitPlan."
                )
            assert resolved_horizon is not None
            method = _SURV_RECAL_METHODS[recalibrate]
            effective_surv, recal_models, _test_idx = run_oof_survival_recalibration(
                times,
                events,
                risks,
                plan=self.plan,
                sample_ids=self.cohort.sample_ids,
                horizon_time=resolved_horizon,
                predicted_survival=pred_surv,
                method=method,
                clip_eps=clip_eps,
            )
            new_prov["recalibration_fit_scope"] = "oof_train_folds"
            new_prov["recalibration_method"] = method

        km_res = compute_kaplan_meier(
            times, events, time_unit=self.cohort.time_unit, ci_level=ci_level
        )
        new_findings.extend(km_res.findings)

        surv_probs_map: Mapping[float, NDArray[np.float64]] | None = None
        if effective_surv is not None and resolved_horizon is not None:
            surv_probs_map = {resolved_horizon: effective_surv}
        surv_res = evaluate_survival(times, events, risks, survival_probs_by_horizon=surv_probs_map)
        new_findings.extend(surv_res.findings)

        surv_cal: SurvivalCalibrationResult | None = None
        surv_dca: SurvivalDecisionCurveResult | None = None
        if effective_surv is not None and resolved_horizon is not None:
            surv_cal = evaluate_horizon_survival_calibration(
                times, events, effective_surv, horizon_time=resolved_horizon, n_bins=n_bins
            )
            surv_dca = survival_decision_curve_analysis(
                times,
                events,
                1.0 - effective_surv,
                horizon_time=resolved_horizon,
                thresholds=dca_thresholds,
            )
            new_findings.extend(surv_cal.findings)
            new_findings.extend(surv_dca.findings)

        site_surv: SiteSurvivalResult | None = None
        if self.cohort.site_ids is not None and len(set(self.cohort.site_ids)) >= 2:
            site_surv = evaluate_site_survival(
                times,
                events,
                risks,
                self.cohort.site_ids,
                patient_ids=self.cohort.patient_ids,
                predicted_survival=effective_surv,
                horizon_time=resolved_horizon,
                n_bootstrap=n_bootstrap,
                ci_level=ci_level,
                seed=self.seed,
                min_site_events=min_site_events,
            )
            new_findings.extend(site_surv.findings)

        return self._clone(
            survival=surv_res,
            kaplan_meier=km_res,
            survival_recalibrators=recal_models,
            survival_calibration=surv_cal,
            site_survival=site_surv,
            survival_decision_curve=surv_dca,
            oof_recalibrated_survival=(effective_surv if recalibrate != "none" else None),
            survival_risk_scores=risks,
            findings=_dedupe_findings(new_findings),
            provenance=new_prov,
        )

    def audit_perturbation_stability(
        self,
        perturbed_scores: Mapping[str, Sequence[float] | NDArray[Any]],
        *,
        baseline_scores: Sequence[float] | NDArray[Any] | None = None,
        threshold: float | None = None,
        policy: DecisionPolicy | None = None,
        reference_metrics: Sequence[Mapping[str, float | None] | InstanceMorphometryResult]
        | None = None,
        candidate_metrics: Sequence[Mapping[str, float | None] | InstanceMorphometryResult]
        | None = None,
        uncertainties: Sequence[float] | None = None,
        min_spearman_warning: float = 0.85,
        max_reclassification_warning: float = 0.15,
    ) -> AuditWorkflow:
        """Evaluate score rank stability, ICC(A,1), and optional policy decision flips."""
        if not perturbed_scores:
            raise InputError("perturbed_scores must contain at least one perturbation entry.")
        base: NDArray[np.float64] | None
        if baseline_scores is not None:
            base = np.asarray(baseline_scores, dtype=np.float64)
        elif self._state.oof_classification_scores is not None:
            base = self._state.oof_classification_scores
        elif self._state.survival_risk_scores is not None:
            base = self._state.survival_risk_scores
        else:
            raise ContractViolationError(
                "audit_perturbation_stability requires baseline_scores or a prior "
                "evaluate_classification()/evaluate_survival() call."
            )

        results: dict[str, PerturbationStabilityResult] = {}
        new_findings = list(self._state.findings)
        for name, p_scores in perturbed_scores.items():
            res = evaluate_perturbation_stability(
                base,
                p_scores,
                perturbation_name=name,
                threshold=threshold,
                min_spearman_warning=min_spearman_warning,
                max_reclassification_warning=max_reclassification_warning,
            )
            results[name] = res
            new_findings.extend(res.findings)

        flip_res: DecisionFlipAuditResult | None = self._state.decision_flips
        if policy is not None:
            if reference_metrics is None or candidate_metrics is None:
                raise ContractViolationError(
                    "reference_metrics and candidate_metrics are required when policy is provided."
                )
            flip_res = audit_decision_flips(
                reference_metrics,
                candidate_metrics,
                policy,
                case_ids=self.cohort.sample_ids,
                uncertainties=uncertainties,
            )
            new_findings.extend(flip_res.findings)

        return self._clone(
            perturbation_stability=results,
            decision_flips=flip_res,
            findings=_dedupe_findings(new_findings),
        )

    def compile(
        self,
        *,
        report_id: str = "audit_report",
        title: str = "PyNumbra Scientific Audit Report",
        run_id: str = "workflow_run",
        task_type: str | None = None,
        model: Mapping[str, Any] | None = None,
        limitations: Sequence[str] | None = None,
    ) -> AuditBundle:
        """Compile all executed stages into an immutable :class:`AuditBundle`."""
        st = self._state
        resolved_task = task_type
        if resolved_task is None:
            if st.survival is not None or st.site_survival is not None:
                resolved_task = "survival"
            elif st.classification is not None or st.site_classification is not None:
                resolved_task = "classification"
            elif st.late_fusion is not None:
                resolved_task = "multimodal"
            else:
                resolved_task = "unspecified"

        split_digest: str | None = None
        if self.plan is not None:
            split_digest = self.plan.digest()
        elif st.late_fusion is not None:
            split_digest = st.late_fusion.split_digest

        manifest_kwargs: dict[str, Any] = {
            "run_id": run_id,
            "workflow": self.workflow_name,
            "status": "completed",
            "seed": self.seed,
            "split_digest": split_digest,
            "model": dict(model) if model is not None else None,
            "parameters": dict(st.provenance),
            "input_digests": dict(self.cohort.input_digests),
            "findings": st.findings,
        }
        if limitations is not None:
            manifest_kwargs["limitations"] = tuple(limitations)
        manifest = build_run_manifest(**manifest_kwargs)

        recal_section: dict[str, Any] | None = None
        if st.survival_recalibrators:
            first_surv = next(iter(st.survival_recalibrators.values()))
            recal_section = {
                "converged": all(r.converged for r in st.survival_recalibrators.values()),
                "method": first_surv.method,
                "intercept": float(
                    np.mean([r.intercept for r in st.survival_recalibrators.values()])
                ),
                "slope": float(np.mean([r.slope for r in st.survival_recalibrators.values()])),
                "fit_scope": "oof_train_folds",
                "n_folds": len(st.survival_recalibrators),
                "folds": {k: v.to_dict() for k, v in sorted(st.survival_recalibrators.items())},
            }
        elif st.recalibration:
            first_cls = next(iter(st.recalibration.values()))
            recal_section = {
                "converged": True,
                "method": first_cls.method,
                "intercept": float(np.mean([r.intercept for r in st.recalibration.values()])),
                "slope": float(np.mean([r.slope for r in st.recalibration.values()])),
                "fit_scope": "oof_train_folds",
                "n_folds": len(st.recalibration),
                "folds": {k: v.to_dict() for k, v in sorted(st.recalibration.items())},
            }

        pert_section: PerturbationStabilityResult | None = None
        extra_sections: dict[str, Any] = {}
        if st.perturbation_stability:
            worst = min(
                st.perturbation_stability.values(),
                key=lambda r: r.spearman_rho if math.isfinite(r.spearman_rho) else float("inf"),
            )
            pert_section = worst
            extra_sections["perturbation_stability_all"] = {
                k: v.to_dict() for k, v in sorted(st.perturbation_stability.items())
            }
        if st.classification is not None:
            extra_sections["classification"] = st.classification
        if st.classification_ci is not None:
            extra_sections["classification_ci"] = st.classification_ci
        if st.late_fusion is not None:
            extra_sections["late_fusion"] = st.late_fusion
        if st.kaplan_meier is not None:
            extra_sections["kaplan_meier"] = st.kaplan_meier
        if st.survival is not None:
            extra_sections["survival"] = st.survival
        if st.selective_classification is not None:
            extra_sections["selective_classification"] = st.selective_classification
            extra_sections["risk_coverage"] = RiskCoverageResult(
                coverages=tuple(pt.coverage for pt in st.selective_classification.points),
                risks=tuple(pt.selective_error for pt in st.selective_classification.points),
                aurc=st.selective_classification.aurc,
                n_samples=st.selective_classification.n_samples,
            )

        report_kwargs: dict[str, Any] = {
            "report_id": report_id,
            "title": title,
            "task_type": resolved_task,
            "run_manifests": (manifest,),
            "cohort_audit": st.cohort_audit,
            "signal_audit": st.signal_audit,
            "site_classification": st.site_classification,
            "site_survival": st.site_survival,
            "calibration": st.calibration,
            "survival_calibration": st.survival_calibration,
            "recalibration": recal_section,
            "decision_curve": st.decision_curve,
            "survival_decision_curve": st.survival_decision_curve,
            "perturbation_stability": pert_section,
            "decision_flip_audit": st.decision_flips,
            "extra_sections": extra_sections or None,
        }
        if limitations is not None:
            report_kwargs["limitations"] = tuple(limitations)
        report = build_audit_report(**report_kwargs)

        return AuditBundle(
            report=report,
            run_manifest=manifest,
            findings=st.findings,
            cohort_audit=st.cohort_audit,
            signal_audit=st.signal_audit,
            classification=st.classification,
            classification_ci=st.classification_ci,
            calibration=st.calibration,
            recalibration=st.recalibration,
            site_classification=st.site_classification,
            late_fusion=st.late_fusion,
            survival=st.survival,
            kaplan_meier=st.kaplan_meier,
            survival_recalibrators=st.survival_recalibrators,
            survival_calibration=st.survival_calibration,
            site_survival=st.site_survival,
            decision_curve=st.decision_curve,
            survival_decision_curve=st.survival_decision_curve,
            selective_classification=st.selective_classification,
            perturbation_stability=st.perturbation_stability,
            decision_flips=st.decision_flips,
            oof_classification_scores=st.oof_classification_scores,
            oof_recalibrated_survival=st.oof_recalibrated_survival,
        )
