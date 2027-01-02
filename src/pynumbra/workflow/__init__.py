# SPDX-License-Identifier: Apache-2.0
"""Tier-3 high-level, provenance-tracked scientific workflow facade (ADR-0032).

Provides immutable, composable orchestration over PyNumbra Tier-1 contracts and
Tier-2 scientific functions with zero duplicated math, strict patient/site
boundary preservation, and fail-closed publication gates.
"""

from __future__ import annotations

from pynumbra.workflow.bundle import AuditBundle, render_audit_report_figures
from pynumbra.workflow.cohort import CohortDataset
from pynumbra.workflow.runner import AuditWorkflow, run_oof_survival_recalibration
from pynumbra.workflow.volumetric import RadiomicsStudyResult, VolumetricCohort

__all__ = [
    "AuditBundle",
    "AuditWorkflow",
    "CohortDataset",
    "RadiomicsStudyResult",
    "VolumetricCohort",
    "render_audit_report_figures",
    "run_oof_survival_recalibration",
]
