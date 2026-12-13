# SPDX-License-Identifier: Apache-2.0
"""Controlled modality and omic-axis ablation experiments on multimodal cases."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal, cast

import numpy as np

from pynumbra.core.findings import Finding
from pynumbra.core.tabular import MultimodalCase
from pynumbra.errors import ContractViolationError, InputError

__all__ = [
    "ModalityAblationEntry",
    "ModalityAblationResult",
    "run_modality_ablation",
]

AblationStatus = Literal["ablated", "already_missing"]


@dataclass(frozen=True)
class ModalityAblationEntry:
    """Single-modality leave-one-out ablation outcome for a :class:`MultimodalCase`."""

    modality: str
    status: AblationStatus
    ablated_score: float | None
    delta: float | None
    abs_delta: float | None

    def to_dict(self) -> dict[str, Any]:
        """Serialize ablation entry to a JSON-compatible dictionary."""
        return {
            "modality": self.modality,
            "status": self.status,
            "ablated_score": self.ablated_score,
            "delta": self.delta,
            "abs_delta": self.abs_delta,
        }


@dataclass(frozen=True)
class ModalityAblationResult:
    """Controlled modality-removal summary comparing baseline vs. ablated scores."""

    target_name: str
    baseline_score: float
    entries: tuple[ModalityAblationEntry, ...]
    findings: tuple[Finding, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Serialize ablation result to a JSON-compatible dictionary."""
        return {
            "target_name": self.target_name,
            "baseline_score": self.baseline_score,
            "entries": [entry.to_dict() for entry in self.entries],
            "findings": [f.to_dict() for f in self.findings],
        }


def _check_finite_score(label: str, raw: Any) -> float:
    if type(raw) is bool:
        raise ContractViolationError(f"{label} prediction must be scalar float, not bool.")
    try:
        val = float(raw)
    except (TypeError, ValueError) as exc:
        raise ContractViolationError(f"{label} prediction must be scalar float: {exc}") from exc
    if not np.isfinite(val):
        raise InputError(f"{label} prediction must be finite, got {val!r}.")
    return val


def run_modality_ablation(
    case: MultimodalCase,
    predict_fn: Callable[[MultimodalCase], float],
    *,
    modalities_to_ablate: Sequence[str] | None = None,
    target_name: str = "score",
) -> ModalityAblationResult:
    """Measure output sensitivity when removing individual present modalities.

    Modalities already absent from ``case`` are recorded with
    ``status="already_missing"`` and ``delta=None`` rather than fabricating
    zero deltas.

    Parameters
    ----------
    case : MultimodalCase
        Baseline multimodal biomedical case.
    predict_fn : Callable[[MultimodalCase], float]
        Prediction callable returning a scalar float for a ``MultimodalCase``.
    modalities_to_ablate : Sequence[str] | None, optional
        Ordered subset of ``case.expected_modalities`` to test. Defaults to all
        ``case.expected_modalities``.
    target_name : str, optional
        Human-readable label describing the scalar output being tracked.

    Returns
    -------
    ModalityAblationResult
        Baseline score, per-modality deltas, and methodological caveat findings.
    """
    if not isinstance(cast(Any, case), MultimodalCase):
        raise ContractViolationError("case must be a MultimodalCase instance.")
    if type(target_name) is not str or not target_name.strip():
        raise ContractViolationError("target_name must be a non-empty string.")

    if modalities_to_ablate is None:
        targets = case.expected_modalities
    else:
        targets = tuple(modalities_to_ablate)
        if not targets:
            raise ContractViolationError("modalities_to_ablate must not be empty.")
        if len(set(targets)) != len(targets):
            raise ContractViolationError(
                f"modalities_to_ablate must not contain duplicates: {targets!r}."
            )
        unknown = sorted(set(targets) - set(case.expected_modalities))
        if unknown:
            raise ContractViolationError(
                f"Unknown modalities {unknown}; expected one of {case.expected_modalities}."
            )

    baseline = _check_finite_score("baseline", predict_fn(case))

    entries: list[ModalityAblationEntry] = []
    for modality in targets:
        if not case.has_modality(modality):
            entries.append(
                ModalityAblationEntry(
                    modality=modality,
                    status="already_missing",
                    ablated_score=None,
                    delta=None,
                    abs_delta=None,
                )
            )
            continue

        ablated_case = case.with_ablated_modalities((modality,))
        ablated_score = _check_finite_score(f"ablated[{modality}]", predict_fn(ablated_case))
        delta = float(ablated_score - baseline)
        entries.append(
            ModalityAblationEntry(
                modality=modality,
                status="ablated",
                ablated_score=ablated_score,
                delta=delta,
                abs_delta=abs(delta),
            )
        )

    findings = (
        Finding(
            code="ood_ablation_caveat",
            message=(
                "Modality ablation evaluates sensitivity under explicit missingness; "
                "it does not establish biological causality or control for out-of-distribution "
                "input shifts."
            ),
            severity="info",
        ),
    )

    return ModalityAblationResult(
        target_name=target_name.strip(),
        baseline_score=baseline,
        entries=tuple(entries),
        findings=findings,
    )
