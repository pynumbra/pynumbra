# SPDX-License-Identifier: Apache-2.0
"""Optional scikit-learn model adapter with strict feature-order and capability guarantees."""

from __future__ import annotations

import importlib
from collections.abc import Mapping, Sequence
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

from pynumbra.core.identity import CaseRef
from pynumbra.core.image import JSONValue, ProcessingStep
from pynumbra.core.tabular import FeatureTable, MultimodalCase
from pynumbra.errors import ContractViolationError, InputError, UnsupportedInputError
from pynumbra.models._helpers import parse_task
from pynumbra.models.contracts import (
    GradientResult,
    InspectionResult,
    ModelCapability,
    ModelSpec,
    ModelTask,
    PredictionBundle,
    TargetSpec,
)

__all__ = ["ScikitLearnModelAdapter"]


def _import_sklearn_validation() -> Any:
    try:
        importlib.import_module("sklearn")
        return importlib.import_module("sklearn.utils.validation")
    except ImportError as exc:
        raise UnsupportedInputError(
            "ScikitLearnModelAdapter requires the optional 'sklearn' extra. "
            "Install with `pip install 'pynumbra[sklearn]'`."
        ) from exc


class ScikitLearnModelAdapter:
    """Lazy optional adapter wrapping a fitted ``scikit-learn`` estimator or ``Pipeline``.

    Enforces exact feature-column ordering when wrapping or predicting on
    :class:`~pynumbra.core.tabular.FeatureTable` inputs rather than silently
    permuting columns, preserves separate ``probabilities`` vs. ``decision_function``
    outputs, and explicitly rejects neural-only :meth:`inspect` and
    :meth:`input_gradient` calls via :class:`~pynumbra.errors.CapabilityError`.

    Parameters
    ----------
    estimator : Any
        Fitted scikit-learn estimator or ``Pipeline`` implementing ``predict``.
    name : str
        Pseudonymous model identifier.
    task : ModelTask | str
        Scientific task family (e.g., ``ModelTask.CLASSIFICATION``,
        ``ModelTask.REGRESSION``, or ``ModelTask.SURVIVAL``).
    output_name : str, optional
        Key under which predictions are stored in :class:`PredictionBundle`.
        Defaults to ``"output"``.
    feature_names : Sequence[str] | None, optional
        Expected ordered input feature names. Defaults to
        ``estimator.feature_names_in_`` when present.
    class_names : Sequence[str] | None, optional
        Optional class labels. Defaults to stringified ``estimator.classes_``
        when present.
    checkpoint_sha256 : str | None, optional
        Optional SHA-256 hex digest of serialized estimator artifact.
    metadata : Mapping[str, JSONValue] | None, optional
        Optional JSON-serializable metadata dictionary.
    """

    def __init__(
        self,
        estimator: Any,
        *,
        name: str,
        task: ModelTask | str,
        output_name: str = "output",
        feature_names: Sequence[str] | None = None,
        class_names: Sequence[str] | None = None,
        checkpoint_sha256: str | None = None,
        metadata: Mapping[str, JSONValue] | None = None,
    ) -> None:
        sk_val = _import_sklearn_validation()
        if not (hasattr(estimator, "predict") and callable(estimator.predict)):
            raise InputError("ScikitLearnModelAdapter requires an estimator with predict().")
        try:
            sk_val.check_is_fitted(estimator)
        except Exception as exc:
            raise ContractViolationError(
                f"Estimator for model {name!r} is not fitted: {exc}"
            ) from exc

        estimator_features: tuple[str, ...] | None = None
        if hasattr(estimator, "feature_names_in_"):
            estimator_features = tuple(str(f) for f in estimator.feature_names_in_)

        if feature_names is not None:
            resolved_features = tuple(str(f) for f in feature_names)
            if not resolved_features or any(not f.strip() for f in resolved_features):
                raise ContractViolationError(
                    "feature_names must contain non-empty strings when specified."
                )
            if len(set(resolved_features)) != len(resolved_features):
                raise ContractViolationError("feature_names must not contain duplicates.")
            if estimator_features is not None and resolved_features != estimator_features:
                raise ContractViolationError(
                    f"Caller feature_names {resolved_features} conflicts with "
                    f"estimator.feature_names_in_ {estimator_features}."
                )
        elif estimator_features is not None:
            resolved_features = estimator_features
        else:
            resolved_features = ()

        n_features_in: int | None = None
        if hasattr(estimator, "n_features_in_"):
            n_features_in = int(estimator.n_features_in_)
            if resolved_features and len(resolved_features) != n_features_in:
                raise ContractViolationError(
                    f"feature_names length ({len(resolved_features)}) does not match "
                    f"estimator.n_features_in_ ({n_features_in})."
                )

        if class_names is not None:
            resolved_classes = tuple(str(c) for c in class_names)
        elif hasattr(estimator, "classes_"):
            resolved_classes = tuple(str(c) for c in estimator.classes_)
        else:
            resolved_classes = ()

        caps: set[ModelCapability] = {ModelCapability.PREDICT}
        if callable(getattr(estimator, "predict_proba", None)):
            caps.add(ModelCapability.PROBABILITIES)
        if callable(getattr(estimator, "decision_function", None)):
            caps.add(ModelCapability.LOGITS)

        meta: dict[str, JSONValue] = {
            "estimator_class": type(estimator).__name__,
            "expected_feature_names": list(resolved_features),
        }
        if n_features_in is not None:
            meta["n_features_in"] = n_features_in
        if metadata is not None:
            meta.update(dict(metadata))

        self._estimator = estimator
        self._output_name = output_name
        self._expected_features = resolved_features
        self._n_features_in = n_features_in
        self._spec = ModelSpec(
            name=name,
            adapter="sklearn",
            framework="scikit-learn",
            task=parse_task(task),
            input_axes=("sample", "feature"),
            output_names=(output_name,),
            capabilities=frozenset(caps),
            class_names=resolved_classes,
            checkpoint_sha256=checkpoint_sha256,
            metadata=meta,
        )

    @property
    def spec(self) -> ModelSpec:
        """Return the immutable model specification and capability manifest."""
        return self._spec

    def capabilities(self) -> frozenset[ModelCapability]:
        """Return declared capabilities supported by this scikit-learn adapter."""
        return self._spec.capabilities

    def predict(
        self,
        data: FeatureTable | NDArray[Any],
        *,
        case_ref: CaseRef | None = None,
    ) -> PredictionBundle:
        """Execute estimator inference on a :class:`FeatureTable` or 2D NumPy matrix."""
        lineage: list[ProcessingStep] = []
        if isinstance(data, FeatureTable):
            if self._expected_features and data.feature_names != self._expected_features:
                raise ContractViolationError(
                    f"FeatureTable columns {data.feature_names} do not match expected feature "
                    f"order {self._expected_features} for model {self._spec.name!r}."
                )
            if self._n_features_in is not None and data.n_features != self._n_features_in:
                raise ContractViolationError(
                    f"FeatureTable has {data.n_features} features, expected {self._n_features_in}."
                )
            arr = np.array(data.values, dtype=np.float64, copy=True)
            lineage.extend(data.lineage)
        else:
            raw_arr = np.asarray(data)
            if np.issubdtype(raw_arr.dtype, np.bool_):
                raise ContractViolationError("Input matrix must be numeric, not boolean.")
            try:
                arr = np.array(raw_arr, dtype=np.float64, copy=True)
            except (TypeError, ValueError) as exc:
                raise InputError(f"Input matrix must be convertible to float64: {exc}") from exc
            if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
                raise InputError(
                    f"Expected non-empty 2D matrix (n_samples, n_features), got shape {arr.shape}."
                )
            if np.isinf(arr).any():
                raise InputError("Input matrix must not contain +/-inf.")
            if self._n_features_in is not None and arr.shape[1] != self._n_features_in:
                raise ContractViolationError(
                    f"Input matrix has {arr.shape[1]} features, expected {self._n_features_in}."
                )

        logits_map: dict[str, NDArray[Any]] = {}
        probs_map: dict[str, NDArray[Any]] = {}
        cont_map: dict[str, NDArray[Any]] = {}
        try:
            if ModelCapability.PROBABILITIES in self._spec.capabilities:
                probs_map[self._output_name] = np.asarray(
                    self._estimator.predict_proba(arr), dtype=np.float64
                )
            if ModelCapability.LOGITS in self._spec.capabilities:
                logits_map[self._output_name] = np.asarray(
                    self._estimator.decision_function(arr), dtype=np.float64
                )
            if not probs_map and not logits_map:
                cont_map[self._output_name] = np.asarray(
                    self._estimator.predict(arr), dtype=np.float64
                )
        except ValueError as exc:
            raise InputError(
                f"scikit-learn estimator {self._spec.name!r} rejected input matrix "
                "(if inputs contain NaNs, wrap with an imputer in a Pipeline): "
                f"{exc}"
            ) from exc

        lineage.append(
            ProcessingStep(
                name="model.predict",
                parameters={
                    "model_name": self._spec.name,
                    "adapter": self._spec.adapter,
                    "n_samples": int(arr.shape[0]),
                    "n_features": int(arr.shape[1]),
                },
            )
        )
        return PredictionBundle(
            model_name=self._spec.name,
            task=self._spec.task,
            logits=logits_map,
            probabilities=probs_map,
            continuous_maps=cont_map,
            geometry=None,
            case_ref=case_ref,
            lineage=tuple(lineage),
        )

    def predict_case(self, case: MultimodalCase, *, modality: str) -> PredictionBundle:
        """Predict on a named tabular/omic modality inside a :class:`MultimodalCase`."""
        if not isinstance(cast(Any, case), MultimodalCase):
            raise ContractViolationError("case must be a MultimodalCase instance.")
        if modality not in case.expected_modalities:
            raise ContractViolationError(
                f"Modality {modality!r} is not in expected_modalities {case.expected_modalities}."
            )
        if modality not in case.tables:
            raise InputError(
                f"Tabular modality {modality!r} is missing (or is an imaging modality) "
                "on this MultimodalCase."
            )
        return self.predict(case.tables[modality], case_ref=case.case)

    def inspect(
        self,
        image: Any,
        layers: Sequence[str],
        *,
        case_ref: CaseRef | None = None,
        retain_arrays: bool = False,
        max_retained_bytes: int = 16 * 1024 * 1024,
    ) -> InspectionResult:
        """Reject layer activation inspection because tabular estimators expose no layer hooks."""
        del image, layers, case_ref, retain_arrays, max_retained_bytes
        self._spec.require(ModelCapability.ACTIVATIONS)
        raise AssertionError("Unreachable")  # pragma: no cover

    def input_gradient(
        self,
        image: Any,
        target: TargetSpec,
        *,
        case_ref: CaseRef | None = None,
    ) -> GradientResult:
        """Reject gradient queries because classical scikit-learn estimators expose no autograd."""
        del image, target, case_ref
        self._spec.require(ModelCapability.GRADIENTS)
        raise AssertionError("Unreachable")  # pragma: no cover
