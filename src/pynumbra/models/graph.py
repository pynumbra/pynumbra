# SPDX-License-Identifier: Apache-2.0
"""Executed computation graph tracing distinguishing static definition from runtime flow."""

from __future__ import annotations

import importlib
import weakref
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast

from numpy.typing import NDArray

from pynumbra.core.findings import Finding
from pynumbra.core.image import SpatialImage
from pynumbra.errors import CapabilityError
from pynumbra.models.contracts import ModelAdapter, ModelCapability
from pynumbra.models.pytorch import PyTorchModelAdapter

__all__ = [
    "ExecutedGraph",
    "GraphEdge",
    "GraphNode",
    "trace_executed_graph",
]


@dataclass(frozen=True)
class GraphNode:
    """Single executed module invocation captured during a live forward pass."""

    node_id: str
    module_name: str
    module_type: str
    call_index: int
    execution_order: int
    parent_path: str | None
    depth: int
    is_leaf: bool
    param_count: int
    input_shapes: tuple[tuple[int, ...], ...]
    output_shapes: tuple[tuple[int, ...], ...]
    dtype: str | None

    def to_dict(self) -> dict[str, Any]:
        """Serialize execution node metadata and tensor shapes to JSON."""
        return {
            "node_id": self.node_id,
            "module_name": self.module_name,
            "module_type": self.module_type,
            "call_index": self.call_index,
            "execution_order": self.execution_order,
            "parent_path": self.parent_path,
            "depth": self.depth,
            "is_leaf": self.is_leaf,
            "param_count": self.param_count,
            "input_shapes": [list(s) for s in self.input_shapes],
            "output_shapes": [list(s) for s in self.output_shapes],
            "dtype": self.dtype,
        }


@dataclass(frozen=True)
class GraphEdge:
    """Directed runtime data-flow edge between producer and consumer graph nodes."""

    source: str
    target: str
    tensor_shape: tuple[int, ...]
    dtype: str | None

    def to_dict(self) -> dict[str, Any]:
        """Serialize directed tensor edge to a JSON dictionary."""
        return {
            "source": self.source,
            "target": self.target,
            "tensor_shape": list(self.tensor_shape),
            "dtype": self.dtype,
        }


@dataclass(frozen=True)
class ExecutedGraph:
    """Actual executed forward computation DAG paired with static-branch diagnostics."""

    model_name: str
    trace_method: str
    fx_traceable: bool
    nodes: tuple[GraphNode, ...]
    edges: tuple[GraphEdge, ...]
    unexecuted_modules: tuple[str, ...]
    findings: tuple[Finding, ...] = ()

    def reused_modules(self) -> tuple[str, ...]:
        """Return sorted module names invoked more than once during the forward pass."""
        counts: dict[str, int] = defaultdict(int)
        for node in self.nodes:
            counts[node.module_name] += 1
        return tuple(sorted(name for name, cnt in counts.items() if cnt > 1))

    def to_mermaid(self) -> str:
        """Render the executed DAG as a quoted Mermaid ``flowchart TD`` diagram."""
        lines = ["flowchart TD"]
        used_ids: dict[str, str] = {"input": "n_input", "output": "n_output"}
        lines.append('  n_input(["Input"])')
        for idx, node in enumerate(self.nodes):
            safe_id = f"n_{idx}"
            used_ids[node.node_id] = safe_id
            shape_str = (
                "x".join(str(d) for d in node.output_shapes[0]) if node.output_shapes else "?"
            )
            label = f"{node.node_id} ({node.module_type}) [{shape_str}]"
            lines.append(f'  {safe_id}["{label}"]')
        lines.append('  n_output(["Output"])')
        for edge in self.edges:
            src = used_ids.get(edge.source)
            dst = used_ids.get(edge.target)
            if src is not None and dst is not None:
                e_shape = "x".join(str(d) for d in edge.tensor_shape)
                lines.append(f'  {src} -->|"{e_shape}"| {dst}')
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        """Serialize executed graph nodes, edges, reused/unexecuted modules, and findings."""
        return {
            "model_name": self.model_name,
            "trace_method": self.trace_method,
            "fx_traceable": self.fx_traceable,
            "nodes": [n.to_dict() for n in self.nodes],
            "edges": [e.to_dict() for e in self.edges],
            "reused_modules": list(self.reused_modules()),
            "unexecuted_modules": list(self.unexecuted_modules),
            "findings": [f.to_dict() for f in self.findings],
        }


def _collect_tensors(torch: Any, obj: object) -> list[Any]:
    out: list[Any] = []
    if isinstance(obj, torch.Tensor):
        out.append(obj)
    elif isinstance(obj, tuple | list):
        seq = cast(Sequence[object], obj)
        for item in seq:
            out.extend(_collect_tensors(torch, item))
    elif isinstance(obj, Mapping):
        mapping = cast(Mapping[object, object], obj)
        for val in mapping.values():
            out.extend(_collect_tensors(torch, val))
    return out


def trace_executed_graph(
    adapter: ModelAdapter,
    image: SpatialImage | NDArray[Any],
    *,
    include_containers: bool = False,
    attempt_fx: bool = True,
) -> ExecutedGraph:
    """Trace the actual runtime execution graph of a PyTorch model adapter.

    Combines live PyTorch forward hooks (recording true executed order, dynamic
    control-flow skips, reused module ``call_index``, and tensor edges) with
    an optional non-fatal ``torch.fx.symbolic_trace`` check. Raises
    :class:`~pynumbra.errors.CapabilityError` loudly if the adapter does not
    expose ``ModelCapability.ACTIVATIONS``.
    """
    if ModelCapability.ACTIVATIONS not in adapter.capabilities() or not isinstance(
        adapter, PyTorchModelAdapter
    ):
        raise CapabilityError(
            "activations",
            adapter.spec.name,
            f"Adapter {adapter.spec.name!r} does not support executed graph tracing "
            "(requires ModelCapability.ACTIVATIONS on PyTorchModelAdapter).",
        )

    torch = importlib.import_module("torch")
    module = adapter.module

    named_mods = dict(module.named_modules())
    leaf_names = {
        name for name, sub in named_mods.items() if name and len(list(sub.children())) == 0
    }
    target_names = sorted(
        name for name in named_mods if name and (include_containers or name in leaf_names)
    )

    # Use weakref.finalize so intermediate activations are evicted immediately when freed
    # instead of pinning every tensor alive for the entire forward pass.
    producer_by_id: dict[int, str] = {}
    finalizers_by_id: dict[int, weakref.finalize[Any, Any]] = {}
    call_counts: dict[str, int] = defaultdict(int)
    nodes: list[GraphNode] = []
    edges: list[GraphEdge] = []
    seen_edges: set[tuple[str, str, tuple[int, ...]]] = set()
    handles: list[Any] = []

    def _on_tensor_freed(tid: int) -> None:
        producer_by_id.pop(tid, None)
        finalizers_by_id.pop(tid, None)

    def _track_producer(tensor: Any, node_id: str, *, overwrite: bool = True) -> None:
        tid = id(tensor)
        if overwrite:
            producer_by_id[tid] = node_id
        else:
            producer_by_id.setdefault(tid, node_id)
        existing = finalizers_by_id.get(tid)
        if existing is None or not existing.alive:
            try:
                fin = weakref.finalize(tensor, _on_tensor_freed, tid)
                fin.atexit = False
                finalizers_by_id[tid] = fin
            except TypeError:
                # Non-weakref-able tensor proxies are still cleared unconditionally in finally.
                pass

    def _add_edge(src: str, dst: str, tensor: Any) -> None:
        shape = tuple(int(d) for d in tensor.shape)
        key = (src, dst, shape)
        if src != dst and key not in seen_edges:
            seen_edges.add(key)
            dtype = str(tensor.dtype).replace("torch.", "")
            edges.append(GraphEdge(source=src, target=dst, tensor_shape=shape, dtype=dtype))

    def _root_pre_hook(_mod: Any, inputs: tuple[Any, ...]) -> None:
        for t in _collect_tensors(torch, inputs):
            _track_producer(t, "input", overwrite=False)

    def _root_fwd_hook(_mod: Any, _inputs: tuple[Any, ...], output: Any) -> None:
        for out_t in _collect_tensors(torch, output):
            src_id = producer_by_id.get(id(out_t))
            if src_id is not None:
                _add_edge(src_id, "output", out_t)

    def _make_hook(layer_name: str, submod: Any):
        is_leaf = layer_name in leaf_names
        depth = layer_name.count(".") + 1
        parent = layer_name.rsplit(".", 1)[0] if "." in layer_name else None
        mod_type = type(submod).__name__
        p_count = sum(int(p.numel()) for p in submod.parameters(recurse=is_leaf))

        def _hook(_mod: Any, inputs: tuple[Any, ...], output: Any) -> None:
            idx = call_counts[layer_name]
            call_counts[layer_name] += 1
            node_id = f"{layer_name}#{idx}"
            order = len(nodes)

            in_ts = _collect_tensors(torch, inputs)
            out_ts = _collect_tensors(torch, output)
            for t in in_ts:
                src_node = producer_by_id.get(id(t), "input")
                _add_edge(src_node, node_id, t)
            for t in out_ts:
                _track_producer(t, node_id, overwrite=True)

            dtype_str = str(out_ts[0].dtype).replace("torch.", "") if out_ts else None
            nodes.append(
                GraphNode(
                    node_id=node_id,
                    module_name=layer_name,
                    module_type=mod_type,
                    call_index=idx,
                    execution_order=order,
                    parent_path=parent,
                    depth=depth,
                    is_leaf=is_leaf,
                    param_count=p_count,
                    input_shapes=tuple(tuple(int(d) for d in t.shape) for t in in_ts),
                    output_shapes=tuple(tuple(int(d) for d in t.shape) for t in out_ts),
                    dtype=dtype_str,
                )
            )

        return _hook

    try:
        handles.append(module.register_forward_pre_hook(_root_pre_hook))
        handles.append(module.register_forward_hook(_root_fwd_hook))
        for name in target_names:
            handles.append(
                named_mods[name].register_forward_hook(_make_hook(name, named_mods[name]))
            )
        adapter.predict(image)
    finally:
        for h in handles:
            h.remove()
        for fin in list(finalizers_by_id.values()):
            fin.detach()
        finalizers_by_id.clear()
        producer_by_id.clear()

    unexecuted = tuple(sorted(name for name in leaf_names if call_counts.get(name, 0) == 0))

    findings: list[Finding] = []
    fx_traceable = False
    trace_method = "runtime_hooks"
    if attempt_fx:
        try:
            fx = importlib.import_module("torch.fx")
            fx.symbolic_trace(module)
            fx_traceable = True
            trace_method = "runtime_hooks+fx"
        except Exception:
            fx_traceable = False
            findings.append(
                Finding(
                    code="fx_fallback_to_runtime_hooks",
                    severity="info",
                    message=(
                        "torch.fx symbolic tracing was unsupported on dynamic control flow; "
                        "recorded actual executed graph strictly from runtime hooks."
                    ),
                )
            )

    if unexecuted:
        findings.append(
            Finding(
                code="unexecuted_branches_detected",
                severity="info",
                message=(
                    f"{len(unexecuted)} static module(s) were not executed on this input: "
                    f"{list(unexecuted)}."
                ),
            )
        )

    graph = ExecutedGraph(
        model_name=adapter.spec.name,
        trace_method=trace_method,
        fx_traceable=fx_traceable,
        nodes=tuple(nodes),
        edges=tuple(edges),
        unexecuted_modules=unexecuted,
        findings=tuple(findings),
    )
    reused = graph.reused_modules()
    if reused:
        findings.append(
            Finding(
                code="reused_modules_detected",
                severity="info",
                message=f"Modules invoked multiple times in forward pass: {list(reused)}.",
            )
        )
        graph = ExecutedGraph(
            model_name=graph.model_name,
            trace_method=graph.trace_method,
            fx_traceable=graph.fx_traceable,
            nodes=graph.nodes,
            edges=graph.edges,
            unexecuted_modules=graph.unexecuted_modules,
            findings=tuple(findings),
        )
    return graph
