# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import ast
from pathlib import Path

import pytest

import pynumbra

_FORBIDDEN_PACKAGES = {
    "torch",
    "monai",
    "sklearn",
    "tensorflow",
    "SimpleITK",
    "nibabel",
    "matplotlib",
    "tkinter",
    "PyQt5",
    "PySide6",
    "fastapi",
    "flask",
    "streamlit",
    "scipy",
    "nnunetv2",
    "pandas",
    "skimage",
    "cv2",
    "yaml",
    "tcia_data_retriever",
}

_ALLOWED_LAZY_DYNAMIC_IMPORTS: dict[str, frozenset[str]] = {
    "analysis/channels.py": frozenset({"torch"}),
    "analysis/interventions.py": frozenset({"scipy"}),
    "core/instances.py": frozenset({"scipy"}),
    "evaluation/segmentation.py": frozenset({"scipy"}),
    "imaging/nifti.py": frozenset({"nibabel"}),
    "imaging/tcia.py": frozenset({"tcia_data_retriever"}),
    "models/graph.py": frozenset({"torch"}),
    "models/monai.py": frozenset({"monai", "torch", "yaml"}),
    "models/nnunet.py": frozenset({"nnunetv2", "torch"}),
    "models/pytorch.py": frozenset({"torch"}),
    "models/sklearn.py": frozenset({"sklearn"}),
    "studio/session.py": frozenset({"torch"}),
    "studio/workspace.py": frozenset({"torch"}),
    "viz/plotting.py": frozenset({"matplotlib"}),
}

_LAYER_ALLOWED_INTERNAL: dict[str, tuple[str, ...]] = {
    "core": ("pynumbra.core", "pynumbra.errors"),
    "artifacts": ("pynumbra.core", "pynumbra.artifacts", "pynumbra.errors"),
    "imaging": ("pynumbra.core", "pynumbra.artifacts", "pynumbra.imaging", "pynumbra.errors"),
    "models": ("pynumbra.core", "pynumbra.artifacts", "pynumbra.models", "pynumbra.errors"),
    "evaluation": (
        "pynumbra.core",
        "pynumbra.artifacts",
        "pynumbra.models",
        "pynumbra.evaluation",
        "pynumbra.errors",
    ),
    "analysis": (
        "pynumbra.core",
        "pynumbra.artifacts",
        "pynumbra.models",
        "pynumbra.analysis",
        "pynumbra.errors",
    ),
    "studio": (
        "pynumbra.core",
        "pynumbra.artifacts",
        "pynumbra.models",
        "pynumbra.evaluation",
        "pynumbra.analysis",
        "pynumbra.studio",
        "pynumbra.errors",
    ),
    "viz": ("pynumbra.core", "pynumbra.evaluation", "pynumbra.viz", "pynumbra.errors"),
    "workflow": (
        "pynumbra.core",
        "pynumbra.artifacts",
        "pynumbra.imaging",
        "pynumbra.models",
        "pynumbra.evaluation",
        "pynumbra.analysis",
        "pynumbra.viz",
        "pynumbra.workflow",
        "pynumbra.errors",
    ),
}

_NO_PYDICOM_LAYERS = frozenset(
    {"core", "artifacts", "models", "evaluation", "analysis", "studio", "viz", "workflow"}
)

_FORBIDDEN_DOMAIN_TERMS: tuple[str, ...] = (
    "brain srs",
    "radiation necrosis",
    "t1c_mri",
    "flair_mri",
    "rcbv_perfusion",
    "brain_rn_multimodal",
    "build_brain_multimodal_session",
    "brain_multimodal_fusion",
    "tumor recurrence",
    "viable_tumor",
)


def _resolve_relative_import(rel_posix: str, node: ast.ImportFrom) -> list[str]:
    """Resolve a relative ``ast.ImportFrom`` node relative to ``pynumbra/<rel_posix>``."""
    pkg_parts = list(Path(rel_posix).parts[:-1])
    up = node.level - 1
    if up > len(pkg_parts):
        suffix = node.module or ""
        return [f"<escaped>.{suffix}" if suffix else "<escaped>"]
    base_parts = ["pynumbra", *pkg_parts[: len(pkg_parts) - up]]
    if node.module is not None:
        return [".".join([*base_parts, *node.module.split(".")])]
    base_str = ".".join(base_parts)
    return [f"{base_str}.{alias.name}" for alias in node.names]


def _extract_dynamic_import_target(node: ast.Call) -> str | None:
    """Extract constant string module target from positional or ``name=`` kwarg."""
    target_node: ast.expr | None = node.args[0] if node.args else None
    if target_node is None:
        for kw in node.keywords:
            if kw.arg == "name":
                target_node = kw.value
                break
    if isinstance(target_node, ast.Constant) and isinstance(target_node.value, str):
        return target_node.value
    return None


def _collect_import_records(
    source: str,
    *,
    filename: str = "<memory>",
) -> list[tuple[str, bool, str]]:
    """Collect ``(module_name, in_function, kind)`` for static and dynamic imports."""
    tree = ast.parse(source, filename=filename)
    records: list[tuple[str, bool, str]] = []

    def _visit(
        node: ast.AST,
        *,
        in_function: bool,
        importlib_aliases: frozenset[str],
        import_module_aliases: frozenset[str],
    ) -> None:
        local_il = set(importlib_aliases)
        local_im = set(import_module_aliases)

        # Pre-pass direct imports in this block so sibling statements see aliases.
        body = getattr(node, "body", None)
        if isinstance(body, list):
            for stmt in body:
                if isinstance(stmt, ast.Import):
                    for alias in stmt.names:
                        if alias.name == "importlib":
                            local_il.add(alias.asname or "importlib")
                elif isinstance(stmt, ast.ImportFrom) and stmt.module == "importlib":
                    for alias in stmt.names:
                        if alias.name == "import_module":
                            local_im.add(alias.asname or "import_module")

        il_frozen = frozenset(local_il)
        im_frozen = frozenset(local_im)

        if isinstance(node, ast.Import):
            for alias in node.names:
                records.append((alias.name, in_function, "static"))
            return
        if isinstance(node, ast.ImportFrom):
            if node.level > 0:
                for resolved in _resolve_relative_import(filename, node):
                    records.append((resolved, in_function, "static"))
            elif node.module is not None:
                records.append((node.module, in_function, "static"))
            return
        if isinstance(node, ast.Call):
            is_import_call = False
            func = node.func
            if (
                isinstance(func, ast.Attribute)
                and func.attr == "import_module"
                and isinstance(func.value, ast.Name)
                and func.value.id in il_frozen
            ) or (isinstance(func, ast.Name) and func.id in im_frozen):
                is_import_call = True
            if is_import_call:
                target = _extract_dynamic_import_target(node)
                if target is not None:
                    records.append((target, in_function, "dynamic"))

        child_in_function = in_function
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda):
            # Decorators, parameter annotations/defaults, and return annotations
            # execute at definition time, not call time.
            def_time_nodes: set[ast.AST] = set(getattr(node, "decorator_list", ()))
            returns_node = getattr(node, "returns", None)
            if isinstance(returns_node, ast.AST):
                def_time_nodes.add(returns_node)
            for def_node in def_time_nodes:
                _visit(
                    def_node,
                    in_function=in_function,
                    importlib_aliases=il_frozen,
                    import_module_aliases=im_frozen,
                )
            for child in ast.iter_child_nodes(node):
                if child in def_time_nodes:
                    continue
                if isinstance(child, ast.arguments):
                    _visit(
                        child,
                        in_function=in_function,
                        importlib_aliases=il_frozen,
                        import_module_aliases=im_frozen,
                    )
                    continue
                _visit(
                    child,
                    in_function=True,
                    importlib_aliases=il_frozen,
                    import_module_aliases=im_frozen,
                )
            return

        for child in ast.iter_child_nodes(node):
            _visit(
                child,
                in_function=child_in_function,
                importlib_aliases=il_frozen,
                import_module_aliases=im_frozen,
            )

    _visit(
        tree,
        in_function=False,
        importlib_aliases=frozenset({"importlib"}),
        import_module_aliases=frozenset(),
    )
    return records


def _check_module_boundaries(rel_posix: str, source: str) -> list[str]:
    """Return architecture/dependency violations for a single source module."""
    violations: list[str] = []
    parts = Path(rel_posix).parts
    layer = parts[0] if parts else ""
    allowed_internal = _LAYER_ALLOWED_INTERNAL.get(layer)
    allowed_lazy = _ALLOWED_LAZY_DYNAMIC_IMPORTS.get(rel_posix, frozenset())

    for mod_name, in_function, kind in _collect_import_records(source, filename=rel_posix):
        if mod_name.startswith("<escaped>"):
            violations.append(
                f"{layer} module {rel_posix} {kind}-imports relative path escaping "
                f"package root ({mod_name!r})"
            )
            continue
        root = mod_name.split(".")[0]
        if root in _FORBIDDEN_PACKAGES:
            if kind == "static":
                violations.append(
                    f"{rel_posix} statically imports forbidden package {root!r} ({mod_name!r})"
                )
            elif not in_function:
                violations.append(
                    f"{rel_posix} dynamically imports forbidden package {root!r} "
                    f"at module/class scope ({mod_name!r})"
                )
            elif root not in allowed_lazy:
                violations.append(
                    f"{rel_posix} dynamically imports unallowlisted optional package "
                    f"{root!r} ({mod_name!r})"
                )

        if (
            allowed_internal is not None
            and mod_name.startswith("pynumbra.")
            and not mod_name.startswith(allowed_internal)
        ):
            violations.append(
                f"{layer} module {rel_posix} {kind}-imports disallowed internal module {mod_name!r}"
            )

        if layer in _NO_PYDICOM_LAYERS and root == "pydicom":
            violations.append(
                f"{layer} module {rel_posix} must not {kind}-import pydicom ({mod_name!r})"
            )

    return violations


def _check_domain_hygiene(rel_posix: str, text: str) -> list[str]:
    """Return domain-specific demo term violations found in package source text."""
    lowered = text.lower()
    return [
        f"{rel_posix} contains disease-specific demo term {term!r}"
        for term in _FORBIDDEN_DOMAIN_TERMS
        if term in lowered
    ]


def test_package_layering_and_dependency_boundaries() -> None:
    src_root = Path(pynumbra.__file__).resolve().parent
    py_files = sorted(src_root.rglob("*.py"))
    assert py_files, "Expected Python modules under pynumbra package."

    all_violations: list[str] = []
    for py_file in py_files:
        rel_posix = py_file.relative_to(src_root).as_posix()
        source = py_file.read_text(encoding="utf-8")
        all_violations.extend(_check_module_boundaries(rel_posix, source))

    assert not all_violations, "\n".join(all_violations)


def test_package_domain_hygiene() -> None:
    src_root = Path(pynumbra.__file__).resolve().parent
    violations: list[str] = []
    for py_file in sorted(src_root.rglob("*.py")):
        rel_posix = py_file.relative_to(src_root).as_posix()
        text = py_file.read_text(encoding="utf-8")
        violations.extend(_check_domain_hygiene(rel_posix, text))

    assert not violations, "\n".join(violations)


@pytest.mark.parametrize(
    "pkg",
    ["scipy", "nnunetv2", "pandas", "skimage", "cv2", "yaml", "tcia_data_retriever"],
)
def test_ast_gate_rejects_static_forbidden_packages(pkg: str) -> None:
    src = f"import {pkg}\n"
    violations = _check_module_boundaries("core/sample.py", src)
    assert any(pkg in v and "statically imports" in v for v in violations)


def test_ast_gate_rejects_dynamic_scope_allowlist_and_layer_violations() -> None:
    # Module-level dynamic import fails even when function-scoped import is allowlisted.
    mod_level = 'import importlib\nnd = importlib.import_module("scipy.ndimage")\n'
    v_mod = _check_module_boundaries("core/instances.py", mod_level)
    assert any("module/class scope" in v and "scipy" in v for v in v_mod)

    # Class-body dynamic import is treated as module/class scope and fails.
    cls_body = (
        'import importlib\nclass Foo:\n    spatial = importlib.import_module("scipy.spatial")\n'
    )
    v_cls = _check_module_boundaries("evaluation/segmentation.py", cls_body)
    assert any("module/class scope" in v and "scipy" in v for v in v_cls)

    # Function-scoped dynamic import of allowlisted accelerator passes.
    ok_lazy = (
        'import importlib\ndef helper():\n    return importlib.import_module("scipy.spatial")\n'
    )
    assert _check_module_boundaries("core/instances.py", ok_lazy) == []
    assert _check_module_boundaries("evaluation/segmentation.py", ok_lazy) == []

    # Unallowlisted module or package fails even inside a function.
    bad_mod = (
        'import importlib\ndef helper():\n    return importlib.import_module("scipy.ndimage")\n'
    )
    assert any("unallowlisted" in v for v in _check_module_boundaries("core/other.py", bad_mod))
    bad_pkg = 'import importlib\ndef helper():\n    return importlib.import_module("pandas")\n'
    assert any(
        "unallowlisted" in v and "pandas" in v
        for v in _check_module_boundaries("core/instances.py", bad_pkg)
    )

    # Cross-layer dynamic imports (including aliased importlib / import_module) fail.
    bad_pydicom = 'import importlib as il\ndef helper():\n    return il.import_module("pydicom")\n'
    assert any("pydicom" in v for v in _check_module_boundaries("core/foo.py", bad_pydicom))
    bad_studio = (
        "from importlib import import_module as im\n"
        "def helper():\n"
        '    return im("pynumbra.imaging.ct")\n'
    )
    assert any(
        "pynumbra.imaging.ct" in v and "disallowed internal module" in v
        for v in _check_module_boundaries("studio/foo.py", bad_studio)
    )


def test_ast_gate_rejects_kwarg_dynamic_imports_return_annotations_and_relative_imports() -> None:
    # Keyword name= argument to importlib.import_module is inspected at both scopes.
    kw_mod = 'import importlib\nnd = importlib.import_module(name="scipy.ndimage")\n'
    v_kw_mod = _check_module_boundaries("core/instances.py", kw_mod)
    assert any("module/class scope" in v and "scipy" in v for v in v_kw_mod)

    kw_fn = 'import importlib\ndef helper():\n    return importlib.import_module(name="pandas")\n'
    v_kw_fn = _check_module_boundaries("core/instances.py", kw_fn)
    assert any("unallowlisted" in v and "pandas" in v for v in v_kw_fn)

    kw_layer = (
        "import importlib\n"
        "def helper():\n"
        '    return importlib.import_module(name="pynumbra.imaging.ct")\n'
    )
    v_kw_layer = _check_module_boundaries("studio/foo.py", kw_layer)
    assert any("pynumbra.imaging.ct" in v and "disallowed internal module" in v for v in v_kw_layer)

    # Return annotations execute at definition time (module scope here), not call time.
    ret_sync = (
        "import importlib\n"
        'def helper() -> importlib.import_module("scipy.spatial"):\n'
        "    return None\n"
    )
    v_ret_sync = _check_module_boundaries("core/instances.py", ret_sync)
    assert any("module/class scope" in v and "scipy" in v for v in v_ret_sync)

    ret_async = (
        "import importlib\n"
        'async def helper() -> importlib.import_module("scipy.spatial"):\n'
        "    return None\n"
    )
    v_ret_async = _check_module_boundaries("evaluation/segmentation.py", ret_async)
    assert any("module/class scope" in v and "scipy" in v for v in v_ret_async)

    # Relative parent imports crossing layer boundaries or escaping package root fail.
    rel_cross = "from ..imaging import ct\n"
    v_rel_cross = _check_module_boundaries("studio/foo.py", rel_cross)
    assert any("pynumbra.imaging" in v and "disallowed internal module" in v for v in v_rel_cross)

    rel_bare = "from .. import imaging\n"
    v_rel_bare = _check_module_boundaries("studio/foo.py", rel_bare)
    assert any("pynumbra.imaging" in v and "disallowed internal module" in v for v in v_rel_bare)

    rel_escape = "from ...outside import secret\n"
    v_rel_escape = _check_module_boundaries("studio/foo.py", rel_escape)
    assert any("escaping package root" in v for v in v_rel_escape)

    # Same-layer relative import remains allowed.
    assert _check_module_boundaries("studio/workspace.py", "from .session import x\n") == []


def test_domain_hygiene_helper_catches_forbidden_terms() -> None:
    sample = 'PRESET = "brain_rn_multimodal"\nCHANNEL = "t1c_mri"\nTITLE = "Brain SRS"\n'
    violations = _check_domain_hygiene("studio/demo.py", sample)
    assert len(violations) == 3
