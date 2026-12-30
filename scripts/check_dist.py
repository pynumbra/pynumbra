# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import argparse
import sys
import tarfile
import zipfile
from pathlib import Path


def _check_wheel(wheel_path: Path) -> None:
    with zipfile.ZipFile(wheel_path) as zf:
        names = zf.namelist()
    if "pynumbra/py.typed" not in names:
        raise AssertionError(f"Wheel missing pynumbra/py.typed: {wheel_path.name}")
    if "pynumbra/studio/_static/index.html" not in names:
        raise AssertionError(f"Wheel missing pynumbra/studio/_static/index.html: {wheel_path.name}")
    if not any(n.startswith("pynumbra/studio/_static/assets/") for n in names):
        raise AssertionError(
            f"Wheel missing pynumbra/studio/_static/assets/* entries: {wheel_path.name}"
        )
    if not any(n.endswith(".dist-info/licenses/LICENSE") for n in names):
        raise AssertionError(f"Wheel missing .dist-info/licenses/LICENSE: {wheel_path.name}")
    if not any(n.endswith(".dist-info/licenses/THIRD_PARTY_NOTICES.md") for n in names):
        raise AssertionError(
            f"Wheel missing .dist-info/licenses/THIRD_PARTY_NOTICES.md: {wheel_path.name}"
        )
    ep_files = [n for n in names if n.endswith(".dist-info/entry_points.txt")]
    if not ep_files:
        raise AssertionError(f"Wheel missing .dist-info/entry_points.txt: {wheel_path.name}")
    with zipfile.ZipFile(wheel_path) as zf:
        ep_text = zf.read(ep_files[0]).decode("utf-8")
    if "pynumbra = pynumbra.cli:main" not in ep_text:
        raise AssertionError(f"Wheel entry_points.txt missing pynumbra CLI script: {ep_text!r}")
    for forbidden in ("tests/", "__pycache__/", ".pyc", "node_modules/", ".DS_Store"):
        bad = [n for n in names if forbidden in n]
        if bad:
            raise AssertionError(f"Wheel contains forbidden entries ({forbidden}): {bad[:5]}")


def _check_sdist(sdist_path: Path) -> None:
    with tarfile.open(sdist_path, "r:gz") as tf:
        names = tf.getnames()
    for required_suffix in (
        "/src/pynumbra/__init__.py",
        "/tests/conftest.py",
        "/LICENSE",
        "/THIRD_PARTY_NOTICES.md",
        "/README.md",
    ):
        if not any(n.endswith(required_suffix) for n in names):
            raise AssertionError(f"Sdist missing {required_suffix}: {sdist_path.name}")
    for forbidden in (
        ".venv",
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
        ".pyc",
        ".dcm",
        "node_modules",
        ".DS_Store",
        "docs/_build",
        "docs/_generated",
        ".ipynb_checkpoints",
        "test_agent_workflow_orchestrator.py",
    ):
        bad = [n for n in names if forbidden in n]
        if bad:
            raise AssertionError(f"Sdist contains forbidden entries ({forbidden}): {bad[:5]}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Inspect built PyNumbra wheel and sdist contents.")
    parser.add_argument("dist", nargs="?", type=Path, default=Path("dist"), help="Dist directory.")
    args = parser.parse_args(argv)

    wheels = sorted(args.dist.glob("pynumbra-*.whl"))
    sdists = sorted(args.dist.glob("pynumbra-*.tar.gz"))
    if len(wheels) != 1 or len(sdists) != 1:
        raise SystemExit(
            f"Expected 1 wheel and 1 sdist in {args.dist}, "
            f"found {len(wheels)} whl, {len(sdists)} tar.gz"
        )
    _check_wheel(wheels[0])
    _check_sdist(sdists[0])
    print(f"Distribution checks passed for {wheels[0].name} and {sdists[0].name}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
