# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path


def _run(cmd: list[str], *, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    print("+", " ".join(cmd), flush=True)
    return subprocess.run(cmd, cwd=cwd, text=True, capture_output=True, check=True)


def _venv_bin(venv_dir: Path, name: str) -> Path:
    if os.name == "nt":
        exe = f"{name}.exe" if not name.endswith(".exe") else name
        return venv_dir / "Scripts" / exe
    return venv_dir / "bin" / name


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify built PyNumbra wheel in a clean venv.")
    parser.add_argument(
        "--dist", type=Path, default=Path("dist"), help="Directory containing wheels."
    )
    parser.add_argument("--python", default="3.11", help="Python version for uv venv.")
    args = parser.parse_args(argv)

    repo_root = Path.cwd().resolve()
    dist_dir = (repo_root / args.dist).resolve() if not args.dist.is_absolute() else args.dist
    wheels = sorted(dist_dir.glob("pynumbra-*.whl"))
    if len(wheels) != 1:
        raise SystemExit(f"Expected exactly 1 wheel in {dist_dir}, found {len(wheels)}: {wheels}")
    wheel = wheels[0]

    with zipfile.ZipFile(wheel) as zf:
        stray = [n for n in zf.namelist() if Path(n).name == ".DS_Store"]
    if stray:
        raise AssertionError(f"Wheel contains .DS_Store entries: {stray}")

    with tempfile.TemporaryDirectory(prefix="pynumbra-wheel-check-") as tmp:
        tmp_path = Path(tmp)
        venv_dir = tmp_path / "venv"
        work_dir = tmp_path / "work"
        work_dir.mkdir(parents=True, exist_ok=True)

        _run(["uv", "venv", str(venv_dir), "--python", args.python])
        py_exe = _venv_bin(venv_dir, "python")
        cli_exe = _venv_bin(venv_dir, "pynumbra")

        _run(["uv", "pip", "install", "--python", str(py_exe), str(wheel)])

        # Verify import location is site-packages inside the clean venv, not repo src/
        imp = _run(
            [
                str(py_exe),
                "-c",
                "import pathlib, pynumbra; print(pathlib.Path(pynumbra.__file__).resolve())",
            ],
            cwd=work_dir,
        )
        installed_path = Path(imp.stdout.strip())
        src_dir = (repo_root / "src").resolve()
        if src_dir in installed_path.parents:
            raise AssertionError(f"Imported from repo src/ instead of wheel: {installed_path}")
        if "site-packages" not in installed_path.as_posix():
            raise AssertionError(f"Expected site-packages import path, got: {installed_path}")

        # CLI smoke tests from temp cwd
        _run([str(cli_exe), "--version"], cwd=work_dir)

        # Zero-extras install must not silently pull optional extras.
        for optional_module in ("cryptography", "docx", "matplotlib"):
            probe = subprocess.run(
                [str(py_exe), "-c", f"import {optional_module}"],
                cwd=work_dir,
                text=True,
                capture_output=True,
                check=False,
            )
            if probe.returncode == 0:
                raise AssertionError(
                    f"Optional module {optional_module!r} present in zero-extras venv."
                )
        _run([str(cli_exe), "deid", "--help"], cwd=work_dir)
        _run([str(cli_exe), "report", "--help"], cwd=work_dir)
        phantom_dir = work_dir / "phantom"
        manifest_path = work_dir / "case.manifest.json"
        _run([str(cli_exe), "ct", "phantom", str(phantom_dir)], cwd=work_dir)
        _run([str(cli_exe), "discover", str(phantom_dir), "--json"], cwd=work_dir)
        _run(
            [
                str(cli_exe),
                "ct",
                "inspect",
                str(phantom_dir),
                "--case-id",
                "WHEEL-001",
                "--manifest",
                str(manifest_path),
            ],
            cwd=work_dir,
        )
        if not manifest_path.is_file():
            raise AssertionError("Manifest was not created during wheel smoke test.")

        # Install pytest and run repository test suite against the installed wheel
        _run(["uv", "pip", "install", "--python", str(py_exe), "pytest>=8"])
        pytest_env = os.environ.copy()
        tests_dir = str(repo_root / "tests")
        existing_pythonpath = pytest_env.get("PYTHONPATH")
        pytest_env["PYTHONPATH"] = (
            f"{tests_dir}{os.pathsep}{existing_pythonpath}" if existing_pythonpath else tests_dir
        )
        res = subprocess.run(
            [
                str(py_exe),
                "-m",
                "pytest",
                tests_dir,
                "-c",
                str(repo_root / "pyproject.toml"),
                "--ignore",
                str(repo_root / "tests" / "reference"),
            ],
            cwd=work_dir,
            env=pytest_env,
            text=True,
            capture_output=False,
            check=False,
        )
        if res.returncode != 0:
            return res.returncode

    print(f"Verified wheel cleanly on Python {args.python}: {wheel.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
