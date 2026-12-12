# SPDX-License-Identifier: Apache-2.0
"""Runtime software and platform environment capture."""

from __future__ import annotations

import platform
from importlib import metadata
from typing import Any

__all__ = ["package_version", "software_environment"]


def package_version(distribution_name: str = "pynumbra") -> str:
    """Return the installed version of a distribution, or ``'0+unknown'``."""
    try:
        return metadata.version(distribution_name)
    except metadata.PackageNotFoundError:
        return "0+unknown"


def software_environment() -> dict[str, Any]:
    """Return a JSON-safe summary of the runtime software environment.

    Returns
    -------
    dict[str, Any]
        Versions of ``pynumbra``, Python, NumPy, and pydicom, plus OS and machine
        architecture metadata. No hostnames, user names, or file paths are included.
    """
    return {
        "pynumbra": package_version("pynumbra"),
        "python": platform.python_version(),
        "numpy": package_version("numpy"),
        "pydicom": package_version("pydicom"),
        "platform": {
            "system": platform.system(),
            "machine": platform.machine(),
        },
    }
