# SPDX-License-Identifier: Apache-2.0
"""Entry point for ``python -m pynumbra``."""

from __future__ import annotations

import sys

from pynumbra.cli import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
