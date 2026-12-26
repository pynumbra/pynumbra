# Contributing to PyNumbra

Thank you for your interest in PyNumbra! PyNumbra is a research-use-only scientific software library; correctness, reproducibility, and explicit failure modes take precedence over feature count.

## Development Setup

PyNumbra uses [`uv`](https://docs.astral.sh/uv/) and targets Python 3.11+.

```sh
git clone https://github.com/pynumbra/pynumbra.git
cd pynumbra
uv sync --group reference
```

Run the full local check suite before opening a pull request:

```sh
uv run ruff check .
uv run ruff format --check .
uv run pyright
uv run pytest --cov --cov-report=term-missing
PYNUMBRA_REQUIRE_REFERENCE=1 uv run pytest tests/reference
```

## Scientific & Engineering Standards

- **Read ADRs first:** Check `docs/adr/` and `docs/architecture/overview.md` before proposing structural changes or new dependencies.
- **Layering & minimal core:** Keep `core/` free of `pydicom`, ML frameworks, and UI libraries. Heavy optional frameworks belong in separate dependency groups/extras.
- **Explicit units and coordinates:** Document array axis order, physical units (`"mm"`, `"HU"`), and coordinate systems (`"LPS"` / `"RAS"`) in NumPy-style docstrings.
- **Test categories:**
  - `tests/unit/` — Contract invariants, hashing, coordinate helpers, and package layering rules.
  - `tests/scientific/` — Analytical/hand-computed expected geometry and Hounsfield Unit values.
  - `tests/contracts/` — Explicit rejections for malformed, inconsistent, or unsupported inputs.
  - `tests/integration/` — End-to-end CLI, reproducibility, and privacy-leak checks.
  - `tests/reference/` — Cross-validation against third-party reference libraries (`SimpleITK`, `nibabel`, `scikit-learn`, `lifelines`; `PYNUMBRA_REQUIRE_REFERENCE=1`).
- **Method documentation:** New scientific algorithms require a method card under `docs/methods/` detailing assumptions, tolerances, and limitations.

## Privacy & Licensing

- **Synthetic or public de-identified data only.** Never attach patient data, clinical dates, or private `.dcm` files to issues or pull requests.
- **License:** Contributions are submitted under the terms of Apache-2.0 (Section 5: inbound = outbound). Whether to adopt a Developer Certificate of Origin (DCO) sign-off policy remains an open maintainer decision.
- **Third-party code:** Never copy external code without documented provenance and Apache-2.0-compatible licensing.
