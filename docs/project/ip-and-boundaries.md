# Intellectual Property, Licensing, and Institutional Boundaries

## Five-Tier Separation Policy

PyNumbra enforces strict architectural and legal separation across five tiers:

1. **General-purpose PyNumbra software** — This public repository (`pynumbra/pynumbra`): framework-independent contracts, generic biomedical imaging/AI utilities, and synthetic fixtures.
2. **Public research extensions** — Optional open-source adapters or benchmark recipes using public de-identified datasets only.
3. **Disease-specific research projects** — Separate repositories or study folders consuming `pynumbra` as a dependency without coupling disease-specific logic into core.
4. **Institutional clinical datasets** — Private, IRB/DUA-governed clinical datasets stored exclusively on approved institutional infrastructure (never inside this repo).
5. **Institutional models and proprietary integrations** — Private institutional models or clinical system adapters developed separately under applicable institutional authorization.

Core PyNumbra must never depend on private clinical infrastructure, institutional datasets, or proprietary models.

## Licensing

- **Provisional project license:** Apache License 2.0 (`LICENSE` in repository root), pending formal ownership, employment/appointment term, and dependency review.
- **No legal ownership assertion:** Nothing in this repository asserts legal copyright ownership on behalf of any institution or individual beyond the provisional `LICENSE` and verified commit metadata.

## Unresolved Items Requiring Owner / Legal / Institutional Review

1. **Ownership & appointment review:** Review current and upcoming institutional IP, invention-disclosure, and outside-activity policies; disclose pre-existing software through applicable channels and obtain written guidance before commercial use or formal claims.
2. **License clearance:** Confirm Apache-2.0 compatibility across all planned optional dependencies before releasing `0.1.0` to PyPI.
3. **Author email in `pyproject.toml`:** `pyproject.toml` currently retains the owner's institutional email (`amm500@pitt.edu`) copied from local Git config during `uv init`. Confirm whether to switch to a personal or GitHub noreply address before public PyPI publication.
4. **Name & trademark clearance:** Broader name clearance for `PyNumbra` / `pynumbra.org` remains pending.
5. **Contribution policy:** Decide whether to require a Developer Certificate of Origin (`Signed-off-by`) or rely strictly on Apache-2.0 Section 5 inbound = outbound (`CONTRIBUTING.md`).
