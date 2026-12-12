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

- **Project license:** Apache License 2.0 (`LICENSE` in repository root), confirmed by the project owner for the public core repository.
- **No institutional ownership assertion:** Nothing in this repository asserts legal copyright ownership on behalf of any institution or individual beyond `LICENSE` and verified commit metadata.

## Cleared Items (Owner-Confirmed 2026-12-12)

- [x] **Five-tier separation policy approved:** Confirmed keeping the public core decoupled from institutional datasets, clinical infrastructure, and proprietary models.
- [x] **Apache-2.0 license confirmed:** Approved for the general-purpose `pynumbra` public core repository.
- [x] **Author contact email updated:** Personal email (`amirminaa@gmail.com`) configured in `pyproject.toml`.

## Ongoing Governance & Good-Practice Notes (Non-Blocking for `0.1.0`)

1. **Third-party dependency license review:** Verify Apache-2.0 compatibility whenever adding new optional extras (`docs/architecture/dependency-strategy.md`); never require GPL/AGPL dependencies in core `dependencies`.
2. **Institutional disclosures & approvals:** Complete applicable institutional disclosure and authorization processes before building any Tier 4 datasets or Tier 5 institutional integrations.
3. **Optional future governance decisions:** Broader trademark clearance for `PyNumbra` / `pynumbra.org` and deciding whether to adopt a Developer Certificate of Origin (`Signed-off-by`) vs. relying on Apache-2.0 Section 5 inbound = outbound (`CONTRIBUTING.md`).
