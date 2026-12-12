# ADR-0009: Research-Use-Only Scope

- **Status:** Accepted
- **Date:** 2026-12-11

## Context

Biomedical AI infrastructure handles radiological formats and quantitative metrics that could be misconstrued as clinically validated tools if boundaries are unclear.

## Decision

Restrict PyNumbra explicitly to research use only across package metadata, README, CLI summaries, and exported `CaseManifest.limitations`. Do not claim clinical validity, diagnostic utility, or deliverable radiotherapy planning.

## Consequences

- Clear regulatory and scientific expectation-setting for collaborators and downstream users.
- Any future clinical translation effort requires separate institutional governance, regulatory assessment, and prospective validation outside this core library.

## Alternatives Considered

- Omitting explicit disclaimers in pre-alpha releases; rejected on scientific integrity and safety grounds.

## Open Questions

- None.
