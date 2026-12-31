# SPDX-License-Identifier: Apache-2.0
"""Provenance, hashing, environment, and manifest artifacts."""

from __future__ import annotations

from pynumbra.artifacts.environment import package_version, software_environment
from pynumbra.artifacts.hashing import aggregate_sha256, sha256_array, sha256_file
from pynumbra.artifacts.manifest import (
    MANIFEST_SCHEMA,
    MANIFEST_SCHEMA_VERSION,
    CaseManifest,
    write_manifest,
)
from pynumbra.artifacts.privacy_gate import (
    DEFAULT_ALLOWED_PSEUDONYM_PREFIXES,
    DEFAULT_PSEUDONYM_ID_KEYS,
    PRIVACY_GATE_SCHEMA,
    PRIVACY_GATE_SCHEMA_VERSION,
    PrivacyGateConfig,
    PrivacyGateResult,
    PrivacyViolation,
    SmallCellSuppressionResult,
    audit_export_privacy,
    suppress_small_cells,
)
from pynumbra.artifacts.publish import (
    FigureRendererFn,
    PublishedBundleResult,
    load_and_verify_deid_receipt,
    publish_audit_bundle,
)
from pynumbra.artifacts.report import (
    AUDIT_REPORT_SCHEMA,
    AUDIT_REPORT_SCHEMA_VERSION,
    AuditReport,
    ChecklistItem,
    ChecklistStatus,
    build_audit_report,
    write_audit_report_csv_dir,
    write_audit_report_json,
    write_audit_report_markdown,
)
from pynumbra.artifacts.run_manifest import (
    RUN_MANIFEST_SCHEMA,
    RUN_MANIFEST_SCHEMA_VERSION,
    RunManifest,
    RunStatus,
    build_run_manifest,
    write_run_manifest,
)
from pynumbra.artifacts.tables import (
    PUBLICATION_TABLE_SCHEMA,
    PUBLICATION_TABLE_SCHEMA_VERSION,
    ContinuousFormat,
    PublicationTable,
    TableFormat,
    build_table1_cohort_summary,
    build_table2_evaluation_summary,
    escape_latex,
    export_publication_table,
    export_table_docx,
)

__all__ = [
    "AUDIT_REPORT_SCHEMA",
    "AUDIT_REPORT_SCHEMA_VERSION",
    "DEFAULT_ALLOWED_PSEUDONYM_PREFIXES",
    "DEFAULT_PSEUDONYM_ID_KEYS",
    "MANIFEST_SCHEMA",
    "MANIFEST_SCHEMA_VERSION",
    "PRIVACY_GATE_SCHEMA",
    "PRIVACY_GATE_SCHEMA_VERSION",
    "PUBLICATION_TABLE_SCHEMA",
    "PUBLICATION_TABLE_SCHEMA_VERSION",
    "RUN_MANIFEST_SCHEMA",
    "RUN_MANIFEST_SCHEMA_VERSION",
    "AuditReport",
    "CaseManifest",
    "ChecklistItem",
    "ChecklistStatus",
    "ContinuousFormat",
    "FigureRendererFn",
    "PrivacyGateConfig",
    "PrivacyGateResult",
    "PrivacyViolation",
    "PublicationTable",
    "PublishedBundleResult",
    "RunManifest",
    "RunStatus",
    "SmallCellSuppressionResult",
    "TableFormat",
    "aggregate_sha256",
    "audit_export_privacy",
    "build_audit_report",
    "build_run_manifest",
    "build_table1_cohort_summary",
    "build_table2_evaluation_summary",
    "escape_latex",
    "export_publication_table",
    "export_table_docx",
    "load_and_verify_deid_receipt",
    "package_version",
    "publish_audit_bundle",
    "sha256_array",
    "sha256_file",
    "software_environment",
    "suppress_small_cells",
    "write_audit_report_csv_dir",
    "write_audit_report_json",
    "write_audit_report_markdown",
    "write_manifest",
    "write_run_manifest",
]
