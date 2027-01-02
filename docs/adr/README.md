# Architecture Decision Records

Decisions are recorded here before major structural or dependency commitments. Statuses: **Proposed**, **Accepted**, **Superseded**, **Deprecated**.

| ADR | Title | Status |
| --- | --- | --- |
| [0001](0001-python-first-modular-architecture.md) | Python-first modular local-first architecture | Accepted |
| [0002](0002-core-vs-optional-dependencies.md) | Core vs. optional dependencies and `uv` tooling | Accepted |
| [0003](0003-spatial-representation-and-coordinates.md) | Spatial data representation and coordinate conventions | Accepted |
| [0004](0004-provenance-and-case-manifest.md) | Provenance and reproducible case manifest strategy | Accepted (store Proposed) |
| [0005](0005-reuse-vs-custom-implementation.md) | Reuse vs. custom implementation for DICOM CT loading | Accepted |
| [0006](0006-scientific-testing-philosophy.md) | Scientific testing philosophy | Accepted |
| [0007](0007-model-and-task-adapter-boundaries.md) | Model and task adapter boundaries with capability negotiation | Accepted |
| [0008](0008-ui-independence.md) | User-interface independence | Accepted |
| [0009](0009-research-use-only-scope.md) | Research-use-only scope | Accepted |
| [0010](0010-institutional-integration-boundaries.md) | Institutional integration boundaries | Accepted (review pending) |
| [0011](0011-contracts-as-stdlib-dataclasses.md) | Core contracts as stdlib frozen dataclasses | Accepted (revisit) |
| [0012](0012-optional-tcia-manifest-retrieval.md) | Optional TCIA manifest retrieval (`tcia` extra) | Accepted |
| [0013](0013-spatial-resampling-and-optional-nifti.md) | Core spatial resampling and optional NIfTI interchange (`nifti` extra) | Accepted |
| [0014](0014-optional-pytorch-adapter-and-introspection.md) | Optional PyTorch adapter, hook introspection, and patient splits (`torch` extra) | Accepted |
| [0015](0015-evaluation-analysis-and-run-manifest.md) | Segmentation evaluation, capability-negotiated analysis plugins, and RunManifest | Accepted |
| [0016](0016-multiomics-tabular-classification-and-survival.md) | Multi-omic tabular contracts, classification/survival metrics, and modality ablation | Accepted |
| [0017](0017-optional-sklearn-and-monai-adapters.md) | Optional scikit-learn and MONAI sliding-window adapters | Accepted |
| [0018](0018-dose-evaluation-and-longitudinal-qc.md) | Dose prediction evaluation and longitudinal registration QC gates | Accepted |
| [0019](0019-clinical-nlp-representation-and-failure-discovery.md) | Clinical NLP provenance auditing, representation geometry, and failure discovery | Accepted |
| [0020](0020-executed-graph-channel-ablation-and-studio.md) | Executed graph tracing, channel diagnostics/ablation, and PyNumbra Studio | Accepted |
| [0021](0021-multimodality-radiobiology-clinical-qa-and-viz.md) | Multi-modality DICOM/SEG ingestion, radiobiology, clinical QA analytics, and `[viz]` extra | Accepted |
| [0022](0022-signal-audit-attribution-sanity-and-out-of-sample-combat.md) | Label-conditioned signal audit, attribution sanity gates, and out-of-sample ComBat | Accepted |
| [0023](0023-multisite-splits-tripod-calibration-triage-and-serialization.md) | Multi-site splits, TRIPOD+AI calibration & recalibration, selective abstention, and safe serialization | Accepted |
| [0024](0024-contour-perturbation-preprocessing-multimodal-radiomics-and-roi-attribution.md) | Spacing-aware contour perturbation QA, affine-preserving preprocessing, deduplicated multimodal radiomics, and ROI attribution localization | Accepted |
| [0025](0025-multi-instance-morphometry-decision-flip-audit-and-external-seg-adapters.md) | Domain-agnostic multi-instance 3D morphometry, size-stratified instance evaluation, decision-flip auditing, and safe external segmentation adapters | Accepted |
| [0026](0026-domain-agnostic-cohort-integrity-auditing.md) | Domain-agnostic pre-modeling cohort integrity auditing | Accepted |
| [0027](0027-survival-external-recalibration-multisite-and-dca.md) | External survival recalibration, multi-site survival evaluation, and survival decision curve analysis | Accepted |
| [0028](0028-audit-report-and-reporting-checklist-provenance.md) | AuditReport and reporting-checklist provenance | Accepted |
| [0029](0029-statistical-inference-nested-cv-and-late-fusion.md) | Pure-NumPy statistical inference, nested CV splits, and stacked late-fusion comparator | Accepted |
| [0030](0030-outbound-privacy-gate-and-publication-bundles.md) | Outbound privacy gate, small-cell suppression, and publication bundles | Accepted |
| [0031](0031-broker-ready-deidentification-and-linkage-vault.md) | Broker-ready de-identification pipeline and separated linkage vault | Accepted |
| [0032](0032-three-tier-layered-workflow-api.md) | Three-tier layered workflow API (`pynumbra.workflow`) | Accepted |

See [template.md](template.md) for adding new ADRs.
