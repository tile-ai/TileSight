"""Frozen Stage B inventory and compatibility-manifest contracts.

The contracts in this module only describe observations and reconciliation
results.  They do not discover code, assign catalog ownership, or participate
in the normal profiling path.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from typing import Any, TypeAlias

from ..types import EvidenceStage, require_catalog_id

INVENTORY_SCHEMA_VERSION = "1.0"
COMPATIBILITY_MANIFEST_SCHEMA_VERSION = "1.0"

_DIGEST_PATTERN = re.compile(r"sha256:[0-9a-f]{64}")
_DIAGNOSTIC_PATTERN = re.compile(r"INV_[A-Z][A-Z0-9_]*")
_SCHEMA_VERSION_PATTERN = re.compile(r"(?:0|[1-9]\d*)\.(?:0|[1-9]\d*)")

JsonScalar: TypeAlias = None | str | int | bool
NormalizedValue: TypeAlias = JsonScalar | tuple["NormalizedValue", ...]
NormalizedPayload: TypeAlias = tuple[tuple[str, NormalizedValue], ...]


class ObservationKind(str, Enum):
    SEMANTIC_HANDLER = "semantic_handler"
    PHYSICAL_EXTRACTOR_REGISTRATION = "physical_extractor_registration"
    ARTIFACT_PROVIDER = "artifact_provider"
    ARTIFACT_PATTERN_CANDIDATE = "artifact_pattern_candidate"
    KNOWN_FINGERPRINT = "known_fingerprint"
    DIAGNOSTIC_EMISSION = "diagnostic_emission"
    PERMANENT_TEST_CLAIM = "permanent_test_claim"
    DECLARED_SYMBOL = "declared_symbol"
    PROJECTOR_REFERENCE = "projector_reference"
    PROJECTOR_CANDIDATE = "projector_candidate"
    LEGACY_REFERENCE = "legacy_reference"
    UPSTREAM_SOURCE_LOCATOR = "upstream_source_locator"


class ScanCompleteness(str, Enum):
    COMPLETE = "complete"
    PARTIAL = "partial"
    FAILED = "failed"


class CaptureMode(str, Enum):
    PREVIEW = "preview"
    PUBLISHED = "published"


class ReconciliationStatus(str, Enum):
    MATCHED = "matched"
    OBSERVED_UNOWNED = "observed_unowned"
    DECLARED_UNOBSERVED = "declared_unobserved"
    OWNERSHIP_AMBIGUOUS = "ownership_ambiguous"
    PAYLOAD_DRIFT = "payload_drift"
    EVIDENCE_UNRESOLVED = "evidence_unresolved"
    SCANNER_FAILED = "scanner_failed"


class IssueSeverity(str, Enum):
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"


class ConditionResult(str, Enum):
    PROVED = "proved"
    DISPROVED = "disproved"
    UNRESOLVED = "unresolved"


def _require_text(value: Any, label: str) -> None:
    if type(value) is not str or not value or value.strip() != value:
        raise ValueError(f"{label} must be normalized non-empty text")


def _require_optional_text(value: Any, label: str) -> None:
    if value is not None:
        _require_text(value, label)


def _require_digest(value: Any, label: str) -> None:
    if type(value) is not str or _DIGEST_PATTERN.fullmatch(value) is None:
        raise ValueError(f"{label} must be a lowercase sha256 digest")


def _require_schema_version(value: Any, label: str) -> None:
    if type(value) is not str or _SCHEMA_VERSION_PATTERN.fullmatch(value) is None:
        raise ValueError(f"{label} must be a major.minor schema version")


def _require_current_schema_version(value: Any, current: str, label: str) -> None:
    _require_schema_version(value, label)
    if value != current:
        raise ValueError(f"{label} must be the active schema version {current}")


def _require_enum(value: Any, enum_type: type[Enum], label: str) -> None:
    if type(value) is not enum_type:
        raise TypeError(f"{label} must be exactly {enum_type.__name__}")


def _require_nonnegative_integer(value: Any, label: str) -> None:
    if type(value) is not int or value < 0:
        raise ValueError(f"{label} must be a non-negative integer")


def _require_sorted_unique_texts(
    values: Any, label: str, *, nonempty: bool = False
) -> None:
    if type(values) is not tuple or any(type(item) is not str for item in values):
        raise TypeError(f"{label} must be a tuple of strings")
    if nonempty and not values:
        raise ValueError(f"{label} cannot be empty")
    if tuple(sorted(values)) != values:
        raise ValueError(f"{label} must be sorted and unique")
    if len(values) != len(set(values)):
        raise ValueError(f"{label} must be sorted and unique")
    for item in values:
        _require_text(item, f"{label} item")


def _require_exact_tuple(values: Any, item_type: type[Any], label: str) -> None:
    if type(values) is not tuple or any(type(item) is not item_type for item in values):
        raise TypeError(f"{label} must contain exactly {item_type.__name__}")


def _require_ordered(
    values: tuple[Any, ...], key: Any, label: str, *, nonempty: bool = False
) -> None:
    if nonempty and not values:
        raise ValueError(f"{label} cannot be empty")
    keys = tuple(key(item) for item in values)
    if keys != tuple(sorted(keys)) or len(keys) != len(set(keys)):
        raise ValueError(f"{label} must use sorted unique identities")


def _normalized_value(value: Any, label: str) -> None:
    if value is None or type(value) in {str, int, bool}:
        return
    if type(value) is not tuple:
        raise TypeError(
            f"{label} must be null/string/integer/boolean or a homogeneous tuple"
        )
    for index, item in enumerate(value):
        _normalized_value(item, f"{label}[{index}]")
    if value and len({type(item) for item in value}) != 1:
        raise TypeError(f"{label} tuple items must have one exact type")


def _require_repository_path(value: Any, label: str) -> None:
    _require_text(value, label)
    if value.startswith(("/", "\\")) or re.match(r"^[A-Za-z]:[/\\]", value):
        raise ValueError(f"{label} must be repository-relative")
    if "\\" in value:
        raise ValueError(f"{label} must use POSIX separators")
    if any(part in {"", ".", ".."} for part in value.split("/")):
        raise ValueError(f"{label} must be a normalized repository path")


def _require_normalized_payload(value: Any, label: str) -> None:
    if type(value) is not tuple:
        raise TypeError(f"{label} must be a tuple of key/value pairs")
    keys: list[str] = []
    for index, item in enumerate(value):
        if type(item) is not tuple or len(item) != 2:
            raise TypeError(f"{label}[{index}] must be an exact pair")
        key, normalized = item
        _require_text(key, f"{label}[{index}] key")
        _normalized_value(normalized, f"{label}[{index}] value")
        keys.append(key)
    if keys != sorted(keys) or len(keys) != len(set(keys)):
        raise ValueError(f"{label} keys must be sorted and unique")


@dataclass(frozen=True)
class SourceRevision:
    repository: str
    revision: str

    def __post_init__(self) -> None:
        _require_text(self.repository, "SourceRevision.repository")
        _require_text(self.revision, "SourceRevision.revision")


@dataclass(frozen=True)
class SourceEvidence:
    repository: str
    revision: str
    path: str
    symbol: str
    file_digest: str

    def __post_init__(self) -> None:
        _require_text(self.repository, "SourceEvidence.repository")
        _require_text(self.revision, "SourceEvidence.revision")
        _require_repository_path(self.path, "SourceEvidence.path")
        _require_text(self.symbol, "SourceEvidence.symbol")
        _require_digest(self.file_digest, "SourceEvidence.file_digest")

    @property
    def identity(self) -> tuple[str, str, str, str, str]:
        return (
            self.repository,
            self.revision,
            self.path,
            self.symbol,
            self.file_digest,
        )


@dataclass(frozen=True)
class InventoryObservation:
    kind: ObservationKind
    subject_key: str
    normalized_payload: NormalizedPayload
    evidence: tuple[SourceEvidence, ...]
    scanner_id: str
    scanner_version: str

    def __post_init__(self) -> None:
        _require_enum(self.kind, ObservationKind, "InventoryObservation.kind")
        _require_text(self.subject_key, "InventoryObservation.subject_key")
        _require_normalized_payload(
            self.normalized_payload, "InventoryObservation.normalized_payload"
        )
        _require_exact_tuple(
            self.evidence, SourceEvidence, "InventoryObservation.evidence"
        )
        _require_ordered(
            self.evidence,
            lambda item: item.identity[:-1],
            "InventoryObservation.evidence",
            nonempty=True,
        )
        _require_text(self.scanner_id, "InventoryObservation.scanner_id")
        _require_text(self.scanner_version, "InventoryObservation.scanner_version")

    @property
    def identity(self) -> tuple[str, str, str]:
        return (self.kind.value, self.subject_key, self.scanner_id)


@dataclass(frozen=True)
class ScannerRun:
    scanner_id: str
    scanner_version: str
    scope_id: str
    completeness: ScanCompleteness
    observation_keys: tuple[str, ...]
    diagnostic_codes: tuple[str, ...]

    def __post_init__(self) -> None:
        _require_text(self.scanner_id, "ScannerRun.scanner_id")
        _require_text(self.scanner_version, "ScannerRun.scanner_version")
        _require_text(self.scope_id, "ScannerRun.scope_id")
        _require_enum(self.completeness, ScanCompleteness, "ScannerRun.completeness")
        _require_sorted_unique_texts(
            self.observation_keys, "ScannerRun.observation_keys"
        )
        _require_sorted_unique_texts(
            self.diagnostic_codes, "ScannerRun.diagnostic_codes"
        )
        if any(
            _DIAGNOSTIC_PATTERN.fullmatch(item) is None
            for item in self.diagnostic_codes
        ):
            raise ValueError("ScannerRun.diagnostic_codes must use INV_* identities")

    @property
    def identity(self) -> tuple[str, str]:
        return (self.scanner_id, self.scope_id)


@dataclass(frozen=True)
class DisplayLocation:
    subject_key: str
    repository: str
    path: str
    line: int | None
    column: int | None

    def __post_init__(self) -> None:
        _require_text(self.subject_key, "DisplayLocation.subject_key")
        _require_text(self.repository, "DisplayLocation.repository")
        _require_repository_path(self.path, "DisplayLocation.path")
        for name in ("line", "column"):
            value = getattr(self, name)
            if value is not None and (type(value) is not int or value < 1):
                raise ValueError(f"DisplayLocation.{name} must be null or positive")

    @property
    def identity(self) -> tuple[str, str, str, int, int]:
        return (
            self.subject_key,
            self.repository,
            self.path,
            self.line or 0,
            self.column or 0,
        )


@dataclass(frozen=True)
class InventoryCapturePayload:
    inventory_schema_version: str
    capture_mode: CaptureMode
    adapter_revision: str
    worktree_diff_digest: str | None
    catalog_schema_version: str
    catalog_snapshot_digest: str
    profile_id: str
    source_revisions: tuple[SourceRevision, ...]
    scanner_runs: tuple[ScannerRun, ...]
    observations: tuple[InventoryObservation, ...]

    def __post_init__(self) -> None:
        _require_current_schema_version(
            self.inventory_schema_version,
            INVENTORY_SCHEMA_VERSION,
            "InventoryCapturePayload.inventory_schema_version",
        )
        _require_enum(
            self.capture_mode, CaptureMode, "InventoryCapturePayload.capture_mode"
        )
        _require_text(self.adapter_revision, "InventoryCapturePayload.adapter_revision")
        if self.worktree_diff_digest is not None:
            _require_digest(
                self.worktree_diff_digest,
                "InventoryCapturePayload.worktree_diff_digest",
            )
        if (
            self.capture_mode is CaptureMode.PUBLISHED
            and self.worktree_diff_digest is not None
        ):
            raise ValueError("published capture cannot carry a worktree diff digest")
        _require_schema_version(
            self.catalog_schema_version,
            "InventoryCapturePayload.catalog_schema_version",
        )
        _require_digest(
            self.catalog_snapshot_digest,
            "InventoryCapturePayload.catalog_snapshot_digest",
        )
        _require_text(self.profile_id, "InventoryCapturePayload.profile_id")
        _require_exact_tuple(
            self.source_revisions,
            SourceRevision,
            "InventoryCapturePayload.source_revisions",
        )
        _require_ordered(
            self.source_revisions,
            lambda item: (item.repository, item.revision),
            "InventoryCapturePayload.source_revisions",
            nonempty=True,
        )
        repositories = tuple(item.repository for item in self.source_revisions)
        if len(repositories) != len(set(repositories)):
            raise ValueError(
                "InventoryCapturePayload.source_revisions must identify each "
                "repository once"
            )
        _require_exact_tuple(
            self.scanner_runs, ScannerRun, "InventoryCapturePayload.scanner_runs"
        )
        _require_ordered(
            self.scanner_runs,
            lambda item: item.identity,
            "InventoryCapturePayload.scanner_runs",
        )
        scanner_ids = tuple(item.scanner_id for item in self.scanner_runs)
        if len(scanner_ids) != len(set(scanner_ids)):
            raise ValueError(
                "InventoryCapturePayload.scanner_runs must use unique scanner IDs"
            )
        _require_exact_tuple(
            self.observations,
            InventoryObservation,
            "InventoryCapturePayload.observations",
        )
        _require_ordered(
            self.observations,
            lambda item: item.identity,
            "InventoryCapturePayload.observations",
        )


@dataclass(frozen=True)
class InventoryCaptureEnvelope:
    inventory_schema_version: str
    capture_digest: str
    payload: InventoryCapturePayload
    captured_at_utc: str
    host_summary: str | None
    display_locations: tuple[DisplayLocation, ...]

    def __post_init__(self) -> None:
        _require_current_schema_version(
            self.inventory_schema_version,
            INVENTORY_SCHEMA_VERSION,
            "InventoryCaptureEnvelope.inventory_schema_version",
        )
        _require_digest(self.capture_digest, "InventoryCaptureEnvelope.capture_digest")
        if type(self.payload) is not InventoryCapturePayload:
            raise TypeError("InventoryCaptureEnvelope.payload has invalid type")
        if self.inventory_schema_version != self.payload.inventory_schema_version:
            raise ValueError("inventory envelope/payload schema versions disagree")
        _require_text(self.captured_at_utc, "InventoryCaptureEnvelope.captured_at_utc")
        _require_optional_text(
            self.host_summary, "InventoryCaptureEnvelope.host_summary"
        )
        _require_exact_tuple(
            self.display_locations,
            DisplayLocation,
            "InventoryCaptureEnvelope.display_locations",
        )
        _require_ordered(
            self.display_locations,
            lambda item: item.identity,
            "InventoryCaptureEnvelope.display_locations",
        )


@dataclass(frozen=True)
class InventoryIssue:
    code: str
    status: ReconciliationStatus
    severity: IssueSeverity
    subject_key: str
    owner_ids: tuple[str, ...]
    observation_keys: tuple[str, ...]
    message: str

    def __post_init__(self) -> None:
        _require_text(self.code, "InventoryIssue.code")
        if _DIAGNOSTIC_PATTERN.fullmatch(self.code) is None:
            raise ValueError("InventoryIssue.code must use an INV_* identity")
        _require_enum(self.status, ReconciliationStatus, "InventoryIssue.status")
        _require_enum(self.severity, IssueSeverity, "InventoryIssue.severity")
        _require_text(self.subject_key, "InventoryIssue.subject_key")
        _require_sorted_unique_texts(self.owner_ids, "InventoryIssue.owner_ids")
        _require_sorted_unique_texts(
            self.observation_keys, "InventoryIssue.observation_keys"
        )
        _require_text(self.message, "InventoryIssue.message")

    @property
    def identity(self) -> tuple[str, str, str, tuple[str, ...], tuple[str, ...]]:
        return (
            self.code,
            self.status.value,
            self.subject_key,
            self.owner_ids,
            self.observation_keys,
        )


@dataclass(frozen=True)
class ReconciliationReport:
    inventory_capture_digest: str
    catalog_snapshot_digest: str
    matched_subject_keys: tuple[str, ...]
    issues: tuple[InventoryIssue, ...]

    def __post_init__(self) -> None:
        _require_digest(
            self.inventory_capture_digest,
            "ReconciliationReport.inventory_capture_digest",
        )
        _require_digest(
            self.catalog_snapshot_digest,
            "ReconciliationReport.catalog_snapshot_digest",
        )
        _require_sorted_unique_texts(
            self.matched_subject_keys,
            "ReconciliationReport.matched_subject_keys",
        )
        _require_exact_tuple(self.issues, InventoryIssue, "ReconciliationReport.issues")
        _require_ordered(
            self.issues,
            lambda item: item.identity,
            "ReconciliationReport.issues",
        )

    @property
    def valid(self) -> bool:
        return not any(item.severity is IssueSeverity.ERROR for item in self.issues)


@dataclass(frozen=True)
class FieldEvidence:
    field_id: str
    evidence_stage: EvidenceStage
    value: JsonScalar

    def __post_init__(self) -> None:
        require_catalog_id(self.field_id, "field")
        _require_enum(
            self.evidence_stage, EvidenceStage, "FieldEvidence.evidence_stage"
        )
        if self.value is None or type(self.value) not in {str, int, bool}:
            raise TypeError("FieldEvidence.value must be string/integer/boolean")

    @property
    def identity(self) -> tuple[str, str]:
        return (self.field_id, self.evidence_stage.value)


@dataclass(frozen=True)
class SurfaceCompatibilityProof:
    surface_id: str
    observation_keys: tuple[str, ...]
    evidence_digests: tuple[str, ...]
    status: ReconciliationStatus

    def __post_init__(self) -> None:
        require_catalog_id(self.surface_id, "surface")
        _require_sorted_unique_texts(
            self.observation_keys,
            "SurfaceCompatibilityProof.observation_keys",
            nonempty=True,
        )
        _require_sorted_unique_texts(
            self.evidence_digests,
            "SurfaceCompatibilityProof.evidence_digests",
            nonempty=True,
        )
        for digest in self.evidence_digests:
            _require_digest(digest, "SurfaceCompatibilityProof.evidence_digest")
        _require_enum(
            self.status,
            ReconciliationStatus,
            "SurfaceCompatibilityProof.status",
        )


@dataclass(frozen=True)
class RelationEvaluation:
    relation_id: str
    result: ConditionResult
    field_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        require_catalog_id(self.relation_id, "relation")
        _require_enum(self.result, ConditionResult, "RelationEvaluation.result")
        _require_sorted_unique_texts(self.field_ids, "RelationEvaluation.field_ids")
        for field_id in self.field_ids:
            require_catalog_id(field_id, "field")


@dataclass(frozen=True)
class ReconciliationSummary:
    matched_count: int
    info_count: int
    warning_count: int
    error_count: int

    def __post_init__(self) -> None:
        for name in (
            "matched_count",
            "info_count",
            "warning_count",
            "error_count",
        ):
            _require_nonnegative_integer(
                getattr(self, name), f"ReconciliationSummary.{name}"
            )


@dataclass(frozen=True)
class CompatibilityManifestPayload:
    compatibility_manifest_schema_version: str
    capture_mode: CaptureMode
    profile_id: str
    adapter_revision: str
    worktree_diff_digest: str | None
    catalog_schema_version: str
    catalog_snapshot_digest: str
    inventory_capture_digest: str
    target_architecture: str
    source_revisions: tuple[SourceRevision, ...]
    surface_proofs: tuple[SurfaceCompatibilityProof, ...]
    relation_evaluations: tuple[RelationEvaluation, ...]
    reconciliation_summary: ReconciliationSummary

    def __post_init__(self) -> None:
        _require_current_schema_version(
            self.compatibility_manifest_schema_version,
            COMPATIBILITY_MANIFEST_SCHEMA_VERSION,
            "CompatibilityManifestPayload.compatibility_manifest_schema_version",
        )
        _require_enum(
            self.capture_mode,
            CaptureMode,
            "CompatibilityManifestPayload.capture_mode",
        )
        _require_text(self.profile_id, "CompatibilityManifestPayload.profile_id")
        _require_text(
            self.adapter_revision, "CompatibilityManifestPayload.adapter_revision"
        )
        if self.worktree_diff_digest is not None:
            _require_digest(
                self.worktree_diff_digest,
                "CompatibilityManifestPayload.worktree_diff_digest",
            )
        if (
            self.capture_mode is CaptureMode.PUBLISHED
            and self.worktree_diff_digest is not None
        ):
            raise ValueError("published manifest cannot carry a worktree diff digest")
        _require_schema_version(
            self.catalog_schema_version,
            "CompatibilityManifestPayload.catalog_schema_version",
        )
        _require_digest(
            self.catalog_snapshot_digest,
            "CompatibilityManifestPayload.catalog_snapshot_digest",
        )
        _require_digest(
            self.inventory_capture_digest,
            "CompatibilityManifestPayload.inventory_capture_digest",
        )
        _require_text(
            self.target_architecture,
            "CompatibilityManifestPayload.target_architecture",
        )
        _require_exact_tuple(
            self.source_revisions,
            SourceRevision,
            "CompatibilityManifestPayload.source_revisions",
        )
        _require_ordered(
            self.source_revisions,
            lambda item: (item.repository, item.revision),
            "CompatibilityManifestPayload.source_revisions",
            nonempty=True,
        )
        repositories = tuple(item.repository for item in self.source_revisions)
        if len(repositories) != len(set(repositories)):
            raise ValueError(
                "CompatibilityManifestPayload.source_revisions must identify each "
                "repository once"
            )
        _require_exact_tuple(
            self.surface_proofs,
            SurfaceCompatibilityProof,
            "CompatibilityManifestPayload.surface_proofs",
        )
        _require_ordered(
            self.surface_proofs,
            lambda item: item.surface_id,
            "CompatibilityManifestPayload.surface_proofs",
        )
        _require_exact_tuple(
            self.relation_evaluations,
            RelationEvaluation,
            "CompatibilityManifestPayload.relation_evaluations",
        )
        _require_ordered(
            self.relation_evaluations,
            lambda item: item.relation_id,
            "CompatibilityManifestPayload.relation_evaluations",
        )
        if type(self.reconciliation_summary) is not ReconciliationSummary:
            raise TypeError(
                "CompatibilityManifestPayload.reconciliation_summary has invalid type"
            )


@dataclass(frozen=True)
class CompatibilityManifestEnvelope:
    compatibility_manifest_schema_version: str
    manifest_digest: str
    payload: CompatibilityManifestPayload
    generated_at_utc: str

    def __post_init__(self) -> None:
        _require_current_schema_version(
            self.compatibility_manifest_schema_version,
            COMPATIBILITY_MANIFEST_SCHEMA_VERSION,
            "CompatibilityManifestEnvelope.compatibility_manifest_schema_version",
        )
        _require_digest(
            self.manifest_digest, "CompatibilityManifestEnvelope.manifest_digest"
        )
        if type(self.payload) is not CompatibilityManifestPayload:
            raise TypeError("CompatibilityManifestEnvelope.payload has invalid type")
        if (
            self.compatibility_manifest_schema_version
            != self.payload.compatibility_manifest_schema_version
        ):
            raise ValueError("manifest envelope/payload schema versions disagree")
        _require_text(
            self.generated_at_utc,
            "CompatibilityManifestEnvelope.generated_at_utc",
        )


__all__ = [
    "COMPATIBILITY_MANIFEST_SCHEMA_VERSION",
    "INVENTORY_SCHEMA_VERSION",
    "CaptureMode",
    "CompatibilityManifestEnvelope",
    "CompatibilityManifestPayload",
    "ConditionResult",
    "DisplayLocation",
    "FieldEvidence",
    "InventoryCaptureEnvelope",
    "InventoryCapturePayload",
    "InventoryIssue",
    "InventoryObservation",
    "IssueSeverity",
    "JsonScalar",
    "NormalizedPayload",
    "NormalizedValue",
    "ObservationKind",
    "ReconciliationReport",
    "ReconciliationStatus",
    "ReconciliationSummary",
    "RelationEvaluation",
    "ScanCompleteness",
    "ScannerRun",
    "SourceEvidence",
    "SourceRevision",
    "SurfaceCompatibilityProof",
]
