"""Strict JSON codecs for Stage B inventory contracts."""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any, TypeVar

from ...contracts import content_digest
from .types import (
    COMPATIBILITY_MANIFEST_SCHEMA_VERSION,
    INVENTORY_SCHEMA_VERSION,
    CaptureMode,
    CompatibilityManifestEnvelope,
    CompatibilityManifestPayload,
    ConditionResult,
    DisplayLocation,
    InventoryCaptureEnvelope,
    InventoryCapturePayload,
    InventoryIssue,
    InventoryObservation,
    IssueSeverity,
    NormalizedValue,
    ObservationKind,
    ReconciliationReport,
    ReconciliationStatus,
    ReconciliationSummary,
    RelationEvaluation,
    ScanCompleteness,
    ScannerRun,
    SourceEvidence,
    SourceRevision,
    SurfaceCompatibilityProof,
)

_VERSION_PATTERN = re.compile(r"(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)")
_T = TypeVar("_T")


class InventoryCodecError(ValueError):
    """An inventory payload violated its strict versioned wire contract."""


def _object(value: Any, fields: set[str], label: str) -> dict[str, Any]:
    if type(value) is not dict:
        raise InventoryCodecError(f"{label} must be an object")
    if set(value) != fields:
        missing = sorted(fields - set(value))
        unknown = sorted(set(value) - fields)
        raise InventoryCodecError(
            f"{label} has unexpected fields; missing={missing}, unknown={unknown}"
        )
    if any(type(key) is not str for key in value):
        raise InventoryCodecError(f"{label} keys must be exact strings")
    return value


def _array(value: Any, label: str) -> list[Any]:
    if type(value) is not list:
        raise InventoryCodecError(f"{label} must be an array")
    return value


def _text(value: Any, label: str) -> str:
    if type(value) is not str:
        raise InventoryCodecError(f"{label} must be a string")
    return value


def _optional_text(value: Any, label: str) -> str | None:
    if value is None:
        return None
    return _text(value, label)


def _optional_integer(value: Any, label: str) -> int | None:
    if value is None:
        return None
    if type(value) is not int:
        raise InventoryCodecError(f"{label} must be null or an integer")
    return value


def _integer(value: Any, label: str) -> int:
    if type(value) is not int:
        raise InventoryCodecError(f"{label} must be an integer")
    return value


def _enum(value: Any, enum_type: type[_T], label: str) -> _T:
    text = _text(value, label)
    try:
        return enum_type(text)  # type: ignore[call-arg]
    except ValueError as error:
        raise InventoryCodecError(f"invalid {label} {text!r}") from error


def _strings(value: Any, label: str) -> tuple[str, ...]:
    return tuple(_text(item, f"{label} item") for item in _array(value, label))


def _records(value: Any, decoder: Callable[[Any], _T], label: str) -> tuple[_T, ...]:
    return tuple(decoder(item) for item in _array(value, label))


def _version(value: Any, current: str, label: str) -> str:
    text = _text(value, label)
    match = _VERSION_PATTERN.fullmatch(text)
    current_match = _VERSION_PATTERN.fullmatch(current)
    if match is None or current_match is None:
        raise InventoryCodecError(f"invalid {label} {text!r}")
    parsed = int(match.group("major")), int(match.group("minor"))
    active = int(current_match.group("major")), int(current_match.group("minor"))
    if parsed[0] != active[0]:
        raise InventoryCodecError(
            f"unsupported {label} major {parsed[0]}, expected {active[0]}"
        )
    if parsed[1] > active[1]:
        raise InventoryCodecError(f"{label} {text} is newer than supported {current}")
    if parsed != active:
        raise InventoryCodecError(f"no {label} migrator registered from {text}")
    return text


def _normalized_to_wire(value: NormalizedValue) -> Any:
    if type(value) is tuple:
        return [_normalized_to_wire(item) for item in value]
    return value


def _normalized_from_wire(value: Any, label: str) -> NormalizedValue:
    if value is None or type(value) in {str, int, bool}:
        return value
    if type(value) is not list:
        raise InventoryCodecError(
            f"{label} must be null/string/integer/boolean or an array"
        )
    return tuple(
        _normalized_from_wire(item, f"{label}[{index}]")
        for index, item in enumerate(value)
    )


def _source_revision_to_wire(value: SourceRevision) -> dict[str, Any]:
    return {"repository": value.repository, "revision": value.revision}


def _source_revision_from_wire(value: Any) -> SourceRevision:
    raw = _object(value, {"repository", "revision"}, "source revision")
    return SourceRevision(
        _text(raw["repository"], "source revision repository"),
        _text(raw["revision"], "source revision revision"),
    )


def _source_evidence_to_wire(value: SourceEvidence) -> dict[str, Any]:
    return {
        "repository": value.repository,
        "revision": value.revision,
        "path": value.path,
        "symbol": value.symbol,
        "file_digest": value.file_digest,
    }


def _source_evidence_from_wire(value: Any) -> SourceEvidence:
    raw = _object(
        value,
        {"repository", "revision", "path", "symbol", "file_digest"},
        "source evidence",
    )
    return SourceEvidence(
        _text(raw["repository"], "source evidence repository"),
        _text(raw["revision"], "source evidence revision"),
        _text(raw["path"], "source evidence path"),
        _text(raw["symbol"], "source evidence symbol"),
        _text(raw["file_digest"], "source evidence file_digest"),
    )


def _observation_to_wire(value: InventoryObservation) -> dict[str, Any]:
    return {
        "kind": value.kind.value,
        "subject_key": value.subject_key,
        "normalized_payload": {
            key: _normalized_to_wire(item) for key, item in value.normalized_payload
        },
        "evidence": [_source_evidence_to_wire(item) for item in value.evidence],
        "scanner_id": value.scanner_id,
        "scanner_version": value.scanner_version,
    }


def _observation_from_wire(value: Any) -> InventoryObservation:
    raw = _object(
        value,
        {
            "kind",
            "subject_key",
            "normalized_payload",
            "evidence",
            "scanner_id",
            "scanner_version",
        },
        "inventory observation",
    )
    payload = raw["normalized_payload"]
    if type(payload) is not dict or any(type(key) is not str for key in payload):
        raise InventoryCodecError("normalized_payload must be an object")
    normalized = tuple(
        (
            key,
            _normalized_from_wire(payload[key], f"normalized_payload[{key!r}]"),
        )
        for key in sorted(payload)
    )
    return InventoryObservation(
        _enum(raw["kind"], ObservationKind, "observation kind"),
        _text(raw["subject_key"], "observation subject_key"),
        normalized,
        _records(raw["evidence"], _source_evidence_from_wire, "observation evidence"),
        _text(raw["scanner_id"], "observation scanner_id"),
        _text(raw["scanner_version"], "observation scanner_version"),
    )


def _scanner_run_to_wire(value: ScannerRun) -> dict[str, Any]:
    return {
        "scanner_id": value.scanner_id,
        "scanner_version": value.scanner_version,
        "scope_id": value.scope_id,
        "completeness": value.completeness.value,
        "observation_keys": list(value.observation_keys),
        "diagnostic_codes": list(value.diagnostic_codes),
    }


def _scanner_run_from_wire(value: Any) -> ScannerRun:
    raw = _object(
        value,
        {
            "scanner_id",
            "scanner_version",
            "scope_id",
            "completeness",
            "observation_keys",
            "diagnostic_codes",
        },
        "scanner run",
    )
    return ScannerRun(
        _text(raw["scanner_id"], "scanner run scanner_id"),
        _text(raw["scanner_version"], "scanner run scanner_version"),
        _text(raw["scope_id"], "scanner run scope_id"),
        _enum(raw["completeness"], ScanCompleteness, "scanner completeness"),
        _strings(raw["observation_keys"], "scanner observation_keys"),
        _strings(raw["diagnostic_codes"], "scanner diagnostic_codes"),
    )


def _display_location_to_wire(value: DisplayLocation) -> dict[str, Any]:
    return {
        "subject_key": value.subject_key,
        "repository": value.repository,
        "path": value.path,
        "line": value.line,
        "column": value.column,
    }


def _display_location_from_wire(value: Any) -> DisplayLocation:
    raw = _object(
        value,
        {"subject_key", "repository", "path", "line", "column"},
        "display location",
    )
    return DisplayLocation(
        _text(raw["subject_key"], "display location subject_key"),
        _text(raw["repository"], "display location repository"),
        _text(raw["path"], "display location path"),
        _optional_integer(raw["line"], "display location line"),
        _optional_integer(raw["column"], "display location column"),
    )


def _capture_payload_to_wire(value: InventoryCapturePayload) -> dict[str, Any]:
    return {
        "inventory_schema_version": value.inventory_schema_version,
        "capture_mode": value.capture_mode.value,
        "adapter_revision": value.adapter_revision,
        "worktree_diff_digest": value.worktree_diff_digest,
        "catalog_schema_version": value.catalog_schema_version,
        "catalog_snapshot_digest": value.catalog_snapshot_digest,
        "profile_id": value.profile_id,
        "source_revisions": [
            _source_revision_to_wire(item) for item in value.source_revisions
        ],
        "scanner_runs": [_scanner_run_to_wire(item) for item in value.scanner_runs],
        "observations": [_observation_to_wire(item) for item in value.observations],
    }


def _capture_payload_from_wire(value: Any) -> InventoryCapturePayload:
    raw = _object(
        value,
        {
            "inventory_schema_version",
            "capture_mode",
            "adapter_revision",
            "worktree_diff_digest",
            "catalog_schema_version",
            "catalog_snapshot_digest",
            "profile_id",
            "source_revisions",
            "scanner_runs",
            "observations",
        },
        "inventory capture payload",
    )
    return InventoryCapturePayload(
        _version(
            raw["inventory_schema_version"],
            INVENTORY_SCHEMA_VERSION,
            "inventory schema version",
        ),
        _enum(raw["capture_mode"], CaptureMode, "capture mode"),
        _text(raw["adapter_revision"], "adapter revision"),
        _optional_text(raw["worktree_diff_digest"], "worktree diff digest"),
        _text(raw["catalog_schema_version"], "catalog schema version"),
        _text(raw["catalog_snapshot_digest"], "catalog snapshot digest"),
        _text(raw["profile_id"], "profile_id"),
        _records(
            raw["source_revisions"], _source_revision_from_wire, "source revisions"
        ),
        _records(raw["scanner_runs"], _scanner_run_from_wire, "scanner runs"),
        _records(raw["observations"], _observation_from_wire, "observations"),
    )


def inventory_capture_to_payload(value: InventoryCaptureEnvelope) -> dict[str, Any]:
    """Encode and verify one capture envelope."""

    if type(value) is not InventoryCaptureEnvelope:
        raise TypeError("value must be exactly InventoryCaptureEnvelope")
    payload = _capture_payload_to_wire(value.payload)
    expected = f"sha256:{content_digest(payload)}"
    if value.capture_digest != expected:
        raise InventoryCodecError(
            f"inventory capture digest mismatch: expected {expected}, "
            f"found {value.capture_digest}"
        )
    return {
        "inventory_schema_version": value.inventory_schema_version,
        "capture_digest": value.capture_digest,
        "payload": payload,
        "captured_at_utc": value.captured_at_utc,
        "host_summary": value.host_summary,
        "display_locations": [
            _display_location_to_wire(item) for item in value.display_locations
        ],
    }


def create_inventory_capture_envelope(
    payload: InventoryCapturePayload,
    *,
    captured_at_utc: str,
    host_summary: str | None = None,
    display_locations: tuple[DisplayLocation, ...] = (),
) -> InventoryCaptureEnvelope:
    """Create an envelope whose digest covers only the deterministic payload."""

    if type(payload) is not InventoryCapturePayload:
        raise TypeError("payload must be exactly InventoryCapturePayload")
    digest = f"sha256:{content_digest(_capture_payload_to_wire(payload))}"
    return InventoryCaptureEnvelope(
        payload.inventory_schema_version,
        digest,
        payload,
        captured_at_utc,
        host_summary,
        display_locations,
    )


def decode_inventory_capture(value: Any) -> InventoryCaptureEnvelope:
    """Decode one strict capture envelope and verify its payload digest."""

    try:
        raw = _object(
            value,
            {
                "inventory_schema_version",
                "capture_digest",
                "payload",
                "captured_at_utc",
                "host_summary",
                "display_locations",
            },
            "inventory capture envelope",
        )
        version = _version(
            raw["inventory_schema_version"],
            INVENTORY_SCHEMA_VERSION,
            "inventory schema version",
        )
        payload = _capture_payload_from_wire(raw["payload"])
        digest = _text(raw["capture_digest"], "capture digest")
        expected = f"sha256:{content_digest(_capture_payload_to_wire(payload))}"
        if digest != expected:
            raise InventoryCodecError(
                f"inventory capture digest mismatch: expected {expected}, found {digest}"
            )
        return InventoryCaptureEnvelope(
            version,
            digest,
            payload,
            _text(raw["captured_at_utc"], "captured_at_utc"),
            _optional_text(raw["host_summary"], "host_summary"),
            _records(
                raw["display_locations"],
                _display_location_from_wire,
                "display_locations",
            ),
        )
    except InventoryCodecError:
        raise
    except (TypeError, ValueError) as error:
        raise InventoryCodecError(f"invalid inventory capture: {error}") from error


def _issue_to_wire(value: InventoryIssue) -> dict[str, Any]:
    return {
        "code": value.code,
        "status": value.status.value,
        "severity": value.severity.value,
        "subject_key": value.subject_key,
        "owner_ids": list(value.owner_ids),
        "observation_keys": list(value.observation_keys),
        "message": value.message,
    }


def _issue_from_wire(value: Any) -> InventoryIssue:
    raw = _object(
        value,
        {
            "code",
            "status",
            "severity",
            "subject_key",
            "owner_ids",
            "observation_keys",
            "message",
        },
        "inventory issue",
    )
    return InventoryIssue(
        _text(raw["code"], "inventory issue code"),
        _enum(raw["status"], ReconciliationStatus, "reconciliation status"),
        _enum(raw["severity"], IssueSeverity, "issue severity"),
        _text(raw["subject_key"], "inventory issue subject_key"),
        _strings(raw["owner_ids"], "inventory issue owner_ids"),
        _strings(raw["observation_keys"], "inventory issue observation_keys"),
        _text(raw["message"], "inventory issue message"),
    )


def reconciliation_report_to_payload(value: ReconciliationReport) -> dict[str, Any]:
    if type(value) is not ReconciliationReport:
        raise TypeError("value must be exactly ReconciliationReport")
    return {
        "inventory_capture_digest": value.inventory_capture_digest,
        "catalog_snapshot_digest": value.catalog_snapshot_digest,
        "matched_subject_keys": list(value.matched_subject_keys),
        "issues": [_issue_to_wire(item) for item in value.issues],
    }


def decode_reconciliation_report(value: Any) -> ReconciliationReport:
    try:
        raw = _object(
            value,
            {
                "inventory_capture_digest",
                "catalog_snapshot_digest",
                "matched_subject_keys",
                "issues",
            },
            "reconciliation report",
        )
        return ReconciliationReport(
            _text(raw["inventory_capture_digest"], "inventory capture digest"),
            _text(raw["catalog_snapshot_digest"], "catalog snapshot digest"),
            _strings(raw["matched_subject_keys"], "matched subject keys"),
            _records(raw["issues"], _issue_from_wire, "issues"),
        )
    except InventoryCodecError:
        raise
    except (TypeError, ValueError) as error:
        raise InventoryCodecError(f"invalid reconciliation report: {error}") from error


def _surface_proof_to_wire(value: SurfaceCompatibilityProof) -> dict[str, Any]:
    return {
        "surface_id": value.surface_id,
        "observation_keys": list(value.observation_keys),
        "evidence_digests": list(value.evidence_digests),
        "status": value.status.value,
    }


def _surface_proof_from_wire(value: Any) -> SurfaceCompatibilityProof:
    raw = _object(
        value,
        {"surface_id", "observation_keys", "evidence_digests", "status"},
        "surface compatibility proof",
    )
    return SurfaceCompatibilityProof(
        _text(raw["surface_id"], "surface proof surface_id"),
        _strings(raw["observation_keys"], "surface proof observation_keys"),
        _strings(raw["evidence_digests"], "surface proof evidence_digests"),
        _enum(raw["status"], ReconciliationStatus, "surface proof status"),
    )


def _relation_evaluation_to_wire(value: RelationEvaluation) -> dict[str, Any]:
    return {
        "relation_id": value.relation_id,
        "result": value.result.value,
        "field_ids": list(value.field_ids),
    }


def _relation_evaluation_from_wire(value: Any) -> RelationEvaluation:
    raw = _object(
        value,
        {"relation_id", "result", "field_ids"},
        "relation evaluation",
    )
    return RelationEvaluation(
        _text(raw["relation_id"], "relation evaluation relation_id"),
        _enum(raw["result"], ConditionResult, "condition result"),
        _strings(raw["field_ids"], "relation evaluation field_ids"),
    )


def _summary_to_wire(value: ReconciliationSummary) -> dict[str, Any]:
    return {
        "matched_count": value.matched_count,
        "info_count": value.info_count,
        "warning_count": value.warning_count,
        "error_count": value.error_count,
    }


def _summary_from_wire(value: Any) -> ReconciliationSummary:
    raw = _object(
        value,
        {"matched_count", "info_count", "warning_count", "error_count"},
        "reconciliation summary",
    )
    return ReconciliationSummary(
        _integer(raw["matched_count"], "summary matched_count"),
        _integer(raw["info_count"], "summary info_count"),
        _integer(raw["warning_count"], "summary warning_count"),
        _integer(raw["error_count"], "summary error_count"),
    )


def _manifest_payload_to_wire(value: CompatibilityManifestPayload) -> dict[str, Any]:
    return {
        "compatibility_manifest_schema_version": (
            value.compatibility_manifest_schema_version
        ),
        "capture_mode": value.capture_mode.value,
        "profile_id": value.profile_id,
        "adapter_revision": value.adapter_revision,
        "worktree_diff_digest": value.worktree_diff_digest,
        "catalog_schema_version": value.catalog_schema_version,
        "catalog_snapshot_digest": value.catalog_snapshot_digest,
        "inventory_capture_digest": value.inventory_capture_digest,
        "target_architecture": value.target_architecture,
        "source_revisions": [
            _source_revision_to_wire(item) for item in value.source_revisions
        ],
        "surface_proofs": [
            _surface_proof_to_wire(item) for item in value.surface_proofs
        ],
        "relation_evaluations": [
            _relation_evaluation_to_wire(item) for item in value.relation_evaluations
        ],
        "reconciliation_summary": _summary_to_wire(value.reconciliation_summary),
    }


def _manifest_payload_from_wire(value: Any) -> CompatibilityManifestPayload:
    raw = _object(
        value,
        {
            "compatibility_manifest_schema_version",
            "capture_mode",
            "profile_id",
            "adapter_revision",
            "worktree_diff_digest",
            "catalog_schema_version",
            "catalog_snapshot_digest",
            "inventory_capture_digest",
            "target_architecture",
            "source_revisions",
            "surface_proofs",
            "relation_evaluations",
            "reconciliation_summary",
        },
        "compatibility manifest payload",
    )
    return CompatibilityManifestPayload(
        _version(
            raw["compatibility_manifest_schema_version"],
            COMPATIBILITY_MANIFEST_SCHEMA_VERSION,
            "compatibility manifest schema version",
        ),
        _enum(raw["capture_mode"], CaptureMode, "capture mode"),
        _text(raw["profile_id"], "profile_id"),
        _text(raw["adapter_revision"], "adapter revision"),
        _optional_text(raw["worktree_diff_digest"], "worktree diff digest"),
        _text(raw["catalog_schema_version"], "catalog schema version"),
        _text(raw["catalog_snapshot_digest"], "catalog snapshot digest"),
        _text(raw["inventory_capture_digest"], "inventory capture digest"),
        _text(raw["target_architecture"], "target architecture"),
        _records(
            raw["source_revisions"], _source_revision_from_wire, "source revisions"
        ),
        _records(raw["surface_proofs"], _surface_proof_from_wire, "surface proofs"),
        _records(
            raw["relation_evaluations"],
            _relation_evaluation_from_wire,
            "relation evaluations",
        ),
        _summary_from_wire(raw["reconciliation_summary"]),
    )


def compatibility_manifest_to_payload(
    value: CompatibilityManifestEnvelope,
) -> dict[str, Any]:
    """Encode and verify one compatibility manifest envelope."""

    if type(value) is not CompatibilityManifestEnvelope:
        raise TypeError("value must be exactly CompatibilityManifestEnvelope")
    payload = _manifest_payload_to_wire(value.payload)
    expected = f"sha256:{content_digest(payload)}"
    if value.manifest_digest != expected:
        raise InventoryCodecError(
            f"compatibility manifest digest mismatch: expected {expected}, "
            f"found {value.manifest_digest}"
        )
    return {
        "compatibility_manifest_schema_version": (
            value.compatibility_manifest_schema_version
        ),
        "manifest_digest": value.manifest_digest,
        "payload": payload,
        "generated_at_utc": value.generated_at_utc,
    }


def create_compatibility_manifest_envelope(
    payload: CompatibilityManifestPayload,
    *,
    generated_at_utc: str,
) -> CompatibilityManifestEnvelope:
    """Create an envelope whose digest covers only the deterministic payload."""

    if type(payload) is not CompatibilityManifestPayload:
        raise TypeError("payload must be exactly CompatibilityManifestPayload")
    digest = f"sha256:{content_digest(_manifest_payload_to_wire(payload))}"
    return CompatibilityManifestEnvelope(
        payload.compatibility_manifest_schema_version,
        digest,
        payload,
        generated_at_utc,
    )


def decode_compatibility_manifest(value: Any) -> CompatibilityManifestEnvelope:
    """Decode one strict manifest envelope and verify its payload digest."""

    try:
        raw = _object(
            value,
            {
                "compatibility_manifest_schema_version",
                "manifest_digest",
                "payload",
                "generated_at_utc",
            },
            "compatibility manifest envelope",
        )
        version = _version(
            raw["compatibility_manifest_schema_version"],
            COMPATIBILITY_MANIFEST_SCHEMA_VERSION,
            "compatibility manifest schema version",
        )
        payload = _manifest_payload_from_wire(raw["payload"])
        digest = _text(raw["manifest_digest"], "manifest digest")
        expected = f"sha256:{content_digest(_manifest_payload_to_wire(payload))}"
        if digest != expected:
            raise InventoryCodecError(
                "compatibility manifest digest mismatch: "
                f"expected {expected}, found {digest}"
            )
        return CompatibilityManifestEnvelope(
            version,
            digest,
            payload,
            _text(raw["generated_at_utc"], "generated_at_utc"),
        )
    except InventoryCodecError:
        raise
    except (TypeError, ValueError) as error:
        raise InventoryCodecError(f"invalid compatibility manifest: {error}") from error


__all__ = [
    "InventoryCodecError",
    "compatibility_manifest_to_payload",
    "create_compatibility_manifest_envelope",
    "create_inventory_capture_envelope",
    "decode_compatibility_manifest",
    "decode_inventory_capture",
    "decode_reconciliation_report",
    "inventory_capture_to_payload",
    "reconciliation_report_to_payload",
]
