"""Compatibility-manifest construction, validation, and structural diff."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ...contracts import content_digest
from ..registry import CatalogRegistry
from ..types import CATALOG_SCHEMA_VERSION, EvidenceStage, condition_field_ids
from ..validation import validate_catalog
from .authority import catalog_inventory_digest, validate_capture_binding
from .codec import (
    InventoryCodecError,
    compatibility_manifest_to_payload,
    create_compatibility_manifest_envelope,
    decode_compatibility_manifest,
)
from .condition_evaluator import evaluate_condition
from .reconcile import (
    observation_owner_ids,
    reconcile_inventory,
)
from .registry import InventoryProfileContract
from .types import (
    COMPATIBILITY_MANIFEST_SCHEMA_VERSION,
    CaptureMode,
    CompatibilityManifestEnvelope,
    CompatibilityManifestPayload,
    FieldEvidence,
    InventoryCaptureEnvelope,
    InventoryObservation,
    IssueSeverity,
    ReconciliationReport,
    ReconciliationStatus,
    ReconciliationSummary,
    RelationEvaluation,
    SurfaceCompatibilityProof,
)


class ManifestValidationError(ValueError):
    """A manifest is internally valid JSON but incompatible with its authorities."""


def _summary(report: ReconciliationReport) -> ReconciliationSummary:
    return ReconciliationSummary(
        len(report.matched_subject_keys),
        sum(item.severity is IssueSeverity.INFO for item in report.issues),
        sum(item.severity is IssueSeverity.WARNING for item in report.issues),
        sum(item.severity is IssueSeverity.ERROR for item in report.issues),
    )


def _status_for_surface(
    surface_id: str, report: ReconciliationReport
) -> ReconciliationStatus:
    relevant = tuple(item for item in report.issues if surface_id in item.owner_ids)
    if not relevant:
        return ReconciliationStatus.MATCHED
    priority = (
        ReconciliationStatus.SCANNER_FAILED,
        ReconciliationStatus.PAYLOAD_DRIFT,
        ReconciliationStatus.OWNERSHIP_AMBIGUOUS,
        ReconciliationStatus.DECLARED_UNOBSERVED,
        ReconciliationStatus.EVIDENCE_UNRESOLVED,
        ReconciliationStatus.OBSERVED_UNOWNED,
    )
    return next(
        status for status in priority if any(item.status is status for item in relevant)
    )


def build_compatibility_manifest(
    capture: InventoryCaptureEnvelope,
    catalog: CatalogRegistry,
    *,
    profile: InventoryProfileContract,
    target_architecture: str,
    generated_at_utc: str,
    field_evidence: tuple[FieldEvidence, ...] = (),
) -> CompatibilityManifestEnvelope:
    """Build a manifest from an existing capture; never rescan repositories."""

    try:
        capture = validate_capture_binding(capture, catalog, profile)
    except (InventoryCodecError, ValueError) as error:
        raise ManifestValidationError(str(error)) from error
    if target_architecture != profile.target_architecture:
        raise ManifestValidationError("target architecture/profile contract mismatch")
    report = reconcile_inventory(capture, catalog, profile=profile)
    catalog_digest = catalog_inventory_digest(catalog)
    if capture.payload.catalog_snapshot_digest != catalog_digest:
        raise ManifestValidationError("inventory capture/catalog digest mismatch")
    if capture.payload.capture_mode is CaptureMode.PUBLISHED and not report.valid:
        raise ManifestValidationError(
            "published manifest requires zero reconciliation errors"
        )

    target = FieldEvidence(
        "FIELD.ANALYSIS.TARGET_ARCH.V1",
        EvidenceStage.ANALYSIS_INPUT,
        target_architecture,
    )
    supplied = {item.identity for item in field_evidence}
    supplied_target = next(
        (item for item in field_evidence if item.identity == target.identity), None
    )
    if supplied_target is not None and supplied_target.value != target.value:
        raise ManifestValidationError(
            "target field evidence conflicts with profile target"
        )
    evidence = (
        field_evidence if target.identity in supplied else (*field_evidence, target)
    )
    evidence = tuple(sorted(evidence, key=lambda item: item.identity))

    proofs: list[SurfaceCompatibilityProof] = []
    for surface in catalog.surfaces():
        observations = tuple(
            item
            for item in capture.payload.observations
            if surface.id in observation_owner_ids(item, catalog)
        )
        if not observations:
            raise ManifestValidationError(
                f"surface {surface.id!r} has no compatibility evidence"
            )
        proofs.append(
            SurfaceCompatibilityProof(
                surface.id,
                tuple(sorted({item.subject_key for item in observations})),
                tuple(
                    sorted(
                        {
                            proof.file_digest
                            for item in observations
                            for proof in item.evidence
                        }
                    )
                ),
                _status_for_surface(surface.id, report),
            )
        )

    relations = tuple(
        RelationEvaluation(
            relation.id,
            evaluate_condition(
                relation.condition,
                catalog.fields(),
                evidence,
                catalog_schema_version=CATALOG_SCHEMA_VERSION,
            ),
            tuple(sorted(set(condition_field_ids(relation.condition)))),
        )
        for relation in catalog.relations()
    )
    payload = CompatibilityManifestPayload(
        COMPATIBILITY_MANIFEST_SCHEMA_VERSION,
        capture.payload.capture_mode,
        capture.payload.profile_id,
        capture.payload.adapter_revision,
        capture.payload.worktree_diff_digest,
        capture.payload.catalog_schema_version,
        catalog_digest,
        capture.capture_digest,
        target.value,
        capture.payload.source_revisions,
        tuple(proofs),
        relations,
        _summary(report),
    )
    manifest = create_compatibility_manifest_envelope(
        payload, generated_at_utc=generated_at_utc
    )
    validate_manifest_catalog_binding(manifest, catalog)
    return manifest


def load_compatibility_manifest(
    value: Any,
    catalog: CatalogRegistry,
    *,
    capture: InventoryCaptureEnvelope,
    profile: InventoryProfileContract,
    require_published: bool = False,
) -> CompatibilityManifestEnvelope:
    """Strictly decode and bind a manifest to catalog and optional capture."""

    try:
        manifest = (
            decode_compatibility_manifest(compatibility_manifest_to_payload(value))
            if type(value) is CompatibilityManifestEnvelope
            else decode_compatibility_manifest(value)
        )
    except InventoryCodecError as error:
        raise ManifestValidationError(str(error)) from error
    validate_manifest_catalog_binding(manifest, catalog)
    payload = manifest.payload
    if require_published and payload.capture_mode is not CaptureMode.PUBLISHED:
        raise ManifestValidationError("preview manifest cannot be used as a baseline")
    try:
        capture = validate_capture_binding(capture, catalog, profile)
    except (InventoryCodecError, ValueError) as error:
        raise ManifestValidationError(str(error)) from error
    if payload.inventory_capture_digest != capture.capture_digest:
        raise ManifestValidationError("manifest inventory capture digest mismatch")
    expected = build_compatibility_manifest(
        capture,
        catalog,
        profile=profile,
        target_architecture=payload.target_architecture,
        generated_at_utc=manifest.generated_at_utc,
    )
    if payload != expected.payload:
        raise ManifestValidationError(
            "manifest payload is not the authoritative capture reconciliation"
        )
    return manifest


def validate_manifest_catalog_binding(
    manifest: CompatibilityManifestEnvelope,
    catalog: CatalogRegistry,
) -> None:
    """Validate manifest self-digest and complete catalog ID binding."""

    try:
        manifest = decode_compatibility_manifest(
            compatibility_manifest_to_payload(manifest)
        )
    except InventoryCodecError as error:
        raise ManifestValidationError(str(error)) from error
    payload = manifest.payload
    try:
        validate_catalog(catalog).require_valid()
    except ValueError as error:
        raise ManifestValidationError(str(error)) from error
    if payload.catalog_schema_version != CATALOG_SCHEMA_VERSION:
        raise ManifestValidationError("manifest catalog schema version mismatch")
    if payload.catalog_snapshot_digest != catalog_inventory_digest(catalog):
        raise ManifestValidationError("manifest catalog snapshot digest mismatch")
    if (
        payload.capture_mode is CaptureMode.PUBLISHED
        and payload.reconciliation_summary.error_count
    ):
        raise ManifestValidationError(
            "published manifest records reconciliation errors"
        )
    expected_surface_ids = tuple(item.id for item in catalog.surfaces())
    if (
        tuple(item.surface_id for item in payload.surface_proofs)
        != expected_surface_ids
    ):
        raise ManifestValidationError(
            "manifest surface proof set is not catalog-complete"
        )
    expected_relation_ids = tuple(item.id for item in catalog.relations())
    if (
        tuple(item.relation_id for item in payload.relation_evaluations)
        != expected_relation_ids
    ):
        raise ManifestValidationError(
            "manifest relation evaluation set is not catalog-complete"
        )


@dataclass(frozen=True)
class StructuralChange:
    category: str
    identity: str
    change: str
    before_digest: str | None
    after_digest: str | None


@dataclass(frozen=True)
class CompatibilityStructuralDiff:
    changes: tuple[StructuralChange, ...]

    @property
    def empty(self) -> bool:
        return not self.changes


def _digest(value: object) -> str:
    return f"sha256:{content_digest(value)}"


def _observation_wire(value: InventoryObservation) -> dict[str, object]:
    return {
        "kind": value.kind.value,
        "subject_key": value.subject_key,
        "normalized_payload": dict(value.normalized_payload),
        "evidence": [
            {
                "repository": item.repository,
                "revision": item.revision,
                "path": item.path,
                "symbol": item.symbol,
                "file_digest": item.file_digest,
            }
            for item in value.evidence
        ],
        "scanner_id": value.scanner_id,
        "scanner_version": value.scanner_version,
    }


def _proof_wire(value: SurfaceCompatibilityProof) -> dict[str, object]:
    return {
        "surface_id": value.surface_id,
        "observation_keys": value.observation_keys,
        "evidence_digests": value.evidence_digests,
        "status": value.status.value,
    }


def _relation_wire(value: RelationEvaluation) -> dict[str, object]:
    return {
        "relation_id": value.relation_id,
        "result": value.result.value,
        "field_ids": value.field_ids,
    }


def _compare(
    category: str,
    before: dict[str, object],
    after: dict[str, object],
) -> list[StructuralChange]:
    changes: list[StructuralChange] = []
    for identity in sorted(before.keys() | after.keys()):
        old = before.get(identity)
        new = after.get(identity)
        if old == new:
            continue
        change = "added" if old is None else "removed" if new is None else "changed"
        changes.append(
            StructuralChange(
                category,
                identity,
                change,
                None if old is None else _digest(old),
                None if new is None else _digest(new),
            )
        )
    return changes


def diff_compatibility_manifests(
    before: CompatibilityManifestEnvelope,
    after: CompatibilityManifestEnvelope,
    *,
    before_capture: InventoryCaptureEnvelope | None = None,
    after_capture: InventoryCaptureEnvelope | None = None,
) -> CompatibilityStructuralDiff:
    """Compare stable payload facts, excluding timestamps and display hints."""

    changes: list[StructuralChange] = []
    changes.extend(
        _compare(
            "manifest_identity",
            {
                "profile_id": before.payload.profile_id,
                "target_architecture": before.payload.target_architecture,
                "adapter_revision": before.payload.adapter_revision,
                "source_revisions": tuple(
                    (item.repository, item.revision)
                    for item in before.payload.source_revisions
                ),
            },
            {
                "profile_id": after.payload.profile_id,
                "target_architecture": after.payload.target_architecture,
                "adapter_revision": after.payload.adapter_revision,
                "source_revisions": tuple(
                    (item.repository, item.revision)
                    for item in after.payload.source_revisions
                ),
            },
        )
    )
    if before.payload.catalog_snapshot_digest != after.payload.catalog_snapshot_digest:
        changes.append(
            StructuralChange(
                "catalog",
                "catalog_snapshot_digest",
                "changed",
                before.payload.catalog_snapshot_digest,
                after.payload.catalog_snapshot_digest,
            )
        )
    changes.extend(
        _compare(
            "relation_evaluation",
            {
                item.relation_id: _relation_wire(item)
                for item in before.payload.relation_evaluations
            },
            {
                item.relation_id: _relation_wire(item)
                for item in after.payload.relation_evaluations
            },
        )
    )
    changes.extend(
        _compare(
            "surface_proof",
            {
                item.surface_id: _proof_wire(item)
                for item in before.payload.surface_proofs
            },
            {
                item.surface_id: _proof_wire(item)
                for item in after.payload.surface_proofs
            },
        )
    )
    changes.extend(
        _compare(
            "reconciliation_status",
            {"summary": vars(before.payload.reconciliation_summary)},
            {"summary": vars(after.payload.reconciliation_summary)},
        )
    )
    if (before_capture is None) != (after_capture is None):
        raise ValueError("both captures are required for capture-level diff")
    if before_capture is not None and after_capture is not None:
        changes.extend(
            _compare(
                "observation",
                {
                    "|".join(item.identity): _observation_wire(item)
                    for item in before_capture.payload.observations
                },
                {
                    "|".join(item.identity): _observation_wire(item)
                    for item in after_capture.payload.observations
                },
            )
        )
        changes.extend(
            _compare(
                "scanner_completeness",
                {
                    "|".join(item.identity): item.completeness.value
                    for item in before_capture.payload.scanner_runs
                },
                {
                    "|".join(item.identity): item.completeness.value
                    for item in after_capture.payload.scanner_runs
                },
            )
        )
    return CompatibilityStructuralDiff(
        tuple(sorted(changes, key=lambda item: (item.category, item.identity)))
    )


__all__ = [
    "CompatibilityStructuralDiff",
    "ManifestValidationError",
    "StructuralChange",
    "build_compatibility_manifest",
    "diff_compatibility_manifests",
    "load_compatibility_manifest",
    "validate_manifest_catalog_binding",
]
