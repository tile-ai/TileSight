"""Single-scan orchestration shared by internal tools and release gates."""

from __future__ import annotations

from dataclasses import dataclass

from ..registry import CatalogRegistry
from .capture import WorktreeIdentity, capture_inventory, git_worktree_identity
from .manifest import build_compatibility_manifest
from .reconcile import reconcile_inventory
from .registry import (
    InventoryContext,
    InventoryProfileContract,
    InventoryScannerRegistry,
    RequiredScannerContract,
)
from .render import GeneratedCatalogDocs, render_catalog_docs
from .types import (
    CaptureMode,
    CompatibilityManifestEnvelope,
    InventoryCaptureEnvelope,
    ReconciliationReport,
    SourceRevision,
)


@dataclass(frozen=True)
class InventoryWorkflowResult:
    capture: InventoryCaptureEnvelope
    reconciliation: ReconciliationReport
    manifest: CompatibilityManifestEnvelope
    generated_docs: GeneratedCatalogDocs
    capture_scan_passes: int
    scanner_runs: int


def replay_inventory_capture(
    capture: InventoryCaptureEnvelope,
    catalog: CatalogRegistry,
    *,
    profile: InventoryProfileContract,
    target_architecture: str,
    generated_at_utc: str,
) -> InventoryWorkflowResult:
    """Derive every downstream artifact from a capture without source scanning."""

    report = reconcile_inventory(capture, catalog, profile=profile)
    manifest = build_compatibility_manifest(
        capture,
        catalog,
        profile=profile,
        target_architecture=target_architecture,
        generated_at_utc=generated_at_utc,
    )
    return InventoryWorkflowResult(
        capture,
        report,
        manifest,
        render_catalog_docs(catalog, manifest),
        0,
        len(capture.payload.scanner_runs),
    )


def run_inventory_workflow(
    context: InventoryContext,
    scanner_registry: InventoryScannerRegistry,
    *,
    profile: InventoryProfileContract,
    capture_mode: CaptureMode,
    source_revisions: tuple[SourceRevision, ...],
    captured_at_utc: str,
    generated_at_utc: str,
    worktree_identity: WorktreeIdentity | None = None,
) -> InventoryWorkflowResult:
    """Perform exactly one registry scan, then replay all downstream stages."""

    actual_scanners = tuple(
        RequiredScannerContract.from_registration(item)
        for item in scanner_registry.registrations()
    )
    if actual_scanners != profile.required_scanners:
        raise ValueError("scanner registry does not match the profile contract")
    if context.profile_id != profile.profile_id:
        raise ValueError("inventory context does not match the profile contract")
    if context.target_architecture != profile.target_architecture:
        raise ValueError("inventory target does not match the profile contract")
    if context.adapter_repository != profile.adapter_repository:
        raise ValueError("inventory adapter repository does not match the profile")
    identity = worktree_identity or git_worktree_identity(
        context.adapter_repository_root
    )
    capture = capture_inventory(
        context,
        scanner_registry,
        capture_mode=capture_mode,
        source_revisions=source_revisions,
        worktree_identity=identity,
        captured_at_utc=captured_at_utc,
    )
    replayed = replay_inventory_capture(
        capture,
        context.catalog_registry,
        profile=profile,
        target_architecture=context.target_architecture,
        generated_at_utc=generated_at_utc,
    )
    return InventoryWorkflowResult(
        replayed.capture,
        replayed.reconciliation,
        replayed.manifest,
        replayed.generated_docs,
        1,
        len(scanner_registry.registrations()),
    )


__all__ = [
    "InventoryWorkflowResult",
    "replay_inventory_capture",
    "run_inventory_workflow",
]
