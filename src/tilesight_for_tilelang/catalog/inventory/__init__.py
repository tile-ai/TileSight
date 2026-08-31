"""Maintainability inventory contracts and pure evaluation helpers.

This internal package is intentionally not re-exported by
``tilesight_for_tilelang.catalog`` or the public profiling API.
"""

from . import types as _types
from .authority import validate_capture_binding
from .capture import WorktreeIdentity, capture_inventory, git_worktree_identity
from .codec import (
    InventoryCodecError,
    compatibility_manifest_to_payload,
    create_compatibility_manifest_envelope,
    create_inventory_capture_envelope,
    decode_compatibility_manifest,
    decode_inventory_capture,
    decode_reconciliation_report,
    inventory_capture_to_payload,
    reconciliation_report_to_payload,
)
from .condition_evaluator import ConditionEvaluationError, evaluate_condition
from .manifest import (
    CompatibilityStructuralDiff,
    ManifestValidationError,
    StructuralChange,
    build_compatibility_manifest,
    diff_compatibility_manifests,
    load_compatibility_manifest,
    validate_manifest_catalog_binding,
)
from .reconcile import (
    InventoryPolicy,
    ReconciliationIssueGroup,
    catalog_inventory_digest,
    default_inventory_policy,
    observation_owner_ids,
    reconcile_inventory,
    summarize_reconciliation_issues,
)
from .registry import (
    InventoryContext,
    InventoryProfileContract,
    InventoryScanner,
    InventoryScannerCatalog,
    InventoryScannerRegistry,
    RequiredScannerContract,
    ScannerRegistration,
    ScannerResult,
    default_inventory_profile_contract,
    default_inventory_scanner_registry,
)
from .render import (
    RULE_CATALOG_PATH,
    SURFACE_MATRIX_PATH,
    GeneratedCatalogDocs,
    render_catalog_docs,
    synchronize_catalog_docs,
)
from .types import *
from .workflow import (
    InventoryWorkflowPublicationError,
    InventoryWorkflowResult,
    replay_inventory_capture,
    run_inventory_workflow,
)

__all__ = [  # noqa: PLE0604 - type exports are defined once in types.__all__.
    "ConditionEvaluationError",
    "CompatibilityStructuralDiff",
    "InventoryPolicy",
    "ReconciliationIssueGroup",
    "GeneratedCatalogDocs",
    "InventoryCodecError",
    "InventoryContext",
    "InventoryProfileContract",
    "InventoryScanner",
    "InventoryScannerCatalog",
    "InventoryScannerRegistry",
    "InventoryWorkflowResult",
    "InventoryWorkflowPublicationError",
    "ManifestValidationError",
    "RULE_CATALOG_PATH",
    "RequiredScannerContract",
    "ScannerResult",
    "SURFACE_MATRIX_PATH",
    "StructuralChange",
    "WorktreeIdentity",
    "ScannerRegistration",
    "compatibility_manifest_to_payload",
    "build_compatibility_manifest",
    "catalog_inventory_digest",
    "capture_inventory",
    "create_compatibility_manifest_envelope",
    "create_inventory_capture_envelope",
    "decode_compatibility_manifest",
    "decode_inventory_capture",
    "decode_reconciliation_report",
    "default_inventory_policy",
    "default_inventory_profile_contract",
    "default_inventory_scanner_registry",
    "evaluate_condition",
    "diff_compatibility_manifests",
    "inventory_capture_to_payload",
    "git_worktree_identity",
    "load_compatibility_manifest",
    "observation_owner_ids",
    "reconcile_inventory",
    "render_catalog_docs",
    "replay_inventory_capture",
    "run_inventory_workflow",
    "synchronize_catalog_docs",
    "summarize_reconciliation_issues",
    "validate_manifest_catalog_binding",
    "validate_capture_binding",
    "reconciliation_report_to_payload",
    *_types.__all__,
]
