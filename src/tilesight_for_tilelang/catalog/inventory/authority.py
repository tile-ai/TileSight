"""Shared authority validation for immutable inventory captures."""

from __future__ import annotations

from ..registry import CatalogRegistry
from ..types import CATALOG_SCHEMA_VERSION
from ..validation import validate_catalog
from .codec import (
    InventoryCodecError,
    decode_inventory_capture,
    inventory_capture_to_payload,
)
from .registry import InventoryProfileContract
from .types import InventoryCaptureEnvelope


def catalog_inventory_digest(catalog: CatalogRegistry) -> str:
    """Normalize the Stage-A bare digest at the Stage-B wire boundary."""

    if type(catalog) is not CatalogRegistry:
        raise TypeError("catalog must be exactly CatalogRegistry")
    return f"sha256:{catalog.snapshot_digest}"


def validate_capture_binding(
    capture: InventoryCaptureEnvelope,
    catalog: CatalogRegistry,
    profile: InventoryProfileContract,
) -> InventoryCaptureEnvelope:
    """Bind one capture to its envelope, catalog, profile, and source revisions.

    This is the single authority boundary shared by reconciliation, manifest
    construction, and manifest loading.  It performs no repository scanning.
    """

    if type(profile) is not InventoryProfileContract:
        raise TypeError("profile must be exactly InventoryProfileContract")
    try:
        canonical = decode_inventory_capture(inventory_capture_to_payload(capture))
        validate_catalog(catalog).require_valid()
    except (InventoryCodecError, ValueError) as error:
        raise ValueError(str(error)) from error
    payload = canonical.payload
    if payload.catalog_schema_version != CATALOG_SCHEMA_VERSION:
        raise ValueError("inventory capture catalog schema version mismatch")
    if payload.catalog_snapshot_digest != catalog_inventory_digest(catalog):
        raise ValueError("inventory capture/catalog digest mismatch")
    if payload.profile_id != profile.profile_id:
        raise ValueError("inventory capture/profile contract mismatch")

    revisions = {item.repository: item.revision for item in payload.source_revisions}
    if revisions.get(profile.adapter_repository) != payload.adapter_revision:
        raise ValueError(
            "inventory capture adapter revision does not match profile repository"
        )
    for observation in payload.observations:
        for evidence in observation.evidence:
            if revisions.get(evidence.repository) != evidence.revision:
                raise ValueError(
                    "inventory evidence revision is not bound to source revisions"
                )
    return canonical


__all__ = ["catalog_inventory_digest", "validate_capture_binding"]
