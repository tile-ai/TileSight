"""Maintainability catalog public contracts."""

from . import types as _types
from .builtins import build_stage_a_catalog
from .registry import CatalogBuilder, CatalogImpact, CatalogRegistry
from .snapshot import (
    CatalogSnapshotEnvelope,
    CatalogSnapshotError,
    load_catalog_snapshot,
)
from .types import *
from .validation import (
    validate_catalog,
    validate_gate_runners,
    validate_stage_a_baseline,
)

__all__ = [  # noqa: PLE0604 - type contract exports are defined once in types.__all__.
    "CatalogBuilder",
    "CatalogImpact",
    "CatalogRegistry",
    "CatalogSnapshotEnvelope",
    "CatalogSnapshotError",
    "build_stage_a_catalog",
    "load_catalog_snapshot",
    "validate_catalog",
    "validate_gate_runners",
    "validate_stage_a_baseline",
    *_types.__all__,
]
