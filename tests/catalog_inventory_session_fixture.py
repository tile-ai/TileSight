"""Process-scoped immutable inventory fixture for real-source positive gates.

Synthetic and fault-injection tests must not use this fixture: they exercise a
different scanner input or authority boundary.  There is deliberately no disk
cache, so every test process observes its own current source tree exactly once.
"""

from __future__ import annotations

from functools import cache
from pathlib import Path

import tilesight_for_tilelang.semantic_extractor as _builtin_handlers  # noqa: F401
from tilesight_for_tilelang.catalog import build_stage_a_catalog
from tilesight_for_tilelang.catalog.inventory import (
    InventoryContext,
    ScannerResult,
    default_inventory_scanner_registry,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
_ADAPTER_REVISION = "1" * 40
_scan_passes = 0


@cache
def real_source_inventory_results() -> tuple[ScannerResult, ...]:
    """Scan the unmodified adapter source once in the current test process."""

    global _scan_passes
    context = InventoryContext(
        REPO_ROOT.resolve(),
        (REPO_ROOT / "src" / "tilesight_for_tilelang").resolve(),
        (REPO_ROOT / "tests").resolve(),
        build_stage_a_catalog(),
        _ADAPTER_REVISION,
        "tilelang-v0.1.12-sm90a-v1",
        "sm_90a",
    )
    results = default_inventory_scanner_registry().scan_all(context)
    _scan_passes += 1
    return results


def real_source_inventory_result(scanner_id: str) -> ScannerResult:
    """Return one scanner result from the shared process snapshot."""

    matches = tuple(
        item
        for item in real_source_inventory_results()
        if item.run.scanner_id == scanner_id
    )
    if len(matches) != 1:
        raise KeyError(scanner_id)
    return matches[0]


def real_source_inventory_scan_passes() -> int:
    """Expose the harness budget as an auditable test postcondition."""

    return _scan_passes


__all__ = [
    "real_source_inventory_result",
    "real_source_inventory_results",
    "real_source_inventory_scan_passes",
]
