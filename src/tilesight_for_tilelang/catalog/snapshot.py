"""Versioned read/verify boundary for catalog snapshot JSON."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..contracts import content_digest
from .types import CATALOG_SCHEMA_VERSION


class CatalogSnapshotError(ValueError):
    pass


@dataclass(frozen=True)
class CatalogSnapshotEnvelope:
    catalog_schema_version: str
    snapshot_digest: str
    payload: dict[str, Any]
    source_catalog_schema_version: str
    source_snapshot_digest: str


PayloadMigrator = Callable[[dict[str, Any]], dict[str, Any]]
_MIGRATORS: dict[tuple[int, int], PayloadMigrator] = {}


def _version(value: str) -> tuple[int, int]:
    match = re.fullmatch(r"(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)", value)
    if match is None:
        raise CatalogSnapshotError(f"invalid catalog schema version {value!r}")
    return int(match.group("major")), int(match.group("minor"))


def register_payload_migrator(
    from_version: str,
) -> Callable[[PayloadMigrator], PayloadMigrator]:
    source = _version(from_version)
    current = _version(CATALOG_SCHEMA_VERSION)
    if source[0] != current[0] or source[1] >= current[1]:
        raise ValueError("migrator source must be an older minor of the current major")

    def decorator(migrator: PayloadMigrator) -> PayloadMigrator:
        if source in _MIGRATORS:
            raise ValueError(f"catalog migrator already registered for {from_version}")
        _MIGRATORS[source] = migrator
        return migrator

    return decorator


def migrate_catalog_payload(payload: dict[str, Any]) -> dict[str, Any]:
    if type(payload) is not dict:
        raise CatalogSnapshotError("catalog snapshot payload must be an object")
    source_text = payload.get("catalog_schema_version")
    if type(source_text) is not str:
        raise CatalogSnapshotError(
            "catalog snapshot payload requires catalog_schema_version"
        )
    source = _version(source_text)
    current = _version(CATALOG_SCHEMA_VERSION)
    if source[0] != current[0]:
        raise CatalogSnapshotError(
            f"unsupported catalog schema major {source[0]}, expected {current[0]}"
        )
    if source[1] > current[1]:
        raise CatalogSnapshotError(
            f"catalog schema {source_text} is newer than supported {CATALOG_SCHEMA_VERSION}"
        )
    migrated = payload
    while source != current:
        migrator = _MIGRATORS.get(source)
        if migrator is None:
            raise CatalogSnapshotError(
                f"no catalog payload migrator registered from {source[0]}.{source[1]}"
            )
        migrated = migrator(migrated)
        if type(migrated) is not dict:
            raise CatalogSnapshotError("catalog migrator must return an object")
        next_text = migrated.get("catalog_schema_version")
        if type(next_text) is not str:
            raise CatalogSnapshotError(
                "catalog migrator dropped catalog_schema_version"
            )
        next_version = _version(next_text)
        if next_version[0] != source[0] or next_version[1] != source[1] + 1:
            raise CatalogSnapshotError(
                "catalog migrator must advance exactly one minor"
            )
        source = next_version
    return migrated


def load_catalog_snapshot(path: str | Path) -> CatalogSnapshotEnvelope:
    source = Path(path)
    try:
        raw = json.loads(
            source.read_text(encoding="utf-8"),
            parse_constant=lambda value: (_ for _ in ()).throw(
                CatalogSnapshotError(f"non-finite JSON constant {value!r}")
            ),
        )
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise CatalogSnapshotError(
            f"cannot read catalog snapshot {source}: {error}"
        ) from error
    if type(raw) is not dict or set(raw) != {
        "catalog_schema_version",
        "snapshot_digest",
        "payload",
    }:
        raise CatalogSnapshotError("catalog snapshot envelope has unexpected fields")
    version = raw["catalog_schema_version"]
    digest = raw["snapshot_digest"]
    payload = raw["payload"]
    if type(version) is not str or type(digest) is not str or type(payload) is not dict:
        raise CatalogSnapshotError("catalog snapshot envelope field types are invalid")
    if payload.get("catalog_schema_version") != version:
        raise CatalogSnapshotError("catalog envelope/payload schema versions disagree")
    expected = f"sha256:{content_digest(payload)}"
    if digest != expected:
        raise CatalogSnapshotError(
            f"catalog snapshot digest mismatch: expected {expected}, found {digest}"
        )
    migrated = migrate_catalog_payload(payload)
    migrated_digest = f"sha256:{content_digest(migrated)}"
    return CatalogSnapshotEnvelope(
        CATALOG_SCHEMA_VERSION,
        migrated_digest,
        migrated,
        version,
        digest,
    )


__all__ = [
    "CatalogSnapshotEnvelope",
    "CatalogSnapshotError",
    "load_catalog_snapshot",
    "migrate_catalog_payload",
    "register_payload_migrator",
]
