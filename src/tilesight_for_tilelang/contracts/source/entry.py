"""TileOps provider descriptors and serializable entry evidence, not builders."""
from __future__ import annotations
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

EntryStatus = Literal[
    "single", "multi_separable", "multi_inseparable", "opaque", "failed"
]
EntryKind = Literal["materialized_primfunc", "jit_builder"]


@dataclass(frozen=True)
class EntryProviderDescriptor:
    """Frozen vendor-version facts, separate from structural entry discovery."""

    revision: str
    provider_version: str
    surface_version: str
    parameter_aliases: tuple[tuple[str, str], ...]
    unmaterialized: tuple[tuple[str, tuple[str, str, str]], ...] = ()
    split_selection: bool = False
    pre_discovery_rejections: tuple[tuple[str, str], ...] = ()
    require_forward_surface_proof: bool = False


@dataclass(frozen=True)
class EntryEvidence:
    evidence_id: str
    kind: str
    source_surface_id: str
    details: Mapping[str, Any] = field(default_factory=dict)
