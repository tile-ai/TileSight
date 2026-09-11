"""Composite matching evidence; live result wrappers belong to the model."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Literal


COMPOSITE_PROJECTION_SCHEMA_VERSION = "tilesight-h200-composite-projection/v1"


CompositeStatus = Literal["complete", "unsupported"]


@dataclass(frozen=True)
class CompositeContractEvidence:
    contract_id: str
    matched: bool
    phase_ids: tuple[str, ...]
    semantic_operation_ids: tuple[str, ...]
    evidence: tuple[str, ...]
    reason: str | None = None

