"""Serializable operation cost evidence, without live TileSight Timing."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Literal

OperationCostStatus = Literal["complete", "not_applicable", "unsupported"]


OPERATION_COST_SCHEMA_VERSION = "tilesight-h200-operation-cost/v2"


@dataclass(frozen=True)
class DTypeNormalizationEvidence:
    """One explicit source dtype to TileSight dtype projection."""

    source_dtype: str
    target_dtype: str
    role: str
    normalization: Literal["lexical_alias", "issue_equivalent_projection"]
    confidence: Literal["high", "low"]
    reason: str


@dataclass(frozen=True)
class ThroughputBindingEvidence:
    """Auditable projection of one official ``WorkThroughputBinding``."""

    semantic_operation_id: str
    official_op_id: str
    official_family: str
    work_index: int
    op_class: str
    engine: str
    dtype: str
    count: float
    semantic_flops: float
    issue_equivalent_flops: float
    capacity_per_s: float
    capacity_unit: str
    capacity_source: str
    fallback: str
    whole_device_service_s: float
    per_sm_scale: float
    per_sm_service_s: float
    provenance: tuple[tuple[str, Any], ...] = ()


@dataclass(frozen=True)
class ResourceServiceEvidence:
    resource: str
    service_time_s: float
    offset_s: float = 0.0


@dataclass(frozen=True)
class OperationProjectionEvidence:
    """One semantic operation and the exact official work it became."""

    semantic_operation_id: str
    source_work_kind: str
    source_flops: float
    source_bytes: float
    source_attrs: tuple[tuple[str, Any], ...]
    status: OperationCostStatus
    official_op_id: str | None = None
    official_family: str | None = None
    bindings: tuple[ThroughputBindingEvidence, ...] = ()
    dtype_normalizations: tuple[DTypeNormalizationEvidence, ...] = ()
    reason: str | None = None


@dataclass(frozen=True)
class PhaseOperationTimingEvidence:
    """Serializable evidence exactly matching one submitted TileSight Timing."""

    phase_id: str
    semantic_operation_ids: tuple[str, ...]
    status: OperationCostStatus
    operations: tuple[OperationProjectionEvidence, ...]
    resources: tuple[ResourceServiceEvidence, ...] = ()
    latency_s: float | None = None
    completion_semantics: str | None = None
    official_callable: str | None = None
    confidence: Literal["high", "low", "not_applicable"] = "not_applicable"
    reason: str | None = None

