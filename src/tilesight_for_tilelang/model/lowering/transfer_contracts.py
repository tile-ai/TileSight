"""Transfer composition and compatibility imports for canonical data."""
from __future__ import annotations
from math import ceil, isfinite
from typing import Literal, TypeAlias
from tilesight_for_tilelang.contracts.work.transfer import AccessDirection, CompletionRelation, AccessScalar, COPY_CONVERSION_KEY, COPY_CONVERSION_SCHEMA, copy_storage_dtype, CopyConversion, copy_conversion, _require_id, _require_ids, _require_digest, _require_nonnegative, _require_positive, ExactAccessStreamFact, ResolvedExecutionDomainFact, _ACCESS_STREAM_FIELDS, UnresolvedAccessStreamFact, AccessStreamFact, AccessStreamProjectionSet, UnresolvedAccessStreamError, access_stream_calibration_fields, LocalCompletionContribution, EvidenceOwner, ResourceCompletionBinding, ResourceServiceContribution, ResourceCostProvenance, TransferCostContribution, BlockingPhaseCostProjection, LocalCompletionOnlyPhaseProjection, DeferredMemoryPhaseProjection, KernelCompletionSinkProjection

def project_blocking_transfer_cost(
    contribution: TransferCostContribution,
) -> tuple[
    BlockingPhaseCostProjection | LocalCompletionOnlyPhaseProjection,
    tuple[ResourceServiceContribution, ...],
]:
    """Split a contribution without silently forcing deferred service to block."""

    blocking = tuple(
        item
        for item in contribution.resource_services
        if item.completion_relation == "blocking"
    )
    deferred = tuple(
        item
        for item in contribution.resource_services
        if item.completion_relation == "deferred"
    )
    if not blocking:
        return (
            LocalCompletionOnlyPhaseProjection(
                contribution.local_completion.latency_s,
                contribution.local_completion,
            ),
            deferred,
        )
    latency = max(
        contribution.local_completion.latency_s,
        *(item.offset_s + item.service_time_s for item in blocking),
    )
    return (
        BlockingPhaseCostProjection(
            latency,
            contribution.local_completion,
            blocking,
        ),
        deferred,
    )


__all__ = [
    "AccessDirection",
    "AccessStreamFact",
    "AccessStreamProjectionSet",
    "BlockingPhaseCostProjection",
    "CompletionRelation",
    "DeferredMemoryPhaseProjection",
    "EvidenceOwner",
    "ExactAccessStreamFact",
    "KernelCompletionSinkProjection",
    "LocalCompletionContribution",
    "LocalCompletionOnlyPhaseProjection",
    "ResolvedExecutionDomainFact",
    "ResourceCompletionBinding",
    "ResourceCostProvenance",
    "ResourceServiceContribution",
    "TransferCostContribution",
    "UnresolvedAccessStreamError",
    "UnresolvedAccessStreamFact",
    "access_stream_calibration_fields",
    "project_blocking_transfer_cost",
]
