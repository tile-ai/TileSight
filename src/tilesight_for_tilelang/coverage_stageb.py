"""Typed Stage-B closure of the latest TileOps call-semantic universe."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from enum import Enum
from pathlib import Path
from typing import Any

from .call_semantics import (
    DEFAULT_CALL_SEMANTIC_REGISTRY,
    CallAlternativeKey,
    CallGuardStep,
    CallSemanticDisposition,
    GuardedCallOccurrenceKey,
    ResolvedCallSemantic,
    canonical_call_identity_payload,
)
from .contracts import byte_digest, content_digest
from .coverage_contracts import (
    CompiledKernelKey,
    LaunchDisposition,
    LoweringRequestKey,
    Stage0Baseline,
)
from .coverage_stage0 import compiled_semantic_occurrence_key
from .coverage_stagef import StageFUniverseDelta

STAGEB_CAPTURE_SCHEMA_VERSION = "tileops-latency-stageb-capture/v1"
STAGEB_CAPTURE_PROJECTION_SCHEMA_VERSION = (
    "tileops-latency-stageb-contract-projection/v1"
)
STAGEB_CLOSURE_SCHEMA_VERSION = "tileops-latency-stageb-closure/v1"
STAGEB_RELATION_PROJECTOR_ID = "tilesight_for_tilelang.stageb.call_relations"
STAGEB_RELATION_PROJECTOR_VERSION = "1"
STAGEB_NORMALIZATION_PROJECTOR_ID = (
    "tilesight_for_tilelang.stageb.semantic_normalization"
)
STAGEB_NORMALIZATION_PROJECTOR_VERSION = "1"
_STAGEB_CAPTURE_TOOL_PATHS = frozenset(
    {
        "tools/build_tileops_call_match_catalog.py",
        "tools/build_tileops_latency_stageb_closure.py",
        "tools/build_tileops_latency_stageb_selection.py",
        "tools/run_tileops_latency_stageb_capture.py",
        "tools/tileops_scan_pytest_plugin.py",
        "tools/tileops_stageb_pytest_plugin.py",
    }
)


def required_stageb_producer_paths(producer_root: Path) -> frozenset[str]:
    """Return the complete live Python source closure used by Stage B.

    The capture enters the public profiling API, so a short hand-maintained
    import list is not a safe authority boundary: transitive changes in entry
    resolution, report validation, the semantic schema, or lowering can alter
    the projection.  Freezing the package's Python sources plus the five
    capture/publication tools makes additions and edits fail closed without a
    fragile import parser.
    """

    package_root = producer_root / "src" / "tilesight_for_tilelang"
    if not package_root.is_dir():
        raise ValueError("Stage-B producer root has no adapter package")
    package_paths = {
        path.relative_to(producer_root).as_posix()
        for path in package_root.rglob("*.py")
        if path.is_file()
    }
    required = package_paths | set(_STAGEB_CAPTURE_TOOL_PATHS)
    missing = sorted(path for path in required if not (producer_root / path).is_file())
    if missing:
        raise ValueError(f"Stage-B producer closure has missing files: {missing}")
    return frozenset(required)


class CallDeltaDisposition(str, Enum):
    RETAINED = "retained"
    SUPERSEDED = "superseded"


class RequestSemanticDisposition(str, Enum):
    TARGET_SUPPORTED = "target_supported"
    REVIEWED_MULTI_UNSUPPORTED = "reviewed_multi_unsupported"
    REVIEWED_TRUE_EXTERN_UNSUPPORTED = "reviewed_true_extern_unsupported"


@dataclass(frozen=True)
class CallClosureRecord:
    guarded_key: GuardedCallOccurrenceKey
    source_occurrence_digest: str
    normalized_occurrence_digest: str
    source_call_payload: str
    normalized_call_payload: str
    resolution: ResolvedCallSemantic
    disposition: CallDeltaDisposition
    owner_region_id: str
    ancestor_region_ids: tuple[str, ...]
    evidence_digest: str

    def __post_init__(self) -> None:
        for label, value in (
            ("source occurrence", self.source_occurrence_digest),
            ("normalized occurrence", self.normalized_occurrence_digest),
            ("evidence", self.evidence_digest),
        ):
            _require_digest(label, value)
        _require_text("owner_region_id", self.owner_region_id)
        _require_unique_text("ancestor_region_ids", self.ancestor_region_ids)
        if self.owner_region_id != self.ancestor_region_ids[0]:
            raise ValueError("call owner region must begin its ancestry")
        source = _json_object(self.source_call_payload, "source call payload")
        normalized = _json_object(
            self.normalized_call_payload, "normalized call payload"
        )
        if (
            compiled_semantic_occurrence_key(self.guarded_key.kernel, "call", source)
            != self.source_occurrence_digest
            or compiled_semantic_occurrence_key(
                self.guarded_key.kernel, "call", normalized
            )
            != self.normalized_occurrence_digest
        ):
            raise ValueError("call occurrence payload is not bound to its kernel")
        if self.guarded_key.semantic_call_id != source.get("id"):
            raise ValueError("guarded call ID disagrees with source payload")
        if self.resolution.source_occurrence_digest != self.source_occurrence_digest:
            raise ValueError("call resolution changed its source occurrence")
        if dict(self.resolution.normalized_call_payload) != normalized:
            raise ValueError("call resolution and normalized payload disagree")
        expected = (
            CallDeltaDisposition.RETAINED
            if self.source_occurrence_digest == self.normalized_occurrence_digest
            else CallDeltaDisposition.SUPERSEDED
        )
        if self.disposition is not expected:
            raise ValueError("call delta disposition is inconsistent")

    @property
    def digest(self) -> str:
        return content_digest(_wire(asdict(self)))

    def to_payload(self) -> dict[str, Any]:
        return {
            "guarded_key": _wire(asdict(self.guarded_key)),
            "guarded_key_digest": self.guarded_key.digest,
            "source_occurrence_digest": self.source_occurrence_digest,
            "normalized_occurrence_digest": self.normalized_occurrence_digest,
            "source_call_payload": self.source_call_payload,
            "normalized_call_payload": self.normalized_call_payload,
            "resolution": _wire(asdict(self.resolution)),
            "resolution_digest": self.resolution.digest,
            "disposition": self.disposition.value,
            "owner_region_id": self.owner_region_id,
            "ancestor_region_ids": list(self.ancestor_region_ids),
            "evidence_digest": self.evidence_digest,
            "record_digest": self.digest,
        }


@dataclass(frozen=True)
class DerivedAccessRecord:
    kernel: CompiledKernelKey
    source_access_occurrence_digest: str
    normalized_access_occurrence_digest: str
    source_access_payload: str
    normalized_access_payload: str
    source_call_occurrence_digest: str
    operation_id: str
    rule_id: str
    evidence_digest: str

    def __post_init__(self) -> None:
        for label, value in (
            ("source access", self.source_access_occurrence_digest),
            ("normalized access", self.normalized_access_occurrence_digest),
            ("source call", self.source_call_occurrence_digest),
            ("evidence", self.evidence_digest),
        ):
            _require_digest(label, value)
        if (
            self.source_access_occurrence_digest
            == self.normalized_access_occurrence_digest
        ):
            raise ValueError("derived access must supersede its raw occurrence")
        _require_text("operation_id", self.operation_id)
        _require_text("rule_id", self.rule_id)
        source = _json_object(self.source_access_payload, "source access payload")
        normalized = _json_object(
            self.normalized_access_payload, "normalized access payload"
        )
        if (
            compiled_semantic_occurrence_key(self.kernel, "access", source)
            != self.source_access_occurrence_digest
            or compiled_semantic_occurrence_key(self.kernel, "access", normalized)
            != self.normalized_access_occurrence_digest
        ):
            raise ValueError("derived access payload is not bound to its kernel")
        if (
            source.get("access_kind") != "read"
            or normalized.get("access_kind") != "atomic"
        ):
            raise ValueError("atomic access normalization has invalid effects")

    @property
    def digest(self) -> str:
        return content_digest(_wire(asdict(self)))

    def to_payload(self) -> dict[str, Any]:
        return {
            "kernel": _wire(asdict(self.kernel)),
            "source_access_occurrence_digest": self.source_access_occurrence_digest,
            "normalized_access_occurrence_digest": (
                self.normalized_access_occurrence_digest
            ),
            "source_access_payload": self.source_access_payload,
            "normalized_access_payload": self.normalized_access_payload,
            "source_call_occurrence_digest": self.source_call_occurrence_digest,
            "operation_id": self.operation_id,
            "rule_id": self.rule_id,
            "evidence_digest": self.evidence_digest,
            "record_digest": self.digest,
        }


@dataclass(frozen=True)
class RequestCallSemanticRecord:
    request: LoweringRequestKey
    disposition: RequestSemanticDisposition
    guarded_call_key_digests: tuple[str, ...]
    normalized_call_occurrence_digests: tuple[str, ...]
    call_membership_reasons: tuple[tuple[str, str], ...]
    semantic_complete: bool
    evidence_digest: str

    def __post_init__(self) -> None:
        if not isinstance(self.request, LoweringRequestKey):
            raise TypeError("request semantic record requires a typed request")
        _require_unique_digests(
            "request guarded calls", self.guarded_call_key_digests, allow_empty=True
        )
        _require_unique_digests(
            "request normalized calls",
            self.normalized_call_occurrence_digests,
            allow_empty=True,
        )
        reason_keys = tuple(item[0] for item in self.call_membership_reasons)
        if (
            tuple(sorted(self.call_membership_reasons)) != self.call_membership_reasons
            or len(reason_keys) != len(set(reason_keys))
            or set(reason_keys) != set(self.guarded_call_key_digests)
        ):
            raise ValueError("request call membership reasons are not a total map")
        for guarded_digest, reason in self.call_membership_reasons:
            _require_digest("request membership call", guarded_digest)
            if reason not in {
                "full_native",
                "operation_consumer",
                "standalone_region",
            }:
                raise ValueError("request call membership reason is invalid")
        _require_digest("request semantic evidence", self.evidence_digest)
        if not self.semantic_complete:
            raise ValueError("Stage-B published requests must be semantic complete")

    @property
    def digest(self) -> str:
        return content_digest(_wire(asdict(self)))

    def to_payload(self) -> dict[str, Any]:
        return {
            "request": _wire(asdict(self.request)),
            "request_digest": self.request.digest,
            "disposition": self.disposition.value,
            "guarded_call_key_digests": list(self.guarded_call_key_digests),
            "normalized_call_occurrence_digests": list(
                self.normalized_call_occurrence_digests
            ),
            "call_membership_reasons": [
                list(item) for item in self.call_membership_reasons
            ],
            "semantic_complete": self.semantic_complete,
            "evidence_digest": self.evidence_digest,
            "record_digest": self.digest,
        }


@dataclass(frozen=True)
class StageBClosure:
    source_stage0_payload_digest: str
    source_stagef_payload_digest: str
    capture_projection_payload: str
    capture_projection_digest: str
    call_registry_payload: str
    call_registry_snapshot_digest: str
    extern_boundary_catalog_payload: str
    extern_boundary_catalog_digest: str
    relation_projector_id: str
    relation_projector_version: str
    normalization_projector_id: str
    normalization_projector_version: str
    producer_source_digests: tuple[tuple[str, str], ...]
    source_call_occurrence_keys: tuple[str, ...]
    latest_call_occurrence_keys: tuple[str, ...]
    retained_call_occurrence_keys: tuple[str, ...]
    added_call_occurrence_keys: tuple[str, ...]
    superseded_call_occurrences: tuple[tuple[str, str], ...]
    source_access_occurrence_keys: tuple[str, ...]
    latest_access_occurrence_keys: tuple[str, ...]
    retained_access_occurrence_keys: tuple[str, ...]
    superseded_access_occurrences: tuple[tuple[str, str], ...]
    call_records: tuple[CallClosureRecord, ...]
    derived_access_records: tuple[DerivedAccessRecord, ...]
    request_records: tuple[RequestCallSemanticRecord, ...]

    schema_version: str = STAGEB_CLOSURE_SCHEMA_VERSION

    def __post_init__(self) -> None:
        for label, value in (
            ("Stage-0 payload", self.source_stage0_payload_digest),
            ("Stage-F payload", self.source_stagef_payload_digest),
            ("capture projection", self.capture_projection_digest),
            ("call registry", self.call_registry_snapshot_digest),
            ("extern boundary catalog", self.extern_boundary_catalog_digest),
        ):
            _require_digest(label, value)
        if self.schema_version != STAGEB_CLOSURE_SCHEMA_VERSION:
            raise ValueError("Stage-B closure uses a foreign schema")
        if self.relation_projector_id != STAGEB_RELATION_PROJECTOR_ID or (
            self.relation_projector_version != STAGEB_RELATION_PROJECTOR_VERSION
        ):
            raise ValueError("Stage-B relation projector identity drifted")
        if self.normalization_projector_id != STAGEB_NORMALIZATION_PROJECTOR_ID or (
            self.normalization_projector_version
            != STAGEB_NORMALIZATION_PROJECTOR_VERSION
        ):
            raise ValueError("Stage-B normalization projector identity drifted")
        producer_root = Path(__file__).resolve().parents[2]
        if {item[0] for item in self.producer_source_digests} != set(
            required_stageb_producer_paths(producer_root)
        ) or tuple(
            sorted(self.producer_source_digests)
        ) != self.producer_source_digests:
            raise ValueError("Stage-B producer source closure is incomplete or foreign")
        for path, digest in self.producer_source_digests:
            _require_text("producer source path", path)
            _require_digest("producer source digest", digest)
        if (
            content_digest(
                _json_object(self.capture_projection_payload, "capture projection")
            )
            != self.capture_projection_digest
        ):
            raise ValueError("Stage-B capture projection digest is stale")
        registry = _json_object(self.call_registry_payload, "call registry")
        if registry.get("snapshot_digest") != self.call_registry_snapshot_digest:
            raise ValueError("Stage-B call registry payload is stale")
        extern_catalog = _json_object(
            self.extern_boundary_catalog_payload, "extern boundary catalog"
        )
        if (
            extern_catalog.get("catalog_digest") != self.extern_boundary_catalog_digest
            or extern_catalog.get("source_registry_snapshot_digest")
            != self.call_registry_snapshot_digest
        ):
            raise ValueError("Stage-B extern boundary catalog is stale")
        source_calls = set(self.source_call_occurrence_keys)
        retained_calls = set(self.retained_call_occurrence_keys)
        superseded_sources = {item[0] for item in self.superseded_call_occurrences}
        normalized_superseded = {item[1] for item in self.superseded_call_occurrences}
        if (
            retained_calls & superseded_sources
            or (retained_calls | superseded_sources) != source_calls
        ):
            raise ValueError(
                "Stage-B call delta does not partition its source universe"
            )
        if set(self.added_call_occurrence_keys) != normalized_superseded - source_calls:
            raise ValueError("Stage-B added-call set disagrees with supersession")
        if (
            set(self.latest_call_occurrence_keys)
            != retained_calls | normalized_superseded
        ):
            raise ValueError("Stage-B latest call universe is not conserved")
        if {
            item.source_occurrence_digest for item in self.call_records
        } != source_calls:
            raise ValueError("Stage-B call records do not cover the source universe")
        source_accesses = set(self.source_access_occurrence_keys)
        retained_accesses = set(self.retained_access_occurrence_keys)
        superseded_access_sources = {
            item[0] for item in self.superseded_access_occurrences
        }
        normalized_accesses = {item[1] for item in self.superseded_access_occurrences}
        if (
            retained_accesses & superseded_access_sources
            or (retained_accesses | superseded_access_sources) != source_accesses
        ):
            raise ValueError(
                "Stage-B access delta does not partition its source universe"
            )
        if (
            len(normalized_accesses) != len(self.superseded_access_occurrences)
            or normalized_accesses & retained_accesses
        ):
            raise ValueError(
                "Stage-B normalized access replacements collide with one another "
                "or retained occurrences"
            )
        if set(self.latest_access_occurrence_keys) != (
            retained_accesses | normalized_accesses
        ):
            raise ValueError("Stage-B latest access universe is not conserved")
        if {
            (
                item.source_access_occurrence_digest,
                item.normalized_access_occurrence_digest,
            )
            for item in self.derived_access_records
        } != set(self.superseded_access_occurrences):
            raise ValueError(
                "Stage-B derived access records disagree with access delta"
            )
        calls_by_source = {
            item.source_occurrence_digest: item for item in self.call_records
        }
        for access in self.derived_access_records:
            call = calls_by_source.get(access.source_call_occurrence_digest)
            if call is None or call.guarded_key.kernel != access.kernel:
                raise ValueError(
                    "derived access source call is missing or belongs to another kernel"
                )
        request_digests = tuple(item.request.digest for item in self.request_records)
        if len(request_digests) != len(set(request_digests)):
            raise ValueError("Stage-B repeats a lowering request")

    @property
    def payload_digest(self) -> str:
        return content_digest(self.to_payload())

    def to_payload(self) -> dict[str, Any]:
        counts = {
            "source_calls": len(self.source_call_occurrence_keys),
            "retained_calls": len(self.retained_call_occurrence_keys),
            "superseded_calls": len(self.superseded_call_occurrences),
            "latest_calls": len(self.latest_call_occurrence_keys),
            "source_accesses": len(self.source_access_occurrence_keys),
            "derived_accesses": len(self.derived_access_records),
            "latest_accesses": len(self.latest_access_occurrence_keys),
            "requests": len(self.request_records),
            "target_supported_requests": sum(
                item.disposition is RequestSemanticDisposition.TARGET_SUPPORTED
                for item in self.request_records
            ),
            "reviewed_multi_requests": sum(
                item.disposition
                is RequestSemanticDisposition.REVIEWED_MULTI_UNSUPPORTED
                for item in self.request_records
            ),
            "reviewed_true_extern_requests": sum(
                item.disposition
                is RequestSemanticDisposition.REVIEWED_TRUE_EXTERN_UNSUPPORTED
                for item in self.request_records
            ),
        }
        return {
            "schema_version": self.schema_version,
            "source_stage0_payload_digest": self.source_stage0_payload_digest,
            "source_stagef_payload_digest": self.source_stagef_payload_digest,
            "capture_projection_payload": self.capture_projection_payload,
            "capture_projection_digest": self.capture_projection_digest,
            "call_registry_payload": self.call_registry_payload,
            "call_registry_snapshot_digest": self.call_registry_snapshot_digest,
            "extern_boundary_catalog_payload": self.extern_boundary_catalog_payload,
            "extern_boundary_catalog_digest": self.extern_boundary_catalog_digest,
            "relation_projector_id": self.relation_projector_id,
            "relation_projector_version": self.relation_projector_version,
            "normalization_projector_id": self.normalization_projector_id,
            "normalization_projector_version": self.normalization_projector_version,
            "producer_source_digests": [
                list(item) for item in self.producer_source_digests
            ],
            "source_call_occurrence_keys": list(self.source_call_occurrence_keys),
            "latest_call_occurrence_keys": list(self.latest_call_occurrence_keys),
            "retained_call_occurrence_keys": list(self.retained_call_occurrence_keys),
            "added_call_occurrence_keys": list(self.added_call_occurrence_keys),
            "superseded_call_occurrences": [
                list(item) for item in self.superseded_call_occurrences
            ],
            "source_access_occurrence_keys": list(self.source_access_occurrence_keys),
            "latest_access_occurrence_keys": list(self.latest_access_occurrence_keys),
            "retained_access_occurrence_keys": list(
                self.retained_access_occurrence_keys
            ),
            "superseded_access_occurrences": [
                list(item) for item in self.superseded_access_occurrences
            ],
            "call_records": [item.to_payload() for item in self.call_records],
            "derived_access_records": [
                item.to_payload() for item in self.derived_access_records
            ],
            "request_records": [item.to_payload() for item in self.request_records],
            "counts": counts,
        }


def _without_process_local_fields(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {
            str(key): _without_process_local_fields(item)
            for key, item in value.items()
            if key not in {"stable_id", "source", "diagnostics"}
        }
    if isinstance(value, (tuple, list)):
        return [_without_process_local_fields(item) for item in value]
    return value


def _canonical_access_payload(access: Mapping[str, Any]) -> dict[str, Any]:
    fields = (
        "id",
        "occurrence_ids",
        "buffer_id",
        "access_kind",
        "index_root_ids",
        "value_root_id",
        "predicate_expr_id",
        "requested_transport",
        "region_shape",
        "enclosing_axis_ids",
    )
    missing = set(fields) - set(access)
    if missing:
        raise ValueError(
            f"semantic access is missing identity fields: {sorted(missing)}"
        )
    return {key: _without_process_local_fields(access[key]) for key in fields}


def _expression_closure(
    roots: Sequence[str], expressions: Mapping[str, Mapping[str, Any]]
) -> frozenset[str]:
    seen: set[str] = set()
    stack = list(roots)
    while stack:
        expression_id = stack.pop()
        if expression_id in seen:
            continue
        expression = expressions.get(expression_id)
        if expression is None:
            raise ValueError(f"expression closure references unknown {expression_id}")
        seen.add(expression_id)
        stack.extend(expression.get("operand_ids", ()))
    return frozenset(seen)


def _operation_roots(
    operation: Mapping[str, Any],
    accesses: Mapping[str, Mapping[str, Any]],
) -> tuple[str, ...]:
    roots = list(operation.get("value_root_ids", ()))
    payload = operation.get("primitive_payload")
    if isinstance(payload, Mapping):
        for argument in payload.get("arguments", ()):
            if isinstance(argument, Mapping):
                roots.extend(argument.get("value_expr_ids", ()))
    for access_id in operation.get("access_ids", ()):
        access = accesses.get(access_id)
        if access is None:
            raise ValueError(f"operation references unknown access {access_id}")
        roots.extend(access.get("index_root_ids", ()))
        for field in ("value_root_id", "predicate_expr_id"):
            value = access.get(field)
            if type(value) is str:
                roots.append(value)
    return tuple(dict.fromkeys(roots))


def _region_ancestry(
    region_id: str, regions: Mapping[str, Mapping[str, Any]]
) -> tuple[str, ...]:
    result = []
    current: str | None = region_id
    while current is not None:
        if current in result:
            raise ValueError("semantic region ancestry contains a cycle")
        region = regions.get(current)
        if region is None:
            raise ValueError(f"semantic region ancestry references unknown {current}")
        result.append(current)
        parent = region.get("parent_id")
        current = parent if type(parent) is str else None
    return tuple(result)


def _preorder_occurrence_index(value: Mapping[str, Any], label: str) -> int:
    occurrences = value.get("occurrence_ids")
    if not isinstance(occurrences, list) or len(occurrences) != 1:
        raise ValueError(f"{label} does not have exactly one source occurrence")
    occurrence = occurrences[0]
    prefix = "occ:body.preorder["
    if (
        type(occurrence) is not str
        or not occurrence.startswith(prefix)
        or not occurrence.endswith("]")
    ):
        raise ValueError(f"{label} has a foreign source occurrence")
    token = occurrence[len(prefix) : -1]
    if not token.isdigit():
        raise ValueError(f"{label} has a non-numeric preorder occurrence")
    return int(token)


@dataclass(frozen=True)
class _AmbiguousSiblingRange:
    parent_region_id: str | None
    sibling_region_ids: tuple[str, ...]
    start: int
    end: int | None


@dataclass(frozen=True)
class _SourceRegionIndex:
    intervals: Mapping[str, tuple[int, int | None, int]]
    ambiguous_sibling_ranges: tuple[_AmbiguousSiblingRange, ...]


def _source_region_intervals(
    regions: Mapping[str, Mapping[str, Any]],
) -> _SourceRegionIndex:
    """Build disjoint sibling intervals from semantic preorder provenance.

    True/false branch wrapper regions share the IfThenElse source occurrence.
    Their first distinct descendants identify the actual arm starts; an empty
    sibling has no executable interval.  Nested wrappers may still share a
    start and are disambiguated by ancestry depth.
    """

    starts = {
        region_id: _preorder_occurrence_index(region, "semantic region")
        for region_id, region in regions.items()
    }
    ancestries = {
        region_id: _region_ancestry(region_id, regions) for region_id in regions
    }
    sibling_groups: dict[tuple[str | None, int], list[str]] = {}
    for region_id, region in regions.items():
        parent = region.get("parent_id")
        parent_id = parent if type(parent) is str else None
        sibling_groups.setdefault((parent_id, starts[region_id]), []).append(region_id)
    effective_starts: dict[str, int | None] = {}
    for region_id, start in starts.items():
        parent = regions[region_id].get("parent_id")
        parent_id = parent if type(parent) is str else None
        siblings = sibling_groups[(parent_id, start)]
        if len(siblings) == 1:
            effective_starts[region_id] = start
            continue
        descendant_starts = [
            other_start
            for other_id, other_start in starts.items()
            if region_id in ancestries[other_id] and other_start > start
        ]
        effective_starts[region_id] = (
            min(descendant_starts) if descendant_starts else None
        )
    result: dict[str, tuple[int, int | None, int]] = {}
    for region_id, start in effective_starts.items():
        if start is None:
            continue
        later_outside = [
            other_start
            for other_id, other_start in effective_starts.items()
            if other_start is not None
            and other_start > start
            and region_id not in ancestries[other_id]
        ]
        result[region_id] = (
            start,
            min(later_outside) if later_outside else None,
            len(ancestries[region_id]),
        )
    ambiguous_ranges = []
    for (parent_id, wrapper_start), siblings in sorted(
        sibling_groups.items(), key=lambda item: (str(item[0][0]), item[0][1])
    ):
        if len(siblings) == 1:
            continue
        sibling_effective_starts = [effective_starts[item] for item in siblings]
        if all(item is not None for item in sibling_effective_starts):
            continue
        # A direct fact may appear after the shared wrapper but before the
        # first distinguishable descendant.  The whole wrapper interval is
        # therefore ambiguous as soon as any sibling lacks structural proof.
        ambiguity_start = wrapper_start
        later_outside_parent = [
            other_start
            for other_id, other_start in effective_starts.items()
            if other_start is not None
            and other_start > ambiguity_start
            and (
                parent_id is None
                or parent_id not in ancestries[other_id]
            )
        ]
        ambiguous_ranges.append(
            _AmbiguousSiblingRange(
                parent_region_id=parent_id,
                sibling_region_ids=tuple(sorted(siblings)),
                start=ambiguity_start,
                end=min(later_outside_parent) if later_outside_parent else None,
            )
        )
    return _SourceRegionIndex(result, tuple(ambiguous_ranges))


def _call_source_region(
    call: Mapping[str, Any], intervals: _SourceRegionIndex
) -> str:
    """Recover the exact enclosing semantic region from frozen preorder facts."""

    call_index = _preorder_occurrence_index(call, "semantic call")
    for ambiguous in intervals.ambiguous_sibling_ranges:
        if ambiguous.start <= call_index and (
            ambiguous.end is None or call_index < ambiguous.end
        ):
            raise ValueError(
                "semantic call cannot be assigned across equal-preorder siblings: "
                f"preorder={call_index}, siblings={ambiguous.sibling_region_ids}"
            )
    candidates: list[tuple[int, int, str]] = []
    for region_id, (start, end, depth) in intervals.intervals.items():
        if start <= call_index and (end is None or call_index < end):
            candidates.append((depth, start, region_id))
    if not candidates:
        raise ValueError(f"semantic call at preorder {call_index} has no region")
    deepest = max(item[0] for item in candidates)
    winners = [item for item in candidates if item[0] == deepest]
    if len(winners) != 1:
        raise ValueError(
            f"semantic call at preorder {call_index} has ambiguous sibling regions"
        )
    return winners[0][2]


def _guard_path(
    ancestry: tuple[str, ...], controls: Sequence[Mapping[str, Any]]
) -> tuple[dict[str, str], ...]:
    by_arm: dict[str, tuple[str, str]] = {}
    for control in controls:
        control_id = control.get("id")
        if type(control_id) is not str:
            continue
        for field, outcome in (
            ("true_region_id", "true"),
            ("false_region_id", "false"),
        ):
            region_id = control.get(field)
            if type(region_id) is str:
                if region_id in by_arm:
                    raise ValueError("one region arm is owned by multiple controls")
                by_arm[region_id] = (control_id, outcome)
    steps = []
    for region_id in reversed(ancestry):
        owner = by_arm.get(region_id)
        if owner is not None:
            steps.append(
                {
                    "control_fact_id": owner[0],
                    "arm_region_id": region_id,
                    "predicate_outcome": owner[1],
                }
            )
    return tuple(steps)


def _lowest_common_region(
    owner_region_ids: Sequence[str], regions: Mapping[str, Mapping[str, Any]]
) -> str:
    if not owner_region_ids:
        raise ValueError("lowest common region requires at least one owner")
    ancestries = [_region_ancestry(item, regions) for item in owner_region_ids]
    common = set(ancestries[0]).intersection(*map(set, ancestries[1:]))
    result = next((item for item in ancestries[0] if item in common), None)
    if result is None:
        raise ValueError("semantic owners have no common region")
    return result


def _literal_kind(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, Mapping) and value.get("$type") == "FloatLiteralFact":
        return "float"
    if type(value) is bool:
        return "bool"
    if type(value) is int:
        return "int"
    if type(value) is str:
        return "string"
    return "structured"


def _call_match_context(
    call: Mapping[str, Any],
    *,
    expressions: Mapping[str, Mapping[str, Any]],
    operation_consumers: Sequence[Mapping[str, Any]],
    control_consumers: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Project signature, argument roles and result-use without semantic IDs."""

    def expression_signature(expression_id: str) -> dict[str, Any]:
        expression = expressions.get(expression_id)
        if expression is None:
            raise ValueError(f"call signature references unknown {expression_id}")
        closure = _expression_closure((expression_id,), expressions)
        return {
            "dtype": expression.get("dtype"),
            "expression_class": expression.get("expression_class"),
            "root_kind": expression.get("root_kind"),
            "literal_kind": _literal_kind(expression.get("literal")),
            "contains_access": any(
                type(expressions[item].get("access_leaf_id")) is str for item in closure
            ),
        }

    argument_expr_ids = tuple(str(item) for item in call.get("argument_expr_ids", ()))
    result_expr_ids = tuple(str(item) for item in call.get("result_expr_ids", ()))
    return {
        "schema_version": "tilelang-call-match-context/v1",
        "argument_expressions": [
            expression_signature(item) for item in argument_expr_ids
        ],
        "argument_fact_roles": [
            str(item).split(":", 1)[0] for item in call.get("argument_fact_ids", ())
        ],
        "result_expressions": [expression_signature(item) for item in result_expr_ids],
        "result_use": {
            "operation_kinds": sorted(
                str(item.get("kind")) for item in operation_consumers
            ),
            "control_kinds": sorted(
                str(item.get("kind")) for item in control_consumers
            ),
            "unused": not operation_consumers and not control_consumers,
        },
    }


def _project_semantic_record(
    raw: Mapping[str, Any], compiled: CompiledKernelKey
) -> dict[str, Any]:
    semantic = raw.get("semantic")
    if not isinstance(semantic, Mapping):
        raise TypeError("Stage-B raw record has no semantic tree")
    expressions = {
        str(item["id"]): item
        for item in semantic.get("expressions", ())
        if isinstance(item, Mapping) and type(item.get("id")) is str
    }
    accesses = {
        str(item["id"]): item
        for item in semantic.get("accesses", ())
        if isinstance(item, Mapping) and type(item.get("id")) is str
    }
    operations = {
        str(item["id"]): item
        for item in semantic.get("operations", ())
        if isinstance(item, Mapping) and type(item.get("id")) is str
    }
    controls = tuple(
        item for item in semantic.get("controls", ()) if isinstance(item, Mapping)
    )
    regions = {
        str(item["id"]): item
        for item in semantic.get("regions", ())
        if isinstance(item, Mapping) and type(item.get("id")) is str
    }
    direct_owner = {
        str(item["call_occurrence_id"]): item
        for item in operations.values()
        if type(item.get("call_occurrence_id")) is str
    }
    source_region_intervals = _source_region_intervals(regions)
    operation_closures = {
        operation_id: _expression_closure(
            _operation_roots(operation, accesses), expressions
        )
        for operation_id, operation in operations.items()
    }
    control_closures = {
        str(control["id"]): _expression_closure(
            tuple(
                value
                for field in ("condition_expr_id", "token_expr_ids")
                for value in (
                    control.get(field, ())
                    if field == "token_expr_ids"
                    else (control.get(field),)
                )
                if type(value) is str
            ),
            expressions,
        )
        for control in controls
        if type(control.get("id")) is str
    }
    controls_by_id = {
        str(item["id"]): item for item in controls if type(item.get("id")) is str
    }
    projected_calls = []
    for call in semantic.get("calls", ()):
        if not isinstance(call, Mapping):
            raise TypeError("semantic call is not an object")
        call_id = str(call["id"])
        result_ids = set(call.get("result_expr_ids", ()))
        owner = direct_owner.get(call_id)
        owner_kind = "operation"
        shared_owner_region_id: str | None = None
        consumer_operation_ids: tuple[str, ...] = ()
        operation_matches: list[Mapping[str, Any]] = []
        control_matches: list[Mapping[str, Any]] = []
        if owner is not None:
            consumer_operation_ids = (str(owner["id"]),)
            operation_matches = [owner]
        if owner is None:
            operation_matches = [
                operations[operation_id]
                for operation_id, closure in operation_closures.items()
                if result_ids & closure
            ]
            if len(operation_matches) > 1:
                shared_owner_region_id = _lowest_common_region(
                    tuple(str(item["region_id"]) for item in operation_matches),
                    regions,
                )
                owner_kind = "call_local"
            elif operation_matches:
                owner = operation_matches[0]
            consumer_operation_ids = tuple(
                sorted(str(item["id"]) for item in operation_matches)
            )
            if not operation_matches:
                control_matches = [
                    controls_by_id[control_id]
                    for control_id, closure in control_closures.items()
                    if result_ids & closure
                ]
                if len(control_matches) > 1:
                    shared_owner_region_id = _lowest_common_region(
                        tuple(str(item["region_id"]) for item in control_matches),
                        regions,
                    )
                    owner_kind = "call_local"
                elif control_matches:
                    owner = control_matches[0]
                    owner_kind = "control"
        if shared_owner_region_id is not None:
            owner_fact_id = call_id
            owner_region_id = shared_owner_region_id
            operation_id = None
        elif owner is None:
            owner_kind = "call_local"
            owner_fact_id = call_id
            owner_region_id = _call_source_region(call, source_region_intervals)
            operation_id = None
        else:
            owner_fact_id = str(owner["id"])
            owner_region_id = str(owner["region_id"])
            operation_id = owner_fact_id if owner_kind == "operation" else None
        ancestry = _region_ancestry(owner_region_id, regions)
        argument_access_ids = []
        for expression_id in call.get("argument_expr_ids", ()):
            closure = _expression_closure((str(expression_id),), expressions)
            argument_access_ids.append(
                sorted(
                    {
                        str(expressions[item]["access_leaf_id"])
                        for item in closure
                        if type(expressions[item].get("access_leaf_id")) is str
                    }
                )
            )
        projected_calls.append(
            {
                "call_payload": canonical_call_identity_payload(call),
                "match_context": _call_match_context(
                    call,
                    expressions=expressions,
                    operation_consumers=operation_matches,
                    control_consumers=control_matches,
                ),
                "argument_access_ids": argument_access_ids,
                "owner_fact_id": owner_fact_id,
                "owner_kind": owner_kind,
                "operation_id": operation_id,
                "consumer_operation_ids": list(consumer_operation_ids),
                "owner_region_id": owner_region_id,
                "ancestor_region_ids": list(ancestry),
                "guard_path": list(_guard_path(ancestry, controls)),
            }
        )
    structural_projection = raw.get("structural_projection")
    if not isinstance(structural_projection, Mapping):
        raise TypeError("Stage-B raw record has no structural projection")
    projected_regions = {
        str(item["region_id"]): item
        for item in structural_projection.get("regions", ())
        if isinstance(item, Mapping) and type(item.get("region_id")) is str
    }
    projected_phases = {
        str(item["phase_id"]): item
        for item in structural_projection.get("phases", ())
        if isinstance(item, Mapping) and type(item.get("phase_id")) is str
    }

    def region_operation_ids(region_id: str) -> tuple[str, ...]:
        operations_in_region: set[str] = set()
        seen: set[str] = set()
        stack = [region_id]
        while stack:
            current = stack.pop()
            if current in seen:
                continue
            region = projected_regions.get(current)
            if region is None:
                raise ValueError(
                    f"structural projection references unknown region {current}"
                )
            seen.add(current)
            for child_id in region.get("child_ids", ()):
                if child_id in projected_regions:
                    stack.append(str(child_id))
                elif child_id in projected_phases:
                    operations_in_region.update(
                        str(item)
                        for item in projected_phases[str(child_id)].get(
                            "operation_ids", ()
                        )
                    )
                else:
                    raise ValueError(
                        "structural projection region references unknown child "
                        f"{child_id}"
                    )
        return tuple(sorted(operations_in_region))

    schedule_region_operation_ids = {}
    schedule_region_semantic_region_ids = {}
    for region_id in sorted(projected_regions):
        schedule_region_operation_ids[region_id] = list(region_operation_ids(region_id))
        semantic_region_ids: set[str] = set()
        seen: set[str] = set()
        stack = [region_id]
        while stack:
            current = stack.pop()
            if current in seen:
                continue
            region = projected_regions.get(current)
            if region is None:
                raise ValueError(
                    f"structural projection references unknown region {current}"
                )
            seen.add(current)
            semantic_region_ids.update(
                str(item) for item in region.get("source_region_ids", ())
            )
            stack.extend(
                str(child_id)
                for child_id in region.get("child_ids", ())
                if child_id in projected_regions
            )
        foreign_regions = semantic_region_ids - set(regions)
        if foreign_regions:
            raise ValueError(
                "structural projection references unknown semantic regions: "
                f"{sorted(foreign_regions)}"
            )
        schedule_region_semantic_region_ids[region_id] = sorted(semantic_region_ids)
    return {
        "kernel_class": raw.get("kernel_class"),
        "compiled_kernel_digest": compiled.digest,
        "primfunc_digest": raw.get("primfunc_digest"),
        "primfunc_symbol": raw.get("primfunc_symbol"),
        "root_region_id": semantic.get("root_region_id"),
        "coverage_state": semantic.get("coverage_state"),
        "schedule_region_operation_ids": schedule_region_operation_ids,
        "schedule_region_semantic_region_ids": schedule_region_semantic_region_ids,
        "calls": sorted(projected_calls, key=lambda item: item["call_payload"]["id"]),
        "accesses": sorted(
            (_canonical_access_payload(item) for item in accesses.values()),
            key=lambda item: item["id"],
        ),
    }


def stageb_capture_contract_projection(
    capture: Mapping[str, Any],
    *,
    compiled_by_class: Mapping[str, CompiledKernelKey],
    expected_stage0_payload_digest: str,
    expected_stagef_payload_digest: str,
) -> dict[str, Any]:
    if capture.get("schema_version") != STAGEB_CAPTURE_SCHEMA_VERSION:
        raise ValueError("Stage-B raw capture uses a foreign schema")
    records = capture.get("records")
    if (
        capture.get("python_hash_seed") != "0"
        or capture.get("pytest_exitstatus") != 0
        or capture.get("record_count") != len(compiled_by_class)
        or capture.get("expected_record_count") != len(compiled_by_class)
        or not isinstance(records, list)
        or len(records) != len(compiled_by_class)
    ):
        raise ValueError("Stage-B raw capture envelope is invalid")
    classes = [
        item.get("kernel_class") for item in records if isinstance(item, Mapping)
    ]
    if classes != sorted(classes) or set(classes) != set(compiled_by_class):
        raise ValueError("Stage-B raw capture class inventory is not canonical")
    projected = []
    for raw in records:
        assert isinstance(raw, Mapping)
        kernel_class = str(raw["kernel_class"])
        compiled = compiled_by_class[kernel_class]
        if (
            raw.get("source_stage0_payload_digest")
            != expected_stage0_payload_digest
            or raw.get("source_stagef_payload_digest")
            != expected_stagef_payload_digest
            or
            raw.get("expected_compiled_kernel_digest") != compiled.digest
            or raw.get("primfunc_digest") != compiled.primfunc_digest
            or raw.get("primfunc_symbol") != compiled.primfunc_symbol
        ):
            raise ValueError(
                "Stage-B raw capture changed its upstream universe or compiled kernel"
            )
        projected.append(_project_semantic_record(raw, compiled))
    return {
        "schema_version": STAGEB_CAPTURE_PROJECTION_SCHEMA_VERSION,
        "python_hash_seed": "0",
        "source_stage0_payload_digest": expected_stage0_payload_digest,
        "source_stagef_payload_digest": expected_stagef_payload_digest,
        "record_count": len(projected),
        "records": projected,
    }


def _compiled_by_class(
    stage0: Stage0Baseline, stagef: StageFUniverseDelta
) -> dict[str, CompiledKernelKey]:
    result = {
        item.compiled.entry_attempt.kernel_class: item.compiled
        for item in stage0.entries
        if item.compiled is not None
    }
    for repair in stagef.repairs:
        result[repair.compiled.entry_attempt.kernel_class] = repair.compiled
    return result


def _request_inventory(
    stage0: Stage0Baseline, stagef: StageFUniverseDelta
) -> tuple[LoweringRequestKey, ...]:
    by_digest = {item.digest: item for item in stage0.requests}
    for repair in stagef.repairs:
        by_digest[repair.product_request.digest] = repair.product_request
    return tuple(by_digest[key] for key in sorted(by_digest))


def _launch_dispositions(
    stage0: Stage0Baseline, stagef: StageFUniverseDelta
) -> dict[str, LaunchDisposition]:
    result = {item.kernel.digest: item.disposition for item in stage0.launches}
    for item in stagef.added_launches:
        result[item.kernel.digest] = item.disposition
    return result


def _canonical_json(value: Mapping[str, Any]) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def build_stageb_closure(
    *,
    stage0: Stage0Baseline,
    stage0_payload_digest: str,
    stagef: StageFUniverseDelta,
    stagef_payload_digest: str,
    primary_capture: Mapping[str, Any],
    repeat_capture: Mapping[str, Any],
    producer_source_digests: tuple[tuple[str, str], ...],
) -> StageBClosure:
    compiled_by_class = _compiled_by_class(stage0, stagef)
    primary = stageb_capture_contract_projection(
        primary_capture,
        compiled_by_class=compiled_by_class,
        expected_stage0_payload_digest=stage0_payload_digest,
        expected_stagef_payload_digest=stagef_payload_digest,
    )
    repeat = stageb_capture_contract_projection(
        repeat_capture,
        compiled_by_class=compiled_by_class,
        expected_stage0_payload_digest=stage0_payload_digest,
        expected_stagef_payload_digest=stagef_payload_digest,
    )
    if primary != repeat:
        raise ValueError("Stage-B semantic relation projection is not repeatable")
    return _build_stageb_from_projection(
        stage0=stage0,
        stage0_payload_digest=stage0_payload_digest,
        stagef=stagef,
        stagef_payload_digest=stagef_payload_digest,
        projection=primary,
        producer_source_digests=producer_source_digests,
    )


def _build_stageb_from_projection(
    *,
    stage0: Stage0Baseline,
    stage0_payload_digest: str,
    stagef: StageFUniverseDelta,
    stagef_payload_digest: str,
    projection: Mapping[str, Any],
    producer_source_digests: tuple[tuple[str, str], ...],
) -> StageBClosure:
    if stage0_payload_digest != content_digest(stage0.to_payload()):
        raise ValueError("Stage-B source Stage-0 payload digest is not authoritative")
    if stagef_payload_digest != content_digest(stagef.to_payload()):
        raise ValueError("Stage-B source Stage-F payload digest is not authoritative")
    if (
        projection.get("source_stage0_payload_digest") != stage0_payload_digest
        or projection.get("source_stagef_payload_digest") != stagef_payload_digest
    ):
        raise ValueError("Stage-B projection is bound to another upstream universe")
    compiled_by_class = _compiled_by_class(stage0, stagef)
    call_records: list[CallClosureRecord] = []
    source_call_keys: set[str] = set()
    latest_call_keys: set[str] = set()
    retained_call_keys: set[str] = set()
    superseded_calls: list[tuple[str, str]] = []
    calls_by_kernel: dict[str, list[CallClosureRecord]] = {}
    schedule_regions_by_kernel: dict[str, dict[str, tuple[str, ...]]] = {}
    schedule_semantic_regions_by_kernel: dict[str, dict[str, tuple[str, ...]]] = {}
    consumer_operations_by_guarded_digest: dict[str, tuple[str, ...]] = {}
    source_key_by_call: dict[tuple[str, str], str] = {}
    call_record_by_source_key: dict[str, CallClosureRecord] = {}
    raw_access_payloads: dict[str, tuple[CompiledKernelKey, dict[str, Any]]] = {}
    projected_records = projection.get("records")
    if not isinstance(projected_records, list):
        raise TypeError("Stage-B projection has no record list")
    projected_classes = [
        item.get("kernel_class")
        for item in projected_records
        if isinstance(item, Mapping)
    ]
    if (
        len(projected_classes) != len(compiled_by_class)
        or projected_classes != sorted(projected_classes)
        or set(projected_classes) != set(compiled_by_class)
    ):
        raise ValueError("Stage-B projection does not cover canonical compiled kernels")
    for projected in projected_records:
        if not isinstance(projected, Mapping):
            raise TypeError("Stage-B projected record is not an object")
        kernel_class = str(projected["kernel_class"])
        compiled = compiled_by_class[kernel_class]
        if (
            projected.get("compiled_kernel_digest") != compiled.digest
            or projected.get("primfunc_digest") != compiled.primfunc_digest
            or projected.get("primfunc_symbol") != compiled.primfunc_symbol
        ):
            raise ValueError("Stage-B projection changed its compiled kernel identity")
        schedule_regions_by_kernel[compiled.digest] = {
            str(key): tuple(value)
            for key, value in projected.get("schedule_region_operation_ids", {}).items()
        }
        schedule_semantic_regions_by_kernel[compiled.digest] = {
            str(key): tuple(value)
            for key, value in projected.get(
                "schedule_region_semantic_region_ids", {}
            ).items()
        }
        for access in projected.get("accesses", ()):
            if not isinstance(access, Mapping):
                raise TypeError("Stage-B projected access is not an object")
            payload = dict(access)
            key = compiled_semantic_occurrence_key(compiled, "access", payload)
            if key in raw_access_payloads:
                raise ValueError("Stage-B repeats a semantic access occurrence")
            raw_access_payloads[key] = (compiled, payload)
        for call_row in projected.get("calls", ()):
            if not isinstance(call_row, Mapping):
                raise TypeError("Stage-B projected call is not an object")
            source_payload = dict(call_row["call_payload"])
            source_key = compiled_semantic_occurrence_key(
                compiled, "call", source_payload
            )
            resolution = DEFAULT_CALL_SEMANTIC_REGISTRY.resolve(
                source_payload,
                match_context=call_row["match_context"],
                source_occurrence_digest=source_key,
            )
            if resolution is None:
                raise ValueError(
                    f"Stage-B call remains opaque: {source_payload['operator_identity']}"
                )
            normalized_payload = dict(resolution.normalized_call_payload)
            normalized_key = compiled_semantic_occurrence_key(
                compiled, "call", normalized_payload
            )
            guards = tuple(
                CallGuardStep(
                    control_fact_id=str(item["control_fact_id"]),
                    arm_region_id=str(item["arm_region_id"]),
                    predicate_outcome=str(item["predicate_outcome"]),
                )
                for item in call_row.get("guard_path", ())
            )
            alternative = CallAlternativeKey(
                kernel=compiled,
                owner_fact_id=str(call_row["owner_fact_id"]),
                owner_kind=str(call_row["owner_kind"]),
                guard_path=guards,
            )
            guarded = GuardedCallOccurrenceKey(
                kernel=compiled,
                semantic_call_id=str(source_payload["id"]),
                alternative_key=alternative,
            )
            evidence = content_digest(
                {
                    "schema_version": "stageb-call-resolution-evidence/v1",
                    "guarded_key_digest": guarded.digest,
                    "source_occurrence_digest": source_key,
                    "normalized_occurrence_digest": normalized_key,
                    "descriptor_digest": resolution.descriptor_digest,
                    "match_context_digest": resolution.match_context_digest,
                    "owner_region_id": call_row["owner_region_id"],
                    "ancestor_region_ids": call_row["ancestor_region_ids"],
                    "argument_access_ids": call_row["argument_access_ids"],
                    "consumer_operation_ids": call_row["consumer_operation_ids"],
                }
            )
            record = CallClosureRecord(
                guarded_key=guarded,
                source_occurrence_digest=source_key,
                normalized_occurrence_digest=normalized_key,
                source_call_payload=_canonical_json(source_payload),
                normalized_call_payload=_canonical_json(normalized_payload),
                resolution=resolution,
                disposition=(
                    CallDeltaDisposition.RETAINED
                    if source_key == normalized_key
                    else CallDeltaDisposition.SUPERSEDED
                ),
                owner_region_id=str(call_row["owner_region_id"]),
                ancestor_region_ids=tuple(call_row["ancestor_region_ids"]),
                evidence_digest=evidence,
            )
            call_records.append(record)
            calls_by_kernel.setdefault(compiled.digest, []).append(record)
            consumer_operations_by_guarded_digest[guarded.digest] = tuple(
                call_row["consumer_operation_ids"]
            )
            source_key_by_call[(compiled.digest, str(source_payload["id"]))] = (
                source_key
            )
            call_record_by_source_key[source_key] = record
            source_call_keys.add(source_key)
            latest_call_keys.add(normalized_key)
            if source_key == normalized_key:
                retained_call_keys.add(source_key)
            else:
                superseded_calls.append((source_key, normalized_key))
    if source_call_keys != set(stagef.latest_observed_call_occurrence_keys):
        raise ValueError(
            "Stage-B capture does not equal the Stage-F latest call universe"
        )
    source_access_keys = set(raw_access_payloads)
    if source_access_keys != set(stagef.latest_semantic_access_occurrence_keys):
        raise ValueError(
            "Stage-B capture does not equal the Stage-F latest access universe"
        )

    derived_accesses: list[DerivedAccessRecord] = []
    superseded_accesses: list[tuple[str, str]] = []
    access_by_local: dict[tuple[str, str], tuple[str, dict[str, Any]]] = {
        (compiled.digest, str(payload["id"])): (key, payload)
        for key, (compiled, payload) in raw_access_payloads.items()
    }
    for projected in projected_records:
        assert isinstance(projected, Mapping)
        compiled = compiled_by_class[str(projected["kernel_class"])]
        for call_row in projected.get("calls", ()):
            assert isinstance(call_row, Mapping)
            call_id = str(call_row["call_payload"]["id"])
            source_key = source_key_by_call[(compiled.digest, call_id)]
            call_record = call_record_by_source_key[source_key]
            if (
                call_record.resolution.semantic_disposition
                is not CallSemanticDisposition.ATOMIC
            ):
                continue
            argument_accesses = call_row.get("argument_access_ids", ())
            if not argument_accesses or len(argument_accesses[0]) != 1:
                raise ValueError("atomic call does not identify one address access")
            local_access_id = str(argument_accesses[0][0])
            source_access_key, source_access = access_by_local[
                (compiled.digest, local_access_id)
            ]
            normalized_access = dict(source_access)
            normalized_access.update(
                {
                    "id": f"{local_access_id}:atomic:{call_record.guarded_key.semantic_call_id}",
                    "occurrence_ids": list(
                        _json_object(call_record.source_call_payload, "source call")[
                            "occurrence_ids"
                        ]
                    ),
                    "access_kind": "atomic",
                }
            )
            normalized_access_key = compiled_semantic_occurrence_key(
                compiled, "access", normalized_access
            )
            evidence = content_digest(
                {
                    "schema_version": "stageb-derived-atomic-access/v1",
                    "source_access_occurrence_digest": source_access_key,
                    "normalized_access_occurrence_digest": normalized_access_key,
                    "source_call_occurrence_digest": source_key,
                    "operation_id": call_record.guarded_key.alternative_key.owner_fact_id,
                }
            )
            derived_accesses.append(
                DerivedAccessRecord(
                    kernel=compiled,
                    source_access_occurrence_digest=source_access_key,
                    normalized_access_occurrence_digest=normalized_access_key,
                    source_access_payload=_canonical_json(source_access),
                    normalized_access_payload=_canonical_json(normalized_access),
                    source_call_occurrence_digest=source_key,
                    operation_id=call_record.guarded_key.alternative_key.owner_fact_id,
                    rule_id="stageb.call.atomic-address-effect.v1",
                    evidence_digest=evidence,
                )
            )
            superseded_accesses.append((source_access_key, normalized_access_key))
    if len({item[0] for item in superseded_accesses}) != len(superseded_accesses):
        raise ValueError("multiple atomic calls supersede one raw access occurrence")
    retained_accesses = source_access_keys - {item[0] for item in superseded_accesses}
    latest_accesses = retained_accesses | {item[1] for item in superseded_accesses}

    launch_by_kernel = _launch_dispositions(stage0, stagef)
    reviewed_extern_ids = DEFAULT_CALL_SEMANTIC_REGISTRY.reviewed_extern_descriptor_ids
    request_records = []
    for request in _request_inventory(stage0, stagef):
        calls = calls_by_kernel.get(request.kernel.digest, [])
        membership_reasons: dict[str, str] = {
            item.guarded_key.digest: "full_native" for item in calls
        }
        if request.request_scope.value == "periodic_dag":
            selected_region = request.subject_selector_key.rsplit(":", 1)[-1]
            selected_operation_ids = set(
                schedule_regions_by_kernel.get(request.kernel.digest, {}).get(
                    selected_region, ()
                )
            )
            selected_semantic_region_ids = set(
                schedule_semantic_regions_by_kernel.get(request.kernel.digest, {}).get(
                    selected_region, ()
                )
            )
            if not selected_operation_ids or not selected_semantic_region_ids:
                raise ValueError(
                    "Stage-B periodic schedule selector has no semantic projection: "
                    f"{selected_region}"
                )
            selected_calls = []
            membership_reasons = {}
            for item in calls:
                guarded_digest = item.guarded_key.digest
                consumers = consumer_operations_by_guarded_digest[guarded_digest]
                if selected_operation_ids.intersection(consumers):
                    selected_calls.append(item)
                    membership_reasons[guarded_digest] = "operation_consumer"
                elif not consumers and selected_semantic_region_ids.intersection(
                    item.ancestor_region_ids
                ):
                    selected_calls.append(item)
                    membership_reasons[guarded_digest] = "standalone_region"
            calls = selected_calls
        if not calls and request.request_scope.value == "periodic_dag":
            raise ValueError(
                "Stage-B request selector produced no call membership: "
                f"{request.kernel.entry_attempt.kernel_class} "
                f"{request.subject_selector_key}"
            )
        if (
            launch_by_kernel[request.kernel.digest]
            is LaunchDisposition.REVIEWED_MULTI_UNSUPPORTED
        ):
            disposition = RequestSemanticDisposition.REVIEWED_MULTI_UNSUPPORTED
        elif any(
            item.resolution.semantic_disposition
            is CallSemanticDisposition.TRUE_EXTERN_UNSUPPORTED
            and item.resolution.descriptor_id in reviewed_extern_ids
            for item in calls
        ):
            disposition = RequestSemanticDisposition.REVIEWED_TRUE_EXTERN_UNSUPPORTED
        else:
            disposition = RequestSemanticDisposition.TARGET_SUPPORTED
        guarded_digests = tuple(sorted(item.guarded_key.digest for item in calls))
        normalized_digests = tuple(
            sorted(item.normalized_occurrence_digest for item in calls)
        )
        evidence = content_digest(
            {
                "schema_version": "stageb-request-call-membership/v1",
                "request_digest": request.digest,
                "disposition": disposition.value,
                "guarded_call_key_digests": guarded_digests,
                "normalized_call_occurrence_digests": normalized_digests,
                "call_membership_reasons": sorted(membership_reasons.items()),
            }
        )
        request_records.append(
            RequestCallSemanticRecord(
                request=request,
                disposition=disposition,
                guarded_call_key_digests=guarded_digests,
                normalized_call_occurrence_digests=normalized_digests,
                call_membership_reasons=tuple(sorted(membership_reasons.items())),
                semantic_complete=True,
                evidence_digest=evidence,
            )
        )
    registry = DEFAULT_CALL_SEMANTIC_REGISTRY.snapshot_payload()
    extern_catalog = DEFAULT_CALL_SEMANTIC_REGISTRY.extern_boundary_catalog_payload()
    projection_payload = _canonical_json(projection)
    registry_payload = _canonical_json(registry)
    return StageBClosure(
        source_stage0_payload_digest=stage0_payload_digest,
        source_stagef_payload_digest=stagef_payload_digest,
        capture_projection_payload=projection_payload,
        capture_projection_digest=content_digest(projection),
        call_registry_payload=registry_payload,
        call_registry_snapshot_digest=str(registry["snapshot_digest"]),
        extern_boundary_catalog_payload=_canonical_json(extern_catalog),
        extern_boundary_catalog_digest=str(extern_catalog["catalog_digest"]),
        relation_projector_id=STAGEB_RELATION_PROJECTOR_ID,
        relation_projector_version=STAGEB_RELATION_PROJECTOR_VERSION,
        normalization_projector_id=STAGEB_NORMALIZATION_PROJECTOR_ID,
        normalization_projector_version=STAGEB_NORMALIZATION_PROJECTOR_VERSION,
        producer_source_digests=producer_source_digests,
        source_call_occurrence_keys=tuple(sorted(source_call_keys)),
        latest_call_occurrence_keys=tuple(sorted(latest_call_keys)),
        retained_call_occurrence_keys=tuple(sorted(retained_call_keys)),
        added_call_occurrence_keys=tuple(sorted(latest_call_keys - source_call_keys)),
        superseded_call_occurrences=tuple(sorted(superseded_calls)),
        source_access_occurrence_keys=tuple(sorted(source_access_keys)),
        latest_access_occurrence_keys=tuple(sorted(latest_accesses)),
        retained_access_occurrence_keys=tuple(sorted(retained_accesses)),
        superseded_access_occurrences=tuple(sorted(superseded_accesses)),
        call_records=tuple(
            sorted(call_records, key=lambda item: item.source_occurrence_digest)
        ),
        derived_access_records=tuple(
            sorted(
                derived_accesses,
                key=lambda item: item.source_access_occurrence_digest,
            )
        ),
        request_records=tuple(
            sorted(request_records, key=lambda item: item.request.digest)
        ),
    )


def stageb_closure_from_payload(
    payload: Mapping[str, Any],
    *,
    stage0: Stage0Baseline,
    stagef: StageFUniverseDelta,
    expected_payload_digest: str,
    expected_capture_projection_digest: str,
    producer_root: Path,
) -> StageBClosure:
    if payload.get("schema_version") != STAGEB_CLOSURE_SCHEMA_VERSION:
        raise ValueError("unsupported Stage-B closure schema")
    if content_digest(payload) != expected_payload_digest:
        raise ValueError("Stage-B payload digest is not the trusted envelope digest")
    producer_rows = tuple(
        tuple(item) for item in payload.get("producer_source_digests", ())
    )
    if {str(item[0]) for item in producer_rows} != set(
        required_stageb_producer_paths(producer_root)
    ):
        raise ValueError("Stage-B producer source closure is incomplete or foreign")
    for relative_path, expected_digest in producer_rows:
        source = producer_root / relative_path
        if not source.is_file() or byte_digest(source.read_bytes()) != expected_digest:
            raise ValueError(
                f"Stage-B producer source digest is stale: {relative_path}"
            )
    projection_text = payload.get("capture_projection_payload")
    if type(projection_text) is not str:
        raise TypeError("Stage-B payload has no capture projection")
    projection = _json_object(projection_text, "capture projection")
    if content_digest(projection) != expected_capture_projection_digest:
        raise ValueError(
            "Stage-B projection digest is not the trusted capture evidence"
        )
    rebuilt = _build_stageb_from_projection(
        stage0=stage0,
        stage0_payload_digest=str(payload["source_stage0_payload_digest"]),
        stagef=stagef,
        stagef_payload_digest=str(payload["source_stagef_payload_digest"]),
        projection=projection,
        producer_source_digests=producer_rows,
    )
    if rebuilt.to_payload() != dict(payload):
        raise ValueError("Stage-B payload is not the canonical projector output")
    return rebuilt


def _json_object(value: str, label: str) -> dict[str, Any]:
    parsed = json.loads(value)
    if not isinstance(parsed, dict):
        raise TypeError(f"{label} must encode a JSON object")
    return parsed


def _require_text(label: str, value: Any) -> None:
    if type(value) is not str or not value or value.strip() != value:
        raise ValueError(f"{label} must be a normalized non-empty string")


def _require_digest(label: str, value: Any) -> None:
    if (
        type(value) is not str
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{label} must be a lowercase SHA-256 digest")


def _require_unique_text(label: str, values: tuple[str, ...]) -> None:
    if not values or len(values) != len(set(values)):
        raise ValueError(f"{label} must be non-empty and unique")
    for value in values:
        _require_text(label, value)


def _require_unique_digests(
    label: str, values: tuple[str, ...], *, allow_empty: bool
) -> None:
    if (not allow_empty and not values) or len(values) != len(set(values)):
        raise ValueError(f"{label} must be unique")
    for value in values:
        _require_digest(label, value)


def _wire(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Mapping):
        return {str(key): _wire(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_wire(item) for item in value]
    return value


__all__ = [
    "STAGEB_CAPTURE_PROJECTION_SCHEMA_VERSION",
    "STAGEB_CAPTURE_SCHEMA_VERSION",
    "STAGEB_CLOSURE_SCHEMA_VERSION",
    "CallClosureRecord",
    "CallDeltaDisposition",
    "DerivedAccessRecord",
    "RequestCallSemanticRecord",
    "RequestSemanticDisposition",
    "StageBClosure",
    "build_stageb_closure",
    "required_stageb_producer_paths",
    "stageb_capture_contract_projection",
    "stageb_closure_from_payload",
]
