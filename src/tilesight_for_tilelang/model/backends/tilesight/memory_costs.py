"""Bind source-level memory Work to TileSight's official H200 cache model."""

from __future__ import annotations

from tilesight_for_tilelang.contracts.results.source_memory import (MemoryCostStatus, MEMORY_COST_SCHEMA_VERSION, CacheAccessTimingEvidence, MemoryResourceServiceEvidence, PhaseMemoryTimingEvidence, MemoryAccessDisposition)
import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from tilesight_for_tilelang.model.lowering.cache import (
    CacheArchitectureSnapshot,
    CacheModelConfigSnapshot,
    CachePhaseAccessWork,
    CacheProjectionPolicy,
    CacheProjectionRequest,
)
from tilesight_for_tilelang.model.lowering.cache_projection import (
    evaluate_cache_projection,
    project_cache_problem,
)
from tilesight_for_tilelang.contracts.work import AccessProjectionSet
from tilesight_for_tilelang.contracts.source.occurrences import SourceOccurrenceProjection
from tilesight_for_tilelang.model.queries.phases import PhaseFactIndex
from tilesight_for_tilelang.model.graph.access_relations import AccessUseIndex
from tilesight_for_tilelang.model.queries.values import PURE_VALUE_EFFECTS, SemanticValueIndex
from tilesight_for_tilelang.model.analysis import SourceDAG
from tilesight_for_tilelang.model.work.source import (
    SourceWorkProjection,
    project_source_access_footprint,
    project_source_work,
)
from tilesight_for_tilelang.model.backends.tilesight.capabilities import LoadedTileSight, load_official_tilesight











@dataclass(frozen=True)
class TileSightMemoryCostProjection:
    upstream_revision: str
    architecture: str
    cache_status: str
    cache_problem_digest: str | None
    cache_aggregate: tuple[tuple[str, float], ...]
    cache_traffic: tuple[tuple[str, float], ...]
    cache_assumptions: tuple[str, ...]
    cache_diagnostics: tuple[str, ...]
    phases: tuple[PhaseMemoryTimingEvidence, ...]
    _timings: tuple[tuple[str, Any], ...] = field(repr=False, compare=False)
    access_dispositions: tuple[MemoryAccessDisposition, ...] = ()
    observed_demand_evidence: tuple[dict, ...] = ()

    def timing_for(self, phase_id: str) -> Any | None:
        return next(
            (timing for item_id, timing in self._timings if item_id == phase_id),
            None,
        )

    def payload(self) -> dict[str, Any]:
        payload = {
            "schema_version": MEMORY_COST_SCHEMA_VERSION,
            "upstream_revision": self.upstream_revision,
            "architecture": self.architecture,
            "cache_status": self.cache_status,
            "cache_problem_digest": self.cache_problem_digest,
            "cache_aggregate": dict(self.cache_aggregate),
            "cache_traffic": dict(self.cache_traffic),
            "cache_assumptions": self.cache_assumptions,
            "cache_diagnostics": self.cache_diagnostics,
            "phases": [asdict(item) for item in self.phases],
            "access_dispositions": [
                asdict(item) for item in self.access_dispositions
            ],
        }
        if self.observed_demand_evidence:
            payload["observed_demand_evidence"] = self.observed_demand_evidence
            payload["cache_estimate_scope"] = "source prediction retained before observed demand selection; adopted demand is in resources and observed_demand_evidence"
        return payload

    def digest(self) -> str:
        encoded = json.dumps(
            self.payload(),
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()


def _architecture(loaded: LoadedTileSight, arch: Any) -> CacheArchitectureSnapshot:
    return CacheArchitectureSnapshot(
        architecture_id=f"{type(arch).__module__}.{type(arch).__qualname__}",
        source_revision=loaded.revision,
        sm_count=int(arch.sm_count),
        l2_capacity_bytes=int(arch.l2_capacity),
        l1_5_group_size=int(arch.l1_5_group_size),
        l1_5_capacity_per_group_bytes=int(arch.l1_5_capacity_per_group),
        l1_5_associativity=int(arch.l1_5_associativity),
        l1_5_cacheline_bytes=int(arch.l1_5_cacheline_bytes),
        smem_capacity_per_sm_bytes=int(arch.configurable_smem_capacity),
    )


def _model_config() -> CacheModelConfigSnapshot:
    return CacheModelConfigSnapshot(
        model_revision="cache-ir-v2-tile-units",
        backend="tile_reuse_distance",
        distance_unit="tile_allocation",
        reuse_unit_policy="minimum_enabled_allocation",
        l2_associativity=8,
        l2_cacheline_bytes=128,
        field_sources=(
            (
                "l2_associativity",
                "TileSight cache adapters.gemm_cache_problem",
            ),
            (
                "l2_cacheline_bytes",
                "TileSight cache adapters.gemm_cache_problem",
            ),
        ),
    )


def _shared_bytes_by_phase(
    source_work: SourceWorkProjection,
    standalone_accesses: dict[str, tuple[str, AccessProjectionSet]],
) -> dict[str, tuple[float, float]]:
    result: dict[str, tuple[float, float]] = {}
    for phase in source_work.phases:
        read_bytes = 0.0
        write_bytes = 0.0
        for operation in phase.operations:
            access = operation.access
            if access.status != "complete" or access.value is None:
                continue
            for kind, scope, _dtype, byte_count in access.value.access_footprints:
                if scope not in {"shared", "dynamic_shared"}:
                    continue
                if kind in {"read", "read_write", "atomic"}:
                    read_bytes += float(byte_count)
                if kind in {"write", "read_write", "atomic"}:
                    write_bytes += float(byte_count)
        result[phase.phase_id] = (read_bytes, write_bytes)
    for phase_id, projection in standalone_accesses.values():
        read_bytes, write_bytes = result.get(phase_id, (0.0, 0.0))
        for kind, scope, _dtype, byte_count in projection.access_footprints:
            if scope not in {"shared", "dynamic_shared"}:
                continue
            if kind in {"read", "read_write", "atomic"}:
                read_bytes += float(byte_count)
            if kind in {"write", "read_write", "atomic"}:
                write_bytes += float(byte_count)
        result[phase_id] = (read_bytes, write_bytes)
    return result


def _supplemental_access_accounting(semantic, source_work):
    """One execution decision for direct address loads outside Work operands.

    A zero main footprint says nothing about evaluating its address. Header
    loads have their own owners and never inherit a body operation disposition.
    """
    uses = AccessUseIndex(semantic)
    accounting = {x.semantic_operation_id: x for x in source_work.accounting_dispositions}
    explicit = {aid for op in semantic.operations for aid in op.access_ids}
    accesses = {a.id: a for a in semantic.accesses}
    values = SemanticValueIndex(semantic)
    result_calls = {eid: call for call in semantic.calls for eid in call.result_expr_ids}
    result = {}
    for access in semantic.accesses:
        if access.id in explicit:
            continue
        owners = uses.owner_ids(access.id)
        if not owners or any(owner not in accounting for owner in owners):
            continue
        records = [accounting[owner] for owner in owners]
        phases = {record.phase_id for record in records}
        dispositions = {record.disposition for record in records}
        if len(phases) != 1 or len(dispositions) != 1:
            raise ValueError(f"supplemental access {access.id!r} crosses incompatible Work owners")
        disposition = dispositions.pop()
        if disposition == "unused_local_work":
            # Keep service unless the entire supplementary closure is read-only
            # and has no volatile/opaque effects. The operation's own purity was
            # already proved by observable-work analysis.
            extra = {aid for owner in owners for aid in uses.uniquely_owned_access_ids(owner)} - explicit
            pure = all(accesses[aid].access_kind == "read" and not accesses[aid].source.details.get("volatile")
                       for aid in extra)
            pure = pure and not any(call.resolution != "exact" or "opaque" in call.effect_set
                                    for call in semantic.calls)
            pure = pure and not any(a.key in {"volatile", "volatile_scope"} for a in semantic.annotations)
            for aid in extra:
                access_fact = accesses[aid]
                for root in (*access_fact.index_root_ids, access_fact.predicate_expr_id):
                    if root is None:
                        continue
                    for eid in values.value_dependencies(root):
                        expression = values.expressions[eid]
                        call = result_calls.get(eid)
                        if expression.expression_class == "unknown" or (call is not None and
                                (call.resolution != "exact" or set(call.effect_set) - PURE_VALUE_EFFECTS)):
                            pure = False
            if not pure:
                disposition = "work"
        elif disposition != "predicate_disabled":
            disposition = "work"
        result[access.id] = (owners, phases.pop(), disposition)
    return result


def _standalone_access_projections(
    source_dag: SourceDAG,
    source_work: SourceWorkProjection,
    *,
    parameter_bindings: dict[str, object] | None,
    buffer_shape_overrides: dict[str, tuple[int, ...]] | None,
    scalar_buffer_values: dict[str, int] | None,
) -> dict[str, tuple[str, AccessProjectionSet]]:
    """Project access-only actions without inventing compute operations."""

    semantic = source_dag.bundle.semantic
    operation_access_ids = {
        access_id for operation in semantic.operations for access_id in operation.access_ids
    }
    phase_index = PhaseFactIndex.build(source_dag.bundle)
    result: dict[str, tuple[str, AccessProjectionSet]] = {}
    buffers = {item.id: item for item in semantic.buffers}
    supplemental = _supplemental_access_accounting(semantic, source_work)
    for access in semantic.accesses:
        if access.id in operation_access_ids:
            continue
        owner = supplemental.get(access.id)
        if owner is not None and owner[2] in {"predicate_disabled", "unused_local_work"}:
            continue
        phase_ids = phase_index.direct_phase_ids_for_semantic_fact(access.id)
        if len(phase_ids) != 1:
            raise ValueError(
                f"standalone semantic access {access.id!r} requires one direct phase; "
                f"found {phase_ids!r}"
            )
        if owner is not None and owner[1] != phase_ids[0]:
            raise ValueError(f"supplemental access {access.id!r} disagrees with its owner phase")
        scope = buffers[access.buffer_id].scope
        if scope not in {"global", "shared", "dynamic_shared"}:
            continue
        projection = project_source_access_footprint(
            source_dag,
            access_ids=(access.id,),
            domain_ownership=source_work.domain_ownership,
            parameter_bindings=parameter_bindings,
            buffer_shape_overrides=buffer_shape_overrides,
            scalar_buffer_values=scalar_buffer_values,
        )
        if projection is None:
            raise ValueError(
                f"standalone semantic access {access.id!r} has unresolved footprint"
            )
        result[access.id] = (phase_ids[0], projection)
    return result


def _standalone_global_cache_accesses(
    source_dag: SourceDAG,
    standalone_accesses: dict[str, tuple[str, AccessProjectionSet]],
) -> tuple[CacheAccessTimingEvidence, ...]:
    semantic = source_dag.bundle.semantic
    accesses = {item.id: item for item in semantic.accesses}
    buffers = {item.id: item for item in semantic.buffers}
    result = []
    for access_id, (phase_id, projection) in standalone_accesses.items():
        access = accesses[access_id]
        if buffers[access.buffer_id].scope != "global":
            continue
        byte_count = sum(
            float(item[3])
            for item in projection.access_footprints
            if item[1] == "global"
        )
        if byte_count <= 0:
            continue
        result.append(
            CacheAccessTimingEvidence(
                semantic_access_ids=(access_id,),
                phase_id=phase_id,
                mode=access.access_kind,
                transport="source_no_reuse_standalone",
                request_count=1.0,
                payload_bytes_per_request=byte_count,
                l1_5_hit_rate=0.0,
                l2_served_rate=0.0,
                ddr_miss_rate=1.0,
                ddr_bytes_per_phase_occurrence=byte_count,
                l2_bytes_per_phase_occurrence=byte_count,
                l1_5_bytes_per_phase_occurrence=byte_count,
            )
        )
    return tuple(result)


def _streaming_cache_accesses(
    source_dag: SourceDAG,
    source_work: SourceWorkProjection,
) -> tuple[tuple[CacheAccessTimingEvidence, ...], tuple[str, ...]]:
    """Use exact global footprints as a no-reuse hierarchy flow."""

    semantic_operations = {
        item.id: item for item in source_dag.bundle.semantic.operations
    }
    accesses: list[CacheAccessTimingEvidence] = []
    unresolved: list[str] = []
    for phase in source_work.phases:
        global_bytes = 0.0
        access_ids: list[str] = []
        for operation in phase.operations:
            projected = operation.access
            if projected.status != "complete" or projected.value is None:
                unresolved.append(phase.phase_id)
                continue
            for kind, scope, _dtype, byte_count in projected.value.access_footprints:
                if scope == "global" and kind in {
                    "read",
                    "write",
                    "read_write",
                    "atomic",
                }:
                    global_bytes += float(byte_count)
            semantic = semantic_operations.get(operation.operation_id)
            if semantic is not None:
                semantic_accesses = {
                    item.id: item for item in source_dag.bundle.semantic.accesses
                }
                semantic_buffers = {
                    item.id: item for item in source_dag.bundle.semantic.buffers
                }
                access_ids.extend(
                    access_id
                    for access_id in semantic.access_ids
                    if semantic_buffers[
                        semantic_accesses[access_id].buffer_id
                    ].scope
                    == "global"
                )
        if global_bytes <= 0.0:
            continue
        accesses.append(
            CacheAccessTimingEvidence(
                semantic_access_ids=tuple(dict.fromkeys(access_ids)),
                phase_id=phase.phase_id,
                mode="read_write",
                transport="source_no_reuse_streaming",
                request_count=1.0,
                payload_bytes_per_request=global_bytes,
                l1_5_hit_rate=0.0,
                l2_served_rate=0.0,
                ddr_miss_rate=1.0,
                ddr_bytes_per_phase_occurrence=global_bytes,
                l2_bytes_per_phase_occurrence=global_bytes,
                l1_5_bytes_per_phase_occurrence=global_bytes,
            )
        )
    return tuple(accesses), tuple(dict.fromkeys(unresolved))


def _access_dispositions(
    source_dag: SourceDAG,
    source_work: SourceWorkProjection,
    cache_accesses: tuple[CacheAccessTimingEvidence, ...],
    standalone_accesses: dict[str, tuple[str, AccessProjectionSet]],
) -> tuple[MemoryAccessDisposition, ...]:
    semantic = source_dag.bundle.semantic
    buffers = {item.id: item for item in semantic.buffers}
    accounting = {
        item.semantic_operation_id: item
        for item in source_work.accounting_dispositions
    }
    access_owners: dict[str, list[str]] = {}
    supplemental = _supplemental_access_accounting(semantic, source_work)
    for operation in semantic.operations:
        for access_id in operation.access_ids:
            access_owners.setdefault(access_id, []).append(operation.id)
    cache_owners: dict[str, tuple[str, str]] = {}
    for item in cache_accesses:
        for access_id in item.semantic_access_ids:
            previous = cache_owners.get(access_id)
            current = (item.phase_id, item.transport)
            if previous is not None and previous != current:
                raise ValueError(
                    f"semantic access {access_id!r} has multiple cache owners"
                )
            cache_owners[access_id] = current

    result = []
    zero_valid = {
        item.access_id
        for operation in source_work.interpreted_operations
        if operation.access.value is not None
        for item in operation.access.value.valid_regions
        if item.status == "exact" and item.used_bytes == 0
    }
    zero_valid.update(access_id for access_id, (_, projection) in standalone_accesses.items()
                      if projection.access_footprints and all(item[3] == 0 for item in projection.access_footprints))
    for access in semantic.accesses:
        owners = tuple(dict.fromkeys(access_owners.get(access.id, ())))
        if owners:
            phase_ids = {accounting[item].phase_id for item in owners}
            dispositions = {accounting[item].disposition for item in owners}
            if len(phase_ids) != 1 or len(dispositions) != 1:
                raise ValueError(
                    f"semantic access {access.id!r} crosses incompatible Work owners"
                )
            phase_id = phase_ids.pop()
            work_disposition = dispositions.pop()
        elif access.id in supplemental:
            owners, phase_id, work_disposition = supplemental[access.id]
        else:
            direct_phase_ids = PhaseFactIndex.build(
                source_dag.bundle
            ).direct_phase_ids_for_semantic_fact(access.id)
            if len(direct_phase_ids) != 1:
                raise ValueError(
                    f"standalone semantic access {access.id!r} requires one direct phase"
                )
            phase_id = direct_phase_ids[0]
            work_disposition = "work"
        scope = buffers[access.buffer_id].scope
        timing_owner = None
        if work_disposition == "predicate_disabled":
            disposition = "predicate_disabled"
        elif work_disposition == "unused_local_work":
            disposition = "unused_local_work"
        elif work_disposition == "structural_zero":
            disposition = "structural_zero"
        elif scope == "global" and access.id in zero_valid:
            disposition = "zero_valid_region"
        elif scope == "global":
            cache_owner = cache_owners.get(access.id)
            if cache_owner is None or cache_owner[0] != phase_id:
                raise ValueError(
                    f"global semantic access {access.id!r} has no cache timing owner"
                )
            disposition = "cache_modeled"
            timing_owner = cache_owner[1]
        elif scope in {"shared", "dynamic_shared"}:
            if not owners and access.id not in standalone_accesses:
                raise ValueError(
                    f"standalone shared access {access.id!r} has no timing projection"
                )
            disposition = "shared_modeled"
            timing_owner = (
                "tilesight.fused_op_pipeline_wave.overlap_analysis.make_op_group"
            )
        elif scope in {
            "local",
            "fragment",
            "register",
            "tensor_memory",
            "constant",
            "barrier",
            "scalar_state",
        }:
            disposition = "local_no_service"
        else:
            raise ValueError(
                f"semantic access {access.id!r} has unsupported scope {scope!r}"
            )
        result.append(
            MemoryAccessDisposition(
                access.id,
                owners,
                phase_id,
                scope,
                disposition,
                timing_owner,
                (access.id, *owners, phase_id),
            )
        )
    if len(result) != len({item.semantic_access_id for item in result}):
        raise ValueError("memory access accounting contains duplicate access facts")
    return tuple(result)


def _cache_access_evidence(projection: Any, hierarchy: Any) -> tuple[CacheAccessTimingEvidence, ...]:
    by_name = {item.cache_access_name: item for item in projection.bindings}
    result = []
    for access in hierarchy.per_access:
        binding = by_name[access.cache_access_name]
        requests = access.request_count
        if requests <= 0:
            raise ValueError("TileSight cache access has no represented requests")
        result.append(
            CacheAccessTimingEvidence(
                semantic_access_ids=access.semantic_access_ids,
                phase_id=access.phase_id,
                mode=by_name[access.cache_access_name].mode,
                transport=binding.transport,
                request_count=requests,
                payload_bytes_per_request=binding.payload_bytes_per_request,
                l1_5_hit_rate=access.l1_5_hit_rate,
                l2_served_rate=access.l2_served_rate,
                ddr_miss_rate=access.ddr_miss_rate,
                ddr_bytes_per_phase_occurrence=(
                    access.ddr_read_bytes + access.ddr_write_bytes
                )
                / requests,
                l2_bytes_per_phase_occurrence=access.l2_request_bytes / requests,
                l1_5_bytes_per_phase_occurrence=(
                    access.l1_5_request_bytes / requests
                ),
                read_region_proof=binding.read_region_proof,
            )
        )
    return tuple(result)


def _phase_memory_timing(
    *,
    phase_id: str,
    operation_ids: tuple[str, ...],
    cache_accesses: tuple[CacheAccessTimingEvidence, ...],
    shared_bytes: tuple[float, float],
    loaded: LoadedTileSight,
    arch: Any,
    assumptions: tuple[str, ...],
    demand_deltas: dict | None = None,
) -> tuple[PhaseMemoryTimingEvidence, Any | None]:
    phase_cache = tuple(item for item in cache_accesses if item.phase_id == phase_id)
    read_bytes, write_bytes = shared_bytes
    amounts = {
        "ddr": sum(item.ddr_bytes_per_phase_occurrence for item in phase_cache),
        "l2": sum(item.l2_bytes_per_phase_occurrence for item in phase_cache),
        "l1_5": sum(item.l1_5_bytes_per_phase_occurrence for item in phase_cache),
        "smem": read_bytes + write_bytes,
    }
    for resource in ("ddr", "l2"):
        amounts[resource] += (demand_deltas or {}).get((phase_id, resource), 0.0)
        if amounts[resource] < -1e-6:
            raise ValueError("observed demand selection produced negative bytes")
        amounts[resource] = max(0.0, amounts[resource])
    access_ids = tuple(
        dict.fromkeys(
            access_id for item in phase_cache for access_id in item.semantic_access_ids
        )
    )
    if not any(amounts.values()):
        return (
            PhaseMemoryTimingEvidence(
                phase_id,
                operation_ids,
                access_ids,
                "not_applicable",
                reason="phase has no global-cache or shared-memory service",
            ),
            None,
        )
    overlap = loaded.modules["tilesight.fused_op_pipeline_wave.overlap_analysis"]
    group = overlap.make_op_group(
        phase_id.replace(":", "."),
        arch,
        ddr_io=amounts["ddr"],
        l2_io=amounts["l2"],
        l1_5_io=amounts["l1_5"],
        smem_io=amounts["smem"],
    )
    resource_fields = (
        ("ddr", "ddr_time"),
        ("l2", "l2_time"),
        ("l1_5", "l1_5_time"),
        ("smem", "smem_time"),
    )
    resources = tuple(
        MemoryResourceServiceEvidence(
            resource,
            amounts[resource],
            float(getattr(group.usage, field_name)),
        )
        for resource, field_name in resource_fields
        if amounts[resource] > 0
    )
    ir_module = loaded.modules["tilesight.tilesight_new_api.ir"]
    timing = ir_module.Timing(
        float(group.latency),
        tuple(
            ir_module.ResourceTiming(item.resource, item.service_time_s, item.offset_s)
            for item in resources
        ),
    )
    if not math.isclose(
        timing.latency,
        max(item.service_time for item in timing.resources),
        rel_tol=1e-12,
        abs_tol=1e-18,
    ):
        raise RuntimeError("TileSight memory OpGroup and Timing completion disagree")
    return (
        PhaseMemoryTimingEvidence(
            phase_id=phase_id,
            semantic_operation_ids=operation_ids,
            semantic_access_ids=access_ids,
            status="complete",
            cache_accesses=phase_cache,
            shared_read_bytes=read_bytes,
            shared_write_bytes=write_bytes,
            resources=resources,
            latency_s=timing.latency,
            timing_scope="bandwidth_only",
            completion_semantics="full_resource_overlap_max",
            official_callable=(
                "tilesight.fused_op_pipeline_wave.overlap_analysis.make_op_group"
            ),
            assumptions=assumptions,
        ),
        timing,
    )


def _phase_access_work(source_dag: SourceDAG, source_work: SourceWorkProjection):
    """Carry the actual Work bytes into cache projection without recounting axes."""
    operations = {item.id: item for item in source_dag.bundle.semantic.operations}
    accesses = {item.id: item for item in source_dag.bundle.semantic.accesses}
    buffers = {item.id: item for item in source_dag.bundle.semantic.buffers}
    interpreted = {item.operation_id: item for item in source_work.interpreted_operations}
    active = {item for phase in source_work.phases for item in phase.operation_ids}
    result = []
    for disposition in source_work.accounting_dispositions:
        operation = operations[disposition.semantic_operation_id]
        access = interpreted[operation.id].access
        records = None
        if access.status == "complete" and access.value is not None:
            records = access.value.access_footprints
            if len(records) != len(operation.access_ids):
                raise ValueError("Work access records must preserve semantic access order")
        for offset, access_id in enumerate(operation.access_ids):
            if records is not None:
                semantic_access = accesses[access_id]
                buffer = buffers[semantic_access.buffer_id]
                if records[offset][:3] != (semantic_access.access_kind, buffer.scope, buffer.dtype):
                    raise ValueError("Work access order/type disagrees with semantic facts")
            byte_count = (
                0 if operation.id not in active else
                None if records is None else records[offset][3]
            )
            result.append(CachePhaseAccessWork(
                access_id, operation.id, disposition.phase_id, byte_count
            ))
    return tuple(result)


def bind_source_memory_costs(
    source_dag: SourceDAG,
    *,
    source_root: str | None = None,
    parameter_bindings: dict[str, object] | None = None,
    externally_iterated_axis_ids: tuple[str, ...] = (),
    cache_policy: Literal["auto", "no_reuse_streaming"] = "auto",
    source_work: SourceWorkProjection | None = None,
    buffer_shape_overrides: dict[str, tuple[int, ...]] | None = None,
    scalar_buffer_values: dict[str, int] | None = None,
    lift_periodic_axes: bool = True,
    source_occurrences: SourceOccurrenceProjection | None = None,
) -> TileSightMemoryCostProjection:
    """Use official TileSight cache and H200 bandwidth data for every phase."""

    loaded = load_official_tilesight(source_root)
    arch = loaded.modules["tilesight.arch.h200_sxm"].H200_SXM().set_to_microbench()
    if source_work is None:
        source_work = project_source_work(
            source_dag,
            parameter_bindings=parameter_bindings,
            externally_iterated_axis_ids=externally_iterated_axis_ids,
            buffer_shape_overrides=buffer_shape_overrides,
            scalar_buffer_values=scalar_buffer_values,
            lift_periodic_axes=lift_periodic_axes,
        )
    standalone_accesses = _standalone_access_projections(
        source_dag,
        source_work,
        parameter_bindings=parameter_bindings,
        buffer_shape_overrides=buffer_shape_overrides,
        scalar_buffer_values=scalar_buffer_values,
    )
    standalone_global = _standalone_global_cache_accesses(
        source_dag, standalone_accesses
    )
    phase_access_work = _phase_access_work(source_dag, source_work)
    global_ids = {a.id for a in source_dag.bundle.semantic.accesses
                  if next(b for b in source_dag.bundle.semantic.buffers if b.id == a.buffer_id).scope == "global"}
    global_counts = {a.access_id: a.bytes_per_phase_occurrence for a in phase_access_work
                     if a.access_id in global_ids}
    global_counts.update({aid: 0 for aid, (_, _, disposition) in
                          _supplemental_access_accounting(source_dag.bundle.semantic, source_work).items()
                          if aid in global_ids and disposition in {"predicate_disabled", "unused_local_work"}})
    global_counts.update({aid: sum(item[3] for item in projection.access_footprints)
                          for aid, (_, projection) in standalone_accesses.items() if aid in global_ids})
    no_global_service = (not standalone_global and global_ids == set(global_counts)
                         and all(value == 0 for value in global_counts.values()))
    copy_assumptions = tuple(
        item.explanation()
        for operation in source_work.interpreted_operations
        if operation.access.value is not None
        for item in operation.access.value.valid_regions
    )
    if cache_policy not in {"auto", "no_reuse_streaming"}:
        raise ValueError(f"unsupported cache policy {cache_policy!r}")
    if no_global_service:
        projection = None
    elif cache_policy == "auto":
        request = CacheProjectionRequest(
            "tilesight-h200-source-cache-request/v1",
            source_dag.bundle,
            source_dag.graph.root_execution_region_id,
            _architecture(loaded, arch),
            _model_config(),
            CacheProjectionPolicy(
                sample_budget=None,
                seed=0,
                reduction_mode="auto",
                unknown_traversal="row_major_if_proved",
                transaction_policy="payload_only",
            ),
            multiplicity=source_work.multiplicity,
            phase_access_work=phase_access_work,
        )
        projection = project_cache_problem(request)
    elif cache_policy == "no_reuse_streaming":
        projection = None
    else:
        raise ValueError(f"unsupported cache policy {cache_policy!r}")
    if projection is None or projection.problem is None:
        projection_assumptions = (
            () if projection is None else projection.report.assumptions
        )
        projection_diagnostics = (
            ()
            if projection is None
            else tuple(item.message for item in projection.report.diagnostics)
        )
        source_phases = source_work
        cache_accesses, unresolved = _streaming_cache_accesses(
            source_dag, source_work
        )
        cache_accesses = (*cache_accesses, *standalone_global)
        shared = _shared_bytes_by_phase(source_work, standalone_accesses)
        assumptions = tuple(
            dict.fromkeys(
                (
                    *copy_assumptions,
                    *projection_assumptions,
                    ("no global payload; cache is not needed" if no_global_service else
                     "global footprints use no-reuse streaming; copy boundary precision is recorded separately"),
                    "each represented global byte is serviced by L1.5, L2, and DDR",
                    "shared-memory bytes come from exact semantic access footprints",
                    "memory completion is TileSight full-resource-overlap bandwidth bound",
                )
            )
        )
        from .observed_inputs import select_memory_demands
        demand_deltas, observed_evidence = select_memory_demands(
            source_dag, cache_accesses, source_work, parameter_bindings,
            buffer_shape_overrides, scalar_buffer_values,
            source_occurrences=source_occurrences,
        )
        resolved = []
        for phase in source_phases.phases:
            if phase.phase_id in unresolved:
                resolved.append(
                    (
                        PhaseMemoryTimingEvidence(
                            phase.phase_id,
                            phase.operation_ids,
                            (),
                            "unsupported",
                            assumptions=assumptions,
                            reason="phase has unresolved source access footprints",
                        ),
                        None,
                    )
                )
                continue
            resolved.append(
                _phase_memory_timing(
                    phase_id=phase.phase_id,
                    operation_ids=phase.operation_ids,
                    cache_accesses=cache_accesses,
                    shared_bytes=shared.get(phase.phase_id, (0.0, 0.0)),
                    loaded=loaded,
                    arch=arch,
                    assumptions=assumptions,
                    demand_deltas=demand_deltas,
                )
            )
        return TileSightMemoryCostProjection(
            loaded.revision,
            "H200_SXM.microbench",
            "no_global_service" if no_global_service else "fallback_streaming",
            None,
            (),
            (),
            assumptions,
            projection_diagnostics,
            tuple(item[0] for item in resolved),
            tuple(
                (phase.phase_id, timing)
                for phase, (_evidence, timing) in zip(
                    source_phases.phases, resolved, strict=True
                )
                if timing is not None
            ),
            _access_dispositions(
                source_dag, source_work, cache_accesses, standalone_accesses
            ),
            observed_evidence,
        )

    hierarchy = evaluate_cache_projection(
        projection, tilesight_revision=loaded.revision
    )
    cache_accesses = (*_cache_access_evidence(projection, hierarchy), *standalone_global)
    from .observed_inputs import select_memory_demands
    demand_deltas, observed_evidence = select_memory_demands(
        source_dag, cache_accesses, source_work, parameter_bindings,
        buffer_shape_overrides, scalar_buffer_values,
        cache_bindings=projection.bindings,
        source_occurrences=source_occurrences,
    )
    shared = _shared_bytes_by_phase(source_work, standalone_accesses)
    source_phases = source_work.phases
    assumptions = tuple(
        dict.fromkeys(
            (
                *copy_assumptions,
                *hierarchy.assumptions,
                "shared-memory bytes come from exact semantic access footprints",
                "shared-memory bank conflicts are outside this source-only bound",
                "memory completion is TileSight full-resource-overlap bandwidth bound",
            )
        )
    )
    resolved = tuple(
        _phase_memory_timing(
            phase_id=phase.phase_id,
            operation_ids=tuple(item.operation_id for item in phase.operations),
            cache_accesses=cache_accesses,
            shared_bytes=shared.get(phase.phase_id, (0.0, 0.0)),
            loaded=loaded,
            arch=arch,
            assumptions=assumptions,
            demand_deltas=demand_deltas,
        )
        for phase in source_phases
    )
    aggregate = (
        ("l1_5_hit_rate", hierarchy.aggregate_l1_5_hit_rate),
        (
            "l2_hit_rate_of_l1_5_misses",
            hierarchy.aggregate_l2_hit_rate_of_l1_5_misses,
        ),
        ("ddr_miss_rate", hierarchy.aggregate_ddr_miss_rate),
    )
    traffic = tuple(
        (name, float(getattr(hierarchy.total_traffic, name)))
        for name in hierarchy.total_traffic.__dataclass_fields__
    )
    return TileSightMemoryCostProjection(
        upstream_revision=loaded.revision,
        architecture="H200_SXM.microbench",
        cache_status=hierarchy.status,
        cache_problem_digest=hierarchy.cache_problem_digest,
        cache_aggregate=aggregate,
        cache_traffic=traffic,
        cache_assumptions=assumptions,
        cache_diagnostics=tuple(item.message for item in hierarchy.diagnostics),
        phases=tuple(item[0] for item in resolved),
        _timings=tuple(
            (phase.phase_id, timing)
            for phase, (_evidence, timing) in zip(
                source_phases, resolved, strict=True
            )
            if timing is not None
        ),
        access_dispositions=_access_dispositions(
            source_dag, source_work, cache_accesses, standalone_accesses
        ),
        observed_demand_evidence=observed_evidence,
    )


__all__ = [
    "MEMORY_COST_SCHEMA_VERSION",
    "CacheAccessTimingEvidence",
    "MemoryAccessDisposition",
    "MemoryResourceServiceEvidence",
    "PhaseMemoryTimingEvidence",
    "TileSightMemoryCostProjection",
    "bind_source_memory_costs",
]
