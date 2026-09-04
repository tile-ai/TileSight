from __future__ import annotations

import sys
from dataclasses import asdict, replace
from types import ModuleType, SimpleNamespace

import pytest

try:
    import tilelang  # noqa: F401
    import tileops  # noqa: F401
    import torch  # noqa: F401
    import tvm  # noqa: F401

    HAVE_TILEOPS_STACK = True
except (ImportError, OSError):
    HAVE_TILEOPS_STACK = False

from tilesight_for_tilelang.lowering import (
    AccessProjectionSet,
    AccessStreamProjectionSet,
    BlockingPhaseCostProjection,
    CachePhaseCostProvider,
    DeferredMemoryPhaseProjection,
    EvidenceOwner,
    ExactAccessStreamFact,
    KernelCompletionSinkProjection,
    LocalCompletionContribution,
    LocalCompletionOnlyPhaseProjection,
    MemoryServiceCapacitySnapshot,
    PhaseCostEvidence,
    PhaseMemoryServiceDemand,
    ResourceCompletionBinding,
    ResourceCostEvidence,
    ResourceCostProvenance,
    ResourceServiceContribution,
    TransferCostContribution,
    UnresolvedAccessStreamError,
    UnresolvedAccessStreamFact,
    WorkDomainOwnership,
    access_stream_calibration_fields,
    phase_cost_evidence_from_blocking_projection,
    phase_cost_evidence_payload,
    phase_cost_evidence_to_tilesight_timing,
    project_blocking_transfer_cost,
    project_direct_access_streams,
)

_DIGEST_A = "a" * 64
_DIGEST_B = "b" * 64


def _owner(name: str = "blocking") -> EvidenceOwner:
    return EvidenceOwner(
        model_id=f"completion-policy.{name}.v1",
        source_id=f"schedule-proof.{name}",
        payload_digest="9" * 64,
        assumptions=("resolved_resource_order",),
    )


def _exact_stream(direction: str = "write") -> ExactAccessStreamFact:
    return ExactAccessStreamFact(
        direction=direction,
        total_logical_bytes=4096,
        participating_threads=128,
        semantic_access_bytes=4,
        total_access_count=1024,
        max_accesses_per_thread=8,
        coalescing_policy="ideal_contiguous",
        source_access_ids=(f"access:{direction}",),
    )


def _completion() -> LocalCompletionContribution:
    return LocalCompletionContribution(
        latency_s=2.0e-6,
        calibration_id="transfer.completion.v2",
        source_id="h200.direct-store.completion",
        payload_digest=_DIGEST_A,
        assumptions=("locked_sm_1500_mhz",),
    )


def _service(
    resource: str,
    relation: str,
    *,
    service_time_s: float,
    offset_s: float = 0.0,
) -> ResourceServiceContribution:
    return ResourceServiceContribution(
        resource=resource,
        service_time_s=service_time_s,
        offset_s=offset_s,
        completion_relation=relation,
        calibration_id=f"transfer.{resource}.v2",
        source_id=f"h200.{resource}.service",
        payload_digest=_DIGEST_B,
        assumptions=("ideal_contiguous",),
        completion_owner=_owner(relation),
    )


def _phase_evidence(**overrides: object) -> PhaseCostEvidence:
    fields: dict[str, object] = {
        "phase_id": "phase:store",
        "latency_s": 3.0e-6,
        "resources": (ResourceCostEvidence("memory.l2", 3.0e-6),),
        "calibration_id": "transfer.completion-service.v2",
        "component_id": "tilelang.transfer.copy.v2",
        "profile_id": "h200-work-v2",
        "profile_digest": _DIGEST_A,
        "source_id": "h200.direct-store",
        "payload_digest": _DIGEST_B,
        "estimate_scope": "official_wave",
        "key_digest": "c" * 64,
        "context_digest": "d" * 64,
    }
    fields.update(overrides)
    return PhaseCostEvidence(**fields)


def test_exact_access_stream_is_auditable_and_source_independent_key_is_stable():
    stream = _exact_stream()
    stream.validate_execution_domain(256)
    key = dict(access_stream_calibration_fields(stream))
    assert key == {
        "coalescing_policy": "ideal_contiguous",
        "direction": "write",
        "max_accesses_per_thread": 8,
        "participating_threads": 128,
        "semantic_access_bytes": 4,
        "total_access_count": 1024,
        "total_logical_bytes": 4096,
    }
    assert "source_access_ids" not in key


@pytest.mark.parametrize(
    ("changes", "message"),
    (
        ({"total_logical_bytes": 4095}, "must equal access count"),
        ({"participating_threads": 2048}, "at least one access"),
        ({"max_accesses_per_thread": 7}, "per-thread access count"),
        ({"max_accesses_per_thread": 1024}, "not realizable"),
        ({"coalescing_policy": "observed"}, "coalescing policy"),
    ),
)
def test_exact_access_stream_rejects_false_numeric_claims(changes, message):
    with pytest.raises(ValueError, match=message):
        replace(_exact_stream(), **changes)


def test_exact_access_stream_must_fit_the_resolved_execution_domain():
    with pytest.raises(ValueError, match="exceed the execution domain"):
        _exact_stream().validate_execution_domain(64)


def test_unresolved_stream_has_explicit_unknowns_and_never_produces_a_key():
    stream = UnresolvedAccessStreamFact(
        direction="write",
        known_fields=(
            ("coalescing_policy", "ideal_contiguous"),
            ("semantic_access_bytes", 4),
        ),
        unresolved_fields=(
            "max_accesses_per_thread",
            "participating_threads",
            "total_access_count",
            "total_logical_bytes",
        ),
        source_access_ids=("access:predicate",),
        reason_code="ACCESS_STREAM_PREDICATE_UNRESOLVED",
    )
    with pytest.raises(UnresolvedAccessStreamError, match="cannot produce"):
        access_stream_calibration_fields(stream)
    assert dict(stream.known_fields) == {
        "coalescing_policy": "ideal_contiguous",
        "semantic_access_bytes": 4,
    }


def test_unknown_direction_and_numeric_fields_cannot_be_silently_filled():
    with pytest.raises(ValueError, match="explicitly unresolved"):
        UnresolvedAccessStreamFact(
            direction=None,
            known_fields=(),
            unresolved_fields=("total_logical_bytes",),
            source_access_ids=("access:unknown",),
            reason_code="ACCESS_STREAM_DIRECTION_UNRESOLVED",
        )
    with pytest.raises(ValueError, match="invalid type or value"):
        UnresolvedAccessStreamFact(
            direction="read",
            known_fields=(
                ("coalescing_policy", "ideal_contiguous"),
                ("participating_threads", 0),
            ),
            unresolved_fields=(
                "max_accesses_per_thread",
                "semantic_access_bytes",
                "total_access_count",
                "total_logical_bytes",
            ),
            source_access_ids=("access:unknown",),
            reason_code="ACCESS_STREAM_DOMAIN_UNRESOLVED",
        )
    with pytest.raises(ValueError, match="invalid type or value"):
        UnresolvedAccessStreamFact(
            direction="read",
            known_fields=(
                ("coalescing_policy", "ideal_contiguous"),
                ("participating_threads", "bogus"),
            ),
            unresolved_fields=(
                "max_accesses_per_thread",
                "semantic_access_bytes",
                "total_access_count",
                "total_logical_bytes",
            ),
            source_access_ids=("access:unknown",),
            reason_code="ACCESS_STREAM_DOMAIN_UNRESOLVED",
        )
    with pytest.raises(ValueError, match="cover the stream schema"):
        UnresolvedAccessStreamFact(
            direction="read",
            known_fields=(("coalescing_policy", "ideal_contiguous"),),
            unresolved_fields=("total_logical_bytes",),
            source_access_ids=("access:unknown",),
            reason_code="ACCESS_STREAM_DOMAIN_UNRESOLVED",
        )


def test_mixed_read_write_streams_remain_separate_and_match_total_traffic():
    read = _exact_stream("read")
    write = _exact_stream("write")
    projection = AccessStreamProjectionSet(
        schema_version="tl.access-stream/v1",
        owner_operation_id="operation:copy",
        execution_domain_threads=128,
        execution_domain_evidence_ids=("evidence:execution-domain",),
        streams=(read, write),
        evidence_ids=("evidence:semantic-access", "evidence:execution-domain"),
    )
    assert tuple(item.direction for item in projection.streams) == (
        "read",
        "write",
    )
    assert projection.exact_read_bytes == 4096
    assert projection.exact_write_bytes == 4096


def test_unresolved_stream_can_coexist_with_exact_aggregate_footprint_without_guessing():
    unresolved = UnresolvedAccessStreamFact(
        direction="write",
        known_fields=(
            ("coalescing_policy", "ideal_contiguous"),
            ("semantic_access_bytes", 4),
            ("total_logical_bytes", 4096),
        ),
        unresolved_fields=(
            "max_accesses_per_thread",
            "participating_threads",
            "total_access_count",
        ),
        source_access_ids=("access:predicate",),
        reason_code="ACCESS_STREAM_PREDICATE_UNRESOLVED",
    )
    projection = AccessStreamProjectionSet(
        schema_version="tl.access-stream/v1",
        owner_operation_id="operation:predicate-store",
        execution_domain_threads=128,
        execution_domain_evidence_ids=("evidence:predicate-unresolved",),
        streams=(unresolved,),
        evidence_ids=("evidence:predicate-unresolved",),
    )
    assert projection.status == "unresolved"
    assert projection.exact_write_bytes is None
    with pytest.raises(UnresolvedAccessStreamError):
        access_stream_calibration_fields(projection.streams[0])


def _semantic_access_fixture(*, predicate: bool, access_kind: str = "read_write"):
    axis = SimpleNamespace(id="axis:i", name="i", extent=1024, kind="parallel")
    thread_axis = SimpleNamespace(
        id="axis:threadIdx.x",
        name="threadIdx.x",
        extent=128,
        kind="thread_binding",
        binding_tag="threadIdx.x",
    )
    domain = SimpleNamespace(id="domain:i", axis_ids=(axis.id,), shape=(axis.extent,))
    access = SimpleNamespace(
        id="access:global",
        buffer_id="buffer:global",
        access_kind=access_kind,
        index_root_ids=("expr:i",),
        value_root_id="expr:value",
        predicate_expr_id="expr:predicate" if predicate else None,
        requested_transport=None,
        region_shape=(1,),
        enclosing_axis_ids=(axis.id,),
    )
    buffer = SimpleNamespace(
        id="buffer:global",
        shape=(1024,),
        dtype="float32",
        scope="global",
    )
    operation = SimpleNamespace(
        id="operation:pointwise",
        kind="elementwise",
        call_identity=None,
        primitive_identity=None,
        domain_id=domain.id,
        region_id="region:operation",
        access_ids=(access.id,),
    )
    regions = (
        SimpleNamespace(id="region:kernel", parent_id=None, loop_axis_id=None),
        SimpleNamespace(
            id="region:thread",
            parent_id="region:kernel",
            loop_axis_id=thread_axis.id,
        ),
        SimpleNamespace(
            id="region:parallel",
            parent_id="region:thread",
            loop_axis_id=axis.id,
        ),
        SimpleNamespace(
            id="region:operation",
            parent_id="region:parallel",
            loop_axis_id=None,
        ),
    )
    facts = SimpleNamespace(
        semantic=SimpleNamespace(axes=(axis, thread_axis), regions=regions),
        domains={domain.id: domain},
        accesses={access.id: access},
        buffers={buffer.id: buffer},
    )
    return facts, operation


def test_formal_stream_projector_resolves_contiguous_read_write_from_semantic_facts():
    facts, operation = _semantic_access_fixture(predicate=False)
    projection = project_direct_access_streams(
        operation=operation,
        facts=facts,
        domain_ownership=WorkDomainOwnership(()),
    )
    assert projection is not None
    assert projection.status == "exact"
    assert tuple(item.direction for item in projection.streams) == ("read", "write")
    assert projection.exact_read_bytes == 4096
    assert projection.exact_write_bytes == 4096
    assert all(item.participating_threads == 128 for item in projection.streams)
    assert all(item.max_accesses_per_thread == 8 for item in projection.streams)


def test_formal_stream_projector_keeps_unproved_predicate_numeric_fields_unknown():
    facts, operation = _semantic_access_fixture(predicate=True, access_kind="write")
    projection = project_direct_access_streams(
        operation=operation,
        facts=facts,
        domain_ownership=WorkDomainOwnership(()),
    )
    assert projection is not None
    assert projection.status == "unresolved"
    stream = projection.streams[0]
    assert isinstance(stream, UnresolvedAccessStreamFact)
    assert stream.reason_code == "ACCESS_STREAM_PREDICATE_UNRESOLVED"
    assert dict(stream.known_fields) == {
        "coalescing_policy": "ideal_contiguous",
        "semantic_access_bytes": 4,
    }
    assert {
        "participating_threads",
        "total_access_count",
        "total_logical_bytes",
    }.issubset(stream.unresolved_fields)


def test_formal_stream_projector_deduplicates_proved_identical_reads():
    facts, operation = _semantic_access_fixture(predicate=False, access_kind="read")
    original = facts.accesses["access:global"]
    duplicate = SimpleNamespace(**{**vars(original), "id": "access:duplicate"})
    facts.accesses[duplicate.id] = duplicate
    operation.access_ids = (original.id, duplicate.id)
    projection = project_direct_access_streams(
        operation=operation,
        facts=facts,
        domain_ownership=WorkDomainOwnership(()),
    )
    assert projection is not None
    assert len(projection.streams) == 1
    assert projection.exact_read_bytes == 4096
    assert projection.streams[0].source_access_ids == (
        "access:global",
        "access:duplicate",
    )


def test_formal_stream_projector_never_deduplicates_writes():
    facts, operation = _semantic_access_fixture(predicate=False, access_kind="write")
    original = facts.accesses["access:global"]
    duplicate = SimpleNamespace(**{**vars(original), "id": "access:duplicate"})
    facts.accesses[duplicate.id] = duplicate
    operation.access_ids = (original.id, duplicate.id)
    projection = project_direct_access_streams(
        operation=operation,
        facts=facts,
        domain_ownership=WorkDomainOwnership(()),
    )
    assert projection is not None
    assert len(projection.streams) == 2
    assert projection.exact_write_bytes == 8192


def test_shared_access_is_not_projected_as_global_ldst():
    facts, operation = _semantic_access_fixture(predicate=False, access_kind="read")
    facts.buffers["buffer:global"].scope = "shared"
    assert (
        project_direct_access_streams(
            operation=operation,
            facts=facts,
            domain_ownership=WorkDomainOwnership(()),
        )
        is None
    )


def test_access_distribution_requires_proved_parallel_axis():
    facts, operation = _semantic_access_fixture(predicate=False, access_kind="read")
    facts.semantic.axes[0].kind = "unknown"
    projection = project_direct_access_streams(
        operation=operation,
        facts=facts,
        domain_ownership=WorkDomainOwnership(()),
    )
    assert projection is not None
    assert projection.status == "unresolved"
    assert projection.streams[0].reason_code == (
        "ACCESS_STREAM_DISTRIBUTION_UNRESOLVED"
    )


def test_unrelated_thread_axis_does_not_resolve_operation_execution_domain():
    facts, operation = _semantic_access_fixture(predicate=False, access_kind="read")
    facts.semantic.regions[1].loop_axis_id = None
    unrelated_axis = SimpleNamespace(
        id="axis:unrelated-thread",
        name="threadIdx.x",
        extent=128,
        kind="thread_binding",
        binding_tag="threadIdx.x",
    )
    facts.semantic.axes = (*facts.semantic.axes, unrelated_axis)
    facts.semantic.regions = (
        *facts.semantic.regions,
        SimpleNamespace(
            id="region:unrelated-thread",
            parent_id="region:kernel",
            loop_axis_id=unrelated_axis.id,
        ),
    )
    projection = project_direct_access_streams(
        operation=operation,
        facts=facts,
        domain_ownership=WorkDomainOwnership(()),
    )
    assert projection is not None
    assert projection.status == "unresolved"
    assert projection.execution_domain_threads is None
    assert projection.execution_domain_evidence_ids == ()


def test_actor_scoped_thread_domain_waits_for_physical_overlay_resolver():
    facts, operation = _semantic_access_fixture(predicate=False, access_kind="read")
    facts.semantic.regions[1].kind = "actor"
    facts.semantic.regions[1].actor_hint = "consumer"
    projection = project_direct_access_streams(
        operation=operation,
        facts=facts,
        domain_ownership=WorkDomainOwnership(()),
    )
    assert projection is not None
    assert projection.status == "unresolved"
    assert projection.execution_domain_threads is None


def test_ambiguous_nested_thread_domains_remain_unresolved():
    facts, operation = _semantic_access_fixture(predicate=False, access_kind="read")
    duplicate_axis = SimpleNamespace(
        id="axis:duplicate-thread",
        name="threadIdx.x",
        extent=64,
        kind="thread_binding",
        binding_tag="threadIdx.x",
    )
    facts.semantic.axes = (*facts.semantic.axes, duplicate_axis)
    regions = list(facts.semantic.regions)
    regions[2].parent_id = "region:duplicate-thread"
    regions.append(
        SimpleNamespace(
            id="region:duplicate-thread",
            parent_id="region:thread",
            loop_axis_id=duplicate_axis.id,
        )
    )
    facts.semantic.regions = tuple(regions)
    projection = project_direct_access_streams(
        operation=operation,
        facts=facts,
        domain_ownership=WorkDomainOwnership(()),
    )
    assert projection is not None
    assert projection.status == "unresolved"
    assert projection.execution_domain_threads is None


def test_tileop_copy_without_transport_binding_is_not_claimed_as_direct_ldst():
    facts, operation = _semantic_access_fixture(predicate=False, access_kind="read")
    operation.kind = "copy"
    operation.call_identity = "tl.tileop.copy"
    operation.primitive_identity = "tl.tileop.copy"
    projection = project_direct_access_streams(
        operation=operation,
        facts=facts,
        domain_ownership=WorkDomainOwnership(()),
    )
    assert projection is not None
    assert projection.status == "unresolved"
    stream = projection.streams[0]
    assert isinstance(stream, UnresolvedAccessStreamFact)
    assert stream.reason_code == "ACCESS_STREAM_TRANSPORT_NOT_DIRECT_LDST"
    assert "coalescing_policy" in stream.unresolved_fields


@pytest.mark.skipif(not HAVE_TILEOPS_STACK, reason="TileOps/TileLang stack unavailable")
def test_real_tileops_relu_tir_projects_exact_deduplicated_streams():
    import torch
    from tileops.kernels.elementwise import ReluFwdKernel

    from experiments.reproducers.gate_dag_lowering_stage1_semantics import _primfunc
    from tilesight_for_tilelang.api import analyze_semantic_primfunc_vnext
    from tilesight_for_tilelang.lowering.topology import (
        SemanticStructuralDeriver,
        _Facts,
    )
    from tilesight_for_tilelang.lowering.work import build_work_domain_ownership

    specialization = {"threads_arg": 256}
    kernel = ReluFwdKernel(
        4096,
        torch.float16,
        config={"strategy": "direct", "threads": 256},
    )
    prim_func = _primfunc(kernel.kernel.get_tir(**specialization))
    _snapshot, _census, bundle = analyze_semantic_primfunc_vnext(
        prim_func,
        kernel_id="tileops.relu.direct.4096",
        target_arch="sm_90a",
        specialization=specialization,
    )
    facts = _Facts(bundle.semantic)
    topology = SemanticStructuralDeriver().derive(
        semantic=bundle.semantic,
        parameter_bindings=tuple(specialization.items()),
    )
    ownership = build_work_domain_ownership(
        semantic=bundle.semantic,
        topology=topology,
    )
    operation = next(
        item for item in bundle.semantic.operations if item.kind == "elementwise"
    )
    projection = project_direct_access_streams(
        operation=operation,
        facts=facts,
        domain_ownership=ownership,
        parameter_bindings=tuple(specialization.items()),
    )
    assert projection is not None
    assert projection.status == "exact"
    assert projection.execution_domain_threads == 256
    assert len(projection.streams) == 2
    read = next(item for item in projection.streams if item.direction == "read")
    write = next(item for item in projection.streams if item.direction == "write")
    assert read.total_logical_bytes == write.total_logical_bytes == 512
    assert len(read.source_access_ids) == 2
    assert len(write.source_access_ids) == 1


def test_blocking_and_deferred_services_are_split_without_double_counting():
    contribution = TransferCostContribution(
        _completion(),
        (
            _service("memory.l2", "blocking", service_time_s=3.0e-6),
            _service("memory.ddr", "deferred", service_time_s=8.0e-6),
        ),
    )
    blocking, deferred = project_blocking_transfer_cost(contribution)
    assert blocking is not None
    assert blocking.latency_s == 3.0e-6
    assert tuple(item.resource for item in blocking.resource_services) == ("memory.l2",)
    assert tuple(item.resource for item in blocking.resource_provenance) == (
        "memory.l2",
    )
    service = blocking.resource_services[0]
    provenance = blocking.resource_provenance[0]
    assert (
        provenance.calibration_id,
        provenance.source_id,
        provenance.payload_digest,
        provenance.assumptions,
        provenance.completion_relation,
        provenance.offset_s,
        provenance.completion_owner,
        provenance.upstream_service_owners,
        provenance.upstream_completion_owners,
    ) == (
        service.calibration_id,
        service.source_id,
        service.payload_digest,
        service.assumptions,
        service.completion_relation,
        service.offset_s,
        service.completion_owner,
        service.upstream_service_owners,
        service.upstream_completion_owners,
    )
    assert tuple(item.resource for item in deferred) == ("memory.ddr",)


def test_all_deferred_service_preserves_local_completion_as_explicit_blocker():
    contribution = TransferCostContribution(
        _completion(),
        (_service("memory.ddr", "deferred", service_time_s=8.0e-6),),
    )
    local, deferred = project_blocking_transfer_cost(contribution)
    assert isinstance(local, LocalCompletionOnlyPhaseProjection)
    assert local.local_completion is contribution.local_completion
    assert local.latency_s == contribution.local_completion.latency_s
    assert tuple(item.resource for item in deferred) == ("memory.ddr",)


def test_real_cache_provider_refinement_uses_per_resource_completion_bindings():
    capacity = MemoryServiceCapacitySnapshot(
        tilesight_revision="test",
        architecture_profile="H200_SXM.set_to_microbench",
        architecture_payload_digest="e" * 64,
        clock_policy="locked_sm_1500_mhz",
        ddr_effective_bytes_per_s=4.0e12,
        l2_effective_bytes_per_s=8.0e12,
        l1_5_effective_bytes_per_s=10.0e12,
        smem_effective_bytes_per_s=20.0e12,
        resource_sources=(
            ("memory.ddr", "arch.ddr_bandwidth"),
            ("memory.l1_5", "arch.l1_5_bandwidth"),
            ("memory.l2", "arch.l2_bandwidth"),
            ("memory.smem", "arch.smem_bandwidth"),
        ),
    )
    demand = PhaseMemoryServiceDemand(
        phase_id="phase:store",
        resource_bytes_per_occurrence=(
            ("memory.ddr", 2048.0),
            ("memory.l2", 4096.0),
        ),
        semantic_access_ids=("access:store",),
        evidence_digests=("f" * 64,),
    )
    provider = CachePhaseCostProvider(capacity, (demand,))
    original = TransferCostContribution(
        _completion(),
        (_service("memory_copy", "blocking", service_time_s=3.0e-6),),
    )
    refined = provider.refine_transfer_contribution(
        "phase:store",
        active_physical_sms=132,
        contribution=original,
        completion_bindings=(
            ResourceCompletionBinding(
                "memory.l2", 1.0e-7, "blocking", _owner("l2-acceptance")
            ),
            ResourceCompletionBinding(
                "memory.ddr", 2.0e-7, "deferred", _owner("hbm-drain")
            ),
        ),
    )
    assert refined.local_completion is original.local_completion
    assert {item.resource for item in refined.resource_services} == {
        "memory.ddr",
        "memory.l2",
    }
    by_resource = {item.resource: item for item in refined.resource_services}
    assert by_resource["memory.l2"].completion_relation == "blocking"
    assert by_resource["memory.l2"].offset_s == 1.0e-7
    assert by_resource["memory.ddr"].completion_relation == "deferred"
    assert by_resource["memory.ddr"].offset_s == 2.0e-7
    assert by_resource["memory.l2"].completion_owner == _owner("l2-acceptance")
    assert by_resource["memory.ddr"].completion_owner == _owner("hbm-drain")
    assert by_resource["memory.l2"].upstream_service_owners[0].model_id == (
        original.resource_services[0].calibration_id
    )
    assert by_resource["memory.l2"].upstream_completion_owners == (
        original.resource_services[0].completion_owner,
    )
    with pytest.raises(ValueError, match="exactly cover"):
        provider.refine_transfer_contribution(
            "phase:store",
            active_physical_sms=132,
            contribution=original,
            completion_bindings=(
                ResourceCompletionBinding(
                    "memory.l2", 0.0, "blocking", _owner("l2-only")
                ),
            ),
        )


def test_deferred_phase_is_not_a_kernel_completion_sink_by_default():
    service = _service("memory.ddr", "deferred", service_time_s=8.0e-6)
    deferred = DeferredMemoryPhaseProjection(
        producer_phase_id="phase:store",
        phase_id="phase:store.hbm-drain",
        actor_id="actor:memory.ddr",
        resource_services=(service,),
        finite_buffer_id="buffer:hbm-write-queue",
        buffer_capacity_tokens=8,
        backpressure_target_phase_id="phase:store",
    )
    sink = KernelCompletionSinkProjection(
        sink_id="sink:kernel-completion",
        phase_ids=("phase:store",),
        evidence_ids=("evidence:cuda-completion-contract",),
    )
    sink.validate_deferred_phase(deferred)
    with pytest.raises(ValueError, match="sink membership"):
        replace(
            sink, phase_ids=("phase:store", deferred.phase_id)
        ).validate_deferred_phase(deferred)


def test_deferred_phase_requires_proof_before_joining_kernel_completion():
    fields = {
        "producer_phase_id": "phase:store",
        "phase_id": "phase:store.hbm-drain",
        "actor_id": "actor:memory.ddr",
        "resource_services": (
            _service("memory.ddr", "deferred", service_time_s=8.0e-6),
        ),
        "finite_buffer_id": "buffer:hbm-write-queue",
        "buffer_capacity_tokens": 8,
        "backpressure_target_phase_id": "phase:store",
        "connects_kernel_completion_sink": True,
    }
    with pytest.raises(ValueError, match="without proof"):
        DeferredMemoryPhaseProjection(**fields)
    proved = DeferredMemoryPhaseProjection(
        **fields,
        completion_proof_id="evidence:cupti-kernel-completion-drain",
    )
    sink = KernelCompletionSinkProjection(
        "sink:kernel-completion",
        ("phase:store", proved.phase_id),
        (proved.completion_proof_id,),
    )
    sink.validate_deferred_phase(proved)
    with pytest.raises(ValueError, match="absent from sink evidence"):
        replace(sink, evidence_ids=("evidence:other",)).validate_deferred_phase(proved)


def test_new_phase_evidence_requires_one_provenance_per_resource_in_order():
    provenance = ResourceCostProvenance(
        resource="memory.l2",
        calibration_id="transfer.memory.l2.v2",
        source_id="h200.memory.l2.service",
        payload_digest=_DIGEST_B,
        assumptions=("ideal_contiguous",),
        completion_relation="blocking",
        offset_s=0.0,
        completion_owner=_owner(),
    )
    evidence = _phase_evidence(
        evidence_schema_version="phase-cost-evidence/v2",
        resource_provenance=(provenance,),
        local_completion=_completion(),
    )
    assert evidence.resource_provenance[0].resource == evidence.resources[0].resource
    with pytest.raises(ValueError, match="correspond in order"):
        replace(
            evidence,
            resource_provenance=(replace(provenance, resource="memory.ddr"),),
        )


def test_v2_projection_builds_attributed_evidence_and_official_timing(monkeypatch):
    contribution = TransferCostContribution(
        _completion(),
        (_service("memory.l2", "blocking", service_time_s=3.0e-6),),
    )
    projection, deferred = project_blocking_transfer_cost(contribution)
    assert isinstance(projection, BlockingPhaseCostProjection)
    assert not deferred
    evidence = phase_cost_evidence_from_blocking_projection(
        projection,
        phase_id="phase:store",
        component_id="tilelang.transfer.copy.v2",
        profile_id="h200-work-v2",
        profile_digest="a" * 64,
        estimate_scope="official_wave",
        key_digest="c" * 64,
        context_digest="d" * 64,
        composition_policy_id="transfer.completion-service.max.v2",
        composition_source_id="adapter.transfer-composer.v2",
        composition_payload_digest="8" * 64,
    )
    assert evidence.evidence_schema_version == "phase-cost-evidence/v2"
    assert evidence.resources[0].resource == evidence.resource_provenance[0].resource
    assert evidence.local_completion is contribution.local_completion
    assert evidence.local_completion.latency_s == 2.0e-6
    assert evidence.latency_s == 3.0e-6
    assert evidence.calibration_id == "transfer.completion-service.max.v2"

    class FakeResourceTiming:
        def __init__(self, *, resource, service_time, offset):
            self.resource = resource
            self.service_time = service_time
            self.offset = offset

    class FakeTiming:
        def __init__(self, *, latency, resources):
            self.latency = latency
            self.resources = resources

    package = ModuleType("tilesight")
    api = ModuleType("tilesight.tilesight_new_api")
    api.ResourceTiming = FakeResourceTiming
    api.Timing = FakeTiming
    package.tilesight_new_api = api
    monkeypatch.setitem(sys.modules, "tilesight", package)
    monkeypatch.setitem(sys.modules, "tilesight.tilesight_new_api", api)
    timing = phase_cost_evidence_to_tilesight_timing(evidence)
    assert timing.latency == evidence.latency_s
    assert tuple(
        (item.resource, item.service_time, item.offset) for item in timing.resources
    ) == (("memory.l2", 3.0e-6, 0.0),)


def test_v2_composition_result_cannot_impersonate_local_calibration():
    projection, _deferred = project_blocking_transfer_cost(
        TransferCostContribution(
            _completion(),
            (_service("memory.l2", "blocking", service_time_s=3.0e-6),),
        )
    )
    assert isinstance(projection, BlockingPhaseCostProjection)
    with pytest.raises(ValueError, match="cannot be owned by local completion"):
        phase_cost_evidence_from_blocking_projection(
            projection,
            phase_id="phase:store",
            component_id="tilelang.transfer.copy.v2",
            profile_id="h200-work-v2",
            profile_digest="a" * 64,
            estimate_scope="official_wave",
            key_digest="c" * 64,
            context_digest="d" * 64,
            composition_policy_id=projection.local_completion.calibration_id,
            composition_source_id=projection.local_completion.source_id,
            composition_payload_digest=projection.local_completion.payload_digest,
        )


def test_v2_composition_cannot_reuse_local_model_with_different_source():
    projection, _deferred = project_blocking_transfer_cost(
        TransferCostContribution(
            _completion(),
            (_service("memory.l2", "blocking", service_time_s=3.0e-6),),
        )
    )
    assert isinstance(projection, BlockingPhaseCostProjection)
    with pytest.raises(ValueError, match="cannot be owned by local completion"):
        phase_cost_evidence_from_blocking_projection(
            projection,
            phase_id="phase:store",
            component_id="tilelang.transfer.copy.v2",
            profile_id="h200-work-v2",
            profile_digest="a" * 64,
            estimate_scope="official_wave",
            key_digest="c" * 64,
            context_digest="d" * 64,
            composition_policy_id=projection.local_completion.calibration_id,
            composition_source_id="different.composition.source",
            composition_payload_digest="7" * 64,
        )


def test_legacy_phase_evidence_remains_decodable_without_resource_provenance():
    from tilesight_for_tilelang.serialization import to_jsonable

    evidence = _phase_evidence()
    assert evidence.resource_provenance == ()
    assert evidence.evidence_schema_version == "phase-cost-evidence/v1"
    payload = phase_cost_evidence_payload(evidence)
    assert "evidence_schema_version" not in payload
    assert "resource_provenance" not in payload
    assert to_jsonable(evidence) == to_jsonable(payload)


def test_v2_phase_evidence_public_serialization_keeps_attribution():
    from tilesight_for_tilelang.serialization import to_jsonable

    provenance = ResourceCostProvenance(
        resource="memory.l2",
        calibration_id="transfer.memory.l2.v2",
        source_id="h200.memory.l2.service",
        payload_digest=_DIGEST_B,
        assumptions=("ideal_contiguous",),
        completion_relation="blocking",
        offset_s=0.0,
        completion_owner=_owner(),
    )
    evidence = _phase_evidence(
        evidence_schema_version="phase-cost-evidence/v2",
        resource_provenance=(provenance,),
        local_completion=_completion(),
    )
    payload = to_jsonable(evidence)
    assert payload["evidence_schema_version"] == "phase-cost-evidence/v2"
    assert payload["resource_provenance"] == [
        {
            "resource": "memory.l2",
            "calibration_id": "transfer.memory.l2.v2",
            "source_id": "h200.memory.l2.service",
            "payload_digest": _DIGEST_B,
            "assumptions": ["ideal_contiguous"],
            "completion_relation": "blocking",
            "offset_s": 0.0,
            "completion_owner": {
                "model_id": "completion-policy.blocking.v1",
                "source_id": "schedule-proof.blocking",
                "payload_digest": "9" * 64,
                "assumptions": ["resolved_resource_order"],
            },
            "upstream_service_owners": [],
            "upstream_completion_owners": [],
        }
    ]
    assert payload["local_completion"] == {
        "latency_s": 2.0e-6,
        "calibration_id": "transfer.completion.v2",
        "source_id": "h200.direct-store.completion",
        "payload_digest": _DIGEST_A,
        "assumptions": ["locked_sm_1500_mhz"],
    }


def test_legacy_access_projection_wire_shape_is_unchanged():
    projection = AccessProjectionSet(
        access_scopes=("global",),
        read_bytes=4,
        write_bytes=0,
        access_footprints=(("read", "global", "float32", 4),),
    )
    assert asdict(projection) == {
        "access_scopes": ("global",),
        "read_bytes": 4,
        "write_bytes": 0,
        "access_footprints": (("read", "global", "float32", 4),),
        "unproved_access_ids": (),
    }


def test_phase_evidence_rejects_missing_or_duplicate_v2_provenance():
    with pytest.raises(ValueError, match="requires resource provenance"):
        _phase_evidence(
            evidence_schema_version="phase-cost-evidence/v2",
            local_completion=_completion(),
        )
    duplicate = ResourceCostEvidence("memory.l2", 1.0e-6)
    with pytest.raises(ValueError, match="resources must be unique"):
        _phase_evidence(resources=(duplicate, duplicate))
