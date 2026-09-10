"""Source event-to-phase lowering, before cost and periodic scheduling.

These records preserve start/done endpoints. They do not infer an application
family or turn actor-local issue order into synchronous completion order.
"""

from collections import defaultdict
from dataclasses import dataclass, replace

from .contracts import content_digest
from .semantic_order import semantic_region_precedes
from .source_semantics import SourceSemanticIndex
from .source_synchronization import validate_synchronization_plan
from .workload_values import WorkloadValueResolver


@dataclass(frozen=True)
class PipelineInstance:
    """One backend phase instance, referencing rather than owning source Work."""

    id: str
    source_phase_id: str
    source_fact_id: str
    actor_id: str
    kind: str
    iteration_coordinates: tuple[tuple[str, int], ...]
    source_event_ids: tuple[str, ...]
    workload_owner: bool


@dataclass(frozen=True)
class PipelineInstanceEdge:
    """An actual prerequisite; start is zero lag, done uses source latency."""

    source_id: str
    source_endpoint: str
    target_id: str
    reason: str
    evidence_ids: tuple[str, ...]


@dataclass(frozen=True)
class SourceEventPhaseProjection:
    """Finite endpoint projection only; data and periodic readiness are separate."""

    semantic_digest: str
    schedule_digest: str
    synchronization_digest: str
    instances: tuple[PipelineInstance, ...]
    edges: tuple[PipelineInstanceEdge, ...]
    internal_lifecycle_event_pairs: tuple[tuple[str, str], ...]
    data_version_status: str = "pending"
    periodic_status: str = "pending"


def project_source_event_phases(source_dag, synchronization):
    """Map real operations to start/done, keeping both barrier wait endpoints.

    Keeping storage_sync entry separate is essential: it contributes to the
    barrier generation that its own release subsequently waits for.
    """
    validate_synchronization_plan(synchronization)
    if synchronization.semantic_digest != content_digest(
        source_dag.bundle.semantic
    ) or synchronization.bound_schedule_digest != content_digest(source_dag.graph):
        raise ValueError("synchronization source identity mismatch")
    if (
        synchronization.synchronization_status != "complete"
        or not synchronization.finite_expansion_complete
    ):
        raise ValueError(
            "event lowering requires a complete finite synchronization proof"
        )
    actions = {
        (a.source_fact_id, a.actor_id, a.iteration_coordinates): a
        for a in synchronization.actions
    }
    instances = {}
    endpoints = {}
    for event in synchronization.events:
        action = actions.get(
            (event.source_fact_id, event.actor_id, event.iteration_coordinates)
        )
        if event.actor_id == "cta.join":
            node_id, kind, owner, endpoint = (
                event.event_id,
                "generation",
                False,
                "start",
            )
        elif event.endpoint in {"wait_entry", "release"}:
            node_id, kind, owner, endpoint = (
                event.event_id,
                event.endpoint,
                False,
                "start",
            )
        else:
            if action is None:
                raise ValueError("source event lacks action origin")
            node_id = action.id
            kind = (
                "work"
                if action.kind in {"synchronous", "tma_submit", "wgmma_submit_group"}
                else "arrival"
            )
            owner = kind == "work"
            endpoint = "start" if event.endpoint == "issue" else "done"
        endpoints[event.event_id] = (node_id, endpoint)
        if node_id in instances:
            prior = instances[node_id]
            instances[node_id] = replace(
                prior, source_event_ids=(*prior.source_event_ids, event.event_id)
            )
        else:
            instances[node_id] = PipelineInstance(
                node_id,
                event.source_phase_id,
                event.source_fact_id,
                event.actor_id,
                kind,
                event.iteration_coordinates,
                (event.event_id,),
                owner,
            )
    edges, internal = [], []
    for edge in synchronization.constraints:
        source, source_endpoint = endpoints[edge.source_event_id]
        target, target_endpoint = endpoints[edge.target_event_id]
        if source == target and edge.reason == "action_lifecycle":
            internal.append((edge.source_event_id, edge.target_event_id))
            continue
        if target_endpoint != "start":
            raise ValueError(
                "source constraint requires an unsupported completion target"
            )
        edges.append(
            PipelineInstanceEdge(
                source, source_endpoint, target, edge.reason, edge.evidence_ids
            )
        )
    return SourceEventPhaseProjection(
        synchronization.semantic_digest,
        synchronization.bound_schedule_digest,
        content_digest(synchronization),
        tuple(instances.values()),
        tuple(edges),
        tuple(internal),
    )


@dataclass(frozen=True)
class SourcePhaseCoverage:
    """Disposition and multiplicity of one canonical source phase."""

    phase_id: str
    disposition: str
    instance_ids: tuple[str, ...]
    evidence_ids: tuple[str, ...]


def complete_source_phase_instances(source_dag, synchronization, projection):
    """Account for inactive source branches and dominating scalar initialization.

    A loop-header query/branch/register policy has no independent emitted Work;
    this is an explicit zero-work obligation to check when binding official cost.
    Missing compute inside an active actor is an error, not discarded metadata.
    """
    semantic = source_dag.bundle.semantic
    index = SourceSemanticIndex(semantic)
    resolver = (
        index.quantity_resolver or WorkloadValueResolver(semantic)
    ).at_axis_values(dict(synchronization.cta_coordinates))
    domains = {d.actor_id: d for d in synchronization.actor_domains}
    by_phase = defaultdict(list)
    for instance in projection.instances:
        if instance.kind != "generation":
            by_phase[instance.source_phase_id].append(instance.id)
    instances = list(projection.instances)
    edges = list(projection.edges)
    coverage = []
    additions = []
    for phase in source_dag.graph.phases:
        if by_phase[phase.id]:
            coverage.append(
                SourcePhaseCoverage(
                    phase.id,
                    "event_instances",
                    tuple(by_phase[phase.id]),
                    phase.semantic_region_ids,
                )
            )
            continue
        if len(phase.semantic_region_ids) != 1:
            raise ValueError(f"uncovered_multi_region_phase:{phase.id}")
        region_id = phase.semantic_region_ids[0]
        region = index.regions[region_id]
        zero_axes = tuple(
            index.regions[r].loop_axis_id
            for r in index.ancestor_ids[region_id]
            if r != region_id
            and index.regions[r].loop_axis_id in index.axes
            and index.axes[index.regions[r].loop_axis_id].extent == 0
        )
        if zero_axes:
            coverage.append(
                SourcePhaseCoverage(phase.id, "zero_trip_body", (), zero_axes)
            )
            continue
        domain = domains.get(phase.actor_id)
        query = (
            resolver
            if domain is None
            else resolver.at_axis_values(
                dict(zip(domain.axis_ids, domain.participating_coordinates[0]))
            )
        )
        inactive = []
        for expression, expected in index.branch_conditions[region_id]:
            truth = query.evaluate(expression, region_id).exact
            if type(truth) in (bool, int) and bool(truth) != expected:
                inactive.append(expression)
        if inactive:
            coverage.append(
                SourcePhaseCoverage(phase.id, "constant_inactive", (), tuple(inactive))
            )
            continue
        if region.operation_id:
            if phase.actor_id != "actor:generic" or index.branch_conditions[region_id]:
                raise ValueError(f"active_operation_missing_events:{phase.id}")
            if any(
                index.regions[r].loop_axis_id in index.axes
                and index.axes[index.regions[r].loop_axis_id].kind
                in {"serial", "unrolled"}
                for r in index.ancestor_ids[region_id]
            ):
                raise ValueError(f"unbound_generic_time_multiplicity:{phase.id}")
            instance = PipelineInstance(
                f"entry:{phase.id}",
                phase.id,
                region.operation_id,
                phase.actor_id,
                "work",
                (),
                (),
                True,
            )
            instances.append(instance)
            additions.append((region_id, instance))
            coverage.append(
                SourcePhaseCoverage(
                    phase.id,
                    "source_entry_operation",
                    (instance.id,),
                    (region_id, region.operation_id),
                )
            )
        else:
            # Value-derived loop bounds and source guards are retained as facts.
            # Cost binding must confirm zero Timing before accepting this disposition.
            coverage.append(
                SourcePhaseCoverage(
                    phase.id, "requires_zero_work_metadata", (), (region_id,)
                )
            )
    original = tuple(projection.instances)
    for region_id, addition in additions:
        for peer_region, peer in additions:
            if semantic_region_precedes(semantic.regions, peer_region, region_id):
                edges.append(
                    PipelineInstanceEdge(
                        peer.id,
                        "done",
                        addition.id,
                        "source_entry_order",
                        (peer_region, region_id),
                    )
                )
        for domain in synchronization.actor_domains:
            actor_nodes = [n for n in original if n.actor_id == domain.actor_id]
            if not actor_nodes:
                continue
            first = actor_nodes[0]
            first_action = next(
                a
                for a in synchronization.actions
                if a.source_fact_id == first.source_fact_id
                and a.actor_id == first.actor_id
            )
            if not semantic_region_precedes(
                semantic.regions, region_id, first_action.region_id
            ):
                raise ValueError(
                    f"generic_operation_not_proved_entry:{addition.source_fact_id}"
                )
            edges.append(
                PipelineInstanceEdge(
                    addition.id,
                    "done",
                    first.id,
                    "source_dominating_entry",
                    (region_id, first_action.region_id),
                )
            )
    return replace(projection, instances=tuple(instances), edges=tuple(edges)), tuple(
        coverage
    )
