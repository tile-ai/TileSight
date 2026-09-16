"""Synchronization records with pure type/reference/graph validation."""
from dataclasses import dataclass, fields, is_dataclass
from graphlib import CycleError, TopologicalSorter
from types import UnionType
from typing import get_args, get_origin
from .finite_state import FiniteScalarWrite, FiniteStatePoint

@dataclass(frozen=True)
class BarrierContract:
    """Source allocation and expected thread arrivals, ordered by slot."""

    cta_scope_id: str
    barrier_buffer_id: str
    expected_arrivals_by_slot: tuple[int, ...]
    source_annotation_id: str


@dataclass(frozen=True)
class ActorThreadDomain:
    """Proved source participants; not compiler-assigned warps."""

    actor_id: str
    axis_ids: tuple[str, ...]
    participating_coordinates: tuple[tuple[int, ...], ...]
    evidence_ids: tuple[str, ...]



@dataclass(frozen=True)
class SyncAction:
    """One dynamic source action and its protocol arguments."""

    id: str
    source_fact_id: str
    phase_id: str
    actor_id: str
    region_id: str
    kind: str
    barrier_identity: str | None
    slot: int | None
    parity: int | None
    contribution_count: int
    expected_arrivals: int | None
    pending_group_limit: int | None
    iteration_coordinates: tuple[tuple[str, int], ...]
    evidence_ids: tuple[str, ...]
    # Empty only for legacy payloads: then the entire actor domain applies.
    participating_coordinates: tuple[tuple[int, ...], ...] = ()


@dataclass(frozen=True)
class PipelineEvent:
    """Addressable issue/completion/wait entry/release, sharing one workload."""

    event_id: str
    source_fact_id: str
    source_phase_id: str
    actor_id: str
    endpoint: str
    iteration_coordinates: tuple[tuple[str, int], ...]
    evidence_ids: tuple[str, ...]


@dataclass(frozen=True)
class BarrierGeneration:
    """An AND join of thread arrivals and associated asynchronous transfers."""

    generation_id: str
    cta_scope_id: str
    barrier_identity: str
    slot: int
    generation_number: int
    parity: int
    expected_arrivals: int
    arrival_event_ids: tuple[str, ...]
    contributor_domain_ids: tuple[str, ...]
    async_completion_event_ids: tuple[str, ...]
    waiting_event_ids: tuple[str, ...]
    release_event_id: str | None
    bootstrap_source_ids: tuple[str, ...]
    status: str


@dataclass(frozen=True)
class CompletionConstraint:
    """An event-to-event prerequisite, not a measured duration."""

    source_event_id: str
    target_event_id: str
    reason: str
    evidence_ids: tuple[str, ...]


@dataclass(frozen=True)
class SourceSynchronizationPlan:
    """Synchronization proof with independent backend-readiness status."""

    semantic_digest: str
    bound_schedule_digest: str
    cta_coordinates: tuple[tuple[str, int], ...]
    finite_expansion_complete: bool
    contracts: tuple[BarrierContract, ...]
    actor_domains: tuple[ActorThreadDomain, ...]
    actions: tuple[SyncAction, ...]
    events: tuple[PipelineEvent, ...]
    generations: tuple[BarrierGeneration, ...]
    constraints: tuple[CompletionConstraint, ...]
    fact_dispositions: tuple[tuple[str, str], ...]
    unresolved: tuple[str, ...]
    assumptions: tuple[str, ...]
    synchronization_status: str
    backend_projection_status: str = "pending"
    state_writes: tuple[FiniteScalarWrite, ...] = ()
    state_points: tuple[FiniteStatePoint, ...] = ()

    def payload(self):
        from ..codec.vnext import _encode

        return _encode(self)

    @classmethod
    def from_payload(cls, payload):
        from ..codec.vnext import _decode

        payload = dict(payload)
        payload.setdefault("state_writes", [])
        payload.setdefault("state_points", [])
        if type(payload.get("actions")) is list:
            payload["actions"] = [dict(a, participating_coordinates=a.get("participating_coordinates", []))
                                  if type(a) is dict else a for a in payload["actions"]]
        classes = (
            cls,
            BarrierContract,
            ActorThreadDomain,
            SyncAction,
            PipelineEvent,
            BarrierGeneration,
            CompletionConstraint,
            FiniteScalarWrite,
            FiniteStatePoint,
        )
        result = _decode(payload, {t.__name__: t for t in classes})
        if type(result) is not cls:
            raise TypeError("expected SourceSynchronizationPlan")
        validate_synchronization_plan(result)
        return result


def validate_synchronization_plan(plan):
    """Validate endpoint closure and AND joins without accepting stale proof."""
    _validate_record_types(plan)
    events = {e.event_id: e for e in plan.events}
    if len(events) != len(plan.events):
        raise ValueError("duplicate synchronization event")
    allowed = {"issue", "completion", "wait_entry", "release"}
    if any(e.endpoint not in allowed for e in plan.events):
        raise ValueError("unknown synchronization endpoint")
    edges = {(c.source_event_id, c.target_event_id) for c in plan.constraints}
    if any(a not in events or b not in events for a, b in edges):
        raise ValueError("synchronization constraint has missing endpoint")
    domains = {d.actor_id: d for d in plan.actor_domains}
    sequences = {}
    for record in plan.state_writes:
        if (record.actor_id not in domains or record.target_kind not in {"buffer", "definition"}
                or record.sequence != sequences.get(record.actor_id, 0) + 1):
            raise ValueError("invalid finite scalar history identity/order")
        sequences[record.actor_id] = record.sequence
    actions = {a.id: a for a in plan.actions}
    if len(actions) != len(plan.actions):
        raise ValueError("duplicate synchronization action")
    action_by_event = {}
    for action in plan.actions:
        domain = domains.get(action.actor_id)
        if domain is None:
            raise ValueError("action has unknown actor domain")
        participants = action.participating_coordinates or domain.participating_coordinates
        if (len(set(participants)) != len(participants)
                or not set(participants).issubset(domain.participating_coordinates)):
            raise ValueError("action has invalid participant subset")
        if (set(participants) != set(domain.participating_coordinates)
                and action.kind != "mbarrier_arrive"):
            raise ValueError("unsupported partial actor action")
        if action.kind in {"mbarrier_arrive", "named_arrive", "storage_sync", "cp_async_mbarrier_arrive"}:
            if action.contribution_count != len(participants):
                raise ValueError("action arrival contribution mismatch")
        for endpoint in ("issue", "completion", "wait_entry", "release"):
            action_by_event[action.id + "." + endpoint] = action
    point_ids = set()
    for point in plan.state_points:
        action = actions.get(point.action_id)
        if (point.action_id in point_ids or action is None or action.actor_id != point.actor_id
                or not 0 <= point.sequence <= sequences.get(point.actor_id, 0)):
            raise ValueError("invalid finite scalar before-state point")
        point_ids.add(point.action_id)
    release_by_instance = {
        (e.source_fact_id, e.actor_id, e.iteration_coordinates): e.event_id
        for e in plan.events
        if e.endpoint == "release" and e.actor_id != "cta.join"
    }
    if len(release_by_instance) != sum(
        e.endpoint == "release" and e.actor_id != "cta.join" for e in plan.events
    ):
        raise ValueError("wait instance has multiple release events")
    identities = [(g.cta_scope_id, g.barrier_identity, g.slot, g.generation_number)
                  for g in plan.generations]
    if len(identities) != len(set(identities)):
        raise ValueError("duplicate barrier generation identity")
    for g in plan.generations:
        if g.parity != g.generation_number % 2 or g.expected_arrivals <= 0 or g.slot < 0:
            raise ValueError("invalid barrier generation identity/count/parity")
        if any(
            x not in events
            for x in (
                *g.arrival_event_ids,
                *g.async_completion_event_ids,
                *g.waiting_event_ids,
            )
        ):
            raise ValueError("generation has missing event")
        if any(a not in domains for a in g.contributor_domain_ids):
            raise ValueError("generation has unknown participant domain")
        arrivals = [action_by_event.get(e) for e in g.arrival_event_ids]
        if any(a is None for a in arrivals):
            raise ValueError("generation arrival has no action")
        if tuple(a.actor_id for a in arrivals) != g.contributor_domain_ids:
            raise ValueError("generation contributor identities mismatch")
        contributors = [set(a.participating_coordinates or domains[a.actor_id].participating_coordinates)
                        for a in arrivals]
        overlap = any(a & b for i, a in enumerate(contributors) for b in contributors[i + 1:])
        if g.status == "complete":
            if g.release_event_id not in events:
                raise ValueError("completed generation lacks release")
            if not g.bootstrap_source_ids:
                if (
                    overlap or sum(map(len, contributors)) != g.expected_arrivals
                ):
                    raise ValueError("generation arrival count mismatch")
                if any(
                    (x, g.release_event_id) not in edges
                    for x in (*g.arrival_event_ids, *g.async_completion_event_ids)
                ):
                    raise ValueError("generation AND join is incomplete")
            for waiting in g.waiting_event_ids:
                entry = events[waiting]
                if entry.endpoint != "wait_entry":
                    raise ValueError("barrier waiter must reference wait entry")
                release = release_by_instance.get(
                    (entry.source_fact_id, entry.actor_id, entry.iteration_coordinates)
                )
                if release is None or (g.release_event_id, release) not in edges:
                    raise ValueError("generation wait-release edge is incomplete")
        elif g.status == "unused_partial":
            if (
                g.waiting_event_ids
                or g.async_completion_event_ids
                or g.release_event_id is not None
                or not plan.finite_expansion_complete
            ):
                raise ValueError(
                    "unused partial generation is not a proved unused notification"
                )
        elif g.status != "incomplete":
            raise ValueError("unknown barrier generation status")
    if plan.synchronization_status == "complete" and plan.unresolved:
        raise ValueError("complete synchronization contains unresolved facts")
    if plan.synchronization_status == "complete" and _has_cycle(
        plan.events, plan.constraints
    ):
        raise ValueError("complete synchronization contains an event cycle")


def _validate_record_types(value):
    """Strict types for this small public proof contract, including tuple leaves."""

    def matches(item, annotation):
        origin, args = get_origin(annotation), get_args(annotation)
        if origin is UnionType:
            return any(matches(item, t) for t in args)
        if origin is tuple:
            if type(item) is not tuple:
                return False
            if len(args) == 2 and args[1] is Ellipsis:
                return all(matches(x, args[0]) for x in item)
            return len(item) == len(args) and all(
                matches(x, t) for x, t in zip(item, args)
            )
        return type(item) is annotation

    def visit(item):
        if is_dataclass(item):
            for f in fields(item):
                child = getattr(item, f.name)
                if not matches(child, f.type):
                    raise TypeError(f"{type(item).__name__}.{f.name} has invalid type")
                visit(child)
        elif type(item) is tuple:
            for child in item:
                visit(child)

    visit(value)
    if value.synchronization_status not in {"complete", "incomplete"}:
        raise ValueError("unknown synchronization status")
    if value.backend_projection_status != "pending":
        raise ValueError(
            "finite synchronization proof does not authorize a backend projection"
        )


def _has_cycle(events, constraints):
    predecessors = {e.event_id: set() for e in events}
    for edge in constraints:
        predecessors[edge.target_event_id].add(edge.source_event_id)
    try:
        tuple(TopologicalSorter(predecessors).static_order())
    except CycleError:
        return True
    return False

