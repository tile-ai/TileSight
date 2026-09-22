"""Synchronization records with pure type/reference/graph validation."""
from dataclasses import dataclass, fields, is_dataclass
from graphlib import CycleError, TopologicalSorter
from types import UnionType
from typing import get_args, get_origin
from .finite_state import FiniteScalarWrite, FiniteStatePoint
from .iteration import InactiveRegionVisit, LoopVisit
from .transfer_modeling import TransferModelingPlan, TransferModelingSelection, WaitPublicationPolicy, PARTITION_WAIT_PUBLICATION_RULE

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


def is_warp_aligned_actor_domain(domain, axis_id):
    """Check a one-dimensional contiguous warp group, not its semantic binding."""
    if axis_id not in domain.axis_ids or len(set(domain.axis_ids)) != len(domain.axis_ids):
        return False
    index = domain.axis_ids.index(axis_id)
    points = domain.participating_coordinates
    if (not points or len(points) % 32 or len(set(points)) != len(points)
            or any(len(p) != len(domain.axis_ids) or any(type(v) is not int for v in p)
                   or any(v != 0 for i, v in enumerate(p) if i != index) for p in points)):
        return False
    values = sorted(p[index] for p in points)
    return values[0] >= 0 and values[0] % 32 == 0 and values == list(range(values[0], values[0] + len(values)))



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
    # TMA may bundle one elected-lane arrival while the tile operation belongs
    # to the entire actor. Coordinates are a representative, not a traced lane.
    arrival_participating_coordinates: tuple[tuple[int, ...], ...] = ()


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
class NamedBarrierSearchStats:
    """Bounded finite protocol search diagnostics, not execution or cost data."""

    explored_states: int
    peak_pending_states: int
    terminal_states: int
    max_states: int


def is_named_barrier_action(action):
    """Canonical named identity AND protocol kind; never classify by kind alone."""
    identity = action.barrier_identity
    if action.kind not in {"named_arrive", "storage_sync"} or type(identity) is not str:
        return False
    if not identity.startswith("named:"):
        return False
    try:
        return identity == f"named:{int(identity.removeprefix('named:'))}"
    except ValueError:
        return False


def named_generation_reset_error(events, constraints, generations):
    """Pure graph certificate: every later arrival follows the prior reset."""
    predecessors = {e.event_id: set() for e in events}
    for edge in constraints:
        predecessors[edge.target_event_id].add(edge.source_event_id)
    try:
        order = tuple(TopologicalSorter(predecessors).static_order())
    except CycleError:
        return "named_barrier_generation_event_cycle"
    releases = {g.release_event_id: 1 << i for i, g in enumerate(generations) if g.release_event_id}
    ancestry = {}
    for event in order:
        value = releases.get(event, 0)
        for previous in predecessors[event]:
            value |= ancestry[previous]
        ancestry[event] = value
    by_key = {(g.barrier_identity, g.slot, g.generation_number): g for g in generations}
    for group in generations:
        if group.generation_number == 0:
            continue
        previous = by_key.get((group.barrier_identity, group.slot, group.generation_number - 1))
        bit = 0 if previous is None else releases.get(previous.release_event_id, 0)
        if not bit or any(not ancestry[event] & bit for event in group.arrival_event_ids):
            return f"named_barrier_reset_order_unproved:{group.barrier_identity}:{group.slot}:{group.generation_number}"
    return None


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
    loop_visits: tuple[LoopVisit, ...] = ()
    quantity_context_digest: str | None = None
    named_barrier_search: NamedBarrierSearchStats | None = None
    entered_regions: tuple[tuple[str, str], ...] = ()
    inactive_region_visits: tuple[InactiveRegionVisit, ...] = ()
    transfer_modeling: TransferModelingPlan | None = None

    def payload(self):
        from ..codec.vnext import _encode

        payload = _encode(self)
        if self.transfer_modeling is None:
            payload.pop("transfer_modeling")
        elif self.transfer_modeling.schema_version == "source-transfer-modeling/v1":
            payload["transfer_modeling"].pop("wait_publication_policy")
        if not self.loop_visits and self.quantity_context_digest is None:
            # Optional contextual proof does not change legacy fixed-loop payloads.
            payload.pop("loop_visits")
            payload.pop("quantity_context_digest")
        if self.named_barrier_search is None:
            payload.pop("named_barrier_search")
        if not self.entered_regions and not self.inactive_region_visits:
            payload.pop("entered_regions")
            payload.pop("inactive_region_visits")
        return payload

    @classmethod
    def from_payload(cls, payload):
        from ..codec.vnext import _decode

        payload = dict(payload)
        payload.setdefault("state_writes", [])
        payload.setdefault("state_points", [])
        payload.setdefault("loop_visits", [])
        payload.setdefault("quantity_context_digest", None)
        payload.setdefault("named_barrier_search", None)
        payload.setdefault("entered_regions", [])
        payload.setdefault("inactive_region_visits", [])
        payload.setdefault("transfer_modeling", None)
        transfer = payload["transfer_modeling"]
        if type(transfer) is dict and transfer.get("schema_version") == "source-transfer-modeling/v1":
            payload["transfer_modeling"] = {"wait_publication_policy": None, **transfer}
        if type(payload.get("actions")) is list:
            payload["actions"] = [dict(a, participating_coordinates=a.get("participating_coordinates", []),
                                      arrival_participating_coordinates=a.get("arrival_participating_coordinates", []))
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
            LoopVisit,
            NamedBarrierSearchStats,
            InactiveRegionVisit,
            TransferModelingPlan,
            TransferModelingSelection,
            WaitPublicationPolicy,
        )
        result = _decode(payload, {t.__name__: t for t in classes})
        if type(result) is not cls:
            raise TypeError("expected SourceSynchronizationPlan")
        validate_synchronization_plan(result)
        return result


def validate_synchronization_plan(plan):
    """Validate endpoint closure and AND joins without accepting stale proof."""
    _validate_record_types(plan)
    selections = {}
    selection_digest = None
    if plan.transfer_modeling is not None:
        choice = plan.transfer_modeling
        if choice.semantic_digest != plan.semantic_digest or choice.bound_schedule_digest != plan.bound_schedule_digest:
            raise ValueError("synchronization transfer modeling identity mismatch")
        selections = {s.operation_id: s for s in choice.selections}
        selection_digest = choice.digest()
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
    for visit in plan.loop_visits:
        if (visit.actor_id not in domains or visit.cta_coordinates != plan.cta_coordinates
                or not 0 <= visit.state_sequence <= sequences.get(visit.actor_id, 0)):
            raise ValueError("invalid contextual loop visit identity/state")
    if (len(set(plan.entered_regions)) != len(plan.entered_regions)
            or any(actor not in domains for actor, _ in plan.entered_regions)):
        raise ValueError("invalid entered region actor/identity")
    for skip in plan.inactive_region_visits:
        domain = domains.get(skip.actor_id)
        if (domain is None or skip.cta_coordinates != plan.cta_coordinates
                or not 0 <= skip.state_sequence <= sequences.get(skip.actor_id, 0)
                or not skip.participant_coordinates
                or len(set(skip.participant_coordinates)) != len(skip.participant_coordinates)
                or not set(skip.participant_coordinates).issubset(domain.participating_coordinates)):
            raise ValueError("invalid inactive region identity/state/participants")
        if skip.loop_visit_index is not None:
            if not 0 <= skip.loop_visit_index < len(plan.loop_visits):
                raise ValueError("inactive region loop visit missing")
            visit = plan.loop_visits[skip.loop_visit_index]
            if visit.actor_id != skip.actor_id:
                raise ValueError("inactive region loop actor mismatch")
            if skip.reason == "zero_trip" and (
                visit.trip_count != 0 or skip.cause_fact_id != visit.loop_id
            ):
                raise ValueError("inactive zero trip disagrees with loop visit")
            if skip.omitted_iteration_range is not None and (
                visit.exit_control_id != skip.cause_fact_id
                or visit.exit_iteration_coordinate is None
                or skip.omitted_iteration_range != (
                    visit.exit_iteration_coordinate + 1, visit.start + visit.trip_count)
            ):
                raise ValueError("inactive future iterations disagree with loop exit")
    if len(actions) != len(plan.actions):
        raise ValueError("duplicate synchronization action")
    action_by_event = {}
    for action in plan.actions:
        selection = selections.get(action.source_fact_id)
        if selection is None and any(e.startswith("transfer-selection:") for e in action.evidence_ids):
            raise ValueError("synchronization transfer selection record missing")
        if selection is not None:
            expected_kind = "cp_async_issue" if selection.transport == "cp_async" else "tma_submit"
            if (selection.status != "selected" or action.kind != expected_kind
                    or (selection.bundled_arrival != bool(action.arrival_participating_coordinates))
                    or "transfer-selection:" + selection_digest not in action.evidence_ids):
                raise ValueError("synchronization transfer modeling action mismatch")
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
        elected = action.arrival_participating_coordinates
        if elected:
            if (action.kind != "tma_submit" or len(elected) != 1
                    or action.contribution_count != 1 or action.expected_arrivals != 1
                    or not set(elected).issubset(participants)):
                raise ValueError("invalid elected TMA arrival contribution")
        elif action.kind == "tma_submit" and action.contribution_count:
            raise ValueError("TMA arrival has no elected participant evidence")
        for endpoint in ("issue", "completion", "wait_entry", "release"):
            action_by_event[action.id + "." + endpoint] = action
    point_ids = set()
    for edge in plan.constraints:
        if edge.reason not in {"compiler_actor_wait_publication", "compiler_full_cta_wait_publication"}:
            continue
        origin, target = action_by_event.get(edge.source_event_id), action_by_event.get(edge.target_event_id)
        policy = plan.transfer_modeling.wait_publication_policy if plan.transfer_modeling else None
        if (origin is None or target is None or origin.actor_id != target.actor_id
                or origin.kind != "cp_async_issue" or target.kind != "cp_async_wait_group"
                or events[edge.source_event_id].endpoint != "completion"
                or events[edge.target_event_id].endpoint != "release"
                or policy is None
                or target.source_fact_id not in policy.eligible_control_ids
                or not set(policy.evidence_ids) <= set(target.evidence_ids)
                or not set(policy.evidence_ids) <= set(edge.evidence_ids)):
            raise ValueError("invalid compiler actor publication identity")
        if edge.reason == "compiler_full_cta_wait_publication":
            if target.actor_id != "actor:generic":
                raise ValueError("compiler full CTA publication requires generic actor")
            continue
        if policy.rule_id != PARTITION_WAIT_PUBLICATION_RULE or target.actor_id == "actor:generic":
            raise ValueError("compiler actor publication requires partition rule and actor")
        axis_ids = [e.removeprefix("compiler-publication-thread-axis:") for e in target.evidence_ids
                    if e.startswith("compiler-publication-thread-axis:")]
        domain = domains[target.actor_id]
        if (len(axis_ids) != 1 or target.participating_coordinates != domain.participating_coordinates
                or not is_warp_aligned_actor_domain(domain, axis_ids[0])):
            raise ValueError("invalid compiler actor publication domain")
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
    named_owners, named_generations = {}, []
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
        named = bool(arrivals) and all(is_named_barrier_action(a) for a in arrivals)
        if named:
            named_generations.append(g)
            if plan.synchronization_status == "complete" and g.status == "incomplete":
                raise ValueError("complete synchronization contains an incomplete named generation")
            if (len(set(g.arrival_event_ids)) != len(g.arrival_event_ids)
                    or len(set(g.waiting_event_ids)) != len(g.waiting_event_ids)
                    or g.generation_number < 0 or g.bootstrap_source_ids or g.async_completion_event_ids):
                raise ValueError("named generation has duplicate or non-named contributions")
            for event, action in zip(g.arrival_event_ids, arrivals):
                expected_endpoint = ".wait_entry" if action.kind == "storage_sync" else ".issue"
                if (event != action.id + expected_endpoint
                        or action.barrier_identity != g.barrier_identity or action.slot != g.slot
                        or action.expected_arrivals != g.expected_arrivals
                        or event in named_owners):
                    raise ValueError("named generation occurrence identity/count mismatch")
                named_owners[event] = g.generation_id
            if set(g.waiting_event_ids) != {a.id + ".wait_entry" for a in arrivals if a.kind == "storage_sync"}:
                raise ValueError("named generation wait membership mismatch")
        elif any(is_named_barrier_action(a) for a in arrivals):
            raise ValueError("generation mixes named and non-named protocols")
        contributors = [set(a.arrival_participating_coordinates or a.participating_coordinates or domains[a.actor_id].participating_coordinates)
                        for a in arrivals]
        overlap = any(a & b for i, a in enumerate(contributors) for b in contributors[i + 1:])
        if g.status == "complete":
            if g.release_event_id not in events:
                raise ValueError("completed generation lacks release")
            if not g.bootstrap_source_ids:
                if (
                    (overlap and not named) or sum(map(len, contributors)) != g.expected_arrivals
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
                or named and not 0 < sum(a.contribution_count for a in arrivals) < g.expected_arrivals
            ):
                raise ValueError(
                    "unused partial generation is not a proved unused notification"
                )
        elif g.status != "incomplete":
            raise ValueError("unknown barrier generation status")
    if plan.named_barrier_search is not None:
        stats = plan.named_barrier_search
        if (stats.max_states < 1 or not 0 <= stats.explored_states <= stats.max_states
                or not 0 <= stats.peak_pending_states <= stats.max_states
                or not 0 <= stats.terminal_states <= stats.explored_states):
            raise ValueError("invalid named barrier search statistics")
    if plan.synchronization_status == "complete" and any(
        a.id + (".wait_entry" if a.kind == "storage_sync" else ".issue") not in named_owners
        for a in plan.actions if is_named_barrier_action(a)
    ):
        raise ValueError("complete synchronization omits a named occurrence")
    if named_generations:
        reset_error = named_generation_reset_error(plan.events, plan.constraints, named_generations)
        if reset_error:
            raise ValueError(reset_error)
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

