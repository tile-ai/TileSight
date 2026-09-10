"""Source-level asynchronous event contracts; no costs or execution trace.

Finite expansion proves barrier generations and actor-local progress. It does
not concatenate different actors and is not a substitute for periodic lowering.
All identities below refer to the bound semantic bundle, never kernel names.
"""

from collections import defaultdict
from dataclasses import dataclass, fields, is_dataclass
from graphlib import CycleError, TopologicalSorter
from types import UnionType
from typing import get_args, get_origin

from .branch_partition import (
    infer_warp_specialized_partitions,
    prove_thread_coordinates,
)
from .contracts import content_digest
from .semantic_callees import resolve_call_surface
from .source_semantics import SourceSemanticIndex
from .workload_values import WorkloadValueResolver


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

    def payload(self):
        from .vnext_codec import _encode

        return _encode(self)

    @classmethod
    def from_payload(cls, payload):
        from .vnext_codec import _decode

        classes = (
            cls,
            BarrierContract,
            ActorThreadDomain,
            SyncAction,
            PipelineEvent,
            BarrierGeneration,
            CompletionConstraint,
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
        if g.status == "complete":
            if g.release_event_id not in events:
                raise ValueError("completed generation lacks release")
            if not g.bootstrap_source_ids:
                if (
                    sum(
                        len(domains[a].participating_coordinates)
                        for a in g.contributor_domain_ids
                    )
                    != g.expected_arrivals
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


class _Builder:
    def __init__(self, source, cta_coordinates, max_events):
        self.source = source
        self.semantic = source.bundle.semantic
        self.graph = source.graph
        self.index = SourceSemanticIndex(self.semantic)
        self.resolver = self.index.quantity_resolver or WorkloadValueResolver(
            self.semantic
        )
        self.regions = self.index.regions
        self.ops = {o.id: o for o in self.semantic.operations}
        self.controls = self.index.controls
        self.phases_by_region = defaultdict(list)
        for p in self.graph.phases:
            for r in p.semantic_region_ids:
                self.phases_by_region[r].append(p)
        block_axes = [a for a in self.semantic.axes if a.kind == "block_binding"]
        supplied = dict(cta_coordinates or {})
        if set(supplied) - {a.id for a in block_axes}:
            raise ValueError("CTA coordinates must use block axis IDs")
        self.cta = {
            a.id: supplied.get(a.id, a.source.details.get("axis_min", 0))
            for a in block_axes
        }
        self.resolver = self.resolver.at_axis_values(self.cta)
        self.contracts = []
        self.domains = []
        self.actions = []
        self.events = []
        self.constraints = []
        self.unresolved = []
        self.dispositions = {}
        self.groups = {}
        self.max_events = max_events
        self.expansion_complete = True
        self.visited = set()

    def exact(self, expr, region, coordinates):
        value = self.resolver.at_axis_values(coordinates).evaluate(expr, region).exact
        if type(value) not in (int, bool, str):
            raise ValueError(f"sync_value_unresolved:{expr}:{region}")
        return value

    def event(self, action, endpoint):
        if len(self.events) >= self.max_events:
            raise ValueError("finite_synchronization_event_limit")
        event = PipelineEvent(
            f"{action.id}.{endpoint}",
            action.source_fact_id,
            action.phase_id,
            action.actor_id,
            endpoint,
            action.iteration_coordinates,
            action.evidence_ids,
        )
        self.events.append(event)
        return event.event_id

    def edge(self, source, target, reason, evidence=()):
        if source is not None:
            self.constraints.append(
                CompletionConstraint(source, target, reason, tuple(evidence))
            )

    def group(self, identity, slot, number, expected):
        key = (identity, slot, number)
        if key not in self.groups:
            self.groups[key] = {
                "expected": expected,
                "arrivals": [],
                "completions": [],
                "waits": [],
                "domains": [],
                "bootstrap": [],
            }
        result = self.groups[key]
        if result["expected"] != expected:
            raise ValueError(f"barrier_count_conflict:{identity}")
        return result

    def barrier_handle(self, expression_id, region, coordinates):
        expr = self.index.expressions[expression_id]
        access = self.index.accesses.get(expr.access_leaf_id)
        if access is None or len(access.index_root_ids) != 1:
            raise ValueError(f"invalid_barrier_handle:{expression_id}")
        slot = self.exact(access.index_root_ids[0], region, coordinates)
        return access.buffer_id, slot

    def expected(self, identity, slot):
        contract = next(
            (c for c in self.contracts if c.barrier_buffer_id == identity), None
        )
        if (
            contract is None
            or type(slot) is not int
            or not 0 <= slot < len(contract.expected_arrivals_by_slot)
        ):
            raise ValueError(f"missing_barrier_contract:{identity}:{slot}")
        return contract.expected_arrivals_by_slot[slot]

    def collect_contracts(self):
        for ann in self.semantic.annotations:
            if ann.key != "tilelang.barrier_init.v1":
                continue
            if len(ann.target_fact_ids) != 1:
                raise ValueError("invalid_barrier_init_target")
            counts = tuple(
                self.exact(e, self.semantic.root_region_id, {})
                for e in ann.value_expr_ids
            )
            if not counts or any(type(n) is not int or n <= 0 for n in counts):
                raise ValueError("invalid_barrier_arrival_counts")
            self.contracts.append(
                BarrierContract(
                    self.semantic.root_region_id, ann.target_fact_ids[0], counts, ann.id
                )
            )

    def walk(self, region_id, actor, coordinates):
        region = self.regions[region_id]
        control = self.controls.get(region.control_id)
        if control and control.kind == "conditional_branch":
            domain = next(d for d in self.domains if d.actor_id == actor)
            axes = self.index.values.bound_axis_ids((control.condition_expr_id,))
            if axes.intersection(domain.axis_ids):
                results = {
                    self.exact(
                        control.condition_expr_id,
                        region_id,
                        {**coordinates, **dict(zip(domain.axis_ids, lane))},
                    )
                    for lane in domain.participating_coordinates
                }
                if len(results) != 1:
                    raise ValueError(f"nonuniform_actor_branch:{control.id}")
            value = self.exact(control.condition_expr_id, region_id, coordinates)
            target = control.true_region_id if value else control.false_region_id
            self.dispositions[control.id] = "evaluated_branch"
            if target:
                yield from self.walk(target, actor, coordinates)
            return
        axis = self.index.axes.get(region.loop_axis_id)
        if axis and axis.kind in {"serial", "unrolled"}:
            if (
                type(axis.extent) is not int
                or type(axis.source.details.get("axis_min")) is not int
            ):
                raise ValueError(f"unresolved_time_axis:{axis.id}")
            for value in range(
                axis.source.details["axis_min"],
                axis.source.details["axis_min"] + axis.extent,
            ):
                for child in region.child_ids:
                    yield from self.walk(child, actor, {**coordinates, axis.id: value})
            return
        # Spatial tile axes are workload multiplicity, not sequential event instances.
        for phase in self.phases_by_region[region_id]:
            if phase.actor_id != actor:
                continue
            fact = region.operation_id or region.control_id
            if fact is None:
                continue  # Loop bound/query facts do not issue GPU operations.
            key = (phase.id, tuple(sorted(coordinates.items())))
            if key in self.visited:
                continue
            self.visited.add(key)
            yield phase, fact, region_id, coordinates
        for child in region.child_ids:
            yield from self.walk(child, actor, coordinates)

    def actor(self, partition):
        thread_axes = tuple(a for a in self.semantic.axes if a.kind == "thread_binding")
        control = self.controls[partition.control_fact_id]
        members = prove_thread_coordinates(
            thread_axes, control.condition_expr_id, control.region_id, self.resolver
        )
        if members is None:
            raise ValueError(f"unproved_actor_participants:{partition.actor_key}")
        if partition.side == "false":
            from itertools import product

            whole = product(
                *(
                    range(
                        a.source.details["axis_min"],
                        a.source.details["axis_min"] + a.extent,
                    )
                    for a in thread_axes
                )
            )
            members = tuple(x for x in whole if x not in set(members))
        if not members:
            return
        domain = ActorThreadDomain(
            partition.actor_key,
            tuple(a.id for a in thread_axes),
            members,
            partition.evidence_ids,
        )
        self.domains.append(domain)
        lane = dict(zip(domain.axis_ids, members[0]))
        previous = None
        pending_groups = []
        pending_transfers = defaultdict(list)
        arrivals = defaultdict(int)
        waits = {}
        for phase, fact_id, region, coordinates in self.walk(
            partition.region_id, domain.actor_id, lane
        ):
            op = self.ops.get(fact_id)
            control = self.controls.get(fact_id)
            identity = op.call_identity if op else control.control_identity
            surface = resolve_call_surface(identity or "")
            protocol = surface.synchronization_protocol if surface else "synchronous"
            tokens = control.token_expr_ids if control else ()
            barrier, slot, parity, expected, limit = None, None, None, None, None
            contribution = 0
            if protocol in {"mbarrier_arrive", "mbarrier_wait"}:
                barrier, slot = self.barrier_handle(tokens[0], region, coordinates)
                expected = self.expected(barrier, slot)
                if protocol == "mbarrier_wait":
                    parity = self.exact(tokens[1], region, coordinates)
                    if type(parity) is not int or parity not in (0, 1):
                        raise ValueError("invalid_barrier_parity")
                else:
                    contribution = len(members)
            elif protocol in {"named_arrive", "storage_sync"}:
                named_tokens = tokens[1:] if protocol == "storage_sync" else tokens
                if len(named_tokens) != 2:
                    raise ValueError(f"unsupported_storage_sync_contract:{fact_id}")
                bid, expected = (
                    self.exact(t, region, coordinates) for t in named_tokens
                )
                if type(bid) is not int or type(expected) is not int or expected <= 0:
                    raise ValueError("invalid_named_barrier_contract")
                barrier, slot, contribution = f"named:{bid}", 0, len(members)
            elif protocol == "wgmma_wait_group":
                limit = self.exact(tokens[0], region, coordinates)
                if type(limit) is not int or limit < 0:
                    raise ValueError("invalid_wgmma_pending_limit")
            elif protocol == "tma_submit":
                args = [
                    a
                    for a in op.primitive_payload.arguments
                    if a.role == "synchronization"
                ]
                if (
                    len(args) != 1
                    or len(args[0].semantic_fact_ids) != 1
                    or len(args[0].value_expr_ids) != 1
                ):
                    raise ValueError(f"missing_tma_completion_barrier:{fact_id}")
                barrier = args[0].semantic_fact_ids[0]
                slot = self.exact(args[0].value_expr_ids[0], region, coordinates)
                expected = self.expected(barrier, slot)
            iteration = tuple(
                sorted((a, v) for a, v in coordinates.items() if a not in lane)
            )
            aid = f"sync:{content_digest((fact_id, domain.actor_id, iteration))[:24]}"
            action = SyncAction(
                aid,
                fact_id,
                phase.id,
                domain.actor_id,
                region,
                protocol,
                barrier,
                slot,
                parity,
                contribution,
                expected,
                limit,
                iteration,
                (fact_id, region, *(tokens or ())),
            )
            self.actions.append(action)
            self.dispositions[fact_id] = "event_instances"
            waiting = protocol in {"mbarrier_wait", "storage_sync", "wgmma_wait_group"}
            start = self.event(action, "wait_entry" if waiting else "issue")
            done = self.event(action, "release" if waiting else "completion")
            self.edge(previous, start, "actor_local_advance", (fact_id,))
            self.edge(start, done, "action_lifecycle", (fact_id,))
            previous = done
            if protocol in {
                "wgmma_submit_group",
                "tma_submit",
                "named_arrive",
                "mbarrier_arrive",
            }:
                previous = start
            if protocol == "wgmma_submit_group":
                pending_groups.append(done)
            elif protocol == "wgmma_wait_group":
                completed = max(0, len(pending_groups) - limit)
                for completion in pending_groups[:completed]:
                    self.edge(completion, done, "wgmma_group_wait", (fact_id,))
                del pending_groups[:completed]
            elif protocol == "tma_submit":
                pending_transfers[(barrier, slot)].append(done)
            elif protocol in {"mbarrier_arrive", "named_arrive", "storage_sync"}:
                key = (barrier, slot)
                number = arrivals[key]
                arrivals[key] += 1
                group = self.group(barrier, slot, number, expected)
                group["arrivals"].append(start)
                group["domains"].append(domain.actor_id)
                group["completions"].extend(pending_transfers.pop(key, ()))
                if protocol == "storage_sync":
                    group["waits"].append((start, done))
            elif protocol == "mbarrier_wait":
                key = (barrier, slot)
                number = waits[key] + 1 if key in waits else (-1 if parity == 1 else 0)
                if number % 2 != parity:
                    raise ValueError(f"inconsistent_barrier_generation:{fact_id}")
                waits[key] = number
                group = self.group(barrier, slot, number, expected)
                group["waits"].append((start, done))
                if number == -1:
                    contract = next(
                        c for c in self.contracts if c.barrier_buffer_id == barrier
                    )
                    group["bootstrap"].append(contract.source_annotation_id)
        if pending_groups:
            self.unresolved.append(f"unwaited_async_groups:{domain.actor_id}")
        if pending_transfers:
            self.unresolved.append(f"unarrived_tma_transactions:{domain.actor_id}")

    def finish(self):
        generations = []
        domains = {d.actor_id: d for d in self.domains}
        event_by_id = {e.event_id: e for e in self.events}
        for (barrier, slot, number), g in sorted(self.groups.items()):
            gid = f"generation:{content_digest((barrier, slot, number))[:24]}"
            contributors = [
                set(domains[a].participating_coordinates) for a in g["domains"]
            ]
            overlap = any(
                a & b for i, a in enumerate(contributors) for b in contributors[i + 1 :]
            )
            count = sum(map(len, contributors))
            complete = bool(g["bootstrap"]) or (not overlap and count == g["expected"])
            unused = (
                self.expansion_complete
                and not g["waits"]
                and not g["completions"]
                and not overlap
                and 0 < count < g["expected"]
            )
            status = (
                "complete" if complete else "unused_partial" if unused else "incomplete"
            )
            release = None
            if complete:
                reference = event_by_id[
                    (g["arrivals"] or [a for a, _ in g["waits"]])[0]
                ]
                release = gid + ".release"
                self.events.append(
                    PipelineEvent(
                        release,
                        reference.source_fact_id,
                        reference.source_phase_id,
                        "cta.join",
                        "release",
                        reference.iteration_coordinates,
                        tuple(dict.fromkeys(g["bootstrap"] or g["arrivals"])),
                    )
                )
                for event in (*g["arrivals"], *g["completions"]):
                    self.edge(event, release, "barrier_generation_and_join", (barrier,))
                for _entry, wait_release in g["waits"]:
                    self.edge(release, wait_release, "barrier_wait_release", (barrier,))
            elif not unused:
                self.unresolved.append(
                    f"barrier_generation_incomplete:{barrier}:{slot}:{number}:"
                    f"arrivals={count}/{g['expected']}:overlap={overlap}"
                )
            generations.append(
                BarrierGeneration(
                    gid,
                    self.semantic.root_region_id,
                    barrier,
                    slot,
                    number,
                    number % 2,
                    g["expected"],
                    tuple(g["arrivals"]),
                    tuple(g["domains"]),
                    tuple(g["completions"]),
                    tuple(a for a, _ in g["waits"]),
                    release,
                    tuple(dict.fromkeys(g["bootstrap"])),
                    status,
                )
            )
        for fact in (*self.semantic.operations, *self.semantic.controls):
            self.dispositions.setdefault(
                fact.id, "outside_expanded_actor_or_inactive_region"
            )
        if _has_cycle(self.events, self.constraints):
            self.unresolved.append("synchronization_event_cycle")
        result = SourceSynchronizationPlan(
            content_digest(self.semantic),
            content_digest(self.graph),
            tuple(sorted(self.cta.items())),
            self.expansion_complete,
            tuple(self.contracts),
            tuple(self.domains),
            tuple(self.actions),
            tuple(self.events),
            tuple(generations),
            tuple(self.constraints),
            tuple(sorted(self.dispositions.items())),
            tuple(sorted(set(self.unresolved))),
            (
                "source CTA participants; no physical warp assignment",
                "allocated mbarriers begin at phase zero",
                "TileLang 0.1.12 explicit WGMMA tile-op commits one asynchronous group",
                "finite event proof; no latency or periodic projection",
            ),
            "incomplete" if self.unresolved else "complete",
        )
        validate_synchronization_plan(result)
        return result


def build_source_synchronization_plan(
    source_dag, *, cta_coordinates=None, max_events=100000
):
    """Interpret the bound source graph for one explicit source CTA coordinate.

    No timing fallback is authorized by this result. Stage 3 must project event
    endpoints and data versions together, not union static phase dependencies.
    Unsupported value/control protocols retain an incomplete result and reason.
    """
    builder = _Builder(source_dag, cta_coordinates, max_events)
    try:
        builder.collect_contracts()
        partitions = infer_warp_specialized_partitions(builder.semantic)
        if not partitions:
            builder.unresolved.append("explicit_thread_partitions_not_proved")
        for partition in partitions:
            builder.actor(partition)
    except ValueError as exc:
        builder.expansion_complete = False
        builder.unresolved.append(str(exc))
    return builder.finish()


def asynchronous_source_requirements(source_dag):
    """Return explicit operations and their source synchronization controls.

    This is a transition coverage contract for the existing reviewed periodic
    projector, not recognition of an application or a newly inferred pipeline.
    """
    semantic = source_dag.bundle.semantic
    operations = []
    for op in semantic.operations:
        surface = resolve_call_surface(op.call_identity or "")
        if surface and surface.synchronization_protocol in {
            "tma_submit",
            "wgmma_submit_group",
        }:
            operations.append(op)
    if not operations:
        return ()
    controls = []
    for control in semantic.controls:
        surface = resolve_call_surface(control.control_identity or "")
        if surface and "sync" in surface.effect_set:
            controls.append(control)
    return tuple((x.id, x.region_id) for x in (*operations, *controls))


def existing_periodic_async_coverage(source_dag):
    """Prove all async/synchronization sources lie in existing periodic loops.

    Annotation validity is established by the bundle validator. Completion of a
    newly supplied periodic result alone is not coverage of the source program.
    """
    index = SourceSemanticIndex(source_dag.bundle.semantic)
    roots = [
        index.loops[lid].region_id
        for a in source_dag.graph.periodic_annotations
        for lid in a.semantic_loop_ids
        if lid in index.loops
    ]
    return tuple(
        fid
        for fid, region in asynchronous_source_requirements(source_dag)
        if not any(index.descendant(region, root) for root in roots)
    )


def periodic_source_context_digest(
    source_dag, parameters=None, shapes=None, scalars=None
):
    """Identity of the exact source and cost context consumed by the projector."""
    return content_digest(
        (
            source_dag.bundle.semantic,
            source_dag.graph,
            parameters or {},
            shapes or {},
            scalars or {},
        )
    )
