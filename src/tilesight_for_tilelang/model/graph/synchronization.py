"""Source-level asynchronous event contracts; no costs or execution trace.

Finite expansion proves barrier generations and actor-local progress. It does
not concatenate different actors and is not a substitute for periodic lowering.
All identities below refer to the bound semantic bundle, never kernel names.
"""

from tilesight_for_tilelang.contracts.source.synchronization import BarrierContract, ActorThreadDomain, SyncAction, PipelineEvent, BarrierGeneration, CompletionConstraint, SourceSynchronizationPlan, validate_synchronization_plan, _validate_record_types, _has_cycle
from collections import defaultdict
from itertools import product
from math import prod
from dataclasses import dataclass, fields, is_dataclass, replace
from graphlib import CycleError, TopologicalSorter
from types import UnionType
from typing import get_args, get_origin

from tilesight_for_tilelang.model.graph.partition import (
    infer_warp_specialized_partitions,
    prove_thread_coordinates,
    ordered_actor_fragments,
)
from tilesight_for_tilelang.contracts import content_digest
from tilesight_for_tilelang.model.semantics.catalog.surfaces import resolve_call_surface
from tilesight_for_tilelang.model.queries.semantics import SourceSemanticIndex
from tilesight_for_tilelang.model.values.resolver import WorkloadValueResolver
from tilesight_for_tilelang.model.values.finite_state import FiniteScalarState
from tilesight_for_tilelang.model.graph.actor_execution import actor_execution_steps, generic_prelude_regions, is_metadata_control
from tilesight_for_tilelang.contracts.source.finite_state import FiniteStatePoint
from tilesight_for_tilelang.contracts.source.iteration import InactiveRegionVisit, LoopVisit
from tilesight_for_tilelang.model.values.iteration import ContextualLoopBounds
from tilesight_for_tilelang.contracts.relations import semantic_region_precedes
from tilesight_for_tilelang.model.semantics.async_scope import async_scope_operations
from tilesight_for_tilelang.contracts.source.synchronization import is_named_barrier_action
from tilesight_for_tilelang.model.graph.named_barriers import resolve_named_barriers
from tilesight_for_tilelang.model.graph.transfer_requests import request_gap, resolve_transfer_modeling
from tilesight_for_tilelang.model.semantics.catalog.async_copy import is_managed_async_copy
from tilesight_for_tilelang.model.graph.copy_groups import CopyGroups
from tilesight_for_tilelang.contracts.source.synchronization import is_warp_aligned_actor_domain
from tilesight_for_tilelang.contracts.source.transfer_modeling import PARTITION_WAIT_PUBLICATION_RULE






















class _LoopExit(Exception):
    """Only the addressed enclosing loop may consume this control transfer."""

    def __init__(self, loop_region_id, control_id):
        self.loop_region_id, self.control_id = loop_region_id, control_id


class _Builder:
    def __init__(self, source, cta_coordinates, max_events, max_named_states=20000,
                 transfer_modeling=None):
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
        self.max_named_states = max_named_states
        self.expansion_complete = True
        self.visited = set()
        self.states = {}
        self.current_state = None
        self.state_points = []
        self.loop_bounds = ContextualLoopBounds(source)
        self.loop_visits = []
        self.iteration_steps = 0
        self.loop_stack = []
        self.entered_regions = set()
        self.inactive_region_visits = []
        self.scoped_copies, self.unsupported_scoped_copies = async_scope_operations(self.semantic)
        self.managed_copies = {op.id for op in self.semantic.operations if is_managed_async_copy(op)}
        self.transfer_modeling = transfer_modeling or resolve_transfer_modeling(source)
        self.transfer_digest = self.transfer_modeling.digest() if self.transfer_modeling.selections else None
        self.transfer_selections = {s.operation_id: s for s in self.transfer_modeling.selections}
        self.elected_domains = {}
        self.arrival_modes = {}
        self.compiler_publication_adopted = False

    def elected_tma_members(self, op, selection, domain, participants, coordinates):
        """Prove one canonical election group; never identify the actual lane."""
        axes = [self.index.axes[a] for a in domain.axis_ids]
        x = [i for i, a in enumerate(axes) if a.binding_tag == "threadIdx.x"]
        if (len(x) != 1 or any(a.binding_tag not in {"threadIdx.x", "threadIdx.y", "threadIdx.z"}
                or (a.binding_tag != "threadIdx.x" and a.extent != 1) for a in axes)):
            raise ValueError(f"tma_election_thread_domain_unsupported:{op.id}")
        position = x[0]
        points = sorted(p[position] for p in participants)
        if (not points or points != list(range(points[0], points[-1] + 1))
                or points[0] % 32 or len(points) % 32):
            raise ValueError(f"tma_election_thread_domain_unsupported:{op.id}")
        scope = selection.leader_scope_threads or len(points)
        if points[0] % scope or len(points) != scope:
            raise ValueError(f"multiple_or_unaligned_tma_election_groups_not_modeled:{op.id}")
        candidates = tuple(p for p in participants if p[position] < points[0] + 32)
        roots = list(op.value_root_ids)
        for argument in op.primitive_payload.arguments:
            roots.extend(argument.value_expr_ids)
        for aid in op.access_ids:
            access = self.index.accesses[aid]
            roots.extend(access.index_root_ids)
            if access.predicate_expr_id is not None:
                roots.append(access.predicate_expr_id)
            if any(type(width) is not int or width <= 0 for width in access.region_shape):
                raise ValueError(f"tma_election_payload_shape_unproved:{op.id}")
        for root in dict.fromkeys(roots):
            values = {self.exact(root, op.region_id,
                {**coordinates, **dict(zip(domain.axis_ids, p))}) for p in candidates}
            if len(values) != 1:
                raise ValueError(f"tma_election_payload_not_uniform:{op.id}:{root}")
        return (min(candidates),)

    def exact(self, expr, region, coordinates):
        query = self.resolver.at_axis_values(coordinates)
        if self.current_state is not None and self.current_state.active:
            query = query.with_finite_state(self.current_state.view())
        value = query.evaluate(expr, region).exact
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

    def skip_regions(self, region_ids, actor, coordinates, participants, reason,
                     cause_fact_id, *, loop_visit_index=None, omitted_iteration_range=None):
        if not self.loop_bounds.contextual or not region_ids or not participants:
            return
        if len(self.inactive_region_visits) >= self.max_events:
            raise ValueError("finite_synchronization_inactive_visit_limit")
        domain = next(d for d in self.domains if d.actor_id == actor)
        self.inactive_region_visits.append(InactiveRegionVisit(
            actor, tuple(sorted(self.cta.items())),
            tuple(sorted((a, n) for a, n in coordinates.items()
                         if a not in domain.axis_ids and a not in self.cta)),
            0 if self.current_state is None else self.current_state.sequence,
            tuple(region_ids), reason, cause_fact_id, tuple(participants),
            loop_visit_index, omitted_iteration_range,
        ))

    def walk_children(self, region, actor, coordinates, participants):
        for position, child in enumerate(region.child_ids):
            try:
                yield from self.walk(child, actor, coordinates, participants)
            except _LoopExit as signal:
                self.skip_regions(region.child_ids[position + 1:], actor, coordinates,
                                  participants, "loop_exit", signal.control_id)
                raise

    def walk(self, region_id, actor, coordinates, participants=None):
        region = self.regions[region_id]
        domain = next(d for d in self.domains if d.actor_id == actor)
        participants = domain.participating_coordinates if participants is None else participants
        if not participants:
            return
        if self.loop_bounds.contextual:
            self.entered_regions.add((actor, region_id))
        control = self.controls.get(region.control_id)
        if control and control.kind == "persistent_break":
            if control.control_identity == "tl.break_loop_if":
                raise ValueError(f"conditional_loop_exit_protocol_unsupported:{control.id}")
            if control.control_identity not in {"tl.break_loop", "tl.loop_break", "tl.tileop.break_loop"}:
                raise ValueError(f"loop_exit_protocol_unsupported:{control.id}")
            if (control.loop_region_id not in self.loop_stack
                    or participants != domain.participating_coordinates):
                raise ValueError(f"unproved_loop_exit_scope:{control.id}")
            self.dispositions[control.id] = "executed_loop_exit"
            raise _LoopExit(control.loop_region_id, control.id)
        if control and control.kind == "conditional_branch":
            axes = self.index.values.bound_axis_ids((control.condition_expr_id,))
            if axes.intersection(domain.axis_ids):
                branches = defaultdict(list)
                for lane in participants:
                    value = self.exact(
                        control.condition_expr_id,
                        region_id,
                        {**coordinates, **dict(zip(domain.axis_ids, lane))},
                    )
                    branches[bool(value)].append(lane)
                self.dispositions[control.id] = "evaluated_participant_branch"
                for value, target in ((True, control.true_region_id), (False, control.false_region_id)):
                    excluded = tuple(branches.get(not value, ()))
                    if target and excluded:
                        self.skip_regions((target,), actor, coordinates, excluded,
                                          "unselected_branch", control.id)
                for value, selected in branches.items():
                    target = control.true_region_id if value else control.false_region_id
                    if target:
                        yield from self.walk(target, actor,
                            {**coordinates, **dict(zip(domain.axis_ids, selected[0]))}, tuple(selected))
                return
            value = self.exact(control.condition_expr_id, region_id, coordinates)
            target = control.true_region_id if value else control.false_region_id
            omitted = control.false_region_id if value else control.true_region_id
            if omitted:
                self.skip_regions((omitted,), actor, coordinates, participants,
                                  "unselected_branch", control.id)
            self.dispositions[control.id] = "evaluated_branch"
            if target:
                yield from self.walk(target, actor, coordinates, participants)
            return
        axis = self.index.axes.get(region.loop_axis_id)
        if axis and axis.kind in {"serial", "unrolled"}:
            query = self.resolver.at_axis_values(coordinates)
            if self.current_state is not None:
                query = query.with_finite_state(self.current_state.view())
            loop_id, start, count, root = self.loop_bounds.resolve(region, query)
            checked_lanes = (participants if root and
                             self.index.values.bound_axis_ids((root,)).intersection(domain.axis_ids)
                             else ())
            for lane in checked_lanes:
                other = self.loop_bounds.resolve(
                    region, query.at_axis_values(dict(zip(domain.axis_ids, lane))))
                if other != (loop_id, start, count, root):
                    raise ValueError(f"nonuniform_actor_loop_count:{axis.id}")
            if len(self.loop_visits) >= self.max_events:
                raise ValueError("finite_synchronization_loop_visit_limit")
            position = len(self.loop_visits)
            visit = LoopVisit(
                loop_id, region_id, axis.id, actor, tuple(sorted(self.cta.items())),
                tuple(sorted((a, n) for a, n in coordinates.items()
                             if a not in domain.axis_ids and a not in self.cta)),
                0 if self.current_state is None else self.current_state.sequence,
                start, count, 0, root,
            )
            self.loop_visits.append(visit)
            self.loop_stack.append(region_id)
            if count == 0:
                self.skip_regions(region.child_ids, actor, coordinates, participants,
                                  "zero_trip", loop_id, loop_visit_index=position)
            try:
                for value in range(start, start + count):
                    self.iteration_steps += 1
                    if self.iteration_steps > self.max_events:
                        raise ValueError("finite_synchronization_iteration_limit")
                    visit = replace(visit, executed_iterations=visit.executed_iterations + 1)
                    try:
                        yield from self.walk_children(region, actor, {**coordinates, axis.id: value}, participants)
                    except _LoopExit as exit_signal:
                        if exit_signal.loop_region_id != region_id:
                            raise
                        visit = replace(visit, exit_control_id=exit_signal.control_id,
                                        exit_iteration_coordinate=value)
                        if value + 1 < start + count:
                            self.skip_regions(region.child_ids, actor, coordinates, participants,
                                              "loop_exit", exit_signal.control_id,
                                              loop_visit_index=position,
                                              omitted_iteration_range=(value + 1, start + count))
                        break
            finally:
                self.loop_stack.pop()
                self.loop_visits[position] = visit
            return
        # Spatial tile axes are workload multiplicity, not sequential event instances.
        executed_operation = False
        for phase in self.phases_by_region[region_id]:
            if phase.actor_id != actor:
                continue
            if actor == "actor:generic" and is_metadata_control(control):
                continue  # Still subject to requires_zero_work_metadata coverage.
            fact = region.operation_id or region.control_id
            if fact is None:
                continue  # Loop bound/query facts do not issue GPU operations.
            key = (phase.id, tuple(sorted(coordinates.items())))
            if key in self.visited:
                continue
            self.visited.add(key)
            yield phase, fact, region_id, coordinates, participants
            executed_operation = executed_operation or region.operation_id is not None
        if executed_operation and self.current_state is not None:
            self.current_state.apply(self.ops[region.operation_id], coordinates)
        yield from self.walk_children(region, actor, coordinates, participants)

    def actor(self, fragments, initial_frontier=None):
        from tilesight_for_tilelang.model.graph.partition import partition_thread_coordinates
        partition = fragments[0]
        proved = partition_thread_coordinates(self.semantic, partition, self.resolver, index=self.index)
        if proved is None or any(partition_thread_coordinates(
                self.semantic, p, self.resolver, index=self.index) != proved for p in fragments):
            raise ValueError(f"unproved_actor_participants:{partition.actor_key}")
        axis_ids, members = proved
        self.execute_actor(partition.actor_key, partition.region_id,
                           tuple(dict.fromkeys(e for p in fragments for e in p.evidence_ids)),
                           axis_ids, members, tuple(p.region_id for p in fragments),
                           initial_frontier=initial_frontier)

    def full_cta(self, region_roots=()):
        """One uniform source thread domain, not a fabricated warp partition."""
        axes = tuple(a for a in self.semantic.axes if a.kind == "thread_binding")
        if (not axes or any(type(a.extent) is not int or a.extent <= 0
                            or type(a.source.details.get("axis_min")) is not int for a in axes)
                or prod(a.extent for a in axes) > 4096):
            raise ValueError("full_cta_thread_domain_unresolved")
        members = tuple(product(*(range(a.source.details["axis_min"],
                                        a.source.details["axis_min"] + a.extent) for a in axes)))
        return self.execute_actor("actor:generic", self.semantic.root_region_id,
                           tuple(a.id for a in axes), tuple(a.id for a in axes), members,
                           fragment_roots=region_roots)

    def execute_actor(self, actor_id, root_region_id, evidence_ids, axis_ids, members,
                      fragment_roots=(), *, initial_frontier=None):
        if not members:
            return
        domain = ActorThreadDomain(
            actor_id,
            axis_ids,
            members,
            evidence_ids,
        )
        self.domains.append(domain)
        thread_axes = {a.id: a for a in self.semantic.axes if a.kind == "thread_binding"}
        group_x = tuple(a for a in axis_ids if a in thread_axes and thread_axes[a].binding_tag == "threadIdx.x")
        group_axis = group_x[0] if len(group_x) == 1 else None
        group_domain = bool(group_axis and is_warp_aligned_actor_domain(domain, group_axis)
            and all(a in thread_axes and (a == group_axis or
                thread_axes[a].extent == 1 and thread_axes[a].source.details.get("axis_min") == 0)
                for a in axis_ids))
        publication_policy = self.transfer_modeling.wait_publication_policy
        partition_copy_allowed = bool(group_domain and publication_policy is not None
            and publication_policy.rule_id == PARTITION_WAIT_PUBLICATION_RULE)
        lane = dict(zip(domain.axis_ids, members[0]))
        state = FiniteScalarState(
            self.resolver, domain.actor_id, domain.axis_ids, members,
            expression_roots=self.loop_bounds.expression_roots,
        )
        self.states[domain.actor_id] = self.current_state = state
        def actor_actions():
            if actor_id == "actor:generic":
                for root in fragment_roots or (root_region_id,):
                    yield from self.walk(root, domain.actor_id, lane)
                return
            for step in actor_execution_steps(self.semantic, self.graph,
                    fragment_roots or (root_region_id,), state=state, index=self.index):
                if step.kind == "state_operation":
                    state.apply(self.ops[step.source_id], lane)
                else:
                    yield from self.walk(step.source_id, domain.actor_id, lane)
        if initial_frontier is not None:
            prefix_domain = next(d for d in self.domains if d.actor_id == "actor:generic")
            if prefix_domain.axis_ids != axis_ids or not set(members) <= set(prefix_domain.participating_coordinates):
                raise ValueError("generic_prelude_thread_domain_mismatch")
        frontier = {p: initial_frontier[p] for p in members
                    if initial_frontier is not None and p in initial_frontier}
        pending_groups = []
        pending_copies = []
        copy_groups = CopyGroups()
        scoped_copy_completions = []
        unnotified_scoped_copies = False
        unpublished_buffers = set()
        implicit_copy_seen = False
        explicit_commit_seen = False
        pending_transfers = defaultdict(list)
        arrivals = defaultdict(int)
        waits = {}
        for phase, fact_id, region, coordinates, participants in actor_actions():
            op = self.ops.get(fact_id)
            selection = self.transfer_selections.get(fact_id)
            if selection is not None and selection.status != "selected":
                raise ValueError(f"{selection.reason}:{fact_id}")
            control = self.controls.get(fact_id)
            identity = op.call_identity if op else control.control_identity
            surface = resolve_call_surface(identity or "")
            protocol = surface.synchronization_protocol if surface else "synchronous"
            if selection is not None and selection.transport == "cp_async":
                protocol = "cp_async_issue"
            if fact_id in self.unsupported_scoped_copies:
                raise ValueError(f"unsupported_async_scope_operation:{fact_id}")
            if fact_id in self.scoped_copies:
                protocol = "cp_async_submit_mbarrier"
            if protocol in {"cp_async_submit_group", "cp_async_submit_mbarrier"}:
                if (domain.actor_id == "actor:generic" and
                        (self.graph.periodic_annotations or any(
                            loop.pipeline_stages is not None for loop in self.semantic.loops))):
                    raise ValueError("cp_async_pipeline_managed_commit_unsupported")
                implicit_copy_seen = True
            if protocol == "cp_async_commit_group":
                explicit_commit_seen = True
            if implicit_copy_seen and explicit_commit_seen:
                raise ValueError("mixed_implicit_and_explicit_copy_commits_unsupported")
            tokens = control.token_expr_ids if control else ()
            if (participants != members
                    and protocol != "mbarrier_arrive"):
                raise ValueError(f"unsupported_partial_actor_action:{fact_id}:{protocol}")
            # An action must refer to one barrier contract, not the representative
            # lane's contract when other participating lanes address another one.
            if protocol in {"mbarrier_arrive", "named_arrive", "cp_async_mbarrier_arrive"}:
                values = set()
                for participant in participants:
                    point = {**coordinates, **dict(zip(axis_ids, participant))}
                    values.add(self.barrier_handle(tokens[0], region, point)
                               if protocol in {"mbarrier_arrive", "cp_async_mbarrier_arrive"}
                               else tuple(self.exact(t, region, point) for t in tokens))
                if len(values) != 1:
                    raise ValueError(f"nonuniform_sync_arguments:{fact_id}")
            barrier, slot, parity, expected, limit = None, None, None, None, None
            contribution = 0
            arrival_members = ()
            copy_destinations = ()
            if op and (copy_groups.active or protocol == "cp_async_issue"):
                from tilesight_for_tilelang.model.graph.pipeline_data import _access_rectangles
                query = self.resolver.at_axis_values(coordinates)
                if state.active:
                    query = query.with_finite_state(state.view())
                footprints, destinations = [], []
                for access_id in op.access_ids:
                    access = self.index.accesses[access_id]
                    if self.resolver.buffers[access.buffer_id].scope not in {"shared", "dynamic_shared"}:
                        continue
                    pieces = _access_rectangles(access, op, query, domain, {},
                        self.resolver.buffers[access.buffer_id].scope)
                    images = tuple((access.buffer_id, piece) for piece in pieces)
                    footprints.extend(images)
                    if access.access_kind != "read":
                        destinations.extend(images)
                copy_groups.check_accesses(footprints)
                copy_destinations = tuple(destinations)
            if op and protocol != "cp_async_submit_group":
                touched = {self.index.accesses[aid].buffer_id for aid in op.access_ids}
                if touched & unpublished_buffers:
                    raise ValueError(f"cp_async_shared_access_before_cta_barrier:{fact_id}")
            if protocol in {"mbarrier_arrive", "mbarrier_wait", "cp_async_mbarrier_arrive"}:
                barrier, slot = self.barrier_handle(tokens[0], region, coordinates)
                expected = self.expected(barrier, slot)
                if protocol == "mbarrier_wait":
                    parity = self.exact(tokens[1], region, coordinates)
                    if type(parity) is not int or parity not in (0, 1):
                        raise ValueError("invalid_barrier_parity")
                else:
                    contribution = len(participants)
            elif protocol in {"named_arrive", "storage_sync"}:
                named_tokens = tokens[1:] if protocol == "storage_sync" else tokens
                if (protocol == "storage_sync" and len(tokens) == 1
                        and domain.actor_id == "actor:generic"
                        and self.index.expressions[tokens[0]].literal == "shared"):
                    if pending_copies:
                        raise ValueError(f"cp_async_cta_barrier_without_wait:{fact_id}")
                    barrier, slot, expected, contribution = "cta:shared", 0, len(members), len(members)
                    unpublished_buffers.clear()
                    copy_groups.publish()
                elif len(named_tokens) != 2:
                    raise ValueError(f"unsupported_storage_sync_contract:{fact_id}")
                else:
                    bid, expected = (
                        self.exact(t, region, coordinates) for t in named_tokens
                    )
                    if type(bid) is not int or type(expected) is not int or expected <= 0:
                        raise ValueError("invalid_named_barrier_contract")
                    barrier, slot, contribution = f"named:{bid}", 0, len(participants)
            elif protocol == "cp_async_wait_group":
                if (domain.actor_id != "actor:generic" and not partition_copy_allowed) or len(tokens) != 1:
                    raise ValueError(f"unsupported_cp_async_wait_scope_or_limit:{fact_id}")
                limit = self.exact(tokens[0], region, coordinates)
                if type(limit) is not int or limit < 0 or (implicit_copy_seen and limit != 0):
                    raise ValueError(f"unsupported_cp_async_wait_scope_or_limit:{fact_id}")
            elif protocol in {"cp_async_issue", "cp_async_commit_group"}:
                # An empty commit belongs to these participating threads, not
                # necessarily the whole CTA. Issues still require the actor's
                # complete domain and the separately checked publication policy.
                if protocol == "cp_async_issue" and domain.actor_id != "actor:generic" and not partition_copy_allowed:
                    raise ValueError("cp_async_partitioned_thread_domain_unsupported")
                if protocol == "cp_async_commit_group" and tokens:
                    raise ValueError("cp_async_commit_requires_no_arguments")
            elif protocol == "cp_async_submit_group":
                if domain.actor_id != "actor:generic":
                    raise ValueError("cp_async_partitioned_thread_domain_unsupported")
                written = {self.index.accesses[aid].buffer_id for aid in op.access_ids
                           if self.index.accesses[aid].access_kind != "read"}
                if written & unpublished_buffers:
                    raise ValueError(f"cp_async_shared_reuse_before_cta_barrier:{fact_id}")
                unpublished_buffers.update(written)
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
                if selection is not None:
                    elected = self.elected_tma_members(op, selection, domain, participants, coordinates)
                    key = (barrier, slot)
                    identity = (domain.axis_ids, participants, elected)
                    if self.elected_domains.setdefault(key, identity) != identity:
                        raise ValueError(f"tma_election_domain_changed:{fact_id}")
                    if selection.bundled_arrival:
                        if expected != 1:
                            raise ValueError(f"tma_elected_arrival_expected_count_mismatch:{fact_id}:1/{expected}")
                        arrival_members = elected
                        contribution = len(elected)
            group_completions = ()
            publication_evidence = ()
            if protocol == "cp_async_wait_group":
                group_completions = copy_groups.wait(limit)
                policy = self.transfer_modeling.wait_publication_policy
                if (policy is not None and fact_id in policy.eligible_control_ids
                        and (domain.actor_id == "actor:generic" or partition_copy_allowed) and participants == members
                        and explicit_commit_seen and not implicit_copy_seen and copy_groups.completed):
                    publication_evidence = (*policy.evidence_ids,
                        *(("compiler-publication-thread-axis:" + group_axis,)
                          if domain.actor_id != "actor:generic" else ()))
            iteration = tuple(
                sorted((a, v) for a, v in coordinates.items() if a not in lane)
            )
            aid = f"sync:{content_digest((fact_id, domain.actor_id, iteration))[:24]}"
            if state.active:
                self.state_points.append(FiniteStatePoint(aid, domain.actor_id, state.sequence))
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
                (fact_id, region, *(tokens or ()), *publication_evidence,
                 *(("transfer-selection:" + self.transfer_digest, *selection.evidence_ids)
                   if selection is not None else ())),
                participants,
                arrival_members,
            )
            self.actions.append(action)
            self.dispositions[fact_id] = "event_instances"
            waiting = protocol in {"mbarrier_wait", "storage_sync", "wgmma_wait_group", "cp_async_wait_group"}
            start = self.event(action, "wait_entry" if waiting else "issue")
            done = self.event(action, "release" if waiting else "completion")
            for previous in dict.fromkeys(frontier.get(p) for p in participants):
                self.edge(previous, start, "actor_local_advance", (fact_id,))
            self.edge(start, done, "action_lifecycle", (fact_id,))
            previous = done
            if protocol in {
                "wgmma_submit_group",
                "tma_submit",
                "named_arrive",
                "mbarrier_arrive",
                "cp_async_submit_group",
                "cp_async_issue",
                "cp_async_commit_group",
                "cp_async_submit_mbarrier",
                "cp_async_mbarrier_arrive",
            }:
                previous = start
            for participant in participants:
                frontier[participant] = previous
            if protocol == "wgmma_submit_group":
                pending_groups.append(done)
            elif protocol == "cp_async_submit_group":
                pending_copies.append(done)
            elif protocol == "cp_async_issue":
                copy_groups.issue(done, copy_destinations)
            elif protocol == "cp_async_commit_group":
                copy_groups.commit()
            elif protocol == "cp_async_submit_mbarrier":
                scoped_copy_completions.append(done)
                unnotified_scoped_copies = True
            elif protocol == "cp_async_wait_group":
                for completion in pending_copies:
                    self.edge(completion, done, "cp_async_thread_group_wait", (fact_id,))
                pending_copies.clear()
                for completion in group_completions:
                    self.edge(completion, done, "cp_async_committed_group_wait", (fact_id,))
                if publication_evidence:
                    for request in copy_groups.completed:
                        self.edge(request.completion, done,
                                  "compiler_full_cta_wait_publication" if domain.actor_id == "actor:generic" else "compiler_actor_wait_publication",
                                  (fact_id, *publication_evidence))
                    copy_groups.publish()
                    self.compiler_publication_adopted = True
            elif protocol == "wgmma_wait_group":
                completed = max(0, len(pending_groups) - limit)
                for completion in pending_groups[:completed]:
                    self.edge(completion, done, "wgmma_group_wait", (fact_id,))
                del pending_groups[:completed]
            elif protocol == "tma_submit":
                pending_transfers[(barrier, slot)].append(done)
            if protocol in {"mbarrier_arrive", "named_arrive", "storage_sync", "cp_async_mbarrier_arrive"} or arrival_members:
                if is_named_barrier_action(action):
                    # Named reset follows the event protocol, not each actor's
                    # private arrival ordinal. Resolve after non-named joins.
                    continue
                if protocol == "cp_async_mbarrier_arrive" and (pending_copies or unpublished_buffers):
                    raise ValueError(f"mixed_async_scope_and_explicit_copy_protocol_unsupported:{fact_id}")
                key = (barrier, slot)
                contributors = arrival_members or participants
                mode = "elected" if arrival_members else "explicit"
                if self.arrival_modes.setdefault(key, mode) != mode:
                    raise ValueError(f"mixed_elected_and_explicit_arrivals_unsupported:{fact_id}")
                numbers = {arrivals[(key, p)] for p in contributors}
                if len(numbers) != 1:
                    raise ValueError(f"nonuniform_barrier_generation:{fact_id}")
                number = numbers.pop()
                for participant in contributors:
                    arrivals[(key, participant)] += 1
                group = self.group(barrier, slot, number, expected)
                if arrival_members:
                    group["requires_tma_wait"] = True
                group["arrivals"].append(start)
                group["domains"].append(domain.actor_id)
                group.setdefault("participants", []).append(set(contributors))
                group["completions"].extend(pending_transfers.pop(key, ()))
                if protocol == "cp_async_mbarrier_arrive":
                    # noinc tracks ALL prior cp.async operations, not only those
                    # issued since the last notification. Retain their frontier.
                    group["completions"].extend(scoped_copy_completions)
                    unnotified_scoped_copies = False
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
        if pending_copies or unpublished_buffers:
            self.unresolved.append(f"uncompleted_or_unpublished_cp_async:{domain.actor_id}")
        if copy_groups.unfinished:
            self.unresolved.append(f"uncompleted_or_unpublished_managed_cp_async:{domain.actor_id}")
        if pending_transfers:
            self.unresolved.append(f"unarrived_tma_transactions:{domain.actor_id}")
        if unnotified_scoped_copies:
            self.unresolved.append(f"unnotified_async_scope_copies:{domain.actor_id}")
        return frontier

    def validate_prelude_barrier_cut(self, prefix_actions):
        """Do not reset a barrier generation when the execution domain changes.

        Only a one-shot prefix arrival followed by generation-zero actor waits
        is supported across this cut. Inspect resolved actions, not spellings.
        """
        prefix = defaultdict(list)
        suffix = defaultdict(list)
        for action in prefix_actions:
            if action.barrier_identity is not None:
                prefix[(action.barrier_identity, action.slot)].append(action)
        for action in self.actions[len(prefix_actions):]:
            if action.barrier_identity is not None:
                suffix[(action.barrier_identity, action.slot)].append(action)
        for key in prefix.keys() & suffix.keys():
            before, after = prefix[key], suffix[key]
            contributors = [a for a in before if a.contribution_count]
            waits_by_actor = defaultdict(list)
            for action in after:
                waits_by_actor[action.actor_id].append(action)
            if (any(a.kind not in {"tma_submit", "mbarrier_arrive"} for a in before)
                    or not contributors
                    or any(len(rows) != 1 or rows[0].kind != "mbarrier_wait"
                           or rows[0].parity != 0 for rows in waits_by_actor.values())
                    or sum(a.contribution_count for a in contributors) != before[0].expected_arrivals):
                raise ValueError(f"generic_prelude_barrier_generation_cut_unsupported:{key[0]}:{key[1]}")

    def finish(self):
        generations = []
        domains = {d.actor_id: d for d in self.domains}
        event_by_id = {e.event_id: e for e in self.events}
        for (barrier, slot, number), g in sorted(self.groups.items()):
            if g.get("requires_tma_wait") and not g["waits"]:
                self.unresolved.append(f"unwaited_tma_generation:{barrier}:{slot}:{number}")
            gid = f"generation:{content_digest((barrier, slot, number))[:24]}"
            contributors = g.get("participants", [])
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
        named_stats = None
        if any(is_named_barrier_action(action) for action in self.actions):
            named = resolve_named_barriers(
                actions=self.actions, events=self.events, constraints=self.constraints,
                generations=generations, cta_scope_id=self.semantic.root_region_id,
                finite_expansion_complete=self.expansion_complete,
                max_states=self.max_named_states,
            )
            named_stats = named.stats
            if named.reason:
                self.unresolved.append(named.reason)
            else:
                generations.extend(named.generations)
                self.events.extend(named.events)
                self.constraints.extend(named.constraints)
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
                *(("Managed-copy waits recorded with compiler-publication-rule evidence use the registered compiler's later shared publication within the proved participating actor; no device barrier was directly observed."
                    if self.transfer_modeling.wait_publication_policy.rule_id == PARTITION_WAIT_PUBLICATION_RULE else
                    "Full-CTA managed-copy waits recorded with compiler-publication-rule evidence use the registered compiler's later shared publication; no device barrier was directly observed.",
                   ) if self.compiler_publication_adopted else ()),
                *(("named barrier source occurrence counting; unique finite grouping and real reset-order certificate",
                   ) if named_stats is not None else ()),
                *((
                    "TileLang 0.1.12 non-managed explicit tile async_copy commits one cp.async group per participating thread",
                    "wait_group(0) completes only each participating thread's prior groups; shared publication requires a separate full CTA barrier",
                ) if any(a.kind == "cp_async_submit_group" for a in self.actions) else ()),
            ),
            "incomplete" if self.unresolved else "complete",
            state_writes=tuple(record for state in self.states.values() for record in state.writes),
            state_points=tuple(self.state_points),
            loop_visits=tuple(self.loop_visits) if self.loop_bounds.contextual else (),
            quantity_context_digest=(self.loop_bounds.quantity_context_digest
                                     if self.loop_bounds.contextual else None),
            named_barrier_search=named_stats,
            entered_regions=tuple(sorted(self.entered_regions)),
            inactive_region_visits=tuple(self.inactive_region_visits),
            transfer_modeling=self.transfer_modeling if self.transfer_modeling.selections else None,
        )
        validate_synchronization_plan(result)
        return result


def build_source_synchronization_plan(
    source_dag, *, cta_coordinates=None, max_events=100000, max_named_states=20000,
    parameter_bindings=None, scalar_buffer_values=None,
):
    """Interpret the bound source graph for one explicit source CTA coordinate.

    No timing fallback is authorized by this result. Stage 3 must project event
    endpoints and data versions together, not union static phase dependencies.
    Unsupported value/control protocols retain an incomplete result and reason.
    """
    plan = resolve_transfer_modeling(source_dag, parameter_bindings=parameter_bindings,
                                    scalar_buffer_values=scalar_buffer_values)
    builder = _Builder(source_dag, cta_coordinates, max_events, max_named_states, plan)
    try:
        for selection in plan.active:
            if selection.status == "unsupported":
                raise ValueError(f"{selection.reason}:{selection.operation_id}")
        builder.collect_contracts()
        partitions = infer_warp_specialized_partitions(builder.semantic)
        prefix_actions, initial_frontier = (), None
        if not partitions:
            if plan.active or builder.scoped_copies or builder.managed_copies or any(o.call_identity == "tl.tileop.async_copy" for o in builder.semantic.operations) or any(c.control_identity == "tirx.ptx_commit_group" for c in builder.semantic.controls):
                builder.full_cta()
            else:
                builder.unresolved.append("explicit_thread_partitions_not_proved")
        else:
            roots = generic_prelude_regions(builder.semantic, builder.graph,
                tuple(p.region_id for p in partitions), index=builder.index)
            if roots:
                initial_frontier = builder.full_cta(roots)
                prefix_actions = tuple(builder.actions)
        for fragments in ordered_actor_fragments(builder.semantic, partitions):
            builder.actor(fragments, initial_frontier)
        if prefix_actions:
            builder.validate_prelude_barrier_cut(prefix_actions)
    except ValueError as exc:
        builder.expansion_complete = False
        builder.unresolved.append(str(exc))
    return builder.finish()


def asynchronous_source_requirements(source_dag, *, parameter_bindings=None, scalar_buffer_values=None):
    """Return explicit operations and their source synchronization controls.

    This is a transition coverage contract for the existing reviewed periodic
    projector, not recognition of an application or a newly inferred pipeline.
    """
    semantic = source_dag.bundle.semantic
    plan = resolve_transfer_modeling(source_dag,
        parameter_bindings=parameter_bindings, scalar_buffer_values=scalar_buffer_values)
    inactive_requests = {s.operation_id for s in plan.selections if s.status == "inactive"}
    operations = []
    scoped, _unsupported = async_scope_operations(semantic)
    for op in semantic.operations:
        if op.id in inactive_requests:
            continue  # A proved inactive request must not select an async route.
        surface = resolve_call_surface(op.call_identity or "")
        if is_managed_async_copy(op) or op.id in scoped or surface and surface.synchronization_protocol in {
            "tma_submit",
            "wgmma_submit_group",
            "cp_async_submit_group",
        }:
            operations.append(op)
    if not operations and not any(c.control_identity == "tirx.ptx_commit_group" for c in semantic.controls):
        return ()
    controls = []
    for control in semantic.controls:
        surface = resolve_call_surface(control.control_identity or "")
        if surface and "sync" in surface.effect_set:
            controls.append(control)
    return tuple((x.id, x.region_id) for x in (*operations, *controls))


def existing_periodic_async_coverage(source_dag, *, parameter_bindings=None, scalar_buffer_values=None):
    """Prove all async/synchronization sources lie in existing periodic loops.

    Annotation validity is established by the bundle validator. Completion of a
    newly supplied periodic result alone is not coverage of the source program.
    """
    plan = resolve_transfer_modeling(source_dag, parameter_bindings=parameter_bindings,
                                    scalar_buffer_values=scalar_buffer_values)
    if plan.active:
        return tuple(s.operation_id for s in plan.active)  # finite protocol proof required
    index = SourceSemanticIndex(source_dag.bundle.semantic)
    roots = [
        index.loops[lid].region_id
        for a in source_dag.graph.periodic_annotations
        for lid in a.semantic_loop_ids
        if lid in index.loops
    ]
    return tuple(
        fid
        for fid, region in asynchronous_source_requirements(source_dag,
            parameter_bindings=parameter_bindings, scalar_buffer_values=scalar_buffer_values)
        if not any(index.descendant(region, root) for root in roots)
    )


def periodic_source_context_digest(
    source_dag, parameters=None, shapes=None, scalars=None
):
    """Identity of the exact source and cost context consumed by the projector."""
    context = (
            source_dag.bundle.semantic,
            source_dag.graph,
            parameters or {},
            shapes or {},
            scalars or {},
        )
    compiled = getattr(source_dag.bundle, "device_execution", None)
    plan = resolve_transfer_modeling(source_dag, parameter_bindings=parameters,
                                    scalar_buffer_values=scalars)
    if plan.selections:
        context = (*context, plan)
    if compiled is not None:
        context = (*context, compiled)
    execution_selection = getattr(source_dag.bundle, "execution_selection", None)
    if execution_selection is not None:
        context = (*context, execution_selection)
    observed = getattr(source_dag, "observed_inputs", None)
    return content_digest(context if observed is None else (*context, observed))
